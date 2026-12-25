# DD-QR CBE bond expansion: `dd_cbe_expand` grows one side of a bond on top of the controllers in
# `dd_cbe_controller.jl`; `_resolve_parallel` reads the `parallel` option of the step.

# ── one side of the bond expansion ───────────────────────────────────────────────────────

"""
    dd_cbe_expand(frame_pair, mpo, bond, lenv, renv, side; alloc, ledger, workcap, growth,
                  exact, rng, kc) -> CBEExpansion

Grows ONE frame of `frame_pair` at bond `(bond, bond+1)`: `U0` for `side = :left` (K-sweep), `V0`
for `:right` (L-sweep). The other frame is returned unchanged.

`mode` (`CBE_MODES`) picks the selection. `:adaptive`: rank comes from the QR, the probe width from
[`_dd_controller`](@ref), which widens the probe until an independent holdout of `holdout_width`
columns finds the rest within the side's share of `tol_basis`. `:rank_adaptive`: the smallest rank
of one ranked sketch (from `rank_initial_width` columns, doubled on failure by nested extension:
the columns already sketched are kept and only the new ones are drawn and streamed) that an
independent holdout accepts, confirmed on a second fresh holdout. `:fixed`: `fixed_width` columns, the
`fixed_rank` strongest directions kept, no validation. Without an allocation (`alloc === nothing`),
or for the deterministic reference `exact = true` (the complete DD-projected probe), the numerical
rank alone stops the search. Retained directions are bounded by the local room and the work
ceiling; past the ceiling the first sectors in storage order are kept (`_trim_total`). Every ranked
pick follows `rank_selection` ([`_ranked_bases`](@ref)): `:rrqr`, `:svd`, or `:auto` (`:rrqr`,
`:svd` under SU(2), [`_resolve_rank_selection`](@ref)).
"""
function dd_cbe_expand(
    frame_pair::BondFrame,
    mpo::MPO,
    bond::Int,
    lenv::MPOLink,
    renv::MPOLink,
    side::Symbol;
    alloc::Union{Nothing,BasisAllocation} = nothing,
    ledger::Union{Nothing,AdaptiveLedger} = nothing,
    workcap::Int = 0,
    growth::Float64 = ADAPTIVE_GROWTH,
    exact::Bool = false,
    rng::AbstractRNG = MersenneTwister(0x5EED),# fix a seed
    kc::KernelCounters = KernelCounters(), # counter for how many time the MPO site application is performed
    version::Int = 0,
    holdout_width::Int = _DD_HOLDOUT, # oversampling
    audit::Bool = false,
    mode::Symbol = :adaptive,
    fixed_width::Int = 0,
    fixed_rank::Int = 0,
    rank_initial_width::Int = 4,
    rank_selection::Symbol = :auto,
)
    side in (:left, :right) || throw(ArgumentError("side must be :left or :right"))
    mode in CBE_MODES || throw(ArgumentError("mode must be one of $(CBE_MODES), got $mode"))
    rank_selection in RANK_SELECTIONS ||
        throw(ArgumentError("rank_selection must be :auto, :rrqr or :svd, got $rank_selection"))
    rank_initial_width >= 1 || throw(ArgumentError("rank_initial_width must be positive"))
    mode === :fixed &&
        (fixed_width < 1 || fixed_rank < 1) &&
        throw(ArgumentError("fixed mode requires positive fixed_width and fixed_rank"))
    left = side === :left
    left_basis, right_basis = frame_pair.U0, frame_pair.V0
    old_rank = frame_pair.old_rank
    # `frame` grows; `opp` is the opposite frame, whose side the probes are drawn on.
    frame, opp = left ? (left_basis, right_basis) : (right_basis, left_basis)
    oside = left ? :right : :left
    # `fl` is the frame's new (growing) leg, `wleg` the probe-width leg of a sketch block.
    fl, wleg = left ? (3, 1) : (1, 3)
    # The unchanged frames: the result when nothing is added.
    none() = CBEExpansion(left_basis, right_basis, 0, 0, 0.0, 0.0)

    # The fused local dimension (SU(2) counts multiplets).
    fused(tensor, leg_a, leg_b) =
        symmetry_mode() === :SU2 ?
        sum(sector_size for (_, sector_size) in reachable_sectors(tensor, leg_a, leg_b); init = 0) :
        leg_dim(tensor, leg_a) * leg_dim(tensor, leg_b)
    full_self = left ? fused(left_basis, 1, 2) : fused(right_basis, 2, 3)
    full_opp = left ? fused(right_basis, 2, 3) : fused(left_basis, 1, 2)
    cap = full_self - old_rank
    wbind = false
    if alloc !== nothing && workcap > 0
        wk = max(workcap - old_rank, 0)
        wbind = wk < cap
        cap = min(cap, wk)
    end
    cap <= 0 && return none()

    dmax = max(leg_dim(left_basis, 1), old_rank, leg_dim(right_basis, 3))
    initial_width = ceil(Int, 1.2 * max(ceil(Int, growth * dmax) - old_rank, 1))
    wcap = exact ? initial_width : full_opp
    (alloc !== nothing && workcap > 0 && !exact) && (wcap = min(wcap, workcap))

    # A probe block of `width` columns on the opposite side (`boost` raises targeted sectors).
    draw(width, boost) =
        exact ? _dd_probe(opp, oside, width; rng = rng, exact = true, kc = kc) :
        _dd_probe(opp, oside, width; rng = rng, boost = boost, kc = kc)
    op = TwoSiteSketchOp(
        frame_pair,
        mpo,
        bond,
        lenv,
        renv;
        adjoint = !left,
        version = version,
        counters = kc,
    )
    out = Ref{Any}(nothing)
    sketch(Om) = (apply_two_site_sketch!(out, Om, op); out[])
    project =
        left ? (block -> perp_component(left_basis, block)) :
        (block -> perp_component_right(right_basis, block))
    select(Om) = (first(_dd_select(frame, sketch(Om), side, kc)), 0.0)

    # A separate rank-adaptive controller ranks the small U(1)-resolved DD sketch
    # (`_ranked_bases`: the rank-revealing QR, its SVD with `rank_selection = :svd`)
    # and uses *held-out MPO actions* to choose the MINIMUM retained rank. The
    # original QR controller only adapts discovery width; it usually keeps every QR
    # direction in the initial block.
    #
    # Candidate and validation sketches never share Gaussian draws. The first
    # validation can be used to choose k, so a second independent confirmation is
    # mandatory (otherwise rank search exploits holdout noise). This is an empirical
    # error monitor, NOT a rigorous confidence bound under repeated optional stops.
    function ranked_dd()
        # A failed independently checked residual is reported as UNMET rather
        # than allowing validation cost to scale with the entire bond space.
        maxprobe = min(full_opp, max(wcap, cap + 4))
        width = min(maxprobe, max(rank_initial_width, 2))
        width <= 0 && return (nothing, 0)
        best = nothing
        # Nested sketches: a widened attempt keeps the projected sketch of the columns already
        # streamed and adds only the new ones (`_dd_probe(...; nested_from)`), so a bond that
        # needs 4 -> 8 -> 16 columns streams 16 of them through the MPO, not 28. The joined probe
        # has the distribution of one fresh draw of the wider width, and the holdouts below stay
        # fresh per attempt, so candidates and validation still never share a Gaussian draw.
        projected_sketch, sketched_width = nothing, 0
        for _attempt = 1:12
            if width > sketched_width
                extension = _dd_probe(
                    opp,
                    oside,
                    width;
                    rng = rng,
                    nested_from = sketched_width,
                    kc = kc,
                )
                if extension === nothing
                    projected_sketch === nothing &&
                        return (best, best === nothing ? 0 : leg_dim(best, fl))
                    # Every sector is already sketched to its full discarded dimension: no wider
                    # probe exists, so this attempt re-validates the same sketch on fresh holdouts
                    # and a failure is reported as unmet.
                    width = maxprobe = sketched_width
                else
                    ledger === nothing || (ledger.n_probes += leg_dim(extension, wleg))
                    new_columns = TLArray(project(sketch(extension)))
                    # A sketch carries its probe width on the frame's growing leg `fl` (`wleg` is
                    # the width leg of the probe, in the opposite frame's layout).
                    projected_sketch =
                        projected_sketch === nothing ? new_columns :
                        TLArray(
                            oplus(
                                [
                                    projected_sketch,
                                    TLArray(
                                        setitag(
                                            new_columns,
                                            fl,
                                            Telum.inds(projected_sketch)[fl].itags,
                                        ),
                                    ),
                                ],
                                (fl,),
                            ),
                        )
                    sketched_width = width
                end
            end
            Y = projected_sketch
            norm(Y) <= _CBE_EPS && return (nothing, 0)
            # The full discarded-space matrix is never formed. Reuse this same
            # MPO sketch for EVERY candidate DD rank during binary search.
            rmax = min(cap, width)
            # Every candidate rank from one factorisation of this sketch.
            selected = _ranked_bases(frame, Y, side, rank_selection, kc)
            # Cache one independent holdout for ALL rank candidates. A minimal
            # satisfactory k is found by logarithmically many holdout tests.
            Ho = draw(holdout_width, nothing)
            Ho === nothing && return (selected(rmax), rmax)
            ledger === nothing || (ledger.n_holdout += leg_dim(Ho, wleg))
            HY = sketch(Ho)
            test_on = function (candidate, X, OM)
                est, _, _ = _sample_residual(candidate, project, _ -> X, _ -> OM, 1, wleg, side)
                return indicator(alloc, est)
            end
            record_test = function (candidate, X, OM)
                ledger === nothing && return nothing
                est, per, hc =
                    _sample_residual(candidate, project, _ -> X, _ -> OM, 1, wleg, side)
                _record_sample!(ledger, side, indicator(alloc, est), per, hc, OM, wleg, alloc)
                return nothing
            end
            threshold = alloc.sample
            if test_on(nothing, HY, Ho) <= threshold
                chosen_k = 0
                pick = selected(chosen_k)
            else
                best = selected(rmax)
                if test_on(best, HY, Ho) > threshold
                    if width < maxprobe
                        width = min(maxprobe, 2 * width)
                        continue
                    end
                    record_test(best, HY, Ho)
                    ledger === nothing || begin
                        _unmet!(ledger, :sample)
                        ledger.workcap_reached = true
                    end
                    return (best, best === nothing ? 0 : leg_dim(best, fl))
                end
                low, high = 0, rmax
                while high - low > 1
                    mid = (low + high) ÷ 2
                    trial = selected(mid)
                    if test_on(trial, HY, Ho) <= threshold
                        high = mid
                    else
                        low = mid
                    end
                end
                chosen_k = high
                pick = selected(chosen_k)
            end
            # Fresh independent holdout: rank selection never sees this action.
            # Charge-resolved sectors are still sampled independently.
            Ho2 = draw(2 * holdout_width, nothing)
            if Ho2 !== nothing
                ledger === nothing || (ledger.n_holdout += leg_dim(Ho2, wleg))
                Y2 = sketch(Ho2)
                if test_on(pick, Y2, Ho2) > threshold
                    if width < maxprobe
                        width = min(maxprobe, 2 * width)
                        continue
                    end
                    best = selected(rmax)
                    record_test(best, Y2, Ho2)
                    ledger === nothing || begin
                        _unmet!(ledger, :sample)
                        ledger.workcap_reached = true
                    end
                    return (best, best === nothing ? 0 : leg_dim(best, fl))
                end
                record_test(pick, Y2, Ho2)
            else
                record_test(pick, HY, Ho)
            end
            return (pick, chosen_k)
        end
        ledger === nothing || _unmet!(ledger, :sample)
        return (best, best === nothing ? 0 : leg_dim(best, fl))
    end

    # With an allocation the incremental controller decides the width (it is always
    # thin); without one, or for the exact reference, the numerical-rank stop of `_range_find`
    # alone.
    directions, direction_count = if mode === :rank_adaptive && alloc !== nothing && !exact
        ranked_dd()
    elseif mode === :fixed && !exact
        probe = draw(min(fixed_width, full_opp), nothing)
        if probe !== nothing && ledger !== nothing
            # The fixed-knob comparison is not validated, but its sketch work is real.
            ledger.n_probes += leg_dim(probe, wleg)
        end
        # A fair fixed-rank RSVD baseline: the `fixed_rank` strongest directions of the
        # *projected sketch* across charge sectors (`_ranked_bases`), not the first QR
        # columns in sector/storage order.
        fixed_basis = if probe === nothing
            nothing
        else
            Y = TLArray(project(sketch(probe)))
            norm(Y) <= _CBE_EPS ? nothing :
            _ranked_bases(frame, Y, side, rank_selection, kc)(min(fixed_rank, cap))
        end
        (fixed_basis, fixed_basis === nothing ? 0 : leg_dim(fixed_basis, fl))
    elseif alloc === nothing || exact
        Qr, _, nr = _certified_range(
            draw,
            wleg,
            select,
            fl,
            project,
            sketch,
            side,
            initial_width,
            wcap,
            cap,
            nothing,
            ledger,
        )
        (Qr, nr)
    else
        Qc, _ = _dd_controller(
            frame,
            side,
            draw,
            sketch,
            project,
            initial_width,
            wcap,
            cap,
            alloc,
            ledger;
            kc = kc,
            holdout_width = holdout_width,
            audit = audit,
        )
        (Qc, Qc === nothing ? 0 : leg_dim(Qc, fl))
    end
    directions === nothing && return none()
    if direction_count > cap
        directions = _trim_total(directions, fl, cap)
        directions === nothing && return none()
    end
    ledger === nothing || (wbind && direction_count >= cap && (ledger.workcap_reached = true))
    # Insurance only: the QR floor is per sector and absolute, so roundoff in a saturated sector
    # does not become a column the way a globally relative SVD cut lets it.
    directions = _cap_to_local_room(frame, directions, side)
    directions === nothing && return none()
    nq = leg_dim(directions, fl)
    kc.n_sector_new +=
        count(((charge, _),) -> sector_dim(frame, fl, charge) == 0, Telum.spaces(directions)[fl])
    ledger === nothing || (ledger.n_selected += nq)
    grown = TLArray(
        oplus([frame, TLArray(setitag(directions, fl, Telum.inds(frame)[fl].itags))], (fl,)),
    )
    # The grown frame replaces its side; the other frame passes through unchanged.
    opposite = left ? right_basis : left_basis
    if left
        return CBEExpansion(
            _check_frame(grown, :left, "dd_cbe_expand U_ex"),
            opposite,
            nq,
            0,
            0.0,
            0.0,
        )
    end
    return CBEExpansion(
        opposite,
        _check_frame(grown, :right, "dd_cbe_expand V_ex"),
        0,
        nq,
        0.0,
        0.0,
    )
end

"""
    _resolve_parallel(parallel) -> Bool

`parallel`: `:serial`/`false`, `:half_sweeps`/`true`. `:full` also runs the
half-sweeps concurrently; `cbe_bug_step!` then takes the separate parallel K/L/S integrator
(`parallel_kls_step!`).
"""
function _resolve_parallel(parallel)
    parallel isa Bool && return parallel
    parallel === :serial && return false
    parallel in (:half_sweeps, :full) && return true
    throw(ArgumentError("parallel must be :serial, :half_sweeps, :full or a Bool, got $parallel"))
end
