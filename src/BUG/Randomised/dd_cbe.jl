# DD-QR CBE kernels: the sketch operators, discarded-space probes and the sectorwise thin QR
# (controller in `dd_cbe_controller.jl`, the bond expansion in `dd_cbe_expand.jl`).

# ── implicit DD-projected, MPO-streamed, QR-only CBE ──
# The frame grows by Om~ = P^D Om, Z = X Om~ streamed through the MPO, and Y = Q R: neither X nor
# the DD projector is formed. One side per call, since the two QRs belong to the two half-sweep
# orientations.

# ── one operator-action interface ──
# Each operator is immutable and built per bond visit, so a stale one cannot see a later gauge.
# Outputs go to a caller-held `Ref`, since Telum contractions allocate their result.

"""
    TwoSiteSketchOp(frame, mpo, bond, lenv, renv; adjoint = false, version = 0, counters)

The two-site effective Hamiltonian at bond `(bond, bond+1)` as a THIN-PROBE action.
`adjoint = false` is `Z = X Om` for a probe in `V0`'s layout `(g, site_r, link_r)`, returning
`(link_l, site_l, g)` (the K-sweep); `adjoint = true` is `X' Om` for a probe in `U0`'s layout,
returned as rows `(g, site_r, link_r)` (the L-sweep). The MPO channels are summed inside the
contraction chain against the SAME probe.
"""
struct TwoSiteSketchOp
    mpo::MPO
    bond::Int
    lenv::MPOLink
    renv::MPOLink
    U0::Any
    V0::Any
    core::Any            # U0*S0 (adjoint = false) or S0*V0 (adjoint = true)
    adjoint::Bool
    symmetry::Symbol
    version::Int
    counters::KernelCounters
end

# Builds the operator from a bond frame, precomputing the core on the side the probe does not
# touch and recording the active symmetry so a later mode switch is caught.
function TwoSiteSketchOp(
    frame::BondFrame,
    mpo::MPO,
    bond::Int,
    lenv::MPOLink,
    renv::MPOLink;
    adjoint::Bool = false,
    version::Int = 0,
    counters::KernelCounters = KernelCounters(),
)
    core = adjoint ? TLArray(frame.S0 * frame.V0) : TLArray(frame.U0 * frame.S0)
    return TwoSiteSketchOp(
        mpo,
        bond,
        lenv,
        renv,
        frame.U0,
        frame.V0,
        core,
        adjoint,
        symmetry_mode(),
        version,
        counters,
    )
end

"""
    apply_two_site_sketch!(result_ref::Ref, Om, op::TwoSiteSketchOp) -> result_ref

`result_ref[] = X Om` (or `X' Om` for `op.adjoint`), unprojected, streamed through the MPO
channels.
"""
function apply_two_site_sketch!(result_ref::Base.RefValue, Om, op::TwoSiteSketchOp)
    op.symmetry === symmetry_mode() || throw(
        ErrorException(
            "TwoSiteSketchOp was built under $(op.symmetry), " *
            "the active symmetry is $(symmetry_mode())",
        ),
    )
    sketch, dt, db = _measure(
        () ->
            op.adjoint ? _stream_right(op.U0, op.core, op.mpo, op.bond, op.lenv, op.renv, Om) :
            _stream_left(op.core, op.V0, op.mpo, op.bond, op.lenv, op.renv, Om),
    )
    kc = op.counters
    kc.n_stream += 1
    kc.n_stream_cols += leg_dim(Om, op.adjoint ? 3 : 1)
    kc.t_stream += dt
    kc.b_stream += db
    result_ref[] = sketch
    return result_ref
end

"`result_ref[] = H1 vector` through the shared interface."
apply_one_site!(result_ref::Base.RefValue, vector, op::OneSiteOp) =
    (result_ref[] = apply_one_site(op, vector); result_ref)

"""
    RootOp(h, version, counters)

The root (zero-site) generator with counted applications; `apply_zero_site(op, core)` forwards.
"""
struct RootOp{H}
    h::H
    version::Int
    counters::KernelCounters
end

# Applies the wrapped root generator to `core`, counting the call, its time and its allocation.
function apply_zero_site(op::RootOp, core)
    image, dt, db = _measure(() -> apply_zero_site(op.h, core))
    op.counters.n_root += 1
    op.counters.t_root += dt
    op.counters.b_root += db
    return image
end

"`result_ref[] = H0 core` through the shared interface."
apply_root!(result_ref::Base.RefValue, core, op::RootOp) =
    (result_ref[] = apply_zero_site(op, core); result_ref)

# ── probes in the discarded space only ───────────────────────────────────────────────────

"""
    _dd_probe(frame, side, column_budget; rng, boost, exact, kc) -> P^D Om, or nothing

A sector-graded Gaussian probe in `frame`'s layout with `column_budget` columns, drawn only in the
discarded space: columns are allotted by each sector's discarded dimension, then the frame is
projected out. `exact = true` projects the complete fused basis instead. Returns `nothing` when
there is no discarded space.

Unlike `sector_graded_sketch(...; comp_ratio = 1.0)`, a short complement is not topped up from the
kept space.
"""
function _dd_probe(
    frame,
    side::Symbol,
    column_budget::Int;
    rng::AbstractRNG,
    boost = nothing,
    exact::Bool = false,
    kc::KernelCounters = KernelCounters(),
)
    # The two frame legs fused into the probe's rows: (link_l, site_l) or (site_r, link_r).
    left_leg, right_leg = side === :left ? (1, 2) : (2, 3)
    fused_basis = fusion_basis(frame, left_leg, right_leg; tag = "cbeG")
    dfull, dT = _frame_sector_dims(frame, side, fused_basis, "_dd_probe")
    dC = Dict(charge => max(dfull[charge] - dT[charge], 0) for charge in keys(dfull))
    sum(values(dC); init = 0) == 0 && return nothing
    probe = if exact
        fused_basis
    else
        cols = _alloc_columns(dC, column_budget)
        boost === nothing || _boost!(cols, boost, dC)
        _trim_per_sector(_randomize_like(fused_basis, rng), 3, cols)
    end
    probe === nothing && return nothing
    Om = side === :left ? probe : TLArray(permutedims(probe, (3, 1, 2)))
    perp = side === :left ? perp_component : perp_component_right
    projected, dt, db = _measure(() -> perp(frame, Om))
    kc.t_input_dd += dt
    kc.b_input_dd += db
    return norm(projected) > 0 ? projected : nothing
end

# ── sectorwise thin Householder QR ───────────────────────────────────────────────────────

const _TAG_DD_L, _TAG_DD_R = "cbeQ,L", "cbeQ,R"

# `_block_matrix`, `_sector_qr`, `_qr_columns`, `_pivoted_qr_basis` and `_thin_qr` live in
# `Core/TensorNetworks/sector_qr.jl`: the factorisation of the whole step.

"""
"Twice is enough", read as the DGKS/Kahan-Parlett acceptance test: a unit column of the
first-pass basis is a direction only if it keeps at least this fraction of its norm through the
second `P^D`. A genuine direction keeps ~1. Roundoff that cleared the first floor collapses to the
frame's own orthogonality level, which an absolute `100 eps` floor does not reject: in a sector the
frame fills, that column is `P^D`'s cancellation noise renormalised, i.e. a unit vector INSIDE the
frame. MEASURED (dissipative A2 L=32 finite density, closure frontier sweep, dr6z): pass-1
residuals 3.0e-14 against a floor of 2.65e-14 in the filled sectors, kept by pass 2 with
`|frame'Q| = 1`; the controller's working frame absorbed them, the next selections projected
against a non-isometric frame, and the grown frame reached a defect of 14 at site 13 and 1e26 at
the root.
"""
const _REORTH_KEEP = 1 / sqrt(2)

"""
    _dd_select(frame, sketch, side, kc) -> (orthonormal_basis, backend)

Output DD projection and the two-pass thin QR: `projected = P^D sketch`,
`first_pass = qr(projected)` at the floor `100 eps max(||sketch||, ||projected||)` (the
cancellation noise `P^D` leaves when most of `sketch` lies in the frame), then
`orthonormal_basis = qr(P^D first_pass)` -- reorthogonalisation against the old frame, "twice is
enough", keeping the pivots `>= _REORTH_KEEP`. Returns `nothing` when `projected` is numerically
zero. Under SU(2) the sector blocks are not plain matrices, so the existing numerical-rank SVD
orthonormalisation (`_preselect_*` at `stol = 0`, no ranking) is used and reported as backend
`:svd_orth`, never silently.
"""
function _dd_select(frame, sketch, side::Symbol, kc::KernelCounters)
    left = side === :left
    if symmetry_mode() === :SU2
        (orthonormal_basis, _), dt, db = _measure(
            () ->
                left ? _preselect_left(frame, sketch, 0.0) : _preselect_right(frame, sketch, 0.0),
        )
        kc.t_qr += dt
        kc.b_qr += db
        kc.n_qr += 1
        orthonormal_basis === nothing || (kc.qr_rank += leg_dim(orthonormal_basis, left ? 3 : 1))
        return (orthonormal_basis, :svd_orth)
    end
    fl = left ? 3 : 1
    perp = left ? perp_component : perp_component_right
    projected, dt, db = _measure(() -> perp(frame, sketch))
    kc.t_output_dd += dt
    kc.b_output_dd += db
    nz, ny = norm(sketch), norm(projected)
    ny <= _CBE_EPS * max(nz, 1.0) && return (nothing, :householder)
    ref = Telum.inds(frame)[fl]
    tag = left ? _TAG_DD_L : _TAG_DD_R
    orthonormal_basis, dt, db = _measure(
        () -> begin
            first_pass = _thin_qr(projected, fl, ref, tag, _CBE_EPS * max(nz, ny))
            first_pass === nothing ? nothing :
            _thin_qr(perp(frame, first_pass), fl, ref, tag, _REORTH_KEEP)
        end,
    )
    kc.t_qr += dt
    kc.b_qr += db
    kc.n_qr += 1
    orthonormal_basis === nothing || (kc.qr_rank += leg_dim(orthonormal_basis, fl))
    return (orthonormal_basis, :householder)
end

# ── rank-revealing QR selection (`:rank_tail`, `rank_selection = :rrqr`) ───────────────────

"The accepted `rank_selection` values of `:rank_tail`."
const RANK_SELECTIONS = (:auto, :rrqr, :svd)

"""
    _resolve_rank_selection(rank_selection) -> :rrqr or :svd

`:auto` (the default) is the rank-revealing QR, except under SU(2): its sector blocks are not plain
matrices, so the pivoted QR does not apply and the SVD bisection is used (as `_dd_select` falls back
to `:svd_orth` there). An explicit `:rrqr` or `:svd` is returned as given.
"""
_resolve_rank_selection(rank_selection::Symbol) =
    rank_selection === :auto ? (symmetry_mode() === :SU2 ? :svd : :rrqr) : rank_selection

# `_tail_ranks` (the rank rule on the R factors' row weights) lives in `sector_qr.jl`.

"""
    _rrqr_tail_basis(frame, projected, side, allowance, cap, kc) -> (basis, count)

`:rank_tail`'s rank selection by a rank-revealing QR: one column-pivoted QR per charge sector of
the DD-projected sketch `projected` gives the tail of every rank at once ([`_tail_ranks`](@ref)),
where the SVD selection bisects over ranks with one SVD, reorthogonalisation and residual per
candidate. At most `cap` directions are kept, the fewest whose tail estimate fits `allowance` (in
residual units, the indicator's scale divided out). The kept columns pass the DD-QR second pass
against `frame` (`_REORTH_KEEP`, as in [`_dd_select`](@ref)). Abelian symmetries only.
"""
function _rrqr_tail_basis(
    frame,
    projected,
    side::Symbol,
    allowance::Float64,
    cap::Int,
    kc::KernelCounters,
)
    _require_abelian_rrqr()
    left = side === :left
    fl = left ? 3 : 1
    perp = left ? perp_component : perp_component_right
    ref = Telum.inds(frame)[fl]
    tag = left ? _TAG_DD_L : _TAG_DD_R
    numerical_floor = _CBE_EPS * norm(projected)
    basis, dt, db = _measure(
        () -> begin
            first_pass = _pivoted_qr_basis(projected, fl, ref, tag) do factorizations
                _tail_ranks(_rrqr_rank_inputs(factorizations, numerical_floor)..., allowance, cap)
            end
            first_pass === nothing ? nothing :
            _thin_qr(perp(frame, first_pass), fl, ref, tag, _REORTH_KEEP)
        end,
    )
    kc.t_qr += dt
    kc.b_qr += db
    kc.n_qr += 1
    basis === nothing || (kc.qr_rank += leg_dim(basis, fl))
    return (basis, basis === nothing ? 0 : leg_dim(basis, fl))
end

# `_rrqr_rank_inputs` and `_require_abelian_rrqr` live in `sector_qr.jl`.

"""
    _ranked_bases(frame, projected, side, rank_selection, kc) -> (rank -> basis or nothing)

The `rank` strongest directions of the DD-projected sketch `projected`, for any `rank`, through
the second pass against `frame`; each rank's basis is built once. With the rank-revealing QR
(`rank_selection` resolving to `:rrqr`, [`_resolve_rank_selection`](@ref)) every charge sector is
factorised once and the pivoted rows are taken strongest first across sectors
([`_tail_ranks`](@ref) with no allowance), so a further rank costs only its columns and the bases
are nested. `:svd` truncates an SVD of `projected` to each rank (the `rank_selection = :svd`
knob, and SU(2)). The candidate ranks of `:rank_adaptive` / `:rank_fast`, the `fixed_rank` of
`:fixed` and the controller's `cap_selection = :ranked` all come from here.
"""
function _ranked_bases(frame, projected, side::Symbol, rank_selection::Symbol, kc::KernelCounters)
    left = side === :left
    fl = left ? 3 : 1
    built = Dict{Int,Any}()
    # Build a basis once per rank, its time and allocation charged to the QR counters.
    function timed_build(build, rank)
        haskey(built, rank) && return built[rank]
        basis, dt, db = _measure(build)
        kc.t_qr += dt
        kc.b_qr += db
        built[rank] = basis
        return basis
    end
    if _resolve_rank_selection(rank_selection) === :rrqr
        _require_abelian_rrqr()
        perp = left ? perp_component : perp_component_right
        ref = Telum.inds(frame)[fl]
        tag = left ? _TAG_DD_L : _TAG_DD_R
        sectors, dt, db = _measure(() -> _sector_qr(projected, fl))
        kc.t_qr += dt
        kc.b_qr += db
        kc.n_qr += 1
        rank_inputs =
            sectors === nothing ? nothing :
            _rrqr_rank_inputs(
                [sector.factorization for sector in sectors],
                _CBE_EPS * norm(projected),
            )
        function rrqr_basis(rank)
            (rank <= 0 || sectors === nothing) && return nothing
            return timed_build(rank) do
                kept = _tail_ranks(rank_inputs..., 0.0, rank)
                first_pass = _qr_columns(projected, fl, ref, tag, sectors, kept)
                first_pass === nothing ? nothing :
                _thin_qr(perp(frame, first_pass), fl, ref, tag, _REORTH_KEEP)
            end
        end
        return rrqr_basis
    end
    legs = left ? (1, 2) : (2, 3)
    cutoff = _rank_cut(0.0, projected, norm(projected))
    function svd_basis(rank)
        rank <= 0 && return nothing
        return timed_build(rank) do
            factorization = svd(
                projected,
                legs,
                _TAG_K,
                _TAG_KR;
                Nkeep = rank,
                cutoff = cutoff,
                get_lists = true,
            )
            isempty(factorization.kept_list) ? nothing :
            left ? _reortho_left(frame, TLArray(factorization.U)) :
            _reortho_right(frame, TLArray(permutedims(factorization.U, (3, 1, 2))))
        end
    end
    return svd_basis
end

"The DD-QR backend this symmetry uses (`StepRecord.qr_backend`)."
_qr_backend() = symmetry_mode() === :SU2 ? :svd_orth : :householder
