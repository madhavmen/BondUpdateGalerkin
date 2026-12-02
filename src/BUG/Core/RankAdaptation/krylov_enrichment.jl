# The half-sweep Krylov step: the Krylov weight (a residual integral), the frame extension,
# `_krylov_enrich`, and the ledger fold after it. The local recurrence it
# drives (`_krylov_basis`) is in `krylov_recurrence.jl`, included right after this file.

# ── THE HALF-SWEEP KRYLOV step OF `cbe_bug_step!` (Tests C and D) ───────────────────────────

# Bond tags of the left (`W`) and right (`Z`) Krylov frames at bond `bond`.
_tagW(bond::Int) = "cbeW,$bond"
_tagZ(bond::Int) = "cbeZ,$bond"

# The residual below which the Krylov space has genuinely CLOSED -- an invariant subspace, not a
# convergence judgement -- relative to `||H v||` once that exceeds one (`_krylov_breakdown`).
const _KRY_BREAKDOWN = 1e-13

# ── step 3: residual-driven K/L Krylov enrichment (Tests C and D) ──
# Krylov vectors live on one-site tensors, but the projector `I - QQ'` acts on the frame (an
# isometry on `(link, site)`): a vector adds only through the part of its local range the frame
# lacks. `_krylov_enrich`'s `start_frame` is the CBE output `U_ex`, so old directions are kept
# verbatim; the seed `K_ex` already lies in `U_old`.

const _TAG_K, _TAG_KR = "cbeK,L", "cbeK,R"

"Safety bound on the adaptive Krylov depth. Reaching it with weight left is REPORTED, not hidden."
const _KRY_MAXDEPTH = 64

# The root solve's Krylov basis per substep. A NUMERICAL cap, not an
# accuracy one: `substeps = 0` splits `tau` whenever this basis cannot reach `tol_expv`.
const _ROOT_MAXITER = 30

# Relative Hermitian part of `tau*H_k` below which the Krylov propagator counts as unitary: CGS2
# leaves a Hermitian generator's Hessenberg Hermitian to ~1e-15, and a loss term far below this
# gives the same weight in both branches anyway.
const _KRY_SKEW_TOL = 1e-12

"Most Simpson panels of one residual integral (a numerical cap: `2 x 4096` nodes)."
const _RESIDUAL_MAX_PANELS = 4096

"""
    _kry_weight(Hm, krylov_step, tau; state_seed = true, propagated = false) -> Float64

The weight the newest Krylov vector `v_{k+1}` carries in `exp(tau*H) v_1`, from the Arnoldi
Hessenberg `Hm` after `k = krylov_step` steps, and so the closure test: below the allowance, no
later direction matters more. With `f(s) = [exp(s tau H_k)]_{k,1}` and `beta_k = Hm[k+1, k]` it is
the residual integral `|tau| beta_k int_0^1 |f(s)| ds`, the variation-of-constants bound on
`||exp(tau A) v_1 - V_k exp(tau H_k) e_1||` for a unitary propagator. Saad's scalar
`|tau beta_k int_0^1 f(s) ds|` is never larger, and cancels when `f` turns its phase over the step:
`A = -i[2pi 1; 1 0]`, `v = e1`, `tau = 1` gives it 4e-17 against a true error of 0.155.

Three normalisations: absolute for a unitary propagator and for a closure frontier
(`state_seed = false`), relative to the state's own growth `||exp(tau H_k) e_1||` for the state's
seed. The propagator is unitary when `tau*H_k` is skew-Hermitian, not whenever `real(tau) == 0`: a
no-jump generator `H - (i/2)Q` at `tau = -im*dt` contracts, and its weight must be relative to the
decayed state, not to the start norm. A closure frontier is not the state: it decays under the
shifted generator, so dividing by its own growth would inflate its directions by `e^{dbeta h11}`.

The integral is [`_residual_integral`](@ref)'s.

`propagated = true` (`krylov_weight = :propagated`; `Hm` must hold `H_{k+1}`, the next step's
diagonal and column included): the error is `tau beta_k int_0^1 exp((1-s) tau A) v_{k+1} f(s) ds`,
and the propagation `||exp((1-s) tau A) v_{k+1}||` that the bound above takes as 1 is estimated by
`||exp((1-s) tau H_{k+1}) e_{k+1}||`, capped at 1. A skew-Hermitian `tau H_{k+1}` keeps the bound
1. An estimate, not a bound, and an optimistic one on stiff dissipative steps: `K_{k+1}` misses the
slow modes `v_{k+1}` carries, so its Galerkin propagation decays too fast. On a dense 1D heat
Laplacian (`test_krylov_weights.jl`, `||tau A|| = 80..2000`) it falls 1.2-80x below the true error,
while the true propagation factor would give 1.0-1.1x of it. Hence `:unit` stays the default.
"""
function _kry_weight(
    Hm::Matrix{ComplexF64},
    krylov_step::Int,
    tau::ComplexF64;
    state_seed::Bool = true,
    propagated::Bool = false,
)
    beta = abs(Hm[krylov_step+1, krylov_step])
    beta == 0 && return 0.0
    # `propagated`: the defect direction v_{k+1} is carried by tau H_{k+1}, which needs its
    # diagonal (the next step's); a unitary propagator keeps the exact bound 1
    next_generator = propagated ? tau .* Hm[1:(krylov_step+1), 1:(krylov_step+1)] : nothing
    next_generator !== nothing && _is_skew(next_generator) && (next_generator = nothing)
    # |f(s)| is the last entry of exp(s tau H_k) e_1; the defect it leaves carries beta_k
    return beta * _residual_integral(
        krylov_step,
        Hm[1:krylov_step, 1:krylov_step],
        tau;
        state_seed = state_seed,
        propagation_generator = next_generator,
    )
end

"""
    _entry_magnitudes(spectrum, shifted, sigma, tau, spacing, intervals, entry)
        -> (magnitudes, final_norm)

`|[exp(j spacing shifted) e_1]_entry|` for `j = 0..intervals`, and `||exp(intervals spacing shifted)
e_1||`, where `shifted = tau operator - sigma I`. A Hermitian `operator` (every Lanczos chain; its
`spectrum = _hermitian_spectrum(operator)`, else `nothing`) is
evaluated in its eigenbasis, `exp(s shifted) e_1 = Q exp(s (tau Lambda - sigma)) Q' e_1`: O(k) per
node and no matrix exponential, where repeated products with `exp(spacing shifted)` cost O(k^2)
per node and allocated a column each (22% of a stiff heat step, hov11rrqr profile: up to 8193
nodes per weight, one weight per chain step). The two agree to rounding. Otherwise (Arnoldi's
Hessenberg) the products are kept, into two reused columns, with unchanged arithmetic.
"""
function _entry_magnitudes(
    spectrum::Union{Nothing,Eigen},
    shifted::AbstractMatrix,
    sigma::Real,
    tau::ComplexF64,
    spacing::Float64,
    intervals::Int,
    entry::Int,
)
    magnitudes = Vector{Float64}(undef, intervals + 1)
    if spectrum !== nothing
        # the modes exp(s (tau lambda_j - sigma)) (Q' e_1)_j; Re(tau lambda_j - sigma) <= 0
        growth = exp.(spacing .* (tau .* spectrum.values .- sigma))
        # complex even for a real (tridiagonal) eigenbasis: `growth` is complex
        modes = Vector{ComplexF64}(conj.(spectrum.vectors[1, :]))
        readout = spectrum.vectors[entry, :]
        for node = 0:intervals
            node > 0 && (modes .*= growth)
            magnitudes[node+1] = abs(transpose(readout) * modes)
        end
        return magnitudes, norm(modes)                    # Q is unitary
    end
    propagator = exp(spacing .* shifted)
    column = zeros(ComplexF64, size(shifted, 1))          # exp(s * shifted) e_1, from s = 0
    column[1] = 1
    next_column = similar(column)
    for node = 0:intervals
        if node > 0
            mul!(next_column, propagator, column)
            column, next_column = next_column, column
        end
        magnitudes[node+1] = abs(column[entry])
    end
    return magnitudes, norm(column)
end

"""
    _hermitian_spectrum(operator) -> Eigen or nothing

The eigenpairs of a Hermitian projected operator, `nothing` for any other. A Lanczos `H_k` is real
symmetric tridiagonal: its eigenpairs come from the tridiagonal (LAPACK `stegr`, real arithmetic,
O(k^2)), where the dense complex Hermitian solve (`syevr`, O(k^3), redone at every chain step) was
5.6% of a stiff heat BUG2 step (hov16pr profile). The two agree to rounding. Any other Hermitian
operator (Arnoldi's projection of a Hermitian generator) keeps the dense solve, in place on its
private copy.
"""
function _hermitian_spectrum(operator::AbstractMatrix)
    ishermitian(operator) || return nothing
    # `isbanded` is not exported by LinearAlgebra
    if isreal(operator) && LinearAlgebra.isbanded(operator, -1, 1)
        return eigen(SymTridiagonal(real(diag(operator)), real(diag(operator, 1))))
    end
    return eigen!(Hermitian(Matrix{ComplexF64}(operator)))
end

"Whether `generator` (`tau` times a projected operator) is skew-Hermitian: a unitary propagator."
_is_skew(generator::AbstractMatrix) =
    norm(generator + generator') <= _KRY_SKEW_TOL * norm(generator)

"""
    _log_propagation(shifted, sigma, spacing, intervals) -> Vector{Float64}

`min(0, log ||exp(t (shifted + sigma)) e_last||)` at `t = j spacing`, `j = 0..intervals`: the
Krylov estimate of how a defect along the newest basis vector `e_last` is carried over time `t`,
never above the unit bound. `shifted` has its spectrum's largest real part `sigma` removed, so
nothing overflows; the log adds `t sigma` back.
"""
function _log_propagation(shifted::AbstractMatrix, sigma::Real, spacing::Float64, intervals::Int)
    propagator = exp(spacing .* shifted)
    column = zeros(ComplexF64, size(shifted, 1))
    column[end] = 1
    next_column = similar(column)
    log_norms = Vector{Float64}(undef, intervals + 1)
    for node = 0:intervals
        if node > 0
            mul!(next_column, propagator, column)
            column, next_column = next_column, column
        end
        magnitude = norm(column)
        log_norms[node+1] =
            magnitude == 0 ? -Inf : min(0.0, log(magnitude) + node * spacing * sigma)
    end
    return log_norms
end
# currently exporing different stopping critera for krylov step
"""
    _residual_integral(entry, operator, tau; state_seed = true,
                       propagation_generator = nothing) -> Float64

`|tau| int_0^1 |[exp(s M) e_1]_entry| ds` for `M = tau operator` (`operator` a projected operator),
in the normalisations of [`_kry_weight`](@ref): absolute for a unitary propagator and for a closure
frontier, relative to the state's own growth `||exp(M) e_1||` for the state's seed. The column
`exp(s M) e_1` is sampled by [`_entry_magnitudes`](@ref).
`propagation_generator = M_next` multiplies the integrand by the estimate
`min(1, ||exp((1-s) M_next) e_last||)` ([`_log_propagation`](@ref)) of how the defect born at `s`
is carried to the step's end.

Composite Simpson on an even number of intervals with `||M - sigma||_1 / intervals <= 1/4`, so the
phase is resolved; `sigma` is the largest real part of `M`'s spectrum (0 when unitary), the
integrand is evaluated on `exp(s (M - sigma))` so no exponential overflows, and the sum is taken
in log space.
"""
function _residual_integral(
    entry::Int,
    operator::AbstractMatrix,
    tau::ComplexF64;
    state_seed::Bool = true,
    propagation_generator::Union{Nothing,AbstractMatrix} = nothing,
)
    generator = tau .* operator
    unitary = _is_skew(generator)
    # a Hermitian operator's eigenpairs serve both the shift and the sampling: no general
    # eigensolve of the generator (4% of a stiff heat BUG2 step, hov13sum2)
    spectrum = _hermitian_spectrum(operator)
    sigma =
        unitary ? 0.0 :
        spectrum === nothing ? maximum(real, eigvals(generator)) :
        maximum(real, tau .* spectrum.values)
    shifted = generator - sigma * I
    intervals = 2 * clamp(ceil(Int, 2 * opnorm(shifted, 1)), 8, _RESIDUAL_MAX_PANELS)
    # `propagation_generator` (`krylov_weight = :propagated`): the defect born at `s` is carried
    # to the end of the step by the Krylov estimate ||exp((1 - s) M_next) e_last|| (at most 1)
    # instead of by the bound 1; the panels then resolve both generators
    log_propagation = nothing
    if propagation_generator !== nothing
        next_sigma = maximum(real, eigvals(propagation_generator))
        next_shifted = propagation_generator - next_sigma * I
        intervals = max(
            intervals,
            2 * clamp(ceil(Int, 2 * opnorm(next_shifted, 1)), 8, _RESIDUAL_MAX_PANELS),
        )
        log_propagation =
            _log_propagation(next_shifted, next_sigma, 1.0 / intervals, intervals)
    end
    spacing = 1.0 / intervals
    magnitudes, final_norm =
        _entry_magnitudes(spectrum, shifted, sigma, tau, spacing, intervals, entry)
    log_terms = Vector{Float64}(undef, intervals + 1)
    for node = 0:intervals
        simpson_weight = node == 0 || node == intervals ? 1.0 : (isodd(node) ? 4.0 : 2.0)
        magnitude = magnitudes[node+1]
        # the defect at s: e^{s sigma} |[exp(s shifted) e_1]_entry|, weighted by Simpson's rule
        log_terms[node+1] =
            magnitude == 0 ? -Inf :
            log(simpson_weight * spacing / 3 * magnitude) + node * spacing * sigma
        # carried over the remaining time 1 - s
        log_propagation === nothing || (log_terms[node+1] += log_propagation[intervals-node+1])
    end
    peak = maximum(log_terms)
    peak == -Inf && return 0.0
    log_weight = log(abs(tau)) + peak + log(sum(exp(term - peak) for term in log_terms))
    (unitary || !state_seed) && return exp(log_weight)
    # the state's own seed: relative to its growth ||exp(M) e_1|| = e^sigma ||exp(shifted) e_1||
    return exp(log_weight - sigma - log(max(final_norm, floatmin(Float64))))
end

"""
    _extend_frame(frame, residual, direction, side, weight, allowance; room)
        -> (frame, n_added, fits)

Append to `frame` the local directions of `residual = (I - QQ') direction` (`Q` = `frame`) that
the allowance requires: the smallest number whose weighted discarded tail `weight * sqrt(sum s^2)`
fits (Test A's rule, `_tail_rank`). Under the rank-revealing QR the directions are the pivoted
QR's columns, strongest first across charge sectors, and the tail is the exact weight of the
dropped `R` rows (`_exact_tail_ranks`); otherwise they are the block SVD's. Either is cut only at
the numerical floor `_rank_cut`, and re-orthogonalised against `frame` before the direct sum --
the same guard `dd_cbe_expand` applies to its own appended block (`_cap_to_local_room`).

`room` is what the work ceiling still allows on the frame leg: at most that many are
appended, and `fits = false` reports that the allowance needed more.
"""
function _extend_frame(
    frame,
    residual,
    direction,
    side::Symbol,
    weight::Float64,
    allowance::Float64;
    room::Int = typemax(Int),
)
    cut = _rank_cut(0.0, direction, norm(residual))
    raw_block, keep_rank, tail =
        _uses_rrqr() ? _ranked_columns_rrqr(frame, residual, side, weight, allowance, room, cut) :
        _ranked_columns_svd(residual, side, weight, allowance, room, cut)
    fits = tail <= allowance
    keep_rank == 0 && return (frame, 0, fits)
    new_block =
        side === :left ? _reortho_left(frame, raw_block) : _reortho_right(frame, raw_block)
    # roundoff in a saturated sector must not become a column (`_cap_to_local_room`)
    new_block = _cap_to_local_room(frame, new_block, side)
    new_block === nothing && return (frame, 0, fits)
    fl = side === :left ? 3 : 1
    # Direct sum on the frame leg, the new block relabelled with the frame's own bond tag.
    grown_frame =
        TLArray(oplus([frame, TLArray(setitag(new_block, fl, Telum.inds(frame)[fl].itags))], (fl,)))
    return (_check_frame(grown_frame, side, "_extend_frame"), leg_dim(new_block, fl), fits)
end

"""
    _ranked_columns_svd(residual, side, weight, allowance, room, cut) -> (block, keep_rank, tail)

[`_extend_frame`](@ref)'s selection by one block SVD: Test A's rank decided inside it (`rank_rule`:
the result is that of a second SVD at `Nkeep = keep_rank`; at least one value is assembled,
unused when the rank is 0). `block` carries the new leg where the frame does (last on a left
frame, first on a right one).
"""
function _ranked_columns_svd(residual, side::Symbol, weight, allowance, room::Int, cut)
    # The legs `svd` keeps on its `U`: the frame's (link, site) pair.
    legs = side === :left ? (1, 2) : (2, 3)
    rank_and_tail = Ref((0, 0.0))
    function tail_rule(kept_list, trunc_list)
        rank_and_tail[] = _tail_rank(
            kept_list,
            weight,
            allowance,
            min(length(kept_list), room);
            base = _sq_weight(trunc_list),
        )
        return max(first(rank_and_tail[]), 1)
    end
    res = svd(residual, legs, _TAG_K, _TAG_KR; cutoff = cut, rank_rule = tail_rule)
    keep_rank, tail = rank_and_tail[]
    # A right frame carries its bond leg first, so the SVD's new leg moves to the front.
    block = side === :left ? TLArray(res.U) : TLArray(permutedims(res.U, (3, 1, 2)))
    return block, keep_rank, tail
end

"""
    _ranked_columns_rrqr(frame, residual, side, weight, allowance, room, cut)
        -> (block, keep_rank, tail)

[`_extend_frame`](@ref)'s selection by the sectorwise pivoted QR of `residual`: the fewest columns,
strongest first across sectors, whose exact weighted tail fits `allowance` (at most `room`, only
pivots above `cut` times the largest), the new leg built in `frame`'s arrow convention.
"""
function _ranked_columns_rrqr(frame, residual, side::Symbol, weight, allowance, room::Int, cut)
    fl = side === :left ? 3 : 1
    selection = Ref((Int[], 0.0))
    function tail_ranks(factorizations)
        selection[] = _exact_tail_ranks(
            factorizations,
            weight,
            allowance,
            room;
            floor = cut * _largest_pivot(factorizations),
        )
        return first(selection[])
    end
    split = _qr_split(
        residual,
        fl,
        _TAG_K;
        ranks = tail_ranks,
        ref = Telum.inds(frame)[fl],
        carry = false,
    )
    ranks, tail = selection[]
    split === nothing && return nothing, 0, tail
    return split.isometry, sum(ranks; init = 0), tail
end

"""
    _append_ranked(frame, candidates, side, allowance, workcap) -> (frame, n_added, fits)

The ranked selection of one local Krylov step (`alloc.krylov_rank > 0`). `candidates` are the
weighted residuals `weight * (I - QQ') v_k` of every direction the chain found above the allowance,
all outside the same `frame`. One SVD of their direct sum ranks the local directions by their weight
in the step, and the fewest top ones whose discarded tail fits `allowance` join the frame. The
sequential rule instead appends each vector's own directions in chain order, each against its own
allowance, until the work ceiling stops it; on a nonlocal generator that fills the step frame to
the ceiling, far above the rank the step keeps. `fits = false`: the work ceiling cut the selection
with more than `allowance` left.
"""
function _append_ranked(frame, candidates, side::Symbol, allowance::Float64, workcap::Int)
    isempty(candidates) && return (frame, 0, true)
    fl = side === :left ? 3 : 1
    room = workcap > 0 ? workcap - leg_dim(frame, fl) : typemax(Int)
    # the residuals' own bond leg (to the rest of the chain) is the leg the block is summed over
    block = length(candidates) == 1 ? candidates[1] : TLArray(oplus(candidates, (fl,)))
    room <= 0 && return (frame, 0, norm(block) <= allowance)
    # the weights are folded into the block, so the tail rule runs at weight 1
    return _extend_frame(frame, block, block, side, 1.0, allowance; room = room)
end

"""
    _krylov_enrich(seed, applyH, start_frame, side, tau, alloc; workcap = 0,
                   maxdepth = _KRY_MAXDEPTH, amp = 1.0, state_seed = true)
        -> (frame, stats)

Grow the frame `start_frame` by the Krylov directions of `applyH` from `seed` that the step needs.
Each direction is scored by `weight * ||(I - QQ') v_k||` (`Q` the frame so far): `eta_1` is Test C,
`eta_{k>=2}` Test D. Scores above `alloc.krylov` are appended. A small `eta_1` is not a stop
(`H e1 = e2`, `H e2 = e1 + e3` with `start_frame = [e1, e2]`). `capped` with `met = false` means
the work ceiling or depth bound stopped the search with weight left. `amp` is the seed's norm
relative to the state. `stats.basis` and `stats.weights` are the Arnoldi vectors and their
weights, the last vector the active frontier.

`alloc.krylov_rank > 0` ranks instead of appending in chain order: every direction above the
allowance is only collected while the chain runs (the closure test is unchanged), and
[`_append_ranked`](@ref) keeps the top ones within `alloc.krylov_rank` at the end.

`expand_direction(frame, lifted) -> (frame, n_added)`, when given, is the bond's CBE run on one
Krylov direction (`expands_krylov_directions`). It is called for every scored direction (`v_2`
on; the seed is the state, whose CBE the bond already ran) whose weight exceeds `alloc.krylov`. `lifted = weight * ||seed|| * v_k` is the direction at its
size in the step, so the CBE's residual test reads it on the state's own scale. The chain's
operator is not touched: the CBE grows only the frame, never the opposite isometry the one-site
operator was built on, so the Lanczos and Arnoldi recurrences stay exact.

`rebase`, when given, feeds the CBE forward (`forwards_krylov_directions`): each CBE also grows
the opposite isometry by its partner, and before the next Krylov step the chain's vectors are
embedded in the grown bond space and its operator rebuilt there ([`_arnoldi_chain`](@ref), which
then always runs). So the next direction comes from the space the last CBE found.

With the ranked rule and `expand_direction` together, the CBE grows the frame inside the chain and
the ranked rule only collects; at the end every candidate is projected out of the frame the CBE
grew (a candidate measured before a later CBE may overlap its directions), and the ranked
selection appends to that frame. Without a CBE the frame stays `start_frame` and the candidates
are already outside it.

`candidate_rule = :trajectory` (`DDQRExpansion(krylov_candidates)`; ranked stages of the state's
own chains, `state_seed = true`) runs the same chain with the same stop and Tests C/D, but offers
the ranked selection the principal directions of the local solution it converged to
([`_trajectory_candidates`](@ref)), projected out of the final frame and kept above the
allowance, instead of its vectors. `frontier_candidate_rule` (`krylov_frontier_candidates`) makes
the same choice for a closure frontier's chain (`state_seed = false`): the frontier's local
evolution over the step, in the absolute normalisation of its weights. `:chain` is bitwise the
rule above.
"""
function _krylov_enrich(
    seed,
    applyH,
    start_frame,
    side::Symbol,
    tau::ComplexF64,
    alloc::BasisAllocation;
    workcap::Int = 0,
    maxdepth::Int = _KRY_MAXDEPTH,
    amp::Float64 = 1.0,
    state_seed::Bool = true,
    recurrence::Symbol = :arnoldi,
    fixed_depth::Int = 0,
    expand_direction = nothing,
    rebase = nothing,
    weight_rule::Symbol = :unit,
    candidate_rule::Symbol = :chain,
    frontier_candidate_rule::Symbol = :chain,
    periodic_reorth::Bool = true,
)
    side in (:left, :right) || throw(ArgumentError("side must be :left or :right"))
    for rule in (candidate_rule, frontier_candidate_rule)
        rule in KRYLOV_CANDIDATES ||
            throw(ArgumentError("unknown local Krylov candidates: $rule"))
    end
    perp = side === :left ? perp_component : perp_component_right
    fl = side === :left ? 3 : 1
    allow = alloc.krylov
    ranked = alloc.krylov_rank > 0
    # a ranked stage takes the trajectory's directions after the chain: the state's chains by
    # `candidate_rule`, a closure frontier's (`state_seed = false`) by `frontier_candidate_rule`
    trajectory =
        ranked && (state_seed ? candidate_rule : frontier_candidate_rule) === :trajectory
    # the ranked rule's collected residuals, and how many came from Test D directions
    candidates, n_test_d_candidates = Any[], 0
    frame = start_frame
    eta_c, eta_d, added, added_d = 0.0, 0.0, 0, 0
    # the directions the per-direction CBE appended, and how many directions it was run on
    added_cbe, cbe_calls = 0, 0
    seed_norm = norm(seed)
    # Tests C/D on one direction, growing `frame` in place; false = capped.
    function test_direction(direction, weight, first::Bool)
        residual = TLArray(perp(frame, direction))
        eta = weight * norm(residual)
        first ? (eta_c = eta) : (eta_d = max(eta_d, eta))
        eta > allow || return true
        if ranked
            # only the in-chain CBE grows `frame` here; the ranking happens after the chain
            trajectory || push!(candidates, TLArray(weight * residual))
            first || (n_test_d_candidates += 1)
            return true
        end
        # The ceiling bounds the frame WIDTH, not the number of extensions: a block may not carry
        # the frame past it either.
        room = workcap > 0 ? workcap - leg_dim(frame, fl) : typemax(Int)
        room <= 0 && return false
        frame, nadd, fits =
            _extend_frame(frame, residual, direction, side, weight, allow; room = room)
        added += nadd
        first || (added_d += nadd)
        return fits
    end
    # Test C/D, then (krylov_cbe) the CBE of the direction's own two-site action. The chain never
    # scores its seed (the state, whose CBE the bond already ran): `first` is v_2.
    function score(direction, weight, first::Bool)
        fits = test_direction(direction, weight, first)
        if fits && expand_direction !== nothing && weight > allow
            frame, n_cbe = expand_direction(frame, TLArray((weight * seed_norm) * direction))
            added += n_cbe
            first || (added_d += n_cbe)
            added_cbe += n_cbe
            cbe_calls += 1
        end
        return fits
    end
    kb = _krylov_basis(
        seed,
        applyH,
        tau,
        alloc.krylov,
        score;
        maxdepth = maxdepth,
        amp = amp,
        state_seed = state_seed,
        recurrence = recurrence,
        fixed_depth = fixed_depth,
        rebase = rebase,
        weight_rule = weight_rule,
        periodic_reorth = periodic_reorth,
    )
    capped = kb.capped
    # the trajectory's directions lie in the chain's span, not outside the frame: projected below
    trajectory && (
        candidates = _trajectory_candidates(
            kb.basis,
            kb.hessenberg,
            _unit_time(tau),
            amp,
            allow;
            state_seed = state_seed,
        )
    )
    # increase the frame with augmented state
    if ranked
        # Measured against the frame the in-chain CBE grew, not the frame each candidate saw.
        pool =
            frame === start_frame && !trajectory ? candidates :
            [TLArray(perp(frame, candidate)) for candidate in candidates]
        # a trajectory direction joins only through its part outside the frame, and only above
        # the allowance -- the chain's per-direction rule (`eta > allow`); a frame that already
        # spans the local space leaves none
        trajectory && filter!(residual -> norm(residual) > allow, pool)
        frame, ranked_added, fits = _append_ranked(frame, pool, side, alloc.krylov_rank, workcap)
        # `added` and `added_d` hold only the in-chain CBE's directions so far
        added += ranked_added
        n_test_d_candidates > 0 && (added_d += ranked_added)
        capped |= !fits
    end
    return (
        frame,
        (
            eta_c = eta_c,
            eta_d = eta_d,
            added = added,
            n_h1 = kb.n_h1,
            d_after_c = eta_c <= alloc.krylov && added_d > 0,
            capped = capped,
            met = kb.closed && !capped,
            basis = kb.basis,
            weights = kb.weights,
            added_cbe = added_cbe,
            cbe_calls = cbe_calls,
        ),
    )
end

"Fold one `_krylov_enrich` verdict into the step ledger's Krylov diagnostics."
function _record_krylov!(ledger::Union{Nothing,AdaptiveLedger}, st, alloc::BasisAllocation)
    ledger === nothing && return nothing
    ledger.max_krylov_c = max(ledger.max_krylov_c, st.eta_c)
    ledger.max_krylov_d = max(ledger.max_krylov_d, st.eta_d)
    ledger.max_krylov = max(ledger.max_krylov, st.eta_c, st.eta_d)
    ledger.n_krylov += st.added
    ledger.n_h1 += st.n_h1
    st.eta_c <= alloc.krylov && (ledger.n_c_pass += 1)
    st.d_after_c && (ledger.n_d_after_c += 1)
    st.capped && (ledger.workcap_reached = true)
    st.met || _unmet!(ledger, :krylov)
    return nothing
end
