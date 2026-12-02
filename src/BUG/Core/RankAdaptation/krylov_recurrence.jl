# The local Krylov recurrence behind `_krylov_enrich` (`krylov_enrichment.jl`, which also holds the
# constants used here): the choice of recurrence and the inner products both recurrences share.
# One recurrence per file: `krylov_lanczos.jl` (three-term, Hermitian generators only) and
# `krylov_arnoldi.jl` (full CGS2, any generator), both included right after this file.

"The local recurrences `_krylov_basis` runs; `:auto` is resolved by `cbe_bug_step!` from `hermitian`."
const KRYLOV_RECURRENCES = (:lanczos, :arnoldi)

"The local stopping weights (`DDQRExpansion(krylov_weight)`, `_kry_weight`); `:unit` is default."
const KRYLOV_WEIGHTS = (:unit, :propagated)

"""
The frame candidates of a ranked local Krylov stage (`DDQRExpansion(krylov_candidates)` for the
state's chains, `krylov_frontier_candidates` for the closure frontiers'; [`_krylov_enrich`](@ref)):
`:chain` (default) the chain's own vectors at their weights,
`:trajectory` the principal directions of the local solution the chain converged to
([`_trajectory_candidates`](@ref)).
"""
const KRYLOV_CANDIDATES = (:chain, :trajectory)

"""
Whether the newest direction `v_{k+1}` of a chain waits one step for its weight: under
`weight_rule = :propagated` while `tau H_k` is not skew-Hermitian (`_kry_weight`'s propagated
estimate needs `H_{k+1}`). A unitary step is scored at once, exactly as under `:unit`.
"""
_defers_weight(weight_rule::Symbol, Hm::Matrix{ComplexF64}, krylov_step::Int, tau::ComplexF64) =
    weight_rule === :propagated && !_is_skew(tau .* Hm[1:krylov_step, 1:krylov_step])

"""
    _score_pending_at_depth!(weights, basis, Hm, tau, allowance, score; maxdepth, amp, state_seed,
                             fixed_depth) -> Union{Bool,Nothing}

The direction `basis[end]` a chain left waiting (`_defers_weight`) when it reached `maxdepth`: its
`H_{maxdepth+1}` was never formed, so it is scored by the unit weight, which bounds the propagated
one, and `score` still sees it. Returns `_krylov_stop`'s `closed`, or `nothing` when `score`
reports the work ceiling (capped).
"""
function _score_pending_at_depth!(
    weights::Vector{Float64},
    basis,
    Hm::Matrix{ComplexF64},
    tau::ComplexF64,
    allowance::Float64,
    score;
    maxdepth::Int,
    amp::Float64,
    state_seed::Bool,
    fixed_depth::Int,
)
    weight = amp * _kry_weight(Hm, maxdepth, tau; state_seed = state_seed)
    push!(weights, weight)
    score(basis[end], weight, maxdepth == 1) || return nothing
    return last(_krylov_stop(weight, allowance, maxdepth, fixed_depth))
end

"The step the local chains weigh over: `tau = 0` asks the unit-time closure question, as
`basis_allocation` does."
_unit_time(tau::ComplexF64) = iszero(tau) ? one(tau) : tau

# The recurrence runs on the local tensors and, for the matrix tests, on plain vectors.
_kinner(left_vector, right_vector) = tensor_inner(left_vector, right_vector)
_kinner(left_vector::Vector{<:Number}, right_vector::Vector{<:Number}) =
    dot(left_vector, right_vector)
_kconc(vector) = TLArray(vector)
_kconc(vector::Vector{<:Number}) = vector

"""
    _krylov_basis(seed, applyH, tau, allowance, score; maxdepth, amp, state_seed, recurrence,
                  fixed_depth, rebase) -> (basis, weights, n_h1, closed, capped, hessenberg)

The local Krylov recurrence of the frame steps from `seed / ||seed||`: Lanczos
([`_lanczos_chain`](@ref)) or Arnoldi ([`_arnoldi_chain`](@ref)), by `recurrence`. Both weigh each
new direction by its residual integral over the step and offer it to `score(direction, weight,
first) -> fits` (`first` = Test C's direction); `false` stops the search as capped. `basis[1]` is
the solve's input `seed / ||seed||`, the last vector the active frontier. `fixed_depth = 0` stops
once a direction's weight is within `allowance` (the adaptive stop); `> 0` runs that many steps.
`hessenberg` is the projection `H_k` (`k = n_h1`) onto `basis[1:k]`, every column complete.
A `rebase` (the chain's space grows while it runs) always runs Arnoldi: the three-term recurrence
holds only for one fixed operator.
"""
function _krylov_basis(
    seed,
    applyH,
    tau::ComplexF64,
    allowance::Float64,
    score;
    maxdepth::Int = _KRY_MAXDEPTH,
    amp::Float64 = 1.0,
    state_seed::Bool = true,
    recurrence::Symbol = :arnoldi,
    fixed_depth::Int = 0,
    rebase = nothing,
    weight_rule::Symbol = :unit,
    periodic_reorth::Bool = true,
)
    recurrence in KRYLOV_RECURRENCES ||
        throw(ArgumentError("unknown local Krylov recurrence: $recurrence"))
    weight_rule in KRYLOV_WEIGHTS ||
        throw(ArgumentError("unknown local Krylov weight: $weight_rule"))
    0 <= fixed_depth <= maxdepth || throw(ArgumentError("fixed_depth must be in 0:maxdepth"))
    seed_norm = norm(seed)
    teff = _unit_time(tau)
    seed_norm > 0 || return (
        basis = Any[],
        weights = Float64[],
        n_h1 = 0,
        closed = true,
        capped = false,
        hessenberg = zeros(ComplexF64, 0, 0),
    )
    unit_seed = _kconc((1.0 / seed_norm) * seed)
    rebase === nothing || return _arnoldi_chain(
        unit_seed,
        applyH,
        teff,
        allowance,
        score;
        maxdepth = maxdepth,
        amp = amp,
        state_seed = state_seed,
        fixed_depth = fixed_depth,
        rebase = rebase,
        weight_rule = weight_rule,
    )
    recurrence === :lanczos && return _lanczos_chain(
        unit_seed,
        applyH,
        teff,
        allowance,
        score;
        maxdepth = maxdepth,
        amp = amp,
        state_seed = state_seed,
        fixed_depth = fixed_depth,
        weight_rule = weight_rule,
        periodic_reorth = periodic_reorth,
    )
    return _arnoldi_chain(
        unit_seed,
        applyH,
        teff,
        allowance,
        score;
        maxdepth = maxdepth,
        amp = amp,
        state_seed = state_seed,
        fixed_depth = fixed_depth,
        weight_rule = weight_rule,
    )
end

"""
    _krylov_stop(weight, allowance, step, fixed_depth) -> (stop, closed)

The stopping rule both recurrences share. Adaptive (`fixed_depth = 0`): stop, closed, once the new
direction's weight is within `allowance`. Fixed depth: stop at `step == fixed_depth`, closed only
if the weight is within `allowance` there -- a fixed depth never claims a tolerance it missed.
"""
function _krylov_stop(weight::Float64, allowance::Float64, step::Int, fixed_depth::Int)
    fixed_depth > 0 && return (step >= fixed_depth, step >= fixed_depth && weight <= allowance)
    return (weight <= allowance, weight <= allowance)
end
