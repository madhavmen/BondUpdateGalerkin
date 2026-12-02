# The trajectory candidates of a ranked local Krylov stage (`krylov_candidates` /
# `krylov_frontier_candidates = :trajectory`, `_krylov_enrich`): the principal directions of the
# local solution a chain converged to, by the SVD or, under the rank-revealing QR, the pivoted QR
# of its trajectory's snapshots.

"""
    _trajectory_snapshots(hessenberg, tau; state_seed = true) -> Matrix{ComplexF64}

The local solution's trajectory in the chain's basis, as a matrix `C` whose Gram `C C'` is
`int_0^1 c(s) c(s)' ds + c(1) c(1)'`, `c(s) = exp(s tau H_k) e_1`: one column per composite
Simpson node (scaled by the root of its weight, on the panels of [`_residual_integral`](@ref)) and
the endpoint `c(1)` at weight one. Normalised as [`_kry_weight`](@ref): relative to the state's own
growth `||c(1)||` for a non-unitary state seed, absolute otherwise. The spectrum's largest real
part `sigma` is shifted out of every exponential and added back per column.
"""
function _trajectory_snapshots(
    hessenberg::AbstractMatrix,
    tau::ComplexF64;
    state_seed::Bool = true,
)
    generator = tau .* hessenberg
    unitary = _is_skew(generator)
    sigma = unitary ? 0.0 : maximum(real, eigvals(generator))
    shifted = generator - sigma * I
    intervals = 2 * clamp(ceil(Int, 2 * opnorm(shifted, 1)), 8, _RESIDUAL_MAX_PANELS)
    spacing = 1.0 / intervals
    start = zeros(ComplexF64, size(generator, 1))
    start[1] = 1
    # log of the normalisation: e^sigma ||exp(shifted) e_1|| for a decaying or growing state seed
    log_end =
        unitary || !state_seed ? 0.0 :
        sigma + log(max(norm(exp(shifted) * start), floatmin(Float64)))
    propagator = exp(spacing .* shifted)
    snapshots = Matrix{ComplexF64}(undef, length(start), intervals + 2)
    # exp(s * shifted) e_1, from s = 0, propagated in place: up to 8193 nodes per chain, and a
    # fresh column (and a scaled copy) per node fed the collector (hov12kw profile)
    column, next_column = start, similar(start)
    for node = 0:intervals
        if node > 0
            mul!(next_column, propagator, column)
            column, next_column = next_column, column
        end
        simpson_weight = node == 0 || node == intervals ? 1.0 : (isodd(node) ? 4.0 : 2.0)
        log_scale = 0.5 * log(simpson_weight * spacing / 3) + node * spacing * sigma - log_end
        view(snapshots, :, node + 1) .= exp(log_scale) .* column
    end
    # `column` is exp(shifted) e_1: the endpoint at weight one
    view(snapshots, :, intervals + 2) .= exp(sigma - log_end) .* column
    return snapshots
end

"""
    _trajectory_candidates(basis, hessenberg, tau, amp, allowance; state_seed = true) -> Vector

The candidates of `krylov_candidates = :trajectory`: the principal directions of the local
solution `V_k c(s)` the chain converged to, over the step and at its end. With the SVD
`C = W S Q'` of [`_trajectory_snapshots`](@ref)'s matrix (`V_k = basis[1:k]`, `k = size(hessenberg,
1)`), candidate `j` is `amp s_j V_k w_j`, for every `amp s_j` above `allowance` (a prefilter:
`_krylov_enrich` then keeps a candidate only if its part outside the frame is above the allowance,
the per-direction rule the chain's candidates follow). Their direct sum's Gram is `V_k C C' V_k'`:
the ranked
selection then keeps the frame directions that hold the trajectory in `L2(0, 1)` and the endpoint,
each to the allowance, rather than every Krylov vector the polynomial approximation of
`exp(tau H)` passed through -- on a stiff dissipative step most of those carry decayed modes.
Under the rank-revealing QR the SVD is replaced by the pivoted QR `C P = W R`
([`_trajectory_coefficients_rrqr`](@ref)).
"""
function _trajectory_candidates(
    basis,
    hessenberg::AbstractMatrix,
    tau::ComplexF64,
    amp::Float64,
    allowance::Float64;
    state_seed::Bool = true,
)
    depth = size(hessenberg, 1)
    depth == 0 && return Any[]
    snapshots = _trajectory_snapshots(hessenberg, tau; state_seed = state_seed)
    columns =
        _uses_rrqr() ? _trajectory_coefficients_rrqr!(snapshots, amp, allowance) :
        _trajectory_coefficients_svd(snapshots, amp, allowance)
    candidates = Any[]
    for coefficients in eachcol(columns)
        combination =
            depth == 1 ? coefficients[1] * basis[1] :
            _minus_combination(
                coefficients[1] * basis[1],
                view(basis, 2:depth),
                -view(coefficients, 2:depth),
            )
        push!(candidates, _kconc(combination))
    end
    return candidates
end

"""
    _trajectory_coefficients_svd(snapshots, amp, allowance) -> Matrix

The candidates' coefficients in the chain's basis from the SVD `C = W S Q'`: column `j` is
`amp s_j w_j`, for every `amp s_j` above `allowance` (the singular values descend).
"""
function _trajectory_coefficients_svd(snapshots::AbstractMatrix, amp::Float64, allowance::Float64)
    factor = svd(snapshots)
    kept = count(value -> amp * value > allowance, factor.S)
    return factor.U[:, 1:kept] .* transpose(amp .* factor.S[1:kept])
end

"""
    _trajectory_coefficients_rrqr(snapshots, amp, allowance) -> Matrix

The candidates' coefficients from the pivoted QR `C P = W R`: the leading rows `R_r` whose weight
`amp ||R[j, :]||` is above `allowance` (the per-direction prefilter, on the pivoted rows), and the
columns of `amp W_r T'` with `R_r R_r' = T' T` (`T` the triangle of the QR of `R_r'`). Their
Gram is `amp^2 W_r R_r R_r' W_r'`: exactly the trajectory's Gram `C C'` on the kept rows' span.
"""
_trajectory_coefficients_rrqr(snapshots::AbstractMatrix, amp::Float64, allowance::Float64) =
    _trajectory_coefficients_rrqr!(copy(snapshots), amp, allowance)

# The same, factorising `snapshots` in place: `_trajectory_candidates` owns its snapshot matrix
# (up to k x 8194), whose copy for the QR was 7% of a stiff heat BUG2 step's bytes (hov14alloc).
function _trajectory_coefficients_rrqr!(
    snapshots::AbstractMatrix,
    amp::Float64,
    allowance::Float64,
)
    factor = qr!(snapshots, ColumnNorm())
    # `R` read from the packed factors: `factor.R` copies the k x 8194 triangle per access
    row_norms = sqrt.(_r_row_weights(factor))
    kept = something(findfirst(row_norm -> amp * row_norm <= allowance, row_norms), 0) - 1
    kept < 0 && (kept = length(row_norms))
    kept == 0 && return zeros(ComplexF64, size(snapshots, 1), 0)
    triangle = qr!(_r_leading_rows_adjoint(factor, kept)).R
    return amp .* (Matrix(factor.Q)[:, 1:kept] * triangle')
end
