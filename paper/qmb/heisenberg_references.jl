# References and states for the Heisenberg local quench (paper/qmb/heisenberg_dynamics.jl).
#
#   H = sum_{i<j} J[i,j] S_i . S_j,   S . S = (S+S- + S-S+)/2 + Sz Sz,   open chain, spin 1/2
#
#   nn         J[i,i+1] = 1                                (the isotropic Heisenberg chain)
#   power law  J[i,i+1] = 1, J[i,j] = lr_strength |i-j|^-alpha for |i-j| >= 2
#
# The CUT-AND-JOIN local quench (SU(2)-invariant replacement of the domain wall, which has no
# SU(2) form): the start is the ground state of H with every coupling across the middle cut set to
# zero -- the product of the two half-chain ground states, each a singlet, so the start is a total
# singlet -- and it is evolved with the full H. Entanglement across the middle grows slowly
# (logarithmically for the nearest-neighbour chain) from zero, as after a domain-wall quench.
#
# Everything here is built from the coupling matrix on paper, never from the MPO:
#   - `sparse_heisenberg`: the 2^L Hamiltonian from bit patterns (site 1 = most significant bit,
#     local index 1 = up = bit 0, the ordering of test/common/dense_reference.jl);
#   - `ed_cut_quench`: the half-chain ground states by dense diagonalisation, their product, its
#     evolution by Lanczos exponentials on the full space, and the bond energies / middle entropy;
#   - `yoshida_tdvp2_step!`: two-site TDVP (Baselines, independent of the BUG step) composed as
#     Yoshida's triple jump. Kept for the record, NOT used as the reference: fourth order only for a
#     time-symmetric base step, and pzval 18422027 measured its dt / 2dt distance (1.2e-5, L = 12)
#     above plain TDVP2's; the driver extrapolates plain TDVP2 instead (heisenberg_dynamics.jl).

using LinearAlgebra, SparseArrays, Printf
import Telum: TLArray
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.Baselines: tdvp2_step!

"The coupling matrix (strict upper triangle) of a model: `nn` or the power law of exponent `alpha`."
function heisenberg_couplings(chain_length::Int, model::AbstractString; alpha::Real = Inf, lr_strength::Real = 1.0)
    couplings = zeros(Float64, chain_length, chain_length)
    for left = 1:(chain_length-1), right = (left+1):chain_length
        distance = right - left
        if distance == 1
            couplings[left, right] = 1.0
        elseif model == "power_law"
            couplings[left, right] = lr_strength * distance^(-Float64(alpha))
        end
    end
    model in ("nn", "power_law") || error("unknown Heisenberg model $model (nn | power_law)")
    return couplings
end

"The couplings with every pair across the middle cut (left half to right half) removed."
function cut_couplings(couplings::AbstractMatrix)
    chain_length = size(couplings, 1)
    half = chain_length ÷ 2
    cut = copy(couplings)
    cut[1:half, (half+1):chain_length] .= 0.0
    return cut
end

"The model label of the run table: `heisenberg_nn` or `heisenberg_pl_alpha<alpha>[_lr<strength>]`."
heisenberg_model_label(model, alpha, lr_strength) =
    model == "nn" ? "heisenberg_nn" :
    "heisenberg_pl_alpha$(alpha)" * (lr_strength == 1 ? "" : "_lr$(lr_strength)")

"""
The two-body vertices of `S_i . S_j` in the current symmetry mode: under `:SU2` the single
irreducible `S . S'` term of `heisenberg_su2_chain`, under `:U1` / `:none` the three terms of the
isotropic `xxz_chain` (Delta = 1). Both are the operator algebra the nearest-neighbour builders use.
"""
heisenberg_vertices(chain_length::Int) =
    symmetry_mode() === :SU2 ? pair_vertices(heisenberg_su2_chain(chain_length; J = 1.0)) :
    pair_vertices(xxz_chain(chain_length; J = 1.0, delta = 1.0))

"The exact MPO of `sum_{i<j} couplings[i,j] S_i . S_j` (`pair_mpo`, any range)."
heisenberg_mpo(couplings::AbstractMatrix) = pair_mpo(size(couplings, 1), couplings, heisenberg_vertices(size(couplings, 1)))

"The MPO of the single bond `S_bond . S_{bond+1}`, for the local bond energies."
function bond_energy_mpo(chain_length::Int, bond::Int)
    couplings = zeros(Float64, chain_length, chain_length)
    couplings[bond, bond+1] = 1.0
    return pair_mpo(chain_length, couplings, heisenberg_vertices(chain_length))
end

"The interior bonds of the observation window: `window` bonds on each side of the middle cut."
bond_window(chain_length::Int, window::Int) =
    collect(max(1, chain_length ÷ 2 - window + 1):min(chain_length - 1, chain_length ÷ 2 + window))

"""
The representable start that the cut ground state is relaxed from: under `:SU2` the dimer product
`(1,2)(3,4)...` (a singlet on each half when L/2 is even), otherwise the Neel state (S^z = 0 on
each half). Both have zero weight across the middle cut, which the cut Hamiltonian preserves.
"""
function relaxation_start(chain_length::Int)
    chain_length % 4 == 0 || error("the cut-and-join quench needs L divisible by 4 (even halves), got $chain_length")
    return symmetry_mode() === :SU2 ? dimer_state(chain_length) : neel_state(chain_length)
end

"""
    analytic_start_energy(couplings) -> Float64

`<H>` of `relaxation_start` from the couplings alone, a normalisation pin of the MPO that needs no
diagonalisation: under `:SU2` each dimer singlet gives `-3/4` and pairs in different dimers give 0;
the Neel state gives `J[i,j] s_i s_j / 4` with `s = +-1`.
"""
function analytic_start_energy(couplings::AbstractMatrix)
    chain_length = size(couplings, 1)
    symmetry_mode() === :SU2 && return -0.75 * sum(couplings[site, site+1] for site = 1:2:(chain_length-1))
    spins = [isodd(site) ? 1 : -1 for site = 1:chain_length]
    return sum(couplings[left, right] * spins[left] * spins[right] / 4 for left = 1:chain_length for right = (left+1):chain_length)
end

# ── exact diagonalisation (no MPO, no symmetry) ──

"Whether site `site` (1-based, site 1 = most significant bit) is down in basis index `state` (0-based)."
site_is_down(state::Int, site::Int, chain_length::Int) = (state >> (chain_length - site)) & 1 == 1

"""
    sparse_heisenberg(couplings) -> SparseMatrixCSC{ComplexF64}

`sum_{i<j} J[i,j] S_i . S_j` on the 2^L space from bit patterns: the diagonal `J s_i s_j / 4`
(`s = +-1`), and `J / 2` between configurations that differ by exchanging an anti-aligned pair.
"""
function sparse_heisenberg(couplings::AbstractMatrix)
    chain_length = size(couplings, 1)
    pairs_list = [(left, right, couplings[left, right]) for left = 1:chain_length for right = (left+1):chain_length if couplings[left, right] != 0]
    rows, columns, values = Int[], Int[], ComplexF64[]
    for state = 0:(2^chain_length-1)
        diagonal = 0.0
        for (left, right, coupling) in pairs_list
            left_down, right_down = site_is_down(state, left, chain_length), site_is_down(state, right, chain_length)
            diagonal += coupling * (left_down == right_down ? 0.25 : -0.25)
            if left_down != right_down
                flipped = state ⊻ (1 << (chain_length - left)) ⊻ (1 << (chain_length - right))
                push!(rows, flipped + 1); push!(columns, state + 1); push!(values, coupling / 2)
            end
        end
        push!(rows, state + 1); push!(columns, state + 1); push!(values, diagonal)
    end
    dimension = 2^chain_length
    return sparse(rows, columns, values, dimension, dimension)
end

"`<psi| S_bond . S_{bond+1} |psi>` of a 2^L vector, from bit patterns."
function ed_bond_energy(psi::AbstractVector, bond::Int, chain_length::Int)
    energy = 0.0
    for state = 0:(length(psi)-1)
        weight = psi[state+1]
        weight == 0 && continue
        left_down, right_down = site_is_down(state, bond, chain_length), site_is_down(state, bond + 1, chain_length)
        energy += abs2(weight) * (left_down == right_down ? 0.25 : -0.25)
        if left_down != right_down
            flipped = state ⊻ (1 << (chain_length - bond)) ⊻ (1 << (chain_length - bond - 1))
            energy += real(conj(psi[flipped+1]) * weight) / 2
        end
    end
    return energy
end

"Von Neumann entropy of the Schmidt values `schmidt` (normalised here), natural log."
function schmidt_entropy(schmidt::AbstractVector{<:Real})
    probabilities = abs2.(schmidt) ./ sum(abs2, schmidt)
    return -sum(probability * log(probability) for probability in probabilities if probability > 0; init = 0.0)
end

"Middle-cut entropy of a 2^L vector: with site 1 the most significant bit, column-major `reshape`
puts the right half on the rows and the left half on the columns."
ed_middle_entropy(psi::AbstractVector, chain_length::Int) =
    schmidt_entropy(svdvals(reshape(psi, 2^(chain_length - chain_length ÷ 2), 2^(chain_length ÷ 2))))

"""
    dense_krylov_expv(hamiltonian, vector, time_step; dimension = 40) -> (vector, error_estimate)

`exp(-i time_step H) vector` for a Hermitian sparse `H` on plain vectors (the package's
`lanczos_expv` acts on symmetric tensors only): Lanczos with full reorthogonalisation to
`dimension` vectors (fewer on breakdown), the small exponential from the tridiagonal eigenpairs,
and the a-posteriori estimate `beta_m |[exp(-i dt T) e_1]_m|` relative to `||vector||`.
"""
function dense_krylov_expv(hamiltonian, vector::AbstractVector{ComplexF64}, time_step::Real; dimension::Int = 40)
    initial_norm = norm(vector)
    basis = Vector{Vector{ComplexF64}}([vector / initial_norm])
    diagonal, offdiagonal = Float64[], Float64[]
    last_beta = 0.0
    for column = 1:dimension
        residual = hamiltonian * basis[column]
        push!(diagonal, real(dot(basis[column], residual)))
        for _pass = 1:2, previous in basis           # full reorthogonalisation, twice
            residual .-= dot(previous, residual) .* previous
        end
        last_beta = norm(residual)
        (column == dimension || last_beta < 1e-14) && break
        push!(offdiagonal, last_beta)
        push!(basis, residual / last_beta)
    end
    decomposition = eigen(SymTridiagonal(diagonal, offdiagonal))
    coefficients = decomposition.vectors * (exp.(-im * time_step .* decomposition.values) .* decomposition.vectors[1, :])
    result = zeros(ComplexF64, length(vector))
    for (column, coefficient) in enumerate(coefficients)
        result .+= coefficient .* basis[column]
    end
    return initial_norm .* result, last_beta * abs(coefficients[end])
end

"""
    ed_cut_quench(couplings, times, window_bonds; chunk = 0.05) -> NamedTuple

The exact cut-and-join quench: the ground states of the left and right halves (dense `eigen` of
each half's own couplings; the gap above each is returned, so a degenerate half is visible), their
product, and its evolution under the full `sparse_heisenberg` by `dense_krylov_expv` over chunks of
at most `chunk` (the summed Krylov estimate is returned). At every time of `times`: the bond
energies on `window_bonds`, the middle entropy, the norm drift and the energy.
"""
function ed_cut_quench(couplings::AbstractMatrix, times::AbstractVector{<:Real}, window_bonds::AbstractVector{Int}; chunk::Real = 0.05)
    chain_length = size(couplings, 1)
    half = chain_length ÷ 2
    half_ground(block) = begin
        decomposition = eigen(Hermitian(Matrix(sparse_heisenberg(block))))
        (vector = ComplexF64.(decomposition.vectors[:, 1]), energy = decomposition.values[1],
         gap = decomposition.values[2] - decomposition.values[1])
    end
    left = half_ground(couplings[1:half, 1:half])
    right = half_ground(couplings[(half+1):end, (half+1):end])
    psi = kron(left.vector, right.vector)          # site 1 most significant: left half first
    hamiltonian = sparse_heisenberg(couplings)
    initial_energy = real(dot(psi, hamiltonian * psi))
    records = Dict{Float64,Any}()
    current, krylov_error = 0.0, 0.0
    for time in sort(collect(Float64.(times)))
        remaining = time - current
        chunk_count = max(1, ceil(Int, remaining / chunk - 1e-9))
        for _ = 1:chunk_count
            psi, chunk_error = dense_krylov_expv(hamiltonian, psi, remaining / chunk_count)
            krylov_error += chunk_error
        end
        current = time
        records[round(time; digits = 10)] = (
            bond_energies = [ed_bond_energy(psi, bond, chain_length) for bond in window_bonds],
            middle_entropy = ed_middle_entropy(psi, chain_length),
            norm_drift = norm(psi) - 1,
            energy = real(dot(psi, hamiltonian * psi)),
            krylov_error = krylov_error,
        )
    end
    return (
        half_energies = (left.energy, right.energy), half_gaps = (left.gap, right.gap),
        initial_energy = initial_energy, records = records,
    )
end

# ── the MPS start and the MPS reference ──

const YOSHIDA_OUTER_WEIGHT = 1 / (2 - 2^(1 / 3))
const YOSHIDA_INNER_WEIGHT = -2^(1 / 3) / (2 - 2^(1 / 3))

"""
One step `exp(-i H step)` as Yoshida's triple jump of the two-site TDVP step, weights
`(w1, w0, w1)`, `w1 = 1 / (2 - 2^(1/3))`, `w0 = 1 - 2 w1`; the middle step runs backwards in time.
Fourth order only if the base step is time-symmetric, which the measured dt / 2dt distance
(pzval 18422027) says the truncated TDVP2 step is not. Returns the three TDVP2 records.
"""
yoshida_tdvp2_step!(psi::SymMPS, hamiltonian::MPO, step::Real; maxdim::Int, weight_tol::Real, conv_tol::Real) =
    [tdvp2_step!(psi, hamiltonian, ComplexF64(-im * weight * step); maxdim = maxdim, weight_tol = weight_tol, conv_tol = conv_tol)
     for weight in (YOSHIDA_OUTER_WEIGHT, YOSHIDA_INNER_WEIGHT, YOSHIDA_OUTER_WEIGHT)]

"""
    cut_ground_state(couplings; tol_basis, tol_trunc, maxdim, beta_chunk, beta_max, step, variance_tol)
        -> (state, record)

The cut-and-join start as an MPS: `relaxation_start` relaxed under the CUT Hamiltonian by the
package's normalised imaginary-time BUG (`ite_evolve!`, order 2) in chunks of `beta_chunk` until the
energy variance of the cut Hamiltonian is below `variance_tol` or `beta_max` is reached. The record
holds the cut energy, its variance (the ground-state accuracy measure without diagonalisation), the
imaginary time used, the number of failed ITE steps, and the bond dimensions of the start.
"""
function cut_ground_state(couplings::AbstractMatrix; tol_basis = 1e-8, tol_trunc = 1e-10, maxdim = 256,
                          beta_chunk = 10.0, beta_max = 200.0, step = 0.25, variance_tol = 1e-10)
    chain_length = size(couplings, 1)
    cut_hamiltonian = heisenberg_mpo(cut_couplings(couplings))
    psi = relaxation_start(chain_length)
    beta, failed_steps, variance = 0.0, 0, Inf
    while beta < beta_max - 1e-12
        history = ite_evolve!(psi, cut_hamiltonian, uniform_beta_steps(beta_chunk, max(1, round(Int, beta_chunk / step)));
                              order = 2, tol_basis = tol_basis, tol_trunc = tol_trunc, tol_root = 1e-13, maxdim = maxdim)
        failed_steps += count(entry -> entry.status === :failed, history)
        beta += beta_chunk
        normalize_state!(psi)
        variance = mpo_variance(psi, cut_hamiltonian)
        @printf("START beta=%.1f E_cut=%.12f var=%.2e chi=%d (states %d) failed=%d\n", beta,
                real(mpo_energy(psi, cut_hamiltonian)) / real(overlap(psi, psi)), variance,
                maximum(bond_dims(psi)), maximum(state_bond_dims(psi)), failed_steps)
        variance < variance_tol && break
    end
    record = (
        cut_energy = real(mpo_energy(psi, cut_hamiltonian)) / real(overlap(psi, psi)),
        cut_variance = variance, beta = beta, failed_steps = failed_steps,
        bonds = bond_dims(psi), state_bonds = state_bond_dims(psi),
    )
    return psi, record
end

"Scale an MPS to unit norm in place; the factor goes into the gauge centre, so the isometries stay
isometric (the pattern of the ITE step's own normalisation)."
function normalize_state!(psi::SymMPS)
    state_norm = sqrt(real(overlap(psi, psi)))
    (isfinite(state_norm) && state_norm > 0) || error("cannot normalise a state of norm $state_norm")
    psi[psi.center] = TLArray((1.0 / state_norm) * psi[psi.center])
    return psi
end
