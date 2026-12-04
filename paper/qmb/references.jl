# Independent references for the XX/XXZ chain (plan §2.2, §4.1, §4.4).
#
#   H = J sum_j [ (1/2)(S+_j S-_{j+1} + S-_j S+_{j+1}) + Delta S^z_j S^z_{j+1} ]   (open chain)
#
# the operator `xxz_mpo(L; J, delta)` builds (Delta = 0 is the XX chain of §4.1). Every reference
# here is built from that formula on paper, never from the MPO:
#   - local magnetisation of the XX chain, any L: the Jordan-Wigner one-body propagator
#     (`xx_free_fermion_sz`, test/common/free_fermion.jl);
#   - the XX many-body state, L <= ~20: Slater-determinant amplitudes on the S^z = 0 sector
#     (`xx_slater_amplitudes`), so no 2^L vector or exact diagonalisation is needed;
#   - the XXZ state and magnetisation, small L: the sector Hamiltonian assembled from bit patterns
#     here and diagonalised (an exact propagator, not an integrator);
#   - the XXZ magnetisation at L above the sector limit (§4.4 "N = 32, 64 with a separately converged
#     reference"): two TDVP2 runs (an integrator independent of BUG), the second at half the step and
#     twice the rank cap, both tighter than any reported BUG error; their largest magnetisation
#     difference is the reference error estimate (`converged_chain_reference`).
# A configuration is a vector `spins[j] in (+1, -1)`; up = +1 = an occupied Jordan-Wigner site, the
# convention of `xx_slater_amplitudes` and `product_state`.

using LinearAlgebra
import BondUpdateGalerkin
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB

include(joinpath(@__DIR__, "..", "..", "test", "common", "free_fermion.jl"))

"The initial product state of a run: `dw` (up on the left half) or `neel` (up on odd sites)."
initial_spins(state_id::AbstractString, chain_length::Int) =
    state_id == "dw" ? [site <= chain_length ÷ 2 ? 1 : -1 for site = 1:chain_length] :
    state_id == "neel" ? [isodd(site) ? 1 : -1 for site = 1:chain_length] :
    error("unknown initial state $state_id")

initial_mps(state_id::AbstractString, chain_length::Int) =
    product_state([spin > 0 ? :up : :down for spin in initial_spins(state_id, chain_length)])

"Every configuration with `up_count` up spins, in lexicographic order of the up-site sets."
function sector_basis(chain_length::Int, up_count::Int)
    basis = Vector{Vector{Int}}()
    for up_sites in combinations_of(chain_length, up_count)
        spins = fill(-1, chain_length)
        spins[up_sites] .= 1
        push!(basis, spins)
    end
    return basis
end

"All increasing `count`-subsets of `1:size` (no dependency on Combinatorics)."
function combinations_of(size::Int, count::Int)
    subsets = Vector{Vector{Int}}()
    current = Int[]
    function extend(start)
        length(current) == count && (push!(subsets, copy(current)); return)
        for site = start:(size-(count-length(current))+1)
            push!(current, site)
            extend(site + 1)
            pop!(current)
        end
    end
    extend(1)
    return subsets
end

"""
The XXZ Hamiltonian on a fixed-magnetisation sector `basis`, assembled from the bond formula:
diagonal `J Delta sum s_j s_{j+1} / 4`, and `J/2` between configurations differing by one
exchanged neighbouring up/down pair. Real symmetric.
"""
function sector_hamiltonian(basis::Vector{Vector{Int}}; J::Real = 1.0, delta::Real = 0.0)
    index = Dict(spins => position for (position, spins) in enumerate(basis))
    dimension = length(basis)
    hamiltonian = zeros(Float64, dimension, dimension)
    for (column, spins) in enumerate(basis)
        chain_length = length(spins)
        for site = 1:(chain_length-1)
            hamiltonian[column, column] += J * delta * spins[site] * spins[site+1] / 4
            if spins[site] != spins[site+1]
                flipped = copy(spins)
                flipped[site], flipped[site+1] = spins[site+1], spins[site]
                hamiltonian[index[flipped], column] += J / 2
            end
        end
    end
    return Symmetric(hamiltonian)
end

"""
    ChainReference

The exact solution of one (model, L, Delta, initial state): the sector basis, and a function of
time returning the normalised sector amplitudes (`nothing` above `state_limit` sites) and the
local magnetisation. `id` names the reference in the run table (§8 `reference_id`).
"""
struct ChainReference
    id::String
    basis::Vector{Vector{Int}}
    amplitudes::Function      # t -> Vector{ComplexF64} on `basis`, or nothing
    magnetisation::Function   # t -> Vector{Float64}
    energy::Float64           # <H> of the initial state (time independent)
end

function chain_reference(
    chain_length::Int,
    delta::Real,
    state_id::AbstractString;
    J::Real = 1.0,
    state_limit::Int = 16,
)
    spins0 = initial_spins(state_id, chain_length)
    up_count = count(>(0), spins0)
    initial_energy = J * delta * sum(spins0[site] * spins0[site+1] for site = 1:(chain_length-1)) / 4
    if delta == 0
        occupied = findall(>(0), spins0)
        basis = chain_length <= state_limit ? sector_basis(chain_length, up_count) : Vector{Int}[]
        amplitudes =
            chain_length <= state_limit ?
            (time -> xx_slater_amplitudes(chain_length, time, basis; J = J, occupied = occupied)) :
            (time -> nothing)
        magnetisation = time -> xx_free_fermion_sz(chain_length, time; J = J, occupied = occupied)
        return ChainReference(
            "slater_jw_L$(chain_length)_$(state_id)",
            basis,
            amplitudes,
            magnetisation,
            initial_energy,
        )
    end
    chain_length <= state_limit ||
        error("the XXZ exact reference is limited to L <= $state_limit (sector diagonalisation)")
    basis = sector_basis(chain_length, up_count)
    decomposition = eigen(sector_hamiltonian(basis; J = J, delta = delta))
    start = zeros(ComplexF64, length(basis))
    start[findfirst(==(spins0), basis)] = 1
    coefficients = decomposition.vectors' * start
    amplitudes =
        time -> decomposition.vectors * (cis.(-time .* decomposition.values) .* coefficients)
    magnetisation = function (time)
        weights = abs2.(amplitudes(time))
        return [sum(weights[k] * basis[k][site] for k in eachindex(basis)) / 2 for site = 1:chain_length]
    end
    return ChainReference(
        "sector_ed_L$(chain_length)_D$(delta)_$(state_id)",
        basis,
        amplitudes,
        magnetisation,
        initial_energy,
    )
end

"""
    converged_chain_reference(L, delta, state_id, times; step = 0.01, maxdim = 256, weight_tol = 1e-12,
                              conv_tol = 1e-13) -> (ChainReference, error_estimate)

The magnetisation reference of a chain too long for the sector diagonalisation: TDVP2 (`tdvp2_step!`,
`BondUpdateGalerkin.Baselines`, independent of the BUG step) at (`step`, `maxdim`) and at
(`step / 2`, `2 maxdim`), tabulated at `times` (each a multiple of `step`). The reference is the finer
run; the error estimate is the largest |<S^z_j>| difference between the two over sites and times, so
an E_z below it is not reported as converged (§2.2). No state reference (`basis` empty: E_z only).
"""
function converged_chain_reference(
    chain_length::Int,
    delta::Real,
    state_id::AbstractString,
    times::AbstractVector{<:Real};
    J::Real = 1.0,
    step::Real = 0.01,
    maxdim::Int = 256,
    weight_tol::Real = 1e-12,
    conv_tol::Real = 1e-13,
)
    hamiltonian = xxz_mpo(chain_length; J = J, delta = delta)
    function tabulate(step_size, rank_cap)
        psi = initial_mps(state_id, chain_length)
        profiles, current = Dict{Float64,Vector{Float64}}(), 0.0
        for time in sort(collect(times))
            steps = round(Int, (time - current) / step_size)
            abs(steps * step_size - (time - current)) < 1e-9 || error("reference time $time is not a multiple of $step_size")
            for _ = 1:steps
                BondUpdateGalerkin.Baselines.tdvp2_step!(psi, hamiltonian, ComplexF64(-im * step_size);
                    maxdim = rank_cap, weight_tol = weight_tol, conv_tol = conv_tol)
            end
            current = time
            profiles[round(time; digits = 10)] = real.(magnetisation(copy(psi))) ./ real(overlap(psi, psi))
        end
        return profiles
    end
    coarse = tabulate(step, maxdim)
    fine = tabulate(step / 2, 2maxdim)
    error_estimate = maximum(maximum(abs.(fine[key] .- coarse[key])) for key in keys(fine))
    spins0 = initial_spins(state_id, chain_length)
    initial_energy = J * delta * sum(spins0[site] * spins0[site+1] for site = 1:(chain_length-1)) / 4
    lookup(time) = get(() -> error("no reference profile at t = $time"), fine, round(time; digits = 10))
    reference = ChainReference(
        "tdvp2_converged_L$(chain_length)_D$(delta)_$(state_id)_dt$(step / 2)_chi$(2maxdim)",
        Vector{Int}[],
        time -> nothing,
        lookup,
        initial_energy,
    )
    return reference, error_estimate
end

"""
The MPS amplitudes on `basis`, one product-state overlap `<s|psi>` per configuration (O(L chi^2)
each), so the state error never forms a 2^L vector.
"""
mps_sector_amplitudes(psi::SymMPS, basis::Vector{Vector{Int}}) =
    ComplexF64[overlap(product_state([spin > 0 ? :up : :down for spin in spins]), psi) for spins in basis]

"Every configuration of `chain_length` spins OUTSIDE the sector with `up_count` up spins."
outside_configurations(chain_length::Int, up_count::Int) =
    reduce(vcat, (sector_basis(chain_length, count) for count = 0:chain_length if count != up_count); init = Vector{Int}[])

"""
    state_errors(psi, reference, time) -> NamedTuple

`E_psi` (§2.2: `min_phi ||psi - exp(i phi) psi_ref||`, `psi` as integrated, unnormalised), the
weight of `psi` outside the reference sector (relative to `<psi|psi>`), and
`E_z = max_j |<S^z_j>_num - <S^z_j>_ref|` with `<S^z>_num` normalised by `<psi|psi>`.

`E_psi` is summed from the amplitude differences at the minimising phase `arg <psi_ref|psi>`, not
from `sqrt(|psi|^2 + 1 - 2|<psi_ref|psi>|)`, whose cancellation floors it near 1e-8. Under U(1) the
weight outside the sector is structurally zero; without symmetry it is the sum of the other
sectors' amplitudes, each computed (2^L overlaps, so only at the small L of the symmetry check).
`E_psi` and the outside weight are `NaN` where the state reference is not available.
"""
function state_errors(psi::SymMPS, reference::ChainReference, time::Real)
    norm2 = real(overlap(psi, psi))
    profile = real.(magnetisation(copy(psi))) ./ norm2
    error_z = maximum(abs.(profile .- reference.magnetisation(time)))
    exact = isempty(reference.basis) ? nothing : reference.amplitudes(time)
    exact === nothing && return (error_psi = NaN, outside_weight = NaN, error_z = error_z, norm2 = norm2)
    numerical = mps_sector_amplitudes(psi, reference.basis)
    phase = cis(angle(dot(exact, numerical)))
    sector_distance2 = sum(abs2, numerical .- phase .* exact)
    outside_weight = 0.0
    if symmetry_mode() !== :U1
        chain_length, up_count = length(reference.basis[1]), count(>(0), reference.basis[1])
        outside = outside_configurations(chain_length, up_count)
        outside_weight = sum(abs2, mps_sector_amplitudes(psi, outside); init = 0.0)
    end
    return (
        error_psi = sqrt(sector_distance2 + outside_weight),
        outside_weight = outside_weight / norm2,
        error_z = error_z,
        norm2 = norm2,
    )
end
