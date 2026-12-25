# The exact reference of the collective-emission XXZ chain (models A2/B2), in fixed excitation-number
# sectors: no MPS, no time step. Used by `collective_emission.jl`.
#
# Model:    H = J Σ_b (Sx Sx + Sy Sy + Jz Sz Sz) on an open chain of L spins 1/2 (the `xxz_mpo`
#           normalisation), jumps L_± = √Γ Σ_j e^{±ik x_j} σ⁻_j with x_j = j (the
#           `collective_emission_channels` operators at Γ₊ = Γ₋ = Γ), Q = L₊'L₊ + L₋'L₋, no-jump
#           generator G = -iH - Q/2 (`no_jump_mpo`). Every term conserves the number N of up spins
#           except the jumps, which map sector N to N - 1, so the state of a trajectory always lives
#           in one sector of dimension binomial(L, N).
# Basis:    a configuration is a bit pattern, bit (j - 1) set = site j up; sector states are
#           enumerated in increasing integer order (Gosper's next-combination step).
# Time:     the no-jump flow exp(G s) by Arnoldi with substeps whose a-posteriori error estimate
#           (Saad) stays below `KRYLOV_TOLERANCE` per unit time; a happy breakdown is exact.
# Paths:    `exact_trajectory` replays `jump_trajectory`'s random stream (MersenneTwister(seed):
#           the first threshold, then per jump a channel draw and the next threshold), so the same
#           seed gives the exact path the MPS run approximates: its jump times to the event
#           tolerance, its channels, and its conditional observables.

using SparseArrays, LinearAlgebra, Random

const KRYLOV_TOLERANCE = 1e-13
const KRYLOV_DIMENSION = 40

"One excitation-number sector: its configurations and their positions."
struct ExcitationSector
    chain_length::Int
    excitations::Int
    configurations::Vector{UInt64}
    position::Dict{UInt64,Int}
end

site_is_up(configuration::UInt64, site::Int) = (configuration >> (site - 1)) & 1 == 1

function excitation_sector(chain_length::Int, excitations::Int)
    0 <= excitations <= chain_length <= 62 || error("sector N = $excitations of L = $chain_length out of range")
    configurations = UInt64[]
    if excitations == 0
        push!(configurations, UInt64(0))
    else
        current = (UInt64(1) << excitations) - 1
        limit = UInt64(1) << chain_length
        while current < limit
            push!(configurations, current)
            lowest_bit = current & (~current + 1)
            ripple = current + lowest_bit
            current = (((ripple ⊻ current) >> 2) ÷ lowest_bit) | ripple
        end
    end
    return ExcitationSector(chain_length, excitations, configurations,
                            Dict(configuration => index for (index, configuration) in enumerate(configurations)))
end

"The XXZ Hamiltonian restricted to `sector` (hops carry J/2: Sx Sx + Sy Sy = (S⁺S⁻ + S⁻S⁺)/2)."
function sector_hamiltonian(sector::ExcitationSector, hopping::Float64, anisotropy::Float64)
    rows, columns, values = Int[], Int[], ComplexF64[]
    for (column, configuration) in enumerate(sector.configurations)
        diagonal = 0.0
        for bond = 1:(sector.chain_length-1)
            left_up, right_up = site_is_up(configuration, bond), site_is_up(configuration, bond + 1)
            diagonal += hopping * anisotropy * (left_up == right_up ? 0.25 : -0.25)
            if left_up != right_up
                swapped = configuration ⊻ ((UInt64(1) << (bond - 1)) | (UInt64(1) << bond))
                push!(rows, sector.position[swapped]); push!(columns, column); push!(values, hopping / 2)
            end
        end
        push!(rows, column); push!(columns, column); push!(values, diagonal)
    end
    dimension = length(sector.configurations)
    return sparse(rows, columns, values, dimension, dimension)
end

"`Σ_j coefficients[j] σ⁻_j` from `source` (N) to `target` (N - 1)."
function sector_lowering(source::ExcitationSector, target::ExcitationSector, coefficients::Vector{ComplexF64})
    rows, columns, values = Int[], Int[], ComplexF64[]
    for (column, configuration) in enumerate(source.configurations), site = 1:source.chain_length
        site_is_up(configuration, site) || continue
        push!(rows, target.position[configuration ⊻ (UInt64(1) << (site - 1))])
        push!(columns, column)
        push!(values, coefficients[site])
    end
    return sparse(rows, columns, values, length(target.configurations), length(source.configurations))
end

"The sectors of one model, built on demand: generator G and the jump maps to N - 1."
struct CollectiveEmissionReference
    chain_length::Int
    hopping::Float64
    anisotropy::Float64
    gamma::Float64
    wavenumber::Float64
    sectors::Dict{Int,Any}
end

CollectiveEmissionReference(chain_length, hopping, anisotropy, gamma, wavenumber) =
    CollectiveEmissionReference(chain_length, hopping, anisotropy, gamma, wavenumber, Dict{Int,Any}())

"`(; sector, generator, jumps, loss)` of sector N; `jumps` are `[L₊, L₋]` (empty at N = 0)."
function reference_sector(model::CollectiveEmissionReference, excitations::Int)
    get!(model.sectors, excitations) do
        sector = excitation_sector(model.chain_length, excitations)
        hamiltonian = sector_hamiltonian(sector, model.hopping, model.anisotropy)
        dimension = length(sector.configurations)
        jumps = SparseMatrixCSC{ComplexF64,Int}[]
        if excitations > 0
            target = excitation_sector(model.chain_length, excitations - 1)
            for sign in (1, -1)            # the channel order of collective_emission_channels: L+, L-
                coefficients = [sqrt(model.gamma) * cis(sign * model.wavenumber * site) for site = 1:model.chain_length]
                push!(jumps, sector_lowering(sector, target, coefficients))
            end
        end
        loss = isempty(jumps) ? spzeros(ComplexF64, dimension, dimension) : sum(jump' * jump for jump in jumps)
        (; sector, generator = -im * hamiltonian - 0.5 * loss, jumps, loss)
    end
end

"`exp(generator * duration) * state` by Arnoldi substeps (see the header)."
function krylov_propagate(generator, state::Vector{ComplexF64}, duration::Float64)
    result = copy(state)
    elapsed = 0.0
    substep = duration
    while duration - elapsed > 1e-15 * max(1.0, duration)
        beta = norm(result)
        beta == 0 && return result
        dimension = min(KRYLOV_DIMENSION, length(result))
        basis = zeros(ComplexF64, length(result), dimension + 1)
        hessenberg = zeros(ComplexF64, dimension + 1, dimension)
        basis[:, 1] = result / beta
        used, exhausted = dimension, false
        for column = 1:dimension
            candidate = generator * basis[:, column]
            for _ = 1:2, row = 1:column                     # Gram-Schmidt, twice
                projection = dot(basis[:, row], candidate)
                hessenberg[row, column] += projection
                candidate .-= projection .* basis[:, row]
            end
            subdiagonal_norm = norm(candidate)        # real; the Hessenberg matrix is complex
            hessenberg[column+1, column] = subdiagonal_norm
            if subdiagonal_norm <= 1e-14 * opnorm(hessenberg[1:column, 1:column], 1)
                used, exhausted = column, true
                break
            end
            basis[:, column+1] = candidate / hessenberg[column+1, column]
        end
        small = hessenberg[1:used, 1:used]
        substep = min(substep * 2, duration - elapsed)
        while true
            propagator = exp(substep * small)
            estimate = exhausted ? 0.0 : beta * abs(hessenberg[used+1, used]) * abs(propagator[used, 1]) * substep
            if estimate <= KRYLOV_TOLERANCE * substep * max(beta, 1e-300) || substep < 1e-12
                result = beta * (basis[:, 1:used] * propagator[:, 1])
                elapsed += substep
                break
            end
            substep /= 2
        end
    end
    return result
end

"Conditional `<n_j>` (normalised) of a sector state."
function sector_occupations(sector::ExcitationSector, state::Vector{ComplexF64})
    weights = abs2.(state)
    total = sum(weights)
    return [sum(weights[index] for (index, configuration) in enumerate(sector.configurations)
                if site_is_up(configuration, site); init = 0.0) / total for site = 1:sector.chain_length]
end

"Conditional `<Q>` (normalised): the instantaneous jump rate."
sector_jump_rate(loss, state::Vector{ComplexF64}) = real(dot(state, loss * state)) / real(dot(state, state))

"The product state with `up_sites` up, as a sector vector."
function sector_product_state(model::CollectiveEmissionReference, up_sites)
    excitations = length(up_sites)
    sector = reference_sector(model, excitations).sector
    configuration = reduce(|, (UInt64(1) << (site - 1) for site in up_sites); init = UInt64(0))
    state = zeros(ComplexF64, length(sector.configurations))
    state[sector.position[configuration]] = 1
    return excitations, state
end

"""
    exact_trajectory(model, up_sites, grid; seed, jumps = true, event_tolerance = 1e-12)

The exact path of `jump_trajectory` for this seed (see the header): at every grid time the log
survival since the last jump, the jump count, the conditional `<n_j>` and `<Q>`, the excitation
number; and the events `(t, channel, weights)`. `jumps = false` is the no-jump segment alone.
"""
function exact_trajectory(model::CollectiveEmissionReference, up_sites, grid; seed::Integer, jumps::Bool = true,
                          event_tolerance::Float64 = 1e-12)
    random_stream = MersenneTwister(seed)
    excitations, state = sector_product_state(model, up_sites)
    log_survival, log_threshold = 0.0, jumps ? log(rand(random_stream)) : -Inf
    current_time = 0.0
    record = (logp = Float64[], njumps = Int[], occupations = Vector{Float64}[], jump_rate = Float64[], excitations = Int[])
    events = NamedTuple[]
    function observe!()
        block = reference_sector(model, excitations)
        push!(record.logp, log_survival); push!(record.njumps, length(events))
        push!(record.occupations, sector_occupations(block.sector, state))
        push!(record.jump_rate, sector_jump_rate(block.loss, state))
        push!(record.excitations, excitations)
    end
    observe!()
    for grid_index = 2:length(grid)
        target_time = Float64(grid[grid_index])
        while target_time - current_time > 1e-12 * max(1.0, target_time)
            block = reference_sector(model, excitations)
            interval = target_time - current_time
            evolved = krylov_propagate(block.generator, state, interval)
            log_norm(candidate) = log_survival + log(real(dot(candidate, candidate))) - log_threshold
            end_value = log_norm(evolved)
            if end_value > 0
                state = evolved / norm(evolved)
                log_survival += log(real(dot(evolved, evolved)))
                current_time = target_time
                continue
            end
            # the survival crosses the threshold inside the interval: Illinois regula falsi
            lower, lower_value = 0.0, log_survival - log_threshold
            upper, upper_value, crossing = interval, end_value, evolved
            side = 0
            while abs(upper_value) > event_tolerance && upper - lower > 1e-15 * interval
                trial_time = clamp((lower * upper_value - upper * lower_value) / (upper_value - lower_value),
                                   lower + 1e-6 * (upper - lower), upper - 1e-6 * (upper - lower))
                trial = krylov_propagate(block.generator, state, trial_time)
                trial_value = log_norm(trial)
                if trial_value <= 0
                    upper, upper_value, crossing = trial_time, trial_value, trial
                    side == -1 && (lower_value /= 2)
                    side = -1
                else
                    lower, lower_value = trial_time, trial_value
                    side == 1 && (upper_value /= 2)
                    side = 1
                end
            end
            crossing ./= norm(crossing)
            weights = [real(dot(jump * crossing, jump * crossing)) for jump in block.jumps]
            draw = rand(random_stream) * sum(weights)
            channel = something(findfirst(>=(draw), cumsum(weights)), length(weights))
            state = block.jumps[channel] * crossing
            state ./= norm(state)
            excitations -= 1
            current_time += upper
            push!(events, (t = current_time, channel = channel == 1 ? "L+" : "L-", weights = weights))
            log_survival, log_threshold = 0.0, log(rand(random_stream))
        end
        current_time = target_time
        observe!()
    end
    return (; record..., events)
end
