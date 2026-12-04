# P0 gate for the quantum figures (plan §8 checklist: "validate operators, reference accuracy,
# norms, symmetry blocks"). Seconds at L = 8, 10. Exits 1 on any failure.
#
#   1. Slater-determinant XX state and Jordan-Wigner magnetisation against exp(-i t H) of the dense
#      2^L Hamiltonian (`dense_heisenberg`, built from Pauli matrices in test/common).
#   2. The sector-ED XXZ reference (Delta = 0.5, 1, 2; domain wall and Neel) against the same dense
#      propagator.
#   3. The MPS amplitude extraction (`mps_sector_amplitudes`, one product overlap per
#      configuration) against `dense_state` of an evolved MPS, and the sector weight = norm under
#      U(1) (zero forbidden weight); the phase-free error of the reference against itself times a
#      phase is zero.
#   4. The MPO against the dense Hamiltonian: <psi|H|psi> (`mpo_energy`) on an evolved MPS.

using Test
include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "references.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "common", "dense_reference.jl"))

"The dense 2^L vector of a configuration list's amplitudes (site 1 most significant, up = bit 0)."
function embed_sector(amplitudes, basis, chain_length)
    vector = zeros(ComplexF64, 2^chain_length)
    for (amplitude, spins) in zip(amplitudes, basis)
        index = sum((spins[site] > 0 ? 0 : 1) << (chain_length - site) for site = 1:chain_length)
        vector[index+1] = amplitude
    end
    return vector
end

set_symmetry!(:U1)
# a failing test makes the outer testset throw at its end, so julia exits nonzero
@testset "paper XX/XXZ references" begin
    times = (0.3, 1.7, 4.0)
    @testset "XX Slater state and magnetisation, L = $chain_length, $state" for chain_length in (8, 10),
        state in ("dw", "neel")

        dense_hamiltonian = dense_heisenberg(chain_length; J = 1.0, delta = 0.0)
        start = dense_state(initial_mps(state, chain_length))
        reference = chain_reference(chain_length, 0.0, state)
        for time in times
            exact = dense_exact_propagate(dense_hamiltonian, start, time)
            slater = embed_sector(reference.amplitudes(time), reference.basis, chain_length)
            @test norm(slater - exact) <= 1e-12
            sz_dense = [real(exact' * _embed(_SZ, site, chain_length) * exact) for site = 1:chain_length]
            @test maximum(abs.(reference.magnetisation(time) .- sz_dense)) <= 1e-12
        end
    end

    @testset "XXZ sector ED, Delta = $delta, $state" for delta in (0.5, 1.0, 2.0), state in ("dw", "neel")
        chain_length = 8
        dense_hamiltonian = dense_heisenberg(chain_length; J = 1.0, delta = delta)
        start = dense_state(initial_mps(state, chain_length))
        reference = chain_reference(chain_length, delta, state)
        @test reference.energy ≈ real(start' * dense_hamiltonian * start) atol = 1e-13
        for time in times
            exact = dense_exact_propagate(dense_hamiltonian, start, time)
            ed = embed_sector(reference.amplitudes(time), reference.basis, chain_length)
            @test norm(ed - exact) <= 1e-11
            sz_dense = [real(exact' * _embed(_SZ, site, chain_length) * exact) for site = 1:chain_length]
            @test maximum(abs.(reference.magnetisation(time) .- sz_dense)) <= 1e-11
        end
    end

    @testset "MPS amplitudes, phase-free error, MPO energy (delta = $delta)" for delta in (0.0, 1.0)
        chain_length = 8
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = delta)
        psi = initial_mps("neel", chain_length)
        # `:maxdim`: the default per-bond ceiling starves a bulk quench from a product state
        # (README "Defaults"; pp0gate measured E_psi 6e-3 here under it); this test grades the error
        # metric, so the evolved state only needs to be entangled
        for _ = 1:4
            cbe_bug_step!(psi, hamiltonian, ComplexF64(-0.1im); order = 2, tol_basis = 1e-8, work_ceiling_rule = :maxdim)
        end
        reference = chain_reference(chain_length, delta, "neel")
        dense = dense_state(psi)
        extracted = mps_sector_amplitudes(psi, reference.basis)
        @test norm(embed_sector(extracted, reference.basis, chain_length) - dense) <= 1e-13
        norm2 = real(overlap(psi, psi))
        @test abs(norm2 - real(dot(extracted, extracted))) <= 1e-13          # no forbidden weight
        exact = reference.amplitudes(0.4)
        # the norm-and-overlap form cancels: its floor is ~sqrt(eps) (pp0val 18365267: 1.1e-7 for 0)
        @test phase_free_distance(1.0, 1.0, dot(exact, cis(0.7) .* exact)) <= 1e-6
        errors = state_errors(psi, reference, 0.4)
        @test errors.outside_weight <= 1e-13
        # E_psi against the same distance computed from the dense vectors and the dense propagator
        dense_exact = dense_exact_propagate(
            dense_heisenberg(chain_length; J = 1.0, delta = delta),
            dense_state(initial_mps("neel", chain_length)),
            0.4,
        )
        # the minimising phase of ||a - exp(i phi) b|| is arg <b|a>
        dense_distance = norm(dense - cis(angle(dot(dense_exact, dense))) * dense_exact)
        # the norm-and-overlap form agrees to its cancellation accuracy (~1e-16 / E^2 relative)
        @test isapprox(errors.error_psi, phase_free_distance(norm2, 1.0, dot(dense_exact, dense)); rtol = 1e-3)
        @test isapprox(errors.error_psi, dense_distance; rtol = 1e-6, atol = 1e-12)
        @test errors.error_psi <= 1e-4                                        # 4 BUG2 steps of 0.1
        dense_hamiltonian = dense_heisenberg(chain_length; J = 1.0, delta = delta)
        @test real(mpo_energy(psi, hamiltonian)) ≈ real(dense' * dense_hamiltonian * dense) atol = 1e-12
    end

    @testset "E_psi without symmetry counts the other sectors" begin
        set_symmetry!(:none)
        chain_length = 6
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        psi = initial_mps("dw", chain_length)
        for _ = 1:3
            cbe_bug_step!(psi, hamiltonian, ComplexF64(-0.1im); order = 2, tol_basis = 1e-6)
        end
        reference = chain_reference(chain_length, 0.0, "dw")
        errors = state_errors(psi, reference, 0.3)
        dense = dense_state(psi)
        dense_exact = embed_sector(reference.amplitudes(0.3), reference.basis, chain_length)
        @test isapprox(errors.error_psi, norm(dense - cis(angle(dot(dense_exact, dense))) * dense_exact); rtol = 1e-8, atol = 1e-13)
        set_symmetry!(:U1)
    end

    @testset "observed_orders" begin
        orders = observed_orders([0.1, 0.05, 0.025, 0.03], [1e-2, 2.5e-3, 6.25e-4, 1.0])
        @test length(orders) == 2 && all(entry -> isapprox(entry[3], 2.0; atol = 1e-12), orders)
    end
end
println("PAPER-REFERENCES-OK")
