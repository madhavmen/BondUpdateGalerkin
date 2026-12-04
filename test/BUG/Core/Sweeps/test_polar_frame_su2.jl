# The frontier sweeps' polar frame (`_polar_frame`, Sweeps/frontier_sweeps.jl) under SU(2), where the
# order-p closure takes it (the rank-revealing QR form is abelian only). Telum stores a singular value
# s of a spin-j sector as s sqrt(2j + 1), so the unit singular value is stored as sqrt(2j + 1), not 1;
# writing 1 shrank every spin-j column by 1 / sqrt(2j + 1) and an SU(2) BUG2-4 step lost the state
# (<psi|psi> = 2^-8 after one step at L = 8; pzdiag 18422281, pzpolar 18422342). Checks:
#   - polar(2 A) = A for left and right SU(2) isometries carrying spin 0, 1/2 and 1 sectors, and for
#     U(1) isometries (the abelian path, where the stored unit is 1, unchanged);
#   - one SU(2) Heisenberg step from the dimer state at orders 2 and 3 (default ceiling, and the
#     `:maxdim` ceiling at order 2, the arms that collapsed) keeps <psi|psi> and <H>, and matches a
#     finely sub-stepped SU(2) TDVP2 step (an integrator independent of the BUG step).
# Seconds.

using Test, LinearAlgebra, Random, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
import BondUpdateGalerkin.BUG: _polar_frame, _sector_irrep_dimension

"A Heisenberg state with several spin sectors on its bonds: the dimer (SU(2)) or Neel state after two order-1 steps."
function entangled_state(symmetry; chain_length = 8)
    set_symmetry!(symmetry)
    clear_fusion_cache!()
    state = symmetry === :SU2 ? dimer_state(chain_length) : neel_state(chain_length)
    hamiltonian = symmetry === :SU2 ? heisenberg_su2_mpo(chain_length) : xxz_mpo(chain_length; J = 1.0, delta = 1.0)
    for _ = 1:2
        cbe_bug_step!(state, hamiltonian, ComplexF64(-0.3im); order = 1, maxdim = 64, tol_basis = 1e-10,
                      tol_trunc = 1e-12, work_ceiling_rule = :maxdim, rng = MersenneTwister(3))
    end
    return state
end

# `||a - b||` of the difference itself (the tensors share legs). Not from the inner products: their
# `|a|^2 + |b|^2 - 2 Re<a,b>` cancels to ~sqrt(eps) |a| (3-6e-8 measured in pp4stage 18422516, U(1)
# included), which would hide nothing of the bug (0.41-0.73) but cannot test 1e-12.
tensor_distance(a, b) = norm(TLArray(a - b))

@testset "the polar frame under SU(2) (frontier_sweeps.jl)" begin
    @testset "polar(2 A) = A for isometries, symmetry $symmetry" for symmetry in (:SU2, :U1)
        state = entangled_state(symmetry)
        canonical!(state, length(state))                 # sites 1..L-1 left isometries
        for site = 2:4
            isometry = state[site]
            polar = _polar_frame(TLArray(2.0 * isometry), :left)
            @test real(tensor_inner(polar, polar)) ≈ state_dim(isometry, 3) rtol = 1e-12
            @test tensor_distance(polar, isometry) <= 1e-12
        end
        canonical!(state, 1)                             # sites 2..L right isometries
        for site = 5:7
            isometry = state[site]
            polar = _polar_frame(TLArray(2.0 * isometry), :right)
            @test real(tensor_inner(polar, polar)) ≈ state_dim(isometry, 1) rtol = 1e-12
            @test tensor_distance(polar, isometry) <= 1e-12
        end
        if symmetry === :SU2
            # the test reaches sectors of dimension > 1 (else it could not see the bug)
            @test any(state_dim(state[site], 3) > leg_dim(state[site], 3) for site = 2:7)
            decomposition = svd(TLArray(2.0 * state[3]), (1, 2); cutoff = 0.0)
            @test any(_sector_irrep_dimension(decomposition.S, block) > 1 for block in eachindex(decomposition.S.RMTs))
        end
    end

    @testset "an SU(2) BUG step of order $order ($rule ceiling) keeps the state" for (order, rule) in
                                                                                    ((2, :bond), (3, :bond), (2, :maxdim))
        set_symmetry!(:SU2)
        clear_fusion_cache!()
        chain_length, step_size = 8, 0.05
        hamiltonian = heisenberg_su2_mpo(chain_length)
        start = dimer_state(chain_length)
        start_energy = real(mpo_energy(start, hamiltonian))          # -3/4 per dimer
        @test start_energy ≈ -0.75 * chain_length / 2 atol = 1e-12
        state = copy(start)
        cbe_bug_step!(state, hamiltonian, ComplexF64(-im * step_size); order = order, maxdim = 64,
                      tol_basis = 1e-8, tol_trunc = 1e-10, tol_root = 1e-13, work_ceiling_rule = rule,
                      rng = MersenneTwister(11))
        # the independent reference: TDVP2 in 40 sub-steps (second order, error ~ (h / 40)^2)
        reference = copy(start)
        for _ = 1:40
            tdvp2_step!(reference, hamiltonian, ComplexF64(-im * step_size / 40); maxdim = 64, weight_tol = 1e-12, conv_tol = 1e-13)
        end
        norm2 = real(overlap(state, state))
        fidelity = abs(overlap(reference, state)) / sqrt(norm2 * real(overlap(reference, reference)))
        @test abs(norm2 - 1) <= 1e-8
        @test abs(real(mpo_energy(state, hamiltonian)) / norm2 - start_energy) <= 1e-7
        @test 1 - fidelity <= 1e-6
        @info "SU(2) BUG step" order rule norm2 infidelity = 1 - fidelity bonds = bond_dims(state)
    end
    set_symmetry!(:U1)
end
