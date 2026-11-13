# The local Krylov chain on the CBE-augmented bond and the CBE of its directions:
#   - every option is off by default (`krylov_partner`, `krylov_cbe`, `krylov_cbe_batch`);
#   - dense XX chain (U(1) and no symmetry) against exp(-i t H), Krylov depth 4: the standard chain
#     on V0 keeps an order-1 error floor; the chain on [V0, V_aug] (`krylov_partner`), the
#     per-direction CBE of its directions (`krylov_cbe`) and the batched one (`krylov_cbe_batch`)
#     reach the order-2 accuracy at order 1;
#   - driven-dissipative XX MPDO (test_liouville.jl OS-U3), order 2: both in-chain CBEs keep the
#     trace to 1e-5 (the standard chain 9.7e-5, depth scan kscan3 17937902).
# Seconds.

using Test, LinearAlgebra, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG:
    expands_krylov_directions, batches_krylov_directions, partners_opposite_frame

include(joinpath(@__DIR__, "..", "..", "..", "common", "dense_reference.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "common", "liouville_fixtures.jl"))

# (krylov_cbe, krylov_cbe_batch, krylov_partner) of each arm
const KRYLOV_CBE_ARMS = Dict(
    :standard => (false, false, false),
    :partner => (false, false, true),
    :per_direction => (true, false, true),
    :batched => (true, true, true),
)

krylov_cbe_policy(arm; depth = 4) = DDQRExpansion(
    krylov_cbe = KRYLOV_CBE_ARMS[arm][1],
    krylov_cbe_batch = KRYLOV_CBE_ARMS[arm][2],
    krylov_partner = KRYLOV_CBE_ARMS[arm][3],
    krylov_fixed_depth = depth,
)

@testset "Krylov chain on the CBE-augmented bond" begin
    @testset "off by default" begin
        default_policy = DDQRExpansion()
        @test !default_policy.krylov_partner
        @test !default_policy.krylov_cbe
        @test !default_policy.krylov_cbe_batch
        @test !expands_krylov_directions(default_policy)
        @test !batches_krylov_directions(default_policy)
        @test !partners_opposite_frame(default_policy)
        @test batches_krylov_directions(krylov_cbe_policy(:batched))
    end

    # Relative state error after 5 steps of 0.1 from the Neel state, XX chain L = 8.
    function dense_error(symmetry, arm, order)
        set_symmetry!(symmetry)
        clear_fusion_cache!()
        chain_length, step_count, time_step = 8, 5, 0.1
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        state = neel_state(chain_length)
        exact =
            exp(
                -im *
                step_count *
                time_step *
                Matrix(dense_heisenberg(chain_length; J = 1.0, delta = 0.0)),
            ) * dense_state(state)
        for _ = 1:step_count
            cbe_bug_step!(
                state,
                hamiltonian,
                ComplexF64(-im * time_step);
                order = order,
                tol_basis = 1e-6,
                tol_trunc = 1e-10,
                work_ceiling_rule = :maxdim,
                rng = MersenneTwister(7),
                expansion = krylov_cbe_policy(arm),
            )
        end
        return norm(dense_state(state) - exact) / norm(exact)
    end

    @testset "dense XX, symmetry $symmetry" for symmetry in (:U1, :none)
        reference = dense_error(symmetry, :standard, 2)
        @test reference < 5e-4
        # the order-1 floor of the chain on V0 (depth scan: 6.1e-3 at L = 8, :none)
        @test dense_error(symmetry, :standard, 1) > 1e-3
        for arm in (:partner, :per_direction, :batched)
            arm_error = dense_error(symmetry, arm, 1)
            @test arm_error < 2 * reference
        end
    end

    @testset "driven-dissipative XX MPDO, order 2" begin
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length = 6
        pairs, onsite, jumps = _xx_model(chain_length)
        space = liouville_space([1, -1]; sym = :weak)
        generator =
            lindblad_mpo(space, chain_length; pairs = pairs, onsite_h = onsite, jumps = jumps)
        start = mpdo_product_state(space, [isodd(site) ? _NUP : I - _NUP for site = 1:chain_length])
        for arm in (:per_direction, :batched)
            rho = copy(start)
            for _ = 1:4
                cbe_bug_step!(
                    rho,
                    generator,
                    ComplexF64(0.1);
                    order = 2,
                    hermitian = false,
                    tol_basis = 1e-6,
                    tol_trunc = 1e-6,
                    tol_expv = 1e-8,
                    maxdim = 64,
                    work_ceiling_rule = :maxdim,
                    rng = MersenneTwister(7),
                    expansion = krylov_cbe_policy(arm; depth = 0),
                )
            end
            checks = mpdo_checks(rho, space)
            @test abs(checks.trace - 1) < 1e-5
        end
    end
end
