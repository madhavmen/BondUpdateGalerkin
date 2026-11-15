# The local Krylov chain on the CBE-augmented bond and the CBE of its directions:
#   - every option is off by default (`krylov_partner`, `krylov_cbe`, `krylov_cbe_batch`, the
#     batched sketch `krylov_cbe_sketch = :stacked`); an unknown sketch is refused;
#   - the mixed sketch's column weights: a random diagonal on the width leg (`_gaussian_columns`);
#   - dense XX chain (U(1) and no symmetry) against exp(-i t H), Krylov depth 4: the standard chain
#     on V0 keeps an order-1 error floor; the chain on [V0, V_aug] (`krylov_partner`), the
#     per-direction CBE of its directions (`krylov_cbe`) and the batched one (`krylov_cbe_batch`,
#     stacked and mixed sketch) reach the order-2 accuracy at order 1, the per-direction and the
#     mixed batched CBE also under the ranked Krylov rule (`krylov_rank_tol`);
#   - driven-dissipative XX MPDO (test_liouville.jl OS-U3), order 2: the in-chain CBEs keep the
#     trace to 1e-5 (the standard chain 9.7e-5, depth scan kscan3 17937902).
# Seconds.

using Test, LinearAlgebra, Random, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG:
    expands_krylov_directions,
    batches_krylov_directions,
    partners_opposite_frame,
    _randomize_like,
    _gaussian_columns

include(joinpath(@__DIR__, "..", "..", "..", "common", "dense_reference.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "common", "liouville_fixtures.jl"))

# (krylov_cbe, krylov_cbe_batch, krylov_partner, krylov_cbe_sketch) of each arm
const KRYLOV_CBE_ARMS = Dict(
    :standard => (false, false, false, :stacked),
    :partner => (false, false, true, :stacked),
    :per_direction => (true, false, true, :stacked),
    :batched => (true, true, true, :stacked),
    :mixed => (true, true, true, :mixed),
)

krylov_cbe_policy(arm; depth = 4) = DDQRExpansion(
    krylov_cbe = KRYLOV_CBE_ARMS[arm][1],
    krylov_cbe_batch = KRYLOV_CBE_ARMS[arm][2],
    krylov_partner = KRYLOV_CBE_ARMS[arm][3],
    krylov_cbe_sketch = KRYLOV_CBE_ARMS[arm][4],
    krylov_fixed_depth = depth,
)

@testset "Krylov chain on the CBE-augmented bond" begin
    @testset "off by default" begin
        default_policy = DDQRExpansion()
        @test !default_policy.krylov_partner
        @test !default_policy.krylov_cbe
        @test !default_policy.krylov_cbe_batch
        @test default_policy.krylov_cbe_sketch === :stacked
        @test !expands_krylov_directions(default_policy)
        @test !batches_krylov_directions(default_policy)
        @test !partners_opposite_frame(default_policy)
        @test batches_krylov_directions(krylov_cbe_policy(:batched))
        @test batches_krylov_directions(krylov_cbe_policy(:mixed))
        set_symmetry!(:U1)
        @test_throws ArgumentError cbe_bug_step!(
            neel_state(4),
            xxz_mpo(4; J = 1.0, delta = 0.0),
            ComplexF64(-0.1im);
            expansion = DDQRExpansion(
                krylov_cbe = true,
                krylov_cbe_batch = true,
                krylov_cbe_sketch = :lu,
            ),
        )
    end

    # Every column of the scaled leg is the original column times one real weight (getsub takes a
    # column across all blocks of its sector), and the weights differ between columns.
    @testset "mixed sketch: Gaussian column weights, symmetry $symmetry" for symmetry in
                                                                             (:U1, :none)
        set_symmetry!(symmetry)
        clear_fusion_cache!()
        # A bond with several sectors and columns: two steps from the Neel state (`:maxdim`: the
        # default per-bond ceiling starves a quench from a product state, README "Defaults").
        state = neel_state(6)
        for _ = 1:2
            cbe_bug_step!(
                state,
                xxz_mpo(6; J = 1.0, delta = 0.0),
                ComplexF64(-0.1im);
                work_ceiling_rule = :maxdim,
            )
        end
        canonical!(state, 3)
        fused = fusion_basis(bond_frame(state, 3).U0, 1, 2; tag = "cbeG")
        original = _randomize_like(fused, MersenneTwister(1))
        scaled = _gaussian_columns(original, 3, MersenneTwister(2), 0.5)
        column(tensor, charge, index) =
            TLArray(getsub(tensor, 3, label -> label == charge ? (index:index) : nothing))
        weights = Float64[]
        for (charge, width) in Telum.spaces(original)[3], index = 1:width
            original_column = column(original, charge, index)
            scaled_column = column(scaled, charge, index)
            weight = norm(scaled_column) / norm(original_column)
            push!(weights, weight)
            @test min(
                norm(scaled_column - weight * original_column),
                norm(scaled_column + weight * original_column),
            ) <= 1e-12 * norm(original_column)
        end
        @test length(weights) == leg_dim(original, 3) > 2
        @test length(unique(round.(weights; sigdigits = 10))) == length(weights)
    end

    # Relative state error after 5 steps of 0.1 from the Neel state, XX chain L = 8.
    function dense_error(symmetry, arm, order; krylov_rank_tol = 0.0)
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
                krylov_rank_tol = krylov_rank_tol,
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
        for arm in (:partner, :per_direction, :batched, :mixed)
            arm_error = dense_error(symmetry, arm, 1)
            @test arm_error < 2 * reference
        end
        # The ranked Krylov rule (`krylov_rank_tol` at tol_basis) with the CBE inside the chain
        # (per direction) and after it (batched, mixed sketch): the ranked directions are taken
        # outside the frame the CBE grew.
        for arm in (:per_direction, :mixed)
            @test dense_error(symmetry, arm, 1; krylov_rank_tol = 1e-6) < 2 * reference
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
        for arm in (:per_direction, :batched, :mixed)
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
