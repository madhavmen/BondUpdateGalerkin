# The rank-revealing QR selection of `:rank_tail` (`DDQRExpansion(rank_selection = :rrqr)`):
#   - the default `:auto` is the rank-revealing QR, and the SVD bisection under SU(2);
#   - `_tail_ranks`, the cross-sector tail rule, on plain pivoted-QR row weights;
#   - on a plain matrix, the row-weight tail of a column-pivoted QR is the exact residual of its
#     kept columns, and on a well-separated spectrum it keeps the SVD's rank;
#   - the step: the XX chain against the dense exp(-i t H) reference (U(1) and no symmetry), the
#     default no less accurate than the SVD bisection (`:svd`), and the free-fermion
#     magnetisation; an unknown selection is refused.
# Seconds.

using Test, LinearAlgebra, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG: _tail_ranks, _resolve_rank_selection

include(joinpath(@__DIR__, "..", "..", "common", "dense_reference.jl"))
include(joinpath(@__DIR__, "..", "..", "common", "free_fermion.jl"))

# Squared row norms of a pivoted QR's R, the `row_weights` `_tail_ranks` reads.
_row_weights(factorization) = vec(sum(abs2, factorization.R; dims = 2))

@testset "rank-revealing QR selection (:rank_tail, rank_selection = :rrqr)" begin
    @testset "default: the rank-revealing QR, the SVD bisection under SU(2)" begin
        @test DDQRExpansion().rank_selection === :auto
        for symmetry in (:U1, :Z2, :none)
            set_symmetry!(symmetry)
            @test _resolve_rank_selection(:auto) === :rrqr
            @test _resolve_rank_selection(:svd) === :svd
        end
        set_symmetry!(:SU2)
        @test _resolve_rank_selection(:auto) === :svd
        @test _resolve_rank_selection(:rrqr) === :rrqr     # explicit; refused by the step
        set_symmetry!(:U1)
    end

    @testset "_tail_ranks: one sector" begin
        weights, columns, eligible = [[100.0, 10.0, 1.0, 0.01]], [1], [4]
        @test _tail_ranks(weights, columns, eligible, sqrt(1.02), 8) == [2]   # tail 1.01 fits
        @test _tail_ranks(weights, columns, eligible, sqrt(1.0), 8) == [3]    # 1.01 does not
        @test _tail_ranks(weights, columns, eligible, 0.0, 8) == [4]          # everything
        @test _tail_ranks(weights, columns, eligible, 0.0, 1) == [1]          # the cap binds
        @test _tail_ranks(weights, columns, [1], 0.0, 8) == [1]               # roundoff rows not offered
        @test _tail_ranks(weights, columns, eligible, 11.0, 8) == [0]         # it already fits
        @test _tail_ranks([[0.0, 0.0]], [2], [0], 0.0, 8) == [0]              # an empty sketch
    end

    @testset "_tail_ranks: strongest first across sectors, per-sector normalisation" begin
        # gains weight / n_q: sector 1 (n = 4): 2, 0.25; sector 2 (n = 1): 3, 0.5. Total 5.75.
        weights, columns, eligible = [[8.0, 1.0], [3.0, 0.5]], [4, 1], [2, 2]
        @test _tail_ranks(weights, columns, eligible, 1.0, 8) == [1, 1]          # 5.75 - 3 - 2
        @test _tail_ranks(weights, columns, eligible, sqrt(0.5), 8) == [1, 2]    # then 0.5
        @test _tail_ranks(weights, columns, eligible, sqrt(0.2), 8) == [2, 2]
        @test _tail_ranks(weights, columns, eligible, 0.0, 3) == [1, 2]          # cap, strongest kept
    end

    @testset "the pivoted-QR tail is the exact residual; separated spectrum keeps the SVD rank" begin
        rng = MersenneTwister(11)
        singular_values = [10.0, 5.0, 1.0, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
        left_vectors = Matrix(qr(randn(rng, ComplexF64, 30, 8)).Q)
        right_vectors = Matrix(qr(randn(rng, ComplexF64, 8, 8)).Q)
        sketch = left_vectors * Diagonal(singular_values) * right_vectors'
        factorization = qr(sketch, ColumnNorm())
        weights = _row_weights(factorization)
        orthonormal = Matrix(factorization.Q)
        for kept = 0:8
            residual = sketch - orthonormal[:, 1:kept] * (orthonormal[:, 1:kept]' * sketch)
            @test isapprox(
                sum(weights[(kept+1):end]; init = 0.0),
                norm(residual)^2;
                rtol = 1e-8,
                atol = 1e-24,
            )
        end
        # The SVD keeps 3 at an allowance of 1e-2 (tail ~1e-3, and 1 without the third value).
        svd_rank =
            findfirst(kept -> sqrt(sum(abs2, singular_values[(kept+1):end])) <= 1e-2, 0:8) - 1
        @test svd_rank == 3
        @test _tail_ranks([weights], [1], [8], 1e-2, 8) == [svd_rank]
    end

    # The XX chain from the Neel state against the dense exp(-i t H); every stage of the step works.
    # `:maxdim`: the default per-bond ceiling starves a bulk quench from a product state (README,
    # "Defaults"), and both selections then stop at the same capped 6.1e-3 (suite 17959752).
    function dense_error(symmetry, rank_selection)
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
                order = 2,
                tol_basis = 1e-6,
                tol_trunc = 1e-10,
                work_ceiling_rule = :maxdim,
                rng = MersenneTwister(7),
                expansion = DDQRExpansion(rank_selection = rank_selection),
            )
        end
        return norm(dense_state(state) - exact) / norm(exact)
    end

    @testset "dense XX reference, symmetry $symmetry" for symmetry in (:U1, :none)
        error_svd = dense_error(symmetry, :svd)
        error_default = dense_error(symmetry, :auto)    # the rank-revealing QR
        @test error_svd < 5e-4
        @test error_default < 5e-4
        @test error_default <= 1.25 * error_svd
    end

    @testset "free-fermion magnetisation, Neel L = 12" begin
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, step_count, time_step = 12, 10, 0.05
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        exact = xx_free_fermion_sz(
            chain_length,
            step_count * time_step;
            J = 1.0,
            occupied = 1:2:chain_length,
        )
        state = neel_state(chain_length)
        for _ = 1:step_count
            cbe_bug_step!(
                state,
                hamiltonian,
                ComplexF64(-im * time_step);
                order = 2,
                rng = MersenneTwister(7),
                expansion = DDQRExpansion(rank_selection = :rrqr),
            )
        end
        magnetisation_error =
            maximum(abs.(real.(magnetisation(copy(state))) ./ real(overlap(state, state)) .- exact))
        @test magnetisation_error < 1e-4
    end

    @testset "an unknown selection is refused" begin
        set_symmetry!(:U1)
        clear_fusion_cache!()
        state = neel_state(4)
        @test_throws ArgumentError cbe_bug_step!(
            state,
            xxz_mpo(4; J = 1.0, delta = 0.0),
            ComplexF64(-0.1im);
            expansion = DDQRExpansion(rank_selection = :lu),
        )
    end
end
