# The factorisation of a BUG step (`Core/TensorNetworks/sector_qr.jl`; USER 2026-11-30: the
# rank-revealing QR only, no SVD, under abelian symmetries):
#   - `factorization` resolves `:auto` to `:rrqr` (U(1), Z2, none) and to `:svd` under SU(2); an
#     unknown value, and `:rrqr` under SU(2), are refused; outside a step it is the SVD;
#   - `_qr_split` on a symmetric site tensor (both outer legs, U(1) and none): lossless, the
#     isometry orthonormal and `isometry * carried` the tensor; at a truncated rank the reported
#     discarded weight is the exact residual `||T - Q Q' T||^2` and fits its allowance;
#   - `_isometry_split` outside a step is the former SVD split, bit for bit;
#   - inside a `:rrqr` scope `canonical!` keeps the state and leaves exact isometries, and
#     `truncate_recursive!` stays within its budget against the uncut dense state (as the SVD);
#   - the polar frame's QR form keeps a nearly orthonormal frame's columns and leg;
#   - the trajectory coefficients' Gram is the snapshots' Gram;
#   - `R` read from a QR's packed factors (row weights, pivots, sizes, leading rows) equals
#     `factorization.R` bit for bit, and so do the trajectory coefficients built from it;
#   - the step: an XX domain wall and a Neel quench (U(1) and none, orders 1 and 2) against the
#     dense exp(-i t H), `:auto` (the rank-revealing QR) no less accurate than `:svd`.
# Seconds.

using Test, LinearAlgebra, Random, Telum
using Base.ScopedValues: with
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG:
    _FACTORIZATION,
    _resolve_factorization,
    _uses_rrqr,
    _qr_split,
    _isometry_split,
    _exact_tail_ranks,
    _tail_ranks,
    _qr_orthonormal_frame,
    _randomize_like,
    _trajectory_coefficients_rrqr,
    _r_row_weights,
    _r_diagonal,
    _r_rows,
    _r_columns,
    _r_leading_rows_adjoint

include(joinpath(@__DIR__, "..", "..", "..", "common", "dense_reference.jl"))

"Run `body` inside the rank-revealing QR's scope, as `cbe_bug_step!` runs a step."
rrqr(body) = with(body, _FACTORIZATION => :rrqr)

"A state with several charge sectors per bond: the Neel state after three XX steps (by the SVD)."
function grown_state(symmetry; chain_length = 8)
    set_symmetry!(symmetry)
    clear_fusion_cache!()
    state = neel_state(chain_length)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    for _ = 1:3
        cbe_bug_step!(
            state,
            hamiltonian,
            ComplexF64(-0.2im);
            work_ceiling_rule = :maxdim,
            factorization = :svd,
        )
    end
    return state
end

"`isometry * carried` in `tensor`'s leg order, for a split off leg `fl` (1 or 3)."
reassemble(split, fl) =
    TLArray(
        fl == 3 ? contract(split.isometry, (3,), split.carried, (1,)) :
        contract(split.carried, (2,), split.isometry, (1,)),
    )

"The isometry defect of a split's isometry over every leg but `fl`."
isometry_defect(isometry, fl) =
    fl == 3 ? left_isometry_defect(isometry) : right_isometry_defect(isometry)

@testset "the step's factorisation (sector_qr.jl)" begin
    @testset "factorization resolves per symmetry; outside a step it is the SVD" begin
        for symmetry in (:U1, :Z2, :none)
            set_symmetry!(symmetry)
            @test _resolve_factorization(:auto) === :rrqr
            @test _resolve_factorization(:rrqr) === :rrqr
            @test _resolve_factorization(:svd) === :svd
        end
        set_symmetry!(:SU2)
        @test _resolve_factorization(:auto) === :svd
        @test_throws ArgumentError _resolve_factorization(:rrqr)
        set_symmetry!(:U1)
        @test_throws ArgumentError _resolve_factorization(:lu)
        @test !_uses_rrqr()
        @test rrqr(_uses_rrqr)
        @test_throws ArgumentError cbe_bug_step!(
            neel_state(4),
            xxz_mpo(4; J = 1.0, delta = 0.0),
            ComplexF64(-0.1im);
            factorization = :lu,
        )
    end

    # The tail of a graded R is summed from the smallest row up: `16 + 1e-17 + 1e-18` rounds to 16,
    # so the total-minus-kept difference called the tail zero after one row (hov10diag2 18328901:
    # a zero budget cut a stiff heat bond from 16 to 8 and lost 6e-10 of the state).
    @testset "_tail_ranks: graded rows, no cancellation" begin
        graded = [[16.0, 1e-17, 1e-18]]
        @test _tail_ranks(graded, [1], [3], 0.0, 8) == [3]
        @test _tail_ranks(graded, [1], [3], sqrt(1.5e-18), 8) == [2]
        @test _tail_ranks(graded, [1], [3], sqrt(1.2e-17), 8) == [1]
        graded_matrix = Matrix(Diagonal([4.0, 1e-8, 1e-9]))
        ranks, tail = _exact_tail_ranks([qr(graded_matrix, ColumnNorm())], 1.0, 0.0, 8)
        @test ranks == [3] && tail == 0.0
    end

    @testset "_qr_split: lossless and exact tails, symmetry $symmetry" for symmetry in (:U1, :none)
        state = grown_state(symmetry)
        canonical!(state, 4)
        tensor = state[4]
        total = norm(tensor)^2
        for fl in (1, 3)
            split = _qr_split(tensor, fl, "qrT")
            @test norm(TLArray(reassemble(split, fl) - tensor)) <= 1e-12 * norm(tensor)
            @test isometry_defect(split.isometry, fl) <= 1e-12
            @test norm(split.isometry)^2 ≈ leg_dim(split.isometry, fl)
            @test split.kept + split.discarded ≈ total
            @test split.discarded <= 1e-24 * total
            # a truncated rank: the reported weight is the exact residual, within the allowance
            allowance = 0.3 * norm(tensor)
            cut = _qr_split(
                tensor,
                fl,
                "qrT";
                ranks = factorizations ->
                    first(_exact_tail_ranks(factorizations, 1.0, allowance, typemax(Int))),
            )
            @test leg_dim(cut.isometry, fl) < leg_dim(split.isometry, fl)
            residual = norm(TLArray(reassemble(cut, fl) - tensor))^2
            @test residual ≈ cut.discarded rtol = 1e-8
            @test sqrt(cut.discarded) <= allowance
            @test isometry_defect(cut.isometry, fl) <= 1e-12
        end
    end

    @testset "_isometry_split outside a step is the SVD split, symmetry $symmetry" for symmetry in
                                                                                         (:U1, :none)
        state = grown_state(symmetry)
        canonical!(state, 4)
        tensor = state[4]
        isometry, carried = _isometry_split(tensor, 3)
        reference = svd(tensor, (1, 2); cutoff = 0.0)
        @test norm(TLArray(isometry - TLArray(reference.U))) == 0
        @test norm(TLArray(carried - TLArray(reference.S * reference.Vd))) == 0
        # inside the scope: the QR's split, the same tensor
        qr_isometry, qr_carried = rrqr(() -> _isometry_split(tensor, 1))
        reassembled = TLArray(contract(qr_carried, (2,), qr_isometry, (1,)))
        @test norm(TLArray(reassembled - tensor)) <= 1e-12 * norm(tensor)
        @test right_isometry_defect(qr_isometry) <= 1e-12
    end

    @testset "canonical! under the rank-revealing QR, symmetry $symmetry" for symmetry in
                                                                              (:U1, :none)
        state = grown_state(symmetry)
        reference = copy(state)
        rrqr() do
            canonical!(state, 1)
            canonical!(state, length(state))
            canonical!(state, 4)
        end
        @test abs(overlap(reference, state)) ≈ real(overlap(reference, reference)) rtol = 1e-12
        @test norm(dense_state(state) - dense_state(reference)) <=
              1e-12 * norm(dense_state(reference))
        for site = 1:3
            @test left_isometry_defect(state[site]) <= 1e-12
        end
        for site = 5:length(state)
            @test right_isometry_defect(state[site]) <= 1e-12
        end
    end

    @testset "truncate_recursive! within its budget, symmetry $symmetry" for symmetry in
                                                                             (:U1, :none)
        state = grown_state(symmetry)
        exact = dense_state(state)
        budget = 1e-2
        for factorization in (:svd, :rrqr)
            trial = copy(state)
            # the compression runs from the centre, as `_assemble_and_compress!` calls it
            _, worst, cumulative, capped = with(_FACTORIZATION => factorization) do
                canonical!(trial, 5)
                truncate_recursive!(trial, 5; maxdim = 64, weight_tol = budget)
            end
            actual = norm(dense_state(trial) - exact) / norm(exact)
            @test !capped
            @test cumulative <= budget * (1 + 1e-8)
            @test actual <= cumulative * (1 + 1e-8) + 1e-13
            @test worst <= cumulative + 1e-15
            @test maximum(bond_dims(trial)) < maximum(bond_dims(state))     # it did cut
            @info "truncate_recursive!" symmetry factorization actual cumulative bond_dims(trial)
        end
    end

    @testset "the polar frame's QR form keeps the columns, symmetry $symmetry" for symmetry in
                                                                                   (:U1, :none)
        state = grown_state(symmetry)
        canonical!(state, 5)
        frame = state[3]                                   # a left isometry
        noise = _randomize_like(frame, MersenneTwister(5))
        perturbed = TLArray(frame + (1e-6 / norm(noise)) * noise)
        orthonormal = rrqr(() -> _qr_orthonormal_frame(perturbed, :left))
        @test left_isometry_defect(orthonormal) <= 1e-13
        @test leg_dim(orthonormal, 3) == leg_dim(perturbed, 3)
        @test norm(TLArray(orthonormal - perturbed)) <= 1e-5
    end

    @testset "trajectory coefficients: the Gram of the kept rows" begin
        rng = MersenneTwister(9)
        snapshots = randn(rng, ComplexF64, 8, 20)
        everything = _trajectory_coefficients_rrqr(snapshots, 1.0, 0.0)
        @test everything * everything' ≈ snapshots * snapshots' rtol = 1e-10
        @test size(_trajectory_coefficients_rrqr(snapshots, 1.0, 1e6), 2) == 0
        amplitude = 0.5
        scaled = _trajectory_coefficients_rrqr(snapshots, amplitude, 0.0)
        @test scaled * scaled' ≈ amplitude^2 * snapshots * snapshots' rtol = 1e-10
    end

    # The rank rules read `R` from the packed factors instead of `factorization.R` (a fresh copy
    # per access): the same numbers to the bit, so no rank decision moves.
    @testset "R read from the packed factors equals factorization.R bit for bit" begin
        rng = MersenneTwister(17)
        for (rows, columns) in ((9, 4), (4, 9), (6, 6), (8, 2050)),
            pivoted in (true, false)

            matrix = randn(rng, ComplexF64, rows, columns)
            factorization = pivoted ? qr(matrix, ColumnNorm()) : qr(matrix)
            triangle = factorization.R
            @test _r_row_weights(factorization) == vec(sum(abs2, triangle; dims = 2))
            @test _r_diagonal(factorization) == diag(triangle)
            @test (_r_rows(factorization), _r_columns(factorization)) == size(triangle)
            for kept in (1, size(triangle, 1))
                @test _r_leading_rows_adjoint(factorization, kept) == Matrix(triangle[1:kept, :]')
            end
        end
        # the trajectory coefficients against the former reading of `R`, bit for bit
        snapshots = randn(rng, ComplexF64, 12, 2050)
        snapshots[7:end, :] .*= 1e-11    # six strong rows: the prefilter keeps those six
        amplitude, allowance = 0.7, 1e-8
        factor = qr(copy(snapshots), ColumnNorm())
        row_norms = vec(sqrt.(sum(abs2, factor.R; dims = 2)))
        kept = something(findfirst(row_norm -> amplitude * row_norm <= allowance, row_norms), 0) - 1
        kept < 0 && (kept = length(row_norms))
        @test kept == 6
        triangle = qr(Matrix(factor.R[1:kept, :]')).R
        former = amplitude .* (Matrix(factor.Q)[:, 1:kept] * triangle')
        @test _trajectory_coefficients_rrqr(snapshots, amplitude, allowance) == former
    end

    # The XX chain against the dense exp(-i t H). `:maxdim`: the default per-bond ceiling starves a
    # bulk quench from a product state (README, "Defaults").
    function dense_error(symmetry, start, order, factorization)
        set_symmetry!(symmetry)
        clear_fusion_cache!()
        chain_length, step_count, time_step = 8, 5, 0.1
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        state = start(chain_length)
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
                factorization = factorization,
            )
        end
        return norm(dense_state(state) - exact) / norm(exact), maximum(bond_dims(state))
    end

    @testset "dense XX reference, $name, order $order, symmetry $symmetry" for (name, start) in
                                                                               (
            ("domain wall", domain_wall_state),
            ("Neel", neel_state),
        ),
        order in (1, 2),
        symmetry in (:U1, :none)

        error_svd, rank_svd = dense_error(symmetry, start, order, :svd)
        error_rrqr, rank_rrqr = dense_error(symmetry, start, order, :auto)
        @info "dense XX" name order symmetry error_svd error_rrqr rank_svd rank_rrqr
        # the absolute bounds only say the step works; the comparison is the claim
        bound = order == 1 ? 1e-1 : 5e-4
        @test error_svd < bound
        @test error_rrqr < bound
        @test error_rrqr <= 1.25 * error_svd + 1e-12
        @test rank_rrqr <= 2 * rank_svd
    end
end
