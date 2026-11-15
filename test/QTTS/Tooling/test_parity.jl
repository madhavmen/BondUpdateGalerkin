# Reflection-parity (Z2, Z2 x Z2) QTT states and MPOs (`Tooling/parity.jl`) against dense references.
#
# 1D grid: 2^5 cell-centred points on (-1, 1); the reflection j -> 2^n - 1 - j (x -> -x) flips every
# bit. The Dirichlet Laplacian commutes with it, so it is a charge-0 operator, and an even field is a
# charge-0 state. 2D grid: 2^3 x 2^3 points on (-1, 1)^2, grouped and interleaved bit orderings; Rx
# flips the x bits and Ry the y bits, and the anisotropic Laplacian d_xx + d_yy / 2 commutes with both
# (charge (0, 0)). One BUG step and one TDVP2 step of the heat flow (tau = +dt) on the charged tensors
# are checked against the same steps under `:none` and against the dense exponential. Dense
# references are in the site basis (`tt_dense` / `op_dense`, site 1 fastest).

using Test, LinearAlgebra
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QTTS, BondUpdateGalerkin.Baselines

const PARITY_BITS = 5
const PARITY_POINTS = 2^PARITY_BITS
const PARITY_SPACING = 2.0 / PARITY_POINTS
const PARITY_XS = [-1.0 + (index + 0.5) * PARITY_SPACING for index = 0:(PARITY_POINTS-1)]
const PARITY_ORDERING = QTTOrdering((PARITY_BITS,))
const EVEN_FIELD = exp.(-PARITY_XS .^ 2 ./ 0.1) .+ 0.3 .* cos.(6pi .* PARITY_XS)
const ODD_FIELD = PARITY_XS .* exp.(-PARITY_XS .^ 2)
const LAPLACIAN = qtt_derivative(PARITY_BITS, PARITY_SPACING; order = 2, bc = :dirichlet0)

const PLANE_BITS = 3
const PLANE_POINTS = 2^PLANE_BITS
const PLANE_SPACING = 2.0 / PLANE_POINTS
const PLANE_XS = [-1.0 + (index + 0.5) * PLANE_SPACING for index = 0:(PLANE_POINTS-1)]

parity_field(cores) = vec(tt_dense(cores))
parity_relerr(a, b) = norm(a - b) / norm(b)

"A 2D field of reflection charge `(charge_x, charge_y)`: separable terms of definite parity per axis."
function plane_field(ordering, charge_x, charge_y)
    samples_x =
        charge_x == 0 ? [exp.(-PLANE_XS .^ 2 ./ 0.1), cos.(3pi .* PLANE_XS)] :
        [PLANE_XS .* exp.(-PLANE_XS .^ 2 ./ 0.2), sin.(2pi .* PLANE_XS)]
    samples_y =
        charge_y == 0 ? [exp.(-PLANE_XS .^ 2 ./ 0.3), cos.(pi .* PLANE_XS)] :
        [PLANE_XS, sin.(3pi .* PLANE_XS)]
    terms = [
        (
            1.0 / (index_x + index_y),
            qtt_embed(ordering; x = tt_from_samples(sample_x), y = tt_from_samples(sample_y)),
        ) for (index_x, sample_x) in enumerate(samples_x),
        (index_y, sample_y) in enumerate(samples_y)
    ]
    return tt_lincomb(vec(terms); tol = 1e-14)
end

function plane_laplacian(ordering)
    second = qtt_derivative(PLANE_BITS, PLANE_SPACING; order = 2, bc = :dirichlet0)
    return op_lincomb(
        [(1.0, qtt_embed(ordering; x = second)), (0.5, qtt_embed(ordering; y = second))];
        tol = 1e-13,
    )
end

"""
One step of `exp(time_step L)` per integrator in `integrators` (`:bug` order 2, `:tdvp2`): the charged
result against the same step under `:none` and against the dense exponential.
"""
function check_heat_steps(cores, laplacian_cores, ordering, time_step; integrators = (:bug, :tdvp2))
    exact = exp(time_step * op_dense(laplacian_cores)) * parity_field(cores)
    steppers = Dict(
        :bug =>
            (state, operator) -> cbe_bug_step!(
                state,
                operator,
                ComplexF64(time_step);
                order = 2,
                tol_basis = 1e-10,
                tol_trunc = 1e-12,
                maxdim = 32,
            ),
        :tdvp2 =>
            (state, operator) -> tdvp2_step!(
                state,
                operator,
                ComplexF64(time_step);
                maxdim = 32,
                weight_tol = 1e-12,
                maxiter = 60,
                conv_tol = 1e-12,
            ),
    )
    for step! in (steppers[integrator] for integrator in integrators)
        set_symmetry!(:Z2)
        charged_state = qtt_parity_mps(cores, ordering)
        step!(charged_state, qtt_parity_mpo(laplacian_cores, ordering))
        charged_field = parity_field(qtt_parity_cores(charged_state))
        set_symmetry!(:none)
        plain_state = qtt_mps(cores)
        step!(plain_state, qtt_to_mpo(laplacian_cores))
        plain_field = parity_field(qtt_cores(plain_state))
        @test parity_relerr(charged_field, plain_field) < 1e-8
        @test parity_relerr(charged_field, exact) < 1e-6
    end
end

@testset "QTT reflection parity" begin
    even_cores = tt_from_samples(EVEN_FIELD)
    odd_cores = tt_from_samples(ODD_FIELD)
    dense_laplacian = op_dense(LAPLACIAN)

    @testset "sector weights" begin
        even_weights = qtt_parity_weights(even_cores, PARITY_ORDERING)
        @test even_weights[(1,)] < 1e-12 * even_weights[(0,)]
        @test even_weights[(0,)] ≈ norm(EVEN_FIELD)^2 rtol = 1e-10
        odd_weights = qtt_parity_weights(odd_cores, PARITY_ORDERING)
        @test odd_weights[(0,)] < 1e-12 * odd_weights[(1,)]
        operator_weights = qtt_parity_weights(LAPLACIAN, PARITY_ORDERING; operator = true)
        @test operator_weights[(1,)] < 1e-12 * operator_weights[(0,)]
    end

    set_symmetry!(:Z2)
    clear_fusion_cache!()
    @testset "encode and decode" begin
        for (cores, field, charge) in ((even_cores, EVEN_FIELD, (0,)), (odd_cores, ODD_FIELD, (1,)))
            psi = qtt_parity_mps(cores, PARITY_ORDERING; charge = charge)
            @test parity_relerr(parity_field(qtt_parity_cores(psi)), field) < 1e-12
            # the sector copies are compressed away: the summed sector ranks are the field's ranks
            @test bond_dims(psi) == tt_ranks(cores)
        end
        mpo = qtt_parity_mpo(LAPLACIAN, PARITY_ORDERING)
        @test parity_relerr(op_dense(qtt_parity_mpo_cores(mpo)), dense_laplacian) < 1e-12
        # a mixed field is refused unless projected on purpose
        mixed = tt_from_samples(EVEN_FIELD .+ 0.1 .* ODD_FIELD)
        @test_throws ArgumentError qtt_parity_mps(mixed, PARITY_ORDERING)
        projected = qtt_parity_mps(mixed, PARITY_ORDERING; strict = false)
        @test parity_relerr(parity_field(qtt_parity_cores(projected)), EVEN_FIELD) < 1e-12
    end

    @testset "engine on Z2 tensors" begin
        mpo = qtt_parity_mpo(LAPLACIAN, PARITY_ORDERING)
        psi = qtt_parity_mps(even_cores, PARITY_ORDERING)
        applied = first(apply_mpo(mpo, psi; tol_trunc = 1e-13, maxdim = 1000))
        @test parity_relerr(parity_field(qtt_parity_cores(applied)), dense_laplacian * EVEN_FIELD) <
              1e-10
        # one heat step: dt |lambda_max| ~ 4, a stiff but resolvable step
        check_heat_steps(even_cores, LAPLACIAN, PARITY_ORDERING, 1e-3)
    end

    @testset "parallel modes on Z2 tensors" begin
        # `parallel = true` (two half-sweep tasks) is the serial method: with `exact = true` it must
        # reproduce it to roundoff. `parallel = :full` (K, L and S concurrently) is a different
        # integrator, graded against the dense flow and against itself under :none. Tasks run on
        # one thread too, so this holds at any thread count.
        time_step = 1e-3
        exact = exp(2 * time_step * dense_laplacian) * EVEN_FIELD
        function two_steps(symmetry, parallel)
            set_symmetry!(symmetry)
            state, operator, decode =
                symmetry === :Z2 ?
                (
                    qtt_parity_mps(even_cores, PARITY_ORDERING),
                    qtt_parity_mpo(LAPLACIAN, PARITY_ORDERING),
                    qtt_parity_cores,
                ) : (qtt_mps(even_cores), qtt_to_mpo(LAPLACIAN), qtt_cores)
            for _ = 1:2
                cbe_bug_step!(
                    state,
                    operator,
                    ComplexF64(time_step);
                    order = 2,
                    tol_basis = 1e-10,
                    tol_trunc = 1e-12,
                    maxdim = 32,
                    hermitian = true,
                    exact = true,
                    parallel = parallel,
                )
            end
            return parity_field(decode(state)), bond_dims(state)
        end
        serial_field, serial_bonds = two_steps(:Z2, false)
        half_field, half_bonds = two_steps(:Z2, true)
        @test parity_relerr(half_field, serial_field) < 1e-12
        @test half_bonds == serial_bonds
        full_field, _ = two_steps(:Z2, :full)
        plain_full_field, _ = two_steps(:none, :full)
        @test parity_relerr(full_field, exact) < 1e-6
        @test parity_relerr(full_field, plain_full_field) < 1e-8
        set_symmetry!(:Z2)
    end

    @testset "stiff heat step, 2^8 points" begin
        # dt |lambda_max| ~ 3e2 and the cos(64 pi x) mode decays by e^-200: the local exponentials
        # decay by many orders and a Z2 sector at the chain end is 2-dimensional, the two cases that
        # broke the Krylov stop tests (the state came back at 1e-23 of its norm, or the Lanczos
        # check threw, at 2^10 points). `exact = true` draws no random sketches. At 2^8 points the
        # frames reach the exact solution: measured errors 3.2e-13 (Z2) and 3.1e-13 (:none), gap
        # 4.5e-14. (At 2^10 points one such step leaves the basis budget unmet and Z2's per-sector
        # directions differ from :none's within the step error: 1.6e-3, 1.0e-3, gap 9.5e-4.)
        bits = 8
        spacing = 2.0 / 2^bits
        xs = [-1.0 + (index + 0.5) * spacing for index = 0:(2^bits-1)]
        field = exp.(-xs .^ 2 ./ 0.02) .+ 0.5 .* cos.(64pi .* xs) .* exp.(-xs .^ 2 ./ 0.2)
        cores = tt_from_samples(field; tol = 1e-14)
        laplacian = qtt_derivative(bits, spacing; order = 2, bc = :dirichlet0)
        ordering = QTTOrdering((bits,))
        time_step = 5e-3
        exact = exp(time_step * op_dense(laplacian)) * field
        step!(state, operator) = cbe_bug_step!(
            state,
            operator,
            ComplexF64(time_step);
            order = 1,
            tol_basis = 1e-8,
            tol_trunc = 1e-10,
            maxdim = 64,
            hermitian = true,
            exact = true,
        )
        set_symmetry!(:Z2)
        charged_state = qtt_parity_mps(cores, ordering)
        step!(charged_state, qtt_parity_mpo(laplacian, ordering))
        charged_field = parity_field(qtt_parity_cores(charged_state))
        set_symmetry!(:none)
        plain_state = qtt_mps(cores)
        step!(plain_state, qtt_to_mpo(laplacian))
        plain_field = parity_field(qtt_cores(plain_state))
        @test parity_relerr(charged_field, exact) < 1e-10
        @test parity_relerr(plain_field, exact) < 1e-10
        @test parity_relerr(charged_field, plain_field) < 1e-11
    end

    @testset "2D Z2 x Z2, $order ordering" for order in (:grouped, :interleaved)
        set_symmetry!(:Z2)
        ordering = QTTOrdering((PLANE_BITS, PLANE_BITS); order = order)
        laplacian = plane_laplacian(ordering)
        operator_weights = qtt_parity_weights(laplacian, ordering; operator = true)
        @test sum(weight for (charge, weight) in operator_weights if charge != (0, 0)) <
              1e-12 * operator_weights[(0, 0)]
        for charge in ((0, 0), (1, 0), (0, 1), (1, 1))
            cores = plane_field(ordering, charge...)
            weights = qtt_parity_weights(cores, ordering)
            @test weights[charge] ≈ sum(values(weights)) rtol = 1e-12
            psi = qtt_parity_mps(cores, ordering; charge = charge)
            @test parity_relerr(parity_field(qtt_parity_cores(psi)), parity_field(cores)) < 1e-12
            @test bond_dims(psi) == tt_ranks(cores)
        end
        # a field of charge (0, 0) is refused as charge (1, 0)
        even_plane = plane_field(ordering, 0, 0)
        @test_throws ArgumentError qtt_parity_mps(even_plane, ordering; charge = (1, 0))

        mpo = qtt_parity_mpo(laplacian, ordering)
        @test parity_relerr(op_dense(qtt_parity_mpo_cores(mpo)), op_dense(laplacian)) < 1e-12
        psi = qtt_parity_mps(even_plane, ordering)
        applied = first(apply_mpo(mpo, psi; tol_trunc = 1e-13, maxdim = 1000))
        @test parity_relerr(
            parity_field(qtt_parity_cores(applied)),
            op_dense(laplacian) * parity_field(even_plane),
        ) < 1e-10
        # The engine step runs on the interleaved ordering only: its bonds carry all four charges
        # (the grouped ones at most two), and compiling the Z2 x Z2 step paths dominates the cost.
        # dt |lambda_max| ~ 0.2 (8 points per axis, |lambda_max| ~ 1.5 * 4 / h^2)
        order === :interleaved &&
            check_heat_steps(even_plane, laplacian, ordering, 2e-3; integrators = (:bug,))
    end
    set_symmetry!(:none)
    clear_fusion_cache!()
end
