# A BUG step does not depend on the gauge centre of its input state.
#
# The step's projection check (`_projection_miss`) chains one-leg splits of the state; a state
# gauged to a centre > 1 once made two of those splits share an index (the default "qrR" tag with
# coinciding arrows) and the step threw. Here the same field, gauged to every centre, takes one
# order-2 step of the periodic 2D heat equation (a linear flow, exponential root, no symmetry);
# every result must equal the centre-1 step to the step's tolerances (the randomised expansion
# sees gauge-rotated tensors, so the agreement is to tolerance, not to roundoff).

using Test, LinearAlgebra, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QTTS

include(joinpath(@__DIR__, "..", "..", "common", "qtt_fixtures.jl"))

set_symmetry!(:none)
clear_fusion_cache!()

@testset "BUG step from every gauge centre" begin
    grid = qtt_grid(3, 3; x = (0.0, 1.0), y = (0.0, 1.0))
    diffusivity = 0.01
    heat = LinearFlow(
        qtt_op(grid, [
            (diffusivity, qtt_d(grid, :x, 2; bc = :periodic), nothing),
            (diffusivity, nothing, qtt_d(grid, :y, 2; bc = :periodic)),
        ]),
        1.0,
    )
    site_count = 6
    field = _random_tt(_tt_ranks(site_count, 4); rng = MersenneTwister(5))
    step_settings = (order = 2, root = :exp, maxdim = 64, tol_basis = 1e-10, tol_trunc = 1e-12)
    function step_from(centre)
        psi = qtt_mps(field; center = centre)
        report = qtt_bug_step!(psi, heat, 0.0, 0.05; step_settings...)
        return vec(tt_dense(qtt_cores(psi))), report
    end
    reference, _ = step_from(1)
    @test norm(reference) > 0
    for centre = 2:site_count
        state, _ = step_from(centre)
        @test _relerr(state, reference) < 1e-7
    end
end
