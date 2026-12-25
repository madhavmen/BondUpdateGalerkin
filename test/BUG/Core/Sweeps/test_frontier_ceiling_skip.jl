# The order-2 closure skips a frontier bond whose old frame already has its work ceiling's width
# (`_frame_at_ceiling`): the CBE and the Krylov stage return that frame unchanged there and draw no
# random numbers, so the step with the skip is the step that still runs both stages. XX chain
# (L = 10, maxdim 4, a large step, so the central frames reach their ceilings), BUG2 with the
# holdout-ranked randomised CBE and the tolerance-only Krylov chain (the expansion this fixture was
# made with; the default fixed sketch grows the frames more slowly), U(1) and no symmetry, one seeded step with the skip and one without:
#   - the same evolved state (dense) and bond dimensions, to round-off;
#   - fixture guard: skipped bonds exist; they ran no one-site application and report the verdict of
#     the chain they replace (work limited, Krylov unmet), and without the skip the same bonds ran
#     the chain and added nothing;
#   - fewer one-site applications in the closure, the same step-level verdicts.
# Seconds.

using Test, LinearAlgebra, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG: _SKIP_FRAMES_AT_CEILING

include(joinpath(@__DIR__, "..", "..", "..", "common", "dense_reference.jl"))

@testset "closure skips frontier frames at the work ceiling, symmetry $symmetry" for symmetry in
                                                                                    (:U1, :none)
    set_symmetry!(symmetry)
    clear_fusion_cache!()
    chain_length, maxdim = 10, 4
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    time_step = ComplexF64(-0.3im)
    step_settings = (
        order = 2,
        maxdim = maxdim,
        tol_basis = 1e-10,
        tol_trunc = 1e-12,
        tol_root = 1e-12,
        expansion = DDQRExpansion(mode = :rank_adaptive, krylov_fixed_depth = 0),
    )

    # entangle the Neel state up to maxdim, so the closure frontiers leak at the central bonds
    # (`:maxdim` here: the default per-bond ceiling grows a product state slowly); the step under
    # test keeps the default rule, whose central ceilings are d*maxdim = 8
    start_state = neel_state(chain_length)
    for _ = 1:4
        cbe_bug_step!(start_state, hamiltonian, time_step; step_settings..., work_ceiling_rule = :maxdim)
    end
    @test maximum(bond_dims(start_state)) == maxdim       # fixture guard: maxdim binds

    # one step from `start_state`, with or without the skip, from the same random stream
    function seeded_step(skip::Bool)
        state = deepcopy(start_state)
        _SKIP_FRAMES_AT_CEILING[] = skip
        info = try
            cbe_bug_step!(state, hamiltonian, time_step; step_settings..., rng = MersenneTwister(7))
        finally
            _SKIP_FRAMES_AT_CEILING[] = true
        end
        return state, info
    end
    skipping_state, skipping = seeded_step(true)
    running_state, running = seeded_step(false)

    # the same state: the skipped stages could not change a frame
    skipping_vector, running_vector = dense_state(skipping_state), dense_state(running_state)
    state_difference = norm(skipping_vector - running_vector) / norm(running_vector)
    println("FRONTIER-CEILING-SKIP symmetry=$symmetry state_difference=$state_difference")
    @test state_difference < 1e-12
    @test bond_dims(skipping_state) == bond_dims(running_state)

    # the same bond entries in the same order; the skipped ones are frontier bonds at the ceiling
    @test length(skipping.ledger.bond_log) == length(running.ledger.bond_log)
    skipped_at_ceiling = [
        index for (index, entry) in enumerate(skipping.ledger.bond_log) if
        get(entry, :at_ceiling, false)
    ]
    println("FRONTIER-CEILING-SKIP symmetry=$symmetry skipped_bonds=$(length(skipped_at_ceiling))")
    @test !isempty(skipped_at_ceiling)                    # fixture guard: the skip happened
    for index in skipped_at_ceiling
        skipped_entry = skipping.ledger.bond_log[index]
        running_entry = running.ledger.bond_log[index]
        @test (skipped_entry.bond, skipped_entry.side) == (running_entry.bond, running_entry.side)
        @test haskey(skipped_entry, :frontier)
        @test skipped_entry.n_h1 == 0 && skipped_entry.n_probes == 0
        @test skipped_entry.workcap && !skipped_entry.met && :krylov in skipped_entry.unmet
        # the stages the skip replaces: they ran, added nothing, and gave the same verdict
        @test running_entry.n_h1 > 0
        @test running_entry.added == 0 && skipped_entry.added == 0
        @test running_entry.width == skipped_entry.width
        @test running_entry.workcap && !running_entry.met
    end
    @test skipping.ledger.n_h1_closure < running.ledger.n_h1_closure
    @test skipping.ledger.tolerance_met == running.ledger.tolerance_met
    @test skipping.ledger.workcap_reached == running.ledger.workcap_reached
    @test Set(skipping.ledger.unmet) == Set(running.ledger.unmet)
end
set_symmetry!(:U1)
