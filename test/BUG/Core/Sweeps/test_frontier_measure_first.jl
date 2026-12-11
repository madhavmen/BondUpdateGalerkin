# The order-p closure's frontier sweeps measure first (`_measured_half`, Sweeps/frontier_closure.jl):
# an enriching half-sweep runs only when a bond exceeds its share, and a quiet bond's exact leak is
# taken from its two-site block alone (`_theta_onto_left` / `_theta_onto_right`), without the
# isometry split of the bond frame. Sized to run in seconds (Heisenberg, L = 8, U(1), exact
# selection; only the `fold` case draws random numbers, from seeded streams). Checks:
#   - the two-site block equals the frame route's `frame_theta(_frame_onto_*)` on every bond of
#     both halves;
#   - an enriching sweep whose bonds are all quiet leaves the frames, their generation and their
#     tensors untouched, with the leaks of a measuring sweep;
#   - where bonds exceed their share, each measured-first half returns what the enriching
#     half-sweep alone returns, and the sweep grows the frames so the frontier leaks less;
#   - under `fold` (BUG2's default; the leak is a sampled holdout) the measured-first half returns
#     the enriching half's result and leaves the RNG stream where the enriching half leaves it,
#     both when every bond is quiet and when the half enriches.

using Test, LinearAlgebra, Random, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG:
    frames_from_state,
    _frontier_mps,
    _project_root,
    _root_generator,
    _projected_frontiers,
    _theta_onto_left,
    _theta_onto_right,
    _frame_onto_left,
    _frame_onto_right,
    _measured_half,
    _frontier_left,
    _frontier_right,
    _frontier_sweep!,
    KrylovFrontier,
    basis_allocation,
    AdaptiveBudget,
    resolve_krylov_recurrence,
    DDQRExpansion,
    ADAPTIVE_GROWTH,
    apply_zero_site

# `||a - b||` of the difference itself (the tensors share legs), not from inner products.
tensor_distance(a, b) = norm(TLArray(a - b))

"The Neel state after two order-1 steps, so every bond carries several sectors."
function entangled_heisenberg(chain_length)
    set_symmetry!(:U1)
    clear_fusion_cache!()
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 1.0)
    state = neel_state(chain_length)
    for _ = 1:2
        cbe_bug_step!(
            state,
            hamiltonian,
            ComplexF64(-0.3im);
            order = 1,
            maxdim = 64,
            tol_basis = 1e-10,
            tol_trunc = 1e-12,
            rng = MersenneTwister(3),
        )
    end
    return state, hamiltonian
end

# The degree-1 frontier `F_1 = tau B S0` of `state` on `frames`, as the closure builds it.
function first_frontier(state, hamiltonian, frames, time_step)
    root_operator = _root_generator(hamiltonian, frames)
    root_start = _project_root(state, frames)
    core = only(
        _projected_frontiers(
            vector -> apply_zero_site(root_operator, vector),
            root_start,
            time_step,
            1,
        ),
    )
    return KrylovFrontier(core, 1, frames.gen)
end

@testset "frontier sweeps measure first (frontier_closure.jl)" begin
    chain_length, root_link = 8, 4
    time_step = ComplexF64(-0.2im)
    state, hamiltonian = entangled_heisenberg(chain_length)
    state_norm = norm(state[state.center])
    expansion = resolve_krylov_recurrence(DDQRExpansion(), true)
    # the closure's expansion settings at basis tolerance `tolerance`, as `cbe_bug_step!` passes them
    function closure_settings(tolerance)
        allocation = basis_allocation(
            AdaptiveBudget(tolerance, 0.0, 1.0),
            chain_length - 1;
            tau = time_step,
            nrm = state_norm,
        )
        settings = (
            growth = ADAPTIVE_GROWTH,
            exact = true,
            alloc = allocation,
            workcap = 64,
            expansion = expansion,
        )
        return allocation, settings
    end

    @testset "the two-site block equals the frame route's" begin
        frames = frames_from_state(state, hamiltonian, root_link)
        frontier = first_frontier(state, hamiltonian, frames, time_step)
        left_mps = _frontier_mps(state, frames, frontier.core)
        canonical!(left_mps, 1)
        carry = nothing
        for bond = 1:root_link
            frame = frames.left_frames[bond]
            site_core = carry === nothing ? left_mps[bond] : contract(carry, (2,), left_mps[bond], (1,))
            block = _theta_onto_left(frame, site_core, left_mps[bond+1])
            reference = frame_theta(_frame_onto_left(frame, site_core, left_mps[bond+1]))
            @test tensor_distance(block, reference) <= 1e-12 * norm(reference)
            carry = contract(frame', (1, 2), site_core, (1, 2))
        end
        right_mps = _frontier_mps(state, frames, frontier.core)
        canonical!(right_mps, chain_length)
        carry = nothing
        for bond = (chain_length-1):-1:root_link
            frame = frames.right_frames[bond]
            site_core =
                carry === nothing ? right_mps[bond+1] : contract(right_mps[bond+1], (3,), carry, (1,))
            block = _theta_onto_right(right_mps[bond], site_core, frame)
            reference = frame_theta(_frame_onto_right(right_mps[bond], site_core, frame))
            @test tensor_distance(block, reference) <= 1e-12 * norm(reference)
            carry = contract(site_core, (2, 3), frame', (2, 3))
        end
    end

    @testset "an all-quiet enriching sweep leaves the frames untouched" begin
        # a loose tolerance: every bond within its share
        allocation, settings = closure_settings(1e2)
        frames = frames_from_state(state, hamiltonian, root_link)
        left_before, right_before = copy(frames.left_frames), copy(frames.right_frames)
        frontier = first_frontier(state, hamiltonian, frames, time_step)
        measured = _frontier_sweep!(
            frames,
            state,
            hamiltonian,
            frontier,
            time_step,
            allocation,
            settings;
            enrich = false,
            nrm = state_norm,
        )
        enriched = _frontier_sweep!(
            frames,
            state,
            hamiltonian,
            frontier,
            time_step,
            allocation,
            settings;
            enrich = true,
            nrm = state_norm,
        )
        @test measured.leak > 0                       # the test measures a nonzero action
        @test enriched.added == 0 && enriched.met
        @test frames.gen == 0
        @test all(frames.left_frames[bond] === left_before[bond] for bond = 1:root_link)
        @test all(
            frames.right_frames[bond] === right_before[bond] for
            bond = root_link:(chain_length-1)
        )
        @test enriched.leaks_left ≈ measured.leaks_left rtol = 1e-12
        @test enriched.leaks_right ≈ measured.leaks_right rtol = 1e-12
    end

    @testset "bonds over their share: the enriching half-sweep's result" begin
        allocation, settings = closure_settings(1e-10)
        frames = frames_from_state(state, hamiltonian, root_link)
        frontier = first_frontier(state, hamiltonian, frames, time_step)
        frontier_mps = _frontier_mps(state, frames, frontier.core)
        sweep_settings = (gen = 1, workcap = 64, amp = 1.0, bonds = false)
        for (half_sweep, bonds) in (
            (_frontier_left, 1:root_link),
            (_frontier_right, root_link:(chain_length-1)),
        )
            first_measured = _measured_half(
                half_sweep,
                copy(frontier_mps),
                hamiltonian,
                frames,
                time_step,
                allocation,
                settings;
                enrich = true,
                fold = false,
                nsample = 0,
                rng = MersenneTwister(7),
                sweep_settings...,
            )
            direct = half_sweep(
                copy(frontier_mps),
                hamiltonian,
                frames,
                time_step,
                allocation,
                settings;
                enrich = true,
                fold = false,
                nsample = 0,
                rng = MersenneTwister(7),
                sweep_settings...,
            )
            @test direct.added > 0                    # the half enriched, so both passes ran
            @test first_measured.added == direct.added
            @test first_measured.leak == direct.leak
            @test all(
                tensor_distance(first_measured.frames[bond], direct.frames[bond]) == 0 for
                bond in bonds
            )
            # both passes' two-site actions are counted
            @test first_measured.n_h2 == direct.n_h2 + length(bonds)
        end
        before = _frontier_sweep!(
            frames,
            state,
            hamiltonian,
            frontier,
            time_step,
            allocation,
            settings;
            enrich = true,
            nrm = state_norm,
        )
        @test before.added > 0 && frames.gen == 1
        after = _frontier_sweep!(
            frames,
            state,
            hamiltonian,
            first_frontier(state, hamiltonian, frames, time_step),
            time_step,
            allocation,
            settings;
            enrich = false,
            nrm = state_norm,
        )
        @test after.leak < before.leak
    end

    @testset "fold: measured on a copy of the stream" begin
        sweep_settings = (gen = 1, workcap = 64, amp = 1.0, bonds = false)
        # 1e2: every bond quiet, so the measuring pass is the result; 1e-10: the half enriches
        for tolerance in (1e2, 1e-10)
            allocation, settings = closure_settings(tolerance)
            frames = frames_from_state(state, hamiltonian, root_link)
            frontier = first_frontier(state, hamiltonian, frames, time_step)
            frontier_mps = _frontier_mps(state, frames, frontier.core)
            for (half_sweep, bonds, old_frames) in (
                (_frontier_left, 1:root_link, frames.left_frames),
                (_frontier_right, root_link:(chain_length-1), frames.right_frames),
            )
                measured_stream, direct_stream = MersenneTwister(11), MersenneTwister(11)
                first_measured = _measured_half(
                    half_sweep,
                    copy(frontier_mps),
                    hamiltonian,
                    frames,
                    time_step,
                    allocation,
                    settings;
                    enrich = true,
                    fold = true,
                    nsample = 0,
                    rng = measured_stream,
                    sweep_settings...,
                )
                direct = half_sweep(
                    copy(frontier_mps),
                    hamiltonian,
                    frames,
                    time_step,
                    allocation,
                    settings;
                    enrich = true,
                    fold = true,
                    nsample = 0,
                    rng = direct_stream,
                    sweep_settings...,
                )
                @test first_measured.added == direct.added
                @test first_measured.leak ≈ direct.leak rtol = 1e-10
                # the two streams advanced by the same draws
                @test rand(measured_stream, UInt64) == rand(direct_stream, UInt64)
                if tolerance > 1
                    @test direct.added == 0
                    @test all(
                        tensor_distance(first_measured.frames[bond], old_frames[bond]) == 0 for
                        bond in bonds
                    )
                else
                    @test direct.added > 0
                    @test all(
                        tensor_distance(first_measured.frames[bond], direct.frames[bond]) == 0
                        for bond in bonds
                    )
                end
            end
        end
    end
end
