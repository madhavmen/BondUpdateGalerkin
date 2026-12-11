# The order-p closure's frontier sweeps reuse environments built before them, rather than
# rebuilding them per step (Sweeps/half_sweeps.jl, RankAdaptation/krylov_closure_frames.jl):
#   - the BUG half-sweeps' environment chains through their new frames ARE the closure's frame
#     chains (`_side_cache!`), as are `frames_from_state`'s;
#   - each half-sweep's environment stack, taken from the other side's frame chain with the link
#     legs renamed (`_seed_stacks!`), equals the stack built from the frontier MPS, at every root;
#   - a frontier sweep on seeded caches returns what it returns on empty ones.
# Heisenberg, L = 8, U(1), exact selection (no random numbers drawn), so it runs in seconds.

using Test, LinearAlgebra, Random, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG:
    frames_from_state,
    _frontier_mps,
    _project_root,
    _root_generator,
    _projected_frontiers,
    _side_cache!,
    _seed_stacks!,
    _half_left!,
    _half_right!,
    _HalfAcc,
    _HalfSweepCtx,
    _frontier_sweep!,
    KLFrames,
    KrylovFrontier,
    AdaptiveLedger,
    basis_allocation,
    AdaptiveBudget,
    resolve_krylov_recurrence,
    DDQRExpansion,
    ADAPTIVE_GROWTH,
    apply_zero_site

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

# The same frames with empty caches: every environment is then built by `_side_cache!`.
uncached(frames) = KLFrames(
    copy(frames.left_frames),
    copy(frames.right_frames),
    frames.root_link,
    frames.lenv,
    frames.renv,
    frames.gen,
)

# Whether two environments (an `MPOLink`'s tensor, `nothing` at a boundary, `missing` where a
# sweep never reads) are the same: same legs, same entries.
function same_environment(first_env, second_env)
    ismissing(first_env) && return ismissing(second_env)
    first_env === nothing && return second_env === nothing
    (ismissing(second_env) || second_env === nothing) && return false
    Telum.inds(first_env) == Telum.inds(second_env) || return false
    return norm(TLArray(first_env - second_env)) <= 1e-14 * max(norm(first_env), 1.0)
end

same_chain(first_chain, second_chain, bonds) =
    all(same_environment(first_chain[bond].E, second_chain[bond].E) for bond in bonds)

@testset "frontier setup reuses environments (krylov_closure_frames.jl)" begin
    chain_length = 8
    time_step = ComplexF64(-0.2im)
    state, hamiltonian = entangled_heisenberg(chain_length)
    state_norm = norm(state[state.center])
    expansion = resolve_krylov_recurrence(DDQRExpansion(), true)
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

    @testset "the BUG half-sweeps' chains are the frame chains" begin
        root_link = 4
        allocation, settings = closure_settings(1e-10)
        context = _HalfSweepCtx(
            hamiltonian,
            time_step,
            0.0,
            root_link,
            allocation,
            expansion,
            (growth = ADAPTIVE_GROWTH, exact = true, alloc = allocation, workcap = 64),
            64,
            Any[],
            Float64[],
            false,
        )
        left_frames = Vector{Any}(undef, root_link)
        right_frames = Vector{Any}(undef, chain_length - 1)
        expanded = zeros(Int, chain_length - 1)
        left_acc, right_acc = _HalfAcc(), _HalfAcc()
        left_root = _half_left!(
            copy(state),
            left_frames,
            expanded,
            zeros(Int, chain_length - 1),
            left_acc,
            AdaptiveLedger(),
            MersenneTwister(1),
            context,
        )
        right_root, _ = _half_right!(
            copy(state),
            right_frames,
            expanded,
            zeros(Int, chain_length - 1),
            right_acc,
            AdaptiveLedger(),
            MersenneTwister(2),
            context,
        )
        frames = KLFrames(left_frames, right_frames, root_link, left_root, right_root, 0)
        frontier_mps = _frontier_mps(state, frames, _project_root(state, frames))
        left_chain, _ = _side_cache!(frames, frontier_mps, hamiltonian, :left)
        right_chain, _ = _side_cache!(frames, frontier_mps, hamiltonian, :right)
        @test same_chain(left_acc.chain, left_chain, 1:root_link)
        @test same_chain(right_acc.chain, right_chain, root_link:(chain_length-1))
    end

    @testset "seeded stacks equal built stacks (root $root_link)" for root_link in (1, 4, 7)
        frames = frames_from_state(state, hamiltonian, root_link)
        frontier_mps = _frontier_mps(state, frames, _project_root(state, frames))
        reference = uncached(frames)
        left_chain, left_stack = _side_cache!(reference, frontier_mps, hamiltonian, :left)
        right_chain, right_stack = _side_cache!(reference, frontier_mps, hamiltonian, :right)
        # `frames_from_state` keeps its chains, and they are the frame chains
        @test same_chain(frames.lcache.chain, left_chain, 1:root_link)
        @test same_chain(frames.rcache.chain, right_chain, root_link:(chain_length-1))
        _seed_stacks!(frames, frontier_mps, hamiltonian)
        @test all(
            same_environment(frames.lcache.stack[link], left_stack[link]) for
            link = 1:(chain_length+1)
        )
        @test all(
            same_environment(frames.rcache.stack[link], right_stack[link]) for
            link = 1:(chain_length+1)
        )
    end

    @testset "a sweep on seeded caches returns what it does on empty ones" begin
        root_link = 4
        for (tolerance, enrich) in ((1e-10, false), (1e-10, true))
            allocation, settings = closure_settings(tolerance)
            seeded = frames_from_state(state, hamiltonian, root_link)
            unseeded = uncached(seeded)
            root_operator = _root_generator(hamiltonian, seeded)
            core = only(
                _projected_frontiers(
                    vector -> apply_zero_site(root_operator, vector),
                    _project_root(state, seeded),
                    time_step,
                    1,
                ),
            )
            sweep(frames) = _frontier_sweep!(
                frames,
                state,
                hamiltonian,
                KrylovFrontier(core, 1, frames.gen),
                time_step,
                allocation,
                settings;
                enrich = enrich,
                nrm = state_norm,
            )
            on_seeded, on_unseeded = sweep(seeded), sweep(unseeded)
            @test on_seeded.leaks_left ≈ on_unseeded.leaks_left rtol = 1e-12
            @test on_seeded.leaks_right ≈ on_unseeded.leaks_right rtol = 1e-12
            @test on_seeded.added == on_unseeded.added
            enrich && @test on_seeded.added > 0
            @test seeded.gen == unseeded.gen
            frame_distance(first_frame, second_frame) =
                norm(TLArray(first_frame - second_frame)) / norm(second_frame)
            @test all(
                frame_distance(seeded.left_frames[bond], unseeded.left_frames[bond]) <= 1e-12 for
                bond = 1:root_link
            )
            @test all(
                frame_distance(seeded.right_frames[bond], unseeded.right_frames[bond]) <= 1e-12
                for bond = root_link:(chain_length-1)
            )
        end
    end
end
