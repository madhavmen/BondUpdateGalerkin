# The trajectory candidates of a ranked local Krylov stage (`krylov_candidates = :trajectory`,
# default `:chain`), graded against independent dense references:
#   - the chains' Hessenberg is the projection V_k' A V_k of their own basis;
#   - the snapshot Gram (`_trajectory_snapshots`) is the trajectory's int_0^1 y y' ds + y(1) y(1)',
#     against its closed form in the generator's eigenbasis, on a stiff heat step (relative to the
#     decayed state) and on a unitary one (absolute);
#   - the candidates (`_trajectory_candidates`) carry that Gram, descend, and obey the allowance;
#   - on a stiff 1D heat step from one vector, ranking the trajectory's directions gives a frame
#     several times narrower than ranking the chain's vectors, both Galerkin errors within the
#     allowance (numbers measured with a numpy port of these cases);
#   - the knobs (`krylov_candidates` for the state's chains, `krylov_frontier_candidates` for the
#     closure frontiers'): default `:chain`, validated, refused without a ranked stage (and the
#     state's with the fed-forward CBE); on the U(1) XX chain `:chain` is bitwise the default step
#     and every `:trajectory` combination as accurate as the ranked chain test's bound; on a stiff
#     no-symmetry QTT heat step they are accurate against the exact solution with frames no wider
#     than the chain's (ceiling 6), and under the default ceiling, which binds there, no less
#     accurate than the chain's vectors.
# Seconds.

using Test, LinearAlgebra, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.QTTS
import BondUpdateGalerkin.BUG:
    _lanczos_chain,
    _arnoldi_chain,
    _trajectory_snapshots,
    _trajectory_candidates,
    resolve_krylov_recurrence,
    krylov_controls

include(joinpath(@__DIR__, "..", "..", "..", "common", "dense_reference.jl"))

# The Dirichlet heat Laplacian `diffusion * Delta_h` on `points` interior points of (0, 1) and a
# unit Gaussian on the same grid (as test_krylov_weights.jl).
function heat_laplacian(points::Int, diffusion::Float64)
    spacing = 1 / (points + 1)
    return diffusion / spacing^2 * Matrix(SymTridiagonal(fill(-2.0, points), ones(points - 1)))
end
function heat_seed(points::Int)
    grid = (1:points) ./ (points + 1)
    return normalize(ComplexF64.(exp.(-((grid .- 0.4) .^ 2) ./ (2 * 0.05^2))))
end

# The trajectory's Gram int_0^1 y y' ds + y(1) y(1)' of `y(s) = exp(s tau A) seed`, in closed form:
# in A's eigenbasis its entries are a_i conj(a_j) ((e^z - 1)/z + e^z), z = tau l_i + conj(tau l_j).
function closed_form_gram(generator, seed, tau; relative::Bool)
    modes = eigen(Hermitian(generator))
    amplitudes = modes.vectors' * seed
    # `transpose`, not `'`: the adjoint would conjugate the row back
    exponents = tau .* modes.values .+ transpose(conj.(tau .* modes.values))
    integrals = map(exponents) do exponent
        abs(exponent) < 1e-14 ? one(exponent) : expm1(exponent) / exponent
    end
    entries = (amplitudes * amplitudes') .* (integrals .+ exp.(exponents))
    gram = modes.vectors * entries * modes.vectors'
    relative || return gram
    return gram / norm(exp(tau .* generator) * seed)^2
end

# The fewest top singular directions of `block` whose discarded tail fits `allowance` (Test A's
# rule, as `_append_ranked` applies it), appended to the orthonormal `frame`.
function ranked_frame(frame, candidates, allowance)
    isempty(candidates) && return frame
    block = reduce(hcat, candidates)
    block -= frame * (frame' * block)
    factor = svd(block)
    tails = [sqrt(sum(abs2, factor.S[(kept+1):end])) for kept = 0:length(factor.S)]
    keep = findfirst(<=(allowance), tails) - 1
    return Matrix(qr(hcat(frame, factor.U[:, 1:keep])).Q)
end

accept_all = (_, _, _) -> true

@testset "trajectory candidates of the ranked local Krylov stage" begin
    @testset "the snapshot Gram is the trajectory's" begin
        points = 100
        seed = heat_seed(points)
        # stiff heat (||tau A|| = 204) relative to the decayed state (the state's seed) and absolute
        # (a closure frontier's); unitary, absolute
        for (generator, tau, relative, tolerance) in (
            (heat_laplacian(points, 1e-2), ComplexF64(0.5), true, 1e-9),      # measured 1.2e-12
            (heat_laplacian(points, 1e-2), ComplexF64(0.5), false, 1e-9),     # measured 1.2e-12
            (heat_laplacian(points, 1e-4), ComplexF64(-2im), false, 1e-8),    # measured 1.6e-10
        )
            # Arnoldi (CGS2, orthonormal to rounding): the Hessenberg is V' A V, and the snapshots'
            # Gram in its basis the closed form (the numpy port's measurements, full CGS2)
            arnoldi = _arnoldi_chain(seed, vector -> generator * vector, tau, 1e-13, accept_all)
            depth = arnoldi.n_h1
            basis = reduce(hcat, arnoldi.basis[1:depth])
            @test size(arnoldi.hessenberg) == (depth, depth)
            @test norm(arnoldi.hessenberg - basis' * generator * basis) <=
                  1e-12 * norm(arnoldi.hessenberg)
            snapshots = _trajectory_snapshots(arnoldi.hessenberg, tau; state_seed = relative)
            gram = basis * (snapshots * snapshots') * basis'
            reference = closed_form_gram(generator, seed, tau; relative = relative)
            @test norm(gram - reference) <= tolerance * norm(reference)
            # Lanczos keeps its basis only semi-orthogonal (<v_i, v_j> up to sqrt(eps), Simon's
            # partial reorthogonalisation), so its tridiagonal is V' A V to that level
            lanczos = _lanczos_chain(seed, vector -> generator * vector, tau, 1e-13, accept_all)
            lanczos_basis = reduce(hcat, lanczos.basis[1:lanczos.n_h1])
            @test size(lanczos.hessenberg) == (lanczos.n_h1, lanczos.n_h1)
            @test norm(lanczos.hessenberg - lanczos_basis' * generator * lanczos_basis) <=
                  1e-6 * norm(lanczos.hessenberg)
        end
    end

    @testset "the candidates carry the Gram, descend and obey the allowance" begin
        generator = heat_laplacian(100, 1e-2)
        seed = heat_seed(100)
        tau = ComplexF64(0.5)
        chain = _lanczos_chain(seed, vector -> generator * vector, tau, 1e-10, accept_all)
        depth = chain.n_h1
        basis = reduce(hcat, chain.basis[1:depth])
        snapshots = _trajectory_snapshots(chain.hessenberg, tau)
        amplitude = 0.5
        candidates = _trajectory_candidates(chain.basis, chain.hessenberg, tau, amplitude, 0.0)
        @test length(candidates) == depth
        candidate_gram = sum(candidate * candidate' for candidate in candidates)
        @test norm(candidate_gram - amplitude^2 * basis * (snapshots * snapshots') * basis') <=
              1e-12
        # candidate j is amp s_j V_k w_j, s_j the snapshots' singular values (descending); the
        # norms match to the semi-orthogonality of the Lanczos basis, so compare above roundoff
        singular_values = svdvals(snapshots)
        allowance = 1e-6
        kept = _trajectory_candidates(chain.basis, chain.hessenberg, tau, amplitude, allowance)
        @test length(kept) == count(>(allowance), amplitude .* singular_values)
        @test all(
            isapprox(norm(candidate), amplitude * value; rtol = 1e-6) for
            (candidate, value) in zip(kept, singular_values)
        )
        @test all(candidate -> norm(candidate) > allowance, kept)
        @test isempty(_trajectory_candidates(Any[], zeros(ComplexF64, 0, 0), tau, 1.0, 0.0))
    end

    @testset "a stiff heat step: the trajectory's frame, not the chain's" begin
        points = 100
        seed = heat_seed(points)
        tau = ComplexF64(0.5)
        # frame widths chain / trajectory measured 25/6, 35/9, 8/5 (numpy port, full CGS2 Lanczos)
        for (diffusion, allowance) in ((1e-2, 1e-4), (1e-2, 1e-6), (1e-3, 1e-6))
            generator = heat_laplacian(points, diffusion)
            exact = exp(tau .* generator) * seed
            chain = _lanczos_chain(seed, vector -> generator * vector, tau, allowance, accept_all)
            depth = chain.n_h1
            start = reshape(seed, :, 1)
            # the chain rule's candidates: each vector above the allowance at its weight
            chain_candidates = [
                weight * vector for (weight, vector) in
                zip(chain.weights[2:end], chain.basis[2:end]) if weight > allowance
            ]
            trajectory_candidates =
                _trajectory_candidates(chain.basis, chain.hessenberg, tau, 1.0, allowance)
            galerkin_error(frame) =
                norm(frame * exp(tau .* (frame' * generator * frame)) * (frame' * seed) - exact) /
                norm(exact)
            chain_frame = ranked_frame(start, chain_candidates, allowance)
            trajectory_frame = ranked_frame(start, trajectory_candidates, allowance)
            # measured 0.17-0.22x (chain) and 0.17-0.27x (trajectory) of the allowance
            @test galerkin_error(chain_frame) <= allowance
            @test galerkin_error(trajectory_frame) <= allowance
            @test size(trajectory_frame, 2) <= size(chain_frame, 2)
            diffusion == 1e-2 && @test 2 * size(trajectory_frame, 2) <= size(chain_frame, 2)
        end
    end

    @testset "the knob: default, validation, refusals" begin
        @test DDQRExpansion().krylov_candidates === :chain
        @test krylov_controls(DDQRExpansion()).candidate_rule === :chain
        @test krylov_controls(DDQRExpansion(krylov_candidates = :trajectory)).candidate_rule ===
              :trajectory
        resolved = resolve_krylov_recurrence(DDQRExpansion(krylov_candidates = :trajectory), true)
        @test resolved.krylov_candidates === :trajectory
        @test_throws ArgumentError resolve_krylov_recurrence(
            DDQRExpansion(krylov_candidates = :snapshots),
            true,
        )
        # the closure frontiers' chains: their own knob, default :chain
        @test DDQRExpansion().krylov_frontier_candidates === :chain
        @test krylov_controls(DDQRExpansion()).frontier_candidate_rule === :chain
        frontier_policy = DDQRExpansion(krylov_frontier_candidates = :trajectory)
        @test krylov_controls(frontier_policy).frontier_candidate_rule === :trajectory
        @test krylov_controls(frontier_policy).candidate_rule === :chain
        @test resolve_krylov_recurrence(frontier_policy, true).krylov_frontier_candidates ===
              :trajectory
        @test_throws ArgumentError resolve_krylov_recurrence(
            DDQRExpansion(krylov_frontier_candidates = :snapshots),
            true,
        )
        # a chain fed forward mixes operators: no one trajectory
        @test_throws ArgumentError resolve_krylov_recurrence(
            DDQRExpansion(
                krylov_candidates = :trajectory,
                krylov_cbe = true,
                krylov_cbe_forward = true,
            ),
            true,
        )
    end

    @testset "U(1) XX: :chain is the default, :trajectory as accurate" begin
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length = 8
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        time_step = ComplexF64(-0.2im)
        settings =
            (tol_basis = 1e-8, tol_root = 1e-12, tol_trunc = 1e-12, maxdim = 64, exact = true)
        start_state = domain_wall_state(chain_length)
        for _ = 1:3
            cbe_bug_step!(start_state, hamiltonian, time_step; settings..., order = 2)
        end
        start_vector = dense_state(start_state)
        dense_hamiltonian = Matrix(dense_heisenberg(chain_length; J = 1.0, delta = 0.0))
        exact_vector = exp(time_step * dense_hamiltonian) * start_vector
        # one order-2 step (it has a closure frontier) with the state's and the frontiers' rules
        function step(candidates, frontier_candidates = :chain)
            state = copy(start_state)
            info = cbe_bug_step!(
                state,
                hamiltonian,
                time_step;
                settings...,
                order = 2,
                krylov_rank_tol = 1e-6,
                expansion = candidates === nothing ? DDQRExpansion() :
                            DDQRExpansion(
                    krylov_candidates = candidates,
                    krylov_frontier_candidates = frontier_candidates,
                ),
            )
            return (vector = dense_state(state), stage = info.record.D_stage)
        end
        step_error(result) = norm(result.vector - exact_vector) / norm(start_vector)
        default_step = step(nothing)
        chain_step = step(:chain)
        @test norm(default_step.vector - chain_step.vector) == 0
        trajectory_step = step(:trajectory)
        chain_error, trajectory_error = step_error(chain_step), step_error(trajectory_step)
        chain_stage, trajectory_stage = chain_step.stage, trajectory_step.stage
        @info "XX order 2 ranked" chain_error trajectory_error chain_stage trajectory_stage
        # the bound test_krylov_ranked.jl holds the ranked chain to at these settings
        @test trajectory_error < 1e-4
        # the frontiers' trajectory, alone and with the state's
        frontier_error = step_error(step(:chain, :trajectory))
        both_error = step_error(step(:trajectory, :trajectory))
        @info "XX order 2 ranked, frontier trajectory" frontier_error both_error
        @test frontier_error < 1e-4
        @test both_error < 1e-4
        # the trajectory is ranked against itself: there is no chain order to append it in, so the
        # sequential (unranked) stage refuses it -- an explicit 0, the default being ranked since
        # 3af2bd1 (krylov_rank_tol = nothing -> tol_basis)
        for policy in (
            DDQRExpansion(krylov_candidates = :trajectory),
            DDQRExpansion(krylov_frontier_candidates = :trajectory),
        )
            @test_throws ArgumentError cbe_bug_step!(
                copy(start_state),
                hamiltonian,
                time_step;
                settings...,
                order = 2,
                krylov_rank_tol = 0.0,
                expansion = policy,
            )
        end
    end

    @testset "no symmetry: a stiff QTT heat step" begin
        set_symmetry!(:none)
        clear_fusion_cache!()
        # 2^5 x 2^5 periodic box [-1, 1)^2 (L = 10), nu = 0.05, h = 0.5: nu lambda_max h = 51, the
        # packet decays by e^-25 over the step
        grid = qtt_grid(5, 5; x = (-1.0, 1.0), y = (-1.0, 1.0))
        diffusivity, step_size, order = 0.05, 0.5, 2
        field(x, y) =
            exp(-((x - 0.3)^2 + (y + 0.2)^2) / 0.02) +
            0.3 * cos(8pi * x) * cos(6pi * y) * exp(-(x^2 + y^2) / 0.1)
        initial = qtt_function(grid, field; tol = 1e-12)
        flow = LinearFlow(
            qtt_op(
                grid,
                [
                    (diffusivity, qtt_d(grid, :x, 2; bc = :periodic), nothing),
                    (diffusivity, nothing, qtt_d(grid, :y, 2; bc = :periodic)),
                ],
            ),
            1.0,
        )
        # exact: E U0 E^T with E = exp(h nu D) of the dense periodic three-point Laplacian
        points = 2^5
        spacing = grid.dx
        laplacian = zeros(points, points)
        for index = 1:points
            laplacian[index, index] = -2 / spacing^2
            laplacian[index, mod1(index + 1, points)] += 1 / spacing^2
            laplacian[index, mod1(index - 1, points)] += 1 / spacing^2
        end
        propagator = exp(step_size * diffusivity * Symmetric(laplacian))
        start_field = qtt_values(initial, grid)
        exact = propagator * start_field * transpose(propagator)
        tol_basis = 1e-6
        # (relative error, widest frame of the basis build over every bond and stage)
        function heat_step(candidates, frontier_candidates = :chain; ceiling = nothing)
            psi = qtt_mps(initial)
            report = qtt_bug_step!(
                psi,
                flow,
                0.0,
                step_size;
                order = order,
                root = :exp,
                maxdim = 64,
                tol_basis = tol_basis,
                tol_trunc = 1e-10,
                expansion = DDQRExpansion(
                    mode = :rank_adaptive,
                    krylov_candidates = candidates,
                    krylov_frontier_candidates = frontier_candidates,
                ),
                krylov_rank_tol = qtt_step_tolerance(tol_basis, step_size, order),
                bond_ceiling_factor = ceiling,
            )
            relative_error = norm(qtt_values(qtt_cores(psi), grid) - exact) / norm(exact)
            widest = maximum(entry.width for entry in report.basis_log.bond_log)
            return (error = relative_error, width = widest)
        end
        # a ceiling that does not bind (the heat campaign's factor 6): both accurate, the
        # trajectory's frames no wider (measured 1.7e-6 / 1.1e-7, widest 24 both)
        chain = heat_step(:chain; ceiling = 6)
        trajectory = heat_step(:trajectory; ceiling = 6)
        both = heat_step(:trajectory, :trajectory; ceiling = 6)
        chain_error, trajectory_error, both_error = chain.error, trajectory.error, both.error
        chain_width, trajectory_width, both_width = chain.width, trajectory.width, both.width
        @info(
            "QTT heat, ceiling 6",
            chain_error,
            trajectory_error,
            both_error,
            chain_width,
            trajectory_width,
            both_width,
        )
        @test trajectory.width <= chain.width
        @test trajectory.error <= 2 * chain.error + tol_basis
        @test both.width <= chain.width
        @test both.error <= 2 * chain.error + tol_basis
        # the default ceiling (1.2 at order 2) binds on this stiff step: ranking the chain's
        # vectors keeps the wrong directions under the cap (measured error 0.36 against 6.9e-4
        # for the trajectory's, root frames 5 x 5 both)
        capped_chain = heat_step(:chain)
        capped_trajectory = heat_step(:trajectory)
        capped_both = heat_step(:trajectory, :trajectory)
        capped_chain_error, capped_trajectory_error = capped_chain.error, capped_trajectory.error
        capped_both_error = capped_both.error
        @info(
            "QTT heat order 2, default ceiling",
            capped_chain_error,
            capped_trajectory_error,
            capped_both_error,
        )
        @test capped_trajectory.error <= capped_chain.error
        @test capped_both.error <= capped_chain.error
    end
end
