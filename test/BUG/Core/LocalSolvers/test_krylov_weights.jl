# The Krylov stopping weights on plain matrices, graded against a dense exponential:
#   - the local stage's weight is the residual integral `|tau| beta_k int_0^1 |f(s)| ds`: Saad's
#     scalar cancels on a 2x2 with an O(1) error, the integral does not, and it bounds the error of
#     random Hermitian generators;
#   - the root's tail is guarded over the step (`_tail_sup`): the endpoint entry vanishes on a
#     gapped 3-site chain, the guarded tail does not; imaginary time keeps the endpoint value;
#   - `_tridiag_eigen` is exact on finite input and names non-finite input;
#   - the residual integral's eigenbasis: the tridiagonal solve of a real Lanczos H_k gives the
#     dense complex solve's weight (on a unitarily rotated copy) to rounding;
#   - the propagated weight (`krylov_weight = :propagated`, default off) is the unit weight exactly
#     on a unitary step, and on a stiff heat Laplacian an OPTIMISTIC estimate: below the true error
#     at every depth, so its chain stops early and misses the allowance, while the unit weight
#     bounds the error and the true propagation factor would make it nearly sharp.

using Test, LinearAlgebra
import Random
import BondUpdateGalerkin.BUG:
    _kry_weight,
    _arnoldi_chain,
    _lanczos_chain,
    _krylov_basis,
    _tail,
    _tail_sup,
    _tridiag_eigen,
    _coeffs_from_eigen,
    _hermitian_spectrum

# Plain Arnoldi with two Gram-Schmidt passes, `H basis[:, 1:k] = basis[:, 1:k+1] hessenberg[1:k+1,
# 1:k]`: the test's own decomposition, so the weights are graded against a recurrence they do not
# share.
function arnoldi_decomposition(generator::AbstractMatrix, seed::AbstractVector, depth::Int)
    basis = zeros(ComplexF64, length(seed), depth + 1)
    hessenberg = zeros(ComplexF64, depth + 1, depth + 1)
    basis[:, 1] = seed / norm(seed)
    for step = 1:depth
        image = generator * basis[:, step]
        for _ = 1:2
            projection = basis[:, 1:step]' * image
            hessenberg[1:step, step] .+= projection
            image -= basis[:, 1:step] * projection
        end
        hessenberg[step+1, step] = norm(image)
        basis[:, step+1] = image / hessenberg[step+1, step]
    end
    return basis, hessenberg
end

# `||exp(tau H) v - basis_k exp(tau H_k) e1||` for a unit `v`: the depth-`k` Krylov error
function krylov_error(generator, seed, tau, basis, hessenberg, depth::Int)
    exact = exp(tau * generator) * seed
    reduced = exp(tau * hessenberg[1:depth, 1:depth])[:, 1]
    return norm(exact - basis[:, 1:depth] * reduced)
end

# The Dirichlet heat Laplacian `diffusion * Delta_h` on `points` interior points of (0, 1): a
# dissipative Hermitian generator of stiffness ||tau A|| ~ 4 diffusion tau (points + 1)^2.
function heat_laplacian(points::Int, diffusion::Float64)
    spacing = 1 / (points + 1)
    return diffusion / spacing^2 * Matrix(SymTridiagonal(fill(-2.0, points), ones(points - 1)))
end

# A unit Gaussian (centre 0.4, width 0.05) on the same grid: it excites the slow modes as well.
function heat_seed(points::Int)
    grid = (1:points) ./ (points + 1)
    return normalize(ComplexF64.(exp.(-((grid .- 0.4) .^ 2) ./ (2 * 0.05^2))))
end

@testset "Krylov stopping weights" begin
    @testset "the residual integral does not cancel on a 2x2" begin
        generator = ComplexF64[2pi 1; 1 0]
        tau = ComplexF64(-1im)
        seed = ComplexF64[1, 0]
        basis, hessenberg = arnoldi_decomposition(generator, seed, 1)
        true_error = krylov_error(generator, seed, tau, basis, hessenberg, 1)
        weight = _kry_weight(hessenberg, 1, tau)
        @test true_error > 0.1                   # one direction is far from enough
        @test weight ≈ 1.0 rtol = 1e-10          # |tau| beta int_0^1 |exp(-2 pi i s)| ds
        @test weight >= true_error
        # the chain offers e2 at its true weight and runs to the breakdown at depth 2
        offered = Float64[]
        record = (vector, offered_weight, first) -> (push!(offered, offered_weight); true)
        chain = _arnoldi_chain(seed, vector -> generator * vector, tau, 1e-8, record)
        @test chain.closed && !chain.capped
        @test chain.n_h1 == 2
        @test only(offered) ≈ 1.0 rtol = 1e-10
    end

    @testset "the residual integral bounds the error of random Hermitian generators" begin
        rng = Random.MersenneTwister(11)
        dimension, depth = 30, 16
        checked = 0
        for _ = 1:3, tau in ComplexF64.((-0.1im, -1im, -3im))
            raw = randn(rng, ComplexF64, dimension, dimension)
            generator = (raw + raw') / 2
            seed = normalize(randn(rng, ComplexF64, dimension))
            basis, hessenberg = arnoldi_decomposition(generator, seed, depth)
            for step = 1:(depth-1)
                true_error = krylov_error(generator, seed, tau, basis, hessenberg, step)
                true_error < 1e-13 && break                  # past roundoff: nothing to bound
                checked += 1
                # rigorous in real time up to the Simpson rule's own error (~1e-5 relative)
                @test true_error <= (1 + 1e-3) * _kry_weight(hessenberg, step, tau) + 1e-14
            end
        end
        @test checked > 30
    end

    # A Hermitian Hessenberg (every Lanczos chain) is integrated in its eigenbasis; any other by
    # products with exp(spacing * shifted). One ulp of asymmetry sends the same matrix down the
    # second path, so the two must agree to rounding: stiff heat (the panel cap, 8193 nodes), mild
    # heat, and a unitary step, both normalisations. The floor: up to 8192 products of a unit-norm
    # propagator leave ~1e-12 of |f| (absolute), times |tau| beta_k.
    @testset "eigenbasis and product paths of the residual integral agree" begin
        cases = (
            (heat_laplacian(63, 1.0), ComplexF64(0.5)),          # ||tau A|| ~ 8e3: panel cap
            (heat_laplacian(31, 1.0), ComplexF64(0.01)),         # mild
            (heat_laplacian(31, 1.0), ComplexF64(-0.002im)),     # unitary
        )
        compared = 0
        for (generator, tau) in cases
            basis, hessenberg = arnoldi_decomposition(generator, heat_seed(size(generator, 1)), 12)
            lanczos = (hessenberg + hessenberg') / 2              # exactly Hermitian, as a chain's
            for step = 1:11, state_seed in (true, false)
                tridiagonal = zeros(ComplexF64, step + 1, step + 1)
                tridiagonal[1:step, 1:step] = lanczos[1:step, 1:step]
                tridiagonal[step+1, step] = hessenberg[step+1, step]
                step == 1 && continue
                perturbed = copy(tridiagonal)
                perturbed[1, 2] = nextfloat(real(perturbed[1, 2]))
                @test ishermitian(tridiagonal[1:step, 1:step])
                @test !ishermitian(perturbed[1:step, 1:step])
                spectral = _kry_weight(tridiagonal, step, tau; state_seed = state_seed)
                products = _kry_weight(perturbed, step, tau; state_seed = state_seed)
                floor = 1e-11 * abs(tau) * abs(tridiagonal[step+1, step])
                @test spectral ≈ products rtol = 1e-8 atol = floor
                compared += 1
            end
        end
        @test compared == 3 * 10 * 2
    end

    # A Lanczos H_k is real symmetric tridiagonal: its spectrum comes from the tridiagonal solve
    # (`_hermitian_spectrum`). The unitary diagonal similarity D T D' (phases on the basis vectors)
    # is complex Hermitian with the same spectrum and the same entry magnitudes |[exp(s M) e_1]_k|,
    # so it takes the dense solve and must give the same weight to rounding.
    @testset "the tridiagonal eigensolve of a Lanczos H_k equals the dense one" begin
        cases = (
            (heat_laplacian(63, 1.0), ComplexF64(0.5)),
            (heat_laplacian(31, 1.0), ComplexF64(0.01)),
            (heat_laplacian(31, 1.0), ComplexF64(-0.002im)),
        )
        for (generator, tau) in cases
            _, hessenberg = arnoldi_decomposition(generator, heat_seed(size(generator, 1)), 12)
            diagonal = real(diag(hessenberg))
            off_diagonal = real(diag(hessenberg, -1))
            for step = 2:11, state_seed in (true, false)
                tridiagonal = zeros(ComplexF64, step + 1, step + 1)
                phases = cis.(0.7 .* (1:(step+1)))
                rotated = zeros(ComplexF64, step + 1, step + 1)
                for row = 1:step
                    tridiagonal[row, row] = rotated[row, row] = diagonal[row]
                    row < step || continue
                    tridiagonal[row, row+1] = tridiagonal[row+1, row] = off_diagonal[row]
                    rotated[row, row+1] = phases[row] * off_diagonal[row] * conj(phases[row+1])
                    rotated[row+1, row] = conj(rotated[row, row+1])
                end
                tridiagonal[step+1, step] = off_diagonal[step]
                rotated[step+1, step] = phases[step+1] * off_diagonal[step] * conj(phases[step])
                # the real tridiagonal takes the real solve, its rotation the dense complex one
                @test eltype(_hermitian_spectrum(tridiagonal[1:step, 1:step]).vectors) == Float64
                @test eltype(_hermitian_spectrum(rotated[1:step, 1:step]).vectors) == ComplexF64
                tridiagonal_weight = _kry_weight(tridiagonal, step, tau; state_seed = state_seed)
                dense_weight = _kry_weight(rotated, step, tau; state_seed = state_seed)
                # the tolerance of the eigenbasis-versus-products comparison above
                floor = 1e-11 * abs(tau) * off_diagonal[step]
                @test tridiagonal_weight ≈ dense_weight rtol = 1e-8 atol = floor
            end
        end
        @test _hermitian_spectrum(ComplexF64[1 2; 3 4]) === nothing   # not Hermitian
    end

    @testset "the root's tail is guarded over the step" begin
        # Lanczos from e1 on [0 pi 0; pi 0 1; 0 1 0]: T_2 = [0 pi; pi 0] has
        # [exp(-i T_2)]_{2,1} = -i sin(pi) = 0, so the endpoint stops at depth 2 with an O(1) error
        chain = ComplexF64[0 pi 0; pi 0 1; 0 1 0]
        tau = ComplexF64(-1im)
        eigen_t2 = _tridiag_eigen([0.0, 0.0], [Float64(pi)])
        evalcoeff(step) = _coeffs_from_eigen(eigen_t2.values, eigen_t2.vectors, ComplexF64(step))
        residual_norm = 1.0                                      # beta_2 = H[3, 2]
        endpoint = _tail(first(evalcoeff(tau)), residual_norm)
        guarded = _tail_sup(evalcoeff, tau, residual_norm)
        true_error = norm(exp(tau * chain) * ComplexF64[1, 0, 0] - vcat(first(evalcoeff(tau)), 0))
        @test true_error > 0.1
        @test endpoint < 1e-12
        @test guarded >= 0.9                                     # |sin(pi s)| at s = 1/2
        @test abs(tau) * guarded >= true_error                   # the real-time bound it samples
        # never below the endpoint; imaginary time and loss keep the endpoint value exactly
        for step in ComplexF64.((-0.3im, -2.7im))
            @test _tail_sup(evalcoeff, step, residual_norm) >=
                  _tail(first(evalcoeff(step)), residual_norm)
        end
        for step in ComplexF64.((-0.5, -0.5 - 1im))
            @test _tail_sup(evalcoeff, step, residual_norm) ==
                  _tail(first(evalcoeff(step)), residual_norm)
        end
    end

    @testset "_tridiag_eigen: exact on finite input, names non-finite input" begin
        diagonal = [0.3, -1.2, 2.5, 0.0, 1e-9]
        off_diagonal = [1.0, 1e-12, 0.7, 2.0]
        decomposition = _tridiag_eigen(diagonal, off_diagonal)
        dense = Matrix(SymTridiagonal(diagonal, off_diagonal))
        eigenvectors = decomposition.vectors
        @test norm(dense * eigenvectors - eigenvectors * Diagonal(decomposition.values)) < 1e-12
        @test norm(eigenvectors' * eigenvectors - I) < 1e-12
        @test_throws ArgumentError _tridiag_eigen([0.0, NaN], [1.0])
        @test_throws ArgumentError _tridiag_eigen([0.0, 1.0], [Inf])
    end

    @testset "the propagated weight is exact on a unitary step" begin
        # tau H_{k+1} skew-Hermitian: the propagated weight IS the unit weight, and neither chain
        # defers a score, so both runs agree bit for bit
        rng = Random.MersenneTwister(23)
        dimension, depth = 24, 12
        raw = randn(rng, ComplexF64, dimension, dimension)
        hermitian_generator = (raw + raw') / 2
        unitary_seed = normalize(randn(rng, ComplexF64, dimension))
        real_time = ComplexF64(-0.7im)
        _, hessenberg = arnoldi_decomposition(hermitian_generator, unitary_seed, depth)
        for step = 1:(depth-1)
            @test _kry_weight(hessenberg, step, real_time; propagated = true) ==
                  _kry_weight(hessenberg, step, real_time)
        end
        for chain in (_lanczos_chain, _arnoldi_chain)
            runs = map((:unit, :propagated)) do weight_rule
                offered = Float64[]
                record = (vector, weight, is_first) -> (push!(offered, weight); true)
                result = chain(
                    unitary_seed,
                    vector -> hermitian_generator * vector,
                    real_time,
                    1e-9,
                    record;
                    weight_rule = weight_rule,
                )
                (result = result, offered = offered)
            end
            @test runs[1].offered == runs[2].offered
            @test runs[1].result.weights == runs[2].result.weights
            @test runs[1].result.n_h1 == runs[2].result.n_h1
            @test all(runs[1].result.basis .== runs[2].result.basis)
        end
    end

    @testset "the propagated weight is optimistic on a stiff heat step" begin
        points = 100
        heat_generator = heat_laplacian(points, 1e-2)
        heat_start = heat_seed(points)
        apply_heat = vector -> heat_generator * vector
        # tau = 2: ||tau A|| = 816. The unit weight bounds the error of a dissipative normal
        # generator (||exp(t A)|| <= 1); the propagated one stays below it, and below the error
        # itself (measured 0.10-0.31x of it at depths 1-20), because K_{k+1} misses the slow
        # modes v_{k+1} carries
        heat_step = ComplexF64(2.0)
        heat_depth = 21
        basis, hessenberg = arnoldi_decomposition(heat_generator, heat_start, heat_depth)
        heat_error(step) =
            krylov_error(heat_generator, heat_start, heat_step, basis, hessenberg, step)
        for step = 1:(heat_depth-1)
            true_error = heat_error(step)
            unit = _kry_weight(hessenberg, step, heat_step; state_seed = false)
            propagated =
                _kry_weight(hessenberg, step, heat_step; state_seed = false, propagated = true)
            @test true_error <= (1 + 1e-3) * unit
            @test propagated <= (1 + 1e-3) * unit
            @test propagated < 0.5 * true_error
        end
        # The unit weight's slack is the propagation alone: with the TRUE ||exp((1-s) tau A)
        # v_{k+1}|| in place of 1 the integral is nearly sharp (measured 1.01-1.10x the error).
        heat_modes = eigen(Symmetric(heat_generator))
        node_count = 801
        node_times = range(0, 1; length = node_count)
        simpson =
            [
                node == 1 || node == node_count ? 1.0 : (iseven(node) ? 4.0 : 2.0) for
                node = 1:node_count
            ] ./ (3 * (node_count - 1))
        for step in (1, 2, 4, 8, 12, 16, 20)
            true_error = heat_error(step)
            mode_weights = heat_modes.vectors' * basis[:, step+1]
            reduced = heat_step .* hessenberg[1:step, 1:step]
            integrand = map(node_times) do node_time
                defect = abs(exp(node_time .* reduced)[step, 1])
                carried = norm(
                    mode_weights .* exp.((1 - node_time) * real(heat_step) .* heat_modes.values),
                )
                defect * carried
            end
            oracle = abs(heat_step) * abs(hessenberg[step+1, step]) * sum(simpson .* integrand)
            @test 0.95 * true_error <= oracle <= 1.25 * true_error
        end

        # The chains at tau = 0.5 (||tau A|| = 204), allowance 1e-3: the propagated chain stops at
        # depth 12 with a true error of 1.8e-3, the unit chain at depth 17 with 2.8e-4.
        chain_step = ComplexF64(0.5)
        allowance = 1e-3
        chain_basis, chain_hessenberg = arnoldi_decomposition(heat_generator, heat_start, 24)
        chain_error(depth) = krylov_error(
            heat_generator,
            heat_start,
            chain_step,
            chain_basis,
            chain_hessenberg,
            depth,
        )
        accept_all = (_, _, _) -> true
        unit_chain = _lanczos_chain(
            heat_start,
            apply_heat,
            chain_step,
            allowance,
            accept_all;
            state_seed = false,
        )
        propagated_chain = _lanczos_chain(
            heat_start,
            apply_heat,
            chain_step,
            allowance,
            accept_all;
            state_seed = false,
            weight_rule = :propagated,
        )
        unit_depth = length(unit_chain.basis) - 1
        propagated_depth = length(propagated_chain.basis) - 1
        @test unit_chain.closed && propagated_chain.closed
        @test propagated_depth < unit_depth <= 24
        @test chain_error(unit_depth) <= allowance
        @test chain_error(propagated_depth) > allowance       # a tolerance it claims and misses
        @test unit_chain.n_h1 == unit_depth
        @test propagated_chain.n_h1 == propagated_depth + 1   # the deferred score costs one H

        # Arnoldi offers every direction once, in chain order, at the propagated weight of the step
        # it was born at (rtol: the panel count may differ by one between the two Hessenbergs)
        offered = Tuple{Float64,Bool}[]
        record = (vector, weight, is_first) -> (push!(offered, (weight, is_first)); true)
        arnoldi = _arnoldi_chain(
            heat_start,
            apply_heat,
            chain_step,
            allowance,
            record;
            state_seed = false,
            weight_rule = :propagated,
        )
        @test arnoldi.closed
        @test length(offered) == length(arnoldi.basis) - 1
        @test map(last, offered) == [index == 1 for index in eachindex(offered)]
        for (step, (weight, _)) in enumerate(offered)
            @test weight ≈ _kry_weight(
                chain_hessenberg,
                step,
                chain_step;
                state_seed = false,
                propagated = true,
            ) rtol = 1e-3
        end

        # The depth bound with a direction still waiting scores it by the unit weight
        empty!(offered)
        bounded = _lanczos_chain(
            heat_start,
            apply_heat,
            chain_step,
            allowance,
            record;
            maxdepth = 3,
            state_seed = false,
            weight_rule = :propagated,
        )
        @test bounded.capped && !bounded.closed
        @test bounded.n_h1 == 3
        @test length(offered) == 3
        unit_at_bound = _kry_weight(chain_hessenberg, 3, chain_step; state_seed = false)
        @test first(offered[end]) ≈ unit_at_bound rtol = 1e-3

        # refused: an unknown weight, and the deferred score on a chain whose space grows
        @test_throws ArgumentError _krylov_basis(
            heat_start,
            apply_heat,
            chain_step,
            allowance,
            accept_all;
            weight_rule = :damped,
        )
        @test_throws ArgumentError _arnoldi_chain(
            heat_start,
            apply_heat,
            chain_step,
            allowance,
            accept_all;
            weight_rule = :propagated,
            rebase = () -> nothing,
        )
    end
end
