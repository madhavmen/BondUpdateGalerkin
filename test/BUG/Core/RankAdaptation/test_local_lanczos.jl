# Hermitian Krylov recurrence: genuine 3-term Lanczos local frame enrichment.
# Standalone small test; no MPS/MPO, no hidden adaptive thresholds.
using Test, LinearAlgebra, Random, BondUpdateGalerkin.BUG
import BondUpdateGalerkin.BUG: _lanczos_chain, _arnoldi_chain
rng = MersenneTwister(45912)
for n in (24, 40), t in (0.1, 1.0, 4.0)
    A = randn(rng, ComplexF64, n, n)
    H = Hermitian((A + A') / 2)
    seed = randn(rng, ComplexF64, n)
    seed /= norm(seed)
    tau = ComplexF64(-im * t)
    target = 1e-9
    score = (_, _, _) -> true
    ar = _arnoldi_chain(seed, x -> H * x, tau, target, score; maxdepth = n)
    la = _lanczos_chain(seed, x -> H * x, tau, target, score; maxdepth = n)
    ref = exp(tau * Matrix(H)) * seed
    # Projection on the Krylov basis gives an independent necessary error check.
    QA = hcat(ar.basis...)
    QL = hcat(la.basis...)
    errA = norm(ref - QA * (QA' * ref))
    errL = norm(ref - QL * (QL' * ref))
    @test ar.closed && la.closed
    @test errA <= 2e-7
    @test errL <= 2e-7
    @test abs(la.n_h1 - ar.n_h1) <= 4
    @test all(isfinite, la.weights)
    @test norm(QL' * QL - I) <= 1e-7
end
# A fixed depth that does not meet the tolerance MUST report it as uncapped/unmet.
let n = 20,
    H = Matrix{Float64}(SymTridiagonal(zeros(n), ones(n - 1))),
    seed = ComplexF64[1; zeros(n - 1)],
    tau = ComplexF64(-2im)

    r = _lanczos_chain(
        seed,
        x -> H * x,
        tau,
        1e-12,
        (_, _, _) -> true;
        maxdepth = n,
        fixed_depth = 4,
    )
    @test r.n_h1 == 4
    @test r.capped && !r.closed
end
# A spread spectrum (eigenvalues 1 to 10^p) in a small space: the recurrence exhausts the space, and
# its residual there is roundoff amplified by the spread (beta / ||Hv|| 1e-10 .. 1e-8 at depth n, the
# earlier vectors orthogonal to 1e-10), above the breakdown floor. The chain must close within the
# space dimension with an orthonormal basis, not normalise that residual into a vector along the basis
# (a Z2 sector of the heat Laplacian closed at depth 8 with beta / ||Hv|| ~ 1e-9 and a next vector 0.9
# parallel to the basis). Wider spectra lose orthogonality gradually before the end (Paige): the
# next block.
for (n, decades) in ((4, 4.0), (6, 3.0), (8, 2.0))
    H = Diagonal(-(10.0 .^ range(0, decades; length = n)))
    seed = ComplexF64.(ones(n)) / sqrt(n)
    # allowance 0: no weight is small enough to stop on, so the chain ends only by closing
    chain =
        _lanczos_chain(seed, x -> H * x, ComplexF64(1e-4), 0.0, (_, _, _) -> true; maxdepth = 2n)
    basis = hcat(chain.basis...)
    @test chain.closed
    @test size(basis, 2) <= n
    # measured 6e-13 / 1.2e-10 / 3.7e-10: the three-term recurrence's own loss; the defect guarded
    # against is O(1) (a normalised roundoff residual along the basis)
    @test norm(basis' * basis - I) <= 1e-8
end
# A spectrum six decades wide: the plain recurrence loses orthogonality gradually (Paige; overlap
# 1e-3 at depth 6 of 8, a ghost copy at depth 7) while beta / ||Hv|| stays ~0.1, so no closure
# test can see it. Partial reorthogonalisation (Simon's estimate) must keep the basis
# semi-orthogonal, so the chain still closes within the space dimension (a 32-dimensional Z2
# sector of the heat Laplacian ran to depth 46 with |Im alpha| / |alpha| 2e-5 without it).
for n in (8, 16)
    H = Diagonal(-(10.0 .^ range(0, 6; length = n)))
    seed = ComplexF64.(ones(n)) / sqrt(n)
    chain =
        _lanczos_chain(seed, x -> H * x, ComplexF64(1e-4), 0.0, (_, _, _) -> true; maxdepth = 2n)
    basis = hcat(chain.basis...)
    @test chain.closed
    @test size(basis, 2) <= n
    # measured 3.4e-11 (n 8) / 5.5e-11 (n 16); without the estimate the overlaps reach O(1)
    @test norm(basis' * basis - I) <= 1e-8
end
# `periodic_reorth = false` (`DDQRExpansion(lanczos_periodic_reorth = false)`): past depth 20 only
# the partial reorthogonalisation guards the basis. The first 20 vectors are the periodic chain's,
# bit for bit (the pass first acts on vector 21), so the knob reaches the chain exactly there; the
# basis stays semi-orthogonal, and the chain's local answer `V_k exp(tau H_k) e_1` matches the
# dense exponential as the periodic chain's does. Depth fixed at 30, past the pass's threshold,
# with `||tau H||` (8 and ~10) small enough for 30 vectors to resolve the exponential. A stiff heat
# operator (a 1D Laplacian, real tau, the stiff decay of the heat runs) and a unitary step on a
# random Hermitian matrix.
let grid = 64,
    depth = 30,
    laplacian = Matrix(SymTridiagonal(fill(-2.0, grid), ones(grid - 1))) * grid^2,
    random_matrix = randn(MersenneTwister(11), ComplexF64, 48, 48)

    profile = sin.(pi .* (1:grid) ./ (grid + 1)) .+ 0.1 .* cos.(7 .* (1:grid))
    cases = (
        ("stiff heat", laplacian, normalize(ComplexF64.(profile)), ComplexF64(5e-4)),
        (
            "unitary",
            Matrix(Hermitian((random_matrix + random_matrix') / 2)),
            normalize(randn(MersenneTwister(12), ComplexF64, 48)),
            ComplexF64(-1im),
        ),
    )
    for (label, generator, seed, tau) in cases
        chains = map((true, false)) do periodic
            _lanczos_chain(
                seed,
                vector -> generator * vector,
                tau,
                1e-10,
                (_, _, _) -> true;
                maxdepth = size(generator, 1),
                fixed_depth = depth,
                periodic_reorth = periodic,
            )
        end
        periodic, partial = chains
        reference = exp(tau * generator) * seed
        answer_error(chain) =
            norm(
                hcat(chain.basis[1:chain.n_h1]...) * (exp(tau * chain.hessenberg)[:, 1]) -
                reference,
            ) / norm(reference)
        error_periodic, error_partial = answer_error(periodic), answer_error(partial)
        @info "Lanczos without the periodic pass" label error_periodic error_partial
        @test periodic.n_h1 == partial.n_h1 == depth   # the periodic pass ran (depth > 20)
        @test all(periodic.basis[1:20] .== partial.basis[1:20])
        @test periodic.basis[21] != partial.basis[21]  # and the knob dropped it
        basis = hcat(partial.basis...)
        @test norm(basis' * basis - I) <= 1e-6         # semi-orthogonal: entries ~ sqrt(eps)
        @test error_periodic <= 1e-8
        @test error_partial <= 1e-8
    end
end
# Arnoldi whose space grows while it runs (`rebase`, the in-chain CBE fed forward).
let small_dim = 12,
    full_dim = 20,
    generator_rng = MersenneTwister(7),
    random_matrix = randn(generator_rng, ComplexF64, full_dim, full_dim),
    hamiltonian = Matrix(Hermitian((random_matrix + random_matrix') / 2)),
    small_block = hamiltonian[1:small_dim, 1:small_dim],
    seed = normalize(randn(generator_rng, ComplexF64, small_dim)),
    tau = ComplexF64(-0.5im),
    score = (_, _, _) -> true

    plain = _arnoldi_chain(seed, x -> small_block * x, tau, 1e-10, score; maxdepth = small_dim)
    # A rebase that never changes anything is the plain chain, vector for vector.
    unchanged = _arnoldi_chain(
        seed,
        x -> small_block * x,
        tau,
        1e-10,
        score;
        maxdepth = small_dim,
        rebase = () -> (embed = identity, apply = x -> small_block * x),
    )
    @test unchanged.weights == plain.weights
    @test all(unchanged.basis .== plain.basis)
    # The space grows from the first 12 coordinates to all 20 after the first step: zero padding is
    # the isometric embedding, and the full generator acts from then on.
    grew = Ref(false)
    padding = zeros(ComplexF64, full_dim - small_dim)
    function grow_once()
        grew[] && return nothing
        grew[] = true
        return (embed = x -> vcat(x, padding), apply = x -> hamiltonian * x)
    end
    grown = _arnoldi_chain(
        seed,
        x -> small_block * x,
        tau,
        1e-10,
        score;
        maxdepth = 8,
        fixed_depth = 8,
        rebase = grow_once,
    )
    basis = hcat(grown.basis...)
    @test size(basis) == (full_dim, 9)
    @test norm(basis' * basis - I) <= 1e-10
    # the first step is taken in the small space, exactly as the plain chain takes it
    @test basis[1:small_dim, 1:2] ≈ hcat(plain.basis[1:2]...)
    @test norm(basis[(small_dim+1):end, 1:2]) == 0
    @test norm(basis[(small_dim+1):end, 3]) > 1e-3       # the next step reaches the grown space
end
println("LOCAL-LANCZOS-OK")
