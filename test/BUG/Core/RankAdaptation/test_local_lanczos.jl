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
