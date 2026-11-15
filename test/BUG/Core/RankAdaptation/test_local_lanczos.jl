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
println("LOCAL-LANCZOS-OK")
