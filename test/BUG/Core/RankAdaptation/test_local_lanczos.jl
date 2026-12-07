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
# Past depth 20 only the partial reorthogonalisation guards the basis (no periodic full pass): the
# basis stays semi-orthogonal, and the chain's local answer `V_k exp(tau H_k) e_1` matches the dense
# exponential. Depth fixed at 30 with `||tau H||` (8 and ~10) small enough for 30 vectors to
# resolve the exponential; allowance 0, so the tolerance never stops the chain before the fixed
# depth (at 1e-10 it stops at 15 and 25 vectors). A stiff heat operator (a 1D Laplacian, real tau,
# the stiff decay of the heat runs) and a unitary step on a random Hermitian matrix.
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
        chain = _lanczos_chain(
            seed,
            vector -> generator * vector,
            tau,
            0.0,
            (_, _, _) -> true;
            maxdepth = size(generator, 1),
            fixed_depth = depth,
        )
        reference = exp(tau * generator) * seed
        local_answer = hcat(chain.basis[1:chain.n_h1]...) * (exp(tau * chain.hessenberg)[:, 1])
        answer_error = norm(local_answer - reference) / norm(reference)
        @info "Lanczos at depth $depth" label answer_error
        @test chain.n_h1 == depth
        basis = hcat(chain.basis...)
        @test norm(basis' * basis - I) <= 1e-6         # semi-orthogonal: entries ~ sqrt(eps)
        @test answer_error <= 1e-8
    end
end
# `fixed_depth = N` stops at the tolerance or after N vectors, whichever comes first, in both
# recurrences: an N above the depth the tolerance needs leaves the residual-stopped chain unchanged
# (closed, the same vectors), an N below it cuts the chain at N and reports the tolerance unmet.
let n = 40,
    random_matrix = randn(MersenneTwister(21), ComplexF64, n, n),
    generator = Matrix(Hermitian((random_matrix + random_matrix') / 2)),
    seed = normalize(randn(MersenneTwister(22), ComplexF64, n)),
    tau = ComplexF64(-0.5im),
    allowance = 1e-8,
    score = (_, _, _) -> true

    for chain_function in (_lanczos_chain, _arnoldi_chain)
        run_chain(fixed_depth) = chain_function(
            seed,
            vector -> generator * vector,
            tau,
            allowance,
            score;
            maxdepth = n,
            fixed_depth = fixed_depth,
        )
        residual_stopped = run_chain(0)
        needed_depth = residual_stopped.n_h1
        @test residual_stopped.closed && !residual_stopped.capped
        @test 4 < needed_depth < n                      # the tolerance, not the space, ends it
        @test residual_stopped.weights[end] <= allowance
        loose_cap = run_chain(needed_depth + 5)
        @test loose_cap.closed && !loose_cap.capped
        @test loose_cap.n_h1 == needed_depth
        @test loose_cap.weights == residual_stopped.weights
        tight_cap = run_chain(needed_depth - 2)
        @test tight_cap.n_h1 == needed_depth - 2
        @test !tight_cap.closed && tight_cap.capped
        @test tight_cap.weights[end] > allowance
        @test tight_cap.weights == residual_stopped.weights[1:(needed_depth-1)]
    end
end
println("LOCAL-LANCZOS-OK")
