# Vectorisation, the Lindblad MPO against the dense Liouvillian, and trace, Hermiticity and
# positivity including compressed BUG steps on an MPDO.

using Test, LinearAlgebra, LurCGT, Telum
import JSON, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB

include(joinpath(@__DIR__, "..", "..", "..", "common", "liouville_fixtures.jl"))

@testset "symmetry-aware MPDO" begin
    set_symmetry!(:U1)

    @testset "OS-U1: vectorisation convention" begin
        rng = Random.MersenneTwister(1)
        d = 3
        A, B, r = (randn(rng, ComplexF64, d, d) for _ = 1:3)
        @test kron(A, transpose(B)) * _vecr(r) ≈ _vecr(A * r * B)        # row-major (ours)
        @test kron(transpose(B), A) * vec(r) ≈ vec(A * r * B)            # column-major identity
        @test all(liouville_index(d, liouville_pair(d, g)...) == g for g = 1:(d^2))
        @test ket_super(A) * _vecr(r) ≈ _vecr(A * r)
        @test bra_super(B) * _vecr(r) ≈ _vecr(r * B)
        J = randn(rng, ComplexF64, d, d)
        @test dissipator_super(J) * _vecr(r) ≈ _vecr(J * r * J' - (J' * J * r + r * J' * J) / 2)
        # the MPDO path: a product state and a one-site application, against dense matrices
        ls = liouville_space([0, 1, 2]; sym = :none)
        r1, r2 =
            (x -> x * x')(randn(rng, ComplexF64, d, d)), (x -> x * x')(randn(rng, ComplexF64, d, d))
        rho = mpdo_product_state(ls, [r1, r2])
        @test mpdo_dense(rho, ls) ≈ kron(r1, r2)
        @test mpdo_trace(rho, ls) ≈ tr(r1) * tr(r2)
        mpdo_apply!(rho, 1, ls, ket_super(A) * bra_super(B))             # stored-transpose rule
        @test mpdo_dense(rho, ls) ≈ kron(A * r1 * B, r2)
        @test_throws ArgumentError liouville_space([0, 1]; sym = :bogus)
    end

    @testset "OS-U2: Lindblad MPO == dense Liouvillian" begin
        cases = Any[]
        # `:strong` grades ket and bra charges separately, so only jumps that keep both (dephasing)
        # are allowed: the boundary drive and the pair loss are left out there. Its hopping halves are
        # charged on one side, the adjoint-view path with -1im / +1im couplings, like `:weak`.
        for sym in (:weak, :strong, :none)
            L = 3
            drive = sym !== :strong
            pairs, hs, jumps = _xx_model(L; drive = drive)
            push!(
                cases,
                (
                    "XX+dephasing$(drive ? "+drive" : "") $sym",
                    liouville_space([1, -1]; sym = sym),
                    L,
                    2,
                    pairs,
                    hs,
                    jumps,
                ),
            )
        end
        for (sym, loss_rate) in ((:weak, 0.4), (:strong, 0.0))
            L = 3
            pairs, hs, jumps, q, d = _bh_model(L; gam = loss_rate)
            push!(
                cases,
                (
                    "Bose-Hubbard nmax=2 $(iszero(loss_rate) ? "no loss" : "loss") $sym",
                    liouville_space(q; sym = sym),
                    L,
                    d,
                    pairs,
                    hs,
                    jumps,
                ),
            )
        end
        for (name, ls, L, d, pairs, hs, jumps) in cases
            W = lindblad_mpo(ls, L; pairs = pairs, onsite_h = hs, jumps = jumps)
            Wd = _lv_mpo_dense(W, ls, L)
            Ld = _lv_dense(L, d, pairs, hs, jumps)
            P = _lv_perm(L, d)
            # H_eff contracts the state with the MPO's s_ket leg: the stored matrix is the transpose
            # of the applied superoperator, which must be the Liouvillian.
            Lmpo = zeros(ComplexF64, size(Ld))
            Lmpo[P, P] = transpose(Wd)
            err = norm(Lmpo - Ld) / norm(Ld)
            @info "OS-U2 $name: ||L_mpo - L_dense|| / ||L|| = $err"
            @test err < 1e-12
        end
    end

    @testset "OS-U2b: a complex coupling on a charged adjoint half" begin
        # `_liouville_vertex` stores a charged right half as the adjoint view of the tensor of SB', and
        # `pair_mpo` multiplies it by the coupling (-1im / +1im). Telum read `c * X'` back as
        # conj(c) * X', so the weak-symmetry Lindblad MPO evolved conj(rho) (OS-U2 weak at 1.57).
        ls = liouville_space([1, -1]; sym = :weak)
        adjoint_half = liouville_op(ls, Matrix(ket_super(_SPm)'))'
        @test length(Telum.inds(adjoint_half)) == 3                     # charged: the adjoint path
        coupling = 0.3 - 0.7im
        scaled_half = coupling * adjoint_half
        compared = 0
        for sector in Telum.sector_slots(adjoint_half)
            Telum.is_sector_defined(adjoint_half, sector) || continue
            @test BUG._sector_block(scaled_half, sector) ≈
                  coupling .* BUG._sector_block(adjoint_half, sector)
            compared += 1
        end
        @test compared > 0
    end

    @testset "OS-U3: trace, Hermiticity, positivity" begin
        L, d = 3, 2
        pairs, hs, jumps = _xx_model(L)
        Ld = _lv_dense(L, d, pairs, hs, jumps)
        D = d^L
        Iv = _vecr(Matrix{ComplexF64}(I, D, D))
        @test norm(transpose(Iv) * Ld) < 1e-12                          # Tr L(rho) = 0 for all rho
        rng = Random.MersenneTwister(2)
        X = randn(rng, ComplexF64, D, D)
        r = X * X'
        r /= tr(r)
        Lr = _unvecr(Ld * _vecr(r), D)
        @test norm(Lr - Lr') < 1e-12                                    # Hermiticity preserved
        rt = _unvecr(exp(0.7 * Ld) * _vecr(r), D)
        @test minimum(eigvals(Hermitian((rt + rt') / 2))) > -1e-12      # positivity, dense
        @test real(tr(rt)) ≈ 1 atol = 1e-12
        # MPDO violations after COMPRESSED adaptive steps are measured, and within the budgets
        L = 6
        pairs, hs, jumps = _xx_model(L)
        ls = liouville_space([1, -1]; sym = :weak)
        W = lindblad_mpo(ls, L; pairs = pairs, onsite_h = hs, jumps = jumps)
        rho = mpdo_product_state(ls, [isodd(i) ? _NUP : I - _NUP for i = 1:L])
        for _ = 1:4
            cbe_bug_step!(
                rho,
                W,
                ComplexF64(0.1);
                order = 2,
                hermitian = false,
                tol_basis = 1e-6,
                tol_trunc = 1e-6,
                tol_expv = 1e-8,
                maxdim = 64,
                # the former method named (USER 12-01: the tests opt out of the ranked default):
                # with the ranked Krylov stage and `:rank_adaptive` (3af2bd1) this MPDO ends at trace
                # 0.951, herm 1.5e-3, min eigenvalue -0.017 (hov12dattr2 18368348). It replaces the
                # removed `:rank_tail` (herm 2.8e-7): osu3probe 18477372 measured herm 6.1e-7 with
                # 16 columns kept to 8, 1.6e-4 to 4.2e-4 with 8-column sketches and `:adaptive`.
                krylov_rank_tol = 0.0,
                expansion = DDQRExpansion(mode = :fixed, fixed_width = 16, fixed_rank = 8),
            )
        end
        c = mpdo_checks(rho, ls)
        @info "OS-U3 MPDO after 4 compressed steps: $(c)"
        @test !c.local_only
        @test c.herm < 1e-4
        cl = mpdo_checks(rho, ls; dense = false)                         # the local diagnostics
        @test cl.local_only && cl.herm < 1e-4 && cl.min_eig > -1e-4
    end

end
