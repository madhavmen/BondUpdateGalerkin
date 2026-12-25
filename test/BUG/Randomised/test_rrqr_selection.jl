# The rank-revealing QR selection of the ranked DD modes (`DDQRExpansion(rank_selection = :rrqr)`):
#   - the default `:auto` is the rank-revealing QR, and the SVD bisection under SU(2);
#   - `_tail_ranks`, the cross-sector tail rule, on plain pivoted-QR row weights;
#   - on a plain matrix, the row-weight tail of a column-pivoted QR is the exact residual of its
#     kept columns, and on a well-separated spectrum it keeps the SVD's rank;
#   - the ranked candidates of every rank (`_ranked_bases`) on a symmetric sketch: exactly that
#     many orthonormal directions outside the frame, the residual falling with the rank and never
#     below the SVD's;
#   - the step: the XX chain against the dense exp(-i t H) reference (U(1) and no symmetry), the
#     default no less accurate than the SVD (`:svd`) in both ranked modes (`:rank_adaptive`,
#     `:fixed`) and with the engine defaults (the 4-column, rank-2 fixed sketch, Krylov depth 2),
#     and the free-fermion magnetisation; an unknown selection, and the removed
#     `:rank_tail` mode, are refused;
#   - the nested widening of `:rank_adaptive`: an extension probe (`_dd_probe(...; nested_from)`)
#     joined to the narrow one has the per-sector columns of one fresh wide probe, and at a tight
#     `tol_basis` the widening step matches the dense reference as well as `:adaptive`.
# Seconds.

using Test, LinearAlgebra, Random, LurCGT, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG:
    _tail_ranks, _resolve_rank_selection, _ranked_bases, _randomize_like, _dd_probe

include(joinpath(@__DIR__, "..", "..", "common", "dense_reference.jl"))
include(joinpath(@__DIR__, "..", "..", "common", "free_fermion.jl"))

# Squared row norms of a pivoted QR's R, the `row_weights` `_tail_ranks` reads.
_row_weights(factorization) = vec(sum(abs2, factorization.R; dims = 2))

@testset "rank-revealing QR selection (rank_selection = :rrqr)" begin
    @testset "default: the rank-revealing QR, the SVD bisection under SU(2)" begin
        @test DDQRExpansion().rank_selection === :auto
        for symmetry in (:U1, :Z2, :none)
            set_symmetry!(symmetry)
            @test _resolve_rank_selection(:auto) === :rrqr
            @test _resolve_rank_selection(:svd) === :svd
        end
        set_symmetry!(:SU2)
        @test _resolve_rank_selection(:auto) === :svd
        @test _resolve_rank_selection(:rrqr) === :rrqr     # explicit; refused by the step
        set_symmetry!(:U1)
    end

    @testset "_tail_ranks: one sector" begin
        weights, columns, eligible = [[100.0, 10.0, 1.0, 0.01]], [1], [4]
        @test _tail_ranks(weights, columns, eligible, sqrt(1.02), 8) == [2]   # tail 1.01 fits
        @test _tail_ranks(weights, columns, eligible, sqrt(1.0), 8) == [3]    # 1.01 does not
        @test _tail_ranks(weights, columns, eligible, 0.0, 8) == [4]          # everything
        @test _tail_ranks(weights, columns, eligible, 0.0, 1) == [1]          # the cap binds
        @test _tail_ranks(weights, columns, [1], 0.0, 8) == [1]               # roundoff rows not offered
        @test _tail_ranks(weights, columns, eligible, 11.0, 8) == [0]         # it already fits
        @test _tail_ranks([[0.0, 0.0]], [2], [0], 0.0, 8) == [0]              # an empty sketch
    end

    @testset "_tail_ranks: strongest first across sectors, per-sector normalisation" begin
        # gains weight / n_q: sector 1 (n = 4): 2, 0.25; sector 2 (n = 1): 3, 0.5. Total 5.75.
        weights, columns, eligible = [[8.0, 1.0], [3.0, 0.5]], [4, 1], [2, 2]
        @test _tail_ranks(weights, columns, eligible, 1.0, 8) == [1, 1]          # 5.75 - 3 - 2
        @test _tail_ranks(weights, columns, eligible, sqrt(0.5), 8) == [1, 2]    # then 0.5
        @test _tail_ranks(weights, columns, eligible, sqrt(0.2), 8) == [2, 2]
        @test _tail_ranks(weights, columns, eligible, 0.0, 3) == [1, 2]          # cap, strongest kept
    end

    @testset "the pivoted-QR tail is the exact residual; separated spectrum keeps the SVD rank" begin
        rng = MersenneTwister(11)
        singular_values = [10.0, 5.0, 1.0, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
        left_vectors = Matrix(qr(randn(rng, ComplexF64, 30, 8)).Q)
        right_vectors = Matrix(qr(randn(rng, ComplexF64, 8, 8)).Q)
        sketch = left_vectors * Diagonal(singular_values) * right_vectors'
        factorization = qr(sketch, ColumnNorm())
        weights = _row_weights(factorization)
        orthonormal = Matrix(factorization.Q)
        for kept = 0:8
            residual = sketch - orthonormal[:, 1:kept] * (orthonormal[:, 1:kept]' * sketch)
            @test isapprox(
                sum(weights[(kept+1):end]; init = 0.0),
                norm(residual)^2;
                rtol = 1e-8,
                atol = 1e-24,
            )
        end
        # The SVD keeps 3 at an allowance of 1e-2 (tail ~1e-3, and 1 without the third value).
        svd_rank =
            findfirst(kept -> sqrt(sum(abs2, singular_values[(kept+1):end])) <= 1e-2, 0:8) - 1
        @test svd_rank == 3
        @test _tail_ranks([weights], [1], [8], 1e-2, 8) == [svd_rank]
    end

    # The candidates of every rank from one factorisation, against the SVD's of the same sketch: a
    # Gaussian sketch in the frame's layout with its frame part projected out, at the bond whose
    # fused space leaves the most room outside the frame.
    @testset "_ranked_bases, symmetry $symmetry" for symmetry in (:U1, :none)
        set_symmetry!(symmetry)
        clear_fusion_cache!()
        state = neel_state(6)
        for _ = 1:2
            cbe_bug_step!(
                state,
                xxz_mpo(6; J = 1.0, delta = 0.0),
                ComplexF64(-0.1im);
                work_ceiling_rule = :maxdim,
            )
        end
        frames = [(canonical!(state, bond); bond_frame(state, bond).U0) for bond = 1:5]
        room(candidate) = leg_dim(candidate, 1) * leg_dim(candidate, 2) - leg_dim(candidate, 3)
        frame = frames[argmax(map(room, frames))]
        fused = fusion_basis(frame, 1, 2; tag = "cbeG")
        projected = TLArray(perp_component(frame, _randomize_like(fused, MersenneTwister(3))))
        available = room(frame)
        @test available >= 3
        rrqr_bases = _ranked_bases(frame, projected, :left, :rrqr, KernelCounters())
        svd_bases = _ranked_bases(frame, projected, :left, :svd, KernelCounters())
        residual(basis) = norm(perp_component(basis, projected))
        # Residuals at the full rank are roundoff for both selections (suite 18003486: 1.9e-15
        # against 2.1e-15), where the SVD's optimality says nothing.
        roundoff = 1e-12 * norm(projected)
        @test rrqr_bases(0) === nothing
        previous = norm(projected)
        for rank = 1:available
            basis = rrqr_bases(rank)
            @test leg_dim(basis, 3) == rank
            @test norm(basis)^2 ≈ rank                                  # orthonormal columns
            @test norm(perp_component(frame, basis))^2 ≈ rank           # outside the frame
            current = residual(basis)
            @test current <= previous * (1 + 1e-10) + roundoff
            # the SVD is optimal
            @test current >= residual(svd_bases(rank)) * (1 - 1e-8) - roundoff
            previous = current
        end
        @test previous <= 1e-10 * norm(projected)                   # the full rank leaves nothing

        # Nested extension (`:rank_adaptive` widening): the earlier probe joined with its extension
        # has, sector by sector, the column count of one fresh probe of the wider width, and the
        # extension lies in the discarded space like any probe.
        sector_columns(probe) = Dict(Telum.spaces(probe)[3])
        narrow_width, wide_width = 2, min(6, available)
        narrow = _dd_probe(frame, :left, narrow_width; rng = MersenneTwister(5))
        extension = _dd_probe(
            frame,
            :left,
            wide_width;
            rng = MersenneTwister(6),
            nested_from = narrow_width,
        )
        fresh = _dd_probe(frame, :left, wide_width; rng = MersenneTwister(7))
        if leg_dim(fresh, 3) > leg_dim(narrow, 3)
            joined = TLArray(
                oplus(
                    [narrow, TLArray(setitag(extension, 3, Telum.inds(narrow)[3].itags))],
                    (3,),
                ),
            )
            @test sector_columns(joined) == sector_columns(fresh)
            @test leg_dim(extension, 3) == leg_dim(fresh, 3) - leg_dim(narrow, 3)
            @test norm(perp_component(frame, extension)) ≈ norm(extension)
        else
            # every sector already saturated by the narrow probe: no column to add
            @test extension === nothing
        end
        # Nothing to add at the same width.
        @test _dd_probe(
            frame,
            :left,
            narrow_width;
            rng = MersenneTwister(8),
            nested_from = narrow_width,
        ) === nothing
    end

    # The XX chain from the Neel state against the dense exp(-i t H); every stage of the step works.
    # `:maxdim`: the default per-bond ceiling starves a bulk quench from a product state (README,
    # "Defaults"), and both selections then stop at the same capped 6.1e-3 (suite 17959752).
    # Returns the relative error, whether a step reported its work ceiling binding, and the most
    # probe columns one bond streamed (under `:rank_adaptive` nesting, its final sketch width).
    function dense_error(symmetry, expansion; work_ceiling_rule = :maxdim, tol_basis = 1e-6)
        set_symmetry!(symmetry)
        clear_fusion_cache!()
        chain_length, step_count, time_step = 8, 5, 0.1
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        state = neel_state(chain_length)
        exact =
            exp(
                -im *
                step_count *
                time_step *
                Matrix(dense_heisenberg(chain_length; J = 1.0, delta = 0.0)),
            ) * dense_state(state)
        ceiling_bound, widest_probe = false, 0
        for _ = 1:step_count
            result = cbe_bug_step!(
                state,
                hamiltonian,
                ComplexF64(-im * time_step);
                order = 2,
                tol_basis = tol_basis,
                tol_trunc = 1e-10,
                work_ceiling_rule = work_ceiling_rule,
                rng = MersenneTwister(7),
                expansion = expansion,
            )
            ceiling_bound |= result.ledger.workcap_reached
            widest_probe = max(
                widest_probe,
                maximum(entry.n_probes for entry in result.ledger.bond_log; init = 0),
            )
        end
        return (norm(dense_state(state) - exact) / norm(exact), ceiling_bound, widest_probe)
    end

    # The ranked modes, default (the rank-revealing QR) against `rank_selection = :svd`; the
    # absolute bound only says the step works. The first two are the tolerance-only Krylov chain
    # these bounds were set with; "engine defaults" is `DDQRExpansion()` itself.
    ranked_modes = [
        ("rank_adaptive", (mode = :rank_adaptive, krylov_fixed_depth = 0)),
        ("fixed", (mode = :fixed, fixed_width = 8, fixed_rank = 4, krylov_fixed_depth = 0)),
        ("engine defaults", NamedTuple()),
    ]
    @testset "dense XX reference, $name, symmetry $symmetry" for (name, options) in ranked_modes,
        symmetry in (:U1, :none)

        error_svd, _ = dense_error(symmetry, DDQRExpansion(; options..., rank_selection = :svd))
        error_default, _ = dense_error(symmetry, DDQRExpansion(; options...))
        @test error_default < 5e-2
        @test error_default <= 1.25 * error_svd
    end

    # A 2-column pilot sketch (`rank_initial_width = 1`) at a tight basis tolerance makes
    # `:rank_adaptive` widen by nested extension: some bond must stream more than the pilot's 2
    # columns, the join of narrow and extension sketches. The step must stay as accurate as the
    # incremental `:adaptive` controller, which never takes that path, against the same dense
    # exp(-i t H). (A 4-column pilot never widened here, and the sketch join went untested.)
    @testset "dense XX, rank_adaptive widening, symmetry $symmetry" for symmetry in (:U1, :none)
        error_ranked, _, widest_probe =
            dense_error(
                symmetry,
                DDQRExpansion(mode = :rank_adaptive, rank_initial_width = 1, krylov_fixed_depth = 0);
                tol_basis = 1e-10,
            )
        error_incremental, _ = dense_error(
            symmetry,
            DDQRExpansion(mode = :adaptive, krylov_fixed_depth = 0);
            tol_basis = 1e-10,
        )
        println(
            "NESTED-WIDENING symmetry=$symmetry rank_adaptive=$error_ranked adaptive=$error_incremental widest_probe=$widest_probe",
        )
        @test widest_probe > 2
        @test error_ranked < 5e-2
        @test error_ranked <= 1.25 * error_incremental + 1e-8
    end

    @testset "free-fermion magnetisation, Neel L = 12" begin
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, step_count, time_step = 12, 10, 0.05
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        exact = xx_free_fermion_sz(
            chain_length,
            step_count * time_step;
            J = 1.0,
            occupied = 1:2:chain_length,
        )
        state = neel_state(chain_length)
        for _ = 1:step_count
            cbe_bug_step!(
                state,
                hamiltonian,
                ComplexF64(-im * time_step);
                order = 2,
                rng = MersenneTwister(7),
                expansion = DDQRExpansion(
                    mode = :rank_adaptive,
                    rank_selection = :rrqr,
                    krylov_fixed_depth = 0,
                ),
            )
        end
        magnetisation_error =
            maximum(abs.(real.(magnetisation(copy(state))) ./ real(overlap(state, state)) .- exact))
        @test magnetisation_error < 1e-4
    end

    @testset "an unknown selection is refused" begin
        set_symmetry!(:U1)
        clear_fusion_cache!()
        for expansion in (
            DDQRExpansion(rank_selection = :lu),
            DDQRExpansion(mode = :rank_tail),   # removed (2026-12-04)
        )
            @test_throws ArgumentError cbe_bug_step!(
                neel_state(4),
                xxz_mpo(4; J = 1.0, delta = 0.0),
                ComplexF64(-0.1im);
                expansion = expansion,
            )
        end
    end
end
