# Telum's `svd(...; rank_rule)`, as `_extend_frame` (Test A's rank) and `_budget_svd` (the budgeted
# cut) use it: the rule reads the kept / truncated lists of the `cutoff`/`Nkeep` selection and
# returns how many values to keep, and the result must be exactly the second SVD those call sites
# took before, `svd(...; Nkeep = count)`:
#   - U(1) (block-sparse sectors, the sort across sectors) and no symmetry (one dense block);
#   - a count inside the kept list and one above it (clamped), with and without `Nkeep`/`cutoff`
#     (both call sites ask for at least 1);
#   - U, U S and Vd entry for entry (zero difference), the same spaces, the second SVD's lists;
#   - the rule sees the lists `get_lists = true` returns; a randomized SVD refuses a rule.
# Seconds.

using Test, LinearAlgebra, Random, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG: _randomize_like

"Spaces of every leg of `tensor`, as sorted (sector, dimension) lists."
sorted_spaces(tensor) =
    [sort(collect(Telum.spaces(tensor)[leg]); by = string) for leg = 1:length(Telum.inds(tensor))]

"Whether two SVD factors are the same tensor: equal spaces and zero difference."
same_factor(first_factor, second_factor) =
    sorted_spaces(first_factor) == sorted_spaces(second_factor) &&
    norm(TLArray(TLArray(first_factor) - TLArray(second_factor))) == 0

@testset "svd rank_rule equals the second SVD at Nkeep = count (symmetry $symmetry)" for symmetry in
                                                                                       (:U1, :none)
    set_symmetry!(symmetry)
    clear_fusion_cache!()
    chain_length = 6
    state = neel_state(chain_length)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    for _ = 1:2
        cbe_bug_step!(state, hamiltonian, ComplexF64(-0.1im); work_ceiling_rule = :maxdim)
    end
    canonical!(state, 3)
    frame = bond_frame(state, 3).U0
    tensor = _randomize_like(fusion_basis(frame, 1, 2; tag = "cbeG"), MersenneTwister(7))
    reference = svd(tensor, (1, 2), "rrL", "rrR"; cutoff = 0.0, get_lists = true)
    full_count = length(reference.kept_list)
    @test full_count >= 4                                     # fixture guard: something to cut
    for (selection, count) in (
        ((cutoff = 0.0,), 3),
        ((cutoff = 0.0,), full_count + 1),
        ((cutoff = 0.0, Nkeep = full_count - 1), 2),
        ((cutoff = 1e-1,), 1),
    )
        seen = Ref{Any}(nothing)
        rule(kept_list, trunc_list) = (seen[] = (kept_list, trunc_list); count)
        for get_lists in (true, false)
            ruled = svd(
                tensor,
                (1, 2),
                "rrL",
                "rrR";
                merge(selection, (get_lists = get_lists, rank_rule = rule))...,
            )
            # the rule's count, clamped to what the selection kept
            expected_count = min(count, length(first(seen[])))
            second = svd(
                tensor,
                (1, 2),
                "rrL",
                "rrR";
                merge(selection, (Nkeep = expected_count, get_lists = get_lists))...,
            )
            # S enters through U S (the lists carry its values)
            @test same_factor(ruled.U * ruled.S, second.U * second.S)
            @test same_factor(ruled.U, second.U)
            @test same_factor(ruled.Vd, second.Vd)
            @test isequal(ruled.kept_list, second.kept_list)
            @test isequal(ruled.trunc_list, second.trunc_list)
        end
        # the rule was shown the lists of the cutoff / Nkeep selection
        listed = svd(tensor, (1, 2), "rrL", "rrR"; selection..., get_lists = true)
        @test isequal(seen[], (listed.kept_list, listed.trunc_list))
    end
    @test_throws ArgumentError svd(
        tensor,
        (1, 2);
        Nkeep = 2,
        randomize = true,
        rank_rule = (kept_list, trunc_list) -> 1,
    )
end
set_symmetry!(:U1)                           # the mode is global: leave the suite's default
