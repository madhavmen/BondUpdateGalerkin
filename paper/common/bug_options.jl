# The BUG configuration of the paper and its record (§2.1: "Record the exact options used. Do not
# silently label optional features as defaults").
#
# Every paper run calls `cbe_bug_step!` with its TOLERANCES and resource limit only, so the method
# is the engine default (USER 2026-11-30, commit 3af2bd1): the randomised SVD of the double-
# discarded complement, ranked by the sectorwise rank-revealing QR and accepted by an independent
# holdout (`DDQRExpansion(mode = :rank_adaptive)`), the residual-weighted adaptive local Krylov
# stage with its directions ranked and kept to `tol_basis` (`krylov_rank_tol = nothing`), the
# rank-revealing QR for every split of the step (`factorization = :auto`), unchecked order-p
# closure (`closure_checks = false`) and the per-bond work ceiling `1.2 max(1, p - 1) d D_b`.
# An ablation arm passes its deviation explicitly through `variant_keywords` and is labelled.
#
# The local Krylov RECURRENCE is set per problem (USER 2026-12-03), not left to the engine's `:auto`
# (Lanczos for every Hermitian step): XX / XXZ `:lanczos`, the heat equation `:arnoldi`, the damped GP
# `:arnoldi` (non-Hermitian, what `:auto` gives). Both recurrences weigh each direction by its
# residual integral over the step and stop by the same rule (`_krylov_stop`); the directions stay
# ranked to `tol_basis`. Every arm, ablations included, carries the problem's recurrence.

import BondUpdateGalerkin.BUG: default_bond_ceiling_factor

"The local Krylov recurrences a paper driver may request (`DDQRExpansion(krylov_mode)`)."
const PAPER_KRYLOV_MODES = (:auto, :lanczos, :arnoldi)

"""
    paper_krylov_mode(variable, default) -> Symbol

The driver's Krylov recurrence from the environment variable `variable` (e.g. `PH_KRYLOV_MODE`),
`default` when unset; anything outside `PAPER_KRYLOV_MODES` is an error.
"""
function paper_krylov_mode(variable::AbstractString, default::AbstractString)
    mode = Symbol(get(ENV, variable, default))
    mode in PAPER_KRYLOV_MODES || error("$variable must be one of $(PAPER_KRYLOV_MODES), got $mode")
    return mode
end

"""
    bug_variant(name; krylov_mode = :auto) -> NamedTuple

The keywords an arm adds to the default step (Fig. 1, §3.3): `"default"` adds none beyond the
problem's Krylov recurrence. `krylov_mode` other than `:auto` is written into the arm's
`DDQRExpansion` (the default strategy's or the ablation's own), so every arm runs the same recurrence.
The §3.3 factorial arms: A `fixed_both`, B `fixed_krylov`, C `fixed_cbe_sequential`, D `sequential`,
E `default`; controls `exact_dd` (complete DD probe) and `rank_tail`; `relaxed_cap` the §4.1 cap check.
`fixed_cbe` and `fixed_krylov` are the plan's fixed-rank / fixed-depth controls (`krylov_depthK`
any fixed depth K), `sequential` the
unranked adaptive Krylov stage, `rank_tail` the former single-sketch XX default, `checked` the
validated closure loop, `trajectory` the experimental trajectory Krylov candidates.
"""
function bug_variant(name::AbstractString; krylov_mode::Symbol = :auto)
    keywords = _variant_keywords(name)
    krylov_mode === :auto && return keywords
    krylov_mode in PAPER_KRYLOV_MODES || error("unknown Krylov recurrence $krylov_mode")
    expansion = get(keywords, :expansion, DDQRExpansion())
    fields = Dict{Symbol,Any}(field => getfield(expansion, field) for field in fieldnames(DDQRExpansion))
    fields[:krylov_mode] = krylov_mode
    return merge(keywords, (expansion = DDQRExpansion(; fields...),))
end

"The deviation of an arm from the engine default, before the problem's recurrence is applied."
function _variant_keywords(name::AbstractString)
    name == "default" && return (;)
    name == "rank_tail" && return (expansion = DDQRExpansion(mode = :rank_tail),)
    name == "sequential" && return (krylov_rank_tol = 0.0,)
    name == "checked" && return (closure_checks = true,)
    # §4.1 "default vs relaxed cap": one ceiling max(d maxdim, d D_max) for every bond instead of
    # the per-bond 1.2 max(1, p - 1) d D_b, to show convergence is not an artifact of the cap
    name == "relaxed_cap" && return (work_ceiling_rule = :maxdim,)
    # §3.3 "If affordable, add exact DD ... controls": the complete DD-projected probe instead of the
    # randomised one (the engine's debug reference, `exact = true`)
    name == "exact_dd" && return (exact = true,)
    name == "fixed_cbe" &&
        return (expansion = DDQRExpansion(mode = :fixed, fixed_width = 8, fixed_rank = 4),)
    name == "fixed_krylov" && return (expansion = DDQRExpansion(krylov_fixed_depth = 8),)
    # krylov_depthK: the local Krylov stage stopped at a fixed depth K instead of by its residual
    # (the observed-order ablation: does the residual-controlled depth add temporal order?)
    if startswith(name, "krylov_depth")
        depth = parse(Int, chopprefix(name, "krylov_depth"))
        depth > 0 || error("variant $name: the fixed Krylov depth must be positive")
        return (expansion = DDQRExpansion(krylov_fixed_depth = depth),)
    end
    name == "fixed_both" && return (
        expansion = DDQRExpansion(
            mode = :fixed,
            fixed_width = 8,
            fixed_rank = 4,
            krylov_fixed_depth = 8,
        ),
    )
    name == "fixed_cbe_sequential" && return (
        expansion = DDQRExpansion(mode = :fixed, fixed_width = 8, fixed_rank = 4),
        krylov_rank_tol = 0.0,
    )
    name == "trajectory" && return (
        expansion = DDQRExpansion(
            krylov_candidates = :trajectory,
            krylov_frontier_candidates = :trajectory,
        ),
    )
    error("unknown BUG variant $name")
end

"""
    bug_option_record(variant, order; krylov_mode = :auto) -> Dict{Symbol,Any}

The §8 option columns of a BUG run, read off the strategy the step will actually use (the
variant's `expansion` or `DDQRExpansion()`, with the problem's recurrence), so the table states the
configuration rather than assuming it. The recurrence is the `krylov=` field of `expansion_mode`
(`auto` = the engine's choice: Lanczos on a Hermitian step, Arnoldi otherwise).
"""
function bug_option_record(variant::AbstractString, order::Integer; krylov_mode::Symbol = :auto)
    keywords = bug_variant(variant; krylov_mode = krylov_mode)
    expansion = get(keywords, :expansion, DDQRExpansion())
    krylov_rank = get(keywords, :krylov_rank_tol, nothing)
    sketch = if expansion.mode in (:rank_adaptive, :rank_fast)
        "pilot=$(expansion.rank_initial_width);holdout=$(expansion.holdout_width)"
    elseif expansion.mode in (:rank_tail, :fixed)
        "width=$(expansion.fixed_width)"
    else
        "holdout=$(expansion.holdout_width)"
    end
    krylov_label =
        krylov_rank === nothing ? "tol_basis" : (krylov_rank == 0 ? "sequential" : string(krylov_rank))
    expansion.krylov_fixed_depth > 0 && (krylov_label *= ";fixed_depth=$(expansion.krylov_fixed_depth)")
    expansion.krylov_candidates === :chain ||
        (krylov_label *= ";candidates=$(expansion.krylov_candidates)")
    return Dict{Symbol,Any}(
        :expansion_mode => "$(variant):$(expansion.mode)/rank_selection=$(expansion.rank_selection)/krylov=$(expansion.krylov_mode)",
        :sketch_width => sketch,
        :krylov_rank_tol => krylov_label,
        :closure_checks => get(keywords, :closure_checks, false),
        :workcap => get(keywords, :work_ceiling_rule, :bond) === :maxdim ? "maxdim" :
                    "bond:$(default_bond_ceiling_factor(order))",
        :root_method => "exp",
    )
end
