# The BUG configuration of the paper and its record (§2.1: "Record the exact options used. Do not
# silently label optional features as defaults").
#
# Every paper run calls `cbe_bug_step!` with its TOLERANCES and resource limit only, so the
# "default" arm is the engine default (USER 2026-12-25): a fixed sketch of the double-discarded
# complement (`DDQRExpansion()` = 4 columns, the 2 strongest directions kept by the sectorwise
# rank-revealing QR, no holdout) and the residual-weighted local Krylov stage capped at 2 vectors,
# its directions ranked and kept to `tol_basis` (`krylov_rank_tol = nothing`), the rank-revealing
# QR for every split of the step (`factorization = :auto`), unchecked order-p closure
# (`closure_checks = false`) and the per-bond work ceiling `1.2 max(1, p - 1) d D_b`. Sketch width,
# retention and Krylov depth are tuned per problem with `fixed_cbe_wW_rR_kK`; `PROBLEM_VARIANTS`
# records the setting each problem runs and why (the heat equation: K = 0).
# Runs on code before 2026-12-25 used the holdout-certified selection with the tolerance-only
# Krylov chain as the default; that method is the "rank_adaptive" arm here, and the §3.3 ablation
# arms keep it as their base so their earlier results stay reproducible.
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
`fixed_cbe_wW_rR_kK` is the default's family: oversampling W (sketch columns), retention R and
Krylov depth K (`K = 0`: the chain stops at its tolerance only); the default is `fixed_cbe_w4_r2_k2`.
`ceilingF` is the default with the per-bond ceiling factor F (frames up to F d D_b).
`rank_adaptive` is the holdout-certified selection with the tolerance-only Krylov chain (the
default before 2026-12-25), and the base of the §3.3 factorial arms: A `fixed_both`, B
`fixed_krylov`, C `fixed_cbe_sequential`, D `sequential`, E `rank_adaptive`; control `exact_dd`
(complete DD probe); `relaxed_cap` the §4.1 cap check; `checked` the validated closure loop.
`fixed_cbe` (W = 8, R = 4) and `fixed_cbe_wW_rR` are fixed sketches with the tolerance-only
chain; `fixed_krylov` (K = 8) and `krylov_depthK` cap the certified selection's chain at K vectors
(it stops at the residual tolerance or after K vectors, whichever comes first).
The former `rank_tail` and `trajectory` arms used options removed on 12-04 (`1649d0c`); their
results are reproduced at an earlier commit, not here.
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

"""
    PROBLEM_VARIANTS

The basis setting each paper problem runs as its main arm (USER 2026-12-25: sketch width W,
retention R and Krylov depth K differ between problems; the reason is recorded with the value):

- `:xx` (XX / XXZ / Heisenberg chains, MPS): `"default"` = W 4, R 2, K 2, the engine default.
  It is the fastest setting at matched error (paper-v12 pxews 18926363), and BUG p keeps its
  rate p + 1 at K = 2 (paper-v14 pxorder14). On XX, K = 0 gives the same errors (paper-v15 pxk0
  18968894).
- `:heat` (periodic 2D heat equation, QTT): `"fixed_cbe_w4_r2_k0"`, the chain stopped by its
  tolerance only. The QTT Laplacian is stiff (h Lambda = 5 to 200 at the paper steps), and a chain
  cut at K vectors leaves a global frame error of order h^K, whatever the BUG order. At K = 2 the
  cut binds on 10 to 18 bonds per step and every BUG order converges at rate 2; K = 4 gives rate
  4.5 to 4.9, and K = 0 restores the certified selection's errors (1e-9 to 1e-11). The sketch is
  not the issue: a wider one helps only 1.5 to 3x at K = 2, the rank never grows past the initial
  one, and W 4 R 2 at K = 0 matches the certified selection (paper-v15 pdheat15 18961930).
"""
const PROBLEM_VARIANTS = Dict(:xx => "default", :heat => "fixed_cbe_w4_r2_k0")

"The main-arm variant of `problem` (`PROBLEM_VARIANTS`)."
problem_variant(problem::Symbol) =
    get(() -> error("no basis setting recorded for problem $problem"), PROBLEM_VARIANTS, problem)

"The holdout-certified selection with the tolerance-only Krylov chain (the default before 2026-12-25)."
certified_expansion(; fields...) = DDQRExpansion(; mode = :rank_adaptive, krylov_fixed_depth = 0, fields...)

"A fixed sketch of `width` columns keeping `retained` directions, the Krylov chain capped at `depth` (0: none)."
function fixed_sketch_expansion(name, width, retained, depth)
    0 < retained <= width || error("variant $name: need 0 < retained (R) <= width (W)")
    depth >= 0 || error("variant $name: the Krylov depth K must be nonnegative")
    return DDQRExpansion(mode = :fixed, fixed_width = width, fixed_rank = retained, krylov_fixed_depth = depth)
end

"The deviation of an arm from the engine default, before the problem's recurrence is applied."
function _variant_keywords(name::AbstractString)
    name == "default" && return (;)
    # fixed_cbe_wW_rR_kK: the default's family, every parameter explicit (USER 12-25: sketch width,
    # retention and Krylov depth are tuned per problem)
    family_match = match(r"^fixed_cbe_w(\d+)_r(\d+)_k(\d+)$", name)
    if family_match !== nothing
        width, retained, depth = parse.(Int, family_match.captures)
        return (expansion = fixed_sketch_expansion(name, width, retained, depth),)
    end
    # ceilingF: the default with the per-bond ceiling factor F (frames up to F d D_b, default
    # 1.2 max(1, p - 1)), to measure whether the rank-adaptive BUG needs the whole doubled basis
    ceiling_match = match(r"^ceiling(\d+(?:\.\d+)?)$", name)
    if ceiling_match !== nothing
        ceiling_factor = parse(Float64, ceiling_match.captures[1])
        ceiling_factor > 0 || error("variant $name: the ceiling factor must be positive")
        return (bond_ceiling_factor = ceiling_factor,)
    end
    name == "rank_adaptive" && return (expansion = certified_expansion(),)
    name == "sequential" && return (expansion = certified_expansion(), krylov_rank_tol = 0.0)
    name == "checked" && return (expansion = certified_expansion(), closure_checks = true)
    # §4.1 "default vs relaxed cap": one ceiling max(d maxdim, d D_max) for every bond instead of
    # the per-bond 1.2 max(1, p - 1) d D_b, to show convergence is not an artifact of the cap
    name == "relaxed_cap" && return (expansion = certified_expansion(), work_ceiling_rule = :maxdim)
    # §3.3 "If affordable, add exact DD ... controls": the complete DD-projected probe instead of the
    # randomised one (the engine's debug reference, `exact = true`)
    name == "exact_dd" && return (expansion = certified_expansion(), exact = true)
    name == "fixed_cbe" && return (expansion = fixed_sketch_expansion(name, 8, 4, 0),)
    # fixed_cbe_wW_rR: the fixed RSVD at oversampling W keeping the R strongest directions with the
    # tolerance-only chain, the fixed-vs-holdout scan (USER 12-23); "fixed_cbe" is W = 8, R = 4
    sketch_match = match(r"^fixed_cbe_w(\d+)_r(\d+)$", name)
    if sketch_match !== nothing
        width, retained = parse.(Int, sketch_match.captures)
        return (expansion = fixed_sketch_expansion(name, width, retained, 0),)
    end
    name == "fixed_krylov" && return (expansion = certified_expansion(krylov_fixed_depth = 8),)
    # krylov_depthK: the certified selection's Krylov stage capped at K vectors (it still stops
    # earlier when the residual tolerance is met; the observed-order ablation: does a deeper chain
    # add temporal order?)
    if startswith(name, "krylov_depth")
        depth = parse(Int, chopprefix(name, "krylov_depth"))
        depth > 0 || error("variant $name: the fixed Krylov depth must be positive")
        return (expansion = certified_expansion(krylov_fixed_depth = depth),)
    end
    name == "fixed_both" && return (expansion = fixed_sketch_expansion(name, 8, 4, 8),)
    name == "fixed_cbe_sequential" &&
        return (expansion = fixed_sketch_expansion(name, 8, 4, 0), krylov_rank_tol = 0.0)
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
    sketch = if expansion.mode === :rank_adaptive
        "pilot=$(expansion.rank_initial_width);holdout=$(expansion.holdout_width)"
    elseif expansion.mode === :fixed
        "width=$(expansion.fixed_width);rank=$(expansion.fixed_rank)"
    else
        "holdout=$(expansion.holdout_width)"
    end
    krylov_label =
        krylov_rank === nothing ? "tol_basis" : (krylov_rank == 0 ? "sequential" : string(krylov_rank))
    expansion.krylov_fixed_depth > 0 && (krylov_label *= ";fixed_depth=$(expansion.krylov_fixed_depth)")
    return Dict{Symbol,Any}(
        :expansion_mode => "$(variant):$(expansion.mode)/rank_selection=$(expansion.rank_selection)/krylov=$(expansion.krylov_mode)",
        :sketch_width => sketch,
        :krylov_rank_tol => krylov_label,
        :closure_checks => get(keywords, :closure_checks, false),
        :workcap => get(keywords, :work_ceiling_rule, :bond) === :maxdim ? "maxdim" :
                    "bond:$(get(keywords, :bond_ceiling_factor, default_bond_ceiling_factor(order)))",
        :root_method => "exp",
    )
end
