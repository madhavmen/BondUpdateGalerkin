# `src/BUG/Core/RankAdaptation/`

How the trial space grows and shrinks: the tolerance budget, the interface to the bond expansion,
the local Krylov enrichment, the order-p closure and the final truncation.

## The four tests of a step

Every basis decision is a test against a share of `tol_basis`:

- **Test A** — the retained-rank tail of a frame (`truncation.jl`).
- **Test B** — the sampled residual of the randomised bond expansion (`BUG/Randomised/sketch.jl`).
- **Test C / D** — the first and the later local Krylov directions (`krylov_enrichment.jl`).

The closure adds the frontier leak for `order > 1`. Every verdict lands in the step's
`AdaptiveLedger` (`basis_budget.jl`).

## The local Krylov recurrence

Tests C/D grow each K/L frame (and each frontier frame of the closure) by a local Krylov chain on
the one-site generator. A new direction is added until its residual-integral weight over the step
(`_kry_weight`, which bounds the defect's propagation over the rest of the step by 1: exact for a
unitary step, an upper bound for a dissipative one) is within the bond's share of `tol_krylov`
(`_krylov_stop`). `krylov_fixed_depth = N > 0` (default 2, a tuning parameter; 0 is the
tolerance only) also stops the chain after `N` vectors, whichever comes first; a chain cut at `N`
with weight left reports the tolerance as unmet. The recurrence is
chosen per step by `DDQRExpansion(krylov_mode)`: `:auto` (default) is resolved by `cbe_bug_step!`
from `hermitian`, Lanczos on a Hermitian step and Arnoldi otherwise (`resolve_krylov_recurrence`).
Both build the same directions; Lanczos needs one inner product per step instead of CGS2 against
the whole basis (XX domain wall, L = 64: ~0.74x the Krylov-stage time, same error and chi). One
recurrence per file. Lanczos keeps its basis semi-orthogonal by Simon's partial
reorthogonalisation.

A ranked stage (`krylov_rank_tol > 0`, default `tol_basis`) collects every chain vector above the
allowance and keeps the fewest strongest directions whose discarded tail fits `krylov_rank_tol`
(`_append_ranked`); `krylov_rank_tol = 0` appends each vector's directions in chain order.

## The work ceiling

Every DD-QR CBE and local Krylov stage of bond `b` is capped (`cbe_bug_step!`'s
`work_ceiling_rule`, default `:bond`) at `min(ceil(f d D_b), d*maxdim)`, `D_b` the bond's
dimension at the start of the step (`bond_work_ceilings`), with `f = 1.2 max(1, p - 1)` at order `p`
(`default_bond_ceiling_factor`, `DEFAULT_BOND_CEILING_FACTOR`); an explicit `bond_ceiling_factor`
may be any `f > 1/d`, since `f d D_b` then still exceeds `D_b` (`:bond_strict`, which drops the `d`,
needs `f > 1`). At 1.2 it held on the XX domain
wall with no violations and no bond-dimension bloat up to order 2; the closure frontiers of orders 3
and 4 need the larger factor (at 1.2 they stopped at the ceiling and the order was lost at dt >= 0.2).
The stages share the room above
`D_b`: the bond expansion runs first and may fill only half of it (`expansion_ceiling`,
`EXPANSION_ROOM_SHARE`), so the local Krylov directions and the closure frontiers that follow keep
room (an expansion that selects many directions otherwise starves both: damped GP, L = 16, error
doubled and rank 33 -> 45). The clamp is `d*maxdim`, not `maxdim`, so a bond at `maxdim` still has
working room; the final compression cuts the state to `maxdim`. A known limit, measured on a Neel
quench: a product state's first step gets `ceil(1.2 d)` per bond, which can be below what a bulk
quench needs; `work_ceiling_rule = :maxdim` (one ceiling `d*maxdim`) avoids it.

## Files

| file | contents |
|---|---|
| `basis_budget.jl` | `AdaptiveBudget` (the three tolerances), `TOL_DEFAULTS`, `basis_allocation`/`BasisAllocation` (how `tol_basis` is split over bonds and tests), `indicator`, the work ceiling (`work_ceiling`, `bond_work_ceilings`, `WorkCeiling`), and the ledger: `AdaptiveLedger`, `merge_ledger!`, `budget_status`, `budget_diagnostic`, `_log_bond!`. |
| `basis_expansion.jl` | The `BasisExpansion` interface the sweeps call: `expand_frame`, `sketch_closures`, `folded_sketch_closures`, `sampled_leak`, and the local Krylov settings `krylov_controls` / `resolve_krylov_recurrence`. `BUG/Randomised` supplies the `DDQRExpansion` methods. |
| `krylov_enrichment.jl` | The half-sweep Krylov stage (Tests C/D): the step weight of a Krylov direction (`_kry_weight`, a residual integral), `_extend_frame` (its ranked columns by the pivoted QR or the SVD), `_append_ranked` (for `krylov_rank_tol > 0`), `_krylov_enrich`, and `_record_krylov!`. |
| `krylov_recurrence.jl` | The choice of local recurrence `_krylov_enrich` drives (`_krylov_basis`, `KRYLOV_RECURRENCES`), the shared stopping rule `_krylov_stop` (tolerance, or `fixed_depth` vectors, whichever first) and inner products. |
| `krylov_lanczos.jl` | `_lanczos_chain`: three-term Lanczos, Hermitian one-site generators only (the default on a Hermitian step). |
| `krylov_arnoldi.jl` | `_arnoldi_chain`: CGS2 Arnoldi, any generator (the default when `hermitian = false`). |
| `krylov_closure_frames.jl` | The order-p closure's frames (`KLFrames`), their environment caches, `KrylovFrontier`, `frames_from_state`, the projections of the state and its frontiers onto the frames. |
| `krylov_closure_loop.jl` | The closure drivers `_krylov_closure!` and `_single_pass_closure!`: loop over the frontiers `j = 1..p-1` until each one's outside action is within its share. |
| `krylov_frontier_bonds.jl` | One frontier bond: frames with a prescribed isometry, the leak measurements, the bond action, `_frontier_expand` (the bond expansion inside the closure), and `_frame_at_ceiling` / `_record_frame_at_ceiling!` (the skip of a frame already at its work ceiling, and its verdict). |
| `truncation.jl` | The final rank truncation (`truncate_sweep!`, `truncate_recursive!`: by the pivoted QR's exact row tails or the SVD) and the deterministic rank and frame helpers shared with `BUG/Randomised` (preselection, the kept-state union's QR form, the Test A tail, per-sector room, reorthonormalisation). |

The sweeps that call these, bond by bond, are in `../Sweeps/`.
