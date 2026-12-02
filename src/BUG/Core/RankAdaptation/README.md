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
the one-site generator, stopped adaptively: a new direction is added until its residual-integral
weight over the step is within the bond's share of `tol_krylov` (`_krylov_stop`; a fixed depth,
`krylov_fixed_depth > 0`, is an experimental baseline). The recurrence is chosen per step by
`DDQRExpansion(krylov_mode)`: `:auto` (default) is resolved by `cbe_bug_step!` from `hermitian`,
Lanczos on a Hermitian step and Arnoldi otherwise (`resolve_krylov_recurrence`). Both build the
same directions; Lanczos needs one inner product per step instead of CGS2 against the whole basis
(XX domain wall, L = 64: ~0.74x the Krylov-stage time, same error and chi). One recurrence per file.
Lanczos keeps its basis semi-orthogonal by Simon's partial reorthogonalisation. The older
safeguard, reorthogonalising every other vector past depth 20 against the whole basis, is off by
default (`DDQRExpansion(lanczos_periodic_reorth = true)` restores it): stiff heat BUG4 3-10% faster,
errors within the rank-flip scatter, XX unchanged (`test_local_lanczos.jl`).

The weight bounds the defect's propagation over the rest of the step by 1 (`krylov_weight =
:unit`, exact for a unitary step, an upper bound for a dissipative one). `krylov_weight =
:propagated` (experimental, default off) replaces that 1 by the Galerkin propagation
`||exp((1-s) tau H_{k+1}) e_{k+1}||`, scoring each direction one step later. On a stiff dense heat
Laplacian it is 1.2-80x below the true error (the chain stops early and misses its allowance),
although the true propagation factor would make the bound nearly sharp (`test_krylov_weights.jl`).
On a unitary step it is the unit weight bit for bit.

A ranked stage (`krylov_rank_tol > 0`) ranks the chain's vectors at their weights
(`krylov_candidates = :chain`, default). `krylov_candidates = :trajectory` (experimental, default
off) runs the same chain and stop on the state's seed but ranks the principal directions of the
local solution `V_k exp(s tau H_k) e_1` it converged to, in `L2(0, 1)` and at the step's end
(`_trajectory_snapshots`, `_trajectory_candidates`). On a stiff dissipative step the polynomial
chain passes through many directions of modes that decay within the step; the trajectory keeps
only what the solution holds. In a dense two-mode model of the stiff 2D heat step (nu 1e-2, h
0.1-0.5, tol 1e-6 / 1e-8) the frames were 2.5-4.5x narrower at errors within the tolerance. On the
QTT step (L = 16, nu 1e-2) it shrank the half-sweep frames as predicted, but the order-p closure
frontiers' chains then refilled them to the ceiling; `krylov_frontier_candidates = :trajectory`
(experimental, default off) makes the same choice for those chains, ranking each frontier's local
evolution over the step in the absolute normalisation of its weights.

## The work ceiling

Every DD-QR CBE and local Krylov stage of bond `b` is capped (`cbe_bug_step!`'s
`work_ceiling_rule`, default `:bond`) at `min(ceil(f d D_b), d*maxdim)`, `D_b` the bond's
dimension at the start of the step (`bond_work_ceilings`), with `f = 1.2 max(1, p - 1)` at order `p`
(`default_bond_ceiling_factor`, `DEFAULT_BOND_CEILING_FACTOR`). At 1.2 it held on the XX domain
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
| `basis_expansion.jl` | The `BasisExpansion` interface the sweeps call: `expand_frame`, `sketch_closures`, `folded_sketch_closures`, `sampled_leak`; for the local Krylov directions the traits `expands_krylov_directions`, `batches_krylov_directions`, `partners_opposite_frame`, `forwards_krylov_directions` and the batched `expand_frame_directions`. `BUG/Randomised` supplies the `DDQRExpansion` methods. |
| `krylov_enrichment.jl` | The half-sweep Krylov stage (Tests C/D): the step weight of a Krylov direction (`_kry_weight`, a residual integral), `_extend_frame` (its ranked columns by the pivoted QR or the SVD), `_append_ranked` (for `krylov_rank_tol > 0`), `_krylov_enrich`, and `_record_krylov!`. |
| `krylov_trajectory.jl` | The trajectory candidates (`_trajectory_snapshots`, `_trajectory_candidates`, their coefficients by the pivoted QR or the SVD). |
| `krylov_recurrence.jl` | The choice of local recurrence `_krylov_enrich` drives (`_krylov_basis`, `KRYLOV_RECURRENCES`), the stopping weights (`KRYLOV_WEIGHTS`, the deferred score of `:propagated`), the ranked stage's candidates (`KRYLOV_CANDIDATES`), the shared stopping rule `_krylov_stop` and inner products. |
| `krylov_lanczos.jl` | `_lanczos_chain`: three-term Lanczos, Hermitian one-site generators only (the default on a Hermitian step). |
| `krylov_arnoldi.jl` | `_arnoldi_chain`: CGS2 Arnoldi, any generator (the default when `hermitian = false`), and the chain whose space grows while it runs (`rebase`: the in-chain CBE fed forward, `krylov_cbe_forward`). |
| `krylov_closure_frames.jl` | The order-p closure's frames (`KLFrames`), their environment caches, `KrylovFrontier`, `frames_from_state`, the projections of the state and its frontiers onto the frames. |
| `krylov_closure_loop.jl` | The closure drivers `_krylov_closure!` and `_single_pass_closure!`: loop over the frontiers `j = 1..p-1` until each one's outside action is within its share. |
| `krylov_frontier_bonds.jl` | One frontier bond: frames with a prescribed isometry, the leak measurements, the bond action, and `_frontier_expand` (the bond expansion inside the closure). |
| `truncation.jl` | The final rank truncation (`truncate_sweep!`, `truncate_recursive!`: by the pivoted QR's exact row tails or the SVD) and the deterministic rank and frame helpers shared with `BUG/Randomised` (preselection, the kept-state union's QR form, the Test A tail, per-sector room, reorthonormalisation). |

The sweeps that call these, bond by bond, are in `../Sweeps/`.
