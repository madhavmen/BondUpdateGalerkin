# `src/BUG/Randomised/` — controlled bond expansion

The one bond expansion of the package: the DD-QR CBE (`DDQRExpansion`, the default `expansion` of
`cbe_bug_step!`). At each bond and side it draws random probes, projects them out of the current
frame (the discarded space, "DD"), streams them through the MPO, and keeps the new directions a
sector-by-sector QR finds. `DDQRExpansion(mode)` decides how many probes it draws and how many
directions it keeps. Wherever a mode ranks directions, `rank_selection` picks them: the default
`:auto` is the rank-revealing column-pivoted QR (`:rrqr`, abelian symmetries; the strongest pivoted
rows across sectors), and the SVD (`:svd`) under SU(2):

| `mode` | probes and kept rank | certificate |
|---|---|---|
| `:fixed` (default) | `fixed_width` columns (the oversampling, default 4), the `fixed_rank` strongest kept (the retention, default 2) | none |
| `:rank_adaptive` | the minimal rank from a pilot sketch of `rank_initial_width` columns (doubled on failure by a nested extension: the sketched columns are kept, only the new ones are drawn and streamed through the MPO), every candidate rank from one factorisation of it, confirmed on an independent holdout of `holdout_width` columns and a second fresh one | independent holdout |
| `:adaptive` | incremental sketches grown until an independent holdout of `holdout_width` columns passes; a block over the work ceiling keeps its first sectors in storage order | independent holdout |

The defaults (`:fixed`, 4 columns, 2 kept, `krylov_fixed_depth = 2`) are the fastest setting at
matched error measured on the XX chain (December 2026). Sketch width, retention and Krylov depth
are tuning parameters per problem; `mode = :rank_adaptive, krylov_fixed_depth = 0` is the
holdout-certified selection the benchmarks of 2026-11-28 to 2026-12-24 ran. `krylov_mode` picks
the local Krylov recurrence and `krylov_fixed_depth` caps its depth (`Core/RankAdaptation/README.md`).

### Choosing W (`fixed_width`), R (`fixed_rank`) and K (`krylov_fixed_depth`) per problem

A chain cut at `K` vectors leaves a global frame error of order `h^K`, whatever the BUG order.
`K` therefore suits a problem when its chains mostly stop on their tolerance before `K`; the
`bond_log` shows the cut chains (`workcap`, `:krylov` in `unmet`). W and R matter when the
frames must grow by more than R directions per bond and step.

| problem | W, R, K | why | evidence |
|---|---|---|---|
| XX / XXZ chains (MPS, U(1), h ≤ 0.2) | 4, 2, 2 (the defaults) | fastest at matched error; BUG p keeps its rate p + 1, and K = 0 gives the same errors | paper-v12 pxews 18926363; paper-v14 pxorder14; paper-v15 pxk0 18968894 |
| periodic 2D heat (QTT, h Λ = 5 to 200) | 4, 2, 0 | stiff: at K = 2 the cut binds on 10 to 18 bonds per step and every BUG order converges at rate 2 (K = 4: rate 4.5 to 4.9); K = 0 restores the certified selection's errors. A wider sketch helps only 1.5 to 3x at K = 2, and the rank never grows past the initial one | paper-v15 pdheat15 18961930 |
| Gross-Pitaevskii, Heston | not measured with these settings | their Laplacian makes them stiff like heat, so K = 0 is the cautious choice until measured | none |

The paper drivers record the setting they run in `paper/common/bug_options.jl` (`PROBLEM_VARIANTS`).

## Call path

```
Core/Sweeps/half_sweeps.jl ── expand_frame(::DDQRExpansion, ...)        (cbe.jl)
                                └─ dd_cbe_expand                          (dd_cbe_expand.jl)
                                     ├─ _dd_controller (default)          (dd_cbe_controller.jl)
                                     │    └─ _dd_probe, _dd_select        (dd_cbe.jl)
                                     └─ _certified_range (exact = true,    (range_finder.jl)
                                        or no allocation)
```

## Files (in include order)

| file | contents |
|---|---|
| `sketch.jl` | `sector_graded_sketch` (Gaussian probes allotted per charge sector), the range-finder pass `_range_find`, the residual test Test B (`_sample_residual`), the sector boosts after a failed holdout (`_target_sectors!`), and `_record_sample!`. |
| `range_finder.jl` | `_certified_range`, the numerical-rank search used by `exact = true` (the deterministic reference) and when the step gives no allocation; the expansion record `CBEExpansion`. |
| `cbe.jl` | The sketch closures (a built `H Theta`, or the probe folded into the MPO contraction), the column helpers (`_alloc_columns`, `_boost!`, `_randomize_like`, `_trim_total`), and the `DDQRExpansion` strategy with its `BasisExpansion` methods. |
| `dd_cbe.jl` | The kernels: `TwoSiteSketchOp` and `apply_two_site_sketch!` (the probe streamed through the MPO, never forming the two-site action), `RootOp`, `_dd_probe` (probes in the discarded space), `_thin_qr` and `_dd_select` (the sectorwise QR, both on `_pivoted_qr_basis`: `_sector_qr` factorises, `_qr_columns` cuts), and the ranked selection `_ranked_bases` (the strongest directions for any rank, SVD with `rank_selection = :svd`). |
| `dd_cbe_controller.jl` | `_dd_controller`: grows the probe width until an independent 4-column holdout passes, escalating to twice that and boosting under-sampled sectors. |
| `dd_cbe_expand.jl` | `dd_cbe_expand`, one side of one bond, and `_resolve_parallel`. |

`Core/` never names these functions: it calls the four `BasisExpansion` functions of
`Core/RankAdaptation/basis_expansion.jl`.
