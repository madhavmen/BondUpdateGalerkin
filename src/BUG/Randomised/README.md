# `src/BUG/Randomised/` — controlled bond expansion

The one bond expansion of the package: the DD-QR CBE (`DDQRExpansion`, the default `expansion` of
`cbe_bug_step!`). At each bond and side it draws random probes, projects them out of the current
frame (the discarded space, "DD"), streams them through the MPO, and keeps the new directions a
sector-by-sector QR finds. `DDQRExpansion(mode)` decides how many probes it draws and how many
directions it keeps. Wherever a mode ranks directions, `rank_selection` picks them: the default
`:auto` is the rank-revealing column-pivoted QR (`:rrqr`, abelian symmetries; the strongest pivoted
rows across sectors), and the SVD (`:svd`, kept as a knob) under SU(2):

| `mode` | probes and kept rank | certificate |
|---|---|---|
| `:rank_tail` (default) | one sketch of `fixed_width = 8` columns; the rank is the smallest whose tail on that sketch fits `tail_factor` of the bond's sample share, read off one rank-revealing QR per sector (`:rrqr`) or found by bisecting over SVD ranks (`:svd`) | none (uncertified heuristic); the order-2 global Krylov closure checks the state |
| `:adaptive` | incremental sketches grown until an independent holdout passes (`holdout_width`, `batch_blocks`); a block over the work ceiling keeps its first sectors in storage order (`cap_selection = :storage`) or its strongest directions (`:ranked`) | independent holdout |
| `:rank_adaptive` | the minimal rank from a pilot sketch, every candidate rank from one factorisation of it, confirmed on an independent holdout | independent holdout |
| `:rank_fast` | as `:rank_adaptive` with a smaller pilot and holdout, at most 64 columns per draw | independent holdout |
| `:fixed` | `fixed_width` columns, the `fixed_rank` strongest kept | none (fixed baseline) |

The default is the most efficient setting measured on the U(1) XX chain (domain wall, L = 64, tol
1e-2 to 1e-4; `benchmarks/XXT5/results/dw_L64` and `dw_branch_claims`): it keeps 8-15x fewer
directions than `:fixed` from the same sketch, at the same error from tol 1e-3 down, and is the
fastest mode. At tol 1e-2 `:fixed` and `:adaptive` were up to 2x more accurate. Use `:rank_tail`
with `order >= 2`, where the global closure guards it. `krylov_mode` picks the local Krylov
recurrence (`Core/RankAdaptation/README.md`).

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
| `dd_cbe.jl` | The kernels: `TwoSiteSketchOp` and `apply_two_site_sketch!` (the probe streamed through the MPO, never forming the two-site action), `RootOp`, `_dd_probe` (probes in the discarded space), `_thin_qr` and `_dd_select` (the sectorwise QR, both on `_pivoted_qr_basis`: `_sector_qr` factorises, `_qr_columns` cuts), and the rank-revealing selections `_tail_ranks` / `_rrqr_tail_basis` (the tail rule) and `_ranked_bases` (the strongest directions for any rank, SVD with `rank_selection = :svd`). |
| `dd_cbe_controller.jl` | `_dd_controller`: grows the probe width until an independent 4-column holdout passes, escalating to twice that and boosting under-sampled sectors; `CAP_SELECTIONS`. |
| `dd_cbe_expand.jl` | `dd_cbe_expand`, one side of one bond, and `_resolve_parallel`. |
| `krylov_batch_cbe.jl` | `expand_frame_directions`: with `krylov_cbe` and `krylov_cbe_batch`, the CBE of all of a bond's local Krylov directions at once after the chain (one probe, the probe's half of the stream once, one rank-revealing QR on the stacked sketches). With `krylov_cbe_sketch = :mixed` each probe column sketches its own Gaussian combination of the directions (`_gaussian_columns`), so the bond closes the stream and projects once on `fixed_width` columns. |

`Core/` never names these functions: it calls the four `BasisExpansion` functions of
`Core/RankAdaptation/basis_expansion.jl`.
