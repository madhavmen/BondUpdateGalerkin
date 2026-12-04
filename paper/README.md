# Paper: numerical validation and figures

Drivers, raw data, analysis and figures for the BUG manuscript, following
[`../BUG_benchmark_and_figure_plan.md`](../BUG_benchmark_and_figure_plan.md) (section numbers below
refer to it). Every figure is regenerated from the raw tables in `data/` by the scripts in
`analysis/`; no figure contains illustrative values.

## 12-03 rerun (paper-v2): what is compared, on which code

USER 12-03: every figure is rerun. **Timed comparisons are BUG1/2 against two-site TDVP** (the same
integration order; for the GP, which has no BUG1, BUG2 against the order-2 TDVP2 midpoint); **BUG3/4
only show the order scaling** (accuracy jobs, error-vs-h panels; never in a speedup, crossover,
work-precision or grid-scaling panel: `analysis/work_precision.py` `TIMED_BUG_ORDERS`,
`paper_tables.in_timed_comparison`). Krylov recurrence per problem: XX Lanczos, heat Arnoldi, GP Arnoldi.
Code: `4afeebf` (latest committed perf/higher-order) + the `_projection_miss` retag (uncommitted, with
`test_step_gauge_centre.jl`) + this folder, staged as `$SCRATCH/bondupdategalerkin/2026-11-30-paper-v2/
src_4afeebf`, gated by `slurm/p3_stage_4afeebf.sbatch` (both precompiles, full suite with no failure,
driver smokes asserting the recorded recurrence) and submitted by `slurm/p3_setup_and_submit.sh`
(jobs 18418271-98). New job: `slurm/gp_order_scaling.sbatch` (soliton BUG3/4 + CF4 + Yoshida, vortex
2^7 BUG3/4). HEAT timed runs (USER 12-03): BUG at h = 0.5 / 0.25 / 0.2 / 0.1 only, TDVP2 at the same h
and down to 2e-4 (matched error where it is unstable at large h), BUG tolerances fixed in h like TDVP2's
(`PH_TOL_SCALING=fixed`; the order tests keep order-scaled tolerances), default chain candidates; the
crossover scan covers nu = 1e-4 ... 10 at N = 64 ... 512 (jobs 18419199-205). GP runs as submitted.
The findings below are from the paper-v1 runs (`4bf9405`, BUG1-4 all timed, heat on
Lanczos) and are superseded as the v2 data arrive.

## The BUG configuration

Every BUG run uses the engine defaults of `cbe_bug_step!` (commit `3af2bd1` onwards) and passes
only tolerances and `maxdim`:

| setting | default used | recorded in `runs.csv` as |
|---|---|---|
| bond expansion (CBE) | randomised SVD of the double-discarded complement, ranked by the sectorwise rank-revealing QR, smallest rank accepted by an independent holdout (`DDQRExpansion(mode = :rank_adaptive)`, pilot 4, holdout 4) | `expansion_mode`, `sketch_width` |
| local Krylov stage | residual-weighted adaptive chain (each direction weighted by its residual integral over the step, one stop rule for both recurrences), directions ranked by step weight and kept to `tol_basis` (`krylov_rank_tol = nothing`). Recurrence set per problem (USER 12-03): XX / XXZ Lanczos, heat Arnoldi, damped GP Arnoldi (`*_KRYLOV_MODE`) | `krylov_rank_tol = tol_basis`; recurrence = `krylov=` in `expansion_mode` |
| factorisation | sectorwise (rank-revealing) QR for every split and rank decision (`factorization = :auto`) | — |
| order-p closure | one enriching sweep per frontier, unchecked (`closure_checks = false`) | `closure_checks` |
| work ceiling | per bond `min(ceil(f d D_b), d maxdim)`, `f = 1.2 max(1, p - 1)` | `workcap` |
| root | Saad-converged exponential (`root_method = :exp`); QTT GP: the order's implicit RK root | `root_method` |

Ablation arms deviate through named variants (`common/bug_options.jl`), labelled in `expansion_mode`:
the §3.3 factorial arms A `fixed_both`, B `fixed_krylov`, C `fixed_cbe_sequential`, D `sequential`,
E `default`; the controls `exact_dd` (complete DD probe) and `rank_tail` (the former single-sketch
default); `krylov_depthK` (fixed Krylov depth K), `checked` (validated closure), `relaxed_cap` (one
`maxdim` ceiling for every bond, §4.1), `trajectory`. The plan's §2.1/§3.1 text predates the default
change (it calls `:rank_tail` the default); the tables record what actually ran.

## Layout

| path | contents |
|---|---|
| `common/records.jl` | the §8 run schema (`runs.csv`), CSV tables keyed by `run_id`, provenance, failure capture |
| `common/bug_options.jl` | the BUG configuration above, ablation variants, their run-table record |
| `qmb/references.jl` | XX/XXZ references: Jordan-Wigner, Slater-determinant state, sector ED, converged TDVP2 (XXZ above the ED limit, with its error estimate) |
| `qmb/validate_references.jl` | P0 gate: references against the dense 2^L propagator |
| `qmb/xx_dynamics.jl` | Figs. 1c, 2, 3: BUG p = 1-4 (+ variants), TDVP2; errors, drifts, ranks, memory, work counters, timings |
| `qmb/cbe_stopping.jl` | Fig. 1a: every CBE mode on real bonds against the EXACT DD response and its SVD curve |
| `qmb/krylov_stopping.jl` | Fig. 1b: residual-weighted Krylov stop against the actual local error (XX, heat, damped GP) |
| `qmb/closure_validation.jl` | §4.2: delta_j, the integrated defect, ideal-root and one-step errors in the final frames (dense embedding) |
| `qtts/heat_problem.jl`, `qtts/heat2d.jl` | Figs. 4-5 QTT side: BUG p = 1-4 (+ variants), TDVP2 on the periodic 2D heat equation, exact Fourier reference |
| `qtts/heat_amplification.jl` | Fig. 4b / §5.2: TDVP2 backward-stage operator and vector amplification, perturbation test |
| `qtts/gpe_soliton.jl` | Fig. 6: conservative bright soliton, every QTT and classical method; `profiles.csv` for Fig. 6a |
| `qtts/vortex_shedding.jl` | Fig. 7: moving-paddle shedding, shared relaxed start, RK4 reference, energy-balance ledgers, vortex census, maps |
| `qtts/gpe_diagnostics.jl`, `qtts/gpe_methods.jl`, `qtts/qtt_runner.jl` | GP energy terms / balance ledger / vortex census; the method registry; the QTT arm runner |
| `classical/heat_classical.jl`, `classical/gpe_classical.jl` | full-grid baselines (below) |
| `slurm/` | every job script as submitted, compliance gates in each header |
| `data/fig2/`, `data/fig4/`, ... | raw tables copied from the cluster, one directory per campaign; `data/validation/` (P0), `data/smoke/` (driver smokes), `data/jobs/` (job `.out`, `jobs.txt`, `commit.txt`) |
| `analysis/` | `paper_tables.py` (readers, slopes, Pareto fronts, W(eps), h_max, S_p, R_p), `style.py` (one visual system), `repair_headers.py`, one script per figure, `work_precision.py` (timed figures) |
| `figures/fig1_enrichment_validation/` ... `figures/fig7_gp_vortex_shedding/` | one folder per paper figure (`.pdf` + `.png`), each with `supplement/`; Fig. 7's small-grid validation in `validation_small_grids/`. `figures/README.md` is the index: every planned panel, its file, the job behind it, done / pending |
| `tables/` | the numbers behind every figure: fitted slopes, observed orders, speedups, crossover intervals, failure rates |

### Regenerating

```
cd paper/analysis
python repair_headers.py ../data                 # once per pulled data set written before 12-01
python make_all.py                               # EVERY figure whose data is present + figures/README.md
# or one at a time:
python fig2a_xx_order.py                         # Fig. 2a + supplement ablation
python fig4a_heat_order.py                       # Fig. 4a + supplement (all grids)
python fig1ab_stopping.py ../data/fig1ab         # Fig. 1a, 1b, closure tables + Fig. 2 supplement closure residuals
python fig4b_amplification.py ../data/fig4/amplification
python fig6_soliton.py ../data/fig6
python fig7_vortex.py ../data/fig7/validation 3.0    # order-fit time before the paddle stop (box 16: 3.6)
python fig7_vortex.py ../data/fig7/production 14.0   # box 64: paddle stop 14.2
python work_precision.py xx   ../data/timing/fig2wp     # Figs. 2b, 2c, 3
python work_precision.py heat ../data/timing/fig45      # Figs. 4c, 4d, 5a
python work_precision.py grid ../data/timing/fig5grid 1e-6
python work_precision.py ablation ../data/timing/fig1c  # Fig. 1c
```

`PAPER_OUTPUT=<dir>` redirects `figures/` and `tables/` (used for smoke tests).

## Raw-data conventions

`runs.csv` holds one row per configuration with the §8 columns (`common/records.jl:RUN_FIELDS`). An
empty cell means "not measured" (or "not applicable": `tolerance_met` is empty for methods without a
step budget), never zero. A failed run is a row with `completed = false` and a `failure_reason`; a
completed run whose step ledger reported an unmet budget on any step has `tolerance_met = false`.
Figures draw such points hollow and the speedup tables are written twice (`strict`: budget met;
`completed`). `peak_memory_bytes` is the largest working set of the step (16 bytes per coefficient)
for XX and the measured solver memory for classical solvers; QTT drivers record
`max_stored_coefficients` (the state) and the grid-scaling figure labels the two kinds separately.

**Header repair.** Up to 12-01 `CsvTable` wrote NO header line (its header logic sat in an outer
constructor shadowed by the default `CsvTable(::String, ::Vector{Symbol})`; fixed in the inner
constructor). The rows are complete and in the declared order; `analysis/repair_headers.py` restores
the header from the writing driver's field list and refuses any file whose width differs (one
documented exception: p0b/p0c soliton snapshots predate the two appended density columns).

## Baselines

- Quantum: `tdvp2_step!` (symmetric two-site TDVP, its own per-cut truncation and Lanczos tolerance).
- Heat, QTT: `qtt_tdvp2_step!` (records every backward substep's amplification).
- Heat, full grid (`classical/heat_classical.jl`): exact FFT, CN by FFT / sparse LU / Jacobi-CG /
  dense LU, backward Euler, Radau IIA (3 stages, order 5) by partial fractions of its stability function.
- Nonlinear GPE: lagged-density TDVP2, the temporally consistent TDVP2 (exponential midpoint; CF3/CF4
  commutator-free Magnus), split-dissipation TDVP; full-grid Strang and Yoshida split step (FD symbol,
  exact pointwise nonlinear substep), trapezoidal CN with Newton on the doubled real system by sparse
  LU, dense LU or GMRES (`classical/gpe_classical.jl`).

## Findings so far

- **XX order (`pf2order` 18365324, N = 12 / 16, tiers A / B, Fig. 2a).** Default BUG p = 1/2/3/4: fitted
  fixed-T GLOBAL order 2.00 / 3.00 / 4.00 / 4.97-5.00 at both N and tiers; TDVP2 2.00
  (`tables/fig2a_fitted_slopes.csv`). The plan (§4.2) expects order p. **Ablation `pf2abl` 18365727
  (N = 12):** default, sequential Krylov, fixed Krylov depth 1 and 2, and checked closure all give the
  same p + 1 to three digits, so the extra order is NOT supplied by the residual Krylov stage; the
  §4.2 closure validation (`pf1ab` tasks 4-7, rank-limited frames) is to locate it. 2.5 % of steps
  (median per run) end with the CBE holdout unmet at the per-bond work ceiling (`budget_unmet`:
  `sample`, `work_limited`); those runs are drawn hollow.
- **Heat order (`pf4order` 18365279, `pf4ordc` 18365678, Fig. 4a).** N = 32: full rank, every method
  exact (an exactness check). N >= 64: the stiff pre-asymptotic regime (Lambda h = 20 ... 1e4): BUG
  errors fall faster than h^p and floor at 1e-12; TDVP2 diverges for Lambda h >~ 100 and reaches 1e-9
  only at small h; CN shows its A- but not L-stable damping (order 3-4 apparent slopes, 0.7 error at
  Lambda h = 800); BE 1.0, Radau IIA 5.0. Fitted slopes over mixed regimes are in
  `tables/fig4a_fitted_slopes.csv` and are NOT order claims. **Budget in the stiff regime:** QTT BUG
  steps report `converged = false` when the exponential root's Krylov error estimate exceeds the
  order-scaled stage tolerance (`root_error <= tol_step.stage`, `src/QTTS/Tooling/nonlinear_step.jl`).
  At N = 128, nu = 0.1 this happens on EVERY step for h >= 2^-5 (estimate up to 6e-5 at h = 0.25,
  Krylov dimension ~300) and on some steps at 2^-6, so no BUG run there is a strict success; at
  N = 256, nu = 0.01 only h >= 2^-4. The strict matched-error tables therefore exclude BUG from the
  stiffest points while TDVP2 (no budget) is never excluded: both `strict` and `completed` tables
  are written, and the crossover must be read from both. N = 256 / 512 (`pf4ordc`) show the same
  stiff picture: BUG apparent slopes 3-8, BE 1.0, Radau IIA 5.0, CN ~3, TDVP2 failing at the large
  steps (2-5 failed per case). N = 512, nu = 0.1 (task 3) is still running (QTT rows partial, no
  classical rows yet).
- **Supplement scans (`pf3acc` 18368259, tasks 0-6 and 8; `tables/fig3_*`).** Rank ceiling and
  tolerance scans in `figures/supplement/fig3_ceiling_and_tolerance_scans`. Work cap (N = 64, T = 5):
  the default per-bond ceiling (working rank 104-324) and `relaxed_cap` (512 on every bond) give the
  same error to 4-10 digits at equal wall, so the default ceiling never binds the accuracy here.
  Symmetry (N = 12): U(1) and no symmetry give identical errors, and no symmetry stores 3.2-3.7x
  more coefficients but runs 0.56-0.80x the U(1) wall at this size (block bookkeeping dominates at
  N = 12; a storage, not a speed, result). Seeds 1-5: BUG2 spread 1.00x, BUG4 2.3x (errors at the
  tolerance level, default and `rank_tail` alike). **XXZ (§4.4)**, Delta = 0.5 / 1 / 2, N = 12,
  sector ED, tiers A / B: BUG p = 1-4 fitted global order 2.00 / 3.00 / 4.00 / 4.96-5.00, TDVP2
  2.00, i.e. the same p + 1 as XX at every Delta. N = 32 against the converged TDVP2 reference
  (dt 0.005, chi 512, error estimate 9.6e-7): BUG1 2.02, TDVP2 1.99; BUG3/4 reach a 1.1e-7 floor
  (below the conservative reference estimate) and BUG2 has two resolved points (pairwise ~2.9), so
  the N = 32 test resolves p = 1 only. N = 16 (task 7) OOM'd at 3G on the dense sector ED and is
  rerunning at 8G (18370034).
- **CBE stop (Fig. 1a, `pf1ab` 18392819 tasks 0-2, L = 16; `tables/fig1a_cbe_variants_*.csv`).** First
  run (18368244) was uninformative: the sample states came from a near-exact evolution (tol_trunc
  1e-13), so the DD response (what H generates outside the kept space, set by the smallest kept
  Schmidt values) was ~1e-12 at every bond and rank 0 met every tolerance. The samples are now
  compressed like a run's frame (`PB_SAMPLE_TRUNC = 1e-6`; DD norms 4e-6 ... 2e-5). Over all bonds
  and 5 seeds: the default `rank_adaptive` (holdout) fails its tolerance in 0-4.4 % of tests with mean
  over-selection <= 0.3 rank; the former default `rank_tail` fails up to 18 % (width 8) / 48 % (width
  4) at tight tolerance on the Neel state (it under-selects there, over-selection down to -3.7), and
  `adaptive_qr` never fails but over-selects 1.4-5.4 ranks. The in-sample tail rule therefore
  underestimates missing directions on entangled states; the independent holdout does not.
- **Krylov stop (Fig. 1b).** The score bounds only the response OUTSIDE the frame; the first run
  plotted it against the TOTAL local error, which on the rank-limited XX frame is orders larger (the
  in-frame part is the Galerkin root's). The driver now also records `actual_outside_error`, plotted
  against the score (rerun 18392819_3).
- **Amplification (Fig. 4b, N = 256).** TDVP2's backward stages: the operator amplification follows
  exp(h lambda_max / 2) just below the envelope exp(Lambda h / 2) (10^57 at Lambda h = 500 against the
  envelope's 10^108), the observed vector amplification is lower again (10^43), and the BUG root's
  forward bound is 1. N = 64 / 128 died on a numerical overflow of the diagnostic sweep (fixed by
  rescaling, exact for the linear flow) and are rerunning (18392610).
- **Vortex validation (Fig. 7, 2^5 / 2^6, `pf7val` 18373460).** Orders fitted at t = 3, before the
  paddle stop (3.6 for box 16; plan §6.3), over 2^5 / 2^6 and gamma = 0.1 / 1 (`tables/fig7_fitted_slopes.csv`):
  BUG2 1.94-2.02, BUG3 2.82-2.90, BUG4 4.82-4.93, TDVP2 midpoint 1.98-2.00, CN Newton 1.94-2.02, Strang
  split step 1.99-2.00, lagged TDVP2 1.02-1.07, split-dissipation TDVP 0.99-1.04, frozen-density BUG2
  1.03-1.24 (the first-order consistency defect of freezing the density). A fit at T = 6 (after the
  stop) had given BUG4 2.02: switching events plus the tolerance floor, not an order.
  On these small grids the full-grid classical methods are 10-10^4 x faster (split step 0.03-0.4 s);
  the crossover is the 2^7 / 2^8 timing (`pf7`). 2^6, gamma = 0 (task 1) still running.
- **XX work-precision (Fig. 2b, `pf2wp` tasks 0-2, timed on th-cl-hua; `tables/fig2_speedups_completed.csv`).**
  Matched-error speedup S = W_TDVP2 / W_BUG,p at error 1e-3 / 1e-4 / 1e-5: N = 32: BUG2 1.3 / 3.3 / 3.6,
  BUG3 1.2 / 4.6 / 4.8, BUG4 1.0 / 3.9 / 7.1; N = 64: BUG4 1.0 / 3.3 / 6.3; N = 128: BUG2 1.3 / 2.8 / 2.8,
  BUG3 1.0 / 3.5 / 4.1, BUG4 0.8 / 2.9 / 5.7; BUG1 0.6-0.8 (slower than TDVP2). Higher order pays at
  tight error; at 1e-3 BUG and TDVP2 are level. Fronts are over completed runs: nearly every BUG run
  has a step whose holdout went unmet at the work ceiling (hollow markers), so the strict tables
  hold almost no BUG points and are not the comparison to quote.
- **Ablation (Fig. 1c, `pf1c`, `tables/fig1c_ablation_matched_cost.csv`): the default is NOT the cheapest
  arm.** Matched-error cost relative to the default E (ranked RSVD + ranked residual Krylov), completed
  runs, same process and node per task: stiff heat (2^7, nu 0.1) BUG4: fixed-depth Krylov arms A / B / C /
  D 0.33-0.46 (2-3x cheaper at equal accuracy), exact DD 0.97, rank_tail 0.95-1.0; heat BUG2: A / B 0.44-0.46
  at 1e-3, but C / D (sequential) stall at a 6 % error. XX N = 32: rank_tail (the former default) 0.81-0.88,
  exact DD 0.79-0.93, the Krylov arms 0.87-1.13. The default's adaptive residual Krylov depth costs ~3x
  on the stiff heat step without buying accuracy there; on XX its RSVD+holdout costs 12-19 % over rank_tail.
  The default arm never reports "tolerance met" (its independent holdout flags a budget-unmet step in
  every run), so the strict comparison is empty for it.
- **Heat crossover (Fig. 4c/d, `pf45`, `tables/fig4_speedups_completed.csv`, `fig4_crossover.csv`): TDVP2
  is faster at matched error 1e-4 everywhere except the stiffest case.** S_p = W_TDVP2 / W_BUG_p (completed
  runs): BUG2-4 0.24-0.88 for nu <= 0.1 at N = 64 / 128 / 256; BUG1 ~1.1-1.4 at N = 256. At nu = 1, N = 128,
  BUG3 / BUG4 are 2.2x faster (crossing between nu = 0.1 and 1); at N = 64, nu = 1 BUG3 is level (1.0).
  N = 256, nu = 1 (12-03): only BUG4 reaches 1e-4 (h = 0.0156, 1293 s); TDVP2 needs h = 2.4e-4 (1118 s), so
  S_4 = 0.86: BUG takes 64x larger steps but each costs ~74x more (the adaptive Krylov depth on the stiff
  step; Fig. 1c measured fixed-depth Krylov 2-3x cheaper there). TDVP2's admissible step collapses to 4e-3 at nu = 1 (N = 64) while
  BUG keeps the largest step run (0.5): the stability gap is there, but at nu <= 0.1 TDVP2's cheaper steps win.
- **Grid scaling (Fig. 5b/c, v2 rerun `pf5grid` 18419202-05, 4afeebf + missfix; `tables/fig5_grid_scaling.csv`),
  error <= 1e-6, grid stopped at N = 256 (USER 12-04; N = 512 drawn hollow as a caveat).** BUG1/2 run at
  h = 0.1-0.5 only (USER 12-03). Finding: **polynomial-Krylov BUG needs a stiff root solver beyond
  Lambda*h ~ 35** (Lambda = 8 nu / dx^2). The root's Arnoldi exponential converges on every step only up to
  Lambda*h = 33 (N = 128, h = 0.1: err 2.5e-6); at N = 64, h = 0.5 (Lambda*h = 41) half the steps are
  unconverged, at N = 128, h >= 0.2 and at every h for N >= 256 none converge (steps.csv `converged`), and the
  error grows to 3e-3 (N = 256), 5e-2 (N = 512), ~0.24 (N >= 1024, rank pinned at the 128 cap at N = 8192 with
  8k-55k Krylov iterations per step). So BUG reaches 1e-6 only at N = 32 / 64 (wall 0.23 / 0.82 s BUG1,
  0.25 / 1.04 s BUG2). TDVP2 reaches it to N = 512 through its small-h ladder (0.16 / 0.56 / 3.3 / 32 / 233 s)
  but diverges / goes non-finite once Lambda*h >~ 100-500 (no stable step on its ladder at N = 8192). Full-grid
  Radau 0.002-1.8 s, exact FFT <= 0.012 s; QTT state storage 0.7 MB at 2^18 vs Radau's 1 GB. The N = 1024-8192
  runs exist on the cluster (paper-v2/timing/fig5grid) and are not drawn. v1 data (h down to 0.0125, BUG4)
  moved to `data_v1/timing/fig5grid`.
- **Soliton (Fig. 6, `pf6` Nx = 256, `tables/fig6_fitted_slopes.csv`).** Slopes: BUG3 2.90, BUG4 4.62,
  TDVP2 midpoint 2.04, CF4 3.34, split step 1.99 / 3.91, CN Newton 1.86; BUG2 only 1.41 with error ~10x
  TDVP2 midpoint, its rank 20 against the full rank 32 of the others. CAUSE (12-03, Nx = 256 / 512 / 1024):
  the BUG2 per-bond working ceiling 1.2 x D_retained. Retained rank is 16 for every order; BUG2's frame is
  capped at 20 (Nx = 256) while BUG3 / 4 (2.4x / 3.6x) get the full 32. Where BUG2's frame is NOT capped
  (Nx = 512, frame 32 = full) its error equals CN Newton's to 3 digits (same trapezoid root) at order 2;
  at Nx = 1024 (frame 39, retained 32) it is 9-19x CN's at h >= 0.05 and matches it at small h. On XX the
  cap is inert (`pf3acc` task 1, `tables/fig3_work_cap_default_vs_relaxed.csv`: identical errors and walls
  with `relaxed_cap`). The cap is a default (`default_bond_ceiling_factor`), not changed here. Frozen
  density BUG2 and lagged TDVP2 0.68 (inconsistent, as designed). At Nx = 256 the QTT is full rank (32), so
  split step (0.01-0.4 s) is unbeatable there; Nx = 512-2048 still running.
- **Engine regression from the default change (open, not fixed).** With the 3af2bd1 defaults, two
  MPDO tests fail (the higher-order campaign's `hov12dattr` attributes them to 3af2bd1 alone):
  `test_krylov_cbe.jl:226` (driven-dissipative XX MPDO trace error 1e-4 > 1e-5) and
  `test_liouville.jl:123` (OS-U3: trace 0.951, Hermiticity 1.5e-3, min eigenvalue -0.017 after four
  steps of 0.1). The ranked Krylov stage scores directions with the unit propagation weight, which
  bounds a unitary or normal dissipative step but not a non-normal Lindbladian (whose Hilbert-Schmidt
  norm can grow). Every generator in this paper (XX/XXZ, heat, damped GP) is normal, and every run is
  graded against an independent reference.
- **Soliton (`pp0b`, `pp1smoke`).** BUG2-4, consistent TDVP2 (midpoint 2nd, CF4 4th), lagged TDVP2 (1st)
  as designed; classical split step (Strang 2, Yoshida ~3.9), CN Newton (sparse / dense / GMRES equal).
- **Shedding smoke (`pp1smoke`, 2^5).** BUG2 and CN Newton-GMRES agree to 7 digits: BUG2's GP root is the
  trapezoid (CN) and the 32^2 frames are full rank, an independent cross-check. The integrated balance
  defect of the methods at h = 0.1 (0.05-0.47) is their own non-conservation: the reference's
  quadrature defect is 1.5e-3 (coarse) / 3.7e-4 (fine).
- **Defects found and fixed 12-01.** (1) Engine: `_projection_miss` (every BUG step's projection check)
  chained one-leg splits without renaming the new leg; from a state gauged to a centre > 1 two legs
  became the same index (`qrR`) and the step threw (`pp1smoke` amplification). Retagged per site
  (numerically neutral); regression test `test/BUG/TimeEvolution/test_step_gauge_centre.jl`.
  (2) The CSV header defect above. (3) `cbe_stopping.jl` missing `TLArray` import. (4) The §4.2 closure at
  L = 6 had full-rank frames (every delta_j = 1e-16): production uses L = 10 / 12 and a tol_basis ladder.

## Jobs and figure status

| figure | plan | driver(s) | jobs (accuracy / timing) | status |
|---|---|---|---|---|
| 1 | §3 CBE / Krylov stop, ablation, §4.2 closure | cbe_stopping, krylov_stopping, closure_validation, xx_dynamics + heat2d variants | `pf1ab` 18368244 (closure), 18392819 (stops, rerun) / `pf1c` 18368247 | (a), (b), (c) plotted; closure residuals in the Fig. 2 supplement |
| 2 | §4 XX order, work-precision, cost vs order | xx_dynamics | `pf2order` 18365324, `pf2abl` 18365727 / `pf2wp` 18373461 | (a) plotted; (b, c) plotted for N = 32 / 64 / 128, T = 10 and XXZ timing tasks done |
| 3 | §4 ranks, rank-precision, N scaling, §4.1 / §4.4 scans | xx_dynamics | `pf3acc` 18368259, 18370034 (task 7, 8G), 18394449 (task 9, XXZ N = 64) / `pf2wp` | scans + XXZ N = 12 / 16 / 32 / 64 done and plotted (supplement); main panels from `pf2wp` |
| 4 | §5 heat order, amplification, h_max, crossover | heat2d, heat_amplification, heat_classical | `pf4order`, `pf4ordc`, `pf4amp` 18368245 + 18392610 (N 64/128 rerun) / `pf45` 18373462 | (a) plotted (all grids); (b) N = 64 / 128 / 256 plotted; (c, d) plotted per grid, all tasks done |
| 5 | §5 classical work-precision, grid scaling, memory | heat2d, heat_classical | — / `pf45`, `pf5grid` 18373463 (N <= 512, done), 18373464 (N 1024 running / 2048 queued, 32G), 18394450 (N 4096, 32G), 18394451 (N 8192, 64G) | (a) and (b, c) to N = 1024 plotted; N = 2048 / 4096 / 8192 running |
| 6 | §6.2 soliton | gpe_soliton, gpe_classical | `pp0b`, `pp0c`, `pp1fix2` 18368345 / `pf6` 18368347 | Nx = 256 / 512 / 1024 plotted (main panels at 512); Nx = 2048 running |
| 7 | §6.3-6.6 vortex shedding | vortex_shedding, gpe_classical | `pf7val` 18373460 / `pf7` 18376021 (tasks 0, 9) + 18417621-23 (2^7, 2^8; replaced 18376022), 18403749 + 18403750 (2^9, 48G; 18394452 OOM at 8G in the relaxation), 18394453 + 18394455 (2^10, 96G) | validation 2^5 / 2^6 done and plotted; 2^7 gamma 0 + 2^9 gamma 0 running; 2^8 (18376021_9 OOM at 4G) resubmitted 12G as 18417622 (9-11) + 18417623 (12, 16G), 2^7 tasks 1-8 18417621 (6G), 2^10 at 96G (QOS cap 100G) |

**Code provenance (the `commit` column of every table).** Jobs that STARTED before 12-01 16:00 ran
the tree `20d333e+paper-wip+missfix` (`pf2order`, `pf2abl`, `pf4order`, `pf4ordc`, `pf3acc`,
smokes). Every later job runs `4bf9405+paper-wip+missfix` (`src_4bf9405`, staged and suite-gated by
`pp2stage` 18373459): the same defaults plus the higher-order campaign's second Krylov pass (typed
Telum block sum, Hermitian Krylov-weight shift; stiff heat BUG2 step 1.5-1.7x faster, errors equal
to the tolerance level, e.g. 1.96e-9 -> 1.86e-9). ALL timing figures come from 4bf9405 only.
`p2_switch_tree_and_rechain.sh` records the switch; the timing chain was cancelled and resubmitted
(observation interval not a multiple of the step: t2's XXZ task, t3, t4, fig7 validation).

Timing jobs run on ONE CPU model, one thread, warmed: the `th-cl-hua` nodes (27 identical Intel Xeon
E5-2680 v4 @ 2.40 GHz; USER 12-02, after the planned x86-64-v4 pool of 6 nodes was blocked by other
users' priority for days). They were written to run ONE task
at a time (`%1`, chained `afterany`); on 12-01 the USER chose to run them in parallel, so the timing
tasks run CONCURRENTLY (possibly sharing a node). Every task runs all its methods in one process
on one node, so the method ratios and speedups inside a task are same-node measurements; absolute
walls compared ACROSS tasks (e.g. wall vs N, Fig. 5b) can carry node-model and contention spread
(the node is in each job's banner, `data/jobs/`). `pf7` runs in two waves (tasks 0 and 9 build the
shared relaxed start first), so every Fig. 7 task starts from the same field. Staging: any `src/` change invalidates the shared compiled cache, and a cold
precompile peaks at 8.3 GB, so `slurm/p1_stage_precompile.sbatch` runs first (`pp1stage` 18368228).
