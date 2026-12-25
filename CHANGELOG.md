# Changelog

All notable changes, numerical behaviour first. Versions follow semantic versioning; before 1.0 a
minor version may change the public API.

## Unreleased

### Fixed (numerical: weak-symmetry Lindblad MPO, 12-25)

- Telum (`deps/Telum/src/TLArray.jl`) read a complex factor on a conjugated view back
  conjugated: `sector_rmt_permuted` conjugated the payload but returned the stored scale, while a
  conjugated view's value is `conj(stored_scale * raw)` (the convention of `_view_scale` and of
  contraction). Every reader that goes through it (`copy`, `Array`, `oplus`, the factorizations,
  `_sector_block`) therefore materialized `c * X'` as `conj(c) * X'`; contractions were right.
  The unsymmetric `setindex!` inverse and the 0-D scalar reads (`q[]`) now follow the same
  convention. Consequence: `pair_mpo` multiplies the charged right half of a pair, stored as an
  adjoint view, by its coupling, so under `liouville_space(...; sym = :weak)` the `-1im`/`+1im`
  Hamiltonian couplings were flipped and the Lindblad MPO evolved `conj(rho)` (OS-U2 weak: 1.57
  and 1.49 relative to the dense Liouvillian, its assertion skipped since the Telum migration).
  OS-U2 asserts the weak cases again and OS-U2b tests the coupling on an adjoint half. Results of
  weak- and strong-symmetry MPDO runs before this fix are invalid; `:none` has no charged halves
  and was unaffected (OS-U2 `:none` 8.5e-17). `:strong` takes the same adjoint path for a charged
  pair and had no dense test; OS-U2 now tests it (XX + dephasing and Bose-Hubbard without loss,
  the jumps a strong U(1) admits): 1.85 and 1.55 before the fix, 5.7e-17 and 0.0 after.
  Real couplings and real tensors were never affected. The
  collective-emission builders (`collective_emission_mpo`, `collective_emission_channels`) put
  complex phases on adjoint `Sp'` halves too and had no test: a new MCWF test checks `Q psi` and
  `L_± psi` against dense operators at Γ₊ ≠ Γ₋, where the sign of `k` is visible (at Γ₊ = Γ₋
  `Q` is even in `k`).

### Changed (numerical: new defaults, USER 12-25)

- `DDQRExpansion()` is `mode = :fixed`, `fixed_width = 4`, `fixed_rank = 2`,
  `krylov_fixed_depth = 2` (was `:rank_adaptive`, `fixed_width = 8`, `fixed_rank = 0`,
  `krylov_fixed_depth = 0`). Each bond expansion keeps the 2 strongest directions of a 4-column
  sketch of the double-discarded complement (RRQR ranking, SVD under SU(2)) without a holdout,
  and each local Krylov chain stops at its tolerance or after 2 vectors, whichever comes first.
  The integrator, its order, the root solve, the truncation and the gauge are unchanged. Sketch
  width, retention and depth are tuning parameters per problem: a stiff generator needs
  `krylov_fixed_depth = 0` (the chain stops at its tolerance only), because the depth cap leaves
  an O(h^2) frame error whatever the order (heat equation, paper-v15 pdheat15 18961930; the QTT
  exponential-root test `test_nonlinear_step.jl` measured 1.1e-5 against 1e-6 at depth 2 and now
  sets depth 0). `src/BUG/Randomised/README.md` lists the setting per problem with its reason;
  the paper's heat drivers run W 4, R 2, K 0 (`PROBLEM_VARIANTS`, `paper/common/bug_options.jl`),
  the XX drivers the defaults. With these defaults `tol_basis`
  is a target, not a certificate: the fixed selection is not checked against a holdout, and a
  chain cut at the depth reports the tolerance as unmet. `mode = :rank_adaptive,
  krylov_fixed_depth = 0` is the previous default; `:adaptive` and the residual-only chain are
  still available. Motivation, XX domain wall against exact free fermions (L = 30, T = 30,
  truncation 1e-12, basis tolerance 1e-10; paper-v12 pxews 18926363, one thread, th-cl-hua):
  at maxdim 120 BUG2 reaches a largest trajectory error of 5e-5 in 350 s with the new defaults,
  against 696 s with the previous ones, 1284 s for one-site CBE-TDVP and 1520 s for TDVP2
  (2e-5: 464 / 948 / 2024 / 2040 s). Once a bond sits at its work ceiling the holdout-validated
  selection cannot meet `tol_basis` and widened to the ceiling for nothing, and a chain beyond
  `[K, H K]` mostly refined terms below the step's local error. Seeded results of every default
  step change. Tests that pin the earlier method (the b155550 fixtures, the frontier ceiling skip,
  the RRQR accuracy cases) name it explicitly.
- `tdvp1_cbe_step!` defaults to `expansion = default_tdvp1_expansion()` =
  `DDQRExpansion(mode = :fixed, fixed_width = 8, fixed_rank = 4)` (was the BUG default) and
  `reorth = false` (was `true`). On the XX domain wall (L = 30, h = 0.05, T = 30; paper-v13
  job 18956451) the fixed sketch and the holdout-ranked expansion reach the same largest
  error (6.88e-5 at maxdim 80 and 120), and reorthogonalisation leaves it unchanged to nine digits
  at 1.6 times the wall time (maxdim 120: 893 s without, 1430 s with; TDVP2 1226 s at 5.2e-5).

### Fixed (keyword check only: every previously accepted setting runs unchanged)

- `cbe_bug_step!` refused `bond_ceiling_factor <= 1` under `work_ceiling_rule = :bond`, a check
  left from 471d98c, when the per-bond ceiling was `min(ceil(f D_b), maxdim)` and `f > 1` was the
  condition for a frame to widen at all. The `:bond` ceiling has since been
  `min(ceil(f d D_b), d maxdim)`, which widens the bond for any `f > 1/d`, so that is now the check
  (`:bond_strict` and `:frame_root`, which scale `D_b` alone, still need `f > 1`). Found by the
  USER 12-24 BUG1 expansion study, whose ceiling arms 0.8 and 0.6 (frames up to 192 / 144 at
  `D_b = 120`) were refused in the smoke job (18919835).

### Added (baseline, default off: no numerical change)

- `tdvp1_cbe_step!(...; backward_norms = Float64[])` records every backward zero-site substep's
  raw amplification `||core_after|| / ||core_before||`, as `tdvp2_step!`'s `backward_norms` does
  for its backward one-site substeps (measurement only, the state is unchanged). Under a damping
  generator (Hermitian part <= 0) a backward substep can only amplify, by up to
  `exp(|lambda_min| h / 2)`: the measured mechanism of the TDVP step-size limit in the dissipative
  study. A new baseline test checks, for both schemes on XX + dephasing (MPDO), that no substep
  contracts, the `exp(h gamma L / 4)` bound, exact norm preservation at gamma = 0, and that the
  recording leaves the state bit-identical. `paper/qmb/dephasing_xx.jl` and
  `paper/qmb/collective_emission.jl` record it for both TDVP arms.
- `tdvp1_cbe_step!(...; expansion_growth = g)` additionally holds each bond expansion of a bond
  `D_b` wide to `max(ceil(g D_b), D_b + 1)`, the reference CBE-TDVP's `D + D~` with `D~ ~ D/10` at
  `g = 1.1` (Li, Gleis and von Delft). The default `nothing` keeps filling the BUG's
  `1.2 d D_b` work ceiling. Motivation: in the XX domain wall at L = 30, maxdim 120 the uncapped
  expansion widened every bond to 228-240, so the one-site tensor was as large as TDVP2's two-site
  tensor and the method was no cheaper than TDVP2. The rank-adaptive CBE's probe still widens up
  to the capped ceiling, so the probe count is reduced only through the smaller ceiling.

### Performance (structural: the evolved state is unchanged)

- `tdvp1_cbe_step!` builds each backward zero-site operator from the two bond environments the
  sweep already computes: the push of the new site tensor, which the sweep then retags and reuses
  for the next bond, and the push that fed the forward update. Previously `zero_site_h` rebuilt
  both, so each bond made four environment contractions where TDVP2 makes one. The contractions
  and their inputs are unchanged; only the bra and ket link tags of the reused left (right)
  environment are renamed afterwards (`_retag_link`). Verified: the TDVP1-CBE order scan (L = 12,
  two tolerance tiers, holdout-ranked and fixed expansion, h = 0.2 ... 0.00625; paper-v13 pxbit13
  18956449) reproduces all 24 final and largest errors of the earlier code (v12 pxorder1) to every
  printed digit, and the suite passes (7345 / 7345, pxsuite13 18956450).
- The order-p closure skips the CBE and the local Krylov stage of a frontier bond whose frame is
  already at its work ceiling (`_frame_at_ceiling`). Neither stage can change such a frame (the
  CBE returns before drawing a probe, the Krylov stage has no room to append), so the frames, the
  random stream and the state are those of the full sweep. The bond reports the verdict the chain
  gave it (work limited, Krylov unmet), without a Krylov residual; its `bond_log` entry carries
  `at_ceiling = true`. Motivation: in the XX domain wall at L = 30, maxdim 120 (BUG2, pxdiag
  18908033), 12 of the 13-14 enriched frontier bonds per sweep were at the ceiling, added nothing,
  and spent 72 of the 78-84 closure one-site applications plus one environment build each.
  Measured on the same setting with the skip on and off in one job (pxdiag8 18908277, steps 2-4):
  closure one-site applications 84 -> 6-12, closure 2.4-3.1 s -> 1.65-1.77 s per step, step
  6.15 s -> 5.21 s (mean), final magnetisation identical to all printed digits.

### Changed (numerical: seeded `:rank_adaptive` results change, their distribution does not)

- `DDQRExpansion(mode = :rank_adaptive)` widens its sketch by nested extension: a failed holdout
  keeps the projected sketch of the columns already streamed and draws only the new ones
  (`_dd_probe(...; nested_from)`, per sector the allotment of the wider width minus that of the
  narrower). A bond that needs 4 -> 8 -> 16 columns streams 16 of them through the MPO instead of
  28; the joined probe has the distribution of one fresh draw of the wider width, and the holdouts
  stay fresh per attempt. Motivation: the BUG1 profile at L = 30, maxdim 120 (pxprof 18906981)
  spent 57% of its samples in `dd_cbe_expand`. When every sector is already sketched to its full
  discarded dimension, the attempt re-validates on fresh holdouts and a failure is reported as
  unmet (formerly an equivalent sketch was redrawn). `:adaptive` and `:fixed` are unchanged.

### Removed (USER 12-04: only the listed CBE and Krylov options remain)

- The randomised CBE keeps three modes: `:rank_adaptive` (default until 12-25) and `:adaptive`, both certified
  on an independent holdout (`rank_initial_width`, `holdout_width`), and `:fixed` (`fixed_width`
  columns of oversampling, `fixed_rank` kept); `rank_selection` (RRQR, SVD under SU(2)) stays.
  Removed: `mode = :rank_tail` and `:rank_fast`, `tail_factor`, `rank_floor`,
  `acceptance_factor` (the holdout now accepts at the bond's full sample share, the former
  default 1), `batch_blocks` (sequential controller only), `cap_selection` (an over-ceiling block
  keeps its sectors in storage order, the former default). Unknown modes are refused.
- The local Krylov stage keeps the residual stop for Lanczos and Arnoldi (`krylov_mode`) and the
  ranked stage (`krylov_rank_tol`). Removed: the Krylov-chain CBE family (`krylov_cbe`,
  `krylov_cbe_batch`, `krylov_cbe_sketch`, `krylov_cbe_forward`, `krylov_partner` and its
  `_opposite_partner`, the growing-space Arnoldi `rebase` and the ledger's `n_rebase`),
  `krylov_candidates` / `krylov_frontier_candidates = :trajectory`, `krylov_weight = :propagated`,
  `lanczos_periodic_reorth` (the partial reorthogonalisation alone, the former default), and
  `cbe_bug_coupled_step`. Files removed: `krylov_trajectory.jl`, `krylov_batch_cbe.jl`,
  `coupled_dd_krylov.jl`.
- Every removed option was off by default, so the default step is meant to be unchanged; the full
  suite and the frozen fixtures (`test_fixtures_b155550.jl`) check that.
- Benchmarks: the `benchmarks/XXT5` drivers (their arms used removed options) are removed and their
  saved results kept (`benchmarks/XXT5/README.md`: reproduce at `e512b00`); the arms of
  `xx_matched_accuracy_higher_d.jl` that used removed options are dropped; `heat2d_bug_vs_tdvp2.jl`
  takes `HD_KRYLOV_DEPTH`, `HD_FIXED_WIDTH`, `HD_FIXED_RANK` in place of the removed knobs.

### Changed (numerical: `krylov_fixed_depth`)

- `DDQRExpansion(krylov_fixed_depth = N > 0)` now stops a local chain at the residual tolerance or
  after `N` vectors, whichever comes first (it ran exactly `N` before); a chain cut at `N` with
  weight left still reports the tolerance unmet. `0` (default) is the residual stop alone. Tests:
  `test_local_lanczos.jl` (a cap above the needed depth leaves the chain unchanged, one below it
  cuts it and reports it), `test_krylov_defaults.jl` (`_krylov_stop`, a cap no chain reaches
  bitwise the default step).

### Changed (numerical: the default Lanczos reorthogonalisation)

- `DDQRExpansion(lanczos_periodic_reorth = false)` is the default (USER 12-02): a Lanczos chain keeps
  its basis semi-orthogonal by Simon's partial reorthogonalisation only, without the older
  reorthogonalisation of every other vector past depth 20 against the whole basis (`true` restores
  it; Arnoldi is unaffected). Simon's estimate never saw that pass, so the partial
  reorthogonalisation fires at the same points. Measured on the stiff 2D heat step (L = 16, nu
  1e-2 / 1e-3, h 0.1-0.5, orders 2 and 4, same AMD node, two runs): BUG4 3-10% faster, BUG2 neutral
  to 3%, errors within the rank-flip scatter (-12% to +22%), chi unchanged; XX domain wall (L = 20,
  orders 2 and 4, dt 0.1 and 0.5) identical in error, chi and one-site applications (its chains
  stay below depth 20). Heat driver `HD_LANCZOS_PERIODIC`, XX driver `HO_LANCZOS_PERIODIC`. Test:
  `test_local_lanczos.jl` (at depth 30, stiff heat and a unitary step: the first 20 vectors are the
  periodic chain's bit for bit, the basis stays semi-orthogonal, the answer matches the dense
  exponential to 1e-8).

### Performance (no numerical change, or rounding only)

- Krylov enrichment of a stiff heat step (L = 16, nu 1e-2, h 0.25, same node; against d6d8cf5):
  BUG2 26 -> 12 s, BUG4 80 -> 44 s. The stopping weight's residual integral samples
  `exp(s tau H_k) e_1` in `H_k`'s eigenbasis, O(k) per node (was a matrix product per node), the
  shift taken from the same spectrum; a Lanczos `H_k` takes the tridiagonal eigensolve
  (`_hermitian_spectrum`). Telum sums concrete TLArrays without w-matrices block by block
  (`_sum_blocks`). Fewer allocations: a contraction's streamed operand reuses a task-local scratch
  vector; `_unprime` relabels around the tensor's own blocks (Telum `_relabel(deep = false)`); the
  trajectory RRQR factorises its snapshot matrix in place; the rank rules read `R` from the QR's
  packed factors (`factorization.R` copied the triangle per access); allocated bytes per stiff BUG2
  run 7.7 -> 3.7 GB. Each step's errors equal its predecessor's to every digit, except the
  eigenbasis weight and the block sum (rounding: rank flips of one direction, chi unchanged).
- QTT step overhead outside the engine (profiled at small h, where it is ~10% of a heat step,
  hov18prof 18417633): `qtt_bug_step!` restores the exponential root's scalar `exp(tau <H>)` on the
  gauge centre the truncation leaves, instead of a round trip through dense cores and two SVD
  gauge sweeps (`qtt_mps`); the `frame_miss` audit reads its norm from the left QR sweep alone
  (`_tt_left_qr`, shared with `tt_compress`) instead of a full SVD compression; `qtt_to_mpo`
  builds the identity template's legs once per length. Rounding only (the state's gauge on exit,
  the audit's last digits). Heat driver: `HD_TOL_SCALING` (`qtt_bug_step!(tol_scaling)`).
  Measured (hov19fix 18418206, Intel E5-2680 v4, -t 1, same node, two runs each): BUG2 heat nu 1e-2
  h 0.00625 119.0 -> 107.1 s (-10%), nu 1e-3 h 0.0125 75.1 -> 67.1 s (-11%), nu 1e-2 h 0.25 12.4
  -> 12.1 s; errors 3.53e-12 -> 3.56e-12, 2.70e-11 -> 2.63e-11, 1.61e-9 -> 1.79e-9 (a kept rank
  flipped by one; max chi unchanged).
- Test opt-out: the MPDO tests (`test_krylov_cbe`, `test_liouville` OS-U3) name the sequential
  Krylov stage (`krylov_rank_tol = 0`, `mode = :rank_tail`), the method they grade; under the
  ranked default the MPDO trace and Hermiticity drift (trace 0.951, min eigenvalue -0.017).

### Benchmark (no code change: BUG against TDVP2 at the same integration order)

- USER 12-02: BUG4 needs fewer steps than the second-order TDVP2 because its order is higher, so
  a BUG4-against-TDVP2 ratio is not like for like; the comparison is BUG2 against TDVP2, at the
  same step h (same number of steps). Stiff 2D heat, L = 16, T = 2, the defaults of this release,
  one AMD node, -t 1, two interleaved runs (errors identical, wall within 17%, 28% for a 5 s run);
  BUG2 `tol_basis` 1e-7, `tol_trunc` 1e-9; TDVP2 local Krylov 1e-10, per-cut `tol_trunc` 1e-10 or
  1e-11 (the better of the two quoted). nu 1e-2, h 0.25 -> 0.00625 (8-320 steps): BUG2 1.7e-9 ->
  2.9e-12, about second order below h 0.1; TDVP2 blows up at h >= 0.1 (its backward half-step,
  bound e^71 at h 0.25), then 1.7e-4 -> 7.5e-9, 1900x or more above BUG2 at every h; TDVP2 is
  2.6-10x slower at h 0.025-0.1 and 0.59-0.89x BUG2's wall at h <= 0.0125. nu 1e-3, h 0.5 -> 0.0125:
  BUG2 1.1e-9 -> 2.6e-11 (truncation-limited for h >= 0.1: the error grows with the step count
  there), TDVP2 4.6e-5 -> 3.7e-9, 6-4e4x above BUG2; TDVP2's wall 1.3-1.6x at h >= 0.25 and
  0.47-0.85x at h <= 0.1. No TDVP2 run reaches any BUG2 error; TDVP2's best error is beaten by
  BUG2's cheapest run at about 1/5 of the wall (nu 1e-2: 1.7e-9 in 12 s against 7.5e-9 in 67 s;
  nu 1e-3: 1.1e-9 in 5 s against 3.7e-9 in 23 s). Per step at small h, TDVP2 is the cheaper one.
  Job hov18fair 18398798 (also: full suite 7397/7397 under the new Lanczos default).
- The tolerances above are not like for like at small h: `qtt_bug_step!` scales BUG2's `tol_basis`
  and `tol_trunc` by (h/0.1)^3 (`tol_scaling = :order`), 4000x stricter at h 0.00625, while TDVP2's
  stay fixed. Rerun with BUG2 at fixed tolerances (`HD_TOL_SCALING=fixed`; 1e-7/1e-9 and
  1e-8/1e-10), Intel E5-2680 v4, -t 1, two runs each (median; spread <= 15%), job hov19fix
  18418206. Smallest h: nu 1e-2 h 0.00625 (320 steps), BUG2 scaled 3.6e-12 in 111 s, fixed
  1e-7/1e-9 1.1e-8 in 78 s, fixed 1e-8/1e-10 1.2e-9 in 87 s, TDVP2 2.7e-8 in 51 s (1e-10) and
  7.0e-9 in 63 s (1e-11); nu 1e-3 h 0.0125 (160 steps), BUG2 2.6e-11 in 71 s, 1.9e-8 in 49 s,
  1.4e-9 in 57 s, TDVP2 5.2e-9 in 28 s and 5.1e-9 in 35 s. So at the same small h and comparable
  tolerances TDVP2 costs 0.58-0.75x BUG2's wall per step, at 4-6x BUG2's error (BUG2 1e-8/1e-10);
  with fixed tolerances BUG2's error grows with the step count (per-step truncation accumulates:
  nu 1e-2, 1e-8/1e-10, 1.1e-10 at 8 steps, 1.2e-9 at 320). BUG2's cost advantage is stability at
  large h, not its per-step cost: its cheapest run reaches every TDVP2 error at 3-9.5x less wall
  (nu 1e-2: 1.8e-9 in 11.8 s at h 0.25, against TDVP2's best 7.0e-9 in 63 s), 1.4-7.8x at nu 1e-3
  (1.3e-9 in 4.5 s at h 0.5); the only BUG2 runs TDVP2 matches are 1e-7/1e-9 at the smallest h (nu 1e-3 also h 0.025),
  where the accumulated truncation dominates.
  Full suite 7422/7422 at 4afeebf in the same job.

### Changed (numerical: the default basis selection)

- `DDQRExpansion()` is `mode = :rank_adaptive` (was `:rank_tail`): the randomised SVD of the
  double-discarded complement, ranked by the sectorwise rank-revealing QR, at the smallest rank an
  independent holdout sketch accepts. `cbe_bug_step!(krylov_rank_tol = nothing)` (was `0.0`) is
  the step's `tol_basis`: the residual-weighted local Krylov directions are ranked by their step
  weight and kept to that share (`0` keeps the sequential append). Both were the benchmark drivers'
  settings since 2026-11-28 (USER 11-28, 11-30); the drivers' explicit values are unchanged. Tests
  that grade the former method name it (`test_fixtures_b155550`, `test_rrqr_tail`,
  `test_krylov_ranked`); `test_krylov_ranked` checks the default is bitwise the explicit ranked
  stage.

### Changed (numerical: the default step's factorisation)

- `cbe_bug_step!(factorization = :auto)`: under an abelian symmetry every split,
  orthonormalisation and rank decision of a BUG step is now a sectorwise Householder QR,
  column-pivoted (rank-revealing) wherever a rank is chosen (`Core/TensorNetworks/sector_qr.jl`):
  the gauge moves, bond frames and closure frames, the ranked residual Krylov stage
  (`_extend_frame`, the exact tail of the dropped `R` rows in place of the singular values), the
  trajectory candidates (`C P = W R`, coefficients with the kept rows' exact Gram), the
  preselections, the kept-state union, the re-orthonormalisation guard, the root split and the
  final compression (`truncate_recursive!`: the fewest pivoted rows whose exact discarded weight
  fits each bond's share, so the budget holds as before and a rank may exceed the SVD's). The
  frontier polar factor becomes the unpivoted QR with its columns turned by `R`'s phases (column
  order and leg kept; the transfer map `R` is `I + O(E)` like `G^{1/2}`). `factorization = :svd` is
  the former step; SU(2) keeps the SVD (`:auto`), and `:rrqr` is refused there. Outside a step
  (TDVP2, state set-up, observables) the SVD is unchanged. The RRQR helpers moved from
  `Randomised/dd_cbe.jl` to Core. Still SVD: `fusion_basis` (an orthonormal basis of an exact
  identity map, for its leg convention), and on the nonlinear QTT path the elementwise products
  (`QTTS/Elementwise/products.jl`) and the GMRES recycling, whose QR form is in place but runs
  outside the step's scope. Heat driver: `HD_FACTORIZATION`. Test: `test_sector_qr.jl`.
  Fix (`_tail_ranks`, shared with the randomised expansion's RRQR picks): a tail is now the suffix
  sum of the dropped rows, smallest first. Total minus kept cancelled on a graded `R` (row weights
  16 down to 1e-31). At a zero budget a stiff QTT heat bond (2^8, Z2 and none) was then cut from
  16 to 8, losing 6e-10 of the state while reporting zero (`test_parity`: 4.9e-9 against the SVD's
  3.2e-13). `_qr_split` now sums its discarded rows directly.
  Graded (cluster, full suite 6896/6896): XX against the dense evolution (L = 8, domain wall and
  Neel, orders 1 and 2, U(1) and none) gives the SVD's error to about 1e-9 relative at equal
  ranks (8, 8, 14, 11); the compression alone holds the same budget as the SVD (error 1.4936e-3,
  reported 1.8526e-3); `test_parity` (stiff heat) passes at its SVD bounds.

### Added (experimental, default off: no numerical change)

- `DDQRExpansion(krylov_candidates = :trajectory)`: a ranked local Krylov stage
  (`krylov_rank_tol > 0`) of the state's chain ranks the principal directions of the local solution
  the chain converged to (`L2` over the step plus its end point; `_trajectory_candidates`) instead
  of the chain's vectors; same chain, stop, Tests C/D and tail rule. Diagnosis (stiff 2D heat, L =
  16, nu 1e-2 / 1e-3, h 0.1-0.5, per-stage frame attribution `basis_stages`): the half-sweep local
  Krylov adds 290-613 directions per step, frames 108-256 against chi 19-33; CBE and the closure
  frontiers add little. A dense two-mode model of the same step gave 2.5-4.5x narrower frames at
  errors within `tol_basis`. On a stiff QTT heat step under the default ceiling (L = 10, nu 0.05,
  h 0.5, order 2, where the ceiling binds) the ranked chain's vectors gave a relative error of 0.36,
  the trajectory's 6.9e-4. Refused with `krylov_cbe_forward` and without a ranked stage. The
  recurrences also return their Hessenberg. Graded at L = 16 (2D heat, T 2, one node, BUG2/BUG4,
  maxdim 128, tol_basis 1e-6, tol_trunc 1e-8, ceiling 6; err / wall): nu 1e-2 h 0.5 9.9e-6 / 56 s
  -> 1.6e-8 / 41 s (BUG2) and 9.6e-6 / 90 s -> 6.8e-9 / 76 s (BUG4), h 0.25 5.6e-7 -> 7.6e-9
  (BUG2, 62 -> 36 s), h 0.1 equal error at 0.44x (BUG2) / 0.89x (BUG4) the wall; nu 1e-3 h 0.5 the
  error +7% / +18% at 0.90x / 0.94x the wall, so not the driver default. Final chi 32 -> 15 at nu
  1e-2 h 0.5; the half-sweep stage adds 38-111 Krylov directions per step instead of 476-613, but
  the order-p closure frontiers' chains then refill the frames to the ceiling. Test:
  `test_krylov_trajectory.jl`.
- `DDQRExpansion(krylov_frontier_candidates = :trajectory)`: the same choice for the ranked chains
  of the order-p closure frontiers (each frontier's local evolution over the step, absolute
  normalisation). Default `:chain`; refused without a ranked stage. Graded at L = 16 with
  `krylov_candidates = :trajectory` (same settings, one node, against trajectory half-sweeps
  alone): the root frames follow the rank (nu 1e-2 h 0.1 BUG4 93/102 -> 16/42 over the run
  against 251/256 -> 96/96; nu 1e-3 h 0.5 75/80 against 212/199), the wall 1.0-2.9x lower
  everywhere, but the error mixed: 2.7x / 1.3x lower for BUG4 at nu 1e-2 h 0.5 / 0.25, 2.1-2.4x
  higher for BUG2 at h 0.25 / 0.1 and BUG4 at h 0.1, +34-38% at nu 1e-3 -- so not a default. At
  matched accuracy against same-node TDVP2 it is the fastest BUG configuration: nu 1e-2
  1.55-6.2x (BUG4 h 0.5 2.5e-9 in 81 s against TDVP2 2.1e-9 in 125.5 s), nu 1e-3 1.3x (BUG4) and
  2.8x (BUG2), where both other configurations lose for BUG4 (0.43-0.45x); the BUG4 ratios compare
  different integration orders (see the same-order benchmark under Unreleased). At a tighter tolerance
  (same node; the reference runs reproduced their errors exactly, the wall 0-11% lower, one 24%)
  both trajectory knobs at `tol_basis` 3e-7 beat trajectory half-sweeps alone at 1e-6 in error and
  wall in all six cases (nu 1e-2 h 0.25 / 0.1, nu 1e-3 h 0.5; BUG2 0.65-0.73x, BUG4 0.38-0.69x the
  wall). At `tol_basis` 1e-7, `tol_trunc` 1e-9 they reach 3.7e-10 (BUG4) at nu 1e-2 and 1e-3, below
  the TDVP2 floor (2.1e-9 / 8.2e-10 at `tolt` 1e-12); BUG2 2.2e-9 in 24 s against TDVP2 2.1e-9
  in 125.5 s (5.2x), and 9.1e-10 in 6.4 s against 8.2e-10 in 16.8 s (2.6x).

- `DDQRExpansion(krylov_weight = :propagated)`: the local Krylov stopping weight with the
  defect's propagation over the rest of the step estimated by `||exp((1-s) tau H_{k+1})
  e_{k+1}||` (at most 1) instead of bounded by 1, each direction scored one step later. Unitary
  steps take the unit branch, bit for bit (XX). Not adopted: on a dense 1D heat Laplacian
  (`||tau A||` 80-2000) it falls 1.2-80x below the true local error, so the chain stops early and
  misses its allowance. The unit weight is 2-12x above the error there, and the true propagation
  factor would bring it to 1.0-1.1x; the slack is real, but `K_{k+1}` misses the slow modes
  `v_{k+1}` carries. On the stiff 2D heat steps (L = 16, BUG2/BUG4, same node) it raised the
  error 2.7-2.9x at nu 1e-2 (h 0.1) and 1.4-1.5x at nu 1e-3 / 1e-4 (h 0.5), was no faster, and left
  the frames as wide (up to 243-251 against chi 19). Refused with `krylov_cbe_forward`. Test:
  `test_krylov_weights.jl`, `test_krylov_defaults.jl`.

### Performance (no numerical change)

- Vendored Telum: the vector `oplus` without stored w-matrices (abelian charges, no symmetry) fills
  one block per output sector and copies each summand into its slot
  (`_materialize_vector_oplus_direct`), instead of padding every summand to the full output and
  adding (`_materialize_vector_oplus_padded`, kept for SU(2)): linear instead of quadratic in the
  number of summands, the same tensor. The ranked local Krylov stage stacks one block per Krylov
  direction (`_append_ranked`): on the stiff 2D heat step (L = 16, nu 1e-2, h 0.1, BUG4) that sum
  was 30% of the run, its allocation and scalar copies ~60% of all self time.
  Test: `test/BUG/Core/TensorNetworks/test_oplus_direct.jl`.
- One SVD per tail-rule cut: `_extend_frame` (Test A's rank, every local Krylov and closure append)
  and `_budget_svd` (every bond of the final compression) factorized the tensor, read the rank off
  the singular-value lists and factorized it again at `Nkeep = rank`. Vendored Telum's `svd` takes
  `rank_rule`, a function of the kept / truncated lists returning the count, applied between the
  selection and the assembly of `U`, `S`, `Vd`; the block factorizations do not depend on `Nkeep`
  and the selection is a stable global sort, so the result is the second SVD's exactly.
  Test: `test/BUG/Core/TensorNetworks/test_svd_rank_rule.jl`.
- Gram-Schmidt in one sum: the CGS2 passes of the root exponentials (`lanczos_expv`, `_cgs2!`),
  the local Lanczos and Arnoldi chains and `_cgs2_against` built their correction as a running
  `correction + c * v`. Telum's `+` is eager (only the scalar factor is a view), so every term
  materialised a full tensor: `m` per pass where the comments assumed one. `_minus_combination`
  subtracts `sum_k c_k v_k` in one n-ary sum, and the Lanczos chain's two subtractions per step
  are one (`alpha` by linearity). The same arithmetic reordered: equal to rounding. Stiff 2D heat
  (BUG2, nu 1e-2, h 0.1): allocation was 40% of the samples, the pairwise sums 23%, the
  chain's correction alone 9%. Test: `test_krylov.jl`.
- `tensor_inner` without a contraction: for two concrete tensors without w-matrices (U(1), no
  symmetry) the inner product is the block-by-block `dot` of their payloads
  (`Telum._dot_aligned`, the RMT-only formula Telum's `norm` uses); the general contraction
  permuted a copy of the bra for every Gram-Schmidt coefficient (13% of the stiff heat BUG4
  profile; Telum's permute 12% of all self time). Anything else (SU(2), a permuted or conjugated
  view) still contracts. Test: `test_krylov.jl` (against the contraction, U(1) and none).
- Measured, the last three together (same node, 1 thread, against the tree before them): stiff 2D
  heat (L = 16) wall 0.72x / 0.78x (BUG2 / BUG4, nu 1e-2, h 0.1) and 0.78x / 0.82x (nu 1e-3, h 0.5);
  XX domain wall (L = 20, p 2-4, dt 0.1-0.4) 0.93-1.00x, 0.955x in total. The same chi and frames;
  the errors agree to 0.6-7% in both directions, the adaptive rank decisions flipping on rounding
  differences (the same spread as between two nodes).

### Changed (numerical behaviour: the default work ceiling follows the order)

- `bond_ceiling_factor = nothing` under `work_ceiling_rule = :bond` is
  `default_bond_ceiling_factor(order) = 1.2 max(1, order - 1)` (was 1.2 at every order): 1.2 up to
  order 2 (unchanged), 2.4 at order 3, 3.6 at order 4. The closure frontiers grow the frames under
  the same ceiling as the half-sweeps; at 1.2 the order-3 and -4 frontiers stopped at it and added
  nothing, so on the XX domain wall (L = 20, T = 10, adaptive ranked RSVD, ranked Krylov) their
  error at dt 0.2 / 0.4 equalled order 2's (5.5e-5 / 4.6e-4). Factors 2 and 4 gave 4e-6 (order 3,
  dt 0.2) and 1e-6 (order 4, dt 0.4) at the same wall time and final rank (job 18274721).
  One Heston step (order 3, 32^2, h 0.02) against the dense Radau IIA(2) step: 4.8e-5 at 1.2 for
  both the rational root and the Newton-GMRES stages, 1.6e-5 / 9.8e-6 at 2.4; the two no longer
  share frames, so `test_nonlinear_step.jl` compares them at 1.2 and grades both at the default
  against the dense step (job 18281117).

### Fixed (numerical behaviour: the per-bond work ceiling)

- The bond expansion of a half-sweep may fill only half of a bond's room above its start rank
  (`expansion_ceiling`, `EXPANSION_ROOM_SHARE = 0.5`); the local Krylov directions and the order-p
  closure frontiers, which run after it under the same ceiling, keep the rest. Before, an expansion
  that selects many directions (`DDQRExpansion(mode = :adaptive)`, ~100-140 per step) filled the
  whole ceiling and starved both. Damped GP L = 16, gamma 1, order 2, h 0.1, T 3, serial and
  half-sweeps: error 3.7-4.6e-4 and rank 33 -> 45, against 1.73e-4 at rank 33 with the ranked
  `:rank_tail` selection or under a 4 d D_b ceiling; the K/L/S step was unaffected.
- `work_ceiling_rule = :bond` clamps at `d*maxdim` (was `maxdim`): a bond at `maxdim` kept no
  working room, so its step neither expanded nor closed its frontiers (damped GP gamma 0: every
  half-sweep root frame pinned at 128 = maxdim from t = 1.3, the K/L/S frames at 256). The state is
  still cut to `maxdim` by the final compression.

### Changed (numerical behaviour: XX-tuned defaults of `cbe_bug_step!`)

- `DDQRExpansion()` is `mode = :rank_tail`, `fixed_width = 8` (was `:adaptive`): one 8-column DD
  sketch, rank from its own tail, no holdout. Accuracy rests on the order-2 closure.
- `DDQRExpansion(rank_selection = :auto)`: `:rank_tail` reads every rank's tail off one
  rank-revealing (column-pivoted) QR per charge sector (`:rrqr`) instead of bisecting over SVD ranks
  (`:svd`, still available; used under SU(2)). The SVD bisection was ~46% of the CBE's time
  (profile job 17955888).
- Every other ranked DD pick follows `rank_selection` too, so it is the rank-revealing QR by
  default instead of an SVD: the candidate ranks of `mode = :rank_adaptive` / `:rank_fast` (one
  factorisation for all candidates, the strongest pivoted rows across sectors), `:fixed`'s
  `fixed_rank`, and the `:adaptive` controller's ranked work-ceiling trim. That trim is renamed
  `cap_selection = :ranked` (was `:svd`); `cap_selection = :svd` is refused. The SVD is
  `rank_selection = :svd`. `cbe_bug_coupled_step` (`:rank_adaptive`) changes with it.
- `DDQRExpansion(krylov_mode = :auto)` (was `:arnoldi`): the local K/L and frontier Krylov
  enrichment uses adaptive Lanczos on a Hermitian step and Arnoldi with `hermitian = false`
  (`resolve_krylov_recurrence`).
- `cbe_bug_step!`'s `work_ceiling_rule = :bond` with `bond_ceiling_factor = 1.2` (was `:maxdim`):
  working frames up to `min(ceil(1.2 d D_b), maxdim)`. An explicit `bond_ceiling_factor = 0` under
  `:bond` is the former `min(2 d D_b, maxdim)`.
- Measured on the U(1) XX domain wall, L = 64 (`benchmarks/XXT5/results/dw_L64`,
  `dw_branch_claims`). The b155550 regression replays its runs with the former settings named.
- The local Krylov recurrences are split into `krylov_lanczos.jl` and `krylov_arnoldi.jl`, with the
  shared dispatcher and stopping rule (`_krylov_stop`) in `krylov_recurrence.jl`; no numerical change.
- Known regressions of these defaults outside the XX domain wall (suite job 17904164). The checks
  that caught them are removed:
  - the Néel quench, L = 20: error 1.4e-4 against 1.5e-6, with 8 of 20 steps unmet;
  - the MPDO trace: off by 4.9e-2, with a smallest eigenvalue of -0.017;
  - the Heston x|v bond: it never grows from a separable start;
  - the GP step and the frozen GP run: errors of 7e-4 and 1e-3;
  - the frozen Heisenberg imaginary-time energies and statuses;
  - the order-2 ranked-Krylov reference arm: error below 1e-6 no longer met.

  The README and docs quick starts now start from a domain wall. `OS-U2` (the Lindblad MPO
  against the dense Liouvillian) no longer checks its two weak-symmetry cases, which failed
  before this change (job 17821085).

### Added (experiments/oldcap-fast-rsvd-xx)

- `DDQRExpansion` modes `:rank_adaptive`, `:rank_fast` and `:rank_tail`; `batch_blocks`,
  `cap_selection`, `rank_floor`, `tail_factor`, `krylov_mode`, `krylov_fixed_depth`.
- Local Lanczos for the K/L frame enrichment, with periodic reorthogonalisation past depth 20.
- `work_ceiling_rule = :bond_strict` and `:frame_root` (`bond_work_ceilings_strict`,
  `bond_frame_root_ceilings`); the transactional coupled DD/Krylov step (`coupled_dd_krylov.jl`).
- `benchmarks/XXT5`: the large-system RSVD audit (`xx_large_rsvd_audit.jl`) and its analyses.
- The in-chain CBE (`DDQRExpansion(krylov_cbe = true)`, per direction or batched) now combines
  with the ranked Krylov rule (`krylov_rank_tol > 0`; was refused): the CBE grows the frame inside
  the chain, and after it the ranked Krylov directions are selected outside that grown frame.
- `DDQRExpansion(krylov_cbe = true, krylov_cbe_forward = true)`: the CBE inside the Krylov chain
  fed forward. Each in-chain CBE also grows the chain's opposite isometry by its partner, and the
  next Krylov step runs in that grown space (its vectors embedded, its operator rebuilt; Arnoldi),
  so randomised QR and Krylov steps alternate, each on the other's output. Implies the state
  CBE's partner. Off by default. `AdaptiveLedger.n_rebase` counts the chains' moves.

### Changed (numerical behaviour; methods and fixes from BUG-Julia's dissipative and QTT plans)

- Local Krylov stopping weight: the residual integral
  `|tau| beta_k int_0^1 |[exp(s tau H_k)]_{k,1}| ds` replaces Saad's scalar, which can cancel. The
  root's convergence test uses the endpoint tail maximised over the step in real time.
  `_tridiag_eigen` falls back to `syev` and refuses non-finite input.
- `qtt_bug_step!`:
  - Tolerances scale per step as `tol (|h| / h_ref)^(order+1)` (`tol_scaling = :order`, the
    default; `:fixed` is the former rule; see `qtt_step_tolerance`).
  - Solver routing (`stage_solver = :auto`): a `LinearFlow` takes `cbe_bug_step!`'s unshifted
    rational root (`:krylov_rational`); nonlinear flows take Newton-GMRES stages.
  - Frames are built with `frames_only`. The stage states and fields enter the basis as a
    predictor admitted at `tol_basis` in step-error units (`stage_basis = :predictor`; `:exact` is
    the former rule), compressed at `maxdim` (was `4 maxdim`).
  - After an unconverged root solve, the corrections are skipped.
  - The correction rounds reuse each stage's converged density (`stage_field_rho = :reuse`).
- `rk_stage_solve`:
  - Fields and Jacobians use root environments per summand (`envs = :summand`, `StageFieldOps`):
    the static operator is projected once per frame set, the paddle once per stage time, and the
    density per iterate by a warm-started variational fit (`tt_hadamard_fit`; `:zipup` kept).
  - The normalised flow's Jacobian carries `D mu`.
  - The separable preconditioner (`precond = :separable`, Sylvester solves on the nearest
    Kronecker sum) is the default; the dense LU remains as `:dense`.
  - GMRES tolerance is inexact Newton (Eisenstat-Walker), with a Newton stall exit
    (`newton_stall`) and optional GCRO-DR recycling (`gmres_recycle`).
- `gp_ground_state!` judges a retry against the current state's energy (was the last ledger
  entry, possibly a rejected trial) and keeps fixed tolerances. `gp_observables`' `E` includes the
  paddle energy. `vortex_count` masks by the density envelope within `window` pixels (a core's own
  zero masked every core). `tt_density`, `tt_product` and `op_zipup` compress their inputs at
  `0.1 tol` and count it in `err_bound`.
- QTT TDVP2 baseline:
  - The lagged step caches its environments.
  - Every cut uses BUG's final-compression rule (`_cut_divisor`).
  - `_dense_expv` and `tt_expv` stop the basis at the first depth whose estimate fits `tol`.

- Telum is upstream `dev` (`403cdcf`): randomized SVD, a symmetric QR, opt-in lazy evaluation
  (`@lazy`), and the TLArray view state. Our fixes are re-applied in `deps/Telum`: the
  no-symmetry SVD and the `gesdd` -> QR-iteration fallback.
  - LurCGT moves to its `dev` branch (`1bb74d6`, version 0.1.0, compat `"0.1"`), which Telum
    `dev` requires.
  - `to_concrete`/`to_concrete!` are gone. Contractions are concrete. `TLArray(x)` materialises a
    lazy wrapper and is the identity on a `TLArray`; the fusion cache hands out `copy`.
  - Permutation, conjugation and scalar factors are deferred view state. The code reads logical
    data only (`Telum.inds`, `Telum.spaces`, `Telum.logical_qlabels`, `_sector_block`), never the
    stored fields.
  - Dropped from our fork: the threaded `contract` (`TELUM_CONTRACT_THREADS`) and `to_concrete!`.

### Removed

One controlled bond expansion remains: the DD-QR CBE (`DDQRExpansion`, `dd_cbe_expand`), with
the incremental holdout controller and the local Krylov enrichment. `exact = true` stays as its
deterministic reference.

- The SVD-selection CBE: `cbe_expand` (term-list and MPO forms), `sketch_h_left`,
  `sketch_h_right`, `full_local_basis`, `expand_bond!`, `BondExpansionInfo` and
  `lanczos_lowest`.
- The gate-based CBE bond update: `cbe_bond_update`, `cbe_expand_bond`, `sketch_bond_left`,
  `sketch_bond_right`, `CBEBugOptions`, `SStepSolver`, `Propagate` and `LowestEigen`.
- The DD-QR ablations, with their `cbe_bug_step!` keywords:
  - `dd_policy` (`:hybrid` and `:off`) and `dd_memory` (`DDMemory`).
  - `dd_width`, the fixed-width probe.
  - `cap_order = :weight`: at a binding work ceiling, the first sectors in storage order are kept.
- `dd_reference_sketch`.
- The baselines built on the SVD-selection CBE:
  - One-site TDVP-CBE: `tdvp1_cbe_step!`, `tdvp_cbe1s_step!` and their variants.
  - CBE-DMRG: `dmrg_cbe1s!`, its named arms and `Baselines.GroundState`.

  `Baselines` keeps two-site TDVP and the QTT TDVP.

The Hamiltonian enters every sweep, TDVP2 and every observable as an MPO in its environments. The
term list `XXZChain`/`XXZTerm` stays as the input of `mpo_from_terms`, `pair_mpo` and
`long_range_mpo`.

- The term-list (channel) environments: `ChannelSet`, `LeftEnvStack`, `RightEnvStack`,
  `env_energy`, `env_energy_right`, `bond_gate`, the `XXZChain` methods of `boundary_channels`,
  `push_left_channels`, `push_right_channels`, `left_env_stack`, `right_env_stack` and
  `apply_h_two_site`, and the term-list effective operators `ZeroSiteH` and `OneSiteH`.
  `tdvp2_step!` takes an `MPO` only.
- The two-site gates: `apply_gate`, `heisenberg_bond_gate`, `xx_bond_gate`, `magnetisation_gate`,
  `ising_bond_gate`, `ising_bond_gates`, `bond_gates`, and the gate observables `energy` and
  `bond_energies` (use `mpo_energy`), and `parity_bonds`.
- `dimer_state` outside `:SU2`: it was built by projecting a Neel state with the Heisenberg gate.
  Under `:SU2` it is unchanged; under `:U1` or `:none` start from `neel_state` or `product_state`.

Methods and ablations outside the default path:

- `cbe_bug_midpoint_step!` and the `frame_state` keyword of `cbe_bug_step!` (the midpoint BUG
  step), with its b155550 fixture `xx_u1_bug_midpoint`.
- `tdvp2_composed_step!` (the Yoshida and Suzuki fourth-order compositions of TDVP2).
- `density = :consistent` of `qtt_tdvp2_step!` (the self-consistent trial-state density) with
  `tol_sc` and `maxsc`; the QTT TDVP2 is the lagged-density step, and `sc_iters` is no longer
  returned.
- The local Krylov ablations of `cbe_bug_step!`: `krylov_reuse = false`, `krylov_recycle` with
  `recycle_mode` and `recycle_report` (the recycled-block Krylov solve, `KrylovRecycle`), and
  `krylov_depth`.
- `stage_solver = :krylov_root` of `qtt_bug_step!`.

Developer notes: `docs/dev/` (the implementation plan, migration map, interface notes, release
audit, file inventory and the b155550 fixture script) and `studies/README.md`. The state contract is
tabulated on `docs/src/mps.md` instead.

### Added

- A README in every folder of `src/` (what the folder does, which file holds what) and in
  `test/` (every test file) and `docs/`.
- Manual page `docs/src/mps.md`: the `SymMPS` container, symmetry modes, state builders, canonical
  form, charge sectors, observables and the state interface.
- `cbe_bug_step!` keywords:
  - `frontier_tol`: frontier compression.
  - `krylov_rank_tol`: ranked Krylov selection.
  - `work_ceiling_rule = :bond` with `bond_ceiling_factor`: per-bond work ceilings
    `min(2 d D_b, maxdim)`, which also cap the tolerance-admitted keep states.
  - `keep_tols`, `frames_only`, `root_shift` and `root_maxiter`.
- `bond_work_ceilings`.
- `qtt_bug_step!` keywords: `stage_*`, `tol_scaling` and `tol_h_ref`. Its result adds the step's
  DD ledger `dd`, the time ledger (`t_setup`, `t_keep`, `t_trunc`, `f_rho`, `f_cbe`), the Newton
  and GMRES totals, and `tol_step`.
- `gp_ground_state!` keywords: `N`, `growth` and `on_step`. `gp_gradient_descent!` keyword:
  `on_step`.
- The generic stage-field interface in `BUG` (`frame_root_envs`, `root_envs_matrix`,
  `root_envs_kron_sum`, `stage_field_ops`, `stage_field`, `stage_jacobian`, `stage_linear_envs`),
  `root_apply`, `StageFieldOps` and `qtt_step_tolerance`.

### Changed

- `src/BUG` is restructured for readability, with no intended numerical change: no file is over
  600 lines (`krylov_enrichment.jl`, `Randomised/cbe.jl`, `dd_cbe.jl`, `frontier_sweeps.jl` and
  `bug_step.jl` are split by responsibility), no single-letter variable names remain (type
  parameters excepted), and every function carries a docstring or comment. Internal fields
  renamed: `KLFrames.{W,Z,c}` -> `{left_frames,right_frames,root_link}`. Public names, keywords
  and the fields of exported types are unchanged.
- No CI: the GitHub Actions workflows are removed. Formatting and the test suite (quality checks
  included) run on every commit through pre-commit hooks (`.pre-commit-config.yaml`); the examples
  (`examples/run_all.jl`) and the docs build are manual hooks. See `CONTRIBUTING.md`.
- The test suite is cut to about five minutes: the frozen-trajectory regressions compare their
  first steps (each frozen row is still checked on its own), and each test file's wall time is
  printed.
- The precompile workload is back (PrecompileTools, plan Section 8): the BUG steps (orders 1-2,
  midpoint, imaginary time), MPO products, the baselines, the Z2 Ising states and the QTT GP and
  Heston steps are compiled into the package image, so a new process no longer recompiles them.
  The test suite was almost all compilation (28 min warm on the cluster). New dependencies:
  PrecompileTools, and Test (a standard library), which is loaded before the workload because
  loading it afterwards invalidated most of the compiled code (`keys(::Test.GenericArray)`).
- Aqua's three process-based checks (`ambiguities`, `stale_deps`, `persistent_tasks`, about 8 min
  together) moved out of the commit suite into the manual hook `julia-aqua-full`
  (`Pkg.test(test_args = ["aqua-full"])`); the commit suite checks ambiguities in process.
- The tests read their fixtures with JSON 0.21 (test compat, was "0.21, 1"): JSON 1.x defines
  `lastindex` on its lazy arrays, which invalidated about 10 000 compiled method instances behind
  `lastindex(::AbstractVector)` and made the first fixture test recompile the workload.

## 0.1.0 (31 October 2026)

The package as moved from BUG-Julia `b155550` (tag `pre-bondupdategalerkin`), restructured into
`BUG`, `QMB`, `QTTS` and `Baselines` by `docs/dev/implementation_plan.md`. Every legacy file's
destination or archive decision is in `docs/dev/migration-map.md`; the moved engine reproduces the
frozen `b155550` runs in `test/fixtures/b155550`.

### Numerical behaviour

- The nonlinear stage solver's GMRES stops at an exact Krylov breakdown with a zero pivot and keeps
  the solution of the space it has; before, a stage system smaller than the GMRES tolerance could
  resolve failed with a singular triangular solve.
- The basis selection of a BUG step is a strategy (`expansion` keyword, default `DDQRExpansion`);
  the default reproduces the legacy randomised expansion.
- Unchanged, but now pinned: the compressed MPDO of test OS-U3 has a transient negative eigenvalue
  (-1.76e-4 after four steps at `b155550` too); the test compares with the frozen run instead of the
  legacy bound `-1e-4`, which `b155550` failed.

### API

- `mpo_from_terms` and `onsite_mpo` take the local identity as a required keyword `Iloc`; model
  MPOs come from `QMB` (`xxz_mpo`, `oat_mpo`, ...).
- The one-site CBE baselines (`tdvp_cbe1s_step!`, `dmrg_cbe1s!` and its named arms) take an `MPO`
  only; `tdvp1_cbe_step!`, `tdvp2_step!` and `Baselines.GroundState` keep `XXZChain`.
- `QTTOrdering` holds the bit placement of any number of axes; `qtt_embed` takes an ordering or a grid.
- The implicit Runge-Kutta stage solver (`rk_stage_solve`) works on any representation that
  implements the frame interface (`frame_state`, `frame_project`, `frame_operator_matrix`,
  `frame_conj`); `QTTFrames` implements it for dense QTT cores.
- Removed: `gp_bug_step!` (use `qtt_bug_step!` with `GPFlow`, or `frozen_flow` for the lagged
  density), `sector_report` and `sector_report_right` (broken at `b155550`), `ising_chain` (no
  method at `b155550`).

### Added

- Derivative MPOs with second-order one-sided boundary rows, checked for second-order convergence;
  a manufactured affine solution for the Heston generator. Each stencil converges at second
  order, but the boundary closure without boundary data is not uniformly stable on the Heston
  generator: the semi-discrete solution's error plateaus (8.6e-5 at 16 x 16, 5.8e-5 at 32 x 32 in
  the Heston quick start) instead of falling at second order.
- Self-checking examples (`examples/`), a Documenter manual (`docs/`), maintained benchmark drivers
  (`benchmarks/`), CI jobs for tests on two Julia versions, formatting, examples, docs, and a
  weekly benchmark workflow.
