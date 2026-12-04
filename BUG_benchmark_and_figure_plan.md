# BUG manuscript: numerical validation and figure plan

**Scope.** Symmetry-preserving quantum XX/XXZ dynamics, linear dissipative heat evolution, conservative Gross–Pitaevskii soliton propagation, and nonlinear dissipative Gross–Pitaevskii vortex shedding. Open quantum-system/Lindblad benchmarks are deliberately excluded. All proposed scans below are experimental specifications, not claims of measured results. Record the final parameters actually used in every figure.

## 1. Scientific objectives and acceptance criteria

The manuscript should establish whether the center-fixed bond update Galerkin (BUG) algorithm, with randomized controlled bond expansion (CBE), residual-weighted adaptive Krylov enrichment, and higher-order basis construction, improves time evolution in tensor-network representations.

| Claim | Decisive evidence | Necessary qualification |
|---|---|---|
| Symmetry-compatible quantum evolution | Accurate XX domain-wall dynamics with U(1) block structure, conserved magnetization and independent free-fermion reference | The XX model is unitary, not a demonstration of dissipation. |
| Controlled bond growth | Retained and intermediate ranks, memory, added directions, and errors at matched accuracy | A small imposed rank cap is not evidence of rank efficiency if tolerances are unmet. |
| Higher temporal order | Measured global slopes for BUG p=1,2,3,4 in resolved time-step regimes | The order argument for autonomous linear evolution does not prove nonlinear order. |
| Reduced computational cost | Work–precision and memory–precision curves across BUG orders and 2TDVP | Equal numerical tolerances or step sizes do not imply equal accuracy. |
| Dissipative advantage | Measured backward amplification, largest admissible step, damping-dependent runtime crossover | Absence of backward steps is a mechanism, not proof of an unconditional speedup or instability of 2TDVP. |
| Classical high-resolution advantage | End-to-end QTT BUG compared with efficient full-grid implicit/spectral methods at matched error | Dense matrix factorization alone is not a competitive baseline for structured PDEs. |
| Nonlinear applicability | Soliton sanity test, then vortex shedding, energy balance, nonlinear stage convergence, compression and cost | Rebuild density consistently; do not compare only with lagged-density TDVP. |

**Primary result:** determine the region of accuracy, stiffness and system size where BUG is more efficient, including regions where 2TDVP or a classical solver wins. The target is lower error for a given resource budget (or lower resource cost for a specified error), not an assumed universal superiority.

## 2. Common benchmark protocol

### 2.1 Methods and fair comparisons

- BUG p=1,2,3,4 for autonomous linear evolution; use an exponential root or a root integrator of at least the requested order. Compare p=2,3,4 for nonlinear GPE, subject to verified root order and nonlinear stage convergence.
- Symmetric two-site TDVP (2TDVP) as the primary tensor-network baseline. Use the same state, MPO, boundary conditions, symmetry blocks, initial compression and numerical precision. Use an accurate local exponential solver for both methods; do not force the baseline to use a deliberately inadequate Krylov depth.
- Compare default BUG with optional checked frontier closure and jointly ranked local Krylov selection. Record the exact options used. In the inspected implementation, `:rank_tail` is the default randomized CBE controller, while joint Krylov ranking requires `krylov_rank_tol > 0`; `closure_checks=false` is the default. Do not silently label optional features as defaults.
- For nonlinear GPE, distinguish lagged-density 2TDVP, temporally consistent nonlinear 2TDVP, and the split-dissipation TDVP control. Validate the temporal order of each baseline. A consistent method should update the nonlinear field at the required local stages, or use a verified nonlinear symmetric splitting; a single frozen density per step is an ablation, not the sole main baseline.
- For classical PDEs, include full-grid Crank–Nicolson (CN), an efficient structured realization of CN, and appropriate stiff/high-order classical competitors (Sections 5 and 6). Use the same finite-difference discretization for time-integrator comparisons. Separate alternative spatial discretizations into their own continuum-accuracy comparison.

### 2.2 Accuracy and reference solutions

Use a fixed final physical time T, a common set of observation times, and independent references. In addition to final-time error, evaluate a trajectory error (maximum over common snapshot times); a deceptively small final error can conceal poor intermediate evolution.

- Quantum: phase-insensitive state error for small chains, `E_psi = min_phi ||psi_num - exp(i phi) psi_ref||_2`, and maximum local magnetization error `E_z = max_j |<S^z_j>_num - <S^z_j>_ref|`. Report norm drift and energy drift for time-independent unitary evolution.
- Heat: relative field error `E_u = ||u_num-u_ref||_2 / ||u_ref||_2`, plus absolute error normalized by the initial norm if the reference norm is very small.
- GPE: relative complex-field error and density error; additionally report phase-aligned field error for the soliton and physically meaningful density/phase diagnostics. Do not remove phase in the main field error without stating that convention.
- Verify reference error by independent refinement; aim for reference error below 0.1 times the smallest reported numerical error. Do not report errors below the reference floor as converged. For heat use the exact semidiscrete Fourier propagator. For nonlinear GPE use independently refined full-grid integration of the same semidiscrete system.

Measure the empirical temporal order from consecutive steps `h,h/2`:

$$p_{\rm obs}=\frac{\log[E(h)/E(h/2)]}{\log 2}.$$

Fit slopes only over resolved asymptotic regions, show the error floor, and report fitting intervals. For order tests, reduce basis, root/stage and compression tolerances with step size, approximately as `h^(p+1)`, and repeat with tighter tolerances to establish temporal-error dominance. For performance curves, tune each method independently to meet the same target accuracy; do not require identical internal tolerances.

### 2.3 Resources, ranks and reproducibility

Record at every step or snapshot:

- Maximum retained state rank `D_ret(t)`, maximum working rank over all internal stages `D_work(t)`, full bond profile, rank of any intermediate two-site representation, and peak memory in bytes. In BUG distinguish left/right root widths from the final SVD rank. For 2TDVP include intermediate two-site and local Krylov workspaces in memory comparisons.
- For U(1), record sector-resolved dimensions and actual stored block coefficients; for QTT record total stored coefficients `sum_j 2 chi_(j-1) chi_j`. Track MPO rank and nonlinear density rank separately. Do not equate rank with memory across different tensor types.
- Number of local H1 applications, root H0 applications, H2 applications/probe columns, CBE and Krylov directions proposed/retained, closure passes, SVD/QR counts, truncation weight, cap hits and unmet-tolerance flags. Report probe counts separately from full operator applications; they are not equal-cost work units.
- End-to-end wall time, per-step wall time, initialization/setup time, timing breakdown (environments, CBE, Krylov, closure, root, compression; density/stages for GPE), peak memory, and step count.
- Same hardware, BLAS/thread settings and precision; warm up Julia and comparable classical kernels, exclude compilation from production timings, and report setup separately and amortized. At least 3–5 independent random seeds for representative RSVD configurations; use median and spread for wall time/error. Store seeds and commit IDs. Compare serial algorithms first; report parallel speedups separately.
- Save failed runs with a failure reason (nonconvergence, NaNs, cap, timeout, memory). A completed run that exceeds its error threshold is not a successful point. Report censored resource-limited results explicitly.

### 2.4 Work–precision, rank–precision and crossover definitions

For target error epsilon, define the best measured runtime among the tested configurations that meet the accuracy and physical checks:

$$W_m(\epsilon)=\min_{h,\,\text{tolerances, ranks}}\{t_{\rm wall}:E_m\leq\epsilon\}.$$

Define `h_max(m,epsilon)` similarly as the largest tested admissible step, with a fixed final time. Report the scan range and refine near the crossing; do not extrapolate beyond measured settings. Use target errors `1e-3, 1e-5, 1e-7` where attainable (add `1e-9` for small high-accuracy tests only).

$$\mathcal S_p(\epsilon)=\frac{W_{\rm 2TDVP}(\epsilon)}{W_{\rm BUG,p}(\epsilon)},\qquad
\mathcal R_p(\epsilon)=\frac{D_{\rm work}^{\rm BUG,p}(\epsilon)}{D_{\rm work}^{\rm 2TDVP}(\epsilon)}.$$

For the rank ratio use the ranks of the configurations being compared (e.g. minimum-runtime configurations at matched error), and show separate rank–precision Pareto fronts when minimizing memory. A value of S above 1 favors BUG. Report the crossover at S=1 with the tested damping interval and error target, not a single supposedly universal damping threshold. Compare BUG orders directly as well as against 2TDVP.

## 3. Algorithmic validation and ablation (Figure 1)

Before physical benchmarks, demonstrate that each enrichment strategy is useful and reliable.

### 3.1 Randomized CBE stopping

For selected small XX/XXZ bond tensors and representative larger bonds, build the exact double-discarded response where feasible:

$$G_b=(I-P_L)X_b(I-P_R),\qquad E_{\rm DD}(k)=\frac{\|(I-B_kB_k^\dagger)G_b\|_F}{\|G_b\|_F}.$$

Compare exact DD-SVD, fixed-width/fixed-rank sketch, default `:rank_tail` (nominal width 8), and `:rank_adaptive` with independent holdout. Include near-product and entangled states and multiple time steps. Sweep sketch width (e.g. 4,8,16,32 where feasible), retained rank and tolerance. Record true residual, sector-normalized in-sample residual, independent holdout residual, selected rank, and cost. Handle zero DD norm separately.

**Plots:**

- Fig. 1(a): log residual versus retained rank, exact DD-SVD and randomized variants; draw tolerance in the same normalization as the plotted residual; mark chosen rank.
- Supplement: ratio of true error to sketch estimate and fraction of tolerance failures across bonds/seeds; randomized discovery cost versus exact DD-SVD cost. Test whether the default in-sample rule underestimates missing directions.

### 3.2 Residual-weighted Krylov stopping and ranking

Compare fixed-depth (e.g. 8) and adaptive Lanczos/Arnoldi, sequential enrichment and joint weighted-SVD ranking. For frozen local operators, compute exact/reference exponential actions on small local tensors. Record the residual-integral weight `w_m`, spatial score `eta_m=w_m||R_m||_F` (with the implementation's state/frontier amplitude normalization), actual error and retained spatial rank. Distinguish Krylov dimension m from new bond rank k_K. Include both Hermitian and damped/non-Hermitian generators from the classical benchmarks; use the correct Arnoldi recurrence when required.

- Fig. 1(b): residual weight, spatial score and actual exponential error versus Krylov depth, with stopping criterion and selected depth.
- Supplement: singular spectrum/tail of the weighted residual matrix and selected joint rank; compare cost versus actual missing spatial response.

### 3.3 Factorial ablation

Use a representative XX domain wall (N=32 or 64) and a stiff heat case. Tune to matched global accuracy and include:

| Arm | CBE | Krylov |
|---|---|---|
| A | Fixed rank | Fixed depth |
| B | Adaptive retained rank | Fixed depth |
| C | Fixed rank | Adaptive depth, sequential |
| D | Adaptive retained rank | Adaptive depth, sequential |
| E | Adaptive retained rank | Adaptive depth, jointly ranked |

Hold root order and other policies fixed for the ablation. If affordable, add exact DD and independent-holdout controls. Record H1 calls, H2 probe columns, accepted directions, working rank, wall time, and error.

- Fig. 1(c): grouped bars or dot plot of normalized wall time and operator work at matched error. Supplement with absolute counts, rank and memory. Do not pool unequal units into an unweighted count.

## 4. Quantum XX/XXZ: symmetry, higher order and rank efficiency (Figures 2–3)

### 4.1 Physical problem and simulations

Use open-boundary spin-1/2 XX, `H = J/2 sum_j (S_j^+ S_(j+1)^- + S_j^- S_(j+1)^+)`, J=1, with an even-length domain wall (left half up, right half down), total magnetization zero. Both algorithms use U(1). The independent Jordan–Wigner free-fermion reference gives local magnetization at all sizes. For state errors use an independently constructed Slater determinant overlap or exact diagonalization at feasible small N; do not assume the one-body correlation matrix alone gives the MPS state-vector error.

| Scan | Proposed values |
|---|---|
| Clean temporal-order test | N=12,16; T=2 or 5; h=0.2,0.1,0.05,0.025,0.0125,0.00625 (adjust T/h consistently) |
| Rank and timing | N=32,64,128; T=5,10; BUG p=1–4 and 2TDVP |
| Basis tolerance | 1e-3 to 1e-9, with order-scaled refinement and independent truncation/root tolerance checks |
| Rank ceilings | e.g. 32,64,128,256,512 where resources permit; record actual retained/working ranks and unmet criteria |
| Working cap policies | Default vs relaxed cap at selected points; show convergence is not an artifact of a restrictive cap |

Run a matched-error symmetry-on versus symmetry-off comparison for one small/medium chain, verifying identical physics and zero forbidden-sector weight. Record total S^z, norm and energy drift, storage savings and timing. For main timing curves compare symmetry-on BUG with symmetry-on TDVP; do not use an asymmetric symmetry advantage.

### 4.2 Higher-order closure validation

For small systems build the final frozen frame embedding E explicitly (diagnostics only), P=EE† and B=PAP with A=-iH. Measure initial state projection miss and exact outside-space action:

$$\delta_j=\frac{\|(I-P)AB^j\psi_n\|_2}{\|\psi_n\|_2},\quad j=0,\ldots,p-1.$$

For sufficient approximate order-p closure, check `delta_j = O(h^(p-j))` or directly compare the weighted integrated defect `sum_j h^(j+1) delta_j/(j+1)!` with local step error. Measure all degrees in the SAME final frame generation, before and after enrichment. Compare exact global diagnostics with sampled local indicators and the unchecked vs checked closure. Confirm state projection, root-solver and truncation errors are below the intended local error. Check both one-step order p+1 and fixed-T global order p. This is the direct test of the manuscript's mathematical mechanism.

### 4.3 Required plots

**Fig. 2 — Higher-order work–precision:**

- (a) Log–log global state error versus h; BUG p=1,2,3,4 and 2TDVP; fitted slopes and reference lines h^p; include error-floor and cap information.
- (b) Log–log error versus total wall time, with each point a fully specified run; Pareto fronts for all orders and 2TDVP. Indicate the fastest method at target errors, not an assumed order ranking.
- (c) Per-step wall time and maximum working rank versus BUG order at fixed h, supplemented by matched-error total runtime versus order (and step count). Distinguish fixed-step overhead from the benefit of fewer steps.
- Supplement: exact closure residual by degree before/after enrichment; one-step versus global convergence; symmetry conservation and seed robustness.

**Fig. 3 — Controlled bond growth and scaling:**

- (a) Retained and working rank versus time for BUG p=1–4 and 2TDVP at matched trajectory accuracy; optional inset of the exact magnetization profiles and errors.
- (b) Error versus peak retained rank and peak working rank (separate markers/panels); memory–precision curve in supplement. Identify tolerances and cap values.
- (c) Wall time versus N at fixed target error and T, with retained ranks and peak memory recorded. Explain any changing entanglement/rank regime rather than fitting a misleading universal scaling exponent.
- Supplement: bond profile versus position at selected times, added CBE/Krylov directions by bond, root width and timing breakdown across orders, symmetry-on/off comparison.

### 4.4 Additional interacting benchmark

Use XXZ with `H_XXZ=H_XX+J Delta sum_j S_j^z S_(j+1)^z`, Delta=0.5,1,2; choose a domain wall or Neel state (Neel is a useful extensive-entanglement stress test). Small N=12,16 with ED/Krylov reference, then N=32,64 with a separately converged reference. Repeat order, work–precision and rank–precision plots. A reduced version of this benchmark is strongly recommended: XX is integrable and unusually simple, so generality should not rest entirely on it. Optional extensions after core results: larger spin d or long-range couplings; keep them supplementary.

## 5. Classical linear dissipative benchmark: 2D heat equation (Figures 4–5)

### 5.1 Model, stiffness and initial conditions

Periodic square domain of fixed length L, N x N grid, spacing dx=L/N. The centered finite-difference generator is

$$\dot u=A u,\quad A=\nu(L_x\otimes I+I\otimes L_y),\quad A=A^\dagger\preceq0.$$

The Fourier eigenvalues are

$$\lambda_{k\ell}=-\frac{4\nu}{dx^2}[\sin^2(\pi k/N)+\sin^2(\pi\ell/N)],\qquad \Lambda=8\nu/dx^2$$

for even N. The independent semidiscrete reference is the exact Fourier multiplier `exp(t lambda_kl)` on the same initial grid. Test a smooth nonseparable multiscale field and a localized, sharper field with a reproducible formula; use the same physical functions as the grid is refined. Include a single Fourier mode only as an operator sanity test. Avoid a single separable Gaussian as the sole performance case. Record initial QTT fit error and whether initial data can be generated without allocating the full grid.

| Scan | Proposed values |
|---|---|
| Order test | N=32,64,128; nu=0.01,0.1; h halved until a clear temporal regime and error floor are observed |
| Dissipation scan | nu=0 (identity sanity test only), 1e-4,1e-3,1e-2,0.1,1; refine around measured crossover |
| Grid scaling | N=32,64,128,256,512,1024,2048, then larger powers of two if affordable |
| Step sizes | logarithmic/halving grid spanning roughly 1e-4 to 0.5, extended as needed so both algorithms have successful points; use h Lambda to guide stiffness coverage |
| Final time | e.g. T=1; common physical time for all methods; an additional fixed diffusion-time nu T/L^2 study can separate changing solution complexity from stiffness |
| Orders | BUG 1–4, 2TDVP, full-grid CN and other classical baselines below |

Monitor mass (zero Fourier mode), L2 norm decay, positivity if starting nonnegative (not guaranteed by low-rank projection), reference error, ranks, runtime and memory. Report when late-time relaxation makes the problem trivially constant. Use early-time snapshots and a separate multiscale case to avoid concluding that a speedup follows merely from the solution becoming simple.

### 5.2 Backward amplification and the dissipation crossover

For symmetric 2TDVP, the local backward stage has operator `exp(-h A_1,b / 2)` with A_1,b a Hermitian negative-semidefinite compression of A. Thus

$$1\leq\|e^{-h A_{1,b}/2}\|_2=e^{h\lambda_{\max}(-A_{1,b})/2}\leq e^{h\Lambda/2}.$$

The ideal forward BUG root satisfies `||exp(h A_0)||_2 <= 1`. The upper envelope is NOT the actual growth of the TDVP solution. Splitting stages can cancel, and actual vectors may have negligible overlap with extreme modes. Record separately:

1. Worst-case local operator amplification, from the projected spectral extremum (small exact matrices or reliable Ritz estimates, labeled as estimates).
2. Observed state amplification `||M_after||/||M_before||` at each backward stage and maximum across the trajectory; separately record forward-stage norms and whole-step norm drift.
3. Controlled perturbation test at a representative bond: propagate small perturbations through the backward stage and complete step, comparing local amplification with end-to-end sensitivity. Use several fixed seeds, a high-precision or tighter-tolerance reference where feasible, and identical perturbation scales.
4. Accuracy-constrained h_max, step count, cost per step, wall time and rank as functions of nu and N. Use the same initial field, T and target trajectory error for both integrators.

**Hypothesis:** at weak damping (small backward-stage amplification), 2TDVP can be faster because of lower basis-construction overhead. At stronger damping/stiffness, 2TDVP may need smaller steps or tighter local solves, while BUG can benefit from larger steps. Test this hypothesis; the crossing S=1 cannot be deduced from the amplification envelope alone. Report crossover bands or absence of crossover over the measured parameter range. Do not classify a method as unstable only because a local norm bound is large.

### 5.3 Full-grid classical implicit comparison

Use full-grid Crank–Nicolson (CN) on the SAME semidiscrete finite-difference problem:

$$ (I-hA/2)u_{n+1}=(I+hA/2)u_n.$$

For M=N^2 unknowns compare these realizations:

| Classical method | Purpose / fairness |
|---|---|
| Explicit dense-matrix CN factorization and repeated solves | Small-grid reference illustrating naive dense linear algebra cost; factor once per fixed h and reuse. Mark infeasible memory points, do not extrapolate them as measured timings. |
| Sparse direct CN (reused factorization) | Realistic conventional finite-difference baseline. Record factorization fill-in and setup separately. |
| Sparse/matrix-free iterative CN with preconditioning | Scalable implicit baseline; converge the linear residual well below the target time-discretization error. |
| FFT-diagonalized CN | Strongest simple structured CN baseline for this periodic constant-coefficient model; use Fourier multiplier `(1+h lambda/2)/(1-h lambda/2)` without assembling a matrix. |
| Full-grid backward Euler and/or L-stable Radau IIA | Stiff classical controls; CN is A-stable but not L-stable, so stiff modes can be poorly damped at large h. Include higher-order classical implicit reference if claiming an advantage over high-order classical methods. |
| Exact FFT semidiscrete evolution | Independent reference AND strong performance baseline; for a single requested time it needs only the initial FFT, multiplier and inverse FFT. Reuse spectral data for multiple snapshots. |

Use the same requested output times. If only final time is needed, do not force full-grid Fourier to take unnecessary steps. For QTT report both compressed-state-only timings and timings including output reconstruction at the required snapshots; full dense snapshots themselves cost O(M). For very large grids where exact dense reference is infeasible, use analytic Fourier-mode cases or independently converged smaller-grid references and a sampled error estimator with its uncertainty, clearly labeled as not full-grid error.

Complexity motivation (not a measured scaling result): dense M x M matrix storage is O(M^2), general dense factorization O(M^3), and triangular solves O(M^2) per step. But sparse stencils require O(M) storage before fill-in, and periodic FFT methods cost O(M log M) with O(M) storage. QTT state storage is `sum_j 2 chi_(j-1) chi_j`, at most O(chi^2 log M) for bounded ranks. BUG cost also depends on MPO ranks, stage work and actual QTT rank growth; do not claim logarithmic end-to-end scaling without measuring it. Be explicit whether dense full-grid refers to the state or the matrix.

### 5.4 Required plots

**Fig. 4 — Dissipative mechanism and crossover:**

- (a) Log–log field error versus h for all BUG orders, 2TDVP, CN and selected stiff controls at representative weak/strong nu. Show measured slopes and failure markers.
- (b) Log amplification versus h Lambda, analytical TDVP envelope `exp(h Lambda/2)`, measured local spectral estimate and observed vector amplification, BUG forward bound; use several N and nu. Separate operator norm and vector measurements by symbol/line style.
- (c) h_max versus nu or Lambda at fixed target error; optionally overlay grid refinement at fixed nu. Show step counts and successful ranges. Use actual admissible steps, not the envelope as a stability threshold.
- (d) Matched-accuracy speedup S versus nu, with horizontal line S=1; separate curves for BUG p=1–4 and at least two error targets. Report the crossing interval; optional 2D heatmap over (nu,N) indicating fastest method and speedup relative to 2TDVP. A weak-damping TDVP-winning region is a valuable result.

**Fig. 5 — Classical work–precision and grid scaling:**

- (a) Wall time versus relative error for BUG orders, 2TDVP, full-grid CN variants and stiff/high-order classical controls, with exact FFT performance marked separately. Use the same initial field and output times.
- (b) Wall time versus total grid points M=N^2 at a fixed target error and T; include setup-inclusive and warmed timing where relevant. Plot only measured feasible points; mark resource failures.
- (c) Peak memory and stored coefficients versus M, showing QTT state ranks and MPO ranks as inset or supplement. Include dense-state memory, sparse factors and FFT arrays, not only naive dense matrices.
- Supplement: rank versus time, rank versus error, snapshots against Fourier, mass/L2 drift, runtime decomposition and perturbation experiment. Show compression and error on both easy and nonseparable initial conditions.

## 6. Gross–Pitaevskii: conservative soliton sanity test, then nonlinear dissipative vortex shedding (Figures 6–7)

### 6.1 Equation and nonlinear integration

The repository implements the dimensionless equation

$$\partial_t\psi=(-i-\gamma)H[\psi,t]\psi,\qquad H[\psi,t]=-\tfrac12\nabla^2+V(t)-\mu+g|\psi|^2$$

(with optional trap and rotation, absent in the proposed benchmark). Do not replace this damping convention by `(i-gamma) d_t psi=H psi` without accounting for the different time scale. Rebuild the compressed density `rho_QTT=C(|psi|^2)` from the current stage field. Measure the nonlinear action error `|g| ||(rho_QTT-|psi|^2) psi||/||psi||` on small grids, density rank, MPO rank, and time for density construction.

The nonlinear QTT path in the inspected repository uses a predictor basis, implicit root stages solved by Newton–GMRES, and stage-state/vector-field basis corrections. For nonlinear order, inspect actual tableau order and verify temporal convergence; a frozen-density exponential or the autonomous linear frontier theorem is not sufficient. Record nonlinear/linear solver residuals, iteration counts, stage-state projection error and density compression accuracy. Default nonlinear tolerance scaling and correction rounds should be documented; compare a frozen-density ablation to show why the nonlinear treatment matters.

### 6.2 Mandatory conservative sanity test: traveling bright soliton

Start with gamma=0, g=-1, mu=0, no trap/rotation/paddle. In one spatial dimension, the focusing cubic GPE has the traveling bright soliton

$$\psi(x,t)=a\,\operatorname{sech}[a(x-x_0-vt)]\exp\{i[vx+(a^2-v^2)t/2+\phi_0]\}.$$

Use a=1, v=1 (or another declared nonzero velocity), x0=-8, phi0=0, domain [-32,32), T=16. This is an exact continuum solution on the real line. Use a sufficiently large periodic computational box so the tails remain negligible, and verify spatial/boundary error by grid/domain refinement. For the existing 2D QTT implementation use a y-independent embedding as a quasi-1D sanity test; do not call it a stable localized 2D bright soliton. It tests nonlinear propagation and phase but is intentionally easy in y. A genuinely nonseparable two-soliton/perturbed field is a supplementary stress test, not a prerequisite.

Proposed scan: Nx=256,512,1024,2048 (adjust to spatial accuracy); if using the 2D adapter choose a small y grid with uniform data; h=0.2,0.1,0.05,0.025,0.0125,0.00625; BUG p=2,3,4, consistent 2TDVP, lagged-density 2TDVP ablation, full-grid CN and split-step Fourier. Use an independent high-accuracy reference of the SAME semidiscrete problem to isolate temporal order; compare to the analytical soliton separately for continuum accuracy. If the repository lacks a native 1D path, implement or use the y-uniform fixture before the scan.

Monitor mass `N=int |psi|^2 dx`, energy `E=int (|psi_x|^2/2 + g|psi|^4/2) dx`, momentum, center position x0+vt, peak density a^2, width, complex-field/density errors and phase drift. Do not renormalize every real-time step to hide mass error. Compare normalized errors if appropriate but report conservation drift separately.

**Fig. 6 — Conservative nonlinear sanity and work–precision:**

- (a) Density profiles at t=0 and selected later times, overlaid with the analytical moving soliton; optionally show phase error and center/shape error inset.
- (b) Global semidiscrete field error versus h for all methods; measured convergence slopes. Add mass/energy drift in supplement.
- (c) Runtime versus error and retained/working rank versus error (two panels or inset); compare BUG orders, consistent 2TDVP and classical CN/split-step.
- Supplement: spatial convergence to continuum soliton; density compression action error; nonlinear stage convergence; lagged versus consistent TDVP.

### 6.3 Dissipative test: moving-paddle vortex shedding

Use the existing repository fixture in `benchmarks/QTTS/vortex_shedding.jl`: periodic 2D domain, initially homogeneous repulsive condensate relaxed around a stationary paddle, then swept and ramped off. The model is inspired by the moving-obstacle literature but the smoothed rectangular paddle is a custom engineering fixture, not an exact reproduction of a published experiment.

$$V_{\rm pad}(x,y,t)=a(t)b_x(x-x_p(t))b_y(y-y_c),\qquad b_\alpha(u)=\tfrac12[\tanh((u+w_\alpha/2)/s)-\tanh((u-w_\alpha/2)/s)].$$

The inspected benchmark defaults are L=64, N=256 per axis, g=1, mu=1, gamma=0.1, paddle height 10, speed 1.5, start x=-L/4, width_x=1, width_y=L/6, edge smoothness 0.5, y_c=0, stop time L/(3*1.5), ramp-down duration 2, T=12, imaginary-time initialization duration 2, maxdim=128, h=0.005,0.01,0.025,0.05,0.1 and dense RK4 reference h_ref=1e-3. Note: the default T=12 is BEFORE the nominal stop/ramp-down time (about 14.22 and 16.22). Extend T (e.g. 24 or 30) or explicitly change the paddle timing to test post-drive energy decay; preserve a common initial field. Do not describe the original T=12 run as showing post-drive relaxation.

| Scan | Proposed values |
|---|---|
| Small nonlinear/order validation | 32^2,64^2 with reference refinement; ensure the obstacle/core is spatially resolved or use a smooth nonlinear manufactured/soliton case instead |
| Vortex production | 128^2,256^2,512^2,1024^2 where resolved/affordable; start with 256^2 defaults |
| Damping crossover | gamma=0,0.005,0.01,0.025,0.05,0.1,0.2,0.5,1; refine near crossing; gamma=0 is conservative even with external driving |
| Time step | defaults above plus 0.2,0.5 if accurate/solvable, and smaller steps as required by stiffness |
| BUG order | p=2,3,4; use matching implicit root methods; verify actual observed order |
| Rank and tolerances | maxdim=64,128,256,512 as feasible; basis/truncation/stage/density tolerance scans |
| Baselines | 2TDVP with consistent nonlinear updates, lagged-density TDVP, split-dissipation TDVP, full-grid nonlinear CN and a strong classical stiff/spectral control |

Use an identical relaxed initial state for all methods and damping values unless a physical reason requires otherwise. Check that each grid resolves the healing length, paddle width and smoothed edges; keep physical parameters fixed under refinement. Reduce reference step or tighten independent integrator tolerances until error is demonstrably negligible. The time-dependent paddle has piecewise-smooth start/stop/ramp transitions: align time steps with switching times or restrict the clean order fit to a smooth interval, since time nonsmoothness can lower observed order. Do not fit high-order slopes through unresolved switching events.

### 6.4 Physical diagnostics and damping crossover

Record density, phase, signed vortex counts, particle number, kinetic/interaction/paddle energy, grand-canonical energy and external power. For the stated unnormalized damped flow:

$$\mathcal G=\int [\tfrac12|\nabla\psi|^2+V|\psi|^2+\tfrac g2|\psi|^4-\mu|\psi|^2]d^2x,$$
$$\frac{d\mathcal G}{dt}=-2\gamma\|H[\psi,t]\psi\|^2+P_{\rm ext},\qquad P_{\rm ext}=\int |\psi|^2\partial_t V\,d^2x.$$

Use the discrete quadrature and the same discrete H for the balance audit. Prefer the integrated defect `G(t)-G(0)+2 gamma integral ||H psi||^2 dt-integral P_ext dt` to a noisy numerical derivative. Verify convergence of its quadrature. After the drive is off, test monotonic grand-canonical energy to numerical tolerance; particle number is not generally conserved for this unnormalized dissipative equation. If using a normalized flow, derive the corresponding different balance rather than applying this formula unchanged.

Compute vortex winding with phase increments around plaquettes, calibrate the mask/window in PHYSICAL units across grids and check periodic boundary plaquettes. The inspected vortex-count code documents grid-dependent masking, so verify this diagnostic against visual/independent reference counts before claiming quantitative agreement. Report density and complex-field errors, not vortex counts alone.

For a frozen Hermitian H[psi,t], backward propagation under `(-i-gamma)H` has norm `exp(h gamma lambda_max(H_1)/2)` for a half-step (subject to any energy shifts used by the implementation). Unlike heat, H need not be positive semidefinite because of -mu and the state-dependent potential. Do not assert unconditional contractivity of the nonlinear root or full step. Measure actual substep growth and use the exact energy-balance diagnostic. For nonlinear/time-dependent local solves, label the frozen-spectrum quantity as a diagnostic, not an exact bound on the nonlinear map. Compare h_max and matched-error runtime as functions of gamma and grid size, allowing for different physical vortex regimes as gamma changes. Split-dissipation TDVP helps determine whether any advantage is specific to the backward dissipative stage.

### 6.5 Classical nonlinear implicit and spectral baselines

For the full-grid vector field `F(t,u)=(-i-gamma)H[u,t]u`, use nonlinear trapezoidal CN:

$$u_{n+1}=u_n+\tfrac h2[F(t_n,u_n)+F(t_{n+1},u_{n+1})].$$

Solve the nonlinear system accurately with Newton or Newton–Krylov (real-linear Jacobian acting on real/imaginary parts or doubled variables). The derivative includes the conjugate term `g psi^2 conj(delta_psi)` as well as `2g|psi|^2 delta_psi`; account for both. Compare a small dense direct Jacobian solve, and a scalable sparse/matrix-free Newton–GMRES with suitable preconditioner. Report linear/nonlinear iterations and setup/update costs; unlike linear heat CN, Jacobian changes cannot generally be factored once for the entire run. For gamma=0 also include a structure-preserving CN finite-difference variant if desired, and report its conservation properties separately from trapezoidal CN.

Include full-grid split-step Fourier for the conservative soliton (standard strong baseline) and a consistent damped splitting or a stiff high-order implicit/IMEX method for DGPE. If spectral spatial differentiation is used, report that comparison separately at matched continuum accuracy or use the discrete finite-difference Fourier symbol to keep the semidiscrete equation fixed. A converged small-step dense RK4 solution is the reference, not necessarily the best classical performance baseline. Test increasing grids at fixed target accuracy, report where full-grid methods remain faster and where QTT compression reduces the time/memory cost.

### 6.6 Required plots

**Fig. 7 — Nonlinear dissipative dynamics and crossover:**

- (a) Density and phase maps at selected times, BUG/consistent 2TDVP/full-grid reference with shared density color limits and cyclic phase scale; include vortex locations and an error-map inset. Include a post-drive snapshot only if T actually extends past ramp-down.
- (b) Relative field/density error versus h, BUG orders 2–4 and nonlinear baselines, with measured slopes in a smooth interval.
- (c) State and density QTT rank versus time, including peak working rank; supplement with rank–precision and memory–precision curves.
- (d) Runtime versus error for BUG orders, TDVP variants, nonlinear CN and strong classical competitor. Show matched-error speedup versus gamma in a separate panel or companion figure, with S=1 line and crossover interval. Include h_max versus gamma and backward amplification measurements in supplement if main layout is too crowded.
- Supplement: grand-canonical energy, integrated balance defect, particle number, vortex populations, density/MPO rank, nonlinear iterations, timing breakdown and grid-size scaling of runtime and memory at matched error. Include reference-refinement, gamma=0 comparison and failed runs.

## 7. Higher-order BUG versus itself: cost of additional order

For each problem, record per-step cost C_p(h), maximum working rank and retained rank, number of extra closure sweeps or nonlinear corrections, and total step count. The approximate asymptotic model `E_p ~ a_p h^p` gives

$$W_p(\epsilon)\approx T C_p (a_p/\epsilon)^{1/p}$$

only if per-step cost is approximately constant in the relevant h regime. Use this as an explanation, not a fit imposed on measured data. In reality C_p and rank may depend strongly on h, gamma/nu and target error.

Cross-order figures/tables (may be folded into Figs. 2,4,7): fixed-h per-step time, working rank and memory versus p; matched-error total runtime, step count and peak rank versus p; Pareto fronts error versus runtime and rank; map of fastest BUG order versus target error and damping. Explain when higher order costs more without sufficient error benefit, and when its larger allowable step compensates for that overhead. Include 2TDVP as an external baseline and CN/classical high-order schemes for PDEs.

## 8. Paper-ready figure inventory and execution checklist

Use consistent colors/markers for method/order in every figure, log scales for error and cost, reference slopes only on convergence panels, and no plot titles (captions carry the explanation). Use 1x3 panels where sensible, 2x2 for crossover studies; consolidate panels into single-column or two-column PRB figures according to legibility. No illustrative values in the final data figures.

| Figure | Panels / main message | Required simulations |
|---|---|---|
| 1 | DD residual vs rank; Krylov residual vs depth; matched-error ablation cost | Exact-small DD, randomized seed checks, fixed/adaptive/ranked controls |
| 2 | XX time order; work–precision; order vs internal cost | Clean p=1–4 convergence and warmed timings |
| 3 | XX retained/working ranks vs time; rank–precision; N scaling | Symmetric domain wall, larger chains, interacting XXZ check |
| 4 | Heat temporal error; backward amplification; h_max; damping crossover | nu and N sweeps, perturbation test, matched error across orders |
| 5 | Heat classical work–precision; grid runtime scaling; memory scaling | CN dense/sparse/FFT, stiff controls, exact FFT, QTT at large M |
| 6 | Conservative GPE soliton; temporal order; work/rank–precision | gamma=0 analytic and refined semidiscrete reference |
| 7 | DGPE vortex fields; temporal order; ranks; runtime and gamma crossover | Nonlinear stage validation, damping/grid scans, consistent TDVP and classical solvers |

Priority and completion gates (tick only after inspecting data):

- [ ] P0: Validate operators, reference accuracy, norms, symmetry blocks and baseline time order; standardize reproducible logging.
- [ ] P1: XX local ablation, exact frontier closure and clean temporal orders; obtain rank and timing Pareto fronts for all BUG orders and 2TDVP.
- [ ] P1: Heat order and stiffness sweeps, measured amplification and damping crossover; report cases where TDVP wins as well as BUG wins.
- [ ] P1: Heat full-grid implicit/FFT comparisons and grid scaling, including memory and output cost.
- [ ] P1: Conservative soliton sanity, spatial/temporal separation, conservation and consistent nonlinear baseline.
- [ ] P1: DGPE stage order, vortex dynamics, energy balance and damping crossover; obtain nonlinear classical work–precision/grid scaling.
- [ ] P2: Interacting XXZ replication and symmetry-on/off storage/timing check; if not complete, qualify quantum generality.
- [ ] P2: Optional parallel scaling, larger physical d/long-range couplings, sensitivity to sketch width, work caps and closure checks.
- [ ] Final: regenerate all plots from raw data; produce tables of observed slopes, matched-error speedups, rank/memory ratios and crossover intervals with uncertainties; list failures and limitations.

### Minimal raw data schema

One run-level record per configuration, plus per-step/per-bond records keyed by `run_id`:

`model, commit, method, order, root_method, symmetry, N_x, N_y, chain_N, T, h, nu, gamma, g, mu, initial_state_id, seed, basis_tol, trunc_tol, root_tol, density_tol, stage_tol, closure_checks, expansion_mode, sketch_width, krylov_rank_tol, workcap, maxdim, threads, reference_id, reference_error_estimate, completed, tolerance_met, failure_reason, error_final, error_max, state_norm_drift, energy_balance_error, max_retained_rank, max_working_rank, max_mpo_rank, max_density_rank, peak_memory_bytes, H1_calls, H2_calls, probe_columns, H0_calls, n_steps, max_backward_amplification, setup_seconds, wall_seconds, timing_breakdown`.

Include model-specific physical observables, stage residuals and per-bond records as separate tables. Store physical units/nondimensionalization, actual step sequence, code command and hardware metadata. Publish plot-generation scripts alongside data.

## 9. Interpretation and limits of the claims

The most convincing combined evidence is (i) observed higher-order scaling tied to measured frontier closure, (ii) work–precision and rank–precision Pareto fronts, (iii) damping-dependent crossover tied to measured backward-stage amplification and h_max, and (iv) high-resolution QTT memory/runtime scaling against credible full-grid competitors. If a method loses in some regime, show it. A negative result is scientifically useful and delineates applicability.

For heat, exact FFT evolution is exceptionally strong; a QTT advantage in memory at very large M may not imply a runtime advantage at modest sizes. For nonlinear GPE, the expensive state-dependent operation and nontrivial spatial structure are a more demanding practical test. Do not generalize a heat speedup to arbitrary dissipative operators or claim verified nonlinear order solely from a root tableau. No dissipative quantum-system conclusions are to be drawn from these benchmarks alone.

## 10. Repository anchors and literature for implementation

Implementation anchors inspected in the discussion (re-pin to the exact commit used for production runs):

- [BUG repository](https://github.com/madhavmen/BondUpdateGalerkin): `src/BUG/Randomised/`, `src/BUG/Core/RankAdaptation/`, `src/BUG/Core/Sweeps/frontier_closure.jl`.
- [GPE model](https://github.com/madhavmen/BondUpdateGalerkin/blob/main/src/QTTS/Models/GrossPitaevskii/gross_pitaevskii.jl): damping convention, nonlinear density and Jacobian.
- [Nonlinear QTT step](https://github.com/madhavmen/BondUpdateGalerkin/blob/main/src/QTTS/Tooling/nonlinear_step.jl): stage solve and basis correction.
- [Vortex shedding benchmark](https://github.com/madhavmen/BondUpdateGalerkin/blob/main/benchmarks/QTTS/vortex_shedding.jl): default parameters, reference and output fields.
- [TDVP baseline](https://github.com/madhavmen/BondUpdateGalerkin/blob/main/src/Baselines/TDVP/qtt_tdvp.jl): QTT TDVP and split-dissipation control.

Relevant papers (retain the existing manuscript bibliography for BUG, CBE, Krylov and QTT):

- Haegeman et al., *Unifying time evolution and optimization with matrix product states*, Phys. Rev. B 94, 165116 (2016), https://doi.org/10.1103/PhysRevB.94.165116.
- Antal et al., *Transport in the XX chain at zero temperature: Emergence of flat magnetization profiles*, Phys. Rev. E 59, 4912 (1999), https://doi.org/10.1103/PhysRevE.59.4912.
- Antoine, Bao and Besse, *Computational methods for the dynamics of the nonlinear Schrödinger/Gross–Pitaevskii equations*, Comput. Phys. Commun. 184, 2621–2633 (2013), https://doi.org/10.1016/j.cpc.2013.07.012. Useful for soliton tests, conservation and classical finite-difference/splitting baselines.
- Bao and Cai, *Mathematical theory and numerical methods for Bose–Einstein condensation*, Kinetic and Related Models 6, 1–135 (2013), https://doi.org/10.3934/krm.2013.6.1.
- Choi, Morgan and Burnett, *Phenomenological damping in trapped atomic Bose–Einstein condensates*, Phys. Rev. A 57, 4057 (1998), https://doi.org/10.1103/PhysRevA.57.4057.
- Sasaki, Suzuki and Saito, *Bénard–von Kármán vortex street in a Bose–Einstein condensate*, Phys. Rev. Lett. 104, 150404 (2010), https://doi.org/10.1103/PhysRevLett.104.150404. Physical motivation, not the exact paddle geometry used here.

**Status:** This is a proposed validation and plotting plan. No new benchmark runs were executed in producing it. The proposed parameter ranges are starting points for pilot refinement; the actual crossover, observed orders, rank growth, timing and feasibility must be established by the measured results.
