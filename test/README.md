# `test/`

`Pkg.test()` runs `runtests.jl`, which includes every test file in its own module (helpers of one
file cannot leak into another) and prints each file's wall time as `TESTFILE-TIME`. Keep the total
near five minutes. `Pkg.test(test_args = ["aqua-full"])` runs only the full Aqua checks.

The folders mirror `src/`: the tests of `src/X/Y/file.jl` live in `test/X/Y/`. Every test grades
against an independent reference (dense, analytic, free-fermion, manufactured or a frozen run),
never against the code under test.

## Layout

| folder | file | what it checks |
|---|---|---|
| `BUG/Core/TensorNetworks/` | `test_symmetric_mps.jl` | The `SymMPS` container and its canonical form. |
| | `test_oplus_direct.jl` | Telum's vector `oplus` without stored w-matrices (U(1), none): the direct per-sector fill equals the padded sum exactly. |
| | `test_sector_qr.jl` | The step's factorisation (`factorization`, USER: rank-revealing QR only): resolution per symmetry and refusals; `_qr_split` lossless with exact tails (U(1), none); the SVD split outside a step bit for bit; `canonical!` and `truncate_recursive!` under the QR against the dense state; the polar frame's QR form; the trajectory coefficients' Gram; the XX domain wall and Neel quench (orders 1, 2) against dense `exp(-i t H)`, the QR no less accurate than the SVD. |
| | `test_svd_rank_rule.jl` | Telum's `svd(...; rank_rule)` (U(1), none): the rank decided inside one SVD equals the second SVD at `Nkeep` = that rank, factors and lists exactly. |
| | `test_sectors.jl` | Reachable sectors, and that `K1` lies inside `U0`'s range after `P_perp`. |
| | `test_fusion_cache.jl` | The fusion-basis memo: a hit returns exactly what a miss computes, the tag and the symmetry mode are part of the key, the memo stays inside its element budget. |
| | `test_mpo.jl` | An on-site MPO and the exact MPO-MPS product, with and without U(1). |
| `BUG/Core/Sweeps/` | `test_frames.jl` | The canonical two-site bond snapshot `BondFrame`. |
| | `test_frontier_compression.jl` | `frontier_tol`: compressed closure frontiers. |
| | `test_polar_frame_su2.jl` | The closure's polar frame under SU(2) (stored unit singular value `sqrt(2j + 1)`): `polar(2A) = A` for SU(2) and U(1) isometries; one SU(2) Heisenberg BUG step (orders 2, 3) keeps the norm and energy and matches a sub-stepped SU(2) TDVP2 step. |
| `BUG/Core/Interfaces/` | `test_state_conformance.jl` | The state contract, one suite for every state type and symmetry (QTT fields included). |
| `BUG/Core/LocalSolvers/` | `test_krylov.jl` | The Krylov exponential and the root methods' stability functions; Gram-Schmidt in one sum (`_minus_combination`) against the pairwise sum, and CGS2; `tensor_inner`'s block dot (`Telum._dot_aligned`) against the contraction (U(1), none). |
| | `test_krylov_weights.jl` | The Krylov stopping weights against a dense exponential; the root's guarded tail; `_tridiag_eigen`; the propagated weight (`krylov_weight = :propagated`): exact on a unitary step, optimistic on a stiff heat Laplacian. |
| `BUG/Core/RankAdaptation/` | `test_basis_budget.jl` | The budget object, the allocation, the work ceiling, the ledger, and refusal of retired keywords. |
| | `test_bond_work_ceiling.jl` | `work_ceiling_rule = :bond` (default, factor 1.2), the former 2 d D_b and `:maxdim`, and `bond_ceiling_factor`. |
| | `test_local_lanczos.jl` | The Lanczos and Arnoldi chains against a dense exponential; a fixed depth never claims a missed tolerance; an Arnoldi chain whose space grows while it runs (`rebase`) stays orthonormal. |
| | `test_krylov_defaults.jl` | `DDQRExpansion`'s defaults, `krylov_mode = :auto` resolved from `hermitian`, `krylov_weight` validated, `_krylov_stop`, and the defaults reaching the step (`:propagated` bitwise on XX). |
| | `test_krylov_ranked.jl` | `krylov_rank_tol`: ranked against sequential Krylov directions at order 2 and 3. |
| | `test_krylov_trajectory.jl` | `krylov_candidates` / `krylov_frontier_candidates = :trajectory`: the chains' Hessenberg, the trajectory Gram against its closed form (stiff heat relative and absolute, unitary), the candidates, a stiff 1D heat frame against the chain's, the knob's validation, U(1) XX (`:chain` bitwise the default) and a stiff no-symmetry QTT heat step against the exact solution (a non-binding ceiling, and the default one that binds). |
| | `test_krylov_cbe.jl` | The chain on the CBE-augmented bond (`krylov_partner`) and the per-direction / batched CBE of its directions (`krylov_cbe`, `krylov_cbe_batch`, stacked or mixed `krylov_cbe_sketch`): off by default, the mixed sketch's column weights, dense XX at order 1 against the standard chain's order-1 floor (the per-direction CBE also fed forward into the chain, `krylov_cbe_forward`, whose chains must move into the grown space, `n_rebase`; the per-direction, fed-forward and mixed batched CBE also under `krylov_rank_tol`), and the driven-dissipative XX MPDO trace. |
| `BUG/Randomised/` | `test_expansion.jl` | Test A on singular-value lists, and the DD-QR expansion on a two-spin entangling step. |
| | `test_rrqr_tail.jl` | `rank_selection = :rrqr`: the default `:auto` resolved per symmetry, the cross-sector tail rule on plain row weights, the pivoted-QR tail as the exact residual, the ranked candidates of any rank (`_ranked_bases`: exactly that many orthonormal directions, residual falling with the rank, never below the SVD's), and the XX step against dense `exp(-i t H)` (U(1) and no symmetry; `:rank_tail`, `:rank_adaptive`, `:fixed` and the `:adaptive` controller's `cap_selection = :ranked`, each no less accurate than `:svd`) and free fermions. |
| `BUG/TimeEvolution/` | `test_step_keep_states.jl` | Kept states (`keep_states`, `keep_tols`) and frames-only builds. |
| | `test_step_gauge_centre.jl` | A QTT heat step from every gauge centre equals the centre-1 step (the projection check's split legs). |
| | `test_parallel_half_sweeps.jl` | Parallel half-sweeps equal serial ones (order 1 and 2). |
| | `test_fixtures_b155550.jl` | Regression against the frozen runs in `fixtures/b155550/` (XX chain under U(1) and without symmetry). |
| | `test_stage_solvers.jl` | The implicit Runge-Kutta stage solver in the root space, GMRES variants included. |
| `BUG/ITE/` | `test_schedules.jl` | The imaginary-time schedules. |
| `QMB/ClosedSystem/` | `test_xx.jl` | The U(1) XX models at spin 1/2 and spin 3. |
| | `test_z2_ising.jl` | The Z2 Ising local space, states and the analytic energy. |
| | `test_tfim.jl` | The TFIM MPO against a dense TFIM, both symmetries, refusals. |
| | `test_oat.jl` | One-axis twisting: the MPO against `pair_mpo` and the dense operator. |
| `QMB/Observables/` | `test_local_observables.jl` | Site expectation values and the `S^z` observables. |
| `QMB/OpenSystem/MPDO/` | `test_liouville.jl` | Vectorisation, the Lindblad MPO against the dense Liouvillian, trace, Hermiticity and positivity through BUG steps. |
| `QMB/OpenSystem/MCWF/` | `test_quantum_jumps.jl` | The quantum-jump engine on a 4-site chain against dense operators. |
| `QTTS/Tooling/` | `test_grid.jl` | Bit orderings and grids round-trip in every layout. |
| | `test_cores.jl` | Sampled functions, separable embedding, the round trip through `SymMPS`. |
| | `test_operators.jl` | TT operators against dense ones in both layouts; the BUG MPO applies the same matrix. |
| | `test_derivatives.jl` | Derivative MPOs and 2D assembly against dense stencils; boundary-stencil convergence. |
| | `test_nonlinear_step.jl` | `qtt_bug_step!`: convergence on an exact nonlinear solution, tolerances, solver routing, the frozen Heston and GP runs, and the Heston step's rational root and Newton stages against the dense Radau IIA(2) step. |
| `QTTS/Models/Heston/` | `test_heston.jl` | The Heston generator against dense, mass conservation, a manufactured affine solution, the BUG step against the dense exponential. |
| `QTTS/Models/GrossPitaevskii/` | `test_gross_pitaevskii.jl` | The GP right-hand side on QTT against dense. |
| `Baselines/` | `test_baselines.jl` | TDVP2 on the XX chain against its frozen run and free fermions; a QTT TDVP2 step against the dense exponential. |
| `quality/` | `import_boundaries.jl` | Module boundaries: no forbidden module references, `BUG/Core` uses no higher-layer name, baselines never run a BUG step. |
| | `aqua.jl` | Package hygiene with Aqua (undefined exports, ambiguities, compat, piracy). |

## Shared helpers (`common/`)

Included by the test files that need them; test-side only, never reachable from `src/`.

| file | contents |
|---|---|
| `dense_reference.jl` | Dense `2^L` Hamiltonians and states (`dense_heisenberg`, `dense_state`, `dense_exact_propagate`, long-range chains) for small chains. |
| `free_fermion.jl` | The analytic XX reference via Jordan-Wigner (`xx_free_fermion_sz` and friends). |
| `free_fermion_open.jl` | Open-system free-fermion references: the time-dependent Lyapunov solution and the TFIM BdG reference. |
| `liouville_fixtures.jl` | Dense Liouvillians and the XX / Bose-Hubbard Lindblad models of the MPDO tests. |
| `qtt_fixtures.jl` | Grid re-indexing, random TTs, dense stencils and the Heston grid for the QTT tests. |

## Frozen runs (`fixtures/`)

`fixtures/b155550/` holds JSON trajectories frozen from BUG-Julia `b155550`; its README records how
they were made and the tolerances they are compared at.
