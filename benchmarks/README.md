# Benchmarks

Maintained drivers that call the public API, run without a cluster, and write results only to the
directory they are given. Timings exclude compilation (a warm-up run first) and report a median of
repeats; record the machine and thread count with every result and compare only like with like.

| Script | Measures | Compares |
|---|---|---|
| `QMB/ClosedSystem/xx_bug_vs_tdvp2.jl` | error against free fermions, rank and time on the XX chain | BUG order 2 and two-site TDVP, one per-cut truncation rule |
| `QMB/ClosedSystem/xx_higher_order_cost.jl` | per (order, dt): step time by component and by closure frontier, frame and bond widths against the exact free-fermion chi, error on the XX domain wall | BUG orders 1-4 (and TDVP2), growth-control knobs |
| `kernels/step_scaling.jl` | median time and allocations of one step against chi | BUG order 2 and two-site TDVP at the same chi |
| `QTTS/ordering_ranks.jl` | rank and error of a nonlinear GP run | grouped and interleaved QTT orderings |
| `QTTS/vortex_shedding.jl` | GP vortex shedding behind a paddle: observables, vortex charges, rank, error against dense RK4 | BUG p = 2/3/4, TDVP2 (lagged, consistent), split-dissipation TDVP |
| `QTTS/gp_dissipation_bug_vs_tdvp2.jl` | the same shedding problem per damping gamma: error and bond growth, observables against dense RK4, TDVP2 steps to match BUG at h = 0.1 | BUG p = 1 (frozen density) and 2, a TDVP2 step ladder |
| `QTTS/heat_parity_bug_vs_tdvp2.jl` | 1D heat equation on reflection-charge (Z2) QTT states: TDVP2 steps to match BUG at dt = 0.1 per viscosity | BUG p = 1 and 2 (Z2 and no-symmetry control), a TDVP2 step ladder |
| `QTTS/heat2d_bug_vs_tdvp2.jl` | 2D heat equation (no symmetry) against the exact solution per diffusivity: error, wall, bond growth, frame width per basis stage | BUG p = 1-4 at one step, a TDVP2 step ladder with its own truncation and local Krylov tolerance |
| `matched_accuracy.py` | the error-vs-wall front of each method and, for every BUG run, the cheapest TDVP2 run at an equal or lower error, from the tables of `heat2d_bug_vs_tdvp2.jl` or `xx_higher_order_cost.jl` run directories | BUG and TDVP2 at matched accuracy, every setting of each counted |

`QTTS/common.jl` holds the shared CSV writer, the independent sparse finite-difference
references and the shedding fixture (`gp_shedding_problem`). `QTTS/plot_gp_dissipation.py
<out>` plots the gamma runs (error and bond growth, observables, matched accuracy). Run times are
not yet recorded.

At small sizes (a few minutes in all; `out` is any results directory):

```bash
out=/tmp/benchmarks
julia --project benchmarks/QMB/ClosedSystem/xx_bug_vs_tdvp2.jl "$out" 12 20
julia --project benchmarks/kernels/step_scaling.jl "$out" 16 "8,16"
OR_OUT="$out" OR_N=4 OR_T=0.4 julia --project benchmarks/QTTS/ordering_ranks.jl
VS_OUT="$out" VS_N=5 VS_BOX=16 VS_T=1 VS_SNAP=0.5 VS_HS=0.05 VS_ORDERS=2 VS_RELAX=0.5 VS_REFDT=1e-3 \n    julia --project benchmarks/QTTS/vortex_shedding.jl
GD_OUT="$out" GD_N=6 GD_T=1 GD_SNAP=0.5 GD_GAMMAS=0,1 GD_TDVP_HS=0.1,0.05 GD_RELAX=0.5 \
    julia -t 2 --project benchmarks/QTTS/gp_dissipation_bug_vs_tdvp2.jl
python benchmarks/QTTS/plot_gp_dissipation.py "$out"
```
