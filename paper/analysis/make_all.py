"""Regenerate every paper figure whose data is present, then write the figure index figures/README.md.

Usage: python make_all.py            (from paper/analysis; each step is skipped when its data root is absent)

The index lists every planned panel (plan §8) per figure folder: file, what it shows, the job that
produces its data, and whether it is present yet.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import style

ANALYSIS = Path(__file__).resolve().parent
DATA = ANALYSIS.parent / "data"

# (script and arguments, data root that must exist). Fit times: before the paddle stop (box / 4.5),
# plan §6.3 "do not fit high-order slopes through unresolved switching events".
STEPS = [
    (["fig1ab_stopping.py", str(DATA / "fig1ab")], DATA / "fig1ab"),
    (["fig2a_xx_order.py"], DATA / "fig2" / "xx_order"),
    (["fig3_scans.py"], DATA / "fig3" / "accuracy"),
    (["fig4a_heat_order.py"], DATA / "fig4" / "heat_order"),
    (["fig4b_amplification.py", str(DATA / "fig4" / "amplification")], DATA / "fig4" / "amplification"),
    # timed runs (BUG2 vs TDVP2 + classical) and the BUG3/4 order-scaling runs (USER 12-03) in one figure
    (["fig6_soliton.py", f'{DATA / "timing" / "fig6"},{DATA / "order" / "fig6"}'], DATA / "timing" / "fig6"),
    (["fig7_vortex.py", str(DATA / "fig7" / "validation"), "3.0"], DATA / "fig7" / "validation"),   # box 16: stop 3.6
    (["fig7_vortex.py", f'{DATA / "timing" / "fig7"},{DATA / "order" / "fig7"}', "14.0"], DATA / "timing" / "fig7"),  # box 64: stop 14.2
    (["work_precision.py", "ablation", str(DATA / "timing" / "fig1c")], DATA / "timing" / "fig1c"),
    (["work_precision.py", "xx", str(DATA / "timing" / "fig2wp")], DATA / "timing" / "fig2wp"),
    (["work_precision.py", "heat", str(DATA / "timing" / "fig45")], DATA / "timing" / "fig45"),
    (["work_precision.py", "grid", str(DATA / "timing" / "fig5grid"), "1e-6"], DATA / "timing" / "fig5grid"),
]

# (figure, glob relative to the figure folder, what it shows, the job(s) behind it)
CATALOG = [
    (1, "fig1a_cbe_stop_*", "(a) randomised CBE stop: exact DD-SVD residual vs rank, every variant's chosen rank and TRUE residual, tolerances in the same normalisation; one file per sampled case", "pf1ab tasks 0-2"),
    (1, "fig1b_krylov_stop_*", "(b) residual-weighted Krylov stop: score vs actual local error (total and outside the frame) vs depth, engine stop depths dotted", "pf1ab task 3"),
    (1, "fig1c_ablation", "(c) matched-error cost of the CBE x Krylov factorial arms A-E (+ exact DD, rank_tail)", "pf1c (timing)"),
    (2, "fig2a_xx_order", "(a) XX global error vs h, BUG p = 1-4 and TDVP2, fitted slopes", "pf2order"),
    (2, "fig2b_xx_work_precision", "(b) error vs wall time, Pareto fronts per method", "pf2wp (timing)"),
    (2, "fig2c_cost_of_order", "(c) per-step wall and working rank vs order at fixed h; matched-error runtime vs order", "pf2wp (timing)"),
    (2, "supplement/fig2a_order_ablation", "observed order under Krylov-stage ablations (default / sequential / fixed depth / checked closure)", "pf2abl"),
    (2, "supplement/fig2_closure_residuals_*", "closure residual delta_j by degree (default vs checked) and one-step error vs h, per case", "pf1ab tasks 4-7"),
    (3, "fig3_xx_ranks_and_scaling", "(a) retained/working rank vs time, (b) error vs peak rank, (c) wall vs N at fixed error", "pf2wp (timing)"),
    (3, "supplement/fig3_ceiling_and_tolerance_scans", "error vs rank ceiling, vs tol_basis, vs tol_trunc", "pf3acc tasks 0, 2, 3"),
    (3, "supplement/fig3_xxz_orders", "XXZ order test, Delta = 0.5 / 1 / 2, N = 12 / 16 (sector ED) and 32 (converged TDVP2 reference)", "pf3acc tasks 6-8"),
    (4, "fig4a_heat_order", "(a) heat field error vs h, BUG p = 1-4, TDVP2, CN and stiff controls, weak / strong nu", "pf4order, pf4ordc"),
    (4, "supplement/fig4a_heat_order_all_grids", "heat order test on every grid N = 32 ... 512", "pf4order, pf4ordc"),
    (4, "fig4b_amplification", "(b) TDVP2 backward-stage operator / vector amplification vs Lambda h, envelope, BUG bound; perturbation test", "pf4amp"),
    (4, "fig4cd_heat_crossover", "(c) h_max vs nu, (d) matched-accuracy speedup vs nu with the S = 1 line", "pf45 (timing)"),
    (5, "fig5a_heat_work_precision", "(a) wall vs error: BUG, TDVP2, full-grid CN variants, stiff controls, exact FFT", "pf45 (timing)"),
    (5, "fig5bc_heat_grid_scaling", "(b) wall vs M = N^2 at fixed error, (c) peak memory / stored coefficients vs M; N <= 256, N = 512 hollow (BUG root unconverged beyond Lambda*h ~ 35)", "pf5grid (timing)"),
    (6, "fig6_soliton", "(a) density profiles vs the analytic soliton, (b) error vs h, (c) wall and rank vs error", "pf6 (timing)"),
    (6, "supplement/fig6_soliton_conservation", "mass / energy drift, spatial convergence, density action error", "pf6 (timing)"),
    (7, "fig7a_maps_*", "(a) density / phase / error maps, reference and mapped methods", "pf7 (timing)"),
    (7, "fig7bcd_*", "(b) error vs h at the order-fit time, (c) QTT ranks vs time, (d) wall vs error; one file per grid and gamma", "pf7 (timing)"),
    (7, "supplement/fig7_balance_*", "integrated grand-canonical balance defect and G(t) per method", "pf7 (timing)"),
    (7, "validation_small_grids/fig7a_maps_*", "small-grid validation maps (2^5 / 2^6, box 16)", "pf7val"),
    (7, "validation_small_grids/fig7bcd_*", "small-grid validation: order (fit before the paddle stop), ranks, cost", "pf7val"),
    (7, "validation_small_grids/supplement/fig7_balance_*", "small-grid validation balance ledgers", "pf7val"),
]


def run_steps():
    for arguments, root in STEPS:
        if not root.exists():
            print(f"skip   {' '.join(arguments[:2])}  (no {root.relative_to(DATA.parent)})")
            continue
        result = subprocess.run([sys.executable, *arguments], cwd=ANALYSIS, capture_output=True, text=True)
        status = "ok    " if result.returncode == 0 else "FAILED"
        print(f"{status} {' '.join(Path(argument).name for argument in arguments)}")
        if result.returncode != 0:
            print(result.stderr[-2000:])


def write_index():
    figures = style.output_dir("figures")
    lines = ["# Figures", "",
             "Generated by `analysis/make_all.py`; one folder per paper figure (plan §8), supplementary panels in",
             "`supplement/`, the Fig. 7 small-grid validation in `validation_small_grids/`. Every figure exists",
             "as `.pdf` (for the paper) and `.png` (for viewing). The numbers behind each panel are in `../tables/`.", ""]
    for number, folder in style.FIGURE_FOLDERS.items():
        lines += [f"## {folder}", "", "| status | panel | file(s) | data from |", "|---|---|---|---|"]
        for figure, pattern, description, job in CATALOG:
            if figure != number:
                continue
            matches = sorted((figures / folder).glob(pattern + ".png"))
            links = "<br>".join(f"[{path.stem}]({folder}/{path.relative_to(figures / folder).as_posix()})" for path in matches)
            status = "done" if matches else "pending"
            lines.append(f"| {status} | {description} | {links or '—'} | {job} |")
        lines.append("")
    (figures / "README.md").write_text("\n".join(lines), encoding="utf8")
    print(f"index  {figures / 'README.md'}")


if __name__ == "__main__":
    run_steps()
    write_index()
