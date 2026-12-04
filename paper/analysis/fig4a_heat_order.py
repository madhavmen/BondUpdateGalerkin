"""Fig. 4(a): field error at T = 1 versus h on the 2D heat equation (plan §5.4), BUG p = 1-4, TDVP2 and
the full-grid stiff controls, against the exact Fourier semidiscrete reference.

Main figure: N = 256 at nu = 0.01 and 0.1 (the compressed regime: QTT rank below the full rank; at
N = 32 the QTT is full rank and every method is exact, an exactness check only). Supplement: every
measured (N, nu). The CN realisations (FFT, sparse LU, CG, dense) apply the same rational function
and agree to roundoff, so CN is drawn once (cn_fft) and its cost differences belong to Fig. 5; exact
FFT is the reference itself. Each panel states Lambda = 8 nu / dx^2 (dx = 2 / N): stiffness is read
as Lambda h. TDVP2 points beyond its divergence are absent (no finite error), not hidden.

Data: data/fig4/heat_order/N*_nu*/{qtt,qtt_tdvp2_rerun,classical} (pf4order 18365279, pf4ordc 18365678).
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paper_tables
import style

PAPER = Path(__file__).resolve().parent.parent
DATA = PAPER / "data" / "fig4" / "heat_order"
CLASSICAL_SHOWN = ["cn_fft", "be_sparse", "radau5_sparse"]


def case_runs(case_dir: Path) -> pd.DataFrame:
    run_dirs = [case_dir / name for name in ("qtt", "qtt_tdvp2_rerun", "classical")]
    frames = [paper_tables.read_runs(directory) for directory in run_dirs if (directory / "runs.csv").exists()]
    runs = pd.concat(frames, ignore_index=True)
    runs["error_final"] = pd.to_numeric(runs["error_final"], errors="coerce")
    return runs


def stiffness(case_name: str) -> tuple[int, float, float]:
    grid, nu = re.match(r"N(\d+)_nu([\d.e-]+)", case_name).groups()
    grid, nu = int(grid), float(nu)
    return grid, nu, 8 * nu / (2.0 / grid) ** 2


def draw(axis, runs: pd.DataFrame, slope_rows: list, case: str):
    floor = runs.loc[runs["completed"] & (runs["error_final"] > 0), "error_final"].min()
    keys = []
    for order in (1, 2, 3, 4):
        keys.append(("bug", order, runs[(runs["method"] == "bug") & (runs["order"] == order)]))
    keys.append(("tdvp2", None, runs[runs["method"] == "tdvp2"]))
    keys += [(name, None, runs[runs["method"] == name]) for name in CLASSICAL_SHOWN]
    for method, order, group in keys:
        if group.empty:
            continue
        look = style.method_style(method, order)
        resolved = group[group["completed"] & (group["error_final"] > 100 * floor)]
        slope = paper_tables.fitted_slope(resolved["h"], resolved["error_final"]) if len(resolved) >= 3 else None
        style.plot_series(axis, group["h"], group["error_final"], look, met=group["tolerance_met"].fillna(True),
                          completed=group["completed"])
        slope_rows.append(dict(case=case, method=method, order=order, fitted_slope=slope,
                               resolved_points=len(resolved), failed=int((~group["completed"]).sum())))
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")


def main():
    style.apply_style()
    tables = style.output_dir("tables")
    tables.mkdir(exist_ok=True)
    cases = sorted((path for path in DATA.iterdir() if path.is_dir()), key=lambda path: stiffness(path.name))
    slope_rows = []

    main_cases = [case for case in cases if case.name in ("N256_nu0.01", "N256_nu0.1")]
    figure, axes = plt.subplots(1, len(main_cases), figsize=(6.8, 2.9), sharey=True)
    for axis, case in zip(np.atleast_1d(axes), main_cases):
        grid, nu, lam = stiffness(case.name)
        draw(axis, case_runs(case), [], case.name)
        axis.text(0.03, 0.95, f"N = {grid}, $\\nu$ = {nu:g}, $\\Lambda$ = {lam:.3g}", transform=axis.transAxes,
                  va="top", fontsize=7)
        axis.set_xlabel("time step $h$")
    np.atleast_1d(axes)[0].set_ylabel("field error at $T = 1$ (relative $L^2$)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    style.save(figure, style.figure_path(4, "fig4a_heat_order"))

    columns = 4
    rows = int(np.ceil(len(cases) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(7.0, 1.9 * rows + 0.6), sharey=True)
    for axis, case in zip(axes.flat, cases):
        grid, nu, lam = stiffness(case.name)
        draw(axis, case_runs(case), slope_rows, case.name)
        axis.text(0.03, 0.95, f"N={grid}, $\\nu$={nu:g}\n$\\Lambda$={lam:.3g}", transform=axis.transAxes,
                  va="top", fontsize=6)
        axis.set_xlabel("$h$", fontsize=7)
    for axis in list(axes.flat)[len(cases):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    style.save(figure, style.figure_path(4, "fig4a_heat_order_all_grids", supplement=True))
    pd.DataFrame(slope_rows).to_csv(tables / "fig4a_fitted_slopes.csv", index=False)


if __name__ == "__main__":
    main()
