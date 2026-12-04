"""Fig. 2(a): global error at T versus h for BUG p = 1-4 and TDVP2 on the XX domain wall (plan §4.3),
one panel per chain length and tolerance tier, plus the observed-order table.

Data: data/fig2/xx_order/L{12,16}_tier{A,B} (pf2order 18365324, exact free-fermion reference) and the
ablation data/fig2/order_ablation/L12_* (pf2abl 18365727; supplement panel). The plotted error is
`error_final` (the phase-free state error at T). Measured slopes are least-squares fits over the
resolved points (error above 100x the panel's floor), written to tables/fig2a_observed_orders.csv
together with every halving's p_obs; no theoretical h^p guide is drawn (the observed order is p + 1
across the ablation, which §4.2's closure validation is to explain).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paper_tables
import style

PAPER = Path(__file__).resolve().parent.parent
CASES = [("L12_tierA", "N = 12, tier A"), ("L12_tierB", "N = 12, tier B"),
         ("L16_tierA", "N = 16, tier A"), ("L16_tierB", "N = 16, tier B")]


def resolved_slope(group: pd.DataFrame, floor: float):
    """Least-squares slope over the points well above the floor (None if fewer than three)."""
    points = group[(group["error_final"] > 100 * floor) & group["completed"]]
    if len(points) < 3:
        return None
    return paper_tables.fitted_slope(points["h"], points["error_final"])


def series_key(row) -> tuple:
    return ("bug", int(row["order"])) if row["method"] == "bug" else (row["method"], None)


def draw_panel(axis, runs: pd.DataFrame, slope_rows: list, case: str):
    floor = runs.loc[runs["completed"], "error_final"].min()
    for (method, order), group in sorted(runs.groupby(runs.apply(series_key, axis=1)), key=lambda item: str(item[0])):
        look = style.method_style(method, order)
        slope = resolved_slope(group, floor)
        if slope is not None:
            look = dict(look, label=f"{look['label']} ({slope:.2f})")
        style.plot_series(axis, group["h"], group["error_final"], look, met=group["tolerance_met"],
                          completed=group["completed"])
        slope_rows.append(dict(case=case, method=method, order=order, fitted_slope=slope))
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")


def main():
    style.apply_style()
    figure, axes = plt.subplots(2, 2, figsize=(6.8, 5.0), sharex=True, sharey=True)
    slope_rows, halvings = [], []
    for axis, (case, label) in zip(axes.flat, CASES):
        runs = paper_tables.read_runs(PAPER / "data" / "fig2" / "xx_order" / case)
        draw_panel(axis, runs, slope_rows, case)
        axis.text(0.03, 0.95, label, transform=axis.transAxes, va="top", fontsize=7, color=style.INK)
        axis.legend(loc="lower right", ncol=1, handlelength=1.6)
        runs["label"] = runs.apply(lambda row: style.method_style(*series_key(row))["label"], axis=1)
        orders = paper_tables.observed_orders(runs[runs["completed"]])
        orders["case"] = case
        halvings.append(orders)
    for axis in axes[1]:
        axis.set_xlabel("time step $h$")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"state error at $T$, $\|\psi_h(T) - \psi(T)\| / \|\psi(T)\|$")
    figure.tight_layout()
    style.save(figure, style.figure_path(2, "fig2a_xx_order"))
    tables = style.output_dir("tables")
    tables.mkdir(exist_ok=True)
    pd.DataFrame(slope_rows).to_csv(tables / "fig2a_fitted_slopes.csv", index=False)
    pd.concat(halvings).to_csv(tables / "fig2a_observed_orders.csv", index=False)

    # supplement: the observed-order ablation (L = 12, tier A): default / sequential / fixed depth / checked
    ablation_dirs = sorted((PAPER / "data" / "fig2" / "order_ablation").glob("L12_*"))
    if ablation_dirs:
        figure, axes = plt.subplots(1, len(ablation_dirs), figsize=(2.0 * len(ablation_dirs), 2.4), sharey=True)
        for axis, directory in zip(np.atleast_1d(axes), ablation_dirs):
            runs = paper_tables.read_runs(directory)
            draw_panel(axis, runs[runs["method"] == "bug"], slope_rows := [], directory.name)
            axis.text(0.03, 0.95, directory.name.removeprefix("L12_"), transform=axis.transAxes, va="top", fontsize=7)
            axis.set_xlabel("$h$")
            axis.legend(loc="lower right", fontsize=5.5, handlelength=1.2)
            for row in slope_rows:
                row["variant"] = directory.name
            pd.DataFrame(slope_rows).to_csv(tables / f"fig2a_ablation_slopes_{directory.name}.csv", index=False)
        np.atleast_1d(axes)[0].set_ylabel("state error at $T$")
        figure.tight_layout()
        style.save(figure, style.figure_path(2, "fig2a_order_ablation", supplement=True))


if __name__ == "__main__":
    main()
