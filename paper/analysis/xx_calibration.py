"""Threshold calibration (USER 12-23): BUG1, BUG2, one-site CBE-TDVP and two-site TDVP on the XX
domain wall, L = 30, h = 0.05, T = 30, maxdim 40 / 80 / 120 (paper-v5: pxcal 18906687 for BUG2 and
both TDVPs, pxcal1 18906980 for BUG1). USER 12-23: BUG1 is the fair timed partner of both TDVPs
(all globally O(h^2)); BUG2 stays on the plot for reference.

BUG truncates once per step, both TDVPs at every bond of every sweep, so one raw threshold means
different things; each method is calibrated on its own. Per method and maxdim the chosen setting is
the CHEAPEST run whose trajectory error (error_max: the largest E_z over t = 0.5, 1, ..., 30, against
the exact free-fermion magnetisation) is within ACCURACY_SLACK of the best error that method reaches at
that maxdim: the loosest thresholds that cost no accuracy. Runs that did not complete are excluded
and listed.

Data:   data/xx_v5/calibration/<label>/runs.csv (one directory per pxcal task).
Output: figures/xx/supplement/xx_calibration_fronts.{pdf,png} (error vs wall, one panel per maxdim,
        each method's Pareto front drawn, the chosen point ringed) and
        tables/xx_calibration_choice.csv (the chosen thresholds per method and maxdim, with the
        best error, the chosen error and wall, and how many settings were within the slack).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import paper_tables
import style

PAPER = Path(__file__).resolve().parent.parent
DATA = PAPER / "data" / "xx_v5" / "calibration"
ACCURACY_SLACK = 1.5          # a setting is "as accurate" if within 1.5x of the method's best error
ERROR_COLUMN = "error_max"    # the trajectory error over the whole run, not only at T
MAXDIMS = (40, 80, 120)
METHOD_ORDER = ("bug1", "bug2", "tdvp1cbe", "tdvp2")   # BUG keyed by order: "bug" + the runs' order column
# one-site CBE-TDVP has no slot in style.BASELINES (style.py is shared with other figures); its own
# categorical slot here, distinct from BUG blue and TDVP2 orange
TDVP1_STYLE = dict(label="1-site CBE-TDVP", color="#00b894", marker=">")


def method_look(method: str) -> dict:
    """Label, color and marker of a calibrated method."""
    if method.startswith("bug"):
        return style.method_style("bug", int(method[3:]))
    if method == "tdvp1cbe":
        return dict(TDVP1_STYLE)
    return style.method_style(method)


def setting_label(row: pd.Series) -> str:
    """`tr 1e-10 / tb 1e-8` (truncation / basis threshold; TDVP2 has no basis threshold)."""
    truncation = f"tr {row['trunc_tol']:.0e}"
    basis = row.get("basis_tol")
    return truncation if pd.isna(basis) else f"{truncation} / tb {float(basis):.0e}"


def choose(points: pd.DataFrame) -> tuple[pd.Series, float, int]:
    """The cheapest run within ACCURACY_SLACK of the best error; (row, best error, count within slack)."""
    best_error = points[ERROR_COLUMN].min()
    within = points[points[ERROR_COLUMN] <= ACCURACY_SLACK * best_error]
    return within.loc[within["wall_seconds"].idxmin()], best_error, len(within)


def main():
    style.apply_style()
    directories = paper_tables.run_directories([DATA])
    if not directories:
        raise SystemExit(f"no runs.csv under {DATA}")
    runs = paper_tables.read_runs(*directories)
    # one key per calibrated method; BUG orders are separate methods (BUG1 vs BUG2)
    is_bug = runs["method"] == "bug"
    runs.loc[is_bug, "method"] = "bug" + runs.loc[is_bug, "order"].astype(int).astype(str)
    failed = runs[~runs["completed"].astype(bool)]
    for _, row in failed.iterrows():
        print(f"NOT COMPLETED {row['method']} maxdim={row['maxdim']} {setting_label(row)}: {row['failure_reason']}")
    runs = paper_tables.successful(runs, require_tolerance=False)

    figure, axes = plt.subplots(1, len(MAXDIMS), figsize=(7.0, 2.5), sharey=True)
    choices = []
    for axis, maxdim in zip(axes, MAXDIMS):
        for method in METHOD_ORDER:
            points = runs[(runs["method"] == method) & (runs["maxdim"] == maxdim)]
            if points.empty:
                continue
            look = method_look(method)
            axis.scatter(points["wall_seconds"], points[ERROR_COLUMN], s=10, color=look["color"],
                         marker=look["marker"], alpha=0.45, linewidths=0)
            front = paper_tables.pareto_front(points, cost="wall_seconds", error=ERROR_COLUMN)
            axis.plot(front["wall_seconds"], front[ERROR_COLUMN], color=look["color"], marker=look["marker"],
                      markersize=3.6, markeredgecolor="white", markeredgewidth=0.4, label=look["label"])
            chosen, best_error, count = choose(points)
            axis.scatter([chosen["wall_seconds"]], [chosen[ERROR_COLUMN]], s=60, facecolors="none",
                         edgecolors=style.INK, linewidths=0.8, zorder=4)
            choices.append(dict(
                method=method, maxdim=maxdim, trunc_tol=chosen["trunc_tol"], basis_tol=chosen.get("basis_tol"),
                chosen_error_max=chosen[ERROR_COLUMN], chosen_error_final=chosen["error_final"],
                chosen_wall_seconds=chosen["wall_seconds"], chosen_max_rank=chosen["max_retained_rank"],
                best_error_max=best_error, settings_within_slack=count, settings_tested=len(points),
            ))
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("wall time [s]")
        axis.text(0.03, 0.04, f"$D_{{max}}$ = {maxdim}", transform=axis.transAxes, fontsize=7, color=style.INK_SECONDARY)
    axes[0].set_ylabel(r"max$_t$ $E_z(t)$")
    # one row above the panels: inside any panel it covers points (the D_max = 40 runs fill the top)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels), frameon=False)
    style.save(figure, style.figure_path("xx", "xx_calibration_fronts", supplement=True))

    table = pd.DataFrame(choices)
    table_path = style.output_dir("tables") / "xx_calibration_choice.csv"
    table.to_csv(table_path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"wrote {table_path}")


if __name__ == "__main__":
    main()
