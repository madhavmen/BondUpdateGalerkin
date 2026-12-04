"""Fig. 6 (plan §6.2): the conservative traveling bright soliton.

(a) density profiles |psi(x, t)|^2 of each method at PS_PROFILE_H against the analytic soliton and the
    RK4 reference at t = 0 and selected times (profiles.csv);
(b) the complex-field error at T against the SAME-semidiscrete RK4 reference versus h, all methods,
    with fitted slopes in the legend (the temporal order; no theoretical guides);
(c) wall time versus error and peak working rank versus error (two panels; QTT methods only for rank).
Supplement: mass and energy drift versus time at the profile step, continuum (analytic) error versus
Nx at the smallest h (spatial convergence), and the density action error / rank (§6.1).

Usage: python fig6_soliton.py [data root]   (default data/fig6; make_all passes data/timing/fig6, the pf6 output; one directory per Nx)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paper_tables
import style

PAPER = Path(__file__).resolve().parent.parent


def method_key(row) -> tuple:
    return (row["method"], int(row["order"])) if row["method"] in ("bug", "bug_frozen") else (str(row["method"]), None)


def profile_method_key(name: str) -> tuple:
    """profiles.csv names a method by its arm ("bug2", "bug2_frozen", "tdvp2_mid"): map it to (method, order)."""
    match = re.fullmatch(r"bug(\d+)(_frozen)?", name)
    if match:
        return ("bug_frozen" if match.group(2) else "bug", int(match.group(1)))
    return (name, None)


def label_runs(runs: pd.DataFrame) -> pd.DataFrame:
    runs = runs.copy()
    runs["key"] = runs.apply(method_key, axis=1)
    return runs


def series(runs: pd.DataFrame):
    """(method, order, group) in a fixed order: BUG orders, then baselines alphabetically."""
    keys = sorted(runs["key"].unique(), key=lambda key: (key[0] != "bug", str(key[0]), key[1] or 0))
    return [(key[0], key[1], runs[runs["key"] == key]) for key in keys]


def main():
    style.apply_style()
    # one root, or "timing_root,order_root" (the BUG3/4 / CF4 / Yoshida order-scaling runs live in their own tree)
    directories = paper_tables.run_directories(sys.argv[1] if len(sys.argv) > 1 else str(PAPER / "data" / "fig6"))
    runs = label_runs(pd.concat([paper_tables.read_runs(directory) for directory in directories], ignore_index=True))
    runs["error_final"] = pd.to_numeric(runs["error_final"], errors="coerce")
    grids = sorted(runs["N_x"].unique())
    main_grid = grids[len(grids) // 2]

    profile_files = [directory / "profiles.csv" for directory in directories if (directory / "profiles.csv").exists()]
    panels = 4 if profile_files else 3
    figure, axes = plt.subplots(1, panels, figsize=(1.85 * panels + 0.4, 3.1))
    axes = list(np.atleast_1d(axes))
    if profile_files:
        axis = axes.pop(0)
        profiles = pd.concat([pd.read_csv(path) for path in profile_files], ignore_index=True)
        profiles = profiles[profiles["N_x"] == main_grid]
        times = sorted(profiles["time"].unique())
        shown = [times[0], times[len(times) // 2], times[-1]]
        labelled = set()   # each method is labelled at its first drawn time (t = 0 carries only the analytic start)
        for time in shown:
            for method, group in profiles[profiles["time"] == time].groupby("method"):
                row = group.iloc[0]
                density = np.array([float(value) for value in str(row["density"]).split(";")])
                xs = row["x_first"] + row["dx"] * np.arange(len(density))
                if method == "exact":
                    axis.plot(xs, density, color=style.INK, lw=1.6, alpha=0.35, label=None if method in labelled else "analytic")
                elif method != "reference":
                    look = style.method_style(*profile_method_key(method))
                    axis.plot(xs, density, color=look["color"], lw=0.8)   # identified by colour in the shared legend
                labelled.add(method)
        axis.set_xlabel("$x$")
        axis.set_ylabel(r"$|\psi|^2$")
        axis.set_xlim(-12, 12)
        axis.legend(fontsize=5, loc="upper right")   # "analytic" only
        axis.set_title(f"$t$ = {shown[0]:g}, {shown[1]:g}, {shown[2]:g}", fontsize=6)
    error_axis, cost_axis, rank_axis = axes
    grid_runs = runs[runs["N_x"] == main_grid]
    slope_rows = []
    for method, order, group in series(grid_runs):
        look = style.method_style(method, order)
        good = group[group["completed"] & (group["error_final"] > 0)]
        slope = paper_tables.fitted_slope(good["h"], good["error_final"]) if len(good) >= 3 else None
        slope_rows.append(dict(N_x=main_grid, method=method, order=order, fitted_slope=slope))
        style.plot_series(error_axis, group["h"], group["error_final"],
                          dict(look, label=f"{look['label']}" + (f" ({slope:.2f})" if slope else "")),
                          met=group["tolerance_met"], completed=group["completed"])
        if not paper_tables.in_timed_comparison((method, order)):   # order panel only (USER 12-03)
            continue
        timed = good.sort_values("error_final")
        cost_axis.plot(timed["error_final"], timed["wall_seconds"], color=look["color"], marker=look["marker"], markersize=3)
        if pd.to_numeric(timed["max_working_rank"], errors="coerce").notna().any():   # compressed methods only
            rank_axis.plot(timed["error_final"], timed["max_working_rank"], color=look["color"], marker=look["marker"], markersize=3)
    error_axis.set_xscale("log", base=2)
    error_axis.set_yscale("log")
    error_axis.set_xlabel("$h$")
    error_axis.set_ylabel("field error at $T$")
    # one legend for all panels (fitted slopes in brackets), below the figure: per-axis legends hid the data
    handles, labels = error_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=5.5, frameon=False)
    for axis, label in [(cost_axis, "wall time [s]"), (rank_axis, "peak working rank")]:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("field error at $T$")
        axis.set_ylabel(label)
    rank_axis.set_yscale("log", base=2)
    rank_axis.yaxis.set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
    rank_axis.yaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    rank_axis.set_yticks([4, 8, 16, 32, 64, 128])
    rank_axis.set_ylim(bottom=8)
    figure.tight_layout(rect=(0, 0.2, 1, 1))
    style.save(figure, style.figure_path(6, "fig6_soliton"))
    pd.DataFrame(slope_rows).to_csv(style.output_dir("tables") / "fig6_fitted_slopes.csv", index=False)

    # supplement: conservation drift versus time, continuum error versus Nx, density action error
    snapshots = paper_tables.read_table("snapshots.csv", *directories)
    snapshots = snapshots.merge(runs[["run_id", "key", "h", "N_x", "order", "method"]], on="run_id")
    figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
    largest = snapshots[(snapshots["N_x"] == main_grid) & (snapshots["h"] == snapshots["h"].max())]
    for (key, group) in largest.groupby("key"):
        look = style.method_style(key[0], key[1])
        group = group.sort_values("time")
        axes[0].plot(group["time"], group["mass_drift"].abs() + 1e-18, color=look["color"], label=look["label"])
        axes[1].plot(group["time"], group["energy_drift"].abs() + 1e-18, color=look["color"])
    for axis, label in [(axes[0], r"$|N(t) - N(0)|$"), (axes[1], r"$|E(t) - E(0)|$")]:
        axis.set_yscale("log")
        axis.set_xlabel("$t$")
        axis.set_ylabel(label)
    axes[0].legend(fontsize=4.8)
    final = snapshots[np.isclose(snapshots["time"], snapshots["time"].max())]
    smallest = final[final["h"] == final["h"].min()]
    for key, group in smallest.groupby("key"):
        look = style.method_style(key[0], key[1])
        group = group.sort_values("N_x")
        axes[2].plot(group["N_x"], group["error_continuum"], color=look["color"], marker=look["marker"], markersize=3)
    axes[2].set_xscale("log", base=2)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("$N_x$")
    axes[2].set_ylabel("error vs analytic soliton")
    figure.tight_layout()
    style.save(figure, style.figure_path(6, "fig6_soliton_conservation", supplement=True))


if __name__ == "__main__":
    main()
