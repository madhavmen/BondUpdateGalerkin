"""Fig. 7 (plan §6.3-6.6): moving-paddle vortex shedding (damped GPE).

(a) fig7a_maps: density (one-hue sequential, SHARED limits), phase (cyclic) and the complex error
    |psi - psi_ref| (second one-hue ramp) of the reference and the mapped methods at two times;
(b) field error versus h at the order-fit time (PW order fits use t <= the paddle stop, plan §6.3:
    "do not fit high-order slopes through unresolved switching events"), fitted slopes in the legend;
(c) retained / working QTT rank and density rank versus time at one step size;
(d) wall time versus field error at T.
Supplement: the integrated grand-canonical balance defect and G(t) per method, signed vortex counts
against the reference, and (several gamma directories) the matched-error speedup versus gamma
(tables/fig7_speedups.csv).

Usage: python fig7_vortex.py [data root] [order-fit time]   (default data/fig7, fit time = paddle stop)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import paper_tables
import style

PAPER = Path(__file__).resolve().parent.parent
# Small-grid validation runs (data/fig7/validation) go to their own subfolder, apart from production.
SUBFOLDER = None
DENSITY_MAP = LinearSegmentedColormap.from_list("density", ["#ffffff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
ERROR_MAP = LinearSegmentedColormap.from_list("error", ["#ffffff", "#f9c4a6", "#f47230", "#a8461a"])


def method_key(row):
    return (row["method"], int(row["order"])) if row["method"] in ("bug", "bug_frozen") else (str(row["method"]), None)


def read_map(directory: Path, entry) -> np.ndarray:
    """psi on the grid from a map file (Float32 density then phase, column-major points_x x points_y)."""
    raw = np.fromfile(directory / "maps" / entry["file"], dtype=np.float32)
    count = int(entry["points_x"]) * int(entry["points_y"])
    shape = (int(entry["points_x"]), int(entry["points_y"]))
    density = raw[:count].reshape(shape, order="F")
    phase = raw[count:2 * count].reshape(shape, order="F")
    return np.sqrt(np.maximum(density, 0)) * np.exp(1j * phase)


def maps_figure(directory: Path, stem: str):
    index = pd.read_csv(directory / "maps" / "index.csv")
    times = sorted(index["time"].unique())
    # a mid-run time and the last one (distinct); columns: one density per time, then phase and error
    shown_times = sorted({times[(len(times) - 1) // 2], times[-1]})
    methods = ["reference"] + [method for method in index["method"].unique() if method != "reference"]
    columns = len(shown_times) + 2
    figure, axes = plt.subplots(len(methods), columns, figsize=(1.35 * columns, 1.35 * len(methods)), squeeze=False)
    fields = {(method, time): read_map(directory, index[(index["method"] == method) & (index["time"] == time)].iloc[0])
              for method in methods for time in shown_times
              if not index[(index["method"] == method) & (index["time"] == time)].empty}
    density_max = max(np.abs(field).max() ** 2 for field in fields.values())
    error_max = max(np.abs(field - fields[("reference", time)]).max()
                    for (method, time), field in fields.items() if ("reference", time) in fields) or 1.0
    for row, method in enumerate(methods):
        for column, time in enumerate(shown_times):
            field = fields.get((method, time))
            axis = axes[row, column]
            if field is not None:
                image = axis.imshow(np.abs(field.T) ** 2, origin="lower", cmap=DENSITY_MAP, vmin=0, vmax=density_max)
            axis.set_title(f"$|\\psi|^2$, t = {time:g}" if row == 0 else "", fontsize=6)
        final = fields.get((method, shown_times[-1]))
        axis = axes[row, len(shown_times)]
        if final is not None:
            axis.imshow(np.angle(final.T), origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
        axis.set_title("phase" if row == 0 else "", fontsize=6)
        axis = axes[row, len(shown_times) + 1]
        if final is not None and method != "reference":
            axis.imshow(np.abs(final - fields[("reference", shown_times[-1])]).T, origin="lower", cmap=ERROR_MAP,
                        vmin=0, vmax=error_max)
        axis.set_title(r"$|\psi - \psi_{ref}|$" if row == 0 else "", fontsize=6)
        label = "reference" if method == "reference" else style.method_style(*(("bug", int(method[3:])) if method.startswith("bug") else (method, None)))["label"]
        axes[row, 0].set_ylabel(label, fontsize=6)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
    figure.tight_layout(pad=0.3)
    style.save(figure, style.figure_path(7, f"fig7a_maps_{stem}", subfolder=SUBFOLDER))


def main():
    style.apply_style()
    global SUBFOLDER
    # one root, or "timing_root,order_root" (the BUG3/4 order-scaling runs live in their own tree)
    roots = sys.argv[1] if len(sys.argv) > 1 else str(PAPER / "data" / "fig7")
    SUBFOLDER = "validation_small_grids" if "validation" in Path(roots.split(",")[0]).resolve().parts else None
    directories = paper_tables.run_directories(roots)
    runs = pd.concat([paper_tables.read_runs(directory) for directory in directories], ignore_index=True)
    runs["key"] = runs.apply(method_key, axis=1)
    snapshots = paper_tables.read_table("snapshots.csv", *directories).merge(
        runs[["run_id", "key", "h", "gamma", "N_x", "wall_seconds", "completed"]], on="run_id")
    steps = paper_tables.read_table("steps.csv", *directories)
    fit_time = float(sys.argv[2]) if len(sys.argv) > 2 else None
    for directory in directories:
        if (directory / "maps" / "index.csv").exists():
            maps_figure(directory, directory.name.replace(",", "_and_"))   # "N64_gamma0.1,1" -> "N64_gamma0.1_and_1"

    slope_rows = []
    for (grid, gamma), case in snapshots.groupby(["N_x", "gamma"]):
        times = np.sort(case["time"].unique())
        # the order-fit time: the requested one, else the last observation before the paddle stop
        # (box / 4.5 with the box from the grid spacing is not in the table; the user passes it)
        chosen = times[np.argmin(np.abs(times - fit_time))] if fit_time is not None else times[-1]
        figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.85))
        error_axis, rank_axis, cost_axis = axes
        at_time = case[np.isclose(case["time"], chosen)]
        largest_h = case["h"].max()
        for key, group in sorted(at_time.groupby("key"), key=lambda item: (item[0][0] != "bug", str(item[0]))):
            look = style.method_style(*key)
            good = group[group["completed"].astype(bool) & (group["error_field"] > 0)]
            slope = paper_tables.fitted_slope(good["h"], good["error_field"]) if len(good) >= 3 else None
            slope_rows.append(dict(N_x=grid, gamma=gamma, time=chosen, method=key[0], order=key[1], fitted_slope=slope))
            style.plot_series(error_axis, group["h"], group["error_field"],
                              dict(look, label=look["label"] + (f" ({slope:.2f})" if slope else "")))
            if not paper_tables.in_timed_comparison(key):   # BUG3/4, CF4: order panel only (USER 12-03)
                continue
            final = case[(case["key"] == key) & np.isclose(case["time"], times[-1])].sort_values("error_field")
            cost_axis.plot(final["error_field"], final["wall_seconds"], color=look["color"], marker=look["marker"], markersize=3)
            run_ids = runs[(runs["key"] == key) & (runs["h"] == largest_h) & (runs["N_x"] == grid) & (runs["gamma"] == gamma)]["run_id"]
            trajectory = steps[steps["run_id"].isin(run_ids)].sort_values("time")
            if not trajectory.empty:
                rank_axis.plot(trajectory["time"], trajectory["D_ret"], color=look["color"], lw=0.9)
                rank_axis.plot(trajectory["time"], trajectory["D_work"], color=look["color"], lw=0.6, ls="--")
        error_axis.set_xscale("log", base=2)
        error_axis.set_yscale("log")
        error_axis.set_xlabel("$h$")
        error_axis.set_ylabel(f"field error at t = {chosen:g}")
        rank_axis.set_xlabel("$t$")
        rank_axis.set_ylabel("QTT rank")
        rank_axis.text(0.03, 0.96, f"h = {largest_h:g}; solid retained, dashed working", transform=rank_axis.transAxes,
                       va="top", fontsize=5.5, color=style.INK_SECONDARY)
        cost_axis.set_xscale("log")
        cost_axis.set_yscale("log")
        cost_axis.set_xlabel(f"field error at T = {times[-1]:g}")
        cost_axis.set_ylabel("wall time [s]")
        # one shared legend below the panels (the same methods and colours in all three; in panel (b)
        # it covered the data)
        handles, labels = error_axis.get_legend_handles_labels()
        figure.tight_layout(rect=(0, 0.15, 1, 1))
        figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=5.2, frameon=False)
        style.save(figure, style.figure_path(7, f"fig7bcd_N{grid}_gamma{gamma:g}", subfolder=SUBFOLDER))

        # supplement: energy balance and vortex counts at the largest h
        figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
        largest = case[case["h"] == largest_h]
        for key, group in largest.groupby("key"):
            look = style.method_style(*key)
            group = group.sort_values("time")
            axes[0].plot(group["time"], group["balance_defect"].abs() + 1e-18, color=look["color"], label=look["label"])
            axes[1].plot(group["time"], group["grand_canonical"], color=look["color"])
            axes[2].plot(group["time"], group["vortex_plus"] + group["vortex_minus"], color=look["color"], lw=0.8)
        reference = largest.drop_duplicates("time").sort_values("time")
        axes[2].plot(reference["time"], reference["ref_vortex_plus"] + reference["ref_vortex_minus"], color=style.INK, lw=1.4,
                     alpha=0.4, label="reference")
        axes[0].set_yscale("log")
        axes[0].set_ylabel("|integrated balance defect|")
        axes[1].set_ylabel(r"$\mathcal{G}(t)$")
        axes[2].set_ylabel("vortices (+ and -)")
        for axis in axes:
            axis.set_xlabel("$t$")
        axes[0].legend(fontsize=4.8)
        axes[2].legend(fontsize=4.8)
        figure.tight_layout()
        style.save(figure, style.figure_path(7, f"fig7_balance_N{grid}_gamma{gamma:g}", supplement=True, subfolder=SUBFOLDER))
    pd.DataFrame(slope_rows).to_csv(style.output_dir("tables") / "fig7_fitted_slopes.csv", index=False)

    # matched-error speedup versus gamma (several gamma directories; the timed pf7 runs)
    if runs["gamma"].nunique() > 1:
        rows = []
        for gamma, group in runs.groupby("gamma"):
            labelled = group.copy()
            labelled["method"] = labelled["key"].map(lambda key: key[0])
            for target in (1e-2, 1e-3, 1e-4):
                table = paper_tables.matched_speedups(labelled, [target], baseline="TDVP2_MID")
                table["gamma"] = gamma
                rows.append(table)
        pd.concat(rows).to_csv(style.output_dir("tables") / "fig7_speedups.csv", index=False)


if __name__ == "__main__":
    main()
