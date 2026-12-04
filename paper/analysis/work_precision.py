"""Work-precision, rank-precision, crossover and scaling figures from the TIMED runs (plan §2.4, §4.3,
§5.4, §7): one process per subcommand.

  xx    <root>   Fig. 2(b,c), Fig. 3: wall vs error (all points, Pareto front per method), per-step
                 cost / working rank vs order at fixed h, retained/working rank vs time, rank vs error,
                 matched-error wall vs N. Tables: speedups S_p(eps), rank ratios R_p(eps) per N.
  heat  <root>   Fig. 4(c,d), Fig. 5(a): h_max(eps) and S_p(eps) = W_TDVP2 / W_BUG,p versus nu (S = 1
                 line; the crossover interval written to tables/fig4_crossover.csv, or its absence), and
                 wall vs error with every classical realisation and exact FFT marked separately.
  grid  <root> [target]  Fig. 5(b,c): wall at a fixed target error and peak memory / stored
                 coefficients versus M = N^2 (measured feasible points only; resource failures marked).
  ablation <root>  Fig. 1(c): the §3.3 arms (A-E, exact_dd, rank_tail) per problem and order,
                 W_arm(eps) / W_default(eps) in tables/fig1c_ablation_matched_cost.csv.

Successful points (plan §2.3): completed and the step budget met. Because the work ceiling leaves the
CBE holdout unmet on a few steps of some tight runs (data/fig2: median 2.5 % of steps), every table is
written twice: `strict` (tolerance met) and `completed` (any completed run), and the figure uses the
strict set with the completed-only points hollow.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paper_tables
import style

TARGETS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-8)
# USER 12-03: the timed comparison is BUG1/2 against two-site TDVP (the same integration order); BUG3/4
# only show the order scaling (order panels, accuracy jobs), so no timed panel or speedup table uses them.
TIMED_BUG_ORDERS = (1, 2)


def method_key(row):
    return (row["method"], int(row["order"])) if row["method"] in ("bug", "bug_frozen") else (str(row["method"]), None)


def load(root: Path) -> pd.DataFrame:
    directories = sorted({path.parent for path in root.rglob("runs.csv")}, key=str)
    runs = pd.concat([paper_tables.read_runs(directory) for directory in directories], ignore_index=True)
    for column in ("error_final", "wall_seconds", "max_working_rank", "max_retained_rank", "peak_memory_bytes", "h"):
        if column in runs:
            runs[column] = pd.to_numeric(runs[column], errors="coerce")
    runs["key"] = runs.apply(method_key, axis=1)
    order = pd.to_numeric(runs["order"], errors="coerce")
    untimed = runs["method"].isin(["bug", "bug_frozen"]) & ~order.isin(TIMED_BUG_ORDERS)
    return runs[~untimed].reset_index(drop=True), directories


def ordered_keys(runs):
    return sorted(runs["key"].unique(), key=lambda key: (key[0] != "bug", str(key[0]), key[1] or 0))


def work_precision_axis(axis, runs, cost="wall_seconds"):
    """Every completed point (hollow when the budget was unmet) and each method's strict Pareto front."""
    for key in ordered_keys(runs):
        look = style.method_style(*key)
        group = runs[(runs["key"] == key) & runs["completed"] & (runs["error_final"] > 0) & (runs[cost] > 0)]
        if group.empty:
            continue
        strict = group[group["tolerance_met"]]
        # The front runs over every COMPLETED run (each error is measured against the reference); a run
        # with a step whose holdout went unmet at the work ceiling stays hollow. A front over strict runs
        # only dropped nearly every BUG run (2.5 % of steps budget-unmet, median), and with it its label.
        front = paper_tables.pareto_front(group, cost=cost)
        axis.plot(front["error_final"], front[cost], color=look["color"], label=look["label"], lw=1.0)
        axis.scatter(strict["error_final"], strict[cost], marker=look["marker"], s=10, color=look["color"],
                     edgecolors="white", linewidths=0.4, zorder=3)
        loose = group[~group["tolerance_met"]]
        axis.scatter(loose["error_final"], loose[cost], marker=look["marker"], s=10, facecolors="white",
                     edgecolors=look["color"], linewidths=0.7, zorder=3)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.invert_xaxis()


def speedup_tables(runs, group_column, stem):
    """S_p(eps) and R_p(eps) per value of `group_column`, strict and completed-only."""
    labelled = runs.copy()
    labelled["method"] = labelled["key"].map(lambda key: key[0])
    for mode in ("strict", "completed"):
        frames = []
        for value, group in labelled.groupby(group_column):
            points = group if mode == "strict" else group.assign(tolerance_met=True)
            table = paper_tables.matched_speedups(points, TARGETS)
            table[group_column] = value
            frames.append(table)
        pd.concat(frames).to_csv(style.output_dir("tables") / f"{stem}_speedups_{mode}.csv", index=False)


def xx_figures(root: Path):
    runs, directories = load(root)
    steps = paper_tables.read_table("steps.csv", *directories)
    lengths = sorted(runs["chain_N"].dropna().unique())
    figure, axes = plt.subplots(1, len(lengths), figsize=(2.3 * len(lengths), 2.4), sharey=True, squeeze=False)
    for axis, length in zip(axes[0], lengths):
        work_precision_axis(axis, runs[runs["chain_N"] == length])
        axis.set_xlabel("state error at $T$")
        axis.text(0.03, 0.95, f"N = {int(length)}", transform=axis.transAxes, va="top", fontsize=6.5)
    axes[0, 0].set_ylabel("wall time [s]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=5.5, frameon=False)
    style.save(figure, style.figure_path(2, "fig2b_xx_work_precision"))
    speedup_tables(runs, "chain_N", "fig2")

    # Fig. 2(c): per-step cost, working rank and probe columns versus p at one fixed h, per N
    per_step = steps.groupby("run_id").agg(step_wall=("t_step", "mean"), working=("D_work", "max"),
                                           probes=("probe_columns", "mean")).reset_index()
    joined = runs.merge(per_step, on="run_id")
    bug = joined[joined["method"] == "bug"]
    fixed_h = bug["h"].mode().iloc[0] if not bug.empty else None
    figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
    for index, length in enumerate(lengths):
        rows = bug[(bug["chain_N"] == length) & (bug["h"] == fixed_h)].groupby("order").median(numeric_only=True)
        color = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"][index % 4]   # N ordered -> ordinal ramp
        for axis, column in zip(axes, ("step_wall", "working", "probes")):
            axis.plot(rows.index, rows[column], color=color, marker="o", markersize=3, label=f"N = {int(length)}")
    for axis, label in zip(axes, ("wall per step [s]", "peak working rank", "probe columns per step")):
        axis.set_xlabel("BUG order $p$")
        axis.set_ylabel(label)
        axis.set_yscale("log")
    axes[0].legend(fontsize=5)
    figure.tight_layout()
    style.save(figure, style.figure_path(2, "fig2c_cost_of_order"))

    # Fig. 3: ranks versus time at one h, rank-precision, matched-error wall versus N
    figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
    largest = lengths[-1]
    chosen = runs[(runs["chain_N"] == largest) & (runs["h"] == fixed_h)]
    for key in ordered_keys(chosen):
        look = style.method_style(*key)
        trajectory = steps[steps["run_id"].isin(chosen[chosen["key"] == key]["run_id"])].sort_values("time")
        if trajectory.empty:
            continue
        first = trajectory[trajectory["run_id"] == trajectory["run_id"].iloc[0]]
        axes[0].plot(first["time"], first["D_ret"], color=look["color"], lw=1.0, label=look["label"])
        axes[0].plot(first["time"], first["D_work"], color=look["color"], lw=0.6, ls="--")
    work_precision_axis(axes[1], runs[runs["chain_N"] == largest], cost="max_working_rank")
    for key in ordered_keys(runs):
        look = style.method_style(*key)
        walls = []
        for length in lengths:
            # completed runs (error measured against the reference); strict-only dropped nearly every BUG run
            best = paper_tables.best_runtime(runs[(runs["key"] == key) & (runs["chain_N"] == length) & runs["completed"]], 1e-4)
            walls.append(np.nan if best is None else best["wall_seconds"])
        axes[2].plot(lengths, walls, color=look["color"], marker=look["marker"], markersize=3)
    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel("bond dimension")
    axes[0].set_title(f"N = {int(largest)}, h = {fixed_h:g}; solid retained, dashed working", fontsize=6)
    axes[0].legend(fontsize=5)
    axes[1].set_xlabel("state error at $T$")
    axes[1].set_ylabel("peak working rank")
    axes[2].set_xscale("log", base=2)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("chain length $N$")
    axes[2].set_ylabel(r"wall at error $\leq 10^{-4}$ [s]")
    figure.tight_layout()
    style.save(figure, style.figure_path(3, "fig3_xx_ranks_and_scaling"))


def heat_figures(root: Path):
    runs, directories = load(root)
    runs["nu"] = pd.to_numeric(runs["nu"], errors="coerce")
    damped = runs[runs["nu"] > 0]
    tables = style.output_dir("tables")
    # §5.2 item 2: the trajectory-wide observed amplification (max over steps of A_max_step) per run
    steps = paper_tables.read_table("steps.csv", *directories)
    if "A_max_step" in steps:
        trajectory = steps.groupby("run_id")["A_max_step"].max().rename("max_observed_amplification").reset_index()
        trajectory.merge(runs[["run_id", "method", "order", "N_x", "nu", "h"]], on="run_id").to_csv(
            tables / "fig4_trajectory_amplification.csv", index=False)
    # §7: the fastest method and the fastest BUG order at each (N, nu, target). Completed runs: the
    # error is measured against the reference, and nearly every BUG run has a step whose holdout went
    # unmet at the work ceiling, so a tolerance-met filter dropped BUG from the matched-error comparison.
    fastest_rows = []
    for (grid, nu), case in damped.groupby(["N_x", "nu"]):
        strict = case[case["completed"]]
        for target in TARGETS:
            meeting = strict[strict["error_final"] <= target]
            if meeting.empty:
                fastest_rows.append(dict(N_x=grid, nu=nu, target=target, fastest=None, fastest_bug_order=None))
                continue
            best = meeting.loc[meeting["wall_seconds"].idxmin()]
            bug = meeting[meeting["method"] == "bug"]
            compressed = meeting[meeting["method"].isin(["bug", "tdvp2"])]      # QTT methods only (plan §9: FFT apart)
            fastest_rows.append(dict(N_x=grid, nu=nu, target=target, fastest=style.method_style(*best["key"])["label"],
                                     fastest_wall=best["wall_seconds"],
                                     fastest_compressed=None if compressed.empty else style.method_style(
                                         *compressed.loc[compressed["wall_seconds"].idxmin(), "key"])["label"],
                                     fastest_bug_order=None if bug.empty else int(bug.loc[bug["wall_seconds"].idxmin(), "order"])))
    pd.DataFrame(fastest_rows).to_csv(tables / "fig4_fastest_method_map.csv", index=False)
    speedup_tables(damped.assign(case=damped["N_x"].astype(str) + "_" + damped["nu"].astype(str)), "case", "fig4")
    grids = sorted(damped["N_x"].unique())
    # (c) h_max at the display grid, then (d) one speedup panel per grid (the crossing moves with N)
    figure, axes = plt.subplots(1, 1 + len(grids), figsize=(2.3 * (1 + len(grids)), 2.9))
    step_axis, speedup_axes = axes[0], dict(zip(grids, axes[1:]))
    crossover_rows = []
    # the drawn grid: the one with the most nu values carrying both BUG and TDVP2 runs (the others are
    # in the tables; a grid still running has fewer)
    with_both = damped.groupby(["N_x", "nu"])["method"].agg(lambda methods: {"bug", "tdvp2"} <= set(methods))
    coverage = with_both[with_both].groupby(level="N_x").size()
    display_grid = coverage.idxmax() if not coverage.empty else damped["N_x"].max()
    for grid in sorted(damped["N_x"].unique()):
        for target in (1e-4, 1e-6):
            for order in TIMED_BUG_ORDERS:
                values, steps_max = [], []
                for nu, group in damped[damped["N_x"] == grid].groupby("nu"):
                    strict = group[group["completed"]]   # completed runs, as in the fastest-method map
                    bug = paper_tables.best_runtime(strict[strict["key"] == ("bug", order)], target)
                    tdvp = paper_tables.best_runtime(strict[strict["key"] == ("tdvp2", None)], target)
                    values.append((nu, None if bug is None or tdvp is None else tdvp["wall_seconds"] / bug["wall_seconds"]))
                    steps_max.append((nu, paper_tables.largest_admissible_step(strict[strict["key"] == ("bug", order)], target),
                                      paper_tables.largest_admissible_step(strict[strict["key"] == ("tdvp2", None)], target)))
                look = style.method_style("bug", order)
                xs = [nu for nu, value in values if value is not None]
                ys = [value for nu, value in values if value is not None]
                if xs and target == 1e-4:
                    speedup_axes[grid].plot(xs, ys, color=look["color"], marker=look["marker"], markersize=3, label=look["label"])
                if target == 1e-4 and grid == display_grid:
                    step_axis.plot([nu for nu, bug_h, _ in steps_max if bug_h], [bug_h for _, bug_h, _ in steps_max if bug_h],
                                 color=look["color"], marker=look["marker"], markersize=3, label=look["label"])
                # crossing interval: consecutive nu where S - 1 changes sign
                for (nu_low, low), (nu_high, high) in zip(values, values[1:]):
                    if low is not None and high is not None and (low - 1) * (high - 1) < 0:
                        crossover_rows.append(dict(N_x=grid, target=target, order=order, nu_low=nu_low, nu_high=nu_high,
                                                   speedup_low=low, speedup_high=high))
                if not any(row["order"] == order and row["N_x"] == grid and row["target"] == target for row in crossover_rows):
                    crossover_rows.append(dict(N_x=grid, target=target, order=order, nu_low=None, nu_high=None,
                                               note="no crossing in the measured nu range"))
        tdvp_steps = [(nu, paper_tables.largest_admissible_step(group[(group["key"] == ("tdvp2", None)) & group["completed"]], 1e-4))
                      for nu, group in damped[damped["N_x"] == grid].groupby("nu")]
        if grid == display_grid:
            look = style.method_style("tdvp2")
            step_axis.plot([nu for nu, h in tdvp_steps if h], [h for _, h in tdvp_steps if h], color=look["color"],
                           marker=look["marker"], markersize=3, label=look["label"])
    step_axis.set_title(f"(c) N = {int(display_grid)} (top = largest step run)", fontsize=6)
    step_axis.set_ylabel(r"$h_{\max}$ at error $10^{-4}$")
    for grid, axis in speedup_axes.items():
        axis.axhline(1.0, color=style.INK, lw=0.8)
        axis.set_title(f"(d) N = {int(grid)}", fontsize=6)
    speedup_axes[grids[0]].set_ylabel(r"$S_p = W_{TDVP2} / W_{BUG_p}$ at error $10^{-4}$")
    for axis in axes:
        if axis.has_data():
            axis.set_xscale("log")
            axis.set_yscale("log")
        axis.set_xlabel(r"$\nu$")
    drawn = [axis for axis in speedup_axes.values() if axis.has_data()]
    if drawn:   # one speedup scale across the grids, always showing S = 1
        low = min(axis.get_ylim()[0] for axis in drawn)
        high = max(axis.get_ylim()[1] for axis in drawn)
        for axis in drawn:
            axis.set_ylim(min(low, 0.9), max(high, 1.1))
    handles, labels = step_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=6, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    style.save(figure, style.figure_path(4, "fig4cd_heat_crossover"))
    pd.DataFrame(crossover_rows).to_csv(style.output_dir("tables") / "fig4_crossover.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for axis, nu in zip(axes, (0.01, 0.1)):
        case = runs[(runs["nu"] == nu) & (runs["N_x"] == runs["N_x"].max())]
        work_precision_axis(axis, case[case["method"] != "exact_fft"])
        exact = case[case["method"] == "exact_fft"]
        if not exact.empty:
            axis.axhline(exact["wall_seconds"].min(), color=style.BASELINES["exact_fft"][1], ls=":", lw=0.9, label="exact FFT")
        axis.set_xlabel("field error at $T$")
        axis.text(0.03, 0.95, fr"$\nu$ = {nu:g}", transform=axis.transAxes, va="top", fontsize=6.5)
    axes[0].set_ylabel("wall time [s]")
    axes[1].legend(fontsize=4.8)
    figure.tight_layout()
    style.save(figure, style.figure_path(5, "fig5a_heat_work_precision"))


# USER 12-04: the grid stops at N = 256 (N = 512 drawn as a caveat). At h = 0.1-0.5 the BUG root's
# polynomial Krylov exponential stops converging once Lambda*h exceeds ~35 (steps.csv `converged`), so a
# larger grid only measures an unconverged solve; points with any unconverged root step are drawn hollow.
GRID_MAX_N = 256
GRID_CAVEAT_N = 512


def root_converged_all_steps(directories) -> pd.Series:
    """Per run: True when every step's root solve converged (BUG only; other methods record no flag)."""
    steps = paper_tables.read_table("steps.csv", *directories)
    if "converged" not in steps:
        return pd.Series(dtype=bool)
    flags = steps.dropna(subset=["converged"])
    flags = flags[flags["converged"].astype(str).str.lower().isin(["true", "false"])]
    return flags.groupby("run_id")["converged"].apply(lambda column: bool((column.astype(str).str.lower() == "true").all()))


def grid_figures(root: Path, target: float = 1e-6):
    runs, directories = load(root)
    runs = runs[runs["N_x"] <= GRID_CAVEAT_N].copy()
    runs["M"] = runs["N_x"] * runs["N_y"]
    runs["root_converged"] = runs["run_id"].map(root_converged_all_steps(directories)).fillna(True).astype(bool)
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    rows, unreached = [], []
    for key in ordered_keys(runs):
        look = style.method_style(*key)
        walls, memories, sizes, failed_sizes, flagged = [], [], [], [], []
        # QTT drivers record the state's stored coefficients, not a solver peak; classical drivers the
        # measured solver memory. The two are different quantities: QTT is drawn dashed ("state").
        compressed = key[0] == "bug" or str(key[0]).startswith("tdvp2")
        for size, group in runs[runs["key"] == key].groupby("M"):
            # completed runs at measured error <= target (a tolerance-met filter dropped every BUG run at N = 512)
            best = paper_tables.best_runtime(group[group["completed"]], target)
            failed = group[~group["completed"]]
            memory = None
            if best is not None:
                memory = 16.0 * best["max_stored_coefficients"] if compressed else best["peak_memory_bytes"]
            grid = int(group["N_x"].iloc[0])
            caveat = best is not None and (not best["root_converged"] or grid > GRID_MAX_N)
            rows.append(dict(method=key[0], order=key[1], N=grid, M=size, wall=None if best is None else best["wall_seconds"],
                             memory_bytes=memory, memory_kind="QTT state (16 B x stored coefficients)" if compressed
                             else "measured solver memory", failures=";".join(failed["failure_reason"].astype(str).unique()),
                             root_converged_all_steps=None if best is None else bool(best["root_converged"]),
                             caveat=caveat))
            if best is not None:
                sizes.append(size)
                walls.append(best["wall_seconds"])
                memories.append(memory)
                flagged.append(caveat)
            elif not failed.empty:
                failed_sizes.append(size)
        if not sizes:   # never reached the target at the steps run: named in the note, not the legend
            unreached.append(look["label"])
            continue
        axes[0].plot(sizes, walls, color=look["color"], marker=look["marker"], markersize=3, label=look["label"])
        axes[1].plot(sizes, memories, color=look["color"], marker=look["marker"], markersize=3, ls="--" if compressed else "-")
        hollow = [index for index, caveat in enumerate(flagged) if caveat]
        for axis, values in ((axes[0], walls), (axes[1], memories)):
            axis.scatter([sizes[index] for index in hollow], [values[index] for index in hollow], marker=look["marker"],
                         s=14, facecolors="white", edgecolors=look["color"], linewidths=0.8, zorder=4)
        if failed_sizes and walls:
            # a resource failure: a cross at the method's last measured wall, at the failed size
            axes[0].scatter(failed_sizes, [walls[-1]] * len(failed_sizes), marker="x", color=look["color"], zorder=3)
    axes[0].axvline(GRID_MAX_N ** 2, color=style.INK_SECONDARY, lw=0.6, ls=":")
    axes[0].text(0.03, 0.95, rf"hollow: BUG root unconverged on a step" "\n" rf"($\Lambda h \gtrsim 35$) or N = {GRID_CAVEAT_N} (caveat)",
                 transform=axes[0].transAxes, va="top", fontsize=5.5, color=style.INK_SECONDARY)
    axes[1].text(0.03, 0.95, "dashed: QTT state storage\nsolid: measured solver memory", transform=axes[1].transAxes,
                 va="top", fontsize=5.5, color=style.INK_SECONDARY)
    for axis, label in ((axes[0], f"wall at error $\\leq$ {target:g} [s]"), (axes[1], "memory [bytes]")):
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("grid points $M = N^2$")
        axis.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=len(labels), fontsize=5.5, frameon=False)
    if unreached:
        figure.text(0.5, 0.005, f"not at error $\\leq$ {target:g} at any step run: " + ", ".join(unreached),
                    ha="center", fontsize=5, color=style.INK_SECONDARY)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    style.save(figure, style.figure_path(5, "fig5bc_heat_grid_scaling"))
    pd.DataFrame(rows).to_csv(style.output_dir("tables") / "fig5_grid_scaling.csv", index=False)


# Fig. 1(c) arms (plan §3.3) in the validated categorical order; E (the default) takes slot 1
ABLATION_ARMS = {
    "default": ("E default", "#257de0", "o"), "fixed_both": ("A fixed CBE + Krylov", "#f47230", "s"),
    "fixed_krylov": ("B fixed Krylov", "#00b894", "D"), "fixed_cbe_sequential": ("C fixed CBE, sequential", "#f2a600", "^"),
    "sequential": ("D sequential Krylov", "#ee7fac", "v"), "exact_dd": ("exact DD probe", "#008a17", "P"),
    "rank_tail": ("rank_tail (former default)", "#6a4ce2", "X"),
}


def ablation_figures(root: Path):
    """Fig. 1(c): matched-error cost of each §3.3 arm, per problem (model) and BUG order; tables give
    W_arm(eps) / W_default(eps) (strict and completed-only)."""
    runs, _ = load(root)
    runs = runs[runs["method"] == "bug"].copy()
    runs["arm"] = runs["expansion_mode"].astype(str).str.split(":").str[0]
    panels = sorted({(model, int(order)) for model, order in zip(runs["model"], runs["order"])})
    figure, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.5), sharey=False, squeeze=False)
    rows = []
    for axis, (model, order) in zip(axes[0], panels):
        case = runs[(runs["model"] == model) & (runs["order"] == order) & runs["completed"]]
        for arm, (label, color, marker) in ABLATION_ARMS.items():
            group = case[case["arm"] == arm].sort_values("error_final")
            if group.empty:
                continue
            strict = group[group["tolerance_met"]]
            front = paper_tables.pareto_front(group)     # over completed runs; hollow = tolerance unmet
            axis.plot(front["error_final"], front["wall_seconds"], color=color, lw=1.0, label=label)
            axis.scatter(strict["error_final"], strict["wall_seconds"], marker=marker, s=10, color=color, edgecolors="white", linewidths=0.4, zorder=3)
            loose = group[~group["tolerance_met"]]
            axis.scatter(loose["error_final"], loose["wall_seconds"], marker=marker, s=10, facecolors="white", edgecolors=color, zorder=3)
            for target in TARGETS:
                for mode, points in (("strict", strict), ("completed", group)):
                    best = paper_tables.best_runtime(points, target)
                    reference_points = case[case["arm"] == "default"]
                    reference_points = reference_points[reference_points["tolerance_met"]] if mode == "strict" else reference_points
                    reference = paper_tables.best_runtime(reference_points, target)
                    rows.append(dict(model=model, order=order, arm=arm, target=target, mode=mode,
                                     wall=None if best is None else best["wall_seconds"],
                                     relative_to_default=None if best is None or reference is None
                                     else best["wall_seconds"] / reference["wall_seconds"],
                                     working_rank=None if best is None else best["max_working_rank"]))
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.invert_xaxis()
        axis.set_xlabel("error at $T$")
        axis.text(0.03, 0.95, f"{model}, BUG{order}", transform=axis.transAxes, va="top", fontsize=6.5)
    axes[0, 0].set_ylabel("wall time [s]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.14, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=5.5, frameon=False,
                  title="line: Pareto front over completed runs; hollow marker: tolerance unmet", title_fontsize=5.5)
    style.save(figure, style.figure_path(1, "fig1c_ablation"))
    pd.DataFrame(rows).to_csv(style.output_dir("tables") / "fig1c_ablation_matched_cost.csv", index=False)


if __name__ == "__main__":
    style.apply_style()
    command, root = sys.argv[1], Path(sys.argv[2])
    if command == "grid" and len(sys.argv) > 3:
        grid_figures(root, float(sys.argv[3]))          # the fixed target error of Fig. 5(b)
    else:
        {"xx": xx_figures, "heat": heat_figures, "grid": grid_figures, "ablation": ablation_figures}[command](root)
