"""Error vs wall time on the XX domain wall (USER 12-24: "it needs to be comparable error").

Same global order does not mean the same error constant (order scans: TDVP2 7.8e-5, one-site
CBE-TDVP 1.1e-4, BUG1 4.4e-4 at h = 0.05), so methods are compared at MATCHED ERROR: each method is
run over its own range of steps h and the plot shows what accuracy each buys per second.

Setting: L = 30, T = 30, maxdim 80 / 120, truncation 1e-12, basis tolerance 1e-10, error against the
exact free-fermion magnetisation every 0.4 (paper-v12, pxews 18926363, th-cl-hua nodes, 1 thread).
  BUG1 (engine default), TDVP2, one-site CBE-TDVP (its default):  h = 0.1, 0.05, 0.025, 0.0125
  BUG2 (engine default) and BUG2 (holdout-ranked CBE):            h = 0.2, 0.1, 0.05, 0.025
The BUG engine default is the fixed 4-column sketch keeping 2 directions with the Krylov chain capped
at 2 vectors (`DDQRExpansion()` from 2026-12-25); the holdout-ranked arm is the earlier default
(`mode = :rank_adaptive`, tolerance-only Krylov chain). One-site CBE-TDVP runs its default fixed
8-column sketch keeping 4 (with reorthogonalisation in these runs). The run folders were renamed
locally after the runs to these arm names.

Data:   data/xx_v5/ews_v12/<arm>_h<h>/runs.csv
Output: figures/xx/supplement/xx_error_vs_wall.{pdf,png} (rows: largest error over the trajectory,
        error at T; columns: maxdim), tables/xx_error_vs_wall.csv (every run) and
        tables/xx_wall_at_matched_error.csv (wall each arm needs for a target error, interpolated in
        log-log along the arm's cheapest-first front; empty when the target is outside its range).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

import style

PAPER = Path(__file__).resolve().parent.parent
DATA = PAPER / "data" / "xx_v5" / "ews_v12"
MAXDIMS = (80, 120)
ERROR_ROWS = (("error_max", "largest error over $t \\leq 30$"), ("error_final", "error at $T = 30$"))
TARGET_ERRORS = (1e-4, 5e-5, 2e-5, 1e-5)
WALL_TICKS = (200, 500, 1000, 2000, 5000)

# arm (folder prefix) -> look. BUG keeps its order hue from style.py; the two BUG2 expansions share it
# and differ by line style. One-site CBE-TDVP uses the slot xx_calibration.py gave it.
ARMS = {
    "bug1_default": dict(label="BUG1", color=style.BUG_ORDER_COLORS[1], marker="o", linestyle="-"),
    "bug2_default": dict(label="BUG2", color=style.BUG_ORDER_COLORS[2], marker="s", linestyle="-"),
    "bug2_rank_adaptive": dict(label="BUG2 (holdout-ranked CBE)", color=style.BUG_ORDER_COLORS[2], marker="s",
                               linestyle="--"),
    "tdvp1cbe": dict(label="1-site CBE-TDVP", color="#00b894", marker=">", linestyle="-"),
    "tdvp2": dict(label="TDVP2", **{key: value for key, value in zip(("color", "marker"), style.BASELINES["tdvp2"][1:])},
                  linestyle="-"),
}


def load_runs() -> pd.DataFrame:
    """One row per (arm, h, maxdim), with the arm read off the run folder name."""
    frames = []
    for runs_file in sorted(DATA.glob("*/runs.csv")):
        arm = runs_file.parent.name.rsplit("_h", 1)[0]
        frame = pd.read_csv(runs_file)
        frame["arm"] = arm
        frames.append(frame)
    runs = pd.concat(frames, ignore_index=True)
    unknown = set(runs["arm"]) - set(ARMS)
    if unknown:
        raise ValueError(f"run folders with no look in ARMS: {sorted(unknown)}")
    runs["seconds_per_step"] = runs["wall_seconds"] / runs["n_steps"]
    return runs


def cheapest_first_front(points: pd.DataFrame, error_column: str) -> pd.DataFrame:
    """The arm's runs sorted by wall, keeping only those more accurate than every cheaper one: on the
    truncation floor a smaller h costs more and is no more accurate, and must not be interpolated."""
    front, best_error = [], np.inf
    for _, row in points.sort_values("wall_seconds").iterrows():
        if row[error_column] < best_error:
            front.append(row)
            best_error = row[error_column]
    return pd.DataFrame(front)


def wall_at_error(front: pd.DataFrame, error_column: str, target: float) -> tuple[float, str]:
    """(wall, status) at `target` along a front, interpolated in log-log. status `upper_bound`: the
    arm's cheapest run is already more accurate than the target, so its wall only bounds the cost from
    above (a larger h was not run); `unreached`: no run of the arm reaches the target (NaN wall)."""
    errors, walls = front[error_column].to_numpy(float), front["wall_seconds"].to_numpy(float)
    if len(front) == 0 or target < errors.min():
        return np.nan, "unreached"
    if target >= errors.max():
        return float(walls[0]), "upper_bound"
    # errors fall along the front, np.interp needs them rising
    return float(np.exp(np.interp(np.log(target), np.log(errors[::-1]), np.log(walls[::-1])))), "interpolated"


def matched_error_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for error_column, _ in ERROR_ROWS:
        for maxdim in MAXDIMS:
            for arm in ARMS:
                points = runs[(runs["arm"] == arm) & (runs["maxdim"] == maxdim) & runs["completed"]]
                front = cheapest_first_front(points, error_column)
                for target in TARGET_ERRORS:
                    wall, status = wall_at_error(front, error_column, target)
                    rows.append(dict(error=error_column, maxdim=maxdim, arm=arm, target_error=target,
                                     wall_seconds=wall, status=status))
    table = pd.DataFrame(rows)
    # wall relative to TDVP2 at the same error, maxdim and target
    tdvp2_wall = table[table["arm"] == "tdvp2"].set_index(["error", "maxdim", "target_error"])["wall_seconds"]
    table["wall_over_tdvp2"] = [
        row.wall_seconds / tdvp2_wall.get((row.error, row.maxdim, row.target_error), np.nan)
        for row in table.itertuples()
    ]
    return table


def plot(runs: pd.DataFrame) -> plt.Figure:
    figure, axes = plt.subplots(len(ERROR_ROWS), len(MAXDIMS), figsize=(6.8, 5.0), sharex=True, sharey="row")
    for row_index, (error_column, error_label) in enumerate(ERROR_ROWS):
        for column_index, maxdim in enumerate(MAXDIMS):
            axis = axes[row_index, column_index]
            for arm, look in ARMS.items():
                points = runs[(runs["arm"] == arm) & (runs["maxdim"] == maxdim)].sort_values("h")
                axis.plot(points["wall_seconds"], points[error_column], color=look["color"], marker=look["marker"],
                          linestyle=look["linestyle"], label=look["label"], markersize=4.2,
                          markeredgecolor="white", markeredgewidth=0.5)
            axis.set_xscale("log")
            axis.set_yscale("log")
            # plain-number ticks: the runs span less than two decades of wall
            axis.xaxis.set_major_locator(FixedLocator(WALL_TICKS))
            axis.xaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in WALL_TICKS]))
            axis.xaxis.set_minor_formatter(NullFormatter())
            if row_index == 0:
                axis.set_title(f"maxdim {maxdim}", color=style.INK)
            if row_index == len(ERROR_ROWS) - 1:
                axis.set_xlabel("wall time (s), T = 30")
            if column_index == 0:
                axis.set_ylabel(error_label)
    axes[0, 0].legend(loc="lower left")
    # the step of each point, instead of per-point labels that collide where the curves bunch
    axes[0, 1].text(0.98, 0.97, "h halves left to right along each line\nBUG2: 0.2 to 0.025; others: 0.1 to 0.0125",
                    transform=axes[0, 1].transAxes, ha="right", va="top", fontsize=6, color=style.INK_SECONDARY)
    figure.tight_layout()
    return figure


def main() -> None:
    style.apply_style()
    runs = load_runs()
    tables = style.output_dir("tables")
    columns = ["arm", "maxdim", "h", "n_steps", "completed", "error_max", "error_final", "wall_seconds",
               "seconds_per_step", "max_retained_rank", "max_working_rank", "host", "run_id"]
    runs.sort_values(["arm", "maxdim", "h"])[columns].to_csv(tables / "xx_error_vs_wall.csv", index=False)
    matched = matched_error_table(runs)
    matched.to_csv(tables / "xx_wall_at_matched_error.csv", index=False)
    style.save(plot(runs), style.figure_path("xx", "xx_error_vs_wall", supplement=True))
    # wall (s) per arm; "<=" marks an upper bound, "-" a target the arm never reaches
    matched["cell"] = [
        "-" if row.status == "unreached" else ("<=" if row.status == "upper_bound" else "") + f"{row.wall_seconds:.0f}"
        for row in matched.itertuples()
    ]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(matched.pivot_table(index=["error", "maxdim", "target_error"], columns="arm", values="cell",
                                  aggfunc="first")[list(ARMS)])


if __name__ == "__main__":
    main()
