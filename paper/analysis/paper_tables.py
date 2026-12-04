"""Readers and the §2.4 quantities of BUG_benchmark_and_figure_plan.md over the paper's raw tables.

Every driver in paper/ writes `runs.csv` (one row per configuration, the §8 schema of
paper/common/records.jl) and per-step / per-snapshot tables keyed by `run_id`. This module reads any
number of run directories, keeps only SUCCESSFUL points where the plan requires them (completed and
tolerance met), and computes:

- observed orders between consecutive halvings, p_obs = log2(E(h) / E(h/2)) (§2.2);
- the error-vs-cost Pareto front of a method (§2.4);
- W_m(eps) = min wall over successful runs with error <= eps, and h_max(m, eps) (§2.4);
- S_p(eps) = W_TDVP2(eps) / W_BUG,p(eps) and R_p(eps) = D_work^BUG / D_work^TDVP2 at the
  minimum-runtime configurations (§2.4).

No value is interpolated or extrapolated: a target no run meets is reported as missing.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

TRUE_VALUES = {"true", "True", "1"}


def read_runs(*directories: str | Path) -> pd.DataFrame:
    """All `runs.csv` rows of the given directories (each row tagged with its `source` directory)."""
    frames = []
    for directory in directories:
        table = pd.read_csv(Path(directory) / "runs.csv", dtype={"run_id": str})
        table["source"] = str(directory)
        frames.append(table)
    runs = pd.concat(frames, ignore_index=True)
    for column in ("completed", "closure_checks"):
        if column in runs:
            runs[column] = runs[column].astype(str).isin(TRUE_VALUES)
    if "tolerance_met" in runs:
        # empty = no step budget (classical solvers, TDVP2): not applicable, so it does not fail the run
        recorded = runs["tolerance_met"].notna() & (runs["tolerance_met"].astype(str) != "")
        runs["tolerance_met"] = ~recorded | runs["tolerance_met"].astype(str).isin(TRUE_VALUES)
    return runs


# USER 12-03: timed comparisons are BUG1/2 against two-site TDVP (the same integration order); the
# higher-order methods (BUG3/4 and the order-3/4 baselines) only show the order scaling.
HIGHER_ORDER_BASELINES = ("tdvp2_cf3", "tdvp2_cf4", "split_step4")


def in_timed_comparison(key) -> bool:
    """Whether a `(method, order)` key belongs in a wall-time / rank-cost panel (BUG3/4 and the order-3/4
    baselines do not: they appear in the order panels only)."""
    method, order = key
    if method in ("bug", "bug_frozen"):
        return order is not None and int(order) <= 2
    return method not in HIGHER_ORDER_BASELINES


def run_directories(roots) -> list[Path]:
    """Every directory holding a runs.csv under one root or a comma-separated list of roots (timing and
    order-scaling data of one figure live in separate trees)."""
    roots = roots.split(",") if isinstance(roots, str) else roots
    found = {path.parent for root in roots for path in Path(root).rglob("runs.csv")}
    return sorted(found, key=str)


def read_table(name: str, *directories: str | Path) -> pd.DataFrame:
    """A per-step or per-snapshot table (`steps.csv`, `snapshots.csv`) of the given directories."""
    frames = [pd.read_csv(Path(directory) / name, dtype={"run_id": str}) for directory in directories
              if (Path(directory) / name).exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def method_label(row: pd.Series) -> str:
    """`BUG p` for BUG rows (with the ablation variant when not the default), else the method name."""
    if row["method"] == "bug":
        variant = str(row.get("expansion_mode", "default:")).split(":")[0]
        suffix = "" if variant in ("default", "nan") else f" [{variant}]"
        return f"BUG{int(row['order'])}{suffix}"
    return str(row["method"]).upper()


def successful(runs: pd.DataFrame, require_tolerance: bool = True) -> pd.DataFrame:
    """Completed runs with a finite error (and, by default, every step's budget met: §2.3)."""
    keep = runs["completed"] & np.isfinite(runs["error_final"].astype(float))
    if require_tolerance and "tolerance_met" in runs:
        keep &= runs["tolerance_met"] | runs["tolerance_met"].isna()
    return runs[keep]


def observed_orders(runs: pd.DataFrame, error_column: str = "error_final", group_columns=("label",)) -> pd.DataFrame:
    """p_obs for every exact halving h -> h/2 within each group, with both errors (§2.2)."""
    rows = []
    for key, group in runs.groupby(list(group_columns)):
        ordered = group.sort_values("h", ascending=False)
        steps, errors = ordered["h"].to_numpy(float), ordered[error_column].to_numpy(float)
        for index in range(len(steps) - 1):
            if math.isclose(steps[index], 2 * steps[index + 1], rel_tol=1e-9) and errors[index + 1] > 0:
                rows.append(dict(zip(group_columns, key if isinstance(key, tuple) else (key,)),
                                 h=steps[index], h_half=steps[index + 1], error=errors[index],
                                 error_half=errors[index + 1],
                                 p_obs=math.log2(errors[index] / errors[index + 1])))
    return pd.DataFrame(rows)


def fitted_slope(steps, errors) -> float:
    """Least-squares slope of log(error) against log(h) over the given (resolved) points."""
    return float(np.polyfit(np.log(np.asarray(steps, float)), np.log(np.asarray(errors, float)), 1)[0])


def pareto_front(points: pd.DataFrame, cost: str = "wall_seconds", error: str = "error_final") -> pd.DataFrame:
    """The points no other point beats in both cost and error, sorted by cost."""
    ordered = points.sort_values([cost, error])
    front, best = [], math.inf
    for _, row in ordered.iterrows():
        if row[error] < best:
            front.append(row)
            best = row[error]
    return pd.DataFrame(front)


def best_runtime(points: pd.DataFrame, target: float, cost: str = "wall_seconds", error: str = "error_final"):
    """W_m(eps): the cheapest successful point with error <= target, or None (§2.4)."""
    meeting = points[points[error] <= target]
    return None if meeting.empty else meeting.loc[meeting[cost].idxmin()]


def largest_admissible_step(points: pd.DataFrame, target: float, error: str = "error_final"):
    """h_max(m, eps): the largest tested step whose run meets the target, or None (§2.4)."""
    meeting = points[points[error] <= target]
    return None if meeting.empty else float(meeting["h"].max())


def matched_speedups(runs: pd.DataFrame, targets, baseline: str = "TDVP2") -> pd.DataFrame:
    """S_p(eps) and R_p(eps) for every BUG label against `baseline`, per target error (§2.4)."""
    points = successful(runs).copy()
    points["label"] = points.apply(method_label, axis=1)
    baseline_points = points[points["label"] == baseline]
    rows = []
    for label, group in points[points["label"] != baseline].groupby("label"):
        for target in targets:
            bug, reference = best_runtime(group, target), best_runtime(baseline_points, target)
            rows.append(dict(
                label=label, target=target,
                bug_wall=None if bug is None else bug["wall_seconds"],
                baseline_wall=None if reference is None else reference["wall_seconds"],
                speedup=None if bug is None or reference is None else reference["wall_seconds"] / bug["wall_seconds"],
                rank_ratio=None if bug is None or reference is None else bug["max_working_rank"] / reference["max_working_rank"],
                bug_h=None if bug is None else bug["h"], baseline_h=None if reference is None else reference["h"],
            ))
    return pd.DataFrame(rows)
