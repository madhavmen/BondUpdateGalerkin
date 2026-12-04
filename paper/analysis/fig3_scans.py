"""Supplement to Figs. 2-3 (plan §4.1, §4.4, P2 checks) from the `pf3acc` accuracy scans.

  ceilings     error versus maxdim (rank ceiling) per method                  -> figure + table
  caps         default per-bond work ceiling versus relaxed_cap, per order and h -> table
  basis / trunc  error versus tol_basis (tight truncation) and versus tol_trunc     -> figure + tables
  symmetry     U(1) against no symmetry in ONE job: error difference, stored-coefficient and wall
               ratios (same node, same process class)                          -> table
  seeds        spread of the randomised CBE over seeds 1-5 (max / min error), default and rank_tail
  xxz_*        XXZ order test (Delta, N, tier): fitted slopes like Fig. 2a; N = 32 against the
               converged TDVP2 reference with its error estimate                -> figure + tables

Usage: python fig3_scans.py [root]   (default data/fig3/accuracy; task0 ... task8 / <label>/runs.csv)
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


def method_key(row):
    return ("bug", int(row["order"])) if row["method"] == "bug" else (str(row["method"]), None)


def runs_of(directory: Path) -> pd.DataFrame:
    runs = paper_tables.read_runs(directory)
    for column in ("error_final", "wall_seconds", "maxdim", "basis_tol", "trunc_tol", "h", "max_stored_coefficients", "seed"):
        if column in runs:
            runs[column] = pd.to_numeric(runs[column], errors="coerce")
    runs["key"] = runs.apply(method_key, axis=1)
    runs["variant"] = runs["expansion_mode"].astype(str).str.split(":").str[0]
    return runs


def sweep_axis(axis, runs, parameter):
    for key in sorted(runs["key"].unique(), key=lambda key: (key[0] != "bug", str(key))):
        look = style.method_style(*key)
        group = runs[(runs["key"] == key) & runs["completed"]].sort_values(parameter)
        axis.plot(group[parameter], group["error_final"], color=look["color"], marker=look["marker"], markersize=3,
                  label=look["label"])
    axis.set_xscale("log")
    axis.set_yscale("log")


def main():
    style.apply_style()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER / "data" / "fig3" / "accuracy"
    tables = style.output_dir("tables")
    labelled = {directory.name: directory for directory in sorted({path.parent for path in root.rglob("runs.csv")})}

    figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
    if "ceilings" in labelled:
        runs = runs_of(labelled["ceilings"])
        sweep_axis(axes[0], runs, "maxdim")
        axes[0].set_xscale("log", base=2)
        axes[0].set_xlabel("rank ceiling maxdim")
        axes[0].set_ylabel("state error at $T$")
        axes[0].legend(fontsize=5)
        runs[["key", "maxdim", "h", "error_final", "max_working_rank", "wall_seconds"]].to_csv(tables / "fig3_ceilings.csv", index=False)
    basis = pd.concat([runs_of(directory) for name, directory in labelled.items() if name.startswith("basis")] or [pd.DataFrame()])
    if not basis.empty:
        sweep_axis(axes[1], basis[basis["method"] == "bug"], "basis_tol")
        axes[1].set_xlabel("tol_basis (truncation 1e-12)")
        basis[["key", "basis_tol", "error_final", "max_working_rank", "tolerance_met"]].to_csv(tables / "fig3_basis_scan.csv", index=False)
    trunc = pd.concat([runs_of(directory) for name, directory in labelled.items() if name.startswith("trunc")] or [pd.DataFrame()])
    if not trunc.empty:
        sweep_axis(axes[2], trunc, "trunc_tol")
        axes[2].set_xlabel("tol_trunc (basis 1e-9)")
        trunc[["key", "trunc_tol", "error_final", "max_retained_rank", "tolerance_met"]].to_csv(tables / "fig3_trunc_scan.csv", index=False)
    figure.tight_layout()
    style.save(figure, style.figure_path(3, "fig3_ceiling_and_tolerance_scans", supplement=True))

    if "caps" in labelled:
        runs = runs_of(labelled["caps"])
        pivot = runs.pivot_table(index=["order", "h"], columns="variant", values=["error_final", "max_working_rank", "wall_seconds"])
        pivot.to_csv(tables / "fig3_work_cap_default_vs_relaxed.csv")
    if "symmetry_U1" in labelled and "symmetry_none" in labelled:
        with_symmetry, without = runs_of(labelled["symmetry_U1"]), runs_of(labelled["symmetry_none"])
        merged = with_symmetry.merge(without, on=["method", "order", "h"], suffixes=("_U1", "_none"))
        merged["error_difference"] = (merged["error_final_U1"] - merged["error_final_none"]).abs()
        merged["storage_ratio_none_over_U1"] = merged["max_stored_coefficients_none"] / merged["max_stored_coefficients_U1"]
        merged["wall_ratio_none_over_U1"] = merged["wall_seconds_none"] / merged["wall_seconds_U1"]
        merged[["method", "order", "h", "error_final_U1", "error_final_none", "error_difference",
                "storage_ratio_none_over_U1", "wall_ratio_none_over_U1"]].to_csv(tables / "fig3_symmetry_on_off.csv", index=False)
    if "seeds" in labelled:
        runs = runs_of(labelled["seeds"])
        spread = runs[runs["completed"]].groupby(["order", "h", "variant"])["error_final"].agg(["min", "max", "count"]).reset_index()
        spread["max_over_min"] = spread["max"] / spread["min"]
        spread.to_csv(tables / "fig3_seed_spread.csv", index=False)

    xxz = {name: directory for name, directory in labelled.items() if name.startswith("xxz_")}
    if xxz:
        slope_rows = []
        cases = sorted(xxz)
        columns = min(4, len(cases))
        rows = int(np.ceil(len(cases) / columns))
        figure, axes = plt.subplots(rows, columns, figsize=(1.75 * columns + 0.3, 1.75 * rows + 0.5), squeeze=False, sharey=True)
        for axis, name in zip(axes.flat, cases):
            runs = runs_of(xxz[name])
            floor = runs.loc[runs["completed"] & (runs["error_final"] > 0), "error_final"].min()
            for key in sorted(runs["key"].unique(), key=lambda key: (key[0] != "bug", str(key))):
                look = style.method_style(*key)
                group = runs[runs["key"] == key]
                resolved = group[group["completed"] & (group["error_final"] > 100 * floor)]
                slope = paper_tables.fitted_slope(resolved["h"], resolved["error_final"]) if len(resolved) >= 3 else None
                slope_rows.append(dict(case=name, method=key[0], order=key[1], fitted_slope=slope,
                                       reference_error_estimate=group["reference_error_estimate"].iloc[0]))
                style.plot_series(axis, group["h"], group["error_final"], look, met=group["tolerance_met"], completed=group["completed"])
            estimate = pd.to_numeric(runs["reference_error_estimate"], errors="coerce").max()
            if np.isfinite(estimate) and estimate > 0:
                axis.axhline(estimate, color=style.INK_SECONDARY, ls=":", lw=0.8)     # the converged reference's own error
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.text(0.03, 0.95, re.sub("_", " ", name.removeprefix("xxz_")), transform=axis.transAxes, va="top", fontsize=5.5)
        for axis in list(axes.flat)[len(cases):]:
            axis.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.supxlabel("step size $h$", fontsize=7, y=0.06)
        figure.supylabel("state error at $T$", fontsize=7)
        figure.tight_layout(rect=(0.02, 0.09, 1, 1))
        figure.legend(handles, labels, loc="lower center", ncol=5, fontsize=5.5)
        style.save(figure, style.figure_path(3, "fig3_xxz_orders", supplement=True))
        pd.DataFrame(slope_rows).to_csv(tables / "fig3_xxz_fitted_slopes.csv", index=False)


if __name__ == "__main__":
    main()
