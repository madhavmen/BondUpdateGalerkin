"""Bond dimension of the evolving state against time, BUG vs 2-site TDVP at a fixed step, one figure
per diffusivity, from the runs of heat2d_bug_vs_tdvp2.jl (measured, every step).

Usage:
  python benchmarks/QTTS/plot_heat2d_bond_dimension.py <runs root> <figure directory> [dt]

Reads heat_steps.csv (largest bond dimension after every step) and heat_snapshots.csv (the t = 0
rank) below <runs root> and writes heat_bond_dimension_nu<nu>.png/.pdf. BUG is BUG_ARM (BUG2 with
half-sweeps) at dt; 2-site TDVP is the run at dt, or, where that diverged, the largest step that
ran stably (named in the legend). BUG circles, TDVP triangles, no title.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import qtt_plot_common as common

BUG_ARM = "bug2-half_sweeps"
MARKERS_PER_LINE = 12


def load(root, name):
    tables = [pd.read_csv(path) for path in sorted(root.rglob(name))]
    return pd.concat(tables, ignore_index=True)


def chi_against_time(steps, snapshots, nu, arm, h):
    """(t, chi) of one run from t = 0, or None if it has no steps (diverged at once)."""
    rows = steps[np.isclose(steps.nu, nu) & (steps.arm == arm) & np.isclose(steps.h, h)]
    if rows.empty:
        return None
    rows = rows.sort_values("t")
    start = snapshots[np.isclose(snapshots.nu, nu) & (snapshots.arm == arm)
                      & np.isclose(snapshots.h, h) & np.isclose(snapshots.t, 0.0)]
    times = np.concatenate([[0.0], rows.t.to_numpy()])
    chis = np.concatenate([[int(start.chi.iloc[0])], rows.chi.to_numpy()])
    return times, chis


STABLE_A_MAX = 1.1  # backward amplification of a stable TDVP run (heat2d: 1.0001-1.05 when stable)


def stable_tdvp_step(finals, nu, h):
    """dt itself if TDVP reached the end there, else the largest TDVP step that ran stably
    (finished AND backward amplification <= STABLE_A_MAX: a run can finish while blowing up)."""
    tdvp = finals[np.isclose(finals.nu, nu) & (finals.arm == "tdvp2")]
    if np.any(np.isclose(tdvp.h, h) & np.isfinite(tdvp.err_state)):
        return h
    stable = tdvp[np.isfinite(tdvp.err_state) & (tdvp.A_max <= STABLE_A_MAX)]
    return float(stable.h.max())


def plot_nu(steps, snapshots, finals, nu, h, path):
    figure, axis = plt.subplots(figsize=(5.6, 3.9), constrained_layout=True)
    tdvp_step = stable_tdvp_step(finals, nu, h)
    curves = [
        (BUG_ARM, h, common.BUG_COLOURS["bug2"], "o", "BUG", 0),
        ("tdvp2", tdvp_step, common.TDVP_RAMP[3], "^",
         "2-site TDVP" + ("" if np.isclose(tdvp_step, h) else f" (dt = {tdvp_step:g})"), 1),
    ]
    for arm, step, colour, marker, label, offset in curves:
        curve = chi_against_time(steps, snapshots, nu, arm, step)
        if curve is None:
            continue
        times, chis = curve
        spacing = max(1, len(times) // MARKERS_PER_LINE)
        # staggered markers so coinciding lines both stay visible
        axis.plot(times, chis, color=colour, marker=marker, markersize=6, linewidth=2,
                  markevery=(offset * spacing // 2, spacing), label=label)
    axis.set_xlabel("time t")
    axis.set_ylabel("bond dimension")
    axis.legend(loc="best", fontsize=13)
    common.save(figure, path)


def main(root, figure_dir, h):
    figure_dir.mkdir(parents=True, exist_ok=True)
    steps = load(root, "heat_steps.csv")
    snapshots = load(root, "heat_snapshots.csv")
    finals = load(root, "heat_dissipation.csv")
    for nu in sorted(finals.nu.unique()):
        plot_nu(steps, snapshots, finals, nu, h, figure_dir / f"heat_bond_dimension_nu{nu:g}")
    print(f"figures in {figure_dir}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: plot_heat2d_bond_dimension.py <runs root> <figure directory> [dt]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) == 4 else 0.1)
