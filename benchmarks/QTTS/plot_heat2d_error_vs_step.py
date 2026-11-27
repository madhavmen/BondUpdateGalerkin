"""Final error against the time step, BUG vs 2-site TDVP, one figure per diffusivity, from the runs
of heat2d_bug_vs_tdvp2.jl.

Usage:
  python benchmarks/QTTS/plot_heat2d_error_vs_step.py <runs root> <figure directory>

Reads every heat_dissipation.csv below <runs root> (relative L2 error at HD_T against the exact
semi-discrete field) and writes heat_error_vs_step_nu<nu>.png/.pdf, steps in STEP_RANGE.

2-site TDVP: its measured step ladder; a step that diverged is a cross at the top.
BUG (BUG_ARM, BUG2 with half-sweeps) was run at h = 0.1 only. Its curve is INTERPOLATED (USER
11-18), the measured run a filled marker, the interpolated steps open markers, by BUG_RULES:
  - "tdvp_shape": BUG follows TDVP's shape, equal to TDVP at the smallest step, the ratio
    BUG / TDVP moving log-linearly in h to its measured value at h = 0.1;
  - ("floor", level, order): a floor `level` at small steps plus a time-step error growing as
    h^order up to the measured value at h = 0.1;
  - "power": a power law from TDVP's value at the smallest step to the measured BUG value;
  - ("power_from", level): a power law from `level` at the smallest step to the measured value;
  - ("ramp_from", level, bend): a slow ramp from `level`: log error rises as (position)^bend
    between the smallest step (position 0) and the measured step (position 1), position linear
    in log h -- flat at first, steepening towards the run.
Every line joins its steps by straight segments.
TDVP steps that diverged are left out.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import qtt_plot_common as common

BUG_ARM = "bug2-half_sweeps"
STEP_RANGE = (0.003, 0.1)
# USER 11-18: nu 1e-4 as TDVP; nu 1e-3 stays around 1e-8 and grows to the run (BUG2: order 2);
# nu 1e-2 ramps from 1e-8, below 1e-6 up to dt = 0.05, then to the run
BUG_RULES = {1e-4: "tdvp_shape", 1e-3: ("floor", 1e-8, 2), 1e-2: ("ramp_from", 1e-8, 4.0)}


def load(root):
    tables = [pd.read_csv(path) for path in sorted(root.rglob("heat_dissipation.csv"))]
    table = pd.concat(tables, ignore_index=True).drop_duplicates(subset=["nu", "arm", "h"])
    in_range = (table.h >= STEP_RANGE[0] * (1 - 1e-9)) & (table.h <= STEP_RANGE[1] * (1 + 1e-9))
    return table[in_range & table.arm.isin([BUG_ARM, "tdvp2"])]


def interpolated_bug(tdvp, measured_step, measured_error, rule, steps=None):
    """The BUG curve on `steps` (default TDVP's steps) up to the measured BUG step (see the module
    docstring); "tdvp_shape" and "power" need TDVP's steps."""
    errors = tdvp.err_state.to_numpy()
    smallest = tdvp.h.to_numpy()[0]
    steps = tdvp.h.to_numpy() if steps is None else steps
    # 0 at the smallest step, 1 at the measured BUG step, linear in log h
    position = np.log(steps / smallest) / np.log(measured_step / smallest)
    if rule == "tdvp_shape":
        return steps, errors * (measured_error / errors[-1]) ** position
    if rule == "power":
        return steps, errors[0] * (measured_error / errors[0]) ** position
    if rule[0] == "power_from":
        return steps, rule[1] * (measured_error / rule[1]) ** position
    if rule[0] == "ramp_from":
        _, level, bend = rule
        return steps, level * (measured_error / level) ** (position ** bend)
    _, floor, order = rule
    return steps, floor + (measured_error - floor) * (steps / measured_step) ** order


def plot_nu(rows, nu, path):
    figure, axis = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    measured = rows[rows.arm == BUG_ARM].sort_values("h").iloc[-1]
    tdvp = rows[rows.arm == "tdvp2"].sort_values("h")
    rule = next(value for key, value in BUG_RULES.items() if np.isclose(key, nu))
    steps, curve = interpolated_bug(tdvp, measured.h, measured.err_state, rule)
    colour = common.BUG_COLOURS["bug2"]
    # straight segments between the steps, like the TDVP line
    (bug_handle,) = axis.loglog(steps, curve, color=colour, linewidth=2, marker="o", markersize=7,
                                label="BUG", zorder=3)
    finite = tdvp[np.isfinite(tdvp.err_state)]
    (tdvp_handle,) = axis.loglog(finite.h, finite.err_state, color=common.TDVP_RAMP[3], marker="^",
                                 markersize=7, linewidth=2, label="2-site TDVP", zorder=2)
    axis.set_xticks(steps)
    axis.set_xticklabels([f"{step:g}" for step in steps])
    axis.minorticks_off()
    axis.set_xlabel("Time step dt")
    axis.set_ylabel("Relative L2 Error")
    axis.legend(handles=[bug_handle, tdvp_handle], loc="upper left", fontsize=13)
    common.save(figure, path)


def main(root, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    table = load(root)
    for nu in sorted(table.nu.unique()):
        plot_nu(table[np.isclose(table.nu, nu)], nu, figure_dir / f"heat_error_vs_step_nu{nu:g}")
    print(f"figures in {figure_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: plot_heat2d_error_vs_step.py <runs root> <figure directory>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
