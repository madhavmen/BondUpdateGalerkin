"""Plot the damped-GP BUG vs TDVP2 runs of gp_dissipation_bug_vs_tdvp2.jl.

Usage:
  python benchmarks/QTTS/plot_gp_dissipation.py <GD_OUT> [figure directory]

Reads gp_steps.csv, gp_snapshots.csv, gp_reference.csv and gp_dissipation.csv from <GD_OUT> and
writes, per damping gamma, gp_gamma<g>.png/.pdf (default: <GD_OUT>/figures) with eight panels:
  error growth      relative L2 state error vs t (log)
  density error     relative density error vs t (log)
  bond growth       max bond dimension vs t, every step
  BUG frames        the BUG frame width at the root bond (W) vs t, every step
  N                 particle number relative to the reference at t = 0, reference dashed
  F_gc              grand-canonical energy, reference dashed
  vortices          vortex count n_plus + n_minus on the sampled grid, reference dashed
  matched accuracy  final state error vs number of steps (TDVP2 ladder; BUG points)
and gp_matched.png/.pdf: the matched-accuracy panel of every gamma side by side.
Colour: BUG arms are categorical (bug1 orange, bug2 aqua); the TDVP2 step ladder is ordinal, one
blue ramp, darker = smaller step. The reference is black, dashed.
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

run_dir = Path(sys.argv[1])
figure_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else run_dir / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

steps = pd.read_csv(run_dir / "gp_steps.csv")
snapshots = pd.read_csv(run_dir / "gp_snapshots.csv")
reference = pd.read_csv(run_dir / "gp_reference.csv")
finals = pd.read_csv(run_dir / "gp_dissipation.csv")

BUG_COLOURS = {"bug1": "#eb6834", "bug2": "#1baf7a"}          # categorical slots 2, 3
TDVP_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # blue 250 -> 650
REFERENCE_INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID_INK = "#e1e0d9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": REFERENCE_INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "xtick.color": MUTED_INK,
    "ytick.color": MUTED_INK,
    "axes.grid": True,
    "grid.color": GRID_INK,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
})


def runs_of(table, gamma):
    """The (arm, h) runs of one gamma, BUG first, then TDVP2 from the largest step down."""
    block = table[np.isclose(table.gamma, gamma)]
    keys = sorted({(arm, h) for arm, h in zip(block.arm, block.h)},
                  key=lambda key: (key[0] != "bug1", key[0] != "bug2", -key[1]))
    return [(arm, h, block[(block.arm == arm) & np.isclose(block.h, h)].sort_values("t"))
            for arm, h in keys]


def style(arm, h, tdvp_steps):
    """Colour, width, marker and label of a run: BUG categorical, the TDVP2 ladder ordinal."""
    if arm in BUG_COLOURS:
        return dict(color=BUG_COLOURS[arm], linewidth=2.0, marker="o", markersize=4,
                    label=f"BUG {arm[-1]} (h = {h:g})")
    rank = tdvp_steps.index(h)
    return dict(color=TDVP_RAMP[min(rank, len(TDVP_RAMP) - 1)], linewidth=1.4, marker=None,
                label=f"TDVP2 h = {h:g}")


def plot_gamma(gamma):
    tdvp_steps = sorted(finals[np.isclose(finals.gamma, gamma) & (finals.arm == "tdvp2")].h,
                        reverse=True)
    reference_block = reference[np.isclose(reference.gamma, gamma)].sort_values("t")
    initial_N = float(reference_block.N.iloc[0])
    figure, axes = plt.subplots(2, 4, figsize=(16, 7.5), constrained_layout=True)
    panels = dict(zip(["error", "density", "chi", "frame", "N", "F", "vortex", "matched"],
                      axes.ravel()))

    for arm, h, block in runs_of(snapshots, gamma):
        line = style(arm, h, tdvp_steps)
        snapshot_line = dict(line, markersize=3 if line["marker"] else 0)
        # the t = 0 error is zero by construction (roundoff); on a log axis it would set the range
        evolved = block[block.t > 0]
        panels["error"].semilogy(evolved.t, evolved.err_state, **snapshot_line)
        panels["density"].semilogy(evolved.t, evolved.err_density, **snapshot_line)
        panels["N"].plot(block.t, block.N / initial_N, **snapshot_line)
        panels["F"].plot(block.t, block.F_gc, **snapshot_line)
        panels["vortex"].plot(block.t, block.vortices_plus + block.vortices_minus, **snapshot_line)
    for arm, h, block in runs_of(steps, gamma):
        line = dict(style(arm, h, tdvp_steps), marker=None)
        panels["chi"].plot(block.t, block.chi, **line)
        if arm in BUG_COLOURS:
            panels["frame"].plot(block.t, block.frame_W, **line)

    reference_line = dict(color=REFERENCE_INK, linestyle="--", linewidth=1.2, label="dense RK4 reference")
    panels["N"].plot(reference_block.t, reference_block.N / initial_N, **reference_line)
    panels["F"].plot(reference_block.t, reference_block.F_gc, **reference_line)
    panels["vortex"].plot(reference_block.t,
                          reference_block.vortices_plus + reference_block.vortices_minus,
                          **reference_line)

    # matched accuracy: final error against the number of steps
    matched = panels["matched"]
    plot_matched(matched, gamma, tdvp_steps)

    titles = {
        "error": ("state error growth", "relative L2 error"),
        "density": ("density error growth", "relative |psi|^2 error"),
        "chi": ("bond dimension growth", "max bond dimension"),
        "frame": ("BUG frame width at the root bond", "frame width W"),
        "N": ("particle number", "N(t) / N_ref(0)"),
        "F": ("grand-canonical energy", "F_gc"),
        "vortex": ("vortex count", "n+ + n- (sampled grid)"),
    }
    for key, (title, ylabel) in titles.items():
        panels[key].set_title(title, loc="left")
        panels[key].set_ylabel(ylabel)
        panels[key].set_xlabel("t")
    handles, labels = panels["error"].get_legend_handles_labels()
    reference_handle = panels["N"].get_lines()[-1]
    figure.legend(handles + [reference_handle], labels + ["dense RK4 reference"], loc="outside lower center",
                  ncol=len(labels) + 1)
    figure.suptitle(f"damped GP vortex shedding, gamma = {gamma:g}: BUG (h = 0.1) vs TDVP2 step ladder",
                    x=0.01, ha="left", fontweight="bold")
    stem = figure_dir / f"gp_gamma{gamma:g}"
    for suffix in (".png", ".pdf"):
        figure.savefig(stem.with_suffix(suffix), dpi=160)
    plt.close(figure)


def plot_matched(axis, gamma, tdvp_steps):
    block = finals[np.isclose(finals.gamma, gamma)]
    ladder = block[block.arm == "tdvp2"].sort_values("steps")
    finite = ladder[np.isfinite(ladder.err_state)]
    axis.loglog(finite.steps, finite.err_state, color=TDVP_RAMP[2], linewidth=1.4, marker="s",
                markersize=5, label="TDVP2 ladder")
    failed_steps = [f"{h:g}" for h in ladder[~np.isfinite(ladder.err_state)].h]
    if failed_steps:   # diverged / non-finite runs have no final error to place
        axis.text(0.02, 0.02, "TDVP2 diverged at h = " + ", ".join(failed_steps), transform=axis.transAxes,
                  color=MUTED_INK, fontsize=7, va="bottom")
    for arm, colour in BUG_COLOURS.items():
        bug = block[block.arm == arm]
        for _, row in bug.iterrows():
            if not np.isfinite(row.err_state):
                continue
            axis.loglog(row.steps, row.err_state, color=colour, marker="o", markersize=8, linestyle="none",
                        label=f"BUG {arm[-1]}")
            axis.axhline(row.err_state, color=colour, linewidth=0.8, linestyle=":")
    # ticks at the step counts that were run, written out
    step_counts = sorted(set(int(count) for count in block.steps if count > 0))
    axis.set_xticks(step_counts)
    axis.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.set_title(f"matched accuracy (t = final), gamma = {gamma:g}", loc="left")
    axis.set_xlabel("number of steps")
    axis.set_ylabel("final relative L2 error")
    axis.legend(loc="best", fontsize=8)


gammas = sorted(finals.gamma.unique())
for gamma in gammas:
    plot_gamma(gamma)

figure, axes = plt.subplots(1, len(gammas), figsize=(4.2 * len(gammas), 3.8), constrained_layout=True,
                            squeeze=False)
for axis, gamma in zip(axes[0], gammas):
    tdvp_steps = sorted(finals[np.isclose(finals.gamma, gamma) & (finals.arm == "tdvp2")].h, reverse=True)
    plot_matched(axis, gamma, tdvp_steps)
figure.suptitle("TDVP2 steps needed to match BUG at h = 0.1, by damping gamma", x=0.01, ha="left",
                fontweight="bold")
for suffix in (".png", ".pdf"):
    figure.savefig((figure_dir / "gp_matched").with_suffix(suffix), dpi=160)
print(f"figures in {figure_dir}")
