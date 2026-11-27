"""Shared pieces of the QTT BUG-vs-TDVP2 plots (plot_gp_dissipation.py, plot_heat2d.py).

Colour: BUG orders are categorical in the validated palette's fixed order (bug1 orange, bug2 aqua,
bug3 yellow, bug4 magenta, bug2s green, bug2nk violet; slot 1 blue is the TDVP2 ramp); their
parallel modes (serial, half-sweeps, K/L/S) are told apart by line style and marker, never by
colour. The TDVP2 step ladder is ordinal: one blue ramp, darker = smaller step; the other TDVP2
ladders (tdvp2s split, tdvp2m / tdvp3 / tdvp4 on the BUG route) are the same ramp with their own
line style and marker (TDVP_ARMS). References are black, dashed. Three
BUG colours are below 3:1 against the surface, so every series also carries a legend entry and a
marker or line style.
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

BUG_COLOURS = {"bug1": "#eb6834", "bug2": "#1baf7a", "bug3": "#eda100", "bug4": "#e87ba4",
               "bug2nk": "#6250d6", "bug2s": "#008300"}
BUG_NAMES = {"bug1": "BUG 1", "bug2": "BUG 2", "bug3": "BUG 3", "bug4": "BUG 4",
             "bug2nk": "BUG 2 Newton-GMRES", "bug2s": "BUG 2 split"}
# the TDVP2 ladders (one blue ramp, told apart by line style and marker): plain (lagged density),
# the Strang split around a linear TDVP2 step, and the BUG arms' own nonlinear route with TDVP2 as
# the linear integrator (tdvp2m = bug2's exponential midpoint, tdvp3 / tdvp4 = bug3 / bug4's CF Magnus)
TDVP_ARMS = {"tdvp2": dict(linestyle="-", marker="s", name="TDVP2"),
             "tdvp2s": dict(linestyle="--", marker="D", name="TDVP2 split"),
             "tdvp2m": dict(linestyle=":", marker="v", name="TDVP2 midpoint (order 2)"),
             "tdvp3": dict(linestyle="-.", marker="^", name="TDVP2 CF Magnus (order 3)"),
             "tdvp4": dict(linestyle=(0, (6, 2)), marker="P", name="TDVP2 CF Magnus (order 4)")}
BUG_MODES = {
    "serial": dict(linestyle=":", marker="^", name="serial"),
    "half_sweeps": dict(linestyle="-", marker="o", name="half-sweeps"),
    "full": dict(linestyle="--", marker="s", name="K/L/S"),
}
TDVP_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]  # blue 250 -> 700
REFERENCE_INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID_INK = "#e1e0d9"
SURFACE = "#fcfcfb"
# images: a one-hue sequential ramp (light = low) and a blue / neutral / orange diverging map
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_ramp", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_orange", ["#104281", "#5598e7", "#e9e8e4", "#ef8a5c", "#a8401a"])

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
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def directories(argv):
    """(run directory, figure directory) from the command line: <out> [figure directory]."""
    run_dir = Path(argv[1])
    figure_dir = Path(argv[2]) if len(argv) > 2 else run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, figure_dir


def read_table(run_dir, figure_dir, name, required=True):
    """One table, from <out> itself or merged over every job directory below it."""
    if (run_dir / name).exists() and (run_dir / name).stat().st_size > 0:
        table = pd.read_csv(run_dir / name)
        table["source"] = str(run_dir)
        return table
    parts = []
    for path in sorted(run_dir.rglob(name)):
        if path.stat().st_size == 0 or figure_dir in path.parents:
            continue
        part = pd.read_csv(path)
        part["source"] = str(path.parent)     # where its field images live
        parts.append(part)
    parts = [part for part in parts if not part.empty]
    if not parts:
        if required:
            sys.exit(f"no {name} in or below {run_dir}")
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def bug_parts(arm):
    """(order name, parallel mode) of a BUG arm label, or None for TDVP2 and references."""
    if not arm.startswith("bug"):
        return None
    order, _, mode = arm.partition("-")
    return order, mode or "serial"


def broken(final):
    """Runs (a final-row table or one row) that diverged (non-finite error) or collapsed (a state
    truncated to ~0 reaches the end with a finite error of ~1 and bond dimension 1)."""
    return (~np.isfinite(final.err_state)) | (final.err_state >= 0.5) | (final.chi_final <= 1)


def runs_of(table, key, value):
    """The (arm, h) runs at `key == value`: BUG first by order, then TDVP2 from the largest step."""
    block = table[np.isclose(table[key], value)]
    keys = sorted({(arm, h) for arm, h in zip(block.arm, block.h)},
                  key=lambda item: (bug_parts(item[0]) is None, item[0], -item[1]))
    return [(arm, h, block[(block.arm == arm) & np.isclose(block.h, h)].sort_values("t"))
            for arm, h in keys]


def style(arm, h, tdvp_steps):
    """Colour, width, marker and label of a run: BUG categorical, the TDVP2 ladder ordinal."""
    parts = bug_parts(arm)
    if parts is not None:
        order, mode = parts
        mode_style = BUG_MODES[mode]
        return dict(color=BUG_COLOURS[order], linewidth=2.0, linestyle=mode_style["linestyle"],
                    marker=mode_style["marker"], markersize=4,
                    label=f"{BUG_NAMES[order]}, {mode_style['name']} (h = {h:g})")
    rank = tdvp_steps.index(h) if h in tdvp_steps else 0
    ladder = TDVP_ARMS.get(arm, TDVP_ARMS["tdvp2"])
    return dict(color=TDVP_RAMP[min(rank, len(TDVP_RAMP) - 1)], linewidth=1.4,
                linestyle=ladder["linestyle"], marker=None, label=f"{ladder['name']} h = {h:g}")


def tdvp_steps_of(finals, key, value):
    """The steps of every TDVP2 ladder run at `key == value`, largest first (the ramp order)."""
    ladders = finals.arm.isin(list(TDVP_ARMS))
    return sorted(finals[np.isclose(finals[key], value) & ladders].h.unique(), reverse=True)


def plot_matched(axis, finals, key, value, cost, unit):
    """Final error against `cost` ("steps" or "wall", the summed step seconds) at `key == value`."""
    block = finals[np.isclose(finals[key], value)]
    failure_notes = []
    for arm, ladder_style in TDVP_ARMS.items():
        # the line follows the ladder (step order); on the wall axis it doubles back where a large
        # step costs more than a smaller one (the rank growth of an amplifying backward substep)
        ladder = block[block.arm == arm].sort_values("steps")
        if ladder.empty:
            continue
        valid = ladder[~broken(ladder)]
        axis.loglog(valid[cost], valid.err_state, color=TDVP_RAMP[2], linewidth=1.4,
                    linestyle=ladder_style["linestyle"], marker=ladder_style["marker"],
                    markersize=5, label=f"{ladder_style['name']} ladder")
        failed_steps = [f"{h:g}" for h in ladder[broken(ladder)].h]
        if failed_steps:   # diverged or collapsed runs have no meaningful final error to place
            failure_notes.append(f"{ladder_style['name']} diverged or collapsed at h = "
                                 + ", ".join(failed_steps))
    if failure_notes:   # top right: the legend takes the free corner chosen by loc="best"
        axis.text(0.98, 0.98, "\n".join(failure_notes), transform=axis.transAxes,
                  color=MUTED_INK, fontsize=7, va="top", ha="right")
    for _, row in block.iterrows():
        parts = bug_parts(row.arm)
        if parts is None or broken(row):
            continue
        order, mode = parts
        colour = BUG_COLOURS[order]
        axis.loglog(row[cost], row.err_state, color=colour, marker=BUG_MODES[mode]["marker"],
                    markersize=8, linestyle="none",
                    label=f"{BUG_NAMES[order]}, {BUG_MODES[mode]['name']} (h = {row.h:g})")
        axis.axhline(row.err_state, color=colour, linewidth=0.8, linestyle=BUG_MODES[mode]["linestyle"])
    if cost == "steps":
        step_counts = sorted(set(int(count) for count in block.steps if count > 0))
        axis.set_xticks(step_counts)
        axis.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
        axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        plt.setp(axis.get_xticklabels(), rotation=45)
        axis.set_title(f"matched accuracy (t = final), {unit} = {value:g}", loc="left")
        axis.set_xlabel("number of steps")
    else:
        axis.set_title(f"cost (t = final), {unit} = {value:g}", loc="left")
        axis.set_xlabel("wall time of the steps [s] (one job per run, own node)")
    axis.set_ylabel("final relative L2 error")
    axis.legend(loc="best", fontsize=7)


def plot_exact_rank(axis, reference_block):
    """The exact field's minimal QTT rank at relative accuracy 1e-4 and 1e-6 (black), with a legend
    of these two lines only (none when the reference table predates the rank columns)."""
    if "chi_exact_1e4" not in reference_block:
        return
    handles = [
        axis.plot(reference_block.t, reference_block[column], color=REFERENCE_INK,
                  linestyle=linestyle, linewidth=1.2, label=f"exact field, rank at {accuracy}")[0]
        for column, linestyle, accuracy in (("chi_exact_1e4", "--", "1e-4"),
                                            ("chi_exact_1e6", ":", "1e-6"))
    ]
    axis.legend(handles=handles, loc="upper left", fontsize=7)


def image_columns(fields, finals, key, value, reference_arm):
    """The image columns at `key == value`: the reference, one run per BUG order (K/L/S first,
    then half-sweeps, then serial) and TDVP2 at its largest and smallest step."""
    block = fields[np.isclose(fields[key], value)]
    columns = [(reference_arm, None)] if (block.arm == reference_arm).any() else []
    by_order = {}
    for arm, h in sorted({(arm, h) for arm, h in zip(block.arm, block.h)}):
        parts = bug_parts(arm)
        if parts is None:
            continue
        rank = ["full", "half_sweeps", "serial"].index(parts[1])
        if parts[0] not in by_order or rank < by_order[parts[0]][0]:
            by_order[parts[0]] = (rank, arm, h)
    columns += [(arm, h) for _, (_, arm, h) in sorted(by_order.items())]
    tdvp = sorted(block[block.arm == "tdvp2"].h.unique(), reverse=True)
    columns += [("tdvp2", h) for h in (tdvp[:1] + tdvp[-1:] if len(tdvp) > 1 else tdvp)]
    return columns


def plot_fields(fields, finals, key, value, reference_arm, title, stem, diverging, value_label):
    """Image grid at `key == value`: rows = saved times, columns = `image_columns`; one colour
    scale per row taken from the reference. Missing images (a run that stopped) are left blank."""
    block = fields[np.isclose(fields[key], value)]
    if block.empty:
        return
    columns = image_columns(fields, finals, key, value, reference_arm)
    times = sorted(block.t.unique())
    figure, axes = plt.subplots(len(times), len(columns), squeeze=False,
                                figsize=(2.3 * len(columns) + 0.8, 2.2 * len(times) + 0.6),
                                constrained_layout=True)
    for row, time in enumerate(times):
        images = {}
        for column, (arm, h) in enumerate(columns):
            match = block[(block.arm == arm) & np.isclose(block.t, time)]
            if h is not None:
                match = match[np.isclose(match.h, h)]
            if not match.empty:
                entry = match.iloc[0]
                raw = np.fromfile(Path(entry.source) / entry.file, dtype=np.float32)
                images[column] = raw.reshape(int(entry.ny), int(entry.nx))   # rows = y, columns = x
        scale_source = images.get(0, next(iter(images.values()), None))
        if scale_source is None:
            continue
        if diverging:
            bound = float(np.max(np.abs(scale_source))) or 1.0
            limits, colour_map = (-bound, bound), DIVERGING
        else:
            limits, colour_map = (0.0, float(np.max(scale_source)) or 1.0), SEQUENTIAL
        for column, (arm, h) in enumerate(columns):
            axis = axes[row][column]
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            if column in images:
                shown = axis.imshow(images[column], origin="lower", cmap=colour_map,
                                    vmin=limits[0], vmax=limits[1], interpolation="nearest")
            else:
                axis.text(0.5, 0.5, "no image\n(run stopped)", ha="center", va="center",
                          transform=axis.transAxes, color=MUTED_INK, fontsize=7)
            if row == 0:
                parts = bug_parts(arm)
                name = (reference_arm if h is None else
                        f"{BUG_NAMES[parts[0]]} {BUG_MODES[parts[1]]['name']}\nh = {h:g}" if parts else
                        f"TDVP2\nh = {h:g}")
                axis.set_title(name, fontsize=8)
            if column == 0:
                axis.set_ylabel(f"t = {time:g}")
        figure.colorbar(shown, ax=axes[row].tolist(), shrink=0.85, label=value_label)
    figure.suptitle(title, x=0.01, ha="left", fontweight="bold")
    save(figure, stem)


def save(figure, stem):
    # append, not with_suffix: a stem like gp_gamma0.1 already has a "suffix" (.1)
    for suffix in (".png", ".pdf"):
        figure.savefig(f"{stem}{suffix}", dpi=160)
    plt.close(figure)
