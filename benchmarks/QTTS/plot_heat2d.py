"""Plot the 2D heat BUG vs TDVP2 runs of heat2d_bug_vs_tdvp2.jl.

Usage:
  python benchmarks/QTTS/plot_heat2d.py <HD_OUT> [figure directory]

Reads heat_steps.csv, heat_snapshots.csv, heat_reference.csv, heat_dissipation.csv and
heat_fields.csv from <HD_OUT> or merged over the job directories below it. Writes (default:
<HD_OUT>/figures), per diffusivity nu:
  heat_nu<nu>.png/.pdf   nine panels: error growth against the exact solution (log), bond dimension
                         growth with the exact field's minimal rank (1e-4 dashed, 1e-6 dotted), the
                         BUG frame width W, the damping observables (energy and peak, exact dashed),
                         the total-heat drift |H(t) - H(0)| / H(0) (conserved by the flow), TDVP2's
                         backward-substep growth per step, and the matched-accuracy panels
  heat_field_nu<nu>      u at the saved times (HD_FIELD_TIMES): exact, one run per BUG order, TDVP2
                         at its largest and smallest step -- the damping
and heat_matched.png/.pdf. Style: qtt_plot_common.py.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

import qtt_plot_common as common

run_dir, figure_dir = common.directories(sys.argv)
steps = common.read_table(run_dir, figure_dir, "heat_steps.csv")
snapshots = common.read_table(run_dir, figure_dir, "heat_snapshots.csv")
reference = common.read_table(run_dir, figure_dir, "heat_reference.csv").drop_duplicates(subset=["nu", "t"])
finals = common.read_table(run_dir, figure_dir, "heat_dissipation.csv")
fields = common.read_table(run_dir, figure_dir, "heat_fields.csv", required=False)
if not fields.empty:
    fields = fields.drop_duplicates(subset=["nu", "arm", "h", "t"])


def plot_nu(nu):
    tdvp_steps = common.tdvp_steps_of(finals, "nu", nu)
    exact = reference[np.isclose(reference.nu, nu)].sort_values("t")
    initial_heat = float(exact.heat.iloc[0])
    figure, axes = plt.subplots(3, 3, figsize=(14, 11.5), constrained_layout=True)
    panels = dict(zip(["error", "chi", "frame", "energy", "peak", "heat", "backward", "matched",
                       "cost"], axes.ravel()))
    for arm, h, block in common.runs_of(snapshots, "nu", nu):
        line = common.style(arm, h, tdvp_steps)
        snapshot_line = dict(line, markersize=3 if line["marker"] else 0)
        evolved = block[block.t > 0]
        panels["error"].semilogy(evolved.t, evolved.err_state, **snapshot_line)
        panels["energy"].plot(block.t, block.energy, **snapshot_line)
        panels["peak"].plot(block.t, block.peak, **snapshot_line)
        drift = np.abs(block.heat - initial_heat) / abs(initial_heat)
        panels["heat"].semilogy(evolved.t, np.maximum(drift[block.t > 0], 1e-17), **snapshot_line)
    for arm, h, block in common.runs_of(steps, "nu", nu):
        line = dict(common.style(arm, h, tdvp_steps), marker=None)
        panels["chi"].plot(block.t, block.chi, **line)
        if common.bug_parts(arm) is None:
            panels["backward"].semilogy(block.t, np.maximum(block.A_max, 1.0), **line)
        else:
            panels["frame"].plot(block.t, block.frame_W, **line)
    common.plot_exact_rank(panels["chi"], exact)
    exact_line = dict(color=common.REFERENCE_INK, linestyle="--", linewidth=1.2, label="exact")
    panels["energy"].plot(exact.t, exact.energy, **exact_line)
    panels["peak"].plot(exact.t, exact.peak, **exact_line)
    common.plot_matched(panels["matched"], finals, "nu", nu, "steps", "nu")
    common.plot_matched(panels["cost"], finals, "nu", nu, "wall", "nu")
    titles = {
        "error": ("error growth vs the exact solution", "relative L2 error"),
        "chi": ("bond dimension growth", "max bond dimension"),
        "frame": ("BUG frame width at the root bond", "frame width W"),
        "energy": ("energy (damped)", "sum u^2 dA"),
        "peak": ("peak temperature (damped)", "max u"),
        "heat": ("total heat drift (conserved)", "|H(t) - H(0)| / H(0)"),
        "backward": ("TDVP2 backward-substep growth", "max ||M_after|| / ||M_before|| per step"),
    }
    for key, (title, ylabel) in titles.items():
        panels[key].set_title(title, loc="left")
        panels[key].set_ylabel(ylabel)
        panels[key].set_xlabel("t")
    handles, labels = panels["error"].get_legend_handles_labels()
    exact_handle = panels["energy"].get_lines()[-1]
    figure.legend(handles + [exact_handle], labels + ["exact"], loc="outside lower center",
                  ncol=min(len(labels) + 1, 4))
    figure.suptitle(f"2D heat, nu = {nu:g}: BUG vs the TDVP2 step ladder", x=0.01, ha="left",
                    fontweight="bold")
    common.save(figure, figure_dir / f"heat_nu{nu:g}")


nus = sorted(finals.nu.unique())
for nu in nus:
    plot_nu(nu)
    if not fields.empty:
        common.plot_fields(fields, finals, "nu", nu, "exact", f"2D heat, u(x, y), nu = {nu:g}",
                           figure_dir / f"heat_field_nu{nu:g}", diverging=True, value_label="u")

figure, axes = plt.subplots(2, len(nus), figsize=(4.4 * len(nus), 8), constrained_layout=True,
                            squeeze=False)
for column, nu in enumerate(nus):
    common.plot_matched(axes[0][column], finals, "nu", nu, "steps", "nu")
    common.plot_matched(axes[1][column], finals, "nu", nu, "wall", "nu")
figure.suptitle("TDVP2 steps and wall time needed to match BUG, by diffusivity nu", x=0.01, ha="left",
                fontweight="bold")
common.save(figure, figure_dir / "heat_matched")
print(f"figures in {figure_dir}")
