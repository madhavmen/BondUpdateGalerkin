"""One visual system for every paper figure (plan §8: consistent colors/markers per method and order,
log scales for error and cost, reference slopes only on convergence panels, no titles).

Color follows the ENTITY, never its rank in a panel:
- BUG orders p = 1..4 are ORDERED, so they share one hue as an ordinal ramp light -> dark (validated:
  monotone lightness, single hue, lightest step 2.06:1 on white);
- every external baseline has a fixed categorical slot (validated categorical set: worst adjacent CVD
  Delta E 11.8, normal-vision 20.5). Four slots sit below 3:1 on white, so every figure carries a
  legend and a distinct marker per method (secondary encoding) and the numbers are also written to
  tables in paper/tables/.
Hollow markers: the run completed but the step ledger reports an unmet tolerance on >= 1 step.
Crosses: the run did not complete (failure marker, plan §2.3).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

BUG_ORDER_COLORS = {1: "#84b9f3", 2: "#338ced", 3: "#1b64be", 4: "#0e3d7e"}
BUG_ORDER_MARKERS = {1: "o", 2: "s", 3: "D", 4: "^"}

# fixed categorical slots (entity -> color); families share a slot and differ by marker
BASELINES = {
    "tdvp2": ("TDVP2", "#f47230", "v"),
    "tdvp2_mid": ("TDVP2 (midpoint)", "#f47230", "v"),
    "tdvp2_cf4": ("TDVP2 (CF4)", "#f2a600", "<"),
    "tdvp2_lagged": ("TDVP2 (lagged density)", "#00b894", ">"),
    "split_tdvp": ("split-dissipation TDVP", "#ee7fac", "P"),
    "exact_fft": ("exact FFT", "#6a4ce2", "*"),
    "cn_fft": ("CN (FFT)", "#008a17", "o"),
    "cn_sparse": ("CN (sparse LU)", "#008a17", "s"),
    "cn_cg": ("CN (CG)", "#008a17", "D"),
    "cn_dense": ("CN (dense LU)", "#008a17", "X"),
    "cn_newton": ("CN Newton (sparse LU)", "#008a17", "s"),
    "cn_newton_dense": ("CN Newton (dense)", "#008a17", "X"),
    "cn_newton_gmres": ("CN Newton-GMRES", "#008a17", "D"),
    "be_sparse": ("backward Euler", "#ec4647", "h"),
    "radau5_sparse": ("Radau IIA(5)", "#ec4647", "p"),
    "split_step": ("split step (Strang)", "#6a4ce2", "o"),
    "split_step4": ("split step (Yoshida 4)", "#6a4ce2", "^"),
}


def method_style(method: str, order: int | float | None = None) -> dict:
    """label, color and marker of a method ('bug' with its order, or a baseline name)."""
    if method == "bug":
        order = int(order)
        return dict(label=f"BUG{order}", color=BUG_ORDER_COLORS[order], marker=BUG_ORDER_MARKERS[order])
    if method == "bug_frozen":   # the §6.1 frozen-density ablation: its own slot (red is unused in GP figures)
        return dict(label=f"BUG{int(order)} (frozen density)", color="#ec4647", marker="X")
    name, color, marker = BASELINES.get(method, (method, INK_SECONDARY, "."))
    return dict(label=name, color=color, marker=marker)


def apply_style() -> None:
    """PRB-sized defaults: 8 pt type, thin marks, recessive grid and axes."""
    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.1, "lines.markersize": 4, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titlesize": 8,
    })


def plot_series(axis, steps, errors, style: dict, met=None, completed=None, **keywords):
    """A convergence/cost line: filled markers where met, hollow where a step budget was unmet,
    crosses (no line) where the run failed."""
    import numpy as np

    steps, errors = np.asarray(steps, float), np.asarray(errors, float)
    met = np.ones_like(steps, bool) if met is None else np.asarray(met, bool)
    completed = np.ones_like(steps, bool) if completed is None else np.asarray(completed, bool)
    good = completed & np.isfinite(errors) & (errors > 0)
    order = np.argsort(steps[good])
    # the marker sits on the line too, so the legend key carries it (secondary encoding); the
    # per-point filled / hollow scatter below is drawn over it
    axis.plot(steps[good][order], errors[good][order], color=style["color"], label=style["label"],
              marker=style["marker"], markersize=3.6, markeredgecolor="white", markeredgewidth=0.4, **keywords)
    filled, hollow = good & met, good & ~met
    axis.scatter(steps[filled], errors[filled], marker=style["marker"], s=16, color=style["color"],
                 edgecolors="white", linewidths=0.5, zorder=3)
    axis.scatter(steps[hollow], errors[hollow], marker=style["marker"], s=16, facecolors="white",
                 edgecolors=style["color"], linewidths=0.9, zorder=3)
    return good


def slope_guide(axis, step_anchor, error_anchor, slope, text=None):
    """A dashed h^slope guide through (step_anchor, error_anchor) over one decade of h."""
    import numpy as np

    steps = np.array([step_anchor / 8, step_anchor])
    axis.plot(steps, error_anchor * (steps / step_anchor) ** slope, ls="--", lw=0.7, color=INK_SECONDARY)
    axis.annotate(text or f"$h^{{{slope:g}}}$", (steps[0], error_anchor * (steps[0] / step_anchor) ** slope),
                  textcoords="offset points", xytext=(-2, -9), fontsize=6.5, color=INK_SECONDARY)


def output_dir(kind: str):
    """`figures/` or `tables/` under PAPER_OUTPUT (default paper/; a scratch root for smoke tests)."""
    import os
    from pathlib import Path

    root = Path(os.environ.get("PAPER_OUTPUT", Path(__file__).resolve().parent.parent))
    directory = root / kind
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# One folder per paper figure (plan §8 table); supplementary panels in its `supplement/`.
FIGURE_FOLDERS = {
    1: "fig1_enrichment_validation",
    2: "fig2_xx_order_and_work_precision",
    3: "fig3_xx_ranks_and_scaling",
    4: "fig4_heat_dissipation_and_crossover",
    5: "fig5_heat_classical_and_grid_scaling",
    6: "fig6_gp_soliton",
    7: "fig7_gp_vortex_shedding",
}


def figure_path(number: int, name: str, *, supplement: bool = False, subfolder: str | None = None):
    """`figures/<figure folder>[/<subfolder>][/supplement]/<name>` (a stem for `save`)."""
    directory = output_dir("figures") / FIGURE_FOLDERS[number]
    if subfolder:
        directory = directory / subfolder
    if supplement:
        directory = directory / "supplement"
    return directory / name


def save(figure, path_stem) -> None:
    """Write `<stem>.pdf` and `<stem>.png` and close the figure."""
    from pathlib import Path

    Path(path_stem).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(f"{path_stem}.pdf")
    figure.savefig(f"{path_stem}.png")
    plt.close(figure)
