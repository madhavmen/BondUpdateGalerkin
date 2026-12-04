"""Fig. 4(b) (plan §5.2 items 1-3): TDVP2's backward-stage amplification on the 2D heat equation
against Lambda h, one panel per grid N.

Per (nu, Lambda h): the worst local OPERATOR amplification exp(h lambda_max(-F_1) / 2) over the
half-sweep's backward stages (filled markers, solid; a point resting on a Lanczos Ritz ESTIMATE,
above the dense limit, is flagged `any_estimate` in the table), the observed VECTOR amplification ||M_after|| / ||M_before||
(open markers, dashed), the analytic envelope exp(Lambda h / 2) (black) and the ideal BUG root's
forward bound 1 (grey). nu is ordered -> an ordinal ramp. The perturbation test (lower row) compares
the local amplification with the end-to-end sensitivities of one TDVP2 step, one BUG2 step and the
exact propagator, seed-averaged. Tables: fig4b_amplification.csv, fig4b_perturbation.csv.

Usage: python fig4b_amplification.py [data root]   (default data/fig4/amplification, one dir per N)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

PAPER = Path(__file__).resolve().parent.parent
NU_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def main():
    style.apply_style()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER / "data" / "fig4" / "amplification"
    stage_files = sorted(root.rglob("stages.csv"))
    stages = pd.concat([pd.read_csv(path) for path in stage_files], ignore_index=True)
    perturb_files = [path.parent / "perturbation.csv" for path in stage_files if (path.parent / "perturbation.csv").exists()]
    perturbation = pd.concat([pd.read_csv(path) for path in perturb_files], ignore_index=True) if perturb_files else pd.DataFrame()
    stages["estimate"] = stages["estimate"].astype(str).str.lower().eq("true")
    worst = stages.groupby(["bits", "nu", "t0", "lambda_h"]).agg(
        operator=("operator_amplification", "max"), vector=("vector_amplification", "max"),
        envelope=("envelope", "first"), any_estimate=("estimate", "any"), state_rank=("state_rank", "max")).reset_index()
    worst.to_csv(style.output_dir("tables") / "fig4b_amplification.csv", index=False)

    grids = sorted(worst["bits"].unique())
    rows = 2 if not perturbation.empty else 1
    figure, axes = plt.subplots(rows, len(grids), figsize=(2.4 * len(grids), 2.3 * rows), sharex=True, squeeze=False)
    start_time = worst["t0"].min()
    for column, bits in enumerate(grids):
        axis = axes[0, column]
        data = worst[(worst["bits"] == bits) & (worst["t0"] == start_time)]
        lambda_h = np.sort(data["lambda_h"].unique())
        axis.plot(lambda_h, np.exp(lambda_h / 2), color=style.INK, lw=0.9, label=r"envelope $e^{\Lambda h/2}$")
        axis.axhline(1.0, color=style.INK_SECONDARY, lw=0.8, ls="-.", label="BUG root bound 1")
        for index, (nu, group) in enumerate(data.groupby("nu")):
            color = NU_RAMP[index % len(NU_RAMP)]
            group = group.sort_values("lambda_h")
            axis.plot(group["lambda_h"], group["operator"], color=color, marker="o", markersize=3, label=fr"$\nu$={nu:g} operator")
            axis.plot(group["lambda_h"], group["vector"], color=color, ls="--", marker="o", markersize=3,
                      markerfacecolor="white", label=fr"$\nu$={nu:g} vector")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"N = {2 ** bits}, $t_0$ = {start_time:g}", fontsize=6.5)   # the legend holds the upper left
        if rows == 2:
            axis = axes[1, column]
            data = perturbation[(perturbation["bits"] == bits) & (perturbation["t0"] == start_time)]
            if not data.empty:
                mean = data.groupby("lambda_h")[["local_amplification", "tdvp2_sensitivity", "bug_sensitivity",
                                                 "exact_sensitivity"]].mean().reset_index()
                for column_name, look in [("local_amplification", dict(color="#6a4ce2", marker="D", label="local backward stage")),
                                          ("tdvp2_sensitivity", style.method_style("tdvp2")),
                                          ("bug_sensitivity", style.method_style("bug", 2)),
                                          ("exact_sensitivity", dict(color=style.INK, marker="*", label="exact propagator"))]:
                    axis.plot(mean["lambda_h"], mean[column_name], color=look["color"], marker=look["marker"],
                              markersize=3, label=look["label"])
                axis.set_xscale("log")
                axis.set_yscale("log")
            axis.set_xlabel(r"$\Lambda h$")
        else:
            axis.set_xlabel(r"$\Lambda h$")
    axes[0, 0].set_ylabel("amplification")
    axes[0, -1].legend(loc="upper left", fontsize=5, ncol=1)
    if rows == 2:
        axes[1, 0].set_ylabel(r"sensitivity $\|\Delta\|/\epsilon$")
        axes[1, -1].legend(loc="upper left", fontsize=5)
        perturbation.to_csv(style.output_dir("tables") / "fig4b_perturbation.csv", index=False)
    figure.tight_layout()
    style.save(figure, style.figure_path(4, "fig4b_amplification"))


if __name__ == "__main__":
    main()
