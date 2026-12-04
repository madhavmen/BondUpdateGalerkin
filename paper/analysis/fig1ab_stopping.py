"""Fig. 1(a,b) (plan §3.1-3.2): the randomised CBE stop against the exact DD response, and the
residual-weighted Krylov stop against the actual local error; plus the §4.2 closure table.

(a) per sample time (one panel each), the exact DD-SVD residual curve E_DD(k) of the middle bond
    (line) and every randomised variant's selected rank and TRUE relative residual (markers, one per
    seed); the per-test tolerance drawn per tolerance. Tables: failure rate (true indicator above the
    tolerance) and over-selection (selected - exact rank at tolerance) per variant over ALL bonds.
(b) per case (XX, heat, damped GP), the actual local error ||exp(tau A) M - (Krylov approx.)|| and
    the residual-weighted score against depth; the engine's stopping depth per tolerance marked.
Closure (§4.2): tables/closure_*.csv with delta_j against h per order (fitted slopes vs p - j).

Usage: python fig1ab_stopping.py <fig1ab data root>   (default data/fig1ab; tasks task0-7)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paper_tables
import style

PAPER = Path(__file__).resolve().parent.parent
VARIANT_COLORS = {"rank_adaptive": "#257de0", "rank_fast": "#00b894", "adaptive_qr": "#f47230"}


def variant_family(label: str) -> str:
    return label if label in VARIANT_COLORS else ("rank_tail" if label.startswith("rank_tail") else "fixed")


def cbe_figure(directory: Path, stem: str):
    exact = pd.read_csv(directory / "cbe_exact.csv")
    variants = pd.read_csv(directory / "cbe_variants.csv")
    times = sorted(exact["t"].unique())
    bond = int(np.median(exact["bond"].unique()))
    figure, axes = plt.subplots(1, len(times), figsize=(2.3 * len(times), 2.4), sharey=True)
    family_style = {**{name: (color, "o") for name, color in VARIANT_COLORS.items()},
                    "rank_tail": ("#ee7fac", "s"), "fixed": ("#6a4ce2", "D")}
    for axis, time in zip(np.atleast_1d(axes), times):
        curve = exact[(exact["t"] == time) & (exact["bond"] == bond) & ~exact["zero_dd"].astype(bool)]
        if not curve.empty:
            axis.plot(curve["rank"], curve["relative_residual"], color=style.INK, lw=1.1, label="exact DD-SVD")
        chosen = variants[(variants["t"] == time) & (variants["bond"] == bond)].copy()
        chosen["family"] = chosen["variant"].map(variant_family)
        families = sorted(chosen["family"].unique())
        for family, group in chosen.groupby("family"):
            color, marker = family_style[family]
            # a small per-family x offset: variants choosing the same rank would hide each other
            offset = 0.09 * (families.index(family) - (len(families) - 1) / 2)
            axis.scatter(group["selected_rank"] + offset, group["true_relative"].clip(lower=1e-16), s=10, marker=marker,
                         color=color, edgecolors="white", linewidths=0.4, label=family, zorder=3)
        for tolerance, group in chosen.groupby("tolerance"):
            relative = (group["threshold"] / (curve["scale"].iloc[0] * curve["dd_norm"].iloc[0])).iloc[0] if not curve.empty else None
            if relative:
                axis.axhline(relative, ls=":", lw=0.7, color=style.INK_SECONDARY)
                axis.text(0.98, relative, f"tol {tolerance:g}", fontsize=5.5,
                          color=style.INK_SECONDARY, ha="right", va="bottom", transform=axis.get_yaxis_transform())
        axis.set_yscale("log")
        axis.set_xlabel("rank $k$")
        axis.text(0.03, 0.04, f"t = {time:g}, bond {bond}", transform=axis.transAxes, fontsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel(r"$\|(1 - P_k) G_b\| / \|G_b\|$")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    for axis in np.atleast_1d(axes)[1:]:      # families absent from the first panel
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle); labels.append(label)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=5.5, frameon=False)
    style.save(figure, style.figure_path(1, f"fig1a_cbe_stop_{stem}"))
    variants["family"] = variants["variant"].map(variant_family)
    variants["over_selection"] = variants["selected_rank"] - variants["exact_rank_at_tolerance"]
    summary = variants.groupby(["variant", "tolerance"]).agg(
        tests=("failed", "size"), failure_rate=("failed", lambda column: column.astype(str).isin(paper_tables.TRUE_VALUES).mean()),
        mean_over_selection=("over_selection", "mean"), mean_probe_columns=("probe_columns", "mean"),
        mean_seconds=("seconds", "mean")).reset_index()
    summary.to_csv(style.output_dir("tables") / f"fig1a_cbe_variants_{stem}.csv", index=False)


def krylov_figure(directory: Path, stem: str):
    depth = pd.read_csv(directory / "krylov_depth.csv")
    stop = pd.read_csv(directory / "krylov_stop.csv")
    cases = list(dict.fromkeys(depth["case"]))
    figure, axes = plt.subplots(1, len(cases), figsize=(2.3 * len(cases), 2.4), sharey=True)
    for axis, case in zip(np.atleast_1d(axes), cases):
        rows = depth[(depth["case"] == case) & (depth["recurrence"] == depth[depth["case"] == case]["recurrence"].iloc[0])]
        site, step = rows["site"].iloc[0], rows["h"].iloc[0]
        rows = rows[(rows["site"] == site) & (rows["h"] == step)].sort_values("depth")
        axis.plot(rows["depth"], rows["actual_error"], color="#257de0", marker="o", markersize=3,
                  label="actual local error (total)")
        if "actual_outside_error" in rows:    # the part outside the frame: what the score bounds
            axis.plot(rows["depth"], rows["actual_outside_error"], color="#0e3d7e", marker="^", markersize=3,
                      ls="--", label="actual error outside the frame")
        axis.plot(rows["depth"], rows["spatial_score"], color="#f47230", marker="s", markersize=3,
                  label="residual-weighted score")
        for _, entry in stop[(stop["case"] == case) & (stop["site"] == site) & (stop["h"] == step)].iterrows():
            axis.axvline(entry["engine_depth"], ls=":", lw=0.7, color=style.INK_SECONDARY)
        axis.set_yscale("log")
        axis.set_xlabel("Krylov depth $m$")
        axis.text(0.97, 0.96, case, transform=axis.transAxes, ha="right", va="top", fontsize=6)
    np.atleast_1d(axes)[0].set_ylabel("local error / score")
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=5.5)
    figure.tight_layout()
    style.save(figure, style.figure_path(1, f"fig1b_krylov_stop_{stem}"))
    stop.to_csv(style.output_dir("tables") / f"fig1b_krylov_stop_{stem}.csv", index=False)


def closure_tables(directory: Path, stem: str):
    closure = pd.read_csv(directory / "closure.csv")
    rows = []
    for (order, variant, start), group in closure.groupby(["order", "variant", "t0"]):
        for degree in range(5):
            column = f"delta_{degree}"
            points = group[group[column] > 1e-14]
            slope = paper_tables.fitted_slope(points["h"], points[column]) if len(points) >= 3 else None
            rows.append(dict(order=order, variant=variant, t0=start, degree=degree, fitted_slope=slope,
                             expected=order - degree, max_delta=group[column].max()))
        points = group[group["one_step_error"] > 1e-14]
        rows.append(dict(order=order, variant=variant, t0=start, degree="one_step", expected=order + 1,
                         fitted_slope=paper_tables.fitted_slope(points["h"], points["one_step_error"]) if len(points) >= 3 else None))
    pd.DataFrame(rows).to_csv(style.output_dir("tables") / f"closure_slopes_{stem}.csv", index=False)


def closure_figures(directories: list[Path]):
    """Fig. 2 supplement (plan §4.2): the closure residual delta_j of the order-p frames by degree j
    (default unchecked closure solid, checked dashed; delta_j does not depend on h: the frames are
    built at t0) and the one-step error against h, per case (chain, Delta, tolerance scaling), one
    panel per tol_basis."""
    cases = {}
    for directory in directories:
        entries = read_metadata(directory)
        delta = float(entries.get("PV_DELTA", "0"))
        case = (f"{'xx' if delta == 0 else f'xxz_delta{delta:g}'}_L{entries.get('PV_L', '?')}"
                + ("_fixed_tolerance" if entries.get("PV_TOL_SCALING", "order") == "fixed" else ""))
        cases.setdefault(case, []).append((float(entries.get("PV_TOL_BASIS", "nan")), directory))
    ramp = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    for case, runs in cases.items():
        runs.sort(key=lambda item: -item[0])
        figure, axes = plt.subplots(2, len(runs), figsize=(2.2 * len(runs), 4.0), squeeze=False)
        for column, (tolerance, directory) in enumerate(runs):
            closure = pd.read_csv(directory / "closure.csv")
            start = closure["t0"].max()
            for order in sorted(closure["order"].unique()):
                color = ramp[int(order) - 1]
                for variant, line in (("default", "-"), ("checked", "--")):
                    group = closure[(closure["order"] == order) & (closure["variant"] == variant) & (closure["t0"] == start)]
                    if group.empty:
                        continue
                    degrees = list(range(int(order)))
                    values = [group[f"delta_{degree}"].iloc[0] for degree in degrees]
                    axes[0, column].plot(degrees, np.clip(values, 1e-16, None), color=color, ls=line, marker="o", markersize=3,
                                         label=f"p = {order}" if variant == "default" else None)
                    trend = group.sort_values("h")
                    axes[1, column].plot(trend["h"], trend["one_step_error"], color=color, ls=line, marker="o", markersize=3)
            axes[0, column].set_yscale("log")
            axes[0, column].set_xlabel("degree $j$")
            axes[0, column].set_title(f"tol_basis = {tolerance:g}, $t_0$ = {start:g}", fontsize=6.5)
            axes[1, column].set_xscale("log", base=2)
            axes[1, column].set_yscale("log")
            axes[1, column].set_xlabel("$h$")
        axes[0, 0].set_ylabel(r"closure residual $\delta_j$")
        axes[1, 0].set_ylabel("one-step error")
        axes[0, 0].legend(fontsize=5.5, title="solid default, dashed checked", title_fontsize=5)
        figure.tight_layout()
        style.save(figure, style.figure_path(2, f"fig2_closure_residuals_{case}", supplement=True))


def read_metadata(directory: Path) -> dict:
    """`key = value` lines of a driver's metadata.txt (comments skipped)."""
    entries = {}
    path = directory / "metadata.txt"
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                entries[key.strip()] = value.strip()
    return entries


def cbe_case_label(directory: Path) -> str:
    """The case a CBE run sampled, e.g. `xx_dw_L16` or `xxz_delta1_neel_L16`, from its metadata."""
    entries = read_metadata(directory)
    delta = float(entries.get("PB_DELTA", "0"))
    model = "xx" if delta == 0 else f"xxz_delta{delta:g}"
    return f"{model}_{entries.get('PB_STATE', 'dw')}_L{entries.get('PB_L', '16')}"


def main():
    style.apply_style()
    (style.output_dir("tables")).mkdir(exist_ok=True)
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER / "data" / "fig1ab"
    for table in sorted(root.rglob("cbe_exact.csv")):
        cbe_figure(table.parent, cbe_case_label(table.parent))
    for table in sorted(root.rglob("krylov_depth.csv")):
        krylov_figure(table.parent, "xx_heat_dgpe")
    closure_figures(sorted(table.parent for table in root.rglob("closure.csv")))
    for table in sorted(root.rglob("closure.csv")):
        closure_tables(table.parent, f"{table.parent.parent.name}_{table.parent.name}")


if __name__ == "__main__":
    main()
