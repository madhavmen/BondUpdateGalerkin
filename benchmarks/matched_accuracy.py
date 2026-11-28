"""Matched-accuracy comparison of BUG and TDVP2 from the benchmark drivers' tables.

usage: matched_accuracy.py heat RUN_DIR [RUN_DIR ...]   (heat2d_bug_vs_tdvp2.jl outputs)
       matched_accuracy.py xx RUN_DIR [RUN_DIR ...]     (xx_higher_order_cost.jl outputs)

Every run directory contributes points (method, configuration, step, error, wall). Each run's
configuration label is its directory name. Per case (heat: per nu) the script prints:
  - every point, sorted by error;
  - the error-vs-wall Pareto front of each method;
  - for every BUG point, the cheapest TDVP2 point with an error at most the BUG point's
    (matched accuracy), and the wall ratio TDVP2 / BUG.
Failed or diverged runs (heat: `failed` set, non-finite error) are listed but never matched.
"""
import collections
import csv
import math
import os
import sys


def heat_points(run_dirs):
    points = collections.defaultdict(list)
    for run_dir in run_dirs:
        label = os.path.basename(run_dir.rstrip("/"))
        frames = collections.defaultdict(int)
        steps_file = os.path.join(run_dir, "heat_steps.csv")
        if os.path.exists(steps_file):
            for row in csv.DictReader(open(steps_file)):
                key = (row["nu"], row["arm"], row["h"])
                for column in ("frame_W", "frame_Z"):
                    try:
                        frames[key] = max(frames[key], int(float(row[column])))
                    except ValueError:
                        pass
        final_file = os.path.join(run_dir, "heat_dissipation.csv")
        if not os.path.exists(final_file):
            print(f"# {label}: no heat_dissipation.csv")
            continue
        for row in csv.DictReader(open(final_file)):
            method = "tdvp2" if row["arm"] == "tdvp2" else "bug"
            error = float(row["err_state"])
            ok = not row.get("failed") and math.isfinite(error)
            points[float(row["nu"])].append(
                dict(
                    method=method,
                    config=f"{row['arm']} h={row['h']} [{label}]",
                    error=error if ok else math.inf,
                    wall=float(row["wall"]),
                    steps=int(row["steps"]),
                    chi=row.get("chi_final", ""),
                    frame=frames.get((row["nu"], row["arm"], row["h"]), 0),
                    note="" if ok else f"FAILED {row.get('failed', '')[:40]}",
                )
            )
    return points


def xx_points(run_dirs):
    points = collections.defaultdict(list)
    for run_dir in run_dirs:
        label = os.path.basename(run_dir.rstrip("/"))
        arms = collections.OrderedDict()
        for row in csv.DictReader(open(os.path.join(run_dir, "steps.csv"))):
            arms.setdefault((row["method"], row["order"], row["dt"]), []).append(row)
        for (method, order, dt), rows in arms.items():
            errors = [float(row["sz_error"]) for row in rows if row["sz_error"] not in ("", "NaN")]
            frames = [
                max((int(width) for width in row["frame_profile"].split(";") if width.strip()), default=0)
                for row in rows
            ]
            points["XX"].append(
                dict(
                    method="tdvp2" if method == "tdvp2" else "bug",
                    config=f"{method} p={order} dt={float(dt):g} [{label}]",
                    error=max(errors) if errors else math.inf,
                    wall=sum(float(row["wall"]) for row in rows),
                    steps=len(rows),
                    chi=rows[-1]["chi_max"],
                    frame=max(frames, default=0),
                    note="",
                )
            )
    return points


def pareto(points):
    front, best_wall = [], math.inf
    for point in sorted(points, key=lambda point: (point["error"], point["wall"])):
        if math.isfinite(point["error"]) and point["wall"] < best_wall:
            front.append(point)
            best_wall = point["wall"]
    return front


def show(case, points):
    print(f"\n==================== {case} ====================")
    print(f"{'method':6} {'error':>10} {'wall s':>9} {'steps':>6} {'chi':>4} {'frame':>5}  config")
    for point in sorted(points, key=lambda point: point["error"]):
        print(
            f"{point['method']:6} {point['error']:10.3e} {point['wall']:9.1f} {point['steps']:6d} "
            f"{point['chi']:>4} {point['frame']:5d}  {point['config']} {point['note']}"
        )
    for method in ("bug", "tdvp2"):
        print(f"-- Pareto front {method} (error, wall):")
        for point in pareto([point for point in points if point["method"] == method]):
            print(f"   {point['error']:10.3e} {point['wall']:9.1f} s  {point['config']}")
    print("-- matched accuracy: cheapest TDVP2 run at an error <= each BUG run's")
    tdvp = [point for point in points if point["method"] == "tdvp2" and math.isfinite(point["error"])]
    for bug in sorted(
        (point for point in points if point["method"] == "bug" and math.isfinite(point["error"])),
        key=lambda point: point["error"],
    ):
        matching = [point for point in tdvp if point["error"] <= bug["error"]]
        if not matching:
            print(f"   BUG {bug['error']:.3e} {bug['wall']:8.1f} s {bug['config']} | TDVP2 never reaches it")
            continue
        cheapest = min(matching, key=lambda point: point["wall"])
        print(
            f"   BUG {bug['error']:.3e} {bug['wall']:8.1f} s {bug['config']} | TDVP2 {cheapest['error']:.3e} "
            f"{cheapest['wall']:8.1f} s {cheapest['config']} | TDVP2/BUG wall {cheapest['wall'] / bug['wall']:.2f}x"
        )


if __name__ == "__main__":
    kind = sys.argv[1]
    run_dirs = [path for path in sys.argv[2:] if os.path.isdir(path)]   # a glob may match logs
    collect = heat_points if kind == "heat" else xx_points
    for case, points in sorted(collect(run_dirs).items()):
        show(f"{kind} nu={case}" if kind == "heat" else case, points)
