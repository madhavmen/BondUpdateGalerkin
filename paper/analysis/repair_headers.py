"""Restore the header line of paper tables written before the 12-01 `CsvTable` fix.

Up to 12-01 `CsvTable`'s header logic sat in an outer constructor that the default
`CsvTable(::String, ::Vector{Symbol})` shadowed, so every table was written WITHOUT its header; the
rows themselves are complete and in the declared field order. This script prepends the header from
the writing driver's own field list, read from the Julia source (the `const ..._FIELDS = [...]`
literals), and refuses a file whose rows do not all have exactly that many columns (a schema that
changed after the data was written is reported, never guessed).

The driver of a directory is identified by the ENV prefix of its `metadata.txt` (PX_ xx_dynamics,
PH_ heat2d, PC_ heat_classical, PS_ gpe_soliton, PW_ vortex_shedding, PV_ closure_validation, PB_
cbe_stopping, PK_ krylov_stopping, PA_ heat_amplification).

Usage: python repair_headers.py <data directory> [...]   (edits files in place; idempotent)
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent

SOURCES = {
    "records": PAPER / "common" / "records.jl",
    "PX": PAPER / "qmb" / "xx_dynamics.jl",
    "PH": PAPER / "qtts" / "heat2d.jl",
    "PC": PAPER / "classical" / "heat_classical.jl",
    "PS": PAPER / "qtts" / "gpe_soliton.jl",
    "PW": PAPER / "qtts" / "vortex_shedding.jl",
    "PV": PAPER / "qmb" / "closure_validation.jl",
    "PB": PAPER / "qmb" / "cbe_stopping.jl",
    "PK": PAPER / "qmb" / "krylov_stopping.jl",
    "PA": PAPER / "qtts" / "heat_amplification.jl",
    "runner": PAPER / "qtts" / "qtt_runner.jl",
}

# table file name -> (source key, constant name) per driver prefix
TABLES = {
    "PX": {"steps.csv": ("PX", "STEP_FIELDS"), "snapshots.csv": ("PX", "SNAPSHOT_FIELDS")},
    "PH": {"steps.csv": ("PH", "STEP_FIELDS"), "snapshots.csv": ("PH", "SNAPSHOT_FIELDS"),
           "reference.csv": ("PH", "REFERENCE_FIELDS")},
    "PC": {"snapshots.csv": ("PC", "inline:snapshots")},
    "PS": {"steps.csv": ("runner", "QTT_STEP_FIELDS"), "snapshots.csv": ("PS", "SNAPSHOT_FIELDS"),
           "profiles.csv": ("PS", "PROFILE_FIELDS")},
    "PW": {"steps.csv": ("runner", "QTT_STEP_FIELDS"), "snapshots.csv": ("PW", "SNAPSHOT_FIELDS"),
           "reference.csv": ("PW", "REFERENCE_FIELDS"), "index.csv": ("PW", "MAP_FIELDS")},
    "PV": {"closure.csv": ("PV", "CLOSURE_FIELDS")},
    "PB": {"cbe_exact.csv": ("PB", "EXACT_FIELDS"), "cbe_variants.csv": ("PB", "VARIANT_FIELDS")},
    "PK": {"krylov_depth.csv": ("PK", "DEPTH_FIELDS"), "krylov_stop.csv": ("PK", "STOP_FIELDS"),
           "krylov_spectrum.csv": ("PK", "SPECTRUM_FIELDS")},
    "PA": {"stages.csv": ("PA", "STAGE_FIELDS"), "perturbation.csv": ("PA", "PERTURB_FIELDS")},
}


# Columns APPENDED to a schema after some data was written (a documented change, not a guess): a
# file narrower by exactly these trailing fields gets the older header.
APPENDED_LATER = {
    # 12-01: the density QTT rank and the §6.1 nonlinear action error (p0b / p0c were written before)
    ("PS", "snapshots.csv"): ["density_rank", "density_action_error"],
}


def field_list(source_key: str, constant: str) -> list[str]:
    """The symbols of `const <constant> = [...]` in a driver (or an inline `CsvTable(..., [...])`)."""
    text = SOURCES[source_key].read_text(encoding="utf-8")
    if constant.startswith("inline:"):
        name = constant.split(":", 1)[1]
        match = re.search(r'CsvTable\(joinpath\(OUTPUT_DIR, "' + name + r'\.csv"\),\s*\[(.*?)\]\)', text, re.S)
    else:
        match = re.search(r"const " + constant + r" = \[(.*?)\]", text, re.S)
    if match is None:
        raise KeyError(f"{constant} not found in {SOURCES[source_key]}")
    return re.findall(r":(\w+)", match.group(1))


def driver_prefix(directory: Path) -> str | None:
    """The ENV prefix of the driver that wrote `directory` (from its metadata.txt)."""
    metadata = directory / "metadata.txt"
    if not metadata.exists():
        return None
    for line in metadata.read_text(encoding="utf-8").splitlines():
        found = re.match(r"(P[A-Z])_\w+ = ", line)
        if found and found.group(1) in TABLES:
            return found.group(1)
    return None


def repair_file(path: Path, header: list[str], appended_later: list[str] = ()) -> str:
    """Prepend `header` to `path` unless it already starts with it; check every row's width."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    legacy = header[: len(header) - len(appended_later)] if appended_later else header
    if rows and rows[0] in (header, legacy):
        return "ok (header present)"
    widths = {len(row) for row in rows if row}
    if appended_later and header[-len(appended_later):] == list(appended_later) and widths == {len(legacy)}:
        header = legacy
    if widths and widths != {len(header)}:
        raise ValueError(f"{path}: rows have {sorted(widths)} columns, the field list has {len(header)}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(row for row in rows if row)
    return f"repaired ({len(rows)} rows)"


def repair_tree(root: Path) -> int:
    """Repair every table under `root`; returns the number of failures."""
    failures = 0
    for metadata in sorted(root.rglob("metadata.txt")):
        directory = metadata.parent
        prefix = driver_prefix(directory)
        if prefix is None:
            print(f"SKIP {directory}: unknown driver")
            continue
        targets = {"runs.csv": ("records", "RUN_FIELDS"), **TABLES[prefix]}
        for name, (source_key, constant) in targets.items():
            for path in [directory / name, directory / "maps" / name]:
                if not path.exists():
                    continue
                try:
                    appended = APPENDED_LATER.get((prefix, name), [])
                    print(f"{repair_file(path, field_list(source_key, constant), appended):28s} {path}")
                except ValueError as error:
                    failures += 1
                    print(f"FAIL {error}")
    return failures


if __name__ == "__main__":
    total = sum(repair_tree(Path(argument)) for argument in sys.argv[1:])
    sys.exit(1 if total else 0)
