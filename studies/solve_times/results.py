"""Aggregate repeated solve matrices and individual sensitivity trials.

    python -m studies.solve_times.results --before ref --standard normal \
        --draft preview --fine check --trial cadence=shorter --out comparison

Pass each directory option repeatedly for timing medians. The first run
in each group supplies the reference field. Check every candidate repeat
against that field and retain the largest observed differences. Write
the full table as CSV and the offline, interactive version as HTML. A
--trial long-run=DIR also compares each level to the run without the
early stop on mean temperatures.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from tools.compare_solve import compare


def _group(dirs: list[Path], label: str) -> list[Path]:
    return [d for d in dirs if (d / f"{label}.json").is_file()]


def _labels(dirs: list[Path]) -> set[str]:
    return {f.stem for d in dirs for f in d.glob("*.json") if f.with_suffix(".npz").is_file()}


def _times(dirs: list[Path], label: str) -> list[float]:
    values = []
    for d in dirs:
        doc = json.loads((d / f"{label}.json").read_text(encoding="utf-8"))
        if "tree" in doc or doc.get("device_timings"):
            raise ValueError(f"Use unprofiled timings for {label} in {d}")
        values.append(doc["seconds"]["run_analysis"])
    return values


def _air_errors(checks: list[dict], prefix: str = "") -> dict:
    """A different grid or missing field leaves the comparison blank."""
    comparable = [c for c in checks if c["air_cells_compared"]]
    return {
        prefix + "same_air_grid": checks[0]["same_air_grid"] if checks else None,
        prefix + "air_cells_compared": comparable[0]["air_cells_compared"] if comparable else None,
        **{prefix + k: max((c[k] for c in comparable), default=None)
           for k in ("max_air_K", "rms_air_K", "max_velocity_m_s", "rms_velocity_m_s")},
    }


def _against(label: str, refs: list[Path] | None, runs: list[Path],
             prefix: str, expected: str) -> dict:
    """A run may be checked against several references with different rises."""
    other = _group(refs or [], label)
    checks = [compare(other[0], d, label) for d in runs] if other else []
    if checks:
        source = checks[0]
        if prefix == "long" and (source["stop_before"] == "settled"
                                 or source["quality_before"] != expected):
            raise ValueError(f"Expected an extended solve without early settling for {label}")
        if not source["reference_converged"] or source["quality_before"] != expected:
            raise ValueError(f"Invalid {expected} reference for {label}")
    change = max(checks, key=lambda r: r["max_K"], default={})
    fraction = max(checks, key=lambda r: r["max_rise_pct"], default={})
    return {
        **_air_errors(checks, prefix + "_"),
        f"{prefix}_max_K": change.get("max_K"),
        f"{prefix}_worst_K_at": change.get("worst_K_at"),
        f"{prefix}_max_rise_pct": fraction.get("max_rise_pct"),
        f"{prefix}_worst_pct_at": fraction.get("worst_pct_at"),
        f"{prefix}_max_node_K": max((v["max_node_K"] for v in checks), default=None),
        f"{prefix}_max_part_K": max((v["max_part_K"] for v in checks), default=None),
        f"{prefix}_max_part_pct": max((v["max_part_pct"] for v in checks), default=None),
        f"{prefix}_stop": change.get("stop_before"),
        f"{prefix}_iterations": change.get("iterations_before"),
        f"{prefix}_board_cells": change.get("board_cells_before"),
    }


def row(level: str, label: str, baseline: list[Path], candidates: list[Path],
        extended: list[Path] | None = None, *, fine: list[Path] | None = None,
        refinement: list[Path] | None = None) -> dict:
    refs, runs = _group(baseline, label), _group(candidates, label)
    if not refs or not runs:
        raise ValueError(f"Missing {label} for {level}")
    checks = [compare(refs[0], d, label) for d in runs]
    if not all(c["reference_converged"] and c["board_converged"] for c in checks):
        raise ValueError(f"Board did not converge for {label} at {level}")
    c = checks[0]
    for repeat in refs[1:]:
        extra = compare(refs[0], repeat, label)
        if (not extra["board_converged"] or extra["quality_after"] != c["quality_before"]
                or extra["cells_after"] != c["cells_before"]):
            raise ValueError(f"Mismatched reference repeat for {label}")
    if any(v["quality_after"] != c["quality_after"] or v["cells_after"] != c["cells_after"]
           or v["board_cells_after"] != c["board_cells_after"]
           for v in checks):
        raise ValueError(f"Mismatched candidate repeat for {label} at {level}")
    if level in {"standard", "fine", "draft"} and c["air"] == "solved":
        if any(v["quality_after"] != level for v in checks):
            raise ValueError(f"Unexpected air quality for {level} / {label}")
    if level != "standard" and c["quality_before"] != "standard":
        raise ValueError(f"Expected a Standard reference for {label} at {level}")
    ref = _times(refs, label)
    times = _times(runs, label)
    seconds = statistics.median(times)
    original = statistics.median(ref)
    worst_abs = max(checks, key=lambda r: r["max_K"])
    worst_pct = max(checks, key=lambda r: r["max_rise_pct"])
    device = "correlations" if c["air"] == "correlations" else c["device"]
    name = label.removesuffix(f"_{c['air']}_{c['device']}")
    return {
        "design": name, "device": device, "level": level,
        "board_method": ", ".join(sorted({r["board_method"] or "unknown" for r in checks})),
        "compared_to": "original" if level == "standard" else "standard",
        "reference_s": original, "seconds": seconds, "speedup": original / seconds,
        "runs": len(times), "min_s": min(times), "max_s": max(times),
        "reference_runs": len(ref), "reference_min_s": min(ref), "reference_max_s": max(ref),
        "max_K": worst_abs["max_K"], "worst_K_at": worst_abs["worst_K_at"],
        "max_rise_pct": worst_pct["max_rise_pct"], "worst_pct_at": worst_pct["worst_pct_at"],
        "max_part_K": max(r["max_part_K"] for r in checks),
        "max_part_pct": max(r["max_part_pct"] for r in checks),
        "max_node_K": max(r["max_node_K"] for r in checks),
        "peak_C": c["peak_after_c"], "reference_peak_C": c["peak_before_c"],
        "nodes": c["nodes_compared"], "cells": c["cells_after"],
        "board_cells": c["board_cells_after"], "reference_board_cells": c["board_cells_before"],
        "missed_board": c["missed_board"],
        "exchanges": c["exchanges_after"], "iterations": c["iterations_after"],
        "stop": ", ".join(sorted({r["stop_after"] for r in checks})),
        "reference_stop": c["stop_before"], "reference_exchanges": c["exchanges_before"],
        "reference_iterations": c["iterations_before"],
        "max_imbalance_W": max(abs(r["balance_after_W"]) for r in checks),
        "within_solver_tol": all(r["within_solver_tol"] for r in checks),
        **_air_errors(checks),
        **_against(label, extended, runs, "long", "trial-long-run"),
        **_against(label, fine, runs, "fine", "fine"),
        **_against(label, refinement, runs, "refined", "trial-extra-fine"),
    }


def save(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # All data travel with the page. Null is a percent of zero rise.
    compact = [{k: (float(f"{v:.8g}") if math.isfinite(v) else None)
                if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    data = json.dumps(compact, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("/* SOLVE_DATA */[]", data), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("before", "standard", "draft", "fine"):
        p.add_argument("--" + flag, type=Path, action="append", default=[],
                       required=flag in ("before", "standard"))
    p.add_argument("--trial", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    groups = {"standard": args.standard, "draft": args.draft, "fine": args.fine}
    for item in args.trial:
        name, path = item.split("=", 1)
        if name in ("standard", "draft", "fine"):
            p.error(f"Reserved level name {name}")
        groups.setdefault(name, []).append(Path(path))
    for folder in [*args.before, *(d for group in groups.values() for d in group)]:
        if not folder.is_dir() or not _labels([folder]):
            p.error(f"No solve pairs in {folder}")
    rows = []
    for level, dirs in groups.items():
        for label in sorted(_labels(dirs)):
            rows.append(row(level, label, args.before if level == "standard" else args.standard,
                            dirs, groups.get("long-run"), fine=args.fine,
                            refinement=groups.get("extra-fine")))
    save(rows, args.out)
    for mode in ("gpu", "cpu", "correlations"):
        for level in groups:
            part = [r for r in rows if r["device"] == mode and r["level"] == level]
            if part:
                speed = sum(r["reference_s"] for r in part) / sum(r["seconds"] for r in part)
                unresolved = sum(r["missed_board"] for r in part)
                print(f"{mode} {level}, {len(part)} cases, {speed:.3f}x total, "
                      f"{max(r['max_K'] for r in part):.6g} K, "
                      f"{max(r['max_rise_pct'] for r in part):.5g}% of rise"
                      + (f", {unresolved} with a missing board" if unresolved else ""))


if __name__ == "__main__":
    main()
