"""Compare FYTA profile_solve JSON and NPZ pairs, including the full board field.

Example: python tools/compare_solve.py before after --limit-k 0.01
Each directory contains one fresh-process result per label. Pass the same
--label several times to select runs or --subset to check all candidate
runs against a larger set of references. By default every reference run
must be present. Adjusting the air grid is allowed, changing the board
mesh, part list, ambient, power or execution device invalidates the pair.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_run(path: Path) -> dict:
    """Validate a run, using the logged device for pre-preset profiles."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["label"] != path.stem:
        raise ValueError(f"Wrong label in {path}")
    if d["air"] == "solved":
        messages = [event[2] for event in d["events"]]
        observed = ("gpu" if any("Solving on the graphics card" in m for m in messages)
                    else "cpu" if any("Solving on the processor" in m for m in messages)
                    else None)
        actual = d["model"].get("air_device") or observed
        fell_back = any("card failed" in m for m in messages)
        if (not d["model"]["air"] or fell_back or actual not in ("cpu", "gpu")
                or d["device"] not in (actual, "auto")
                or (observed is not None and observed != actual)):
            raise ValueError(f"Unexpected device or air model in {path}")
        d["device"] = actual
    elif d["air"] != "correlations" or d["model"]["air"]:
        raise ValueError(f"Expected correlations in {path}")
    else:
        actual = "gpu" if d["model"].get("method") == "gpu-pcg" else "cpu"
        if (d["model"].get("board_device", actual) != actual
                or d["device"] not in (actual, "auto")):
            raise ValueError(f"Unexpected board device in {path}")
        d["device"] = actual
    if not math.isfinite(d["results"]["balance_error_w"]):
        raise ValueError(f"Non-finite heat balance in {path}")
    elapsed = d["seconds"]["run_analysis"]
    if elapsed <= 0 or not math.isfinite(elapsed):
        raise ValueError(f"Bad run duration in {path}")
    return d


def _temperatures(result: dict) -> dict:
    fields = {"peak": result["t_max_c"]}
    for ref, part in result["parts"].items():
        for key in ("t_junction_c", "t_case_c", "t_board_c"):
            if part[key] is not None:
                fields[f"{ref} {key}"] = part[key]
    for index, layer in enumerate(result["layers"]):
        fields[f"layer {index} {layer['name']}"] = layer["t_max_c"]
    if not all(map(math.isfinite, fields.values())):
        raise ValueError("Non-finite temperature")
    return fields


def _stop(model: dict) -> str:
    air = model["air"]
    if not air:
        return "-"
    if model.get("air_stopped") in ("settled", "converged", "limit"):
        return model["air_stopped"]
    if "iteration limit" in air:
        return "limit"
    if "the board settled" in air:
        return "settled"
    if "converged" in air:
        return "converged"
    raise ValueError(f"Unknown stop reason in {air!r}")


def _air_fields(a, b) -> dict:
    same = None
    values = {}
    for run in (a, b):
        if ("air_key" in run.files) != ("air" in run.files):
            raise ValueError("Incomplete air samples")
    if "air_key" in a.files and "air_key" in b.files:
        same = np.array_equal(a["air_key"], b["air_key"])
        if same:
            from fyta.cfd.check import field_changes
            values = field_changes(a["air"], b["air"])
    return {"same_air_grid": same, "air_cells_compared": values.get("cells"),
            "max_air_K": values.get("max_k"), "rms_air_K": values.get("rms_k"),
            "max_velocity_m_s": values.get("max_velocity_m_s"),
            "rms_velocity_m_s": values.get("rms_velocity_m_s")}


def compare(before: Path, after: Path, label: str, *, board_gpu: bool = False) -> dict:
    reference = label
    if board_gpu:
        if not label.endswith("_correlations_gpu"):
            raise ValueError("The GPU board comparison requires a GPU correlations run")
        reference = label.removesuffix("_gpu") + "_cpu"
    ref = load_run(before / f"{reference}.json")
    run = load_run(after / f"{label}.json")
    r0, r1 = ref["results"], run["results"]
    m0, m1 = ref["model"], run["model"]
    # Some profiles have a Windows absolute path, others a path relative
    # to a checkout. Compare the design file as well as the actual mesh.
    if (Path(ref["design"].replace("\\", "/")).name.casefold()
            != Path(run["design"].replace("\\", "/")).name.casefold()):
        raise ValueError(f"{label} changed design")
    if board_gpu and (ref["air"], ref["device"], run["device"]) != ("correlations", "cpu", "gpu"):
        raise ValueError(f"Expected CPU and GPU correlations in {label}")
    for key in (("air", "powers") if board_gpu else ("air", "device", "powers")):
        if ref[key] != run[key]:
            raise ValueError(f"{label} changed {key}")
    if "app_start" in ref and "app_start" in run and ref["app_start"] != run["app_start"]:
        raise ValueError(f"{label} changed BLAS startup order")
    if "physics" in ref and "physics" in run and ref["physics"] != run["physics"]:
        raise ValueError(f"{label} changed flow or radiation settings")
    for key in ("ambient_c", "power_in_w"):
        if not math.isclose(r0[key], r1[key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{label} changed {key}")
    for key in ("unknowns", "triangles", "mesh_mode"):
        if m0[key] != m1[key]:
            raise ValueError(f"{label} changed {key}")
    if ({k: v["power_w"] for k, v in r0["parts"].items()} !=
            {k: v["power_w"] for k, v in r1["parts"].items()}):
        raise ValueError(f"{label} changed parts or their powers")
    t0, t1 = _temperatures(r0), _temperatures(r1)
    if t0.keys() != t1.keys():
        raise ValueError(f"{label} changed reported temperature fields")
    error = {k: abs(v - t1[k]) for k, v in t0.items()}
    rise = {k: abs(v - r0["ambient_c"]) for k, v in t0.items()}
    worst = max(error, key=error.__getitem__)
    # The largest percentage can be on a different part from the largest K.
    pct = {k: 100 * e / rise[k] if rise[k] else (math.inf if e else 0.0)
           for k, e in error.items()}
    highest = max(pct, key=pct.__getitem__)
    with (np.load(before / f"{reference}.npz") as a, np.load(after / f"{label}.npz") as b):
        for k in ("xy", "points"):
            if not np.array_equal(a[k], b[k]):
                raise ValueError(f"{label} changed node coordinates or order")
        x, y = a["t_nodes"], b["t_nodes"]
        if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{label} mismatched or non-finite node temperatures")
        node_max = float(np.max(np.abs(x - y)))
        air_fields = _air_fields(a, b)
    s0, s1 = ref["seconds"]["run_analysis"], run["seconds"]["run_analysis"]
    return {
        "label": label, "before_s": s0, "after_s": s1, "speedup": s0 / s1,
        "device": run["device"], "air": run["air"],
        "board_method": m1.get("method"),
        "quality_before": m0.get("air_quality"), "quality_after": m1.get("air_quality"),
        "peak_before_c": r0["t_max_c"], "peak_after_c": r1["t_max_c"],
        "max_K": error[worst], "worst_K_at": worst, "max_rise_pct": pct[highest],
        "worst_pct_at": highest, "max_node_K": node_max,
        "max_part_K": max((v for k, v in error.items() if " t_" in k), default=0.0),
        "max_part_pct": max((v for k, v in pct.items() if " t_" in k), default=0.0),
        "within_solver_tol": all(e <= max(0.05, 0.001 * rise[k]) for k, e in error.items()),
        "balance_before_W": r0["balance_error_w"], "balance_after_W": r1["balance_error_w"],
        "reference_converged": m0["converged"], "board_converged": m1["converged"],
        "stop_before": _stop(m0), "stop_after": _stop(m1),
        "exchanges_before": m0["air_exchanges"], "exchanges_after": m1["air_exchanges"],
        "iterations_before": m0["air_iterations"], "iterations_after": m1["air_iterations"],
        "cells_before": m0["air_cells"], "cells_after": m1["air_cells"],
        "board_cells_before": m0.get("air_board_cells"), "board_cells_after": m1.get("air_board_cells"),
        "missed_board": 0 in (m0.get("air_board_cells"), m1.get("air_board_cells")),
        "nodes_compared": x.size,
        **air_fields,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--label", action="append")
    group.add_argument("--subset", action="store_true", help="Use labels in the after directory")
    p.add_argument("--csv", type=Path)
    p.add_argument("--board-gpu", action="store_true",
                   help="Pair *_correlations_gpu results with the CPU calculation of each board")
    p.add_argument("--limit-k", type=float, help="Fail above this change, including all nodes")
    args = p.parse_args()
    source = args.after if args.subset or args.board_gpu else args.before
    pattern = "*_correlations_gpu.json" if args.board_gpu else "*.json"
    labels = args.label or sorted(f.stem for f in source.glob(pattern))
    if not labels:
        p.error("No reference solves found")
    rows = [compare(args.before, args.after, label, board_gpu=args.board_gpu) for label in labels]
    for r in rows:
        air = ("  different air grids" if r["same_air_grid"] is False else
               f"  air {r['max_air_K']:.5g} K, {r['max_velocity_m_s']:.5g} m/s"
               if r["air_cells_compared"] else "")
        print(f"{r['label']:<34} {r['before_s']:6.2f} -> {r['after_s']:6.2f} s "
              f"{r['speedup']:4.2f}x  {r['max_K']:.6g} K  {r['max_rise_pct']:.4g}%  "
              f"nodes {r['max_node_K']:.6g} K  {r['stop_after']}{air}"
              + ("  WARNING air grid missed the board" if r["missed_board"] else ""))
    print(f"Median {statistics.median(r['speedup'] for r in rows):.3f}x, "
          f"total {sum(r['before_s'] for r in rows):.2f} -> "
          f"{sum(r['after_s'] for r in rows):.2f} s")
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return int(args.limit_k is not None and any(
        max(r["max_K"], r["max_node_K"]) > args.limit_k for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
