"""Summarise the profiles tools/profile_solve.py wrote.

    .venv/Scripts/python.exe tools/profile_report.py PROFILE_DIR [--text LABEL ...]
        [--json OUT.json] [--compare BASE_DIR]

* the readable tree of each run (import chains folded into one node, thread
  waits named, multigrid levels numbered, wrapper chains merged);
* each run split into the same phases (:data:`PHASES`), every sampled
  second counted once, for comparing runs and designs;
* ``--text``: those runs' trees printed as indented text;
* ``--json``: all of it in one file (the interactive page reads it);
* ``--compare``: each run's time and answer against the same label in
  BASE_DIR (a faster solve's accuracy check: every part's junction, board
  and case temperature and each layer's hottest point, as the change in K
  and as a share of the rise over ambient).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

#: The phases a run is split into, in drawing order.
PHASES = [
    ("imports", "Imports and JIT cache load"),
    ("load", "Load the design"),
    ("build", "Build the board model"),
    ("fem", "Board model solve"),
    ("air_setup", "Air: grid and set-up"),
    ("air_p", "Air: pressure solve"),
    ("air_ue", "Air: momentum and energy solves"),
    ("air_other", "Air: assembly and the rest of each iteration"),
    ("air_nest", "Air: turns between nested grids"),
    ("exchange", "Exchange: air to board, radiation"),
    ("results", "Results and other"),
]

#: Friendly names: (function, file fragment) -> label.
LABELS = {
    ("run_analysis", "analysis.py"): "One run (run_analysis)",
    ("build_model", "build.py"): "Build the board model",
    ("_build_model", "build.py"): "Build the board model",
    ("build_mesh", "mesh.py"): "Mesh the board (triangles)",
    ("_triangulate", "mesh.py"): "Triangulate",
    ("layer_copper", "build.py"): "Copper per layer",
    ("area_weights", "build.py"): "Area weights (heat regions on the mesh)",
    ("disc_weights", "build.py"): "Barrel / via disc weights",
    ("_part_body", "build.py"): "Part bodies on the mesh",
    ("solve", "fem.py"): "Board model solve (FEM, convection + radiation iterate)",
    ("_solve_step", "fem.py"): "One linear solve (PARDISO factor / PCG)",
    ("_pcg", "fem.py"): "PCG, preconditioned by the kept factorisation",
    ("factorize", "fem.py"): "PARDISO factorisation",
    ("conduction_matrix", "fem.py"): "Conduction matrix assembly",
    ("solve_coupled", "coupling.py"): "Solved air: board and air coupled",
    ("run_air", "coupling.py"): "Air iterations (one exchange's worth)",
    ("give_back", "coupling.py"): "Air to board: h, air temperature, radiation",
    ("solve", "nest.py"): "Nested grids: fine and coarse take turns",
    ("solve", "fv3d.py"): "Air SIMPLEC iterations (processor)",
    ("solve", "gpu_fv3d.py"): "Air SIMPLEC iterations (graphics card)",
    ("solve_sym", "fv3d.py"): "Pressure correction (PCG + multigrid)",
    ("solve_asym", "fv3d.py"): "Momentum / energy (BiCGStab)",
    ("pcg", "linsolve.py"): "PCG",
    ("bicgstab", "linsolve.py"): "BiCGStab",
    ("smooth", "linsolve.py"): "Red-black Gauss-Seidel sweeps",
    ("surroundings", "radiation.py"): "Radiation: rays to the surroundings",
    ("load_board", "board.py"): "Read the design",
    ("load_or_build_copper", "copper.py"): "Copper shapes (cache or build)",
    ("_compile_for_args", "dispatcher.py"): "Numba: load compiled kernels from cache",
    ("__init__", "coupling.py"): "Node weights (board nodes to air cells)",
    ("boundary", "nest.py"): "Nest: coarse air onto the fine grid's sides",
    ("restrict", "nest.py"): "Nest: fine air onto the coarse grid",
}

WAITS = {"lock.acquire", "wait", "result", "_result_or_cancel", "result_iterator"}


def label_of(n: dict) -> str:
    if n["name"] == "solve" and "fem.py" in n["file"] and 0 < n["line"] < 1500:
        return "PARDISO back-substitution"
    for (fn, frag), lab in LABELS.items():
        if n["name"] == fn and frag in n["file"]:
            return lab
    return ""


def phase_of(n: dict, inherited: str) -> str:
    name, f = n["name"], n["file"]
    if name == "<module>" or name.startswith("import "):
        return "imports"
    if name == "_compile_for_args":
        return "imports"
    if name in ("load_board", "load_or_build_copper", "load_beside", "with_placed_parts",
                "load") and inherited in ("results", "load"):
        return "load"
    if name == "build_model" and "build.py" in f:
        return "build"
    if name == "solve" and "fem.py" in f and n["line"] > 1500:
        return "fem"
    if name == "solve_coupled":
        return "air_setup"
    if name == "run_air":
        return "air_other"
    if name in ("solve_sym", "solve_pressure") or (name == "pcg" and "gpu.py" in f):
        return "air_p"
    if name in ("solve_asym", "solve_momentum", "solve_energy") or (
            name == "bicgstab" and "gpu.py" in f):
        return "air_ue"
    if name in ("boundary", "restrict") and "nest.py" in f:
        return "air_nest"
    if name == "give_back":
        return "exchange"
    return inherited


def curate(n: dict, total: float, depth_vc: int = 0, inherited: str = "results") -> dict:
    """The readable tree: import chains as one node, waits named, multigrid
    levels numbered, single-child wrapper chains merged."""
    name = n["name"]
    ph = phase_of(n, inherited)
    if name == "<module>":
        mod = n["file"].replace("\\", "/").removesuffix(".py").removesuffix("/__init__")
        return {"name": f"import {mod}", "file": n["file"], "line": 0, "s": n["s"],
                "label": "First-use import", "children": [], "ph": "imports"}
    kids = n["children"]
    cycle = name in ("vcycle", "_cycle")
    vc = depth_vc + 1 if cycle else 0
    out: dict = {"name": name, "file": n["file"], "line": n["line"], "s": n["s"],
           "label": label_of(n), "children": [curate(c, total, vc, ph) for c in kids],
           "ph": ph}
    if cycle:
        coarsest = not any(c["name"] in ("vcycle", "_cycle") for c in kids)
        out["label"] = (f"Multigrid V-cycle, level {depth_vc}"
                        + (" (coarsest: 2 x 60 sweeps)" if coarsest else ""))
    # fold the import children into one
    imps = [c for c in out["children"] if c["name"].startswith("import ")]
    if len(imps) > 1:
        rest = [c for c in out["children"] if not c["name"].startswith("import ")]
        out["children"] = rest + [{"name": "imports", "file": "", "line": 0,
                                   "s": round(sum(c["s"] for c in imps), 4),
                                   "label": "First-use imports", "children": imps,
                                   "ph": "imports"}]
    # thread waits
    if name in WAITS:
        return {"name": "wait", "file": n["file"], "line": 0, "s": n["s"],
                "label": "Waiting for worker threads (their work is not sampled)",
                "children": [], "ph": ph}
    # merge a wrapper whose one child takes nearly all its time
    if (len(out["children"]) == 1 and out["children"][0]["s"] >= 0.97 * out["s"]
            and not out["children"][0]["name"].startswith(("import", "wait"))
            and out["children"][0]["name"] != "vcycle" and name != "vcycle"):
        c = out["children"][0]
        lab = out["label"] or c["label"]
        return {**c, "name": f"{name} › {c['name']}", "s": out["s"],
                "label": lab if out["label"] else c["label"]}
    out["children"].sort(key=lambda c: -c["s"])
    return out


def phases(tree: dict) -> dict[str, float]:
    """Every sampled second in one phase: a node's own time (less its
    children's) goes to the phase of its nearest classified ancestor."""
    acc = {k: 0.0 for k, _ in PHASES}

    def walk(n: dict, inherited: str) -> None:
        ph = phase_of(n, inherited)
        own = n["s"] - sum(c["s"] for c in n["children"])
        acc[ph] += max(own, 0.0)
        for c in n["children"]:
            walk(c, ph)
    walk(tree, "results")
    return acc


def text_tree(n: dict, total: float, *, depth: int = 9, min_pct: float = 1.5,
              prefix: str = "", last: bool = True, top: bool = True) -> list[str]:
    pct = 100 * n["s"] / total
    lab = f"  — {n['label']}" if n.get("label") else ""
    where = f"  ({Path(n['file']).name}:{n['line']})" if n.get("line") else ""
    head = "" if top else (prefix + ("└─ " if last else "├─ "))
    lines = [f"{head}{n['s']:6.2f} s {pct:5.1f} %  {n['name']}{lab}{where}"]
    if depth <= 0:
        return lines
    kids = [c for c in n["children"] if 100 * c["s"] / total >= min_pct]
    sub = "" if top else prefix + ("   " if last else "│  ")
    for i, c in enumerate(kids):
        lines += text_tree(c, total, depth=depth - 1, min_pct=min_pct, prefix=sub,
                           last=i == len(kids) - 1, top=False)
    return lines


def load(folder: Path) -> dict[str, dict]:
    runs = {}
    for p in sorted(folder.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "results" not in d or d.get("label", "").startswith("test"):
            continue
        root = d.get("tree")
        # (a --no-profile run has no tree: timing and answer only)
        d["curated"] = curate(root, root["s"]) if root else None
        d["phases"] = phases(root) if root else {}
        runs[p.stem] = d
    return runs


def compare(runs: dict, base: dict) -> list[str]:
    out = []
    for lab, d in runs.items():
        b = base.get(lab)
        if b is None:
            continue
        amb = float(b["results"].get("ambient_c", 25.0))
        worst, worst_pct, where = 0.0, 0.0, ""
        for des, p in d["results"]["parts"].items():
            q = b["results"]["parts"].get(des)
            if q is None:
                continue
            for k in ("t_junction_c", "t_board_c", "t_case_c"):
                if p.get(k) is None or q.get(k) is None:
                    continue
                dk = p[k] - q[k]
                rise = max(q[k] - amb, 1e-6)
                if abs(dk) > abs(worst):
                    worst, worst_pct, where = dk, 100 * dk / rise, f"{des} {k}"
        for la, lb in zip(d["results"]["layers"], b["results"]["layers"], strict=False):
            dk = la["t_max_c"] - lb["t_max_c"]
            if abs(dk) > abs(worst):
                worst, where = dk, f"layer {lb['name']} max"
                worst_pct = 100 * dk / max(lb["t_max_c"] - amb, 1e-6)
        t0 = b["seconds"]["run_analysis"]
        t1 = d["seconds"]["run_analysis"]
        out.append(f"{lab:<36} {t0:7.1f} s -> {t1:7.1f} s ({t0 / max(t1, 1e-9):4.2f}x)  "
                   f"worst {worst:+.2f} K ({worst_pct:+.1f} % of rise) at {where}; "
                   f"Tmax {b['results']['t_max_c']:.2f} -> {d['results']['t_max_c']:.2f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--text", nargs="*", default=None)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--depth", type=int, default=9)
    ap.add_argument("--min-pct", type=float, default=1.5)
    a = ap.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    runs = load(a.folder)
    if a.text is not None:
        for lab in (a.text or [k for k, v in runs.items() if v["curated"]]):
            d = runs[lab]
            t = d["curated"]
            print(f"### {lab}  ({d['seconds']['run_analysis']:.1f} s in the run, "
                  f"{t['s']:.1f} s sampled in all)")
            print("\n".join(text_tree(t, t["s"], depth=a.depth, min_pct=a.min_pct)))
            print()
    if a.compare:
        print("\n".join(compare(runs, load(a.compare))))
    if a.json:
        slim = {lab: {k: d[k] for k in ("label", "design", "air", "device", "seconds",
                                        "stages", "model", "curated", "phases", "results",
                                        "powers")}
                for lab, d in runs.items() if d["curated"]}
        a.json.write_text(json.dumps({"phases": PHASES, "runs": slim}), encoding="utf-8")
    if a.text is None and not a.compare and not a.json:
        for lab, d in runs.items():
            ph = d["phases"]
            if not ph:
                continue
            tot = sum(ph.values())
            print(f"{lab:<36} {tot:6.1f} s  " + "  ".join(
                f"{k}={v:.1f}" for k, v in ph.items() if v >= 0.05))
    return 0


if __name__ == "__main__":
    sys.exit(main())
