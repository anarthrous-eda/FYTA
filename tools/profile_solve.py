"""Profile one FYTA solve: where the time goes, and the answer it gave.

    .venv/Scripts/python.exe tools/profile_solve.py DESIGN --air solved --device cpu \
        --out profiles/ --label qfn [--power DES=W ...] [--set key=value ...]

Unless run with ``--no-profile``, needs pyinstrument on the path
(``PYTHONPATH`` to a folder it was installed
into with ``uv pip install --target``; the project's own environment is left
alone). Writes into ``--out``:

* ``LABEL.json``: the call tree (pruned under ``--min-pct`` of the run),
  FYTA's own stage times, every progress / detail line with its time,
  and the results (each part's temperatures, each layer's hottest point,
  the heat routes) for checking a faster solve's accuracy against;
* ``LABEL.html``: pyinstrument's own interactive tree, unpruned;
* ``LABEL.npz``: the board model's node temperatures and their positions.

The design's saved setup is used, with ``--air`` / ``--device`` and any
``--set`` (a ThermalSettings field, parsed as JSON where it can be) and
``--power`` on top. The board and its copper come from FYTA's caches when
they are there (``--clean`` rebuilds them, timed).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

T_START = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path)
    ap.add_argument("--air", choices=("correlations", "solved"), required=True)
    ap.add_argument("--device", choices=("auto", "cpu", "gpu"), default="cpu")
    ap.add_argument("--power", action="append", default=[], metavar="DES=W")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--power-scale", type=float, default=1.0,
                    help="Multiply every part's power, as the Scenarios tab does")
    ap.add_argument("--ambient-rise", type=float, default=0.0,
                    help="Add this many kelvin to the saved ambient")
    ap.add_argument("--then-power-scale", type=float,
                    help="Solve, multiply the powers again by this, and solve again in the "
                         "same process from the first run's air. The second run is reported.")
    ap.add_argument("--then-ambient-rise", type=float,
                    help="As --then-power-scale, for a change of ambient")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--app-start", action="store_true",
                    help="Import FYTA before NumPy to use the launcher's BLAS setting")
    ap.add_argument("--air-fields", action="store_true",
                    help="Save air cell temperatures and velocities after timing")
    ap.add_argument("--project", type=Path, help="A .fyta to use instead of the one beside")
    ap.add_argument("--warm-start", action="store_true",
                    help="Finish the air warm-up before timing, as the application does "
                         "while a solved-air project is open")
    ap.add_argument("--interval", type=float, default=0.001)
    ap.add_argument("--min-pct", type=float, default=0.25)
    ap.add_argument("--no-profile", action="store_true",
                    help="Time only (no sampler): checks the profiler's own overhead")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import logging
    logging.basicConfig(level=logging.WARNING)

    events: list[tuple[float, str, str]] = []
    t_run0 = [0.0]

    def say(kind):
        def f(msg: str) -> None:
            events.append((time.perf_counter() - t_run0[0], kind, msg))
        return f

    prof = None
    if not args.no_profile:
        try:
            sampler = importlib.import_module("pyinstrument")
        except ModuleNotFoundError:
            ap.error("Install pyinstrument to sample, or pass --no-profile for timings only")
        prof = sampler.Profiler(interval=args.interval)
        prof.start()
    t_imp = time.perf_counter()
    if args.app_start:
        importlib.import_module("fyta")
    import numpy as np

    from fyta.analysis import run_analysis
    from fyta.board import load_board, project_cache_dir
    from fyta.copper import load_or_build_copper
    from fyta.parts import PartSetup
    from fyta.placed import placed_parts, with_placed_parts
    from fyta.project_file import ProjectFile, load_beside
    from fyta.settings import ThermalSettings
    if args.air == "solved":
        from fyta.cfd.coupling import readings as air_readings  # numba / CuPy load: an import
    t_imp = time.perf_counter() - t_imp

    t_load = time.perf_counter()
    project = (ProjectFile.load(args.project) if args.project is not None
               else load_beside(args.design))
    board = load_board(args.design, read_cache=not args.clean, variant=project.variant)
    board.set_stackup_overrides(project.stackup_overrides)
    board = with_placed_parts(board, placed_parts(project.placed_parts))
    copper = load_or_build_copper(board, project_cache_dir(board.path),
                                  read_cache=not args.clean)
    t_load = time.perf_counter() - t_load

    ts = dict(project.thermal_settings)
    ts["air_model"] = args.air
    if args.air == "solved":
        ts["air_device"] = args.device
    else:
        ts["board_device"] = "gpu" if args.device == "gpu" else "cpu"
    for kv in args.set:
        k, v = kv.split("=", 1)
        ts[k] = _value(v)
    settings = ThermalSettings.from_dict(ts)
    if args.ambient_rise:
        settings.ambient_c += args.ambient_rise
    setups = {k: dict(v) for k, v in project.parts.items()}
    for spec in args.power:
        des, w = spec.split("=")
        s = PartSetup.from_dict(setups.get(des))
        s.power_w = float(w)
        setups[des] = s.to_dict()

    if args.warm_start and settings.air_model == "solved":
        from fyta.cfd import warmup
        job = warmup.start(settings)
        if job is not None:
            job.result()
    t_run0[0] = time.perf_counter()
    an = run_analysis(board, copper.shapes, project, settings=settings, part_setups=setups,
                      power_scale=args.power_scale, progress=say("stage"), detail=say("detail"))
    t_run = time.perf_counter() - t_run0[0]
    before_edit = None
    if args.then_power_scale is not None or args.then_ambient_rise is not None:
        # An edit in the application: the model is built again and the air
        # starts from the last run's.
        before_edit = {"run_analysis": t_run, "air_exchanges": getattr(an.air, "exchanges", None),
                       "t_max_c": an.result.t_max_c}
        settings.ambient_c += args.then_ambient_rise or 0.0
        args.power_scale *= args.then_power_scale or 1.0
        events.clear()
        t_run0[0] = time.perf_counter()
        an = run_analysis(board, copper.shapes, project, settings=settings, part_setups=setups,
                          power_scale=args.power_scale, progress=say("stage"),
                          detail=say("detail"), air_start=an.air)
        t_run = time.perf_counter() - t_run0[0]
    session = prof.stop() if prof is not None else None

    r = an.result
    # The still and forced SEMI cases use the same board, mesh and loads.
    # Preserve the flow conditions separately from numerical controls.
    physics = {key: getattr(settings, key) for key in (
        "orientation", "h_mode", "air_speed_m_s", "air_input", "flow_angle_deg",
        "air_volume_m3_h", "fan_curve", "air_region", "air_turbulence",
        "air_variable_properties", "radiation")}
    loader = sys.modules.get("fyta.thermal._native")
    native = ("fyta.thermal._board_setup" in sys.modules and loader is not None
              and loader.board_setup() is not None)
    doc = {
        "label": args.label, "design": str(args.design), "air": args.air,
        "app_start": args.app_start, "warm_start": args.warm_start, "physics": physics,
        "device": args.device, "settings_overrides": args.set, "powers": args.power,
        "power_scale": args.power_scale, "before_edit": before_edit,
        "seconds": {"imports": t_imp, "load": t_load, "run_analysis": t_run,
                    "process_to_end": time.perf_counter() - T_START},
        "stages": [[n, dt] for n, dt in an.stage_times],
        "events": events,
        "model": {"unknowns": r.info.get("unknowns"), "triangles": an.model.mesh.n_tris,
                  "mesh_mode": an.model.mesh.info.get("mode"), "iterations": r.iterations,
                  "method": r.method, "converged": r.converged,
                  "air": an.air.describe() if an.air is not None else None,
                  "air_cells": an.air.n_cells if an.air is not None else None,
                  "air_board_cells": getattr(an.air, "board_cells", None),
                  "air_exchanges": getattr(an.air, "exchanges", None),
                  "air_iterations": getattr(an.air, "air_iterations", None),
                  "air_quality": getattr(an.air, "quality", None),
                  "native_setup_loaded": native,
                  "air_device": getattr(an.air, "device", None),
                  "air_settling": getattr(an.air, "settling", None),
                  "board_device": "gpu" if r.method == "gpu-pcg" else "cpu",
                  "air_stopped": getattr(an.air, "stopped", None),
                  "result_info": {k: v for k, v in r.info.items()
                                  if isinstance(v, (int, float, str, bool))}},
        "results": {
            "t_max_c": r.t_max_c, "power_in_w": r.power_in_w, "ambient_c": r.ambient_c,
            "balance_error_w": r.balance_error_w, "routes_w": r.routes_w,
            "parts": {p.designator: {"power_w": p.power_w, "t_board_c": p.t_board_c,
                                     "t_case_c": p.t_case_c, "t_junction_c": p.t_junction_c}
                      for p in an.part_rows},
            "layers": [la.to_dict() for la in an.layer_rows],
        },
    }
    if prof is not None and session is not None:
        session.save(args.out / f"{args.label}.pyisession")
        doc["tree"] = _tree(session, args.min_pct)
        (args.out / f"{args.label}.html").write_text(
            prof.output_html(), encoding="utf-8")
    if trace := getattr(an.air, "trace", None):
        # Every exchange's readings: a stopping test can be tried on these
        # without another solve (studies/solve_times/budget.py).
        seconds, iterations, converged, values = zip(*trace, strict=True)
        doc["air_trace"] = {"names": an.air.reading_names, "seconds": seconds,
                            "air_iterations": iterations, "air_converged": converged,
                            "change_k": an.air.history_k,
                            "readings": [v.tolist() for v in values],
                            # The board reported: the last exchange's, or one
                            # solved against the mean air of several.
                            "averaged": getattr(an.air, "averaged", 0),
                            "reported": air_readings(r).tolist()}
    (args.out / f"{args.label}.json").write_text(json.dumps(doc, indent=1, default=float),
                                                 encoding="utf-8")
    fields: dict = {}
    if args.air_fields and an.air is not None:
        from fyta.cfd.check import grid_key, samples
        fields = {"air_key": np.frombuffer(grid_key(an.air), np.uint8), "air": samples(an.air)}
    np.savez_compressed(args.out / f"{args.label}.npz", t_nodes=r.t_nodes,
                        xy=an.model.mesh.xy, points=an.model.mesh.points, **fields)
    print(f"{args.label}: imports {t_imp:.1f} s, load {t_load:.1f} s, "
          f"run {t_run:.1f} s, Tmax {r.t_max_c:.2f} C")
    return 0


def _tree(session, min_pct: float) -> dict:
    """The sampled call tree as nested dicts, pyinstrument's own grouping of
    import machinery and its wrappers removed; nodes under *min_pct* of the
    whole run folded into their parent's "(other)"."""
    processors = importlib.import_module("pyinstrument.processors")
    root = session.root_frame()
    for p in (processors.remove_importlib, processors.remove_tracebackhide,
              processors.merge_consecutive_self_time, processors.aggregate_repeated_calls,
              processors.remove_irrelevant_nodes, processors.remove_unnecessary_self_time_nodes):
        root = p(root, options={"filter_threshold": 0.0})
        if root is None:
            return {}
    total = root.time or 1e-12
    cut = total * min_pct / 100.0

    def walk(f) -> dict:
        kids = [c for c in f.children if c.time >= cut]
        rest = f.time - sum(c.time for c in kids)
        node = {"name": f.function or "?", "file": f.file_path_short or "",
                "line": f.line_no or 0, "s": round(f.time, 4),
                "children": [walk(c) for c in sorted(kids, key=lambda c: -c.time)]}
        if node["children"] and rest > cut:
            node["children"].append({"name": "(self + small calls)", "file": "", "line": 0,
                                     "s": round(rest, 4), "children": []})
        return node
    return walk(root)


if __name__ == "__main__":
    sys.exit(main())
