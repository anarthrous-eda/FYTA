"""HETA command line.

    python HETA.py summary DESIGN           layers, stackup, parts, outline
    python HETA.py stackup DESIGN           plies with their thermal materials
    python HETA.py parts   DESIGN           each part's power and package model, and their sources
    python HETA.py gaps    DESIGN [--json]  what the design still needs (the Checklist)
    python HETA.py run     DESIGN [--json] [--fail-exit]   solve: temperatures and margins
    python HETA.py report  DESIGN -o FILE.html|.pdf        the design report
    python HETA.py gui     [DESIGN]         the board viewer (no arguments: the launcher)

The project file beside the design (``<design>.heta``) supplies the variant,
the parts' power and models, the materials and the conditions; options of
``run`` override them for that run and are not saved.

``run`` and ``gaps`` take ``--json``: the full result on stdout as one JSON
document (:mod:`heta.cli_json`, assumptions included), with progress on
stderr. With ``--fail-exit`` ``run`` exits with status 1 when a part is over
its limit (``--fail-on-warn``: also when one uses over 85 % of its budget or
has no junction model) and ``gaps`` when a high-priority item is open. A
missing design or bad arguments exit with 2.

GUI and command line share one compute core (:mod:`heta.analysis`), so their
numbers cannot differ.

DESIGN is an Altium .PrjPcb / .PcbDoc or a KiCad .kicad_pcb / .kicad_pro.
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from heta.board import Board, load_board, project_cache_dir
from heta.project_file import ProjectFile, load_beside

_DESIGN_HELP = "Altium .PrjPcb / .PcbDoc, or KiCad .kicad_pcb / .kicad_pro"


def _fmt(v: float | None, spec: str = ".1f", none: str = "-") -> str:
    return none if v is None else format(v, spec)


def cmd_summary(board: Board) -> str:
    from heta.thermal.build import board_outline
    st = board.stackup
    lines = [f"Design: {board.path}", f"Kind: {board.kind}"]
    if board.variant is not None and board.variant.label:
        lines.append(f"Variant: {board.variant.label}")
    try:
        ol = board_outline(board)
        x0, y0, x1, y1 = ol.bounds
        lines.append(f"Board: {x1 - x0:.1f} x {y1 - y0:.1f} mm, {ol.area / 100:.1f} cm^2, "
                     f"{st.total_thickness_mm:.3f} mm thick")
    except ValueError as e:
        lines.append(f"Board: {e}")
    lines.append(f"Copper layers: {len(st.copper)}")
    for c in st.copper:
        lines.append(f"  {c.name:<16} {c.thickness_mm * 1000:6.1f} um"
                     + ("  plane" if c.is_plane else ""))
    fitted = [c for c in board.components if c.fitted]
    lines.append(f"Parts: {len(board.components)} ({len(fitted)} fitted)")
    lines.append(f"Nets: {len(board.nets)}")
    x = board.extract
    lines.append(f"Vias: {len(x.vias)}; plated through-hole pads: "
                 f"{sum(1 for p in x.pads if p.is_through_hole and p.is_plated)}")
    for n in st.notes:
        lines.append(f"Note: {n}")
    return "\n".join(lines)


def cmd_stackup(board: Board, project: ProjectFile) -> str:
    from heta.importers.altium.extract import STACK_PLY_COPPER
    from heta.settings import ThermalSettings
    from heta.thermal import materials as mt
    from heta.thermal.build import ply_material
    settings = ThermalSettings.from_dict(project.thermal_settings)
    cu = mt.conductors()[settings.conductor]
    lines = [f"{'Ply':<18} {'Kind':<11} {'t (um)':>8}  {'k_xy':>6} {'k_z':>6}  Material"]
    for p in board.stackup.plies:
        if p.kind == STACK_PLY_COPPER:
            lines.append(f"{p.name:<18} {p.kind:<11} {p.thickness_mm * 1000:8.1f}  "
                         f"{cu.k:6.0f} {cu.k:6.0f}  {cu.name}")
        else:
            m, assumed = ply_material(p, settings, project.ply_materials)
            lines.append(f"{p.name:<18} {p.kind:<11} {p.thickness_mm * 1000:8.1f}  "
                         f"{m.k_xy:6.2f} {m.k_z:6.2f}  {m.name}{' (assumed)' if assumed else ''}")
    return "\n".join(lines)


def cmd_parts(board: Board, project: ProjectFile) -> str:
    from heta.parts import resolve_parts
    rows = resolve_parts(board, project.parts)
    lines = [f"{'Part':<8} {'Footprint':<26} {'Side':<6} {'Power W':>8} {'thJC':>6} "
             f"{'thJB':>6} {'Tjmax':>6}  Package / sources"]
    for r in rows:
        src = ", ".join(f"{k}: {v}" for k, v in (
            ("power", r.power_from), ("package", r.package_from),
            ("theta", r.theta_jb_from), ("Tj", r.tj_max_from)) if v)
        lines.append(f"{r.designator:<8} {r.footprint[:26]:<26} {r.side[:6]:<6} "
                     f"{_fmt(r.power_w, '.3g'):>8} {_fmt(r.theta_jc, '.1f'):>6} "
                     f"{_fmt(r.theta_jb, '.1f'):>6} {_fmt(r.tj_max_c, '.0f'):>6}  "
                     f"{r.package.name if r.package else ''}"
                     f"{'  [' + src + ']' if src else ''}"
                     f"{'' if r.fitted else '  (not fitted)'}")
        for n in r.notes:
            lines.append(f"         ! {n}")
    return "\n".join(lines)


def cmd_gaps(board: Board, project: ProjectFile, as_json: bool) -> tuple[str, bool]:
    from heta import checklist as ck
    from heta import cli_json
    gaps = ck.find_gaps(board, project)
    high = any(g.priority == ck.HIGH for g in ck.open_gaps(gaps))
    if as_json:
        doc = cli_json.header("gaps", board) | ck.gaps_to_dict(gaps)
        doc["verdict"] = cli_json.FAIL if high else (
            cli_json.WARN if ck.open_gaps(gaps) else cli_json.PASS)
        return cli_json.dumps(doc), high
    lines = [ck.summary_text(gaps) + "."]
    for g in gaps:
        lines.append(f"[{g.priority}{', dismissed' if g.dismissed else ''}] {g.title} "
                     f"(fix on {g.tab})")
        if g.items:
            lines.append("    " + ", ".join(g.items))
    return "\n".join(lines), high


def _apply_overrides(args, project: ProjectFile):
    from heta.parts import PartSetup, parse_quantity
    from heta.settings import ThermalSettings
    settings = ThermalSettings.from_dict(project.thermal_settings)
    for key, value in (("ambient_c", args.ambient), ("orientation", args.orientation),
                       ("h_mode", args.h_mode), ("air_speed_m_s", args.air_speed),
                       ("mesh_max_area_mm2", args.mesh_area)):
        if value is not None:
            setattr(settings, key, value)
    if args.no_radiation:
        settings.radiation = False
    setups = {k: dict(v) for k, v in project.parts.items()}
    for spec in args.power or ():
        des, _, val = spec.partition("=")
        w = parse_quantity(val, "W")
        if not des or w is None:
            raise SystemExit(f"HETA: --power wants DESIGNATOR=WATTS, got {spec!r}")
        s = PartSetup.from_dict(setups.get(des))
        s.power_w = w
        setups[des] = s.to_dict()
    for spec in args.package or ():
        des, _, name = spec.partition("=")
        s = PartSetup.from_dict(setups.get(des))
        s.package = name or None
        setups[des] = s.to_dict()
    return settings, setups


def cmd_run(board: Board, project: ProjectFile, args) -> tuple[str, int]:
    from heta import checklist as ck
    from heta import cli_json
    from heta.analysis import FAIL, UNCHECKED, WARN, run_analysis
    from heta.copper import load_or_build_copper
    settings, setups = _apply_overrides(args, project)

    def progress(msg: str) -> None:
        print(msg, file=sys.stderr)

    copper = load_or_build_copper(board, project_cache_dir(board.path),
                                  read_cache=not args.clean, progress=progress)
    an = run_analysis(board, copper.shapes, project, settings=settings, part_setups=setups,
                      progress=progress)
    c = an.counts
    code = 0
    if args.fail_exit and (c[FAIL] or (args.fail_on_warn and (c[WARN] or c[UNCHECKED]))):
        code = 1
    if args.json:
        gaps = ck.find_gaps(board, project, an.parts)
        return cli_json.dumps(cli_json.run_doc(board, an, gaps)), code
    r = an.result
    lines = [f"Hottest point {r.t_max_c:.1f} C; {r.power_in_w:.3g} W dissipated; ambient "
             f"{r.ambient_c:g} C.",
             f"Parts: {c[FAIL]} over limit, {c[WARN]} over 85 % of budget, "
             f"{c[UNCHECKED]} without a junction model, {c['pass']} pass.", ""]
    lines.append(f"{'Part':<8} {'Power W':>8} {'Model':<9} {'T board':>8} {'T case':>7} "
                 f"{'Tj':>7} {'Tj max':>7} {'Budget':>7}  Status")
    for p in an.part_rows:
        lines.append(f"{p.designator:<8} {p.power_w:8.3g} {p.level:<9} {p.t_board_c:8.1f} "
                     f"{_fmt(p.t_case_c):>7} {_fmt(p.t_junction_c):>7} "
                     f"{_fmt(p.tj_max_c, '.0f'):>7} "
                     f"{_fmt(None if p.budget_used is None else 100 * p.budget_used, '.0f'):>6}"
                     f"{'%' if p.budget_used is not None else ' '}  {p.status}")
    lines += ["", f"{'Layer':<16} {'T max':>7} {'T mean':>7}  Hotspot (mm)"]
    for la in an.layer_rows:
        lines.append(f"{la.name:<16} {la.t_max_c:7.1f} {la.t_mean_c:7.1f}  "
                     f"({la.hotspot_xy[0]:.1f}, {la.hotspot_xy[1]:.1f})")
    lines += ["", "Heat routes:"]
    for k, v in r.routes_w.items():
        share = 100 * v / r.power_in_w if r.power_in_w else 0.0
        lines.append(f"  {k:<24} {v:8.3g} W  {share:5.1f} %")
    for name, fh in r.face_h.items():
        lines.append(f"  {name} face: h {fh.h:.2f} W/m^2K ({fh.correlation}"
                     f"{', extrapolated' if fh.extrapolated else ''}), radiation "
                     f"{r.face_h_rad_mean.get(name, 0.0):.2f} W/m^2K")
    lines += ["", f"Solved {r.info['unknowns']} unknowns in {an.elapsed_s:.1f} s "
              f"({r.iterations} iterations, {r.method}; energy balance error "
              f"{r.balance_error_w:.2g} W).", "", "Assumptions:"]
    lines += [f"  - {a}" for a in settings.assumptions()]
    return "\n".join(lines), code


def build_parser() -> argparse.ArgumentParser:
    from heta import __version__
    p = argparse.ArgumentParser(prog="HETA", description=(
        "HETA - Hotspot & Electro-Thermal Analyser: PCB thermal analysis."))
    p.add_argument("--version", action="version", version=f"HETA {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="Log progress")
    sub = p.add_subparsers(dest="command", required=True)

    def design_cmd(name: str, helptext: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("design", type=Path, help=_DESIGN_HELP)
        sp.add_argument("--variant", default=None,
                        help="Assembly variant ('' for the base design)")
        sp.add_argument("--clean", action="store_true",
                        help="Ignore the extract and copper caches")
        return sp

    design_cmd("summary", "Layers, stackup, parts and outline")
    design_cmd("stackup", "Plies with their thermal materials")
    design_cmd("parts", "Each part's power and package model, with sources")
    sp = design_cmd("gaps", "What the design still needs (the Checklist)")
    sp.add_argument("--json", action="store_true", help="JSON on stdout")
    sp.add_argument("--fail-exit", action="store_true",
                    help="Exit with status 1 when a high-priority item is open")
    sp = design_cmd("run", "Solve the board: temperatures and margins")
    sp.add_argument("--json", action="store_true", help="JSON on stdout")
    sp.add_argument("--fail-exit", action="store_true",
                    help="Exit with status 1 when a part is over its limit")
    sp.add_argument("--fail-on-warn", action="store_true",
                    help="With --fail-exit: also fail on parts over 85 %% of their budget "
                         "or without a junction model")
    sp.add_argument("--ambient", type=float, help="Ambient air, C")
    sp.add_argument("--orientation", choices=("horizontal", "vertical"))
    sp.add_argument("--h-mode", choices=("natural", "forced", "fixed"))
    sp.add_argument("--air-speed", type=float, help="Air speed for --h-mode forced, m/s")
    sp.add_argument("--no-radiation", action="store_true", help="Leave radiation out")
    sp.add_argument("--mesh-area", type=float, help="Largest mesh triangle, mm^2")
    sp.add_argument("--power", action="append", metavar="DES=W",
                    help="A part's power for this run, e.g. U1=0.8 or U1=800mW (repeatable)")
    sp.add_argument("--package", action="append", metavar="DES=NAME",
                    help="A part's library package for this run (repeatable)")
    sp = design_cmd("report", "Write the design report")
    sp.add_argument("-o", "--output", type=Path, required=True,
                    help="Report file: .html or .pdf")
    sp.add_argument("--json", action="store_true", help="Also write a .json beside it")
    sp.add_argument("--fail-exit", action="store_true",
                    help="Exit with status 1 when a part is over its limit")
    sp = sub.add_parser("gui", help="Open the board viewer")
    sp.add_argument("design", type=Path, nargs="?", default=None, help=_DESIGN_HELP)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None and len(sys.argv) == 1:
        # No arguments (double-click, or Run in the IDE): the launcher, as FYPA.
        logging.basicConfig(level=logging.WARNING,
                            format="%(levelname)s %(name)s: %(message)s")
        from heta import log_buffer
        log_buffer.install()
        from heta.viewer.app import main as gui_main
        return gui_main(None)
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    from heta import log_buffer
    log_buffer.install()
    if args.command == "gui":
        from heta.viewer.app import main as gui_main
        return gui_main(args.design)
    if not args.design.exists():
        print(f"HETA: design not found: {args.design}", file=sys.stderr)
        return 2
    project = load_beside(args.design)
    variant = args.variant if args.variant is not None else project.variant
    board = load_board(args.design, read_cache=not args.clean, variant=variant)
    board.set_stackup_overrides(project.stackup_overrides)
    code = 0
    if args.command == "summary":
        out = cmd_summary(board)
    elif args.command == "stackup":
        out = cmd_stackup(board, project)
    elif args.command == "parts":
        out = cmd_parts(board, project)
    elif args.command == "gaps":
        out, high = cmd_gaps(board, project, args.json)
        code = 1 if (args.fail_exit and high) else 0
    elif args.command == "run":
        out, code = cmd_run(board, project, args)
    elif args.command == "report":
        from heta.report import build_report, write_report
        report = build_report(board, project, progress=lambda m: print(m, file=sys.stderr))
        written = write_report(report, args.output, json_sidecar=args.json)
        sev, head, _why = report.verdict()
        out = f"{sev}: {head}\n" + "\n".join(f"wrote {p}" for p in written)
        code = 1 if (args.fail_exit and sev == "FAIL") else 0
    else:  # pragma: no cover - argparse rejects it
        return 2
    print(out)
    return code
