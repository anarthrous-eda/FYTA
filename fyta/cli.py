"""FYTA command line.

    python FYTA.py summary DESIGN           layers, stackup, parts, outline
    python FYTA.py stackup DESIGN           plies with their thermal materials
    python FYTA.py parts   DESIGN           each part's power and package model, and their sources
    python FYTA.py gaps    DESIGN [--json]  what the design still needs (the Checklist)
    python FYTA.py run     DESIGN [--json] [--fail-exit]   solve: temperatures and margins
    python FYTA.py scenarios DESIGN [--json] [--name N]    solve the saved scenarios
    python FYTA.py report  DESIGN [-o FILE.html|.pdf|FOLDER] [--format html|pdf|both]
                                                    the design report
    python FYTA.py gui     [DESIGN]         the board viewer (no arguments: the launcher)

The project file beside the design (``<design>.fyta``) supplies the variant,
the parts' power and models, the materials and the conditions; options of
``run`` override them for that run and are not saved.

``run`` and ``gaps`` take ``--json``: the full result on stdout as one JSON
document (:mod:`fyta.cli_json`, assumptions included), with progress on
stderr. With ``--fail-exit`` ``run`` exits with status 1 when a part is over
its limit. With ``--fail-on-warn`` this includes solved-air warnings, parts
over 85 % of budget and missing junction models. The ``gaps`` command
fails when a high-priority item is open. A
missing design or bad arguments exit with 2.

GUI and command line share one compute core (:mod:`fyta.analysis`), so their
numbers cannot differ.

DESIGN is an Altium .PrjPcb / .PcbDoc, a KiCad .kicad_pcb / .kicad_pro or an
Allegro .brd.
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from fyta import display_units as du
from fyta.board import Board, load_board, project_cache_dir
from fyta.cfd.quality import AIR_QUALITIES
from fyta.project_file import ProjectFile, load_beside
from fyta.safe_paths import OtherComputerError, allow_share
from fyta.settings import AIR_MODELS, MESH_QUALITIES, SPREAD_REGIONS, SPREAD_SIDES
from fyta.thermal import materials as mt

_DESIGN_HELP = "Altium .PrjPcb / .PcbDoc, KiCad .kicad_pcb / .kicad_pro, or Allegro .brd"


def _shown(text: str) -> str:
    """Text from a design, for the console: a terminal acts on the control
    characters in it, so they are written out."""
    return "".join(c if c in "\n\t" or not (ord(c) < 32 or 127 <= ord(c) < 160)
                   else f"\\x{ord(c):02x}" for c in text)


def _fmt(v: float | None, spec: str = ".1f", none: str = "-") -> str:
    return none if v is None else format(v, spec)


def _u(v: float | None, kind: str, spec: str = ".1f", none: str = "-") -> str:
    """An SI number in the --units / --temp units, without the unit."""
    return du.number(v, kind, spec, none=none)


def _quantity(text: str | None, kind: str, option: str) -> float | None:
    """An option's value in SI (None when not given): a bare number in the
    --units / --temp units, or with its own unit (``--ambient 77F``,
    ``--air-heating 0.5in``)."""
    if text is None:
        return None
    return _given(text, kind, option)


def _sun_figure(text: str, option: str) -> float:
    """An irradiance (W/m^2) given to *option*; "peak" for MIL-STD-810's."""
    if text.strip().lower() == "peak":
        return mt.SUN_PEAK_W_M2
    try:
        g = float(text.lower().replace("w/m^2", "").replace("w/m2", "").strip())
    except ValueError:
        g = -1.0
    if not 0 <= g < 1e5:
        raise SystemExit(f"FYTA: {option} wants W/m^2, e.g. 1000 or peak, got {text!r}")
    return g


def _given(text: str, kind: str, option: str) -> float:
    """A given option's value in SI (see :func:`_quantity`)."""
    try:
        return du.parse(text, kind)
    except ValueError as e:
        raise SystemExit(f"FYTA: {option}: {e}") from None


def cmd_summary(board: Board) -> str:
    from fyta.thermal.build import board_outline
    st = board.stackup
    lines = [f"Design: {board.path}", f"Kind: {board.kind}"]
    if board.variant is not None and board.variant.label:
        lines.append(f"Variant: {board.variant.label}")
    try:
        ol = board_outline(board)
        x0, y0, x1, y1 = ol.bounds
        lines.append(f"Board: {du.fmt_dims((x1 - x0, y1 - y0), du.LENGTH_BIG, ".1f")}, "
                     f"{ol.area / 100:.1f} cm^2, "
                     f"{du.fmt(st.total_thickness_mm, du.LENGTH, '.3f')} thick")
    except ValueError as e:
        lines.append(f"Board: {e}")
    lines.append(f"Copper layers: {len(st.copper)}")
    for c in st.copper:
        lines.append(f"  {c.name:<16} {_u(c.thickness_mm, du.THIN, '6.4f')} {du.unit(du.THIN)}"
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
    from fyta.importers.altium.extract import STACK_PLY_COPPER
    from fyta.settings import ThermalSettings
    from fyta.thermal import materials as mt
    from fyta.thermal.build import ply_material
    settings = ThermalSettings.from_dict(project.thermal_settings)
    cu = mt.conductors()[settings.conductor]
    t_head = f"t ({du.unit(du.THIN)})"
    lines = [f"{'Ply':<18} {'Kind':<11} {t_head:>8}  {'k_xy':>6} {'k_z':>6}  Material"]
    for p in board.stackup.plies:
        if p.kind == STACK_PLY_COPPER:
            lines.append(f"{p.name:<18} {p.kind:<11} {_u(p.thickness_mm, du.THIN, '8.4f')}  "
                         f"{cu.k:6.0f} {cu.k:6.0f}  {cu.name}")
        else:
            m, assumed = ply_material(p, settings, project.ply_materials)
            lines.append(f"{p.name:<18} {p.kind:<11} {_u(p.thickness_mm, du.THIN, '8.4f')}  "
                         f"{m.k_xy:6.2f} {m.k_z:6.2f}  {m.name}{' (assumed)' if assumed else ''}")
    return "\n".join(lines)


def cmd_parts(board: Board, project: ProjectFile) -> str:
    from fyta.parts import resolve_parts
    rows = resolve_parts(board, project.parts)
    lines = [f"Thermal resistances in {du.unit(du.TRES)}, Tj max in {du.unit(du.TEMP)}.",
             f"{'Part':<8} {'Footprint':<26} {'Side':<6} {'Power W':>8} {'thJC':>6} "
             f"{'thJB':>6} {'Tjmax':>6}  Package / sources"]
    for r in rows:
        src = ", ".join(f"{k}: {v}" for k, v in (
            ("power", r.power_from), ("package", r.package_from),
            ("theta", r.theta_jb_from), ("Tj", r.tj_max_from)) if v)
        lines.append(f"{r.designator:<8} {r.footprint[:26]:<26} {r.side[:6]:<6} "
                     f"{_fmt(r.power_w, '.3g'):>8} {_u(r.theta_jc, du.TRES):>6} "
                     f"{_u(r.theta_jb, du.TRES):>6} {_u(r.tj_max_c, du.TEMP, '.0f'):>6}  "
                     f"{r.package.name if r.package else ''}"
                     f"{'  [' + src + ']' if src else ''}"
                     f"{'' if r.fitted else '  (not fitted)'}")
        if r.power_mode == "sinks":
            for k in r.sinks:
                lines.append(f"         {'output' if k.delivers else 'rail':<6} {k.net:<12} "
                             f"{_fmt(k.voltage_v, '.4g'):>7} V x "
                             f"{_fmt(k.current_a, '.4g'):>9} A")
        for n in r.notes + r.sink_problems:
            lines.append(f"         ! {n}")
    return "\n".join(lines)


def cmd_gaps(board: Board, project: ProjectFile, as_json: bool) -> tuple[str, bool]:
    from fyta import checklist as ck
    from fyta import cli_json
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
    from fyta.parts import PartSetup, parse_quantity
    from fyta.settings import ThermalSettings
    settings = ThermalSettings.from_dict(project.thermal_settings)
    if args.air_quality or args.air_device or args.check_air:
        settings.air_model = "solved"
    elif getattr(args, "board_device", None):
        settings.air_model = "correlations"
    for key in ("air_model", "air_quality", "air_device", "board_device"):
        if (value := getattr(args, key, None)) is not None:
            setattr(settings, key, value)
    for key, value in (("ambient_c", _quantity(args.ambient, du.TEMP, "--ambient")),
                       ("orientation", args.orientation),
                       ("h_mode", args.h_mode),
                       ("air_speed_m_s", _quantity(args.air_speed, du.SPEED, "--air-speed")),
                       ("mesh_max_area_mm2", args.mesh_area),
                       ("mesh_quality", args.mesh_quality),
                       ("flow_angle_deg", args.flow_angle), ("altitude_m", args.altitude)):
        if value is not None:
            setattr(settings, key, value)
    if args.no_radiation:
        settings.radiation = False
    if args.spread is not None:
        w = parse_quantity(args.spread, "W")
        if w is None or w < 0:
            raise SystemExit(f"FYTA: --spread wants watts, e.g. 3 or 750mW, got {args.spread!r}")
        settings.spread_power_w = w
    if args.spread_over is not None:
        settings.spread_region = args.spread_over
    if args.spread_side is not None:
        settings.spread_sides = args.spread_side
    setups = {k: dict(v) for k, v in project.parts.items()}
    for spec in args.power or ():
        des, _, val = spec.partition("=")
        w = parse_quantity(val, "W")
        if not des or w is None:
            raise SystemExit(f"FYTA: --power wants DESIGNATOR=WATTS, got {spec!r}")
        s = PartSetup.from_dict(setups.get(des))
        s.power_w = w
        setups[des] = s.to_dict()
    if args.air_heating is not None:
        settings.air_heating = True
        settings.channel_top_mm = settings.channel_bottom_mm = _given(
            args.air_heating, du.LENGTH_BIG, "--air-heating")
    if args.enclosure:
        try:
            dims = [du.parse(x, du.LENGTH_BIG) for x in args.enclosure.lower().split("x")
                    if x.strip()]
            settings.box_l_mm, settings.box_w_mm, settings.box_h_mm = dims
        except ValueError:
            raise SystemExit(f"FYTA: --enclosure wants LxWxH in {du.unit(du.LENGTH_BIG)}, "
                             f"e.g. 200x150x60, got {args.enclosure!r}") from None
        settings.enclosure = True
    if args.wakes:
        settings.wakes = True
    if args.air_mixing is not None:
        settings.air_mixing_mm = _given(args.air_mixing, du.LENGTH_BIG, "--air-mixing")
    if args.surround is not None:
        settings.surround_same = False
        settings.surround_c = _given(args.surround, du.TEMP, "--surround")
    if args.ground is not None:
        settings.surround_same = False
        settings.surround_split = True
        settings.surround_bottom_c = _given(args.ground, du.TEMP, "--ground")
        if args.surround is None:
            settings.surround_c = settings.ambient_c
    if args.sun is not None:
        g = _sun_figure(args.sun, "--sun")
        settings.sun = True
        settings.sun_top_w_m2 = settings.box_sun_lid_w_m2 = g
    if args.sun_bottom is not None:
        settings.sun = True
        settings.sun_bottom_w_m2 = _sun_figure(args.sun_bottom, "--sun-bottom")
    if args.solar_absorptivity is not None:
        settings.solar_absorptivity = settings.box_absorptivity = args.solar_absorptivity
    if args.hot_object is not None:
        temp, _, views = args.hot_object.partition(":")
        top, _, bottom = views.partition(":")
        try:
            settings.hot_object_c = du.parse(temp, du.TEMP)
            settings.hot_view_top = float(top) if top else 0.2
            settings.hot_view_bottom = float(bottom) if bottom else 0.0
        except ValueError:
            raise SystemExit("FYTA: --hot-object wants TEMP:VIEW_TOP[:VIEW_BOTTOM], e.g. "
                             f"150:0.3, got {args.hot_object!r}") from None
        if not (0 <= settings.hot_view_top <= 1 and 0 <= settings.hot_view_bottom <= 1):
            raise SystemExit("FYTA: --hot-object: view factors run from 0 to 1")
        settings.hot_object = True
    for spec in args.heatsink or ():
        des, _, val = spec.partition("=")
        theta, _, tim = val.partition(":")
        try:
            hs = {"theta_sa": du.parse(theta, du.TRES)}
            if tim:
                hs["tim_r_c_w"] = du.parse(tim, du.TRES)
        except ValueError:
            raise SystemExit("FYTA: --heatsink wants DESIGNATOR=THETA_SA[:R_INTERFACE] "
                             f"({du.unit(du.TRES)}), got {spec!r}") from None
        if not des:
            raise SystemExit(f"FYTA: --heatsink wants a designator, got {spec!r}")
        s = PartSetup.from_dict(setups.get(des))
        s.heatsink = {**(s.heatsink or {}), "kind": "rated", **hs}
        setups[des] = s.to_dict()
    for spec in args.package or ():
        des, _, name = spec.partition("=")
        s = PartSetup.from_dict(setups.get(des))
        s.package = name or None
        setups[des] = s.to_dict()
    return settings, setups


def cmd_run(board: Board, project: ProjectFile, args) -> tuple[str, int]:
    from fyta import checklist as ck
    from fyta import cli_json
    from fyta.analysis import FAIL, UNCHECKED, WARN, run_analysis
    from fyta.cfd import check as air_check
    from fyta.copper import load_or_build_copper
    settings, setups = _apply_overrides(args, project)
    tighter = air_check.NEXT_LEVEL.get(settings.air_quality)
    if args.check_air and not tighter:
        print("FYTA: Fine is the tightest level. Use --check-air with Draft or Standard.",
              file=sys.stderr)
        return "", 2

    def progress(msg: str) -> None:
        print(msg, file=sys.stderr)

    copper = load_or_build_copper(board, project_cache_dir(board.path),
                                  read_cache=not args.clean, progress=progress)
    an = run_analysis(board, copper.shapes, project, settings=settings, part_setups=setups,
                      progress=progress)
    comparison = None
    if args.check_air and tighter:
        if an.air is None:
            print("FYTA: Cannot compare solved-air levels with a 3D model that uses correlations.",
                  file=sys.stderr)
            return "", 2
        # Discard the first run's numeric factor as well as starting with
        # fresh air. A different initial preconditioner can shift the wake
        # in an unsteady flow and obscure the effect of changing quality.
        from fyta.thermal.fem import release_kept
        release_kept()
        progress(f"Checking temperatures with {tighter.title()} solved air…")
        check = run_analysis(board, copper.shapes, project,
                             settings=replace(settings, air_quality=tighter),
                             part_setups=setups, progress=progress)
        if check.air is None or an.air.device != check.air.device:
            print("FYTA: The two levels could not run on the same device. "
                  "Repeat with --air-device cpu.", file=sys.stderr)
            return "", 2
        comparison = air_check.difference(an, check)
        comparison["air_warnings"] = check.air_warnings
    c = an.counts
    warnings = an.air_warnings or (comparison and comparison["air_warnings"])
    code = int(bool(args.fail_exit and args.fail_on_warn and warnings))
    for counts in [c] + ([comparison["counts"]] if comparison else []):
        if args.fail_exit and (counts[FAIL] or
                               (args.fail_on_warn and (counts[WARN] or counts[UNCHECKED]))):
            code = 1
    if args.json:
        effective = replace(project, thermal_settings=settings.to_dict(), parts=setups)
        gaps = ck.find_gaps(board, effective, an.parts)
        doc = cli_json.run_doc(board, an, gaps)
        if comparison:
            doc["air_check"] = comparison
            if comparison["counts"][FAIL]:
                doc["verdict"] = cli_json.FAIL
            elif doc["verdict"] == cli_json.PASS and (
                    comparison["air_warnings"]
                    or cli_json.verdict_of(comparison["counts"]) == cli_json.WARN):
                doc["verdict"] = cli_json.WARN
        return cli_json.dumps(doc), code
    r = an.result
    tu = du.unit(du.TEMP)
    spread = sum(an.info.spread_w.values())
    lines = [f"Hottest point {du.fmt(r.t_max_c, du.TEMP)}; {r.power_in_w:.3g} W dissipated"
             + (f" ({spread:.3g} W of it spread over the board)" if spread else "")
             + f"; ambient {du.fmt_g(r.ambient_c, du.TEMP)}.",
             f"Temperatures in {tu}, psi in {du.unit(du.TRES)}.",
             f"Parts: {c[FAIL]} over limit, {c[WARN]} over 85 % of budget, "
             f"{c[UNCHECKED]} without a junction model, {c['pass']} pass.", ""]
    if an.air is not None:
        lines.insert(0, an.air.describe())
        if comparison:
            lines.insert(1, f"{comparison['quality'].title()} check in {comparison['seconds']:.1f} s. "
                         f"{air_check.summary(comparison)} "
                         f"{comparison['counts'][FAIL]} part(s) over limit at the tighter level.")
            if span := comparison.get("air_settling"):
                from fyta.cfd.quality import settling_note
                lines.insert(2, settling_note(span))
            if (an.air_unsettled or comparison["stopped"] == "limit" or
                    not an.result.converged or not comparison["converged"]):
                lines.insert(2, "A solve did not settle. Treat the differences as provisional.")
    elif an.air_fell_back:
        lines.insert(0, "Correlations used. The 3D model overrides solved air.")
    lines.append(f"{'Part':<8} {'Power W':>8} {'Model':<9} {'T board':>8} {'T case':>7} "
                 f"{'Tj':>7} {'Tj max':>7} {'Budget':>7} {'psiJT':>6} {'psiJB':>6}  Status")
    for p in an.part_rows:
        lines.append(f"{p.designator:<8} {p.power_w:8.3g} {p.level:<9} "
                     f"{_u(p.t_board_c, du.TEMP):>8} "
                     f"{_u(p.t_case_c, du.TEMP):>7} {_u(p.t_junction_c, du.TEMP):>7} "
                     f"{_u(p.tj_max_c, du.TEMP, '.0f'):>7} "
                     f"{_fmt(None if p.budget_used is None else 100 * p.budget_used, '.0f'):>6}"
                     f"{'%' if p.budget_used is not None else ' '} "
                     f"{_u(p.psi_jt, du.TRES, '.3g'):>6} {_u(p.psi_jb, du.TRES, '.3g'):>6}  "
                     f"{p.status}")
    lines += ["", "Where each part's heat goes (W; net flows out of its footprint):",
              f"{'Part':<8} {'case':>7} {'vias':>7} {'coin':>7} {'laminate':>9} {'face':>7} "
              f"{'sideways':>9}"]
    for p in an.part_rows:
        rt = p.routes
        if rt:
            lines.append(f"{p.designator:<8} {rt['case to air']:7.3f} {rt['vias']:7.3f} "
                         f"{rt.get('coin', 0.0):7.3f} "
                         f"{rt['laminate']:9.3f} {rt['board face to air']:7.3f} "
                         f"{rt['sideways']:9.3f}")
    lines += ["", f"{'Layer':<16} {'T max':>7} {'T mean':>7}  Hotspot ({du.unit(du.LENGTH)})"]
    for la in an.layer_rows:
        lines.append(f"{la.name:<16} {_u(la.t_max_c, du.TEMP, '7.1f')} "
                     f"{_u(la.t_mean_c, du.TEMP, '7.1f')}  "
                     f"({_u(la.hotspot_xy[0], du.LENGTH)}, {_u(la.hotspot_xy[1], du.LENGTH)})")
    if an.settings.board_device == "gpu" and an.settings.air_model == "correlations":
        lines.append(an.air_result_label)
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


def cmd_scenarios(board: Board, project: ProjectFile, args) -> tuple[str, int]:
    from fyta import cli_json
    from fyta.analysis import run_analysis
    from fyta.copper import load_or_build_copper
    from fyta.scenarios import load_scenarios, run_scenario

    def progress(msg: str) -> None:
        print(msg, file=sys.stderr)

    scenarios = load_scenarios(project)
    if args.name:
        scenarios = [s for s in scenarios if s.name in args.name]
    if not scenarios:
        print("FYTA: no scenarios" + (f" named {', '.join(args.name)}" if args.name else
                                       " in the project file") + ".", file=sys.stderr)
        return "", 2
    if args.mesh_area is not None:
        project.thermal_settings = {**project.thermal_settings,
                                    "mesh_max_area_mm2": args.mesh_area}
    if args.mesh_quality is not None:
        project.thermal_settings = {**project.thermal_settings,
                                    "mesh_quality": args.mesh_quality}
    copper = load_or_build_copper(board, project_cache_dir(board.path),
                                  read_cache=not args.clean, progress=progress)
    base = run_analysis(board, copper.shapes, project, progress=progress)
    results = [run_scenario(board, copper.shapes, project, s, base=base, progress=progress)
               for s in scenarios]
    if args.json:
        doc = cli_json.header("scenarios", board)
        doc["scenarios"] = [r.to_dict() for r in results]
        return cli_json.dumps(doc), 0
    lines = []
    for r in results:
        tu, dk = du.unit(du.TEMP), du.unit(du.DTEMP)
        lines += [f"Scenario {r.scenario.name}: {r.scenario.describe()}", f"  {r.summary()}",
                  f"  {'Part':<8} {'Base ' + tu:>8} {'Scen. ' + tu:>8} {'Delta ' + dk:>8}  "
                  f"{'Status':<18} Via share"]
        for row in r.rows:
            vs = ("-" if row.via_share is None else
                  f"{_fmt(None if row.base_via_share is None else 100 * row.base_via_share, '.0f')}"
                  f" -> {100 * row.via_share:.0f} %")
            lines.append(f"  {row.designator:<8} {_u(row.base_t_c, du.TEMP, '8.1f')} "
                         f"{_u(row.t_c, du.TEMP, '8.1f')} "
                         f"{_u(row.delta_k, du.DTEMP, '+8.1f')}  "
                         f"{row.base_status + ' -> ' + row.status:<18} {vs}")
        lines.append("")
    return "\n".join(lines).rstrip(), 0


def cmd_autosetup(board: Board, project: ProjectFile, args) -> tuple[str, int]:
    from fyta import cli_json
    from fyta.autosetup import apply_suggestions, run_autosetup
    from fyta.project_file import save_beside

    folder = args.datasheets
    if folder is not None and not folder.is_dir():
        print(f"FYTA: not a folder: {folder}", file=sys.stderr)
        return "", 2
    res = run_autosetup(board, datasheet_dir=folder,
                        progress=lambda _f, m: print(m, file=sys.stderr) if args.verbose
                        else None, setups=project.parts)
    applied = False
    if args.apply:
        project.parts = apply_suggestions(project.parts, res.suggestions,
                                          overwrite=args.overwrite)
        save_beside(project, args.design)
        applied = True
    if args.json:
        doc = cli_json.header("autosetup", board)
        doc["applied"] = applied
        doc["notes"] = list(res.notes)
        doc["suggestions"] = [{
            "designator": s.designator, "part_number": s.mpn, "role": s.role,
            "datasheet": str(s.datasheet) if s.datasheet else None,
            "power_w": s.power_w, "problems": s.problems, "notes": s.notes,
            "sinks": [k.to_dict() for k in s.sinks],
            "thermal": {k: {"value": v, "source": why}
                        for k, (v, why) in s.thermal_values().items()},
            "package_column": s.column.label if s.column else None,
        } for s in res.suggestions]
        return cli_json.dumps(doc), 0
    lines = list(res.notes)
    lines.append(f"{len(res.suggestions)} part(s); {res.matched} matched to a data sheet of "
                 f"{res.datasheets}.")
    for s in res.suggestions:
        p = "?" if s.power_w is None else f"{s.power_w:.4g} W"
        th = ", ".join(f"{k} {v:g}" for k, (v, _w) in s.thermal_values().items())
        lines.append(f"{s.designator:<6} {s.mpn or '-':<18} {s.role:<20} {p:>10}  {th}")
        for k in s.sinks:
            kp = k.power_w
            lines.append(f"    {'output' if k.delivers else 'rail':<6} {k.net:<12} "
                         f"{_fmt(k.voltage_v, '.4g'):>7} V x {_fmt(k.current_a, '.4g'):>9} A"
                         f" = {_fmt(None if kp is None else (-kp if k.delivers else kp), '.4g')}"
                         f" W  ({k.note})")
        for n in s.notes:
            lines.append(f"    note: {n}")
    lines.append("Applied to the project file." if applied else
                 "Nothing changed: add --apply to write these to the project file.")
    return "\n".join(lines), 0


def cmd_import_gerber(args) -> int:
    from fyta.importers.gerber import create_gerber_design
    missing = [f for f in args.files if not f.exists()]
    if missing:
        print(f"FYTA: not found: {', '.join(map(str, missing))}", file=sys.stderr)
        return 2
    try:
        out = create_gerber_design(list(args.files), args.output)
    except (OSError, ValueError) as e:
        print(f"FYTA: {e}", file=sys.stderr)
        return 2
    print(f"Wrote {out}. Open it like any design (FYTA run {out.name}).")
    return 0


def cmd_new_sandbox(args) -> int:
    from fyta.importers import sandbox as sb
    presets = sb.presets()
    if args.list_presets:
        for name, p in presets.items():
            print(f"{name:<10} {len(p.layers)} layers, {p.thickness_mm:.2f} mm: {p.description}")
        return 0
    if args.output is None:
        print("FYTA: new-sandbox needs -o / --output (the board to write, .fyta)",
              file=sys.stderr)
        return 2
    if args.preset not in presets:
        print(f"FYTA: no stackup {args.preset!r}; choose from {', '.join(presets)}",
              file=sys.stderr)
        return 2
    du.set_units(args.units, du.CELSIUS)
    try:
        dims = [du.parse(v, du.LENGTH_BIG) for v in args.size.lower().split("x") if v.strip()]
        if len(dims) != 2:
            raise ValueError
        w, h = dims
    except ValueError:
        print(f"FYTA: --size wants WIDTHxHEIGHT in {du.unit(du.LENGTH_BIG)}, e.g. 100x80, "
              f"got {args.size!r}", file=sys.stderr)
        return 2
    try:
        out = sb.create_sandbox_design(args.output, preset=args.preset, width_mm=w,
                                       height_mm=h)
    except (OSError, ValueError) as e:
        print(f"FYTA: {e}", file=sys.stderr)
        return 2
    board = sb.read_sandbox(out)
    print(f"Wrote {out}: {board.describe()}. Place parts on it in the viewer "
          f"(FYTA gui {out.name}) or from a pick-and-place file (import-placement).")
    return 0


def cmd_import_placement(board: Board, project: ProjectFile, args) -> int:
    from fyta.importers.bom import read_bom
    from fyta.importers.placement import read_placement
    from fyta.importers.placement_parts import merge_placed, placed_from_placement
    from fyta.project_file import save_beside
    from fyta.thermal.build import board_outline
    try:
        read = read_placement(args.placement)
        bom = read_bom(args.bom) if args.bom else None
        outline = board_outline(board)
    except (OSError, ValueError) as e:
        print(f"FYTA: {e}", file=sys.stderr)
        return 2
    res = placed_from_placement(board, outline, read, bom, origin=args.placement.name)
    project.placed_parts = merge_placed(project.placed_parts, res.parts)
    project.placement_file = str(args.placement.resolve())
    project.bom_file = str(args.bom.resolve()) if args.bom else None
    save_beside(project, args.design)
    for note in res.notes:
        print(_shown(f"  {note}"))
    print(f"Placed {len(res.parts)} part(s) ({res.frame})"
          + (f"; {len(res.in_design)} already in the design" if res.in_design else "")
          + ". Saved in the project file.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from fyta import __version__
    p = argparse.ArgumentParser(prog="FYTA", description=(
        "FYTA - FEM Ψ-parameter Thermal Analyser: PCB thermal analysis."))
    p.add_argument("--version", action="version", version=f"FYTA {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="Log progress")
    sub = p.add_subparsers(dest="command", required=True)

    def design_cmd(name: str, helptext: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("design", type=Path, help=_DESIGN_HELP)
        sp.add_argument("--allow-share", action="append", metavar="//SERVER/SHARE",
                        help="A server's share that the design and its setup may name files on")
        sp.add_argument("--variant", default=None,
                        help="Assembly variant ('' for the base design)")
        sp.add_argument("--clean", action="store_true",
                        help="Ignore the extract and copper caches")
        sp.add_argument("--units", choices=du.DISTANCES, default=du.METRIC,
                        help="Lengths and air in text output and bare option values: metric "
                             "(mm, m/s, m^3/h, Pa) or imperial (mil, in, LFM, CFM, inH2O). "
                             "JSON stays SI. Default metric")
        sp.add_argument("--temp", choices=du.TEMPERATURES, default=du.CELSIUS,
                        help="Temperatures in text output and bare option values: C, F or "
                             "K. JSON stays SI. Default C")
        return sp

    def air_options(sp):
        sp.add_argument("--air-model", choices=AIR_MODELS,
                        help="Use correlations or solve the air round the board")
        sp.add_argument("--air-quality", choices=tuple(AIR_QUALITIES),
                        help="Select solved air. Draft trades accuracy for speed. "
                             "Fine uses smaller air cells and tighter convergence tests")
        sp.add_argument("--air-device", choices=("auto", "cpu", "gpu"),
                        help="Select solved air and request a device (CPU if GPU unavailable)")
        sp.add_argument("--board-device", choices=("cpu", "gpu"),
                        help="Select correlations. Use CPU (default) or request GPU for "
                             "eligible larger boards. The CPU handles other cases")

    design_cmd("summary", "Layers, stackup, parts and outline")
    design_cmd("stackup", "Plies with their thermal materials")
    design_cmd("parts", "Each part's power and package model, with sources")
    sp = design_cmd("gaps", "What the design still needs (the Checklist)")
    sp.add_argument("--json", action="store_true", help="JSON on stdout")
    sp.add_argument("--fail-exit", action="store_true",
                    help="Exit with status 1 when a high-priority item is open")
    sp = design_cmd("run", "Solve the board: temperatures and margins")
    air_options(sp)
    sp.add_argument("--check-air", action="store_true",
                    help="Solve again one level tighter (Draft to Standard or Standard to Fine) "
                         "and report changes. --fail-exit checks both levels")
    sp.add_argument("--json", action="store_true", help="JSON on stdout")
    sp.add_argument("--fail-exit", action="store_true",
                    help="Exit with status 1 when a part is over its limit")
    sp.add_argument("--fail-on-warn", action="store_true",
                    help="With --fail-exit, also fail for Draft, solved-air warnings, "
                         "parts over 85 %% of budget or missing junction models")
    sp.add_argument("--ambient", help="Ambient air, in the --temp units or with its own "
                    "(25, 77F, 300K)")
    sp.add_argument("--orientation", choices=("horizontal", "vertical"))
    sp.add_argument("--h-mode", choices=("natural", "forced", "fixed"))
    sp.add_argument("--air-speed", help="Air speed for --h-mode forced, m/s (LFM with "
                    "--units imperial), or with its unit (2m/s, 400lfm)")
    sp.add_argument("--no-radiation", action="store_true", help="Leave radiation out")
    sp.add_argument("--flow-angle", type=float,
                    help="Forced air's direction, degrees from the board's +x axis")
    sp.add_argument("--air-heating", metavar="HEIGHT",
                    help="Forced air warms along the board, in a channel this high (mm; in "
                         "with --units imperial; or with its unit, 10mm, 0.4in)")
    sp.add_argument("--surround", help="Radiation surroundings, in the --temp units or with "
                    "its own")
    sp.add_argument("--ground", help="The bottom face's own surroundings (the ground "
                    "outdoors), in the --temp units or with its own; --surround is then the "
                    "top's (the sky)")
    sp.add_argument("--sun", help="Sun on the top face (on the box's lid with --enclosure), "
                    f"W/m^2, or 'peak' for {mt.SUN_PEAK_W_M2:g} (MIL-STD-810 Method 505)")
    sp.add_argument("--sun-bottom", help="Sun on the bottom face (reflected from the ground), "
                    "W/m^2")
    sp.add_argument("--solar-absorptivity", type=float,
                    help="Solar absorptivity of the board's faces (and the box's walls)")
    sp.add_argument("--hot-object", metavar="TEMP:VIEW_TOP[:VIEW_BOTTOM]",
                    help="A hot object in view at TEMP filling these shares (0-1) of each "
                         "face's view, e.g. 150:0.3")
    sp.add_argument("--altitude", type=float, help="Altitude, m")
    sp.add_argument("--enclosure", metavar="LxWxH",
                    help="The board in a closed box this size (mm; in with --units "
                         "imperial), e.g. 200x150x60 or 8inx6inx2.4in")
    sp.add_argument("--wakes", action="store_true",
                    help="Forced air: wakes behind tall parts change the coefficient")
    sp.add_argument("--air-mixing", metavar="LENGTH",
                    help="Warming air mixes sideways (a diffusion length, mm; in with "
                         "--units imperial)")
    sp.add_argument("--heatsink", action="append", metavar="DES=THETA[:R]",
                    help="A rated heatsink on a part: θSA and optionally the interface, "
                         "C/W (F/W with --temp F) (repeatable)")
    sp.add_argument("--mesh-area", type=float, help="Largest mesh triangle, mm^2")
    sp.add_argument("--mesh-quality", choices=MESH_QUALITIES,
                    help="How fine the mesh is: draft for a quick run, fine to check "
                         "that the answer holds")
    sp.add_argument("--power", action="append", metavar="DES=W",
                    help="A part's power for this run, e.g. U1=0.8 or U1=800mW (repeatable)")
    sp.add_argument("--package", action="append", metavar="DES=NAME",
                    help="A part's library package for this run (repeatable)")
    sp.add_argument("--spread", metavar="W",
                    help="Spread power for this run: the low-power parts' heat as one "
                         "figure, spread over the board, e.g. 3 or 750mW (0: none)")
    sp.add_argument("--spread-over", choices=SPREAD_REGIONS,
                    help="Where the spread power goes: evenly over the board, or over the "
                         "bodies of the parts with no power")
    sp.add_argument("--spread-side", choices=SPREAD_SIDES,
                    help="Which side takes the spread power: by the area of the parts with "
                         "no power on each, half each, top or bottom")
    sp = design_cmd("scenarios", "Solve the scenarios saved in the project file and "
                    "compare each with the design as it is")
    air_options(sp)
    sp.add_argument("--name", action="append", help="Only this scenario (repeatable)")
    sp.add_argument("--json", action="store_true", help="JSON on stdout")
    sp.add_argument("--mesh-area", type=float, help="Largest mesh triangle, mm^2")
    sp.add_argument("--mesh-quality", choices=MESH_QUALITIES,
                    help="How fine the mesh is: draft for a quick run, fine to check "
                         "that the answer holds")
    sp = design_cmd("autosetup", "Find each part's supply rails and thermal values from the "
                    "design and a data-sheet folder")
    sp.add_argument("--datasheets", type=Path, help="Folder of PDF data sheets")
    sp.add_argument("--apply", action="store_true",
                    help="Write the suggestions to the project file")
    sp.add_argument("--overwrite", action="store_true",
                    help="With --apply: also replace values entered by hand")
    sp.add_argument("--json", action="store_true", help="JSON on stdout")
    sp = design_cmd("report", "Write the design report")
    air_options(sp)
    sp.add_argument("-o", "--output", type=Path,
                    help="Report file (.html or .pdf), or a folder to put it in under its "
                         "standard name. Default: <board>_FYTA_Rev<revision>_<date> in the "
                         "project's report folder (Reports beside the design), never over "
                         "an older report")
    sp.add_argument("--format", choices=("html", "pdf", "both"),
                    help="HTML, PDF or both under one name. Default: the output file's "
                         "type, else the project's choice (html)")
    sp.add_argument("--author", help="Prepared by (default: the project's)")
    sp.add_argument("--revision", help="The design's revision, shown in the header and the "
                    "file name (default: the project's)")
    sp.add_argument("--no-figures", action="store_true",
                    help="Leave the temperature maps out")
    sp.add_argument("--json", action="store_true", help="Also write a .json beside it")
    sp.add_argument("--scenarios", action="store_true",
                    help="Also solve the saved scenarios and include them")
    sp.add_argument("--fail-exit", action="store_true",
                    help="Exit with status 1 when a part is over its limit")
    sp = sub.add_parser("import-gerber", help="Make a design (.fyta) from Gerber and drill "
                        "files, with their X2/X3 attributes and job file when present")
    sp.add_argument("files", type=Path, nargs="+", help="Gerber, drill and .gbrjob files")
    sp.add_argument("-o", "--output", type=Path, required=True, help="The design to write "
                    "(.fyta)")
    sp = sub.add_parser("new-sandbox", help="Make a sandbox board (.fyta): a rectangle with a "
                        "standard stackup, to place parts on before there is a layout")
    sp.add_argument("-o", "--output", type=Path, help="The board to write (.fyta)")
    sp.add_argument("--size", default="100x80", metavar="WxH",
                    help="Width x height (mm; in with --units imperial; or with units, "
                         "4inx3in). Default 100x80")
    sp.add_argument("--preset", default="4-layer",
                    help="The stackup (--list-presets names them). Default 4-layer")
    sp.add_argument("--list-presets", action="store_true", help="List the stackups and stop")
    sp.add_argument("--units", choices=du.DISTANCES, default=du.METRIC,
                    help="Bare --size numbers in mm (metric) or inches (imperial)")
    sp = design_cmd("import-placement", "Add a pick-and-place file's parts (and its BOM's "
                    "values and part numbers) as placed parts")
    sp.add_argument("placement", type=Path, help="Pick-and-place file")
    sp.add_argument("--bom", type=Path, help="Its BOM")
    sp = sub.add_parser("gui", help="Open the board viewer")
    sp.add_argument("design", type=Path, nargs="?", default=None, help=_DESIGN_HELP)
    return p


def report_output(design: Path, settings, output: Path | None, fmt: str | None
                  ) -> tuple[Path, str]:
    """``(file, format)`` of ``FYTA report``: *output* as given when it names
    a file; the report's standard name in *output* when that is a folder, or
    in the project's report folder when there is none (a name not yet
    taken). The format is *fmt*, else the file's type, else the project's."""
    from fyta.report import files as rf
    is_file = output is not None and output.suffix.lower() in (".html", ".htm", ".pdf")
    if fmt is None:
        fmt = settings.fmt if not is_file else \
            "pdf" if output.suffix.lower() == ".pdf" else "html"
    if is_file:
        return output, fmt
    exts = rf.format_exts(fmt)
    if output is None:
        return rf.default_report_path(design, settings.revision, fmt, settings.folder), fmt
    name = rf.report_file_name(Path(design).stem, settings.revision, exts[0])
    return rf.unused_path(output / name, exts), fmt


def cmd_report(board, project, args) -> tuple[str, int]:
    from fyta.report import ReportSettings, build_report, write_report
    settings = ReportSettings.from_dict(project.report_settings)
    if args.author is not None:
        settings.author = args.author
    if args.revision is not None:
        settings.revision = args.revision
    if args.no_figures:
        settings.figures = False
    path, fmt = report_output(args.design, settings, args.output, args.format)
    report = build_report(board, project, settings=settings,
                          progress=lambda m: print(m, file=sys.stderr),
                          with_scenarios=args.scenarios)
    written = write_report(report, path, fmt, json_sidecar=args.json or settings.json)
    sev, head, _why = report.verdict()
    out = f"{sev}: {head}\n" + "\n".join(f"wrote {p}" for p in written)
    return out, 1 if (args.fail_exit and sev == "FAIL") else 0


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None and len(sys.argv) == 1:
        # No arguments (double-click, or Run in the IDE): the launcher, as FYPA.
        logging.basicConfig(level=logging.WARNING,
                            format="%(levelname)s %(name)s: %(message)s")
        from fyta import log_buffer
        log_buffer.install()
        from fyta.viewer.app import main as gui_main
        return gui_main(None)
    # First, because the help text has a letter that Windows' own encoding lacks.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    from fyta import log_buffer
    log_buffer.install()
    if args.command == "gui":
        from fyta.viewer.app import main as gui_main
        return gui_main(args.design)
    if args.command == "import-gerber":
        return cmd_import_gerber(args)
    if args.command == "new-sandbox":
        return cmd_new_sandbox(args)
    if not args.design.exists():
        print(f"FYTA: design not found: {args.design}", file=sys.stderr)
        return 2
    du.set_units(args.units, args.temp)
    for share in args.allow_share or ():
        allow_share(share.replace("\\", "/").rstrip("/"))
    try:
        project = load_beside(args.design)
    except OtherComputerError as e:
        print(f"FYTA: {e}\nTo use it as it is, add --allow-share {e.share}", file=sys.stderr)
        return 2
    if args.command in ("run", "scenarios", "report"):
        if args.air_quality or args.air_device or getattr(args, "check_air", False):
            if args.air_model == "correlations":
                print("FYTA: --air-quality, --air-device and --check-air require solved air.",
                      file=sys.stderr)
                return 2
            args.air_model = "solved"
        if args.board_device:
            if args.air_model == "solved":
                print("FYTA: --board-device selects correlations. Use --air-device for solved air.",
                      file=sys.stderr)
                return 2
            args.air_model = "correlations"
        if args.command != "run":
            keys = ("air_model", "air_quality", "air_device", "board_device")
            overrides = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
            project = replace(project, thermal_settings={**project.thermal_settings, **overrides})
    variant = args.variant if args.variant is not None else project.variant
    board = load_board(args.design, read_cache=not args.clean, variant=variant)
    board.set_stackup_overrides(project.stackup_overrides)
    if args.command == "import-placement":
        return cmd_import_placement(board, project, args)
    from fyta.placed import placed_parts, with_placed_parts
    board = with_placed_parts(board, placed_parts(project.placed_parts))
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
    elif args.command == "scenarios":
        out, code = cmd_scenarios(board, project, args)
        if code == 2:
            return 2
    elif args.command == "autosetup":
        out, code = cmd_autosetup(board, project, args)
        if code == 2:
            return 2
    elif args.command == "report":
        out, code = cmd_report(board, project, args)
    else:  # pragma: no cover - argparse rejects it
        return 2
    print(_shown(out))
    return code
