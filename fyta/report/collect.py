"""Gather a :class:`~fyta.report.model.Report` from a board and its project:
the same compute core as the GUI and the CLI (:mod:`fyta.analysis`), so the
report's numbers are theirs."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from fyta import analysis as an
from fyta import display_units as du
from fyta.cfd.quality import AIR_QUALITIES, DRAFT_WARNING, MISSING_BOARD
from fyta.report.model import (
    FAIL,
    INFO,
    WARN,
    Figure,
    Finding,
    PlyRow,
    Report,
    ReportSettings,
)
from fyta.safe_paths import without_folders

_ACCURACY = [
    "Board model (FEM): on the closed-form cases in docs/validation.md (slab, fin, "
    "annular fin, convection and radiation from a plate, spreading from a small source "
    "in a thin plate) the discretisation error is under 0.2 %; it agrees with FYPA's grid "
    "solver to 0.04 % on a shared case. Spreading through a thick laminate is "
    "represented by one sheet per copper layer (5 % on an exact case with one sheet, "
    "under 1 % from four). Its real accuracy is set by its inputs - the air model "
    "(below) and the laminate's conductivity.",
    "On a JEDEC JESD51-7 test board in still air, FYTA's θJA came within 0 to -19 % of "
    "the data sheets for leaded packages and -4 to +25 % for exposed-pad packages with "
    "vias; for DPAK / D2PAK it depends on the board under the tab (docs/validation.md).",
    "Junction temperatures (FEM + 2R): JEDEC's two-resistor package model is typically "
    "within 10-30 % of a detailed package model on the junction rise (ROHM, 'Two-resistor "
    "model for thermal simulation'); it depends on the board the data-sheet values were "
    "measured on.",
    "Parts without θJC and θJB are reported at the board temperature under them; their "
    "junction is hotter by an amount FYTA does not know.",
]


#: What the run's air model is good for (docs/validation-report.md), after
#: the board model's paragraph.
_AIR_ACCURACY = {
    "correlations": (
        "Air model: correlations - textbook fits for isolated plates and parts at each "
        "face's mean temperature. Against measured boards (docs/validation-report.md): one "
        "PQFP on a test board within -0.9 to +6.2 K in still air and at 1 - 4 m/s; fifteen "
        "powered parts on one board 5.7 K out on average (worst +13.3 K): the correlations "
        "miss the pattern across a crowded board, which solved air follows."),
    "solved": (
        "Air model: solved air (CFD) - the air round the board solved on a grid and "
        "exchanged with the board model. The air solver meets its benchmarks (heated cavity, "
        "heated cube, flat and vertical plates, laminar channel) within 0.7 %; against "
        "measurements (docs/validation-report.md): a heated cube in a channel -3 % "
        "(laminar), one PQFP on a test board -3.9 to -6.5 K (6 - 15 % of the rise), fifteen "
        "powered parts on one board 2.6 - 4.5 K out on average (worst +7.8 K), a vented "
        "eight-board module -3 to -18 % of the rise. In moving air the answer depends on "
        "the grid's smallest cells (the Checklist says when they are too coarse)."),
}
_LVEL_ACCURACY = (
    "LVEL turbulence reads heat transfer about 24 % high over parts on a measured cube; it "
    "suits long ducts and channels, laminar suits air over parts and boards.")
_FELL_BACK_ACCURACY = (
    "Solved air was set, but with the 3D model around the board the run solved the air "
    "with the correlations.")


def _accuracy(a: an.Analysis) -> list[str]:
    """The accuracy section: the board model, the run's air model, then the
    package and part paragraphs."""
    out = [_ACCURACY[0], _AIR_ACCURACY[a.air_model]]
    if a.air_model == "solved" and a.settings.air_turbulence == "lvel":
        out.append(_LVEL_ACCURACY)
    if a.air_fell_back:
        out.append(_FELL_BACK_ACCURACY)
    if a.air_quality == "draft":
        out.append(DRAFT_WARNING)
    if span := getattr(a.air, "settling", None):
        from fyta.cfd.quality import settling_note
        out.append("The mean temperatures settled. " + settling_note(span))
    out.extend(_ACCURACY[1:])
    if a.sink_rows:
        out.append(_SINK_ACCURACY)
    return out


_SINK_ACCURACY = (
    "Heatsinks: a rated sink is as good as its rating (one temperature rise, one source "
    "size). A sink computed from its shape came within 8 % of a manufacturer's ratings for "
    "a ducted plate-fin sink 100 - 200 mm long, 10 - 50 % conservative for a 300 mm one, "
    "and within 6 % in still air (docs/validation.md); an open sink in moving air is "
    "taken at the approach speed (10 - 30 % conservative against those ratings). Pin-fin "
    "sinks are not validated.")


def _findings(a: an.Analysis, gaps) -> list[Finding]:
    out: list[Finding] = []
    for r in a.part_rows:
        if r.status == an.FAIL:
            out.append(Finding(FAIL, f"{r.designator}: junction "
                               f"{du.fmt(r.t_junction_c, du.TEMP)}, over its "
                               f"{du.fmt(r.tj_max_c, du.TEMP, '.0f')} limit",
                               f"{r.power_w:.3g} W; budget used {100 * (r.budget_used or 0):.0f}"
                               " %. Spread the heat (copper, vias, a heatsink) or lower the "
                               "power."))
        elif r.status == an.WARN:
            out.append(Finding(WARN, f"{r.designator}: {100 * (r.budget_used or 0):.0f} % of its "
                               "thermal budget used",
                               f"Junction {du.fmt(r.t_junction_c, du.TEMP)} against "
                               f"{du.fmt(r.tj_max_c, du.TEMP, '.0f')}."))
    unchecked = [r.designator for r in a.part_rows if r.status == an.UNCHECKED]
    if unchecked:
        out.append(Finding(WARN, f"{len(unchecked)} hot part(s) without a junction model",
                           ", ".join(unchecked[:12]) + (" …" if len(unchecked) > 12 else "")
                           + ": only the board under them is known."))
    if not a.result.converged:
        out.append(Finding(WARN, "The convection / radiation iteration did not converge",
                           "The temperatures are approximate."))
    if a.air_unresolved:
        out.append(Finding(WARN, "The air grid missed the board", MISSING_BOARD))
    if a.air_unsettled:
        out.append(Finding(WARN, "The air reached its iteration limit",
                           "The board temperatures had not settled. Allow more air iterations "
                           "and check the temperatures again."))
    from fyta.checklist import HIGH, MEDIUM, open_gaps
    for g in open_gaps(gaps):
        if g.priority in (HIGH, MEDIUM):
            out.append(Finding(INFO, f"Checklist: {g.title}", g.detail))
    return out


def build_report(board, project, *, analysis: an.Analysis | None = None, shapes=None,
                 settings: ReportSettings | None = None, progress=None,
                 with_scenarios: bool = False, scenario_results=None,
                 cancelled=None) -> Report:
    """The report of *board* with *project*'s setup. Solves the board unless
    a current *analysis* is given. *scenario_results*
    (:class:`fyta.scenarios.ScenarioResult`) are included as given;
    *with_scenarios* solves the project's saved scenarios instead.
    *cancelled* is asked between the solver's steps
    (:class:`fyta.analysis.Cancelled` is raised when it says yes)."""
    from fyta import __version__
    from fyta.checklist import find_gaps
    from fyta.importers.altium.extract import STACK_PLY_COPPER
    from fyta.settings import ThermalSettings
    from fyta.thermal import materials as mt
    from fyta.thermal.build import board_outline, ply_material

    if settings is None:
        settings = ReportSettings.from_dict(getattr(project, "report_settings", None))
    need_shapes = analysis is None or (with_scenarios and scenario_results is None)
    if need_shapes and shapes is None:
        from fyta.board import project_cache_dir
        from fyta.copper import load_or_build_copper
        shapes = load_or_build_copper(board, project_cache_dir(board.path),
                                      progress=progress).shapes
    if analysis is None:
        assert shapes is not None
        analysis = an.run_analysis(board, shapes, project, progress=progress,
                                   cancelled=cancelled)
    if scenario_results is None and with_scenarios:
        from fyta.scenarios import load_scenarios, run_scenario
        scenario_results = [run_scenario(board, shapes, project, s, base=analysis,
                                         progress=progress, cancelled=cancelled)
                            for s in load_scenarios(project)]
    a = analysis
    ts: ThermalSettings = a.settings
    outline = board_outline(board)
    x0, y0, x1, y1 = outline.bounds
    gaps = find_gaps(board, project, a.parts)
    r = a.result
    cu = mt.conductors().get(ts.conductor) or mt.conductors()[mt.DEFAULT_CONDUCTOR]
    plies = []
    for p in board.stackup.plies:
        if p.kind == STACK_PLY_COPPER:
            plies.append(PlyRow(p.name, p.kind, p.thickness_mm, cu.name, cu.k, cu.k, False,
                                cu.source))
        else:
            m, assumed = ply_material(p, ts, project.ply_materials if project else {})
            plies.append(PlyRow(p.name, p.kind, p.thickness_mm, m.name, m.k_xy, m.k_z,
                                assumed, m.source))
    inputs = []
    for p in a.parts:
        if not p.dissipates:
            continue
        power_from = p.power_from
        if p.power_mode == "sinks" and p.sinks:
            # The sum it came from: "+5V 5 V x 0.15 A + +3V3 3.3 V x 0.04 A".
            power_from += ": " + " ".join(
                f"{'-' if k.delivers else '+'} {k.net} {k.voltage_v:g} V x {k.current_a:.3g} A"
                for k in p.sinks if k.voltage_v is not None and k.current_a is not None
            ).lstrip("+ ")
        inputs.append({"designator": p.designator, "footprint": p.footprint,
                       "power_w": p.power_w, "power_from": power_from,
                       "sinks": [k.to_dict() for k in p.sinks],
                       "package": p.package.name if p.package else "",
                       "package_from": p.package_from, "theta_jc": p.theta_jc,
                       "theta_jb": p.theta_jb, "theta_from": p.theta_jb_from,
                       "tj_max_c": p.tj_max_c, "tj_max_from": p.tj_max_from,
                       "library_source": p.package.source if p.package else ""})
    forced = (f"forced, {du.fmt(ts.top_speed_m_s, du.SPEED, '.3g')}"
              + (f" ({du.fmt_g(ts.air_volume_m3_h, du.FLOW)} through "
                 f"{du.fmt_dims((ts.duct_width_mm, ts.duct_height_mm))})"
                 if ts.air_input == "volume" else "")
              + ("" if ts.bottom_air_same
                 else f", bottom {du.fmt_g(ts.air_speed_bottom_m_s, du.SPEED)}")
              + f", from {ts.flow_angle_deg:g}° (+x = 0°)"
              + (", local coefficient" if ts.local_h else ""))
    if a.air_model == "solved":
        quality = AIR_QUALITIES[a.air_quality or "standard"]
        fine, coarse = quality.grid(ts.air_fine_mm, ts.air_max_mm)
        air_model = (f"{a.air_model_label}: cells {du.fmt_g(fine, du.LENGTH)} at the "
                     f"solids to {du.fmt_g(coarse, du.LENGTH_BIG)}, "
                     + ("LVEL turbulence" if ts.air_turbulence == "lvel" else "laminar")
                     + f", {quality.label}")
    else:
        air_model = a.air_result_label + (" (solved air was set; the 3D model around the "
                                         "board is solved with the correlations)"
                                         if a.air_fell_back else "")
    conditions = [
        ("Air model", air_model),
        ("Ambient", du.fmt_g(ts.ambient_c, du.TEMP)),
        ("Orientation", ts.orientation),
        ("Convection", {"natural": "natural (still air)", "forced": forced,
                        "fixed": f"fixed, h {ts.h_top:g} / {ts.h_bottom:g} W/m²K"}[ts.h_mode]),
        ("Radiation", (f"emissivity {ts.emissivity:g}, surroundings "
                       f"{du.fmt_g(ts.t_surround_c, du.TEMP)}"
                       if ts.radiation else "off")),
        ("Via plating", ts.describe_plating() if ts.include_vias
         else "vias not modelled"),
    ]
    if ts.include_vias:
        from fyta.settings import FILL_ALL, FILL_AUTO
        conditions.append(("Via fill", "as the design says" if ts.via_fill_mode == FILL_AUTO
                           else f"every via: {ts.via_fill}" if ts.via_fill_mode == FILL_ALL
                           else "none"))
        conditions.append(("Through-hole parts' holes",
                           "solder-filled (leads soldered in)" if ts.pth_solder
                           else "empty barrels"))
    top_c, bot_c = ts.face_surround_c("top"), ts.face_surround_c("bottom")
    if ts.radiation and abs(top_c - bot_c) > 1e-9:
        conditions.append(("Radiates to", f"top {du.fmt(top_c, du.TEMP)}, bottom "
                           f"{du.fmt(bot_c, du.TEMP)}"
                           + (" (with the hot object)" if ts.hot_object else "")))
    if ts.hot_object:
        conditions.append(("Hot object", f"{du.fmt_g(ts.hot_object_c, du.TEMP)}, view factor "
                           f"top {ts.hot_view_top:g}, bottom {ts.hot_view_bottom:g}"))
    if ts.sun:
        conditions.append(("Sun", f"on the box: lid {ts.box_sun_lid_w_m2:g}, side "
                           f"{ts.box_sun_side_w_m2:g} W/m², absorptivity {ts.box_absorptivity:g}"
                           if ts.enclosure else
                           f"top {ts.sun_top_w_m2:g}, bottom {ts.sun_bottom_w_m2:g} W/m², "
                           f"absorptivity {ts.solar_absorptivity:g}"))
    if ts.altitude_m:
        conditions.append(("Altitude", f"{ts.altitude_m:g} m"))
    if ts.h_mode == "forced" and ts.air_input == "fan":
        from fyta.fans import operating_point
        op = operating_point(ts.fan_curve, ts.system_dp_pa, ts.system_flow_m3_h)
        conditions.append(("Fan", "no curve given" if op is None else
                           f"{du.fmt(op.flow_m3_h, du.FLOW, '.3g')} at "
                           f"{du.fmt(op.pressure_pa, du.PRESSURE, '.3g')} (its curve against "
                           f"{du.fmt_g(ts.system_dp_pa, du.PRESSURE)} at "
                           f"{du.fmt_g(ts.system_flow_m3_h, du.FLOW)})"))
    if ts.h_mode == "forced" and ts.wakes:
        conditions.append(("Wakes", f"behind tall parts: x {ts.wake_factor:g}, then "
                           f"x {ts.wake_peak:g} at reattachment (assumed factors)"))
    if a.box is not None:
        conditions.append(("Enclosure",
                           f"{du.fmt_dims((ts.box_l_mm, ts.box_w_mm, ts.box_h_mm))}; "
                           + a.box.describe()))
    if ts.h_mode == "forced" and ts.air_heating:
        conditions.append(("Air warming", "channels "
                           f"{du.fmt_dims((ts.channel_top_mm, ts.channel_bottom_mm), sep=' / ')}"
                           "; " + " ".join(a.air_summary())))
    from fyta.contacts import load_contacts
    for c in load_contacts(ts):
        conditions.append(("Chassis contact", c.describe(ts.ambient_c)))
    from fyta.coins import PRESS_FIT, PRESS_FIT_R_K_CM2_W, PRESS_FIT_SOURCE, load_coins
    for c in load_coins(ts):
        metal = c.metal(ts)
        text = f"{c.describe()}; k {metal.k:g} W/(m K) ({metal.source})"
        if c.bond == PRESS_FIT and c.r_k_cm2_w == PRESS_FIT_R_K_CM2_W:
            text += f"; side wall assumed ({PRESS_FIT_SOURCE})"
        conditions.append(("Pedestal" if c.kind == "pedestal" else "Copper coin", text))
    ch = getattr(a, "chassis", None)
    cres = r.extras.get("chassis") if hasattr(r, "extras") else None
    if ch is not None and cres is not None:
        from pathlib import Path as _P
        conditions.append(("3D model", f"{_P(ch.setup.file).name}: {len(cres.solids)} solid(s), "
                           f"{len(cres.contacts)} contact(s)"
                           + ("; " + ch.enclosure.describe() if ch.enclosure else "")))
        for s in cres.solids.values():
            t = (du.fmt(s.t_c, du.TEMP) if s.t_voxels is None else
                 f"{du.fmt(s.t_min_c, du.TEMP)} – {du.fmt(s.t_max_c, du.TEMP)}")
            conditions.append(("Solid", f"{s.path} ({s.material}, {s.role}): {t}, "
                               f"{s.conv_w + s.rad_w:.3g} W to the air"))
        for c in cres.contacts:
            conditions.append(("Contact", f"{c.lower} – {c.upper}: {c.area_mm2:.0f} mm², "
                               f"{'touching' if c.gap_mm < 0.01 else f'{c.gap_mm:.2f} mm gap'}"
                               f", {c.r_k_cm2_w:.3g} K·cm²/W, {c.heat_w:.3g} W"))
    convection = [f"{name} face: convection {fh.h:.2f} W/m²K ({fh.correlation}"
                  f"{', outside its range' if fh.extrapolated else ''}), radiation "
                  f"{r.face_h_rad_mean.get(name, 0.0):.2f} W/m²K"
                  for name, fh in r.face_h.items()]
    figures: list[Figure] = []
    if settings.figures:
        bodies = an.part_outlines(board, a.parts, a)
        from fyta.report.figures import layer_maps
        figures = [Figure(c, png) for c, png in layer_maps(a, outline, bodies)]
    variant = board.variant.label if board.variant is not None and board.variant.label else \
        "[No Variations]"
    path = Path(board.path)
    from fyta.report.files import design_fingerprint, setup_fingerprint
    if progress is not None:
        progress("Fingerprinting the design files…")
    design_hash, design_files = design_fingerprint(path)
    return Report(
        project_name=path.stem, design_file=path.name, tool=board.kind.capitalize(),
        variant=variant, generated=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        fyta_version=__version__, settings=settings,
        board_size_mm=(x1 - x0, y1 - y0), board_area_cm2=outline.area / 100,
        board_thickness_mm=board.stackup.total_thickness_mm,
        layer_count=len(board.stackup.copper), part_count=len(board.components),
        hot_count=sum(1 for p in a.parts if p.dissipates), total_power_w=r.power_in_w,
        ambient_c=r.ambient_c, t_max_c=r.t_max_c, counts=a.counts,
        parts=[p.to_dict() for p in a.part_rows], inputs=inputs,
        layers=[la.to_dict() for la in a.layer_rows],
        routes=[(k, v, 100 * v / r.power_in_w if r.power_in_w else 0.0)
                for k, v in r.routes_w.items() if abs(v) > 1e-12],
        convection=convection,
        solver={"unknowns": r.info.get("unknowns"), "nodes": a.model.mesh.n_nodes,
                "triangles": a.model.mesh.n_tris, "layers": len(a.model.layers),
                "barrels": a.info.n_barrels, "iterations": r.iterations,
                "converged": r.converged, "method": r.method,
                "balance_error_w": r.balance_error_w, "seconds": a.elapsed_s,
                "air_quality": a.air_quality, "air_device": getattr(a.air, "device", None),
                "board_device": a.board_device,
                "air_settling": getattr(a.air, "settling", None),
                "air_board_cells": getattr(a.air, "board_cells", None),
                "air_stopped": getattr(a.air, "stopped", None)},
        conditions=conditions, stackup=plies, gaps=[g.to_dict() for g in gaps],
        findings=_findings(a, gaps),
        # Names only: a report is sent to others, and a full path tells them
        # the user's name and folders.
        assumptions=ts.assumptions() + [without_folders(x) for x in a.info.notes],
        accuracy=_accuracy(a), figures=figures,
        scenarios=[sr.to_dict() for sr in scenario_results or ()],
        heatsinks=[s.to_dict() for s in a.sink_rows],
        units=(du.current().distance, du.current().temperature),
        design_hash=design_hash, setup_hash=setup_fingerprint(project, path),
        design_files=design_files)
