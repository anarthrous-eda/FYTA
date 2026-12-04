"""One run of the board thermal analysis: the compute core the GUI, the CLI
and the report all share, so their numbers cannot differ.

:func:`run_analysis` resolves the parts, builds the model
(:mod:`heta.thermal.build`), solves it and condenses the answer into rows a
person reads: each part's temperatures and margin, each layer's hottest
point, and where the heat goes.

**Margins.** A part's *budget used* is its junction rise over the rise its
limit allows, ``(Tj - T_ambient) / (Tj_max - T_ambient)``: over 100 % fails,
:data:`WARN_BUDGET` (85 %) and over warns (PLAN section 6's "3 parts over 85 %
of rating"). A part with no junction model is judged on the board under it,
which understates its junction and so is never a pass: it is "unchecked".

**Levels.** Every number says which model produced it (PLAN section 6):
``FEM`` for the board model, ``FEM + 2R`` for a junction from a two-resistor
package model. The typical accuracy quoted is the package model's 10-30 %
(ROHM, "Two-resistor model for thermal simulation"); the board model's
discretisation error is under 1 % on the closed-form cases in
docs/validation.md, but its inputs (convection correlations, materials)
dominate its real accuracy and are not quantified here.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from heta.parts import ResolvedPart, resolve_parts
from heta.settings import ThermalSettings
from heta.thermal.build import BuildInfo, ModelEdits, build_model
from heta.thermal.fem import BOARD_PATH_EP, ThermalModel, ThermalResult

log = logging.getLogger(__name__)

WARN_BUDGET = 0.85
PASS, WARN, FAIL, UNCHECKED = "pass", "warn", "fail", "unchecked"
#: Outline status of a part drawn without a power (a placed part, or any
#: part in editor mode): grey, not in the legend.
NO_POWER = "no-power"
LEVEL_BOARD = "FEM"
LEVEL_2R = "FEM + 2R"
#: The two-resistor model with the board path through the exposed pad.
LEVEL_2R_EP = "FEM + 2R (exposed pad)"
#: Keys of a part's heat routes (:meth:`ThermalModel.part_routes`), in order.
ROUTE_KEYS = ("case to air", "heatsink", "vias", "laminate", "board face to air", "sideways")
ACCURACY_2R = "two-resistor package model: typically 10-30 % on the junction rise"
ACCURACY_BOARD = ("board temperature under the part; its junction is hotter by an "
                  "unknown amount")


class Cancelled(Exception):
    """The user stopped the run."""


@dataclass
class PartRow:
    designator: str
    footprint: str
    side: str
    power_w: float
    level: str
    t_board_c: float
    t_case_c: float | None
    t_junction_c: float | None
    tj_max_c: float | None
    budget_used: float | None
    status: str
    to_board_w: float
    to_case_w: float
    accuracy: str
    sources: dict[str, str] = field(default_factory=dict)
    #: Where its heat goes (W), keyed by :data:`ROUTE_KEYS`.
    routes: dict[str, float] = field(default_factory=dict)
    #: Its heatsink's temperature (deg C), when it has one.
    t_sink_c: float | None = None

    @property
    def via_share(self) -> float | None:
        """The share of its power that goes down the vias in its footprint."""
        if not self.routes or self.power_w <= 0:
            return None
        return self.routes.get("vias", 0.0) / self.power_w

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "designator", "footprint", "side", "power_w", "level", "t_board_c", "t_case_c",
            "t_junction_c", "tj_max_c", "budget_used", "status", "to_board_w", "to_case_w",
            "accuracy", "sources", "routes", "t_sink_c")}


@dataclass
class LayerRow:
    name: str
    layer_id: int
    t_max_c: float
    t_mean_c: float
    hotspot_xy: tuple[float, float]

    def to_dict(self) -> dict:
        return {"name": self.name, "layer_id": self.layer_id, "t_max_c": self.t_max_c,
                "t_mean_c": self.t_mean_c, "hotspot_xy_mm": list(self.hotspot_xy)}


@dataclass
class SinkRow:
    """A heatsink's result, for the tables and the report."""
    designator: str
    description: str
    mount: str
    attached: str
    t_sink_c: float
    t_air_c: float
    heat_w: float
    theta_sa: float | None
    how: str
    #: The heat each part it sits on gave it (W).
    per_part: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Analysis:
    settings: ThermalSettings
    parts: list[ResolvedPart]
    model: ThermalModel
    info: BuildInfo
    result: ThermalResult
    part_rows: list[PartRow]
    layer_rows: list[LayerRow]
    elapsed_s: float
    #: Each part's 3D body as resolved (:mod:`heta.bodies`).
    bodies: dict[str, Any] = field(default_factory=dict)
    sink_rows: list[SinkRow] = field(default_factory=list)
    #: The box the board is in (:class:`heta.enclosure.BoxResult`), or None.
    box: Any = None

    @property
    def room_c(self) -> float:
        """The room's air: margins are judged against it (the box's air is
        the board's ambient when there is a box)."""
        return self.settings.ambient_c

    def air_summary(self) -> list[str]:
        """The warming air in words: each face's hottest air."""
        out = []
        for name, t in self.result.air_c.items():
            if len(t):
                out.append(f"Air over the {name} face leaves at up to {float(t.max()):.1f} °C "
                           f"({float(t.max()) - self.result.ambient_c:+.1f} K).")
        return out

    @property
    def counts(self) -> dict[str, int]:
        out = {PASS: 0, WARN: 0, FAIL: 0, UNCHECKED: 0}
        for r in self.part_rows:
            out[r.status] += 1
        return out

    @property
    def worst(self) -> PartRow | None:
        rated = [r for r in self.part_rows if r.budget_used is not None]
        return max(rated, key=lambda r: r.budget_used or 0.0) if rated else None

    def kpis(self) -> list[tuple[str, str, str]]:
        """``(value, label, status)`` tiles for the top of the results; status
        ``""`` for a figure that is not a verdict."""
        c = self.counts
        r = self.result
        tiles = [(f"{r.t_max_c:.1f} °C", "hottest point", "")]
        if c[FAIL]:
            tiles.append((str(c[FAIL]), "parts over their limit", FAIL))
        tiles.append((str(c[WARN]), f"parts over {WARN_BUDGET:.0%} of their budget",
                      WARN if c[WARN] else PASS))
        if c[UNCHECKED]:
            tiles.append((str(c[UNCHECKED]), "hot parts with no junction model", WARN))
        rated = c[PASS] + c[WARN] + c[FAIL]
        if rated:
            tiles.append((str(c[PASS]), "parts within budget", PASS))
        tiles.append((f"{r.power_in_w:.3g} W", "dissipated", ""))
        return tiles

    def to_dict(self) -> dict:
        r = self.result
        return {
            "ambient_c": self.room_c,
            "board_air_c": r.ambient_c,
            "enclosure": (None if self.box is None else
                          {"t_air_c": self.box.t_air_c, "t_wall_in_c": self.box.t_wall_in_c,
                           "t_wall_out_c": self.box.t_wall_out_c,
                           "walls_w": self.box.walls_w, "vents_w": self.box.vents_w}),
            "t_max_c": r.t_max_c,
            "power_w": r.power_in_w,
            "counts": self.counts,
            "parts": [p.to_dict() for p in self.part_rows],
            "layers": [la.to_dict() for la in self.layer_rows],
            "heat_routes_w": dict(r.routes_w),
            "convection": {k: {"h_w_m2k": v.h, "correlation": v.correlation,
                               "extrapolated": v.extrapolated,
                               "radiation_h_mean_w_m2k": r.face_h_rad_mean.get(k)}
                           for k, v in r.face_h.items()},
            "solver": {"iterations": r.iterations, "converged": r.converged,
                       "balance_error_w": r.balance_error_w, "method": r.method,
                       "seconds": self.elapsed_s, **r.info,
                       "mesh": self.model.mesh.info},
            "materials": dict(self.info.materials),
            "heatsinks": [s.to_dict() for s in self.sink_rows],
            "air": {k: {"t_max_c": float(v.max()), "t_mean_c": float(v.mean())}
                    for k, v in r.air_c.items() if len(v)},
            "assumptions": self.settings.assumptions(),
        }


def judge(t_junction_c: float, tj_max_c: float | None, ambient_c: float
          ) -> tuple[float | None, str]:
    """``(budget used, status)`` of a junction against its limit."""
    if tj_max_c is None:
        return None, UNCHECKED
    allowed = tj_max_c - ambient_c
    if allowed <= 0:
        return float("inf"), FAIL
    used = (t_junction_c - ambient_c) / allowed
    if used > 1.0:
        return used, FAIL
    return used, WARN if used >= WARN_BUDGET else PASS


def _part_rows(parts: list[ResolvedPart], result: ThermalResult,
               model: ThermalModel | None = None, room_c: float | None = None
               ) -> list[PartRow]:
    rows = []
    amb = result.ambient_c if room_c is None else room_c
    by_des = {p.designator: p for p in model.parts} if model is not None else {}
    for rp in parts:
        pr = result.parts.get(rp.designator)
        if pr is None:
            continue
        pt = by_des.get(rp.designator)
        routes = model.part_routes(result, pt) if model is not None and pt is not None else {}
        if rp.two_resistor:
            used, status = judge(pr.t_junction_c, rp.tj_max_c, amb)
            tj: float | None = pr.t_junction_c
            ep = pt is not None and pt.board_path == BOARD_PATH_EP
            level, acc = (LEVEL_2R_EP if ep else LEVEL_2R), ACCURACY_2R
        else:
            used, status, tj = None, UNCHECKED, None
            level, acc = LEVEL_BOARD, ACCURACY_BOARD
        rows.append(PartRow(
            t_sink_c=pr.t_sink_c,
            designator=rp.designator, footprint=rp.footprint, side=rp.side,
            power_w=float(rp.power_w or 0.0), level=level, t_board_c=pr.t_board_c,
            t_case_c=pr.t_case_c, t_junction_c=tj, tj_max_c=rp.tj_max_c,
            budget_used=used, status=status, to_board_w=pr.to_board_w,
            to_case_w=pr.to_case_w, accuracy=acc,
            sources={"power": rp.power_from, "package": rp.package_from,
                     "package_name": rp.package.name if rp.package else "",
                     "theta_jc": rp.theta_jc_from, "theta_jb": rp.theta_jb_from,
                     "tj_max": rp.tj_max_from}, routes=routes))
    order = {FAIL: 0, WARN: 1, UNCHECKED: 2, PASS: 3}
    rows.sort(key=lambda r: (order[r.status], -(r.budget_used or 0.0), -r.t_board_c))
    return rows


def _layer_rows(model: ThermalModel, result: ThermalResult) -> list[LayerRow]:
    a = model.mesh.node_area()
    out = []
    for li, lay in enumerate(model.layers):
        t = result.t_nodes[li]
        k = int(np.argmax(t))
        out.append(LayerRow(lay.name, lay.layer_id, float(t[k]),
                            float((t * a).sum() / a.sum()),
                            (float(model.mesh.xy[k, 0]), float(model.mesh.xy[k, 1]))))
    return out


def part_outlines(board, parts: list[ResolvedPart], analysis: Analysis | None = None,
                  *, every: bool = False) -> dict[str, tuple[int, Any, str]]:
    """The body outline of each part with a power, of each placed part, and
    with *every* (editor mode) of every part, for pictures: designator ->
    ``(mounting layer index, polygon, status)`` (status ``unchecked``
    before a run, :data:`NO_POWER` for a part without a power)."""
    from heta.placed import is_placed
    from heta.thermal.build import _mount_index, _part_geometry
    status = {r.designator: r.status for r in analysis.part_rows} if analysis else {}
    comps = board.extract.pcb_components
    comp_index = {c.designator: i for i, c in enumerate(comps)}
    layers = board.stackup.copper
    out: dict[str, tuple[int, Any, str]] = {}
    for p in parts:
        ci = comp_index.get(p.designator)
        if ci is None or not layers:
            continue
        if not (p.dissipates or every or is_placed(comps[ci].parameters)):
            continue
        li = _mount_index(p.side, len(layers))
        try:
            _pads, body = _part_geometry(board, ci, layers[li].layer_id, p.body_mm)
        except Exception:  # noqa: BLE001 - a picture, not a result
            log.exception("Part outline of %s", p.designator)
            continue
        out[p.designator] = (li, body, status.get(p.designator, UNCHECKED)
                             if p.dissipates else NO_POWER)
    return out


def run_analysis(board, shapes: Mapping, project=None, *,
                 settings: ThermalSettings | None = None,
                 part_setups: Mapping | None = None,
                 ply_materials: Mapping[str, str] | None = None,
                 edits: ModelEdits | None = None,
                 power_scale: float = 1.0,
                 progress: Callable[[str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None,
                 detail: Callable[[str], None] | None = None,
                 stages: Callable[[int], None] | None = None) -> Analysis:
    """Build and solve the board model for *board* with *project*'s setup
    (or explicit *settings* / *part_setups* / *ply_materials*, which win).
    *edits* and *power_scale* (every part's power multiplied) are a
    scenario's (:mod:`heta.scenarios`).

    *progress* hears each stage; *detail* the lines under one (the model's
    size, each solver iteration); *stages* the number of stages, once, at
    the start (FYPA's progress dialog protocol). *cancelled* is polled
    between stages and between solver iterations."""
    t0 = time.perf_counter()

    def check() -> None:
        if cancelled is not None and cancelled():
            raise Cancelled()

    if settings is None:
        settings = ThermalSettings.from_dict(project.thermal_settings if project else None)
    if part_setups is None:
        part_setups = project.parts if project else {}
    if ply_materials is None:
        ply_materials = project.ply_materials if project else {}
    if stages is not None:
        stages(5 if settings.part_bodies else 4)
    if progress is not None:
        progress("Reading the parts…")
    if board.copper_shapes is None and shapes:
        board.attach_copper(shapes)   # placed parts find their pads in it
    parts = resolve_parts(board, part_setups)
    if detail is not None:
        detail(f"{sum(1 for p in parts if p.dissipates)} with a power, of {len(parts)}")
    if power_scale != 1.0:
        for p in parts:
            if p.power_w is not None:
                p.power_w *= power_scale
    check()
    bodies: dict[str, Any] = {}
    body_notes: list[str] = []
    if settings.part_bodies:
        from heta.bodies import part_bodies
        if progress is not None:
            progress("Reading part bodies…")
        project_dir = (Path(project.design_path).parent
                       if project is not None and project.design_path else None)
        bodies, body_notes = part_bodies(
            board, [p for p in parts if p.fitted and not p.excluded],
            project_dir=project_dir)
    check()
    box = None
    solve_settings = settings
    if settings.enclosure:
        from dataclasses import replace

        from heta.enclosure import box_air
        power = sum(float(p.power_w or 0.0) for p in parts if p.dissipates)
        vent = settings.box_vent_m3_h
        if settings.h_mode == "forced" and settings.flow_m3_h is not None:
            vent += settings.flow_m3_h       # a fan's flow goes through the box
        box = box_air(settings, power, vent)
        solve_settings = replace(settings, ambient_c=box.t_air_c, surround_same=False,
                                 surround_c=box.t_wall_in_c)
        if detail is not None:
            detail(box.describe())
    model, info = build_model(board, shapes, parts, solve_settings, ply_materials,
                              progress=progress, edits=edits, bodies=bodies, detail=detail,
                              chassis_c=box.t_wall_in_c if box is not None else None)
    if box is not None:
        info.notes.append(box.describe())
    info.notes.extend(body_notes)
    check()
    if progress is not None:
        progress("Solving: convection and radiation iterate…")
    tol = settings.tolerance_k

    def on_step(k: int, change: float) -> None:
        if detail is not None:
            detail(f"iteration {k}, largest change {change:.3g} K (stops below {tol:g} K)")
        check()

    result = model.solve(solve_settings.ambient_c, tol_k=tol, on_step=on_step,
                         t_surround_c=solve_settings.t_surround_c)
    check()
    if progress is not None:
        progress("Collecting the results…")
    if not result.converged:
        log.warning("The convection / radiation iteration did not converge in %d steps.",
                    result.iterations)
    return Analysis(settings=settings, parts=parts, model=model, info=info, result=result,
                    part_rows=_part_rows(parts, result, model, settings.ambient_c),
                    layer_rows=_layer_rows(model, result),
                    elapsed_s=time.perf_counter() - t0, bodies=bodies,
                    sink_rows=_sink_rows(parts, result), box=box)


def _sink_rows(parts: list[ResolvedPart], result: ThermalResult) -> list[SinkRow]:
    by = {p.designator: p for p in parts}
    out = []
    for des, sr in sorted(result.sinks.items()):
        hs = by[des].heatsink if des in by else None
        out.append(SinkRow(des, hs.describe() if hs is not None else "", 
                           hs.mount if hs is not None else "", sr.attached, sr.t_c,
                           sr.t_air_c, sr.heat_w, sr.theta_sa, sr.how, dict(sr.per_part)))
    return out
