"""One run of the board thermal analysis: the compute core the GUI, the CLI
and the report all share, so their numbers cannot differ.

:func:`run_analysis` resolves the parts, builds the model
(:mod:`fyta.thermal.build`), solves it and condenses the answer into rows a
person reads: each part's temperatures and margin, each layer's hottest
point, and where the heat goes.

**Margins.** A part's *budget used* is its junction rise over the rise its
limit allows, ``(Tj - T_ambient) / (Tj_max - T_ambient)``: over 100 % fails,
:data:`WARN_BUDGET` (85 %) and over warns (PLAN section 6's "3 parts over 85 %
of rating"). A part with no junction model is judged on the board under it,
which understates its junction and so is never a pass: it is "unchecked".

**Levels.** Every number says which model produced it (PLAN section 6):
``FEM`` for the board model, ``FEM + 2R`` for a junction from a two-resistor
package model, ``FEM + pad tie`` for a part with no package model whose pads
are tied by the fallback resistance (the board under its pads). The typical accuracy quoted is the package model's 10-30 %
(ROHM, "Two-resistor model for thermal simulation"); the board model's
discretisation error is under 1 % on the closed-form cases in
docs/validation.md, but its inputs (convection correlations, materials)
dominate its real accuracy and are not quantified here.
"""
from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from fyta import display_units as du
from fyta.parts import ResolvedPart, resolve_parts
from fyta.settings import ThermalSettings
from fyta.thermal import _board_cache
from fyta.thermal.build import BuildInfo, ModelEdits, board_outline, build_model
from fyta.thermal.convection import continuous_natural_h
from fyta.thermal.fem import BOARD_PATH_EP, ThermalModel, ThermalResult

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
#: No package model: the pads tied to a node of the part's own by the
#: fallback resistance (:data:`fyta.thermal.fem.PAD_TIE_K_PER_W`).
LEVEL_PAD_TIE = "FEM + pad tie"
#: Keys of a part's heat routes (:meth:`ThermalModel.part_routes`), in order.
ROUTE_KEYS = ("case to air", "heatsink", "vias", "coin", "laminate", "board face to air",
              "sideways")
ACCURACY_2R = "two-resistor package model: typically 10-30 % on the junction rise"
ACCURACY_BOARD = ("board temperature under the part; its junction is hotter by an "
                  "unknown amount")
ACCURACY_PAD_TIE = ("board temperature under its pads, which are tied together by a default "
                    "fallback resistance as it has no package model; its junction is hotter "
                    "by an unknown amount")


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
    #: The board at the package's edge (deg C), where JESD51-8 puts the
    #: thermocouple: the lead's pad at the middle of its longest side
    #: (``board_edge_on`` "pad") or the board there ("board").
    t_board_edge_c: float | None = None
    board_edge_on: str = ""
    #: The characterisation parameters as mounted here (C/W, JESD51-2A):
    #: (Tj - T case) / power and (Tj - T board edge) / power. With them a
    #: measured case or board temperature gives the junction: Tj = T + psi x P.
    psi_jt: float | None = None
    psi_jb: float | None = None
    #: The package's data-sheet values (C/W; a JEDEC board in still air),
    #: for comparison, when its package is in the library with them.
    psi_jt_sheet: float | None = None
    psi_jb_sheet: float | None = None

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
            "accuracy", "sources", "routes", "t_sink_c", "t_board_edge_c", "board_edge_on",
            "psi_jt", "psi_jb", "psi_jt_sheet", "psi_jb_sheet")}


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
    #: Each part's 3D body as resolved (:mod:`fyta.bodies`).
    bodies: dict[str, Any] = field(default_factory=dict)
    sink_rows: list[SinkRow] = field(default_factory=list)
    #: The box the board is in (:class:`fyta.enclosure.BoxResult`), or None.
    box: Any = None
    #: How long each stage of the run took: ``(stage, seconds)``.
    stage_times: list[tuple[str, float]] = field(default_factory=list)
    #: The 3D model around the board (:class:`fyta.chassis.run.ChassisRun`),
    #: or None.
    chassis: Any = None
    #: The solved air (:class:`fyta.cfd.coupling.AirSolution`), or None
    #: with the correlations.
    air: Any = None

    @property
    def air_model(self) -> str:
        """The air model this run used (:data:`fyta.settings.AIR_MODELS`):
        "solved" only when the air was solved. Solved air set with a 3D model
        around the board runs on the correlations (:attr:`air_fell_back`)."""
        return "solved" if self.air is not None else "correlations"

    @property
    def air_fell_back(self) -> bool:
        """Solved air was set but this run used the correlations."""
        return self.settings.air_model == "solved" and self.air is None

    @property
    def air_model_label(self) -> str:
        from fyta.settings import AIR_MODEL_LABELS
        return AIR_MODEL_LABELS[self.air_model]

    @property
    def air_quality(self) -> str | None:
        """The level that actually ran. Correlations have no CFD preset."""
        if self.air is None:
            return None
        return getattr(self.air, "quality", self.settings.air_quality)

    @property
    def board_device(self) -> str:
        """Where the final board equations were solved, including a fallback."""
        return "gpu" if self.result.method == "gpu-pcg" else "cpu"

    @property
    def air_result_label(self) -> str:
        from fyta.cfd.quality import AIR_QUALITIES
        quality = self.air_quality
        if quality is None:
            if self.settings.board_device == "gpu" and not self.air_fell_back:
                if self.board_device == "gpu":
                    return f"{self.air_model_label} · board on GPU"
                return f"{self.air_model_label} · board on CPU (GPU requested)"
            return self.air_model_label
        return f"{self.air_model_label} · {AIR_QUALITIES[quality].label}"

    @property
    def air_unsettled(self) -> bool:
        return getattr(self.air, "stopped", None) == "limit"

    @property
    def air_unresolved(self) -> bool:
        return getattr(self.air, "board_cells", None) == 0

    @property
    def air_warnings(self) -> list[str]:
        """Warnings that belong to the computed result, even after a settings edit."""
        from fyta.cfd.quality import DRAFT_WARNING, MISSING_BOARD

        warnings = []
        if self.air_quality == "draft":
            warnings.append(DRAFT_WARNING)
        if self.air_unresolved:
            warnings.append(MISSING_BOARD)
        if self.air_unsettled:
            warnings.append("The air reached its iteration limit before the board settled.")
        if self.air is not None and not self.result.converged:
            warnings.append("The board iteration did not converge. Temperatures are approximate.")
        return warnings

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
                t_hi = float(t.max())
                out.append(f"Air over the {name} face leaves at up to {du.fmt(t_hi, du.TEMP)} "
                           f"({du.number(t_hi - self.result.ambient_c, du.DTEMP, '+.1f')} "
                           f"{du.unit(du.DTEMP)}).")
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
        tiles = [(du.fmt(r.t_max_c, du.TEMP), "hottest point", "")]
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
        from fyta.cfd.quality import DRAFT_TARGET_PERCENT

        r = self.result
        return {
            "ambient_c": self.room_c,
            "board_air_c": r.ambient_c,
            "enclosure": (None if self.box is None else
                          {"t_air_c": self.box.t_air_c, "t_wall_in_c": self.box.t_wall_in_c,
                           "t_wall_out_c": self.box.t_wall_out_c,
                           "walls_w": self.box.walls_w, "vents_w": self.box.vents_w,
                           "sun_w": self.box.sun_w}),
            "air_model": self.air_model,
            "air_quality": self.air_quality,
            "air_device": getattr(self.air, "device", None),
            "board_device": self.board_device,
            "air_reduced_accuracy": self.air_quality == "draft",
            "air_draft_target_percent": DRAFT_TARGET_PERCENT if self.air_quality == "draft" else None,
            "air_stopped": getattr(self.air, "stopped", None),
            "air_settling": getattr(self.air, "settling", None),
            "air_board_cells": getattr(self.air, "board_cells", None),
            "air_warnings": self.air_warnings,
            "t_max_c": r.t_max_c,
            "power_w": r.power_in_w,
            "spread_power_w": dict(self.info.spread_w),
            "copper_heat_w": getattr(self.info, "copper_heat_w", 0.0),
            "sun_absorbed_w": r.sun_w,
            "surroundings_c": dict(r.surround_faces_c),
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
            "chassis": self._chassis_dict(),
            "assumptions": self.settings.assumptions(),
        }

    def _chassis_dict(self) -> dict | None:
        ch = self.chassis
        cres = self.result.extras.get("chassis")
        if ch is None or cres is None:
            return None
        enc = ch.enclosure
        return {
            "file": ch.setup.file,
            "solids": [{"path": s.path, "role": s.role, "material": s.material,
                        "t_c": s.t_c, "t_min_c": s.t_min_c, "t_max_c": s.t_max_c,
                        "power_w": s.power_w, "convection_w": s.conv_w,
                        "radiation_w": s.rad_w} for s in cres.solids.values()],
            "contacts": [{"lower": c.lower, "upper": c.upper, "area_mm2": c.area_mm2,
                          "gap_mm": c.gap_mm, "r_k_cm2_w": c.r_k_cm2_w,
                          "heat_w": c.heat_w} for c in cres.contacts],
            "enclosure": (None if enc is None else
                          {"t_air_c": enc.t_air_c, "t_wall_in_c": enc.t_wall_in_c,
                           "vent_w": enc.vent_w, "radiation_to_walls_w":
                           enc.radiation_to_walls_w, "solves": enc.evaluations,
                           "converged": enc.converged}),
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
            psi: dict[str, Any] = {"t_board_edge_c": pr.t_board_edge_c,
                   "board_edge_on": pt.ref_on if pt is not None else "",
                   "psi_jt": pr.psi_jt,
                   "psi_jb": pr.psi_jb,
                   "psi_jt_sheet": rp.package.psi_jt if rp.package else None,
                   "psi_jb_sheet": rp.package.psi_jb if rp.package else None}
        else:
            used, status, tj = None, UNCHECKED, None
            level, acc = ((LEVEL_PAD_TIE, ACCURACY_PAD_TIE) if pt is not None and pt.tied
                          else (LEVEL_BOARD, ACCURACY_BOARD))
            psi: dict[str, Any] = {}
        rows.append(PartRow(
            **psi, t_sink_c=pr.t_sink_c,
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
                  *, every: bool = False, cache: dict | None = None,
                  ) -> dict[str, tuple[int, Any, str]]:
    """The body outline of each part with a power, of each placed part, and
    with *every* (editor mode) of every part, for pictures: designator ->
    ``(mounting layer index, polygon, status)`` (status ``unchecked``
    before a run, :data:`NO_POWER` for a part without a power).

    *cache* (a dict the caller keeps): a part whose place, turn, side and
    body size are unchanged keeps its polygon from the last call, the same
    object, so the board view's hatch for it is not drawn again (a placed
    part being dragged: only it changes). Emptied when the design's pads or
    copper change (another design, or the copper read again)."""
    from fyta.placed import is_placed
    from fyta.thermal.build import _mount_index, pads_by_component, part_shapes
    status = {r.designator: r.status for r in analysis.part_rows} if analysis else {}
    x = board.extract
    comps = x.pcb_components
    comp_index = {c.designator: i for i, c in enumerate(comps)}
    layers = board.stackup.copper
    out: dict[str, tuple[int, Any, str]] = {}
    if cache is not None and (cache.get("pads") is not x.pads
                              or cache.get("copper") is not board.copper_shapes):
        cache.clear()
        cache.update(pads=x.pads, copper=board.copper_shapes, bodies={})
    known: dict = cache["bodies"] if cache is not None else {}
    pads_of = None
    for p in parts:
        ci = comp_index.get(p.designator)
        if ci is None or not layers:
            continue
        comp = comps[ci]
        placed = is_placed(comp.parameters)
        if not (p.dissipates or every or placed):
            continue
        li = _mount_index(p.side, len(layers))
        lid = layers[li].layer_id
        # What the polygon is made from: a placed part's rectangle too.
        outline = tuple((q.x, q.y) for b in x.component_bodies
                        if b.component_index == ci for q in b.outline) if placed else ()
        key = (lid, p.body_mm, comp.center.x, comp.center.y, comp.rotation_deg, placed, outline)
        hit = known.get(p.designator)
        if hit is not None and hit[0] == key:
            body = hit[1]
        else:
            if pads_of is None:
                pads_of = pads_by_component(board)
            try:
                _pads, body, _ep = part_shapes(board, ci, lid, p.body_mm, pads_of)
            except Exception:  # noqa: BLE001 - a picture, not a result
                log.exception("Part outline of %s", p.designator)
                continue
            known[p.designator] = (key, body)
        out[p.designator] = (li, body, status.get(p.designator, UNCHECKED)
                             if p.dissipates else NO_POWER)
    if cache is not None:
        for des in [d for d in known if d not in out]:
            del known[des]
    return out


def _board_start(previous: Analysis | None, model: ThermalModel,
                 settings: ThermalSettings) -> np.ndarray | None:
    """A starting temperature rise after changing the room or a power.
    Require the same retained conduction matrix and unknown numbering.
    A forced repeat with no edits still starts as the first run did."""
    if (previous is None or not previous.result.converged or previous.air is not None
            or not 0 < previous.result.power_in_w < np.inf or previous.result.sun_w
            or settings.air_model != "correlations" or settings.enclosure or settings.chassis
            or not settings.surround_same or settings.hot_object
            or replace(previous.settings, ambient_c=settings.ambient_c) != settings):
        return None
    old = previous.model
    rise = getattr(old, "last_rise", None)
    if (model.mesh is not old.mesh or old._k is None or rise is None
            or rise.shape != (model.n_unknowns,)):
        return None
    for m in (model, old):
        if (m.fixed or m.extras or m.contacts or m.sinks or m.node_heat_w is not None
                or m.top.stream is not None or m.bottom.stream is not None):
            return None
    if settings.h_mode == "natural" and not all(
            continuous_natural_h(f.kind, settings.ambient_c, f.length_m, f.p_ratio)
            for f in (model.top, model.bottom)):
        return None

    def rows(m):
        return (m.inner_sheets,
                [(p.designator, p.layer, p.two_resistor, p.tied) for p in m.parts],
                [(b.designator, b.layer) for b in m.bodies])

    if rows(model) != rows(old):
        return None
    changed = settings.ambient_c != previous.settings.ambient_c
    for a, b in zip(model.parts, old.parts, strict=True):
        # A load moving between parts can leave a hot spot in quite
        # the wrong place. Limit the change at each part individually.
        if not 0 < 0.5 * b.power_w <= a.power_w <= 2 * b.power_w:
            return None
        if a.power_w != b.power_w:
            changed = True
    if not changed or model.conduction_matrix() is not old._k:
        return None

    def estimate(m, ambient):
        top, bottom = m.face_areas()
        faces = (("top", m.top, 0, top), ("bottom", m.bottom, m.n_layers - 1, bottom))
        return m._start_rise(sum(p.power_w for p in m.parts), ambient, ambient, faces)

    # Scale the old field by the change in the same uniform-board
    # estimate used for a first solve. Only the initial iterate changes.
    before = estimate(old, previous.settings.ambient_c)
    after = estimate(model, settings.ambient_c)
    if not (before > 0 and after > 0 and np.isfinite(rise).all()):
        return None
    return rise * (after / before)


def project_copper_heat(project) -> tuple[Any, list[str]]:
    """The copper heating *project* takes from FYPA
    (:class:`fyta.importers.fyheat.CopperHeat`), None when it has none or it
    is off, and the notes on why one named was not used."""
    entry = getattr(project, "copper_heat", None) or {}
    if not entry.get("file") or not entry.get("on", True):
        return None, []
    from fyta.importers.fyheat import HeatFileError
    from fyta.thermal import copper_heat as ch
    name = Path(entry["file"]).name
    try:
        return ch.load(entry["file"]), []
    except FileNotFoundError:
        return None, [f"Copper heating left out: {name} is missing. Import the FYPA "
                      "results again."]
    except (OSError, HeatFileError) as e:
        return None, [f"Copper heating left out: {e}"]


def stage_count(settings: ThermalSettings) -> int:
    """How many stages :func:`run_analysis` declares for *settings*."""
    return 6 if settings.part_bodies else 5


def run_analysis(board, shapes: Mapping, project=None, *,
                 settings: ThermalSettings | None = None,
                 part_setups: Mapping | None = None,
                 ply_materials: Mapping[str, str] | None = None,
                 edits: ModelEdits | None = None,
                 power_scale: float = 1.0,
                 progress: Callable[[str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None,
                 detail: Callable[[str], None] | None = None,
                 stages: Callable[[int], None] | None = None,
                 air_start=None, board_start: Analysis | None = None) -> Analysis:
    """Build and solve the board model for *board* with *project*'s setup
    (or explicit *settings* / *part_setups* / *ply_materials*, which win).
    *edits* and *power_scale* (every part's power and the spread power
    multiplied) are a scenario's (:mod:`fyta.scenarios`).

    *progress* hears each stage; *detail* the lines under one (the model's
    size, each solver iteration); *stages* the number of stages, once, at
    the start (FYPA's progress dialog protocol). *cancelled* is polled
    between stages and between solver iterations. The GPU may finish
    up to eight air steps before reporting a cancellation.

    *air_start*: with solved air, the last run's air
    (:class:`fyta.cfd.coupling.AirSolution`) to start from: a rerun after a
    change settles in far fewer iterations. *board_start* can give a
    correlations rerun its previous board solution as a first guess."""
    t0 = time.perf_counter()
    timer = StageTimer(progress)
    progress = timer.stage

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
        stages(stage_count(settings))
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
        if settings.spread_power_w > 0:
            settings = replace(settings, spread_power_w=settings.spread_power_w * power_scale)
    copper, copper_notes = project_copper_heat(project)
    # I²R at the same resistance: the copper's heat goes as the current squared.
    copper_scale = power_scale * power_scale
    check()
    card = None
    if settings.air_model == "solved":
        from fyta.cfd import warmup
        warmup.start(settings)
    elif (settings.board_device == "gpu" and settings.air_model == "correlations"
          and not settings.enclosure and not settings.chassis):
        from fyta.cfd import warmup
        card = warmup.prepare_board()
    # Solved air takes or releases a kept hierarchy itself
    # (fyta.cfd.coupling.solve_coupled).
    coupled = settings.air_model == "solved" and not settings.chassis
    if not coupled and (card is None or board_start is None):
        _board_cache.release()
    with _copper_ahead(board, shapes, settings):
        bodies: dict[str, Any] = {}
        body_notes: list[str] = []
        if settings.part_bodies:
            from fyta.bodies import part_bodies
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
        design_dir = (Path(project.design_path).parent if project is not None
                      and project.design_path else Path(board.path).parent)
        chassis_box = False
        if settings.chassis:
            from fyta.chassis.run import setup_of
            cs = setup_of(settings, design_dir)
            chassis_box = cs is not None and cs.enclosure
        if settings.enclosure and not chassis_box:
            from fyta.enclosure import box_air
            power = sum(float(p.power_w or 0.0) for p in parts if p.dissipates) \
                + settings.spread_power_w \
                + (copper.total_w * copper_scale if copper is not None else 0.0)
            vent = settings.box_vent_m3_h
            if settings.h_mode == "forced" and settings.flow_m3_h is not None:
                vent += settings.flow_m3_h       # a fan's flow goes through the box
            box = box_air(settings, power, vent)
            # Inside, the board sees only the walls: the sky, the ground, the
            # hot object and the sun act on the box (enclosure stays on, so the
            # board's own sun is off).
            solve_settings = replace(settings, ambient_c=box.t_air_c, surround_same=False,
                                     surround_c=box.t_wall_in_c, surround_split=False,
                                     hot_object=False)
            if detail is not None:
                detail(box.describe())
        model, info = build_model(board, shapes, parts, solve_settings, ply_materials,
                                  progress=progress, edits=edits, bodies=bodies,
                                  detail=detail,
                                  chassis_c=box.t_wall_in_c if box is not None else None,
                                  check=check, solve_next=not settings.chassis,
                                  copper_heat=copper, copper_scale=copper_scale)
    info.notes.extend(copper_notes)
    if box is not None:
        info.notes.append(box.describe())
    info.notes.extend(body_notes)
    chassis_run = None
    if settings.chassis:
        from fyta.chassis.run import prepare
        if progress is not None:
            progress("Placing the 3D model's solids…")
        chassis_run = prepare(settings, board, model, bodies, design_dir, detail=detail)
        if chassis_run is not None:
            info.notes.extend(chassis_run.notes)
            if settings.enclosure and chassis_box:
                info.notes.append("The 3D model is the enclosure: the plain box is not used.")
    check()
    solved_air = settings.air_model == "solved" and chassis_run is None
    if progress is not None and not solved_air:
        # (solved air's own stage takes this one's place: the stage count
        # stays as declared, so the bar does not run out early)
        progress("Solving: convection and radiation iterate…")
    tol = settings.tolerance_k

    def on_step(k: int, change: float) -> None:
        if detail is not None:
            detail(f"iteration {k}, largest change {change:.3g} K (stops below {tol:g} K)")
        check()

    air = None
    solver = None
    try:
        if solved_air:
            # Solved air: the air round the board solved and exchanged with the
            # board model (fyta.cfd.coupling); in a box, its walls at the
            # correlations' inner-wall temperature for now.
            from fyta.cfd.coupling import solve_coupled
            if progress is not None:
                progress("Solving the air round the board…")
            outline = board_outline(board)
            result, air = solve_coupled(
                model, settings, board, outline, bodies, ambient_c=solve_settings.ambient_c,
                sinks=getattr(info, "sink_places", None) or {},
                sink_models={p.designator: p.heatsink for p in parts if p.heatsink is not None},
                t_surround_c=solve_settings.t_surround_c,
                wall_c=box.t_wall_in_c if box is not None else None, tol_k=tol,
                start=air_start,
                on_step=lambda k, ch: detail(f"exchange {k} with the air, largest change "
                                             f"{ch:.3g} K") if detail is not None else None,
                detail=detail, check=check if cancelled is not None else None)
            info.notes.append(air.describe())
        elif chassis_run is not None and chassis_run.solids is not None:
            from fyta.chassis.run import solve as solve_with_chassis
            result = solve_with_chassis(chassis_run, model, settings, solve_settings, board,
                                        tol_k=tol, on_step=on_step, detail=detail)
            if chassis_run.enclosure is not None:
                info.notes.append(chassis_run.enclosure.describe())
            cres = result.extras.get("chassis")
            if cres is not None:
                info.notes.extend(n for n in cres.notes if n not in info.notes)
        else:
            seed = _board_start(board_start, model, solve_settings)
            balance = (seed is None and solve_settings.air_model == "correlations"
                       and solve_settings.h_mode == "natural" and solve_settings.surround_same
                       and not solve_settings.hot_object and not solve_settings.enclosure
                       and not solve_settings.chassis and not solve_settings.sun
                       and solve_settings.mesh_quality == "standard"
                       and model.can_balance_guess(solve_settings.ambient_c, tol))
            options = {}
            if card is not None:
                from fyta.cfd import warmup
                previous = board_start.model if seed is not None and board_start is not None else None
                solver = warmup.correlation_solver(model, card, previous)
                if solver is not None:
                    options["board_gpu"] = solver
            result = model.solve(solve_settings.ambient_c, tol_k=tol, on_step=on_step,
                                 t_surround_c=solve_settings.t_surround_c, start=seed,
                                 balance_guess=balance, **options)
            if (seed is not None or balance or solver is not None) and not result.converged:
                check()
                result = model.solve(solve_settings.ambient_c, tol_k=tol, on_step=on_step,
                                     t_surround_c=solve_settings.t_surround_c)
            if settings.air_model == "correlations" and settings.board_device == "gpu":
                if result.method == "gpu-pcg":
                    message = "Board equations solved on the graphics card."
                else:
                    message = ("Graphics card requested. FYTA used the processor for the board "
                               "because the card or this model could not use the GPU solver.")
                if detail is not None:
                    detail(message)
        check()
        progress("Collecting the results…")
        if not result.converged:
            log.warning("The convection / radiation iteration did not converge in %d steps.",
                        result.iterations)
        out = Analysis(settings=settings, parts=parts, model=model, info=info, result=result,
                       part_rows=_part_rows(parts, result, model, settings.ambient_c),
                       layer_rows=_layer_rows(model, result),
                       elapsed_s=time.perf_counter() - t0, bodies=bodies,
                       sink_rows=_sink_rows(parts, result), box=box, chassis=chassis_run,
                       air=air)
        timer.finish(f"{result.info['unknowns']} unknowns, {model.mesh.n_tris} triangles "
                     f"({model.mesh.info.get('mode', '')} mesh), {result.iterations} iterations")
        out.stage_times = timer.times
        if (solver is not None and result.converged and result.method == "gpu-pcg"
                and _board_cache.keep(model, solver)):
            solver = None
        return out
    finally:
        if solver is not None:
            solver.disable()


@contextlib.contextmanager
def _copper_ahead(board, shapes, settings):
    """A large board's copper unioned and cleaned in worker processes while
    the part bodies are read (:func:`fyta.thermal.build.prefetch_copper`;
    the build takes it, the same values it would make itself). Whatever the
    build did not take is stopped on the way out (a run stopped early)."""
    from fyta.thermal.build import drop_prefetch, prefetch_copper
    prefetch_copper(board, shapes, settings)
    try:
        yield
    finally:
        drop_prefetch()


class StageTimer:
    """Times the stages of a run: each new stage (a *progress* message)
    ends the one before, whose time goes to the log; :meth:`finish` logs
    them all in one line. Wraps *say*, which still hears every stage."""

    def __init__(self, say: Callable[[str], None] | None) -> None:
        self.say = say
        self.times: list[tuple[str, float]] = []
        self._name: str | None = None
        self._t0 = self._t = time.perf_counter()

    def _close(self) -> None:
        now = time.perf_counter()
        if self._name is not None:
            dt = now - self._t
            self.times.append((self._name, dt))
            log.info("%s done in %.1f s", self._name.rstrip("…. "), dt)
        self._t = now

    def stage(self, msg: str) -> None:
        self._close()
        self._name = msg
        if self.say is not None:
            self.say(msg)

    def finish(self, what: str = "") -> None:
        self._close()
        self._name = None
        total = time.perf_counter() - self._t0
        parts = ", ".join(f"{n.rstrip('…. ')} {dt:.1f} s" for n, dt in self.times)
        log.info("Run finished in %.1f s%s: %s", total, f" ({what})" if what else "", parts)


def _sink_rows(parts: list[ResolvedPart], result: ThermalResult) -> list[SinkRow]:
    by = {p.designator: p for p in parts}
    out = []
    for des, sr in sorted(result.sinks.items()):
        hs = by[des].heatsink if des in by else None
        out.append(SinkRow(des, hs.describe() if hs is not None else "", 
                           hs.mount if hs is not None else "", sr.attached, sr.t_c,
                           sr.t_air_c, sr.heat_w, sr.theta_sa, sr.how, dict(sr.per_part)))
    return out
