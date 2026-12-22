"""Scenarios: what-if changes to a design's thermal setup, solved and
compared with the design as it is (PLAN phase 3; FYPA and FYSA call theirs
What-If).

A :class:`Scenario` holds only what it changes:

* **conditions**: any :class:`~fyta.settings.ThermalSettings` field
  (ambient, airflow, h, radiation, emissivity, via plating ...);
* **power**: every part's power and the spread power multiplied
  (``power_scale``), per-part changes (power, package, thetas, excluded)
  over the project's own, and the spread power itself (a condition:
  ``spread_power_w``, ``spread_region``, ``spread_sides``);
* **materials and stackup**: ply materials and ply thicknesses (a copper
  ply's thickness is its copper weight);
* **copper**: copper layers made solid copper over the board;
* **thermal vias**: arrays of plated vias through the board under a part
  (:class:`ViaArray`), centred on its largest pad;
* **heatsinks**: a part's ``heatsink`` in its per-part changes adds or
  replaces one; ``{"kind": "none"}`` takes the design's away;
* **airflow and chassis contacts**: the air's direction, speed or volume,
  its warming, the surroundings, the altitude and the contacts are
  conditions like any other;
* **heat coming in**: the sun (on the board or its box), the bottom's own
  surroundings (the ground) and a hot object in view, conditions too.

:func:`run_scenario` solves the design as it is (unless given that
analysis) and with the scenario, through the same compute core
(:func:`fyta.analysis.run_analysis`), and lines the two up part by part.
Scenarios are saved in the project file (``what_ifs``).
"""
from __future__ import annotations

import dataclasses
import logging
import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fyta import analysis as an
from fyta import display_units as du
from fyta.parts import resolve_parts
from fyta.settings import ThermalSettings
from fyta.thermal.build import ModelEdits, remember_mesh

log = logging.getLogger(__name__)

#: Conditions a scenario may change, with their labels (ThermalSettings
#: field names).
CONDITION_LABELS: dict[str, str] = {
    "ambient_c": "ambient (°C)",
    "orientation": "orientation",
    "h_mode": "convection",
    "air_speed_m_s": "air speed (m/s)",
    "h_top": "h top (W/m²K)",
    "h_bottom": "h bottom (W/m²K)",
    "radiation": "radiation",
    "emissivity": "emissivity",
    "via_plating_mm": "via plating, through and component holes (mm)",
    "plating_blind_mm": "blind via plating (mm)",
    "plating_buried_mm": "buried via plating (mm)",
    "plating_micro_mm": "microvia plating (mm)",
    "include_vias": "vias modelled",
    "via_fill_mode": "vias filled",
    "via_fill": "via fill",
    "pth_solder": "through-hole parts' holes soldered",
    "dielectric": "default dielectric",
    "exposed_pad_path": "exposed-pad path",
    "flow_angle_deg": "flow direction (deg)",
    "air_input": "air given as",
    "air_volume_m3_h": "air volume (m³/h)",
    "bottom_air_same": "bottom air as top",
    "air_speed_bottom_m_s": "bottom air speed (m/s)",
    "local_h": "local coefficient",
    "air_heating": "air warms along the board",
    "channel_top_mm": "channel over top (mm)",
    "channel_bottom_mm": "channel under bottom (mm)",
    "surround_same": "surroundings at ambient",
    "surround_c": "surroundings (°C)",
    "surround_split": "bottom's own surroundings",
    "surround_bottom_c": "surroundings, bottom (°C)",
    "sun": "sun",
    "sun_top_w_m2": "sun on the top face (W/m²)",
    "sun_bottom_w_m2": "sun on the bottom face (W/m²)",
    "solar_absorptivity": "board solar absorptivity",
    "box_sun_lid_w_m2": "sun on the box's lid (W/m²)",
    "box_sun_side_w_m2": "sun on the box's side (W/m²)",
    "box_absorptivity": "box solar absorptivity",
    "hot_object": "hot object",
    "hot_object_c": "hot object (°C)",
    "hot_view_top": "hot object's view factor, top",
    "hot_view_bottom": "hot object's view factor, bottom",
    "altitude_m": "altitude (m)",
    "contacts": "chassis contacts",
    "coins": "copper coins",
    "base_layer": "metal base",
    "base_metal": "base metal",
    "air_mixing_mm": "sideways mixing (mm)",
    "wakes": "wakes behind tall parts",
    "enclosure": "in a box",
    "box_vent_m3_h": "air through the box (m³/h)",
    "fan_curve": "fan curve",
    "system_dp_pa": "system pressure drop (Pa)",
    "system_flow_m3_h": "system flow (m³/h)",
    "duct_width_mm": "duct width (mm)",
    "duct_height_mm": "duct height (mm)",
    "wake_factor": "wake factor",
    "wake_peak": "wake peak",
    "box_l_mm": "box length (mm)",
    "box_w_mm": "box width (mm)",
    "box_h_mm": "box height (mm)",
    "box_wall_mm": "box wall thickness (mm)",
    "box_wall_k": "box wall conductivity (W/m·K)",
    "box_emissivity": "box emissivity",
    "box_standoff_mm": "box standoff (mm)",
    "air_model": "air model",
    "air_quality": "air quality",
    "air_device": "air processor",
    "board_device": "board processor",
    "air_precision": "air precision",
    "air_max_iterations": "air iteration limit",
    "air_fine_mm": "fine air grid (mm)",
    "air_max_mm": "largest air cell (mm)",
    "air_turbulence": "air turbulence",
    "air_nest": "nested air grid",
    "conductor": "conductor",
    "part_bodies": "model part bodies",
    "board_edges": "heat loss from board edges",
    "laminate_sheets": "heat spreading in laminate",
    "mesh_quality": "mesh quality",
    "mesh_mode": "mesh mode",
    "mesh_max_area_mm2": "largest triangle (mm²)",
    "mesh_simplify_mm": "simplify copper (mm)",
    "spread_power_w": "spread power (W)",
    "spread_region": "spread over",
    "spread_sides": "spread side",
}
#: Conditions shown in the chosen units (fyta.display_units): their label's
#: "(unit)" gives way to the shown one.
CONDITION_KINDS: dict[str, str] = {
    "ambient_c": du.TEMP, "surround_c": du.TEMP, "surround_bottom_c": du.TEMP,
    "hot_object_c": du.TEMP, "air_speed_m_s": du.SPEED,
    "air_speed_bottom_m_s": du.SPEED, "via_plating_mm": du.THIN, "air_volume_m3_h": du.FLOW,
    "plating_blind_mm": du.THIN, "plating_buried_mm": du.THIN, "plating_micro_mm": du.THIN,
    "system_dp_pa": du.PRESSURE, "system_flow_m3_h": du.FLOW,
    "duct_width_mm": du.LENGTH_BIG, "duct_height_mm": du.LENGTH_BIG,
    "box_l_mm": du.LENGTH_BIG, "box_w_mm": du.LENGTH_BIG, "box_h_mm": du.LENGTH_BIG,
    "box_wall_mm": du.LENGTH_BIG, "box_standoff_mm": du.LENGTH_BIG,
    "air_fine_mm": du.LENGTH, "air_max_mm": du.LENGTH_BIG, "mesh_simplify_mm": du.LENGTH,
    "box_vent_m3_h": du.FLOW, "channel_top_mm": du.LENGTH_BIG,
    "channel_bottom_mm": du.LENGTH_BIG, "air_mixing_mm": du.LENGTH_BIG,
}
_PART_KINDS: dict[str, str] = {
    "theta_jc": du.TRES, "theta_jb": du.TRES, "theta_jc_bot": du.TRES, "tj_max_c": du.TEMP,
    "heat_margin_mm": du.LENGTH, "body_height_mm": du.LENGTH, "standoff_mm": du.LENGTH,
}


@dataclass
class ViaArray:
    """``rows`` x ``cols`` plated vias at ``pitch_mm`` with ``drill_mm``
    holes, through the whole board, centred on part ``designator``'s largest
    pad (its exposed pad or tab, if it has one). ``fill``: what fills them (a
    :func:`fyta.thermal.materials.via_fills` name), "" for empty barrels
    (filled as the conditions say when those fill every via)."""
    designator: str
    rows: int = 3
    cols: int = 3
    pitch_mm: float = 1.0
    drill_mm: float = 0.3
    fill: str = ""

    @property
    def count(self) -> int:
        return max(self.rows, 0) * max(self.cols, 0)

    def describe(self) -> str:
        return (f"{self.count} vias under {self.designator} ({self.rows}x{self.cols}, "
                f"{du.fmt_g(self.pitch_mm, du.LENGTH)} pitch, "
                f"{du.fmt_g(self.drill_mm, du.LENGTH)} drill"
                + (f", filled with {self.fill}" if self.fill else "") + ")")

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if not self.fill:
            del d["fill"]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ViaArray:
        return cls(designator=str(d.get("designator", "")), rows=int(d.get("rows", 3)),
                   cols=int(d.get("cols", 3)), pitch_mm=float(d.get("pitch_mm", 1.0)),
                   drill_mm=float(d.get("drill_mm", 0.3)), fill=_known_fill(d.get("fill")))


def _known_fill(name: Any) -> str:
    from fyta.thermal import materials as mt
    return str(name) if name and str(name) in mt.via_fills() else ""


@dataclass
class Scenario:
    name: str = "Scenario"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    conditions: dict[str, Any] = field(default_factory=dict)
    power_scale: float = 1.0
    #: Designator -> PartSetup fields that override the project's.
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Ply name -> material name.
    ply_materials: dict[str, str] = field(default_factory=dict)
    #: Ply name -> {"thickness_mm": value}.
    stackup: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Copper layer names made solid copper.
    filled_layers: list[str] = field(default_factory=list)
    via_arrays: list[ViaArray] = field(default_factory=list)
    #: Copper coins the scenario adds (:class:`fyta.coins.Coin` dicts), on
    #: top of the design's own.
    coins: list[dict[str, Any]] = field(default_factory=list)

    # --- persistence ------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "conditions": dict(self.conditions),
                "power_scale": self.power_scale,
                "parts": {k: dict(v) for k, v in self.parts.items()},
                "ply_materials": dict(self.ply_materials),
                "stackup": {k: dict(v) for k, v in self.stackup.items()},
                "filled_layers": list(self.filled_layers),
                "via_arrays": [v.to_dict() for v in self.via_arrays],
                **({"coins": [dict(c) for c in self.coins]} if self.coins else {})}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Scenario:
        s = cls(name=str(d.get("name", "Scenario")))
        if d.get("id"):
            s.id = str(d["id"])
        s.conditions = {k: v for k, v in dict(d.get("conditions") or {}).items()
                        if k in CONDITION_LABELS}
        try:
            s.power_scale = float(d.get("power_scale", 1.0))
        except (TypeError, ValueError):
            s.power_scale = 1.0
        s.parts = {str(k): dict(v) for k, v in dict(d.get("parts") or {}).items()
                   if isinstance(v, dict)}
        s.ply_materials = {str(k): str(v) for k, v in dict(d.get("ply_materials") or {}).items()}
        s.stackup = {}
        for k, v in dict(d.get("stackup") or {}).items():
            try:
                t = float(v["thickness_mm"])
            except (KeyError, TypeError, ValueError):
                continue
            if t > 0:
                s.stackup[str(k)] = {"thickness_mm": t}
        s.filled_layers = [str(x) for x in d.get("filled_layers") or ()]
        s.via_arrays = [ViaArray.from_dict(v) for v in d.get("via_arrays") or ()
                        if isinstance(v, dict)]
        from fyta.coins import Coin
        s.coins = [Coin.from_dict(c).to_dict() for c in d.get("coins") or ()
                   if isinstance(c, dict)]
        return s

    def update_conditions(self, base: ThermalSettings, edits: Mapping[str, Any]) -> None:
        """Store just the controls the user touched, leaving inherited values live."""
        for key, value in edits.items():
            if key not in CONDITION_LABELS:
                raise ValueError(f"Unsupported scenario setting {key}")
            if value == getattr(base, key):
                self.conditions.pop(key, None)
            else:
                self.conditions[key] = value

    def set_part(self, designator: str, key: str, value: Any) -> None:
        """A cleared cell goes back to the base, including a base project override."""
        if value is None:
            fields = self.parts.get(designator)
            if fields is not None:
                fields.pop(key, None)
                if not fields:
                    del self.parts[designator]
        else:
            self.parts.setdefault(designator, {})[key] = value

    # --- words ------------------------------------------------------------------

    def changes(self) -> list[str]:
        """Each change, in words."""
        out = []
        for k, v in self.conditions.items():
            label = CONDITION_LABELS.get(k, k)
            kind = CONDITION_KINDS.get(k)
            if kind is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(f"{label.split(' (')[0]} {du.fmt_g(float(v), kind)}")
            elif k == "spread_power_w" and isinstance(v, (int, float)):
                out.append(f"spread power {float(v):g} W")
            elif k == "base_layer":
                out.append(f"{label} {v or 'none'}")
            elif k == "via_fill_mode":
                from fyta.settings import FILL_MODE_LABELS
                out.append(f"{label}: {FILL_MODE_LABELS.get(v, v).lower()}")
            elif k in ("spread_region", "spread_sides"):
                from fyta.settings import SPREAD_REGION_LABELS, SPREAD_SIDE_LABELS
                names = SPREAD_REGION_LABELS if k == "spread_region" else SPREAD_SIDE_LABELS
                out.append(f"{label}: {names.get(v, v).lower()}")
            else:
                out.append(f"{label} {_fmt(v)}")
        if self.power_scale != 1.0:
            out.append(f"every part's power and the spread x{self.power_scale:g}")
        for des, d in sorted(self.parts.items()):
            bits = [_part_change(k, v) for k, v in d.items()]
            out.append(f"{des}: {', '.join(bits)}")
        for ply, mat in self.ply_materials.items():
            out.append(f"{ply}: {mat}")
        for ply, d in self.stackup.items():
            out.append(f"{ply}: {du.fmt_g(d['thickness_mm'], du.THIN)} thick")
        for name in self.filled_layers:
            out.append(f"{name} filled with copper")
        out.extend(v.describe() for v in self.via_arrays)
        if self.coins:
            from fyta.coins import Coin
            out.extend("adds " + Coin.from_dict(c).describe() for c in self.coins)
        return out

    def describe(self) -> str:
        c = self.changes()
        return "; ".join(c) if c else "no changes yet (the design as it is)"


def _part_change(key: str, value: Any) -> str:
    if key == "power_w" and isinstance(value, (float, int)):
        return f"power {value:g} W"
    if key == "sinks":
        return f"supply rails {_fmt(value)}"
    if key == "heatsink":
        from fyta.heatsinks import Heatsink
        hs = Heatsink.from_dict(value)
        return "heatsink removed" if hs is None else f"heatsink {hs.describe()}"
    kind = _PART_KINDS.get(key)
    if kind is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
        name = key.removesuffix("_mm").removesuffix("_c").replace("_", " ")
        return f"{name} {du.fmt_g(float(value), kind)}"
    return f"{key.replace('_', ' ')} {_fmt(value)}"


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, list):
        return f"{len(v)} item(s)"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


# --- applying a scenario --------------------------------------------------------------

def scenario_settings(base: Mapping[str, Any] | None, scenario: Scenario) -> ThermalSettings:
    # The project's settings read in full first, so a scenario's through-hole
    # plating is not taken as an old project's one plating for every kind.
    full = ThermalSettings.from_dict(base).to_dict()
    return ThermalSettings.from_dict({**full, **scenario.conditions})


def scenario_part_setups(base: Mapping[str, Mapping[str, Any]] | None, scenario: Scenario
                         ) -> dict[str, dict[str, Any]]:
    out = {k: dict(v) for k, v in dict(base or {}).items()}
    for des, d in scenario.parts.items():
        merged = {**out.get(des, {}), **d}
        out[des] = {k: v for k, v in merged.items() if v is not None}
    return out


def via_positions(board, array: ViaArray, side: str | None = None
                  ) -> list[tuple[float, float, float]]:
    """``(x, y, drill)`` of each via of *array*: a grid turned with the part,
    centred on its largest pad on its mounting side."""
    from fyta.geometry.altium_geometry import _pad_polygon
    from fyta.thermal.build import MULTI_LAYER_ID

    comps = board.extract.pcb_components
    ci = next((i for i, c in enumerate(comps) if c.designator == array.designator), None)
    if ci is None or array.count == 0:
        return []
    comp = comps[ci]
    side = side or comp.layer_name
    copper = board.stackup.copper
    if not copper:
        return []
    mount = copper[-1].layer_id if str(side).upper().startswith("BOT") else copper[0].layer_id
    pads = []
    for p in board.extract.pads:
        if p.component_index == ci and (p.layer_id in (mount, MULTI_LAYER_ID)
                                        or p.is_through_hole):
            g = _pad_polygon(p, mount)
            if g is not None and not g.is_empty:
                pads.append(g)
    if pads:
        c = max(pads, key=lambda g: g.area).centroid
        cx, cy = c.x, c.y
    else:
        cx, cy = comp.center.x, comp.center.y
    out = []
    for r in range(array.rows):
        for k in range(array.cols):
            dx = (k - 0.5 * (array.cols - 1)) * array.pitch_mm
            dy = (r - 0.5 * (array.rows - 1)) * array.pitch_mm
            ang = math.radians(comp.rotation_deg)
            out.append((cx + dx * math.cos(ang) - dy * math.sin(ang),
                        cy + dx * math.sin(ang) + dy * math.cos(ang), array.drill_mm))
    return out


def scenario_edits(board, scenario: Scenario) -> ModelEdits:
    names = {c.name: c.layer_id for c in board.stackup.copper}
    vias = [(*v, arr.fill) for arr in scenario.via_arrays for v in via_positions(board, arr)]
    return ModelEdits(vias=vias,
                      filled_layer_ids={names[n] for n in scenario.filled_layers if n in names},
                      coins=[dict(c) for c in scenario.coins])


def scenario_board(board, scenario: Scenario):
    """*board* with the scenario's ply thicknesses (a new Board object: the
    one on screen is not touched)."""
    if not scenario.stackup:
        return board
    merged = {k: dict(v) for k, v in board.stackup_overrides.items()}
    for ply, d in scenario.stackup.items():
        merged.setdefault(ply, {}).update(d)
    return dataclasses.replace(board, stackup_overrides=merged)


# --- comparing ------------------------------------------------------------------------

@dataclass
class PartChange:
    designator: str
    base_t_c: float          # junction (2R) or board under it
    t_c: float
    base_status: str
    status: str
    base_budget: float | None
    budget: float | None
    level: str
    base_via_share: float | None
    via_share: float | None

    @property
    def delta_k(self) -> float:
        return self.t_c - self.base_t_c

    def to_dict(self) -> dict[str, Any]:
        return {"designator": self.designator, "base_t_c": self.base_t_c, "t_c": self.t_c,
                "delta_k": self.delta_k, "base_status": self.base_status,
                "status": self.status, "base_budget_used": self.base_budget,
                "budget_used": self.budget, "level": self.level,
                "base_via_share": self.base_via_share, "via_share": self.via_share}


@dataclass
class ScenarioResult:
    scenario: Scenario
    base: an.Analysis
    analysis: an.Analysis
    rows: list[PartChange]

    @property
    def base_t_max(self) -> float:
        return self.base.result.t_max_c

    @property
    def t_max(self) -> float:
        return self.analysis.result.t_max_c

    @property
    def n_vias(self) -> int:
        return sum(v.count for v in self.scenario.via_arrays)

    def summary(self) -> str:
        d = self.t_max - self.base_t_max
        dk = du.unit(du.DTEMP)
        out = (f"Hottest point {du.number(self.base_t_max, du.TEMP)} → "
               f"{du.fmt(self.t_max, du.TEMP)} ({du.number(d, du.DTEMP, '+.1f')} {dk}).")
        if "draft" in (self.base.air_quality, self.analysis.air_quality):
            out = "Draft solved air (reduced accuracy). " + out
        if self.base.air_unsettled or self.analysis.air_unsettled:
            out = "Air iteration limit reached. " + out
        if self.base.air_unresolved or self.analysis.air_unresolved:
            out = "Air grid missed the board. Refine the grid and rerun. " + out
        worst = max(self.rows, key=lambda r: r.t_c, default=None)
        if worst is not None:
            out += (f" Hottest part {worst.designator}: {du.number(worst.base_t_c, du.TEMP)} → "
                    f"{du.fmt(worst.t_c, du.TEMP)} "
                    f"({du.number(worst.delta_k, du.DTEMP, '+.1f')} {dk}).")
        bc, sc = self.base.counts, self.analysis.counts
        if (bc[an.FAIL], bc[an.WARN]) != (sc[an.FAIL], sc[an.WARN]):
            out += (f" Over limit {bc[an.FAIL]} → {sc[an.FAIL]}; over 85 % "
                    f"{bc[an.WARN]} → {sc[an.WARN]}.")
        if self.n_vias:
            per = self.via_effect()
            if per is not None:
                out += (f" Added vias: {du.number(per, du.DTEMP, '+.2f')} {dk} per via on the "
                        "parts they sit under.")
        return out

    def via_effect(self) -> float | None:
        """Mean change (K) per added via of the parts that got vias; only
        when vias are all the scenario changes (otherwise the other changes
        mix in)."""
        sc = self.scenario
        if (sc.conditions or sc.power_scale != 1.0 or sc.parts or sc.ply_materials
                or sc.stackup or sc.filled_layers or sc.coins):
            return None
        targets = {v.designator: v.count for v in self.scenario.via_arrays if v.count}
        vals = [r.delta_k / targets[r.designator] for r in self.rows
                if r.designator in targets]
        return sum(vals) / len(vals) if vals else None

    def to_dict(self) -> dict[str, Any]:
        return {"scenario": self.scenario.to_dict(), "changes": self.scenario.changes(),
                "summary": self.summary(), "base_t_max_c": self.base_t_max,
                "t_max_c": self.t_max, "base_counts": self.base.counts,
                "base_air_quality": self.base.air_quality, "air_quality": self.analysis.air_quality,
                "air_warnings": self.analysis.air_warnings, "base_air_warnings": self.base.air_warnings,
                "counts": self.analysis.counts,
                "via_effect_k_per_via": self.via_effect(),
                "parts": [r.to_dict() for r in self.rows],
                "assumptions": self.analysis.settings.assumptions()}


def compare(scenario: Scenario, base: an.Analysis, analysis: an.Analysis
            ) -> ScenarioResult:
    before = {r.designator: r for r in base.part_rows}
    rows = []
    for r in analysis.part_rows:
        b = before.get(r.designator)
        t = r.t_junction_c if r.t_junction_c is not None else r.t_board_c
        if b is None:
            bt, bs, bb, bv = math.nan, "-", None, None
        else:
            bt = b.t_junction_c if b.t_junction_c is not None else b.t_board_c
            bs, bb, bv = b.status, b.budget_used, b.via_share
        rows.append(PartChange(r.designator, bt, t, bs, r.status, bb, r.budget_used,
                               r.level, bv, r.via_share))
    rows.sort(key=lambda x: x.t_c, reverse=True)
    return ScenarioResult(scenario, base, analysis, rows)


def _scenario_start(board, project, scenario: Scenario, base: an.Analysis) -> an.Analysis | None:
    """Only offer a current base for a simple change of room or power.
    The solver still checks the mesh, retained matrix, loads and boundaries."""
    if (project is None or base.air is not None or not base.result.converged
            or base.model._k is None or base.settings.air_model != "correlations"
            or base.settings.mesh_quality != "standard" or base.settings.tolerance_k != 1e-3
            or (not scenario.conditions and not scenario.parts and scenario.power_scale == 1.0)
            or scenario.stackup or scenario.ply_materials or scenario.filled_layers
            or scenario.via_arrays or scenario.coins
            or scenario.conditions.keys() - {"ambient_c"}
            or any(d.keys() - {"power_w"} for d in scenario.parts.values())
            or base.settings != ThermalSettings.from_dict(project.thermal_settings)
            or base.parts != resolve_parts(board, project.parts)):
        return None
    return base


def run_scenario(board, shapes, project, scenario: Scenario, *,
                 base: an.Analysis | None = None,
                 progress: Callable[[str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None,
                 detail: Callable[[str], None] | None = None,
                 stages: Callable[[int], None] | None = None) -> ScenarioResult:
    """Solve *scenario* (and the design as it is, unless *base* is given).

    *progress*, *detail*, *stages* and *cancelled* are
    :func:`fyta.analysis.run_analysis`'s. *stages* hears one total for both
    solves, so a progress bar doesn't start again at the second."""
    settings = scenario_settings(project.thermal_settings if project else None, scenario)
    if stages is not None:
        # One more for each solve: the line that names it.
        total = 1 + an.stage_count(settings)
        if base is None:
            total += 1 + an.stage_count(
                ThermalSettings.from_dict(project.thermal_settings if project else None))
        stages(total)
    if base is None:
        base_progress = None
        if progress is not None:
            say = progress
            say("Solving the base design first…")

            def base_progress(msg: str) -> None:
                say(f"Base design: {msg}")
        base = an.run_analysis(board, shapes, project, progress=base_progress,
                               cancelled=cancelled, detail=detail)
    if progress is not None:
        progress(f"Solving scenario {scenario.name}…")
    sboard = scenario_board(board, scenario)
    setups = scenario_part_setups(project.parts if project else None, scenario)
    mats = {**(project.ply_materials if project else {}), **scenario.ply_materials}
    start = _scenario_start(board, project, scenario, base)
    if start is not None:
        if cancelled is not None and cancelled():
            raise an.Cancelled()
        # A preceding scenario may have meshed extra vias or copper. The
        # builder checks every input before accepting the design's mesh.
        remember_mesh(start.model.mesh)
    a = an.run_analysis(sboard, shapes, project, settings=settings, part_setups=setups,
                        ply_materials=mats, edits=scenario_edits(sboard, scenario),
                        power_scale=scenario.power_scale, progress=progress,
                        cancelled=cancelled, detail=detail, board_start=start)
    res = compare(scenario, base, a)
    log.info("Scenario %s: %s", scenario.name, res.summary())
    return res


def load_scenarios(project) -> list[Scenario]:
    return [Scenario.from_dict(d) for d in (project.what_ifs if project else ())]
