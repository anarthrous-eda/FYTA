# The Gap model, priorities and the readiness / summary helpers follow FYSA's
# fysa/readiness.py (github.com/anarthrous-eda/FYSA, commit 4999f4b); the gaps
# are FYTA's. AGPL-3.0-or-later; see NOTICE.
"""What a design still needs before its results mean much: the Checklist.

FYTA runs on a board as it is opened, filling what the design does not say
with defaults. This module lists those defaults as **gaps**: what is missing
or assumed, how much it matters, which results it affects and where to fix
it (PLAN section 6: "parts with no power, packages with no theta values,
assumed materials, unset h"). The viewer shows them on the Checklist tab,
``FYTA gaps`` prints them, and the report lists them.

Priorities: ``high`` (no result, or a meaningless one, until it is done);
``medium`` (computed, but on a default that often matters); ``low`` (a
refinement). A result is **ready** when no open high or medium gap affects
it. A gap the user accepts can be dismissed (kept in the project file).
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

from fyta.cfd.quality import DRAFT_WARNING, quality_for
from fyta.parts import FROM_GUESS, FROM_LIBRARY, ResolvedPart, resolve_parts
from fyta.settings import SPREAD_KEYS, ThermalSettings

HIGH = "high"
MEDIUM = "medium"
LOW = "low"
PRIORITIES = (HIGH, MEDIUM, LOW)

BOARD = "board"
JUNCTIONS = "junctions"
ANALYSES = (BOARD, JUNCTIONS)
ANALYSIS_LABEL = {BOARD: "Board temperatures", JUNCTIONS: "Part margins"}

TAB_PARTS = "Parts"
TAB_STACKUP = "Stackup"
TAB_CONDITIONS = "Conditions"
#: The page of the Conditions tab (which is in pages) each item is set on.
CONDITIONS_PAGES = {
    "conditions-default": "surroundings",
    "plating-assumed": "materials",
    "via-fill-assumed": "materials",
    "sun-steady": "radiation",
    "sun-light-finish": "radiation",
    "contact-no-region": "contacts",
    "coin-no-region": "coins",
    "coin-press-fit-assumed": "coins",
    "coin-hole-sizes": "coins",
    "coin-size-step": "coins",
    "coin-near-square": "coins",
    "coin-spacing": "coins",
    "coin-count": "coins",
    "pedestal-no-base": "materials",
    "pedestal-dielectric": "coins",
    "pedestal-pad-gap": "coins",
    "pedestal-copper": "coins",
    "pedestal-base": "materials",
    "pedestal-size": "coins",
    "no-fan-curve": "convection",
    "enclosure-mixed": "enclosure",
    "air-not-warming": "convection",
    "box-too-small": "enclosure",
    "box-tight": "enclosure",
    "mesh-draft": "mesh",
    "air-draft": "air",
    "air-grid-coarse": "air",
}
TAB_CHASSIS = "3D Model"


@dataclass(frozen=True)
class Gap:
    id: str
    priority: str
    title: str
    #: What is missing and what FYTA uses instead.
    detail: str
    affects: tuple[str, ...]
    #: Where to set it (a tab) and what to do there.
    tab: str
    action: str
    #: The parts or plies concerned (a few, for display).
    items: tuple[str, ...] = ()
    dismissed: bool = False

    @property
    def page(self) -> str:
        """The page of the tab to open, for a tab that has pages (Conditions)."""
        return CONDITIONS_PAGES.get(self.id, "") if self.tab == TAB_CONDITIONS else ""

    def to_dict(self) -> dict:
        return {"id": self.id, "priority": self.priority, "title": self.title,
                "detail": self.detail, "affects": list(self.affects), "tab": self.tab,
                "action": self.action, "items": list(self.items),
                "dismissed": self.dismissed}


def _few(names: Iterable[str], n: int = 8) -> tuple[str, ...]:
    names = list(dict.fromkeys(names))
    return tuple(names[:n] + ([f"and {len(names) - n} more"] if len(names) > n else []))


def find_gaps(board, project, parts: list[ResolvedPart] | None = None) -> list[Gap]:
    """The open questions of *board* with *project*'s setup."""
    settings = ThermalSettings.from_dict(project.thermal_settings if project else None)
    if parts is None:
        parts = resolve_parts(board, project.parts if project else None)
    out: list[Gap] = []
    if len(board.extract.board_outline) < 3:
        out.append(Gap("no-outline", HIGH, "The design has no board outline",
                       "FYTA meshes the board inside its outline; without one there is no "
                       "board to solve.", (BOARD, JUNCTIONS), TAB_PARTS,
                       "Define the board shape in the design and reload."))
    hot = [p for p in parts if p.dissipates]
    sandbox = getattr(board, "kind", "") == "sandbox"
    if sandbox:
        out.extend(_sandbox_gaps(board, parts, hot, settings))
    elif not hot and settings.spread_power_w <= 0 and not _copper_heat_on(project):
        out.append(Gap("no-power", HIGH, "No part has a power set",
                       "Every part dissipates nothing, so the board stays at ambient. Enter "
                       "each hot part's power on the Parts tab, or give it a FYTA_POWER "
                       "parameter in the design.", (BOARD, JUNCTIONS), TAB_PARTS,
                       "Enter the power of the parts that get warm."))
    unsunk = [f"{p.designator}: {'; '.join(p.sink_problems)}" for p in parts
              if p.fitted and not p.excluded and p.sink_problems]
    if unsunk:
        out.append(Gap("sinks-incomplete", HIGH, "Parts whose supply rails are incomplete",
                       "Their power is the sum over their supply rails, and a rail without "
                       "a voltage or a current leaves it unknown: these parts are left out "
                       "of the model until it is entered.", (BOARD, JUNCTIONS), TAB_PARTS,
                       "Enter the missing voltages and currents on the Parts tab (or run "
                       "Auto Setup with the data sheets), or switch the part to a single "
                       "power figure.", _few(unsunk)))
    no_model = [p.designator for p in hot if not p.two_resistor]
    if no_model:
        out.append(Gap("no-package-model", MEDIUM, "Hot parts without a package model",
                       "Without theta_JC and theta_JB a part's pads are tied together by a "
                       "default 1 K/W, a fallback rather than a measured value, and its heat "
                       "goes into the board through them: FYTA reports the board temperature "
                       "under its pads, not a junction temperature.", (JUNCTIONS,), TAB_PARTS,
                       "Pick the package from the library or enter theta_JC and theta_JB "
                       "from the part's data sheet.", _few(no_model)))
    guessed = [p.designator for p in hot if p.package_from == FROM_GUESS]
    if guessed:
        out.append(Gap("package-guessed", MEDIUM, "Packages guessed from footprint names",
                       "The package library holds one example part per package; its theta "
                       "values and junction limit are another part's numbers, matched by "
                       "footprint name.", (JUNCTIONS,), TAB_PARTS,
                       "Confirm the package, or enter the part's own data-sheet values.",
                       _few(guessed)))
    lib_tj = [p.designator for p in hot if p.two_resistor and p.tj_max_from in
              (FROM_LIBRARY, FROM_GUESS)]
    if lib_tj:
        out.append(Gap("tj-from-library", LOW, "Junction limits from the library's example "
                       "parts", "The margin is judged against the library example part's "
                       "maximum junction temperature, which may not be this part's.",
                       (JUNCTIONS,), TAB_PARTS, "Enter the part's own Tj max.", _few(lib_tj)))
    no_tj = [p.designator for p in hot if p.two_resistor and p.tj_max_c is None]
    if no_tj:
        out.append(Gap("no-tj-max", MEDIUM, "Parts with no junction limit",
                       "Their junction temperature is computed but cannot be judged.",
                       (JUNCTIONS,), TAB_PARTS, "Enter Tj max from the data sheet.",
                       _few(no_tj)))
    if settings.part_bodies:
        from fyta.bodies import has_3d_data
        flat = [p.designator for p in hot if not has_3d_data(board, p)]
        if flat:
            out.append(Gap("no-3d-body", LOW, "Hot parts without a 3D body",
                           "With no 3D model and no height, a part's sides are not "
                           "modelled: a two-resistor part's case loses heat from its top "
                           "only, and the board under a part is covered on an assumed "
                           "0.1 mm gap.", (BOARD, JUNCTIONS), TAB_PARTS,
                           "Give the part a STEP model or its body height on the Parts "
                           "tab, or add a 3D body to its footprint.", _few(flat)))
    out.extend(_sink_gaps(board, parts, settings))
    out.extend(_coin_gaps(board, settings))
    out.extend(_chassis_gaps(settings, project))
    notes = [f"{p.designator}: {n}" for p in parts for n in p.notes]
    if notes:
        out.append(Gap("bad-parameters", MEDIUM, "Part parameters FYTA could not read",
                       "These FYTA_* parameters or package names were ignored.",
                       (BOARD, JUNCTIONS), TAB_PARTS, "Fix them in the design or enter "
                       "the values on the Parts tab.", _few(notes)))
    from fyta.importers.altium.extract import STACK_PLY_COPPER
    chosen = project.ply_materials if project else {}
    assumed = [p.name for p in board.stackup.plies
               if p.kind != STACK_PLY_COPPER and p.name not in chosen]
    if assumed:
        out.append(Gap("materials-assumed", MEDIUM, "Laminate materials assumed",
                       f"No material is chosen for these plies; FYTA uses "
                       f"{settings.dielectric} (dielectrics) and LPI soldermask. FR-4 "
                       "conductivity varies by resin and glass (in-plane 0.4 - 1.06 "
                       "W/(m K) in published values).", (BOARD, JUNCTIONS), TAB_STACKUP,
                       "Choose each ply's laminate on the Stackup tab.", _few(assumed)))
    out.extend(_spread_gaps(settings, hot))
    out.extend(_copper_heat_gaps(board, project))
    # The spread power is entered with the parts: it does not set the conditions.
    ts = {k: v for k, v in (project.thermal_settings if project else {}).items()
          if k not in SPREAD_KEYS}
    if not ts:
        out.append(Gap("conditions-default", MEDIUM, "Operating conditions not set",
                       "FYTA assumes a horizontal board in still 25 C air with radiation "
                       "to a room at the same temperature. Orientation, airflow and "
                       "ambient move every temperature.", (BOARD, JUNCTIONS),
                       TAB_CONDITIONS, "Set ambient, orientation and airflow on the "
                       "Conditions tab (changing any setting clears this)."))
    if settings.include_vias and (board.extract.vias or any(
            p.is_through_hole for p in board.extract.pads)):
        out.append(Gap("plating-assumed", LOW, "Via plating thickness assumed",
                       f"Barrels are modelled with copper walls of "
                       f"{settings.describe_plating()}; the design does not say.",
                       (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Set the fabrication's plating on the Conditions tab."))
        from fyta.settings import FILL_AUTO
        from fyta.thermal.barrels import IPC4761_FILL_TYPES, fill_material
        unnamed = sum(1 for v in board.extract.vias
                      if int(getattr(v, "ipc4761_via_type", 0) or 0) in IPC4761_FILL_TYPES
                      and fill_material(str(getattr(v, "fill_material", "") or "")) is None)
        if unnamed and settings.via_fill_mode == FILL_AUTO:
            out.append(Gap("via-fill-assumed", LOW, "Via fill material assumed",
                           f"The design marks {unnamed} via(s) as filled without naming a "
                           f"material FYTA knows; they are taken as {settings.via_fill}. "
                           "Copper plated shut conducts about three times as well as an "
                           "empty barrel, an epoxy plug hardly better.",
                           (BOARD, JUNCTIONS), TAB_CONDITIONS,
                           "Choose the fill on the Conditions tab (Materials and vias), or "
                           "name it in the design's via fill material."))
    out.extend(_air_grid_gaps(settings, hot))
    if (settings.air_model == "solved" and settings.air_quality == "draft"
            and not solved_air_overridden(settings, project)):
        out.append(Gap("air-draft", MEDIUM, "Solved air is set to Draft",
                       DRAFT_WARNING,
                       (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Check the result with Standard or Fine under Air model."))
    if settings.mesh_quality == "draft":
        out.append(Gap("mesh-draft", LOW, "The mesh is at Draft quality",
                       "Its triangles are larger over the board and near the hot parts, so "
                       "a run is quicker and the hot parts read a little cool: up to about "
                       "1 % of their rise under Standard on the JEDEC test board.",
                       (BOARD, JUNCTIONS),
                       TAB_CONDITIONS, "Set the mesh's quality to Standard for the "
                       "figures you keep, or to Fine to check they hold."))
    dismissed = set(project.dismissed_gaps) if project else set()
    out = [replace(g, dismissed=g.id in dismissed) for g in out]
    order = {HIGH: 0, MEDIUM: 1, LOW: 2}
    out.sort(key=lambda g: (g.dismissed, order[g.priority]))
    return out


TAB_BOARD = "Board"


def _sandbox_gaps(board, parts: list[ResolvedPart], hot: list[ResolvedPart],
                  settings: ThermalSettings) -> list[Gap]:
    """A sandbox board's own items: parts to place (in place of the no-power
    item, which points at the design's parameters) and its idealised copper."""
    out: list[Gap] = []
    if not hot and settings.spread_power_w <= 0:
        if not parts:
            out.append(Gap("no-parts", HIGH, "No parts on the sandbox board",
                           "A sandbox board starts empty: with nothing on it dissipating, it "
                           "stays at ambient.", (BOARD, JUNCTIONS), TAB_BOARD,
                           "Turn on editor mode (E) and draw each part with Place Part, or "
                           "import a pick-and-place file (File menu); then enter its power."))
        else:
            out.append(Gap("no-power", HIGH, "No part has a power set",
                           "Every part dissipates nothing, so the board stays at ambient.",
                           (BOARD, JUNCTIONS), TAB_PARTS,
                           "Enter the power of the parts that get warm, on the Parts tab or "
                           "with the part selected in editor mode."))
    from fyta.importers.sandbox import PART_COPPER_SUFFIX
    x = board.extract
    names = {c.layer_id: c.name for c in board.stackup.copper}
    share = dict(x.copper_coverage)
    whole = {r.layer_id for r in x.regions if not r.is_board_cutout
             and 0 <= r.net_index < len(x.nets)
             and not x.nets[r.net_index].name.endswith(PART_COPPER_SUFFIX)
             and _covers_board(r, x.board_outline)}
    items = [f"{n} {share[lid]:.0%}" if lid in share else f"{n} bare"
             for lid, n in names.items() if lid in share or lid not in whole]
    out.append(Gap("sandbox-copper-idealised", LOW, "The sandbox board's copper is idealised",
                   "Each copper layer is solid over the board, partial (a uniform sheet at "
                   "its coverage) or bare, with rectangles for pours and for the copper under "
                   "each part: tracks, pads' own shapes, pour gaps and thermal vias are left "
                   "out. A part on a bare layer without copper under it reaches the copper "
                   "below only through the laminate, so it reads hot; a part on a solid outer "
                   "layer reads cool.", (BOARD, JUNCTIONS), TAB_BOARD,
                   "Set each layer Solid, Partial or Bare, the copper under the parts and the "
                   "pours in File > Edit Sandbox Board… (or draw pours with Place Copper); "
                   "try thermal vias under a hot part as a scenario (Scenarios tab).",
                   _few(items)))
    return out


def _covers_board(region, outline) -> bool:
    """A sandbox region spanning the board (a solid or partial layer's), not
    a pour."""
    if not outline or not region.outline:
        return False
    xs = [p.x for p in region.outline]
    ys = [p.y for p in region.outline]
    bx = [p.x for p in outline]
    by = [p.y for p in outline]
    return (max(xs) - min(xs) >= 0.999 * (max(bx) - min(bx))
            and max(ys) - min(ys) >= 0.999 * (max(by) - min(by)))


#: Solved forced air: the smallest cell should be at most this share of the
#: laminar boundary layer's thickness over the largest hot part. Against a
#: measured board in 1 - 4 m/s (docs/eveloy-board-check.md) a 2 mm grid read
#: 9 K warmer than 0.5 mm at 4 m/s; a third of the layer came within about
#: 1 K of the extrapolated answer.
AIR_CELL_LAYER_SHARE = 1.0 / 3.0
#: The air's kinematic viscosity near room temperature (m^2/s), for that
#: estimate.
NU_AIR = 1.6e-5


def air_cell_for_flow(speed_m_s: float, length_mm: float) -> float:
    """The smallest cell (mm, rounded down to 0.25 mm, at least 0.25) that
    resolves the laminar boundary layer, 5 sqrt(nu L / U), over a body
    *length_mm* long in air at *speed_m_s*."""
    if speed_m_s <= 0 or length_mm <= 0:
        return math.inf
    delta_mm = 5.0 * math.sqrt(NU_AIR * length_mm * 1e-3 / speed_m_s) * 1e3
    return max(math.floor(AIR_CELL_LAYER_SHARE * delta_mm / 0.25) * 0.25, 0.25)


def _air_grid_gaps(settings: ThermalSettings, hot: list[ResolvedPart]) -> list[Gap]:
    """Solved air in moving air on a grid too coarse for the boundary layers
    over the parts: the answer then depends on the grid."""
    if (settings.air_model != "solved" or settings.h_mode != "forced"
            or settings.air_input != "speed" or not hot):
        return []
    sizes = [max(p.body_mm) for p in hot if p.body_mm is not None]
    length = max(sizes) if sizes else 10.0
    want = air_cell_for_flow(float(settings.air_speed_m_s), length)
    fine, _ = quality_for(settings).grid(settings.air_fine_mm, settings.air_max_mm)
    if fine <= want * 1.25:
        return []
    return [Gap("air-grid-coarse", MEDIUM, "The air grid is coarse for the moving air",
                f"At {settings.air_speed_m_s:g} m/s the air's boundary layer over a "
                f"{length:g} mm part is about "
                f"{want / AIR_CELL_LAYER_SHARE:.1f} mm thick, and the grid's smallest cells "
                f"are {fine:g} mm: they cannot follow it, so the solved "
                "air carries too little heat off the parts and the answer changes with the "
                "grid (on a measured board, 9 K between 2 and 0.5 mm at 4 m/s).",
                (BOARD, JUNCTIONS), TAB_CONDITIONS,
                f"Set the smallest cell to {want:g} mm on the Conditions tab (Air model) "
                "for the figures you keep; the run takes longer.")]


#: The spread power is more than this share of the board's power: it is
#: worth entering the biggest of the parts it stands for one by one.
SPREAD_LARGE_SHARE = 0.3


def solved_air_overridden(settings: ThermalSettings, project) -> bool:
    """Solved air is set, but a 3D model around the board will make the run
    use the correlations (the "air-solved-chassis" gap)."""
    if settings.air_model != "solved" or not settings.chassis:
        return False
    from pathlib import Path

    from fyta.chassis.setup import ChassisSetup
    design_dir = (Path(project.design_path).parent
                  if project is not None and project.design_path else None)
    s = ChassisSetup.from_dict(settings.chassis, design_dir)
    return bool(s.file and s.active and Path(s.file).is_file()
                and s.to_assembly is not None)


def _chassis_gaps(settings: ThermalSettings, project) -> list[Gap]:
    """The 3D model around the board: not readable or not placed, and parts
    one temperature flatters."""
    if not settings.chassis:
        return []
    from pathlib import Path

    from fyta.chassis.setup import ROLE_SOLID, ChassisSetup
    design_dir = (Path(project.design_path).parent
                  if project is not None and project.design_path else None)
    s = ChassisSetup.from_dict(settings.chassis, design_dir)
    if not s.file or not s.active:
        return []
    out: list[Gap] = []
    if not Path(s.file).is_file():
        return [Gap("chassis-missing", HIGH, "3D model file not found",
                    f"{s.file} is not there: the board solves without it.",
                    (BOARD, JUNCTIONS), TAB_CHASSIS, "Import the model again.")]
    if s.to_assembly is None:
        return [Gap("chassis-unplaced", HIGH, "3D model not placed",
                    "The board's place in the model is not set: it is left out.",
                    (BOARD, JUNCTIONS), TAB_CHASSIS, "Import it again and choose the board "
                    "or place it by hand.")]
    if settings.air_model == "solved":
        out.append(Gap("air-solved-chassis", MEDIUM, "Solved air is set, but the run uses "
                       "the correlations",
                       "With a 3D model around the board, FYTA solves the board and the "
                       "model's solids with the textbook correlations for the air: the air "
                       "itself is not solved, and the results are labelled Correlations.",
                       (BOARD, JUNCTIONS), TAB_CHASSIS,
                       "Accept the correlations for this model, or switch the 3D model off "
                       "on the 3D Model tab to solve the air (the box on the Conditions tab "
                       "can stand for the enclosure)."))
    try:
        from fyta.chassis.model import read_model
        from fyta.chassis.thermal import one_temperature_check
        mf = read_model(s.file)
    except Exception:  # noqa: BLE001 - the run says why
        return out
    left = s.left_out()
    flat = []
    for p in mf.parts:
        ss = s.solids.get(p.path)
        if p.path not in left and ss is not None and ss.role == ROLE_SOLID \
                and one_temperature_check(p, ss):
            flat.append(p.path)
    if flat:
        out.append(Gap("chassis-one-temperature", MEDIUM,
                       "3D model parts too big for one temperature",
                       "Heat spreads only so far through these parts' walls before the air "
                       "takes it; as one temperature they spread it everywhere, which "
                       "flatters the board.", (BOARD, JUNCTIONS), TAB_CHASSIS,
                       "Make them conducting on the 3D Model tab.", _few(flat)))
    return out


def _spread_gaps(settings: ThermalSettings, hot: list[ResolvedPart]) -> list[Gap]:
    spread = settings.spread_power_w
    if spread <= 0:
        return []
    parts_w = sum(float(p.power_w or 0.0) for p in hot)
    share = spread / (spread + parts_w)
    if share <= SPREAD_LARGE_SHARE:
        return []
    return [Gap("spread-large", LOW, "Much of the power is spread over the board",
                f"{spread:.3g} W of {spread + parts_w:.3g} W ({100 * share:.0f} %) is the "
                "spread power, put in evenly rather than where the parts are, so the "
                "hot spots it stands for do not show.", (BOARD, JUNCTIONS), TAB_PARTS,
                "Enter the power of the warmest of those parts on the Parts tab and take "
                "it off the spread.")]


def _copper_heat_on(project) -> bool:
    entry = getattr(project, "copper_heat", None) or {}
    return bool(entry.get("file")) and bool(entry.get("on", True))


def _copper_heat_gaps(board, project) -> list[Gap]:
    """Copper heating from FYPA that is missing, or from another version of
    the board."""
    if not _copper_heat_on(project):
        return []
    from pathlib import Path

    from fyta.importers.fyheat import board_document, file_sha256
    entry = project.copper_heat
    path = Path(entry["file"])
    if not path.is_file():
        return [Gap("copper-heat-missing", MEDIUM, "Copper heating file not found",
                    f"{path.name}, FYTA's copy of the copper heating from FYPA, is not "
                    "there: the board solves without it.", (BOARD, JUNCTIONS), TAB_PARTS,
                    "Import the FYPA results again (File > Import > FYPA Results…), or "
                    "remove the copper heating.")]
    want = str(entry.get("design_sha256") or "").lower()
    doc = board_document(board)
    if want and doc is not None:
        got = file_sha256(doc)
        if got is not None and got != want:
            return [Gap("copper-heat-stale", MEDIUM,
                        "Copper heating is from another version of the board",
                        f"The copper heating was exported from FYPA before {doc.name} last "
                        "changed, so its currents may no longer match the copper.",
                        (BOARD, JUNCTIONS), TAB_PARTS,
                        "Run the design again in FYPA, export its heat for FYTA and import "
                        "it (File > Import > FYPA Results…).")]
    return []


#: A solar absorptivity this low is a clean, light surface: dust, weathering
#: and age raise it (Engineering ToolBox gives galvanised steel 0.65 new,
#: 0.8 weathered), so the Checklist asks.
LOW_SOLAR_ABSORPTIVITY = 0.3


def _sun_gaps(settings: ThermalSettings) -> list[Gap]:
    """The sun held at its peak, and a kind absorptivity."""
    out: list[Gap] = []
    if not settings.sun:
        return out
    boxed = settings.enclosure
    alpha = settings.box_absorptivity if boxed else settings.solar_absorptivity
    out.append(Gap("sun-steady", LOW, "The sun is held at its peak",
                   "FYTA solves the steady state, so the sun given is taken as shining for "
                   "ever: conservative for a box or board whose mass would ride through a "
                   "peak, right for one in the sun for hours. "
                   + ("The box's walls take it as one temperature (fair for metal, "
                      "optimistic for the sunlit wall of a plastic box)."
                      if boxed else "Heatsinks, part sides and edges take none of it, and "
                      "nothing shades anything."), (BOARD, JUNCTIONS), TAB_CONDITIONS,
                   "Use the irradiance and absorptivity the product will really see."))
    if alpha < LOW_SOLAR_ABSORPTIVITY:
        out.append(Gap("sun-light-finish", LOW, "A light finish in the sun",
                       f"The {'box' if boxed else 'board'}'s solar absorptivity is "
                       f"{alpha:g}: a clean, light surface. Dust and weathering raise it, and "
                       "the temperature with it.", (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Check the answer at a higher absorptivity (a scenario) if the "
                       "product lives outdoors."))
    return out


def _sink_gaps(board, parts: list[ResolvedPart], settings: ThermalSettings) -> list[Gap]:
    """Heatsinks, chassis contacts and the air."""
    from fyta.heatsinks import KIND_RATED, MOUNT_CASE
    out: list[Gap] = []
    sunk = [p for p in parts if p.heatsink is not None and p.fitted and not p.excluded
            and not p.heatsink.problems()]
    no_case = [p.designator for p in sunk if p.heatsink.mount == MOUNT_CASE
               and not p.two_resistor]
    if no_case:
        out.append(Gap("sink-no-case", MEDIUM, "Heatsinks on parts without a package model",
                       "With no θJC, FYTA does not know how the part's heat reaches its "
                       "case, so the sink takes heat from the part's body (or, with no body, "
                       "from the board under the part): it under-credits the sink.",
                       (BOARD, JUNCTIONS), TAB_PARTS,
                       "Enter θJC and θJB (or pick the package) for these parts.",
                       _few(no_case)))
    tim = [p.designator for p in sunk if p.heatsink.tim_assumed]
    if tim:
        out.append(Gap("sink-tim-assumed", LOW, "Heatsink interfaces assumed",
                       "No interface is described, so 0.1 mm of a 1 W/(m K) material is "
                       "assumed: about 1 °C/W over 1 cm².", (JUNCTIONS,), TAB_PARTS,
                       "Enter the interface's resistance, or its thickness and "
                       "conductivity (the pad's or grease's data sheet).", _few(tim)))
    forced = settings.h_mode == "forced"
    still_rating = [p.designator for p in sunk if forced and p.heatsink.kind == KIND_RATED
                    and not p.heatsink.curve]
    if still_rating:
        out.append(Gap("sink-rating-still-air", LOW, "Rated heatsinks without a curve in "
                       "moving air", "Their single θSA is used in moving air: usually a "
                       "still-air rating, so the sink is under-credited.", (JUNCTIONS,),
                       TAB_PARTS, "Enter the data sheet's θSA against air speed.",
                       _few(still_rating)))
    moving_rating = [p.designator for p in sunk if not forced and p.heatsink.kind == KIND_RATED
                     and p.heatsink.curve and p.heatsink.theta_sa is None]
    if moving_rating:
        out.append(Gap("sink-rating-moving-air", HIGH, "Heatsinks rated only in moving air, "
                       "used in still air", "They have a curve against air speed but no "
                       "still-air θSA, so the curve's slowest point is used: the sink is "
                       "over-credited, often several times over, and the parts will run "
                       "hotter than shown.", (JUNCTIONS,), TAB_PARTS,
                       "Enter the sink's still-air θSA (its data sheet's natural-convection "
                       "figure), describe it by its fins so FYTA computes one, or set the "
                       "Conditions tab's air to forced.", _few(moving_rating)))
    computed = [p.designator for p in sunk if p.heatsink.kind != KIND_RATED]
    if computed:
        out.append(Gap("sink-computed", LOW, "Heatsinks computed from their shape",
                       "Their θSA comes from textbook correlations (docs/validation.md: "
                       "within 8 % of a manufacturer's ratings for a ducted plate-fin sink, "
                       "conservative for long sinks; pin fins not validated). A data-sheet "
                       "rating, where there is one, is the better number.", (JUNCTIONS,),
                       TAB_PARTS, "Check against the sink's data sheet, or enter its "
                       "rating instead.", _few(computed)))
    approx = [p.designator for p in sunk if p.heatsink.approximated]
    if approx:
        out.append(Gap("sink-approximated", MEDIUM, "Heatsinks modelled by an approximation",
                       "Elliptical-pin and cross-cut sinks have no correlation of their own "
                       "in FYTA yet: elliptical pins are taken as round pins of the same "
                       "perimeter, cross-cut fins as plate fins on the area the cuts leave. "
                       "Their θSA may be off either way.", (JUNCTIONS,), TAB_PARTS,
                       "Enter the sink's data-sheet rating if it has one; else treat its "
                       "temperatures as estimates.", _few(approx)))
    if settings.contacts:
        from fyta.contacts import contact_region, load_contacts
        missing = []
        for c in load_contacts(settings):
            try:
                if contact_region(board, c) is None:
                    missing.append(c.name)
            except Exception:  # noqa: BLE001 - a bad region is reported, not raised
                missing.append(c.name)
        if missing:
            out.append(Gap("contact-no-region", MEDIUM, "Chassis contacts with no region",
                           "Their rectangle is empty or their part is not on the board, so "
                           "they are left out.", (BOARD, JUNCTIONS), TAB_CONDITIONS,
                           "Give each a rectangle or a part on the Conditions tab.",
                           _few(missing)))
    lying = (list(computed) if settings.orientation == "horizontal"
             and settings.h_mode != "forced" else [])
    if lying:
        out.append(Gap("sink-orientation", LOW, "Computed heatsinks lying flat in still air",
                       "The still-air model is for fins running up a vertical base, as "
                       "data sheets rate them. On a horizontal board the fins stand up "
                       "from a flat base; published comparisons differ by geometry (from "
                       "somewhat worse to better), so FYTA does not correct it.",
                       (JUNCTIONS,), TAB_PARTS, "If you know the penalty, set the sink's "
                       "still-air factor; else treat its θSA as optimistic.", _few(lying)))
    if forced and settings.air_input == "fan" and len(settings.fan_curve) < 2:
        out.append(Gap("no-fan-curve", HIGH, "No fan curve", "The air is set to come from a "
                       "fan's curve, but the curve has fewer than two points: there is no "
                       "air flow.", (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Enter the fan's data-sheet curve (flow and pressure)."))
    if settings.enclosure:
        out.append(Gap("enclosure-mixed", LOW, "The box's air is one temperature",
                       "Inside a box the air is warmer at the top and near hot parts; FYTA "
                       "takes it as well mixed, and leaves out heat through mounts and "
                       "cables.", (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Check against a measurement of the box's inside air if it matters."))
        out.extend(_box_gaps(board, parts, settings))
    out.extend(_sun_gaps(settings))
    if forced and settings.air_heating is False and sum(1 for p in parts if p.dissipates) > 1:
        out.append(Gap("air-not-warming", LOW, "Moving air does not warm along the board",
                       "Every part sees air at the ambient temperature; in a box or a card "
                       "cage, parts downstream of hot ones see warmer air.",
                       (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Tick 'Air warms along the board' and give the channel height."))
    return out


def _coin_gaps(board, settings: ThermalSettings) -> list[Gap]:
    """The design's copper coins: those with no region, press-fit walls on
    the assumed resistance, and NCAB Group's coin design tips."""
    if not settings.coins:
        return []
    import shapely

    from fyta.coins import KIND_COIN, KIND_PEDESTAL, PRESS_FIT, PRESS_FIT_R_K_CM2_W, \
        base_index, coin_region, coin_span, design_findings, load_coins, pedestal_findings
    from fyta.thermal.build import board_outline
    out: list[Gap] = []
    coins = load_coins(settings)
    try:
        outline = board_outline(board)
    except Exception:  # noqa: BLE001 - no outline is its own gap
        outline = None
    missing, no_base, placed = [], [], []
    for c in coins:
        try:
            g = coin_region(board, c)
        except Exception:  # noqa: BLE001 - a bad region is reported, not raised
            g = None
        span = coin_span(board, c, settings)
        if g is not None and outline is not None:
            g = shapely.intersection(g, outline)
        if c.kind == KIND_PEDESTAL and base_index(board, settings) is None:
            no_base.append(c.name)
        elif g is None or g.is_empty or g.area <= 1e-6 or span is None:
            missing.append(c.name)
        else:
            placed.append((c, g, span))
    if missing:
        out.append(Gap("coin-no-region", MEDIUM, "Copper coins with no region",
                       "Their rectangle or outline is empty or off the board, their part is "
                       "not on the board, or their layers are not in the stackup, so they "
                       "are left out.", (BOARD, JUNCTIONS),
                       TAB_CONDITIONS, "Give each a rectangle, an outline or a part, and "
                       "layers the stackup has, on the Conditions tab.", _few(missing)))
    if no_base:
        out.append(Gap("pedestal-no-base", MEDIUM, "Pedestals on a board with no metal base",
                       "A pedestal is the metal base rising through the dielectric; with no "
                       "copper layer set as the metal base, they are left out.",
                       (BOARD, JUNCTIONS), TAB_CONDITIONS, "Set the metal base layer on "
                       "Conditions > Materials and vias, and its thickness on the Stackup "
                       "tab.", _few(no_base)))
    assumed = [c.name for c in coins if c.bond == PRESS_FIT
               and c.r_k_cm2_w == PRESS_FIT_R_K_CM2_W]
    if assumed:
        out.append(Gap("coin-press-fit-assumed", LOW, "Press-fit coins' side wall assumed",
                       f"No measured value for a press-fit coin's side wall was found: "
                       f"{PRESS_FIT_R_K_CM2_W:g} K·cm²/W is taken (the upper end of a PCB "
                       "maker's coin-to-heatsink range), which errs towards a hotter part.",
                       (JUNCTIONS,), TAB_CONDITIONS, "Enter the board maker's figure if it "
                       "has one.", _few(assumed)))
    coin_only = [(c, g) for c, g, _sp in placed if c.kind == KIND_COIN]
    for f in [*design_findings(board, coin_only), *pedestal_findings(board, placed, settings)]:
        out.append(Gap(f.id, LOW, f.title, f.detail, (BOARD,), TAB_CONDITIONS,
                       "Check them with the board maker; NCAB Group's PCB design guidelines "
                       "give these as design rules.", _few(f.coins)))
    return out


def _part_heights(board, parts: list[ResolvedPart]) -> tuple[float, float]:
    """The tallest part on the top and on the bottom, mm above its face, with
    a heatsink of entered shape on it. Only heights the design or the Parts
    tab give: no 3D model is read, so a part known by its model alone counts
    as flat."""
    from fyta.heatsinks import KIND_RATED, MOUNT_BOARD
    index = {c.designator: i for i, c in enumerate(board.extract.pcb_components)}
    drawn: dict[int, float] = {}
    for b in board.extract.component_bodies:
        if b.z_top_mm > 0:
            drawn[b.component_index] = max(drawn.get(b.component_index, 0.0), b.z_top_mm)
    top = bottom = 0.0
    for p in parts:
        if not p.fitted:
            continue
        h = drawn.get(index.get(p.designator, -1), 0.0)
        if not h and p.body_height_mm:
            h = (p.standoff_mm or 0.0) + p.body_height_mm
        hs = p.heatsink
        if hs is not None and hs.kind != KIND_RATED and not hs.problems():
            h = max(h, hs.height_mm) if hs.mount == MOUNT_BOARD else h + hs.height_mm
        if str(p.side).upper().startswith("B"):
            bottom = max(bottom, h)
        else:
            top = max(top, h)
    return top, bottom


def _box_gaps(board, parts: list[ResolvedPart], settings: ThermalSettings) -> list[Gap]:
    """The box against the board: too small for it, or a wall close to it."""
    import shapely

    from fyta import display_units as du
    from fyta.enclosure import TIGHT_GAP_MM, box_fit
    pts = [(p.x, p.y) for p in board.extract.board_outline]
    if len(pts) < 3:
        return []
    # The board's own length and width, however it is turned in the design.
    rect = shapely.MultiPoint(pts).minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return []
    (x0, y0), (x1, y1), (x2, y2) = list(rect.exterior.coords)[:3]
    sides = (math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x1, y2 - y1))
    top, bottom = _part_heights(board, parts)
    fit = box_fit(settings, sides, board.stackup.total_thickness_mm, top, bottom)

    def mm(v: float) -> str:
        return du.fmt_g(round(v, 2), du.LENGTH_BIG)

    standoff = settings.box_standoff_mm
    if not fit.fits:
        standing = settings.orientation == "vertical"
        on = f" on its {mm(standoff)} standoff" if standoff > 0 else ""
        under = (f" The parts under the board are {mm(bottom)} tall, more than the standoff."
                 if 0 < standoff < bottom else "")
        return [Gap("box-too-small", HIGH, "The board does not fit in the box",
                    f"Inside its walls the box is {du.fmt_dims(fit.inside_mm)}; the board, "
                    f"{'standing up' if standing else 'lying flat'}, is "
                    f"{du.fmt_dims(fit.needs_mm[:2])} and {mm(fit.needs_mm[2])} through "
                    f"with its tallest parts{on}.{under} The box's air is worked out from "
                    "walls the real box cannot have, so every temperature is off.",
                    (BOARD, JUNCTIONS), TAB_CONDITIONS,
                    "Enter the box's own outside size, wall and standoff, and check the "
                    "board's orientation.")]
    if fit.tight and settings.h_mode == "natural":
        if fit.gaps_mm is not None:
            where = (f"The board's bottom face is {mm(fit.gaps_mm[1])} from the wall it "
                     f"looks at (its standoff), its top face {mm(fit.gaps_mm[0])}. ")
        else:
            free = fit.free_mm or 0.0     # set whenever the fit is tight without gaps
            where = (f"The board's faces and the walls they look at have {mm(free)} "
                     f"of air between them in all: {mm(free / 2)} a side at best "
                     "(no standoff is given). ")
        return [Gap("box-tight", LOW, "A box wall is close to the board",
                    f"{where}"
                    "FYTA takes the board's convection as in open air; in a gap under about "
                    f"{mm(TIGHT_GAP_MM)} the air hardly circulates, so that face loses less "
                    "heat and the board runs warmer than computed.",
                    (BOARD, JUNCTIONS), TAB_CONDITIONS,
                    "Treat the temperatures as optimistic, or set the faces' coefficients "
                    "yourself (Fixed coefficients).")]
    return []


def open_gaps(gaps: Iterable[Gap]) -> list[Gap]:
    return [g for g in gaps if not g.dismissed]


def readiness(gaps: Iterable[Gap]) -> dict[str, tuple[bool, int]]:
    """Per result: ``(ready, open gap count)``. Ready means no open high or
    medium gap affects it."""
    gaps = open_gaps(gaps)
    out = {}
    for a in ANALYSES:
        mine = [g for g in gaps if a in g.affects]
        out[a] = (not any(g.priority in (HIGH, MEDIUM) for g in mine), len(mine))
    return out


def summary_text(gaps: Iterable[Gap]) -> str:
    gaps = list(gaps)
    counts = {p: sum(1 for g in open_gaps(gaps) if g.priority == p) for p in PRIORITIES}
    if not any(counts.values()):
        return "Nothing open: every result has what it needs"
    return ", ".join(f"{n} {p}" for p, n in counts.items() if n) + " priority open"


def gaps_to_dict(gaps: Iterable[Gap]) -> dict:
    gaps = list(gaps)
    return {"gaps": [g.to_dict() for g in gaps],
            "ready": {a: {"ready": ok, "open": n} for a, (ok, n) in readiness(gaps).items()}}
