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

from collections.abc import Iterable
from dataclasses import dataclass, replace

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
    if not hot and settings.spread_power_w <= 0:
        out.append(Gap("no-power", HIGH, "No part has a power set",
                       "Every part dissipates nothing, so the board stays at ambient. Enter "
                       "each hot part's power on the Parts tab, or give it a FYTA_POWER "
                       "parameter in the design.", (BOARD, JUNCTIONS), TAB_PARTS,
                       "Enter the power of the parts that get warm."))
    unsunk = [f"{p.designator}: {'; '.join(p.sink_problems)}" for p in parts
              if p.fitted and not p.excluded and p.sink_problems]
    if unsunk:
        out.append(Gap("sinks-incomplete", HIGH, "Parts whose supply sinks are incomplete",
                       "Their power is the sum over their supply rails, and a rail without "
                       "a voltage or a current leaves it unknown: these parts are left out "
                       "of the model until it is entered.", (BOARD, JUNCTIONS), TAB_PARTS,
                       "Enter the missing voltages and currents on the Parts tab (or run "
                       "Auto Setup with the data sheets), or switch the part to a single "
                       "power figure.", _few(unsunk)))
    no_model = [p.designator for p in hot if not p.two_resistor]
    if no_model:
        out.append(Gap("no-package-model", MEDIUM, "Hot parts without a package model",
                       "Without theta_JC and theta_JB a part's heat goes straight into the "
                       "board under its pads: FYTA reports the board temperature there, not "
                       "a junction temperature.", (JUNCTIONS,), TAB_PARTS,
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
                       f"Barrels are modelled with {settings.via_plating_mm * 1000:g} um "
                       "copper walls; the design does not say.", (BOARD, JUNCTIONS),
                       TAB_CONDITIONS, "Set the fabrication's plating on the Conditions tab."))
    dismissed = set(project.dismissed_gaps) if project else set()
    out = [replace(g, dismissed=g.id in dismissed) for g in out]
    order = {HIGH: 0, MEDIUM: 1, LOW: 2}
    out.sort(key=lambda g: (g.dismissed, order[g.priority]))
    return out


#: The spread power is more than this share of the board's power: it is
#: worth entering the biggest of the parts it stands for one by one.
SPREAD_LARGE_SHARE = 0.3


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
    computed = [p.designator for p in sunk if p.heatsink.kind != KIND_RATED]
    if computed:
        out.append(Gap("sink-computed", LOW, "Heatsinks computed from their shape",
                       "Their θSA comes from textbook correlations (docs/validation.md: "
                       "within 8 % of a manufacturer's ratings for a ducted plate-fin sink, "
                       "conservative for long sinks; pin fins not validated). A data-sheet "
                       "rating, where there is one, is the better number.", (JUNCTIONS,),
                       TAB_PARTS, "Check against the sink's data sheet, or enter its "
                       "rating instead.", _few(computed)))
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
    if forced and settings.air_heating is False and sum(1 for p in parts if p.dissipates) > 1:
        out.append(Gap("air-not-warming", LOW, "Moving air does not warm along the board",
                       "Every part sees air at the ambient temperature; in a box or a card "
                       "cage, parts downstream of hot ones see warmer air.",
                       (BOARD, JUNCTIONS), TAB_CONDITIONS,
                       "Tick 'Air warms along the board' and give the channel height."))
    return out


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
