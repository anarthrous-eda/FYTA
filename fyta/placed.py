"""Parts placed by hand (the board view's editor mode, or a pick-and-place
file): a rectangle on the top or bottom of the board that works like a part.

A placed part lives in the project file (``placed_parts``), never in the
design. :func:`with_placed_parts` returns the board with each one added as a
component, so the Parts tab, the Checklist and the thermal model treat it
like any other; its thermal setup (power, package, theta values, body height,
STEP model) is an ordinary :class:`fyta.parts.PartSetup` in ``parts``.

Its pads are the copper under its rectangle on its mounting layer
(:func:`fyta.thermal.build.part_shapes`), and the largest piece of that copper
is its exposed pad when it is clearly the largest
(:data:`fyta.thermal.build.EP_AREA_RATIO`).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from fyta.importers.altium.extract import Pt2D, RawComponentBody, RawPcbComponent

#: The parameter that marks a component as placed by hand.
PLACED_PARAM = "FYTA_PLACED"
SIDE_TOP = "TOP"
SIDE_BOTTOM = "BOTTOM"


@dataclass
class PlacedPart:
    """A hand-placed part: its centre, size (mm) and turn on the board."""
    designator: str
    x_mm: float
    y_mm: float
    w_mm: float = 5.0
    h_mm: float = 5.0
    rotation_deg: float = 0.0
    side: str = SIDE_TOP
    footprint: str = ""
    value: str = ""
    mpn: str = ""
    #: Where it came from: "editor", or the pick-and-place file's name.
    origin: str = "editor"

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in ("",)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PlacedPart:
        def num(key: str, default: float) -> float:
            try:
                return float(d.get(key, default))
            except (TypeError, ValueError):
                return default
        side = str(d.get("side", SIDE_TOP)).upper()
        return cls(designator=str(d.get("designator", "")).strip(),
                   x_mm=num("x_mm", 0.0), y_mm=num("y_mm", 0.0),
                   w_mm=max(num("w_mm", 5.0), 0.01), h_mm=max(num("h_mm", 5.0), 0.01),
                   rotation_deg=num("rotation_deg", 0.0),
                   side=SIDE_BOTTOM if side.startswith("B") else SIDE_TOP,
                   footprint=str(d.get("footprint", "") or ""),
                   value=str(d.get("value", "") or ""), mpn=str(d.get("mpn", "") or ""),
                   origin=str(d.get("origin", "editor") or "editor"))

    def corners(self) -> tuple[Pt2D, ...]:
        """The rectangle's corners on the board (mm), counter-clockwise."""
        c, s = math.cos(math.radians(self.rotation_deg)), math.sin(math.radians(self.rotation_deg))
        hw, hh = 0.5 * self.w_mm, 0.5 * self.h_mm
        return tuple(Pt2D(self.x_mm + c * x - s * y, self.y_mm + s * x + c * y)
                     for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)))


def placed_parts(raw: Iterable[Mapping[str, Any]] | None) -> list[PlacedPart]:
    """The project file's ``placed_parts``, read; entries without a
    designator are dropped."""
    out = [PlacedPart.from_dict(d) for d in raw or () if isinstance(d, Mapping)]
    return [p for p in out if p.designator]


def is_placed(parameters: Mapping[str, str] | None) -> bool:
    return bool(parameters) and str((parameters or {}).get(PLACED_PARAM, "")) == "1"


def with_placed_parts(board, placed: Iterable[PlacedPart]):
    """*board* with the placed parts added as components (a new
    :class:`fyta.board.Board`; the original is untouched). A placed part
    whose designator the design already uses is skipped: the design wins.
    The copper attached to *board* carries over."""
    from fyta.board import Board

    placed = list(placed)
    if not placed:
        return board
    x = board.extract
    taken = {c.designator.upper() for c in x.pcb_components}
    comps = list(x.pcb_components)
    bodies = list(x.component_bodies)
    for p in placed:
        if p.designator.upper() in taken:
            continue
        taken.add(p.designator.upper())
        params = {PLACED_PARAM: "1"}
        if p.value:
            params["Value"] = p.value
        if p.mpn:
            params["Manufacturer Part Number"] = p.mpn
        bodies.append(RawComponentBody(component_index=len(comps), outline=p.corners(),
                                       z_bottom_mm=0.0, z_top_mm=0.0, source="placed"))
        comps.append(RawPcbComponent(designator=p.designator, center=Pt2D(p.x_mm, p.y_mm),
                                     rotation_deg=p.rotation_deg, layer_name=p.side,
                                     footprint=p.footprint, source_designator=p.designator,
                                     parameters=params))
    new = Board(path=board.path, kind=board.kind,
                extract=replace(x, pcb_components=tuple(comps), component_bodies=tuple(bodies)),
                variant=board.variant, stackup_overrides=dict(board.stackup_overrides))
    if board.copper_shapes is not None:
        new.attach_copper(board.copper_shapes)
    return new


def placed_designators(board) -> set[str]:
    return {c.designator for c in board.extract.pcb_components if is_placed(c.parameters)}
