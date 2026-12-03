"""A pick-and-place file (and its BOM) as placed parts (:mod:`heta.placed`).

For a design without parts of its own (a Gerber set without X2/X3 component
attributes), or to add parts the design lacks. Each placement becomes a
rectangle at its position, turned by its rotation, on its side:

* its size is the package's body when its footprint (or the BOM's) names a
  package in the library (:func:`heta.parts.guess_package`), else
  :data:`DEFAULT_SIZE_MM` (noted: set the size in the editor);
* the BOM adds its value, manufacturer part number (for Auto Setup) and
  footprint;
* a designator the design already has is left to the design.

Pick-and-place files are written in the CAD tool's own frame, which may not
be the frame the board was read in (a KiCad file's Y can run the other way;
an Altium file can be relative to another origin). :func:`fit_frame` tries
the file as written, with Y mirrored, and each of those moved so its parts'
extent lands on the board's; it keeps the first that puts at least
:data:`FRAME_OK` of the parts on the board (else the best), and says which.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import shapely
from shapely.geometry.base import BaseGeometry

from heta.importers.bom import BomRead
from heta.importers.placement import Placement, PlacementRead
from heta.parts import guess_package
from heta.placed import PlacedPart
from heta.thermal import materials as mt

#: Assumption: the size of a part whose package is not in the library (mm).
DEFAULT_SIZE_MM = (3.0, 3.0)
#: The share of placements on the board that accepts a frame.
FRAME_OK = 0.9


@dataclass
class PlacementResult:
    parts: list[PlacedPart]
    #: Designators the design already has (left to the design).
    in_design: list[str]
    #: Designators sized by the default, not a package.
    default_size: list[str]
    frame: str
    notes: list[str]


def _on_board(points: list[tuple[float, float]], outline: BaseGeometry) -> float:
    if not points:
        return 0.0
    inside = shapely.contains_xy(outline.buffer(0.5), [p[0] for p in points],
                                 [p[1] for p in points])
    return float(inside.mean())


def fit_frame(points: list[tuple[float, float]], outline: BaseGeometry
              ) -> tuple[str, float, float, float, float]:
    """``(label, sy, dx, dy, share)``: map ``(x, y) -> (x + dx, sy * y + dy)``
    putting the most of *points* on the board."""
    if not points:
        return "as written", 1.0, 0.0, 0.0, 0.0
    bx0, by0, _bx1, _by1 = outline.bounds
    best = ("as written", 1.0, 0.0, 0.0, -1.0)
    for sy, name in ((1.0, "as written"), (-1.0, "with Y mirrored")):
        pts = [(x, sy * y) for x, y in points]
        px0 = min(p[0] for p in pts)
        py0 = min(p[1] for p in pts)
        for (dx, dy), how in (((0.0, 0.0), ""),
                              ((bx0 - px0, by0 - py0), ", moved onto the board")):
            share = _on_board([(x + dx, y + dy) for x, y in pts], outline)
            cand = (name + how, sy, dx, dy, share)
            if share >= FRAME_OK:
                return cand
            if share > best[4]:
                best = cand
    return best


def _size(footprint: str) -> tuple[tuple[float, float] | None, str | None]:
    name = guess_package(footprint) if footprint else None
    if name is None:
        return None, None
    pkg = mt.packages().get(name)
    return (pkg.body_mm if pkg is not None else None), name


def placed_from_placement(board, outline: BaseGeometry, read: PlacementRead,
                          bom: BomRead | None = None, *, origin: str = ""
                          ) -> PlacementResult:
    """Placed parts for *read*'s placements (see the module doc)."""
    design = {c.designator.upper() for c in board.extract.pcb_components}
    lines = bom.by_designator() if bom is not None else {}
    todo: list[Placement] = []
    in_design: list[str] = []
    for p in read.placements:
        if p.designator.upper() in design:
            in_design.append(p.designator)
        else:
            todo.append(p)
    label, sy, dx, dy, share = fit_frame([(p.x_mm, p.y_mm) for p in todo], outline)
    notes = list(read.notes) + (list(bom.notes) if bom is not None else [])
    if todo:
        notes.append(f"Placement frame: {label} ({share:.0%} of the parts on the board).")
        if share < FRAME_OK:
            notes.append("Many placements fall off the board: check the file's origin and "
                         "units, and move the parts in the editor.")
    parts: list[PlacedPart] = []
    default: list[str] = []
    for p in todo:
        line = lines.get(p.designator)
        footprint = p.footprint or (line.footprint if line is not None else "")
        size, _pkg = _size(footprint)
        if size is None and line is not None and line.footprint:
            size, _pkg = _size(line.footprint)
        if size is None:
            size = DEFAULT_SIZE_MM
            default.append(p.designator)
        parts.append(PlacedPart(
            designator=p.designator, x_mm=p.x_mm + dx, y_mm=sy * p.y_mm + dy,
            w_mm=float(size[0]), h_mm=float(size[1]),
            # Mirroring Y turns angles the other way.
            rotation_deg=p.rotation_deg if sy > 0 else -p.rotation_deg,
            side="BOTTOM" if p.side == "bottom" else "TOP", footprint=footprint,
            value=(line.value if line is not None and line.value else p.value),
            mpn=line.mpn if line is not None else "", origin=origin or read.source_format))
    if default:
        notes.append(f"{len(default)} part(s) not matched to a library package are "
                     f"{DEFAULT_SIZE_MM[0]:g} x {DEFAULT_SIZE_MM[1]:g} mm: set their size in "
                     "the editor.")
    return PlacementResult(parts, in_design, default, label, notes)


def merge_placed(existing: Iterable[dict], new: Iterable[PlacedPart]) -> list[dict]:
    """The project's placed parts with *new* ones replacing those of the same
    designator."""
    new = list(new)
    names = {p.designator.upper() for p in new}
    keep = [d for d in existing if str(d.get("designator", "")).upper() not in names]
    return keep + [p.to_dict() for p in new]
