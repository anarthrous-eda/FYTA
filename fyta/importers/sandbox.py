"""A sandbox board: a design made in FYTA, with no CAD files behind it.

A rectangle of a given width and height and a stackup, for working out
early (before there is a layout) how hot a part will run on a board like it.
As with a Gerber design, the FYTA project file *is* the design:
``source_kind`` ``"sandbox"`` and the ``sandbox`` section below. Parts are
placed by hand (editor mode's Place Part, :mod:`fyta.placed`) or read from a
pick-and-place file, as on any design.

The ``sandbox`` section (:data:`SANDBOX_SCHEMA` 1)::

    {
      "schema": 1,
      "width_mm": 100.0, "height_mm": 80.0,
      "preset": "4-layer",                 # what it started from (information)
      "layers": [                          # copper layers, top to bottom
        {"name": "Top", "copper_mm": 0.035, "gap_below_mm": 0.2,
         "fill": "bare"},
        {"name": "Inner 1", "copper_mm": 0.0175, "gap_below_mm": 1.095,
         "fill": "solid", "net": "GND"}, ...],
      "soldermask_mm": {"top": 0.02, "bottom": 0.02}
    }

Each copper layer is **solid** (copper over the whole board, as a plane or
a pour: one net, ``net``) or **bare** (no copper modelled: a signal layer's
tracks are left out, so a board with bare layers runs a little hotter than
the real one would). The stackups offered come from
``fyta/data/stackups.json`` (:func:`presets`).

No Qt here.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fyta.importers.altium.extract import (
    STACK_PLY_COPPER,
    STACK_PLY_DIELECTRIC,
    STACK_PLY_SOLDERMASK,
    ExtractedProject,
    Pt2D,
    RawNet,
    RawRegion,
    RawStackPly,
    RawStackupLayer,
)

log = logging.getLogger(__name__)

SOURCE_KIND = "sandbox"
SANDBOX_SCHEMA = 1

FILL_SOLID = "solid"
FILL_BARE = "bare"
FILLS = (FILL_BARE, FILL_SOLID)
FILL_LABELS = {FILL_BARE: "Bare", FILL_SOLID: "Solid"}
#: The net a solid layer is given when none is named.
DEFAULT_SOLID_NET = "GND"

#: The board's size, mm: no smaller than a small part, no larger than a
#: large backplane.
MIN_SIZE_MM = 2.0
MAX_SIZE_MM = 1000.0
MIN_LAYERS = 2
MAX_LAYERS = 32
#: A copper layer's thickness and a gap's, mm.
MIN_COPPER_MM = 0.005
MAX_COPPER_MM = 0.5
MAX_GAP_MM = 10.0
#: The dielectric's and soldermask's Dk (signal integrity only: the thermal
#: model does not use them), so the stackup does not report them assumed.
DIELECTRIC_DK = 4.5
SOLDERMASK_DK = 3.5
DEFAULT_SOLDERMASK_MM = 0.02
DEFAULT_WIDTH_MM = 100.0
DEFAULT_HEIGHT_MM = 80.0
DEFAULT_PRESET = "4-layer"

#: Written into the design's cache folder whenever the board's definition
#: changes; the extract's ``pcbdoc_path`` names it, so caches keyed on that
#: file's size and time (fyta.copper) follow the board, not every save of
#: the ``.fyta``.
INPUTS_STAMP_NAME = "sandbox_inputs.json"
#: The copper layer ids FYPA's records use: 1 top, 2..31 inner, 32 bottom.
TOP_ID, BOTTOM_ID = 1, 32


@dataclass
class SandboxLayer:
    """One copper layer and the dielectric under it (``gap_below_mm``; 0 on
    the bottom layer)."""
    name: str
    copper_mm: float = 0.035
    gap_below_mm: float = 0.0
    fill: str = FILL_BARE
    net: str = ""

    @property
    def solid(self) -> bool:
        return self.fill == FILL_SOLID

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "copper_mm": float(self.copper_mm),
                             "gap_below_mm": float(self.gap_below_mm), "fill": self.fill}
        if self.solid:
            d["net"] = self.net or DEFAULT_SOLID_NET
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SandboxLayer:
        def num(key: str, default: float) -> float:
            try:
                return float(d.get(key, default))
            except (TypeError, ValueError):
                return default
        fill = str(d.get("fill", FILL_BARE)).lower()
        return cls(name=str(d.get("name") or "").strip(),
                   copper_mm=num("copper_mm", 0.035), gap_below_mm=num("gap_below_mm", 0.0),
                   fill=fill if fill in FILLS else FILL_BARE,
                   net=str(d.get("net") or "").strip())


@dataclass
class SandboxBoard:
    """A sandbox board's definition (the ``sandbox`` section, read)."""
    width_mm: float = DEFAULT_WIDTH_MM
    height_mm: float = DEFAULT_HEIGHT_MM
    layers: list[SandboxLayer] = field(default_factory=list)
    soldermask_top_mm: float = DEFAULT_SOLDERMASK_MM
    soldermask_bottom_mm: float = DEFAULT_SOLDERMASK_MM
    preset: str = ""

    # --- what it is ----------------------------------------------------------------

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def layer_ids(self) -> list[int]:
        """FYPA's copper layer ids, top to bottom: 1, 2, 3 ... 32."""
        n = len(self.layers)
        return [TOP_ID if i == 0 else BOTTOM_ID if i == n - 1 else i + 1 for i in range(n)]

    @property
    def thickness_mm(self) -> float:
        """Copper and laminate, top to bottom (the soldermask left out, as a
        fabricator's board thickness)."""
        return sum(L.copper_mm for L in self.layers) + sum(
            L.gap_below_mm for L in self.layers[:-1])

    def describe(self) -> str:
        solid = sum(1 for L in self.layers if L.solid)
        return (f"{self.width_mm:g} x {self.height_mm:g} mm, {self.n_layers} layers "
                f"({solid} solid), {self.thickness_mm:.2f} mm thick")

    def problems(self) -> list[str]:
        """What stops the board being made; empty when it can be."""
        out = []
        for what, v in (("width", self.width_mm), ("height", self.height_mm)):
            if not MIN_SIZE_MM <= v <= MAX_SIZE_MM:
                out.append(f"The board's {what} must be {MIN_SIZE_MM:g} to {MAX_SIZE_MM:g} mm.")
        if not MIN_LAYERS <= len(self.layers) <= MAX_LAYERS:
            out.append(f"A board has {MIN_LAYERS} to {MAX_LAYERS} copper layers.")
        names = [L.name for L in self.layers]
        if any(not n for n in names):
            out.append("Every copper layer needs a name.")
        dup = sorted({n for n in names if n and names.count(n) > 1})
        if dup:
            out.append(f"Copper layer names must differ ({', '.join(dup)}).")
        for i, L in enumerate(self.layers):
            if not MIN_COPPER_MM <= L.copper_mm <= MAX_COPPER_MM:
                out.append(f"{L.name or f'Layer {i + 1}'}: copper must be "
                           f"{MIN_COPPER_MM * 1000:g} to {MAX_COPPER_MM * 1000:g} µm.")
            if i + 1 < len(self.layers) and not 0.0 < L.gap_below_mm <= MAX_GAP_MM:
                out.append(f"{L.name or f'Layer {i + 1}'}: the dielectric below must be "
                           f"more than 0 and at most {MAX_GAP_MM:g} mm.")
        return out

    # --- the section ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        layers = [L.to_dict() for L in self.layers]
        if layers:
            layers[-1]["gap_below_mm"] = 0.0
        d: dict[str, Any] = {"schema": SANDBOX_SCHEMA, "width_mm": float(self.width_mm),
                             "height_mm": float(self.height_mm), "layers": layers,
                             "soldermask_mm": {"top": float(self.soldermask_top_mm),
                                               "bottom": float(self.soldermask_bottom_mm)}}
        if self.preset:
            d["preset"] = self.preset
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> SandboxBoard:
        """The section read; ``ValueError`` for one this FYTA can't read."""
        if not isinstance(d, Mapping) or not d:
            raise ValueError("The design has no sandbox board in it.")
        if int(d.get("schema", 1)) > SANDBOX_SCHEMA:
            raise ValueError("The sandbox board was written by a newer FYTA.")

        def num(key: str, default: float, src: Mapping[str, Any] = d) -> float:
            try:
                return float(src.get(key, default))
            except (TypeError, ValueError):
                return default
        sm = d.get("soldermask_mm") if isinstance(d.get("soldermask_mm"), Mapping) else {}
        assert isinstance(sm, Mapping)
        return cls(width_mm=num("width_mm", DEFAULT_WIDTH_MM),
                   height_mm=num("height_mm", DEFAULT_HEIGHT_MM),
                   layers=[SandboxLayer.from_dict(L) for L in d.get("layers") or ()
                           if isinstance(L, Mapping)],
                   soldermask_top_mm=max(num("top", 0.0, sm), 0.0),
                   soldermask_bottom_mm=max(num("bottom", 0.0, sm), 0.0),
                   preset=str(d.get("preset") or ""))

    # --- the stackup editor's changes ---------------------------------------------------

    def ply_names(self) -> list[tuple[str, int, str]]:
        """``(ply name, layer index, "copper" / "gap")`` of each copper ply and
        the dielectric under it, as :func:`stack_plies` names them (the names
        the Stackup tab's thickness changes are kept under)."""
        out = []
        for i, L in enumerate(self.layers):
            out.append((L.name, i, "copper"))
            if i + 1 < len(self.layers):
                out.append((gap_name(i), i, "gap"))
        return out

    def with_overrides(self, overrides: Mapping[str, Mapping[str, float]] | None
                       ) -> SandboxBoard:
        """This board with the Stackup tab's ply thicknesses written in (the
        project's ``stackup_overrides``), so the board's own definition
        holds them; the soldermask plies too."""
        if not overrides:
            return self
        layers = [replace(L) for L in self.layers]
        for name, i, kind in self.ply_names():
            t = (overrides.get(name) or {}).get("thickness_mm")
            if t is None or t <= 0:
                continue
            if kind == "copper":
                layers[i].copper_mm = float(t)
            else:
                layers[i].gap_below_mm = float(t)
        top = (overrides.get(MASK_TOP) or {}).get("thickness_mm", self.soldermask_top_mm)
        bot = (overrides.get(MASK_BOTTOM) or {}).get("thickness_mm", self.soldermask_bottom_mm)
        return replace(self, layers=layers, soldermask_top_mm=float(top),
                       soldermask_bottom_mm=float(bot))


MASK_TOP = "Top Solder"
MASK_BOTTOM = "Bottom Solder"


def gap_name(i: int) -> str:
    """The dielectric ply under copper layer *i* (from 0)."""
    return f"Dielectric {i + 1}"


# --- the stackups offered -----------------------------------------------------------

@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    layers: tuple[SandboxLayer, ...]
    soldermask_mm: float

    @property
    def thickness_mm(self) -> float:
        return SandboxBoard(layers=list(self.layers)).thickness_mm


def presets() -> dict[str, Preset]:
    """The stackups in ``fyta/data/stackups.json``, by name, in its order."""
    from fyta.thermal.materials import _load
    data = _load("stackups.json")
    mask = float(data.get("soldermask_mm", DEFAULT_SOLDERMASK_MM))
    out = {}
    for name, s in data["stackups"].items():
        out[name] = Preset(name=name, description=str(s.get("description", "")),
                           layers=tuple(SandboxLayer.from_dict(L) for L in s["layers"]),
                           soldermask_mm=mask)
    return out


def board_from_preset(name: str = DEFAULT_PRESET, width_mm: float = DEFAULT_WIDTH_MM,
                      height_mm: float = DEFAULT_HEIGHT_MM) -> SandboxBoard:
    """A board of the given size with stackup *name* (:func:`presets`)."""
    p = presets()[name]
    return SandboxBoard(width_mm=width_mm, height_mm=height_mm,
                        layers=[replace(L) for L in p.layers],
                        soldermask_top_mm=p.soldermask_mm,
                        soldermask_bottom_mm=p.soldermask_mm, preset=name)


def matching_preset(board: SandboxBoard) -> str | None:
    """The preset whose stackup *board* has (names, copper, gaps, fills and
    the soldermask), or None when it has been changed."""
    def key(layers: Sequence[SandboxLayer]) -> list[tuple]:
        return [(L.name, round(L.copper_mm, 6),
                 round(L.gap_below_mm if i + 1 < len(layers) else 0.0, 6), L.fill)
                for i, L in enumerate(layers)]
    for name, p in presets().items():
        if key(p.layers) == key(board.layers) and \
                abs(p.soldermask_mm - board.soldermask_top_mm) < 1e-9 and \
                abs(p.soldermask_mm - board.soldermask_bottom_mm) < 1e-9:
            return name
    return None


# --- the board record ---------------------------------------------------------------

def stack_plies(board: SandboxBoard) -> tuple[RawStackPly, ...]:
    """The ply-by-ply stack, top to bottom."""
    out: list[RawStackPly] = []
    if board.soldermask_top_mm > 0:
        out.append(RawStackPly(name=MASK_TOP, kind=STACK_PLY_SOLDERMASK,
                               thickness_mm=board.soldermask_top_mm, dk=SOLDERMASK_DK))
    ids = board.layer_ids()
    for i, L in enumerate(board.layers):
        out.append(RawStackPly(name=L.name, kind=STACK_PLY_COPPER, thickness_mm=L.copper_mm,
                               layer_id=ids[i]))
        if i + 1 < len(board.layers):
            out.append(RawStackPly(name=gap_name(i), kind=STACK_PLY_DIELECTRIC,
                                   thickness_mm=L.gap_below_mm, dk=DIELECTRIC_DK))
    if board.soldermask_bottom_mm > 0:
        out.append(RawStackPly(name=MASK_BOTTOM, kind=STACK_PLY_SOLDERMASK,
                               thickness_mm=board.soldermask_bottom_mm, dk=SOLDERMASK_DK))
    return tuple(out)


def board_extract(board: SandboxBoard, design: str | Path,
                  stamp: str | Path | None = None) -> ExtractedProject:
    """*board* as the record the rest of FYTA reads: its outline (the
    rectangle, its lower-left corner at the origin), its stackup, and a
    rectangle of copper over the whole board on each solid layer.

    ``ValueError`` when the board can't be made (:meth:`SandboxBoard.problems`)."""
    bad = board.problems()
    if bad:
        raise ValueError(" ".join(bad))
    design = Path(design)
    w, h = float(board.width_mm), float(board.height_mm)
    outline = (Pt2D(0.0, 0.0), Pt2D(w, 0.0), Pt2D(w, h), Pt2D(0.0, h))
    ids = board.layer_ids()
    nets = [""]
    for L in board.layers:
        if L.solid and (L.net or DEFAULT_SOLID_NET) not in nets:
            nets.append(L.net or DEFAULT_SOLID_NET)
    stackup = tuple(
        RawStackupLayer(layer_id=ids[i], name=L.name, copper_thickness_mm=L.copper_mm,
                        dielectric_thickness_mm=L.gap_below_mm if i + 1 < len(ids) else 0.0,
                        next_layer_id=ids[i + 1] if i + 1 < len(ids) else 0,
                        is_plane=False, plane_net_name=None, mech_enabled=True,
                        dielectric_dk=DIELECTRIC_DK if i + 1 < len(ids) else None)
        for i, L in enumerate(board.layers))
    regions = tuple(
        RawRegion(outline=outline, holes=(), layer_id=ids[i],
                  net_index=nets.index(L.net or DEFAULT_SOLID_NET), kind=0,
                  is_polygon_outline=False, is_keepout=False, is_board_cutout=False)
        for i, L in enumerate(board.layers) if L.solid)
    notes = []
    bare = [L.name for L in board.layers if not L.solid]
    if bare:
        notes.append(f"Sandbox board: {', '.join(bare)} bare (no copper modelled), so the "
                     "heat their tracks would spread is left out.")
    return ExtractedProject(
        prjpcb_path=design, pcbdoc_path=Path(stamp) if stamp is not None else design,
        tracks=(), arcs=(), vias=(), pads=(), regions=regions, shape_based_regions=(),
        fills=(), pcb_components=(), nets=tuple(RawNet(n) for n in nets), stackup=stackup,
        sch_components=(), board_outline=outline, stack_plies=stack_plies(board),
        load_notes=tuple(notes))


def _write_stamp(cache_dir: Path, section: Mapping[str, Any]) -> Path:
    """The inputs stamp, rewritten only when the board's definition changed."""
    stamp = cache_dir / INPUTS_STAMP_NAME
    text = json.dumps(dict(section), sort_keys=True, indent=1)
    try:
        if not stamp.is_file() or stamp.read_text(encoding="utf-8") != text:
            cache_dir.mkdir(parents=True, exist_ok=True)
            stamp.write_text(text, encoding="utf-8")
    except OSError as e:
        log.warning("Couldn't write %s (%s).", stamp, e)
    return stamp


# --- the design file ----------------------------------------------------------------

def read_sandbox(path: str | Path) -> SandboxBoard:
    """The board a sandbox design (``.fyta``) defines. ``ValueError`` when
    it is not one."""
    from fyta.project_file import ProjectFile
    p = Path(path)
    pf = ProjectFile.load(p)
    if pf.source_kind != SOURCE_KIND:
        raise ValueError(f"{p.name} is not a sandbox board.")
    return SandboxBoard.from_dict(pf.sandbox)


def load_sandbox_design(path: str | Path, *, cache_dir: str | Path | None = None
                        ) -> ExtractedProject:
    """The board record of the sandbox design at *path*
    (:func:`board_extract`), with an inputs stamp in *cache_dir*. Read as
    the window reads its setup (:func:`fyta.project_file.load_beside`): the
    per-user copy when it is newer (the board's folder could not be
    written)."""
    from fyta.project_file import load_beside
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Sandbox board not found: {p}")
    pf = load_beside(p)
    if pf.source_kind != SOURCE_KIND:
        raise ValueError(f"{p.name} is not a sandbox board.")
    board = SandboxBoard.from_dict(pf.sandbox)
    stamp = _write_stamp(Path(cache_dir), board.to_dict()) if cache_dir is not None else None
    return board_extract(board, p, stamp)


def save_sandbox_design(out_path: str | Path, board: SandboxBoard, *,
                        fold_overrides: bool = True, keep_setup: bool = True) -> Path:
    """Write *board* as the sandbox design at *out_path* (``.fyta`` added)
    and return its path. An existing sandbox design there keeps its parts,
    settings and scenarios (unless *keep_setup* is False: a new board in its
    place); with *fold_overrides* the Stackup tab's ply thicknesses it held
    are taken as written into *board* and cleared. A file there that is
    another design's (a project file, a Gerber design) is refused
    (``ValueError``), as are boards that can't be made."""
    from fyta.importers.gerber.design import design_path_for
    from fyta.project_file import ProjectFile

    bad = board.problems()
    if bad:
        raise ValueError(" ".join(bad))
    out = design_path_for(out_path)
    pf = None
    if out.is_file():
        try:
            pf = ProjectFile.load(out)
        except (OSError, ValueError):
            pf = None
        if pf is not None and pf.source_kind != SOURCE_KIND:
            raise ValueError(f"{out.name} is another design's file; choose another name "
                             "for the sandbox board.")
    if pf is None or not keep_setup:
        pf = ProjectFile()
    elif fold_overrides:
        names = {n for n, _i, _k in board.ply_names()} | {MASK_TOP, MASK_BOTTOM}
        pf.stackup_overrides = {k: v for k, v in pf.stackup_overrides.items()
                                if k not in names}
    pf.design_path = str(out.resolve())
    pf.source_kind = SOURCE_KIND
    pf.variant = None
    pf.sandbox = board.to_dict()
    out.parent.mkdir(parents=True, exist_ok=True)
    pf.save(out)
    return out


def create_sandbox_design(out_path: str | Path, *, preset: str = DEFAULT_PRESET,
                          width_mm: float = DEFAULT_WIDTH_MM,
                          height_mm: float = DEFAULT_HEIGHT_MM) -> Path:
    """A new sandbox design with stackup *preset* (:func:`presets`), in
    place of any sandbox design at *out_path*."""
    return save_sandbox_design(out_path, board_from_preset(preset, width_mm, height_mm),
                               keep_setup=False)


def parts_off_board(board: SandboxBoard, placed: Sequence[Mapping[str, Any]]) -> list[str]:
    """Designators of placed parts (the project's ``placed_parts``) whose
    centre is off *board*: what a smaller board would leave hanging."""
    out = []
    for d in placed:
        try:
            x, y = float(d.get("x_mm", 0.0)), float(d.get("y_mm", 0.0))
        except (TypeError, ValueError):
            continue
        if not (0.0 <= x <= board.width_mm and 0.0 <= y <= board.height_mm):
            out.append(str(d.get("designator", "?")))
    return out


__all__ = ["SOURCE_KIND", "SandboxBoard", "SandboxLayer", "Preset", "presets",
           "board_from_preset", "matching_preset", "board_extract", "load_sandbox_design",
           "save_sandbox_design", "create_sandbox_design", "read_sandbox", "parts_off_board"]
