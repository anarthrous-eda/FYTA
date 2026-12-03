"""Each part's 3D body: its plan outline, its height and standoff, and the
areas it loses heat from (top, sides, underside).

Where a body comes from, in order:

1. a STEP model the user assigned on the Parts tab (``PartSetup.step_model``),
   placed in the part's own frame (origin at its centre, z up from its
   mounting face) by its offset and rotation;
2. the design's own model: an Altium 3D body's embedded or linked STEP, or a
   KiCad footprint's ``(model ...)`` (a ``.wrl`` is looked for as ``.step``
   / ``.stp`` beside it; ``${KIPRJMOD}`` and ``${KICADn_3DMODEL_DIR}`` are
   expanded);
3. the design's body record without a model: an Altium extruded body (its
   outline, standoff and overall height), or a height typed on the Parts tab
   (``body_height_mm``) over the footprint's courtyard, a placed part's
   rectangle or the package's size;
4. for a two-resistor part with none of these, the package's size with no
   height: a top-only case on an assumed gap, as before part bodies.

A model's areas come from its triangles (:func:`heta.geometry.step_model.body_metrics`),
so a heatsink's fins count. The gap under the body is the area-weighted
height of its downward faces, so a body on short leads gets its body's gap,
not the leads'. Bodies the reader cannot place are reported in ``notes`` and
fall back to the next source.
"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from heta.placed import is_placed

log = logging.getLogger(__name__)

#: Assumption: the gap under a part whose standoff is not known (no 3D data):
#: a typical solder-joint height under a moulded SMD body (0.05 to 0.15 mm
#: for SOIC / QFP / QFN seating planes in JEDEC MS-012 and MO-220).
DEFAULT_GAP_MM = 0.1

SOURCE_ASSIGNED = "assigned STEP model"
SOURCE_DESIGN_MODEL = "design's 3D model"
SOURCE_RECORD = "design's 3D body"
SOURCE_ENTERED = "height entered"
SOURCE_PACKAGE = "package size, no height"


@dataclass
class BodyShape:
    """A part's body in board millimetres. Heights are above its mounting
    face. ``mesh_xyz`` / ``mesh_tris``: the model's triangles in the same
    frame, for drawing (None for a box)."""
    designator: str
    outline: BaseGeometry
    z_bottom_mm: float
    z_top_mm: float
    top_area_mm2: float
    side_area_mm2: float
    bottom_area_mm2: float
    source: str
    model: str = ""
    height_known: bool = True
    gap_assumed: bool = False
    mesh_xyz: np.ndarray | None = None
    mesh_tris: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def height_mm(self) -> float:
        return max(self.z_top_mm - self.z_bottom_mm, 0.0)

    @property
    def gap_mm(self) -> float:
        return DEFAULT_GAP_MM if self.gap_assumed else self.z_bottom_mm

    @property
    def perimeter_mm(self) -> float:
        return float(self.outline.length) if not self.outline.is_empty else 0.0


def _box(designator: str, outline: BaseGeometry, z0: float, z1: float, source: str,
         **kw) -> BodyShape:
    """An extruded body: ``outline`` from ``z0`` to ``z1``."""
    a = float(outline.area)
    return BodyShape(designator, outline, z0, z1, top_area_mm2=a,
                     side_area_mm2=float(outline.length) * max(z1 - z0, 0.0),
                     bottom_area_mm2=a, source=source, **kw)


# --- model files --------------------------------------------------------------

_VAR = re.compile(r"\$\{([^}]+)\}|\$\(([^)]+)\)")


def _kicad_model_dirs(name: str) -> list[Path]:
    """Folders a KiCad ``${name}`` may mean: the environment, then KiCad's
    standard install folders (newest first)."""
    out = []
    if os.environ.get(name):
        out.append(Path(os.environ[name]))
    if name.endswith("3DMODEL_DIR"):
        for root in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     "/usr/share", "/Applications/KiCad/KiCad.app/Contents/SharedSupport"):
            base = Path(root) / "KiCad"
            if base.is_dir():
                for ver in sorted(base.iterdir(), reverse=True):
                    out.append(ver / "share" / "kicad" / "3dmodels")
            out.append(Path(root) / "kicad" / "3dmodels")
    return out


def resolve_model_path(model: str, design_dir: Path) -> Path | None:
    """The STEP file a model reference names, or None. Variables are
    expanded; a ``.wrl`` / ``.wrz`` (KiCad's render-only meshes) is looked
    for as ``.step`` / ``.stp``; a bare file name is looked for beside the
    design."""
    if not model:
        return None
    candidates: list[str] = [model]
    for m in _VAR.finditer(model):
        name = m.group(1) or m.group(2)
        if name == "KIPRJMOD":
            values = [str(design_dir)]
        else:
            values = [str(d) for d in _kicad_model_dirs(name)]
        candidates = [c.replace(m.group(0), v) for c in candidates for v in values] or candidates
    paths: list[Path] = []
    for c in candidates:
        p = Path(c)
        if not p.is_absolute():
            p = design_dir / p
        stem = p.with_suffix("")
        if p.suffix.lower() in (".step", ".stp"):
            paths.append(p)
        paths.extend((stem.with_suffix(".step"), stem.with_suffix(".stp"),
                      stem.with_suffix(".STEP"), stem.with_suffix(".STP")))
        paths.append(design_dir / p.name)
    for p in paths:
        if p.suffix.lower() in (".step", ".stp") and p.is_file():
            return p
    return None


@lru_cache(maxsize=8)
def _embedded(pcbdoc: str, mtime: float) -> dict[str, bytes]:
    from heta.importers.altium.extract import embedded_models
    try:
        return embedded_models(pcbdoc)
    except Exception as e:  # noqa: BLE001 - a body falls back to its record
        log.warning("Could not read the 3D models stored in %s: %s", pcbdoc, e)
        return {}


def embedded_model(board, model_id: str) -> bytes | None:
    path = Path(board.extract.pcbdoc_path)
    if path.suffix.lower() != ".pcbdoc" or not path.is_file():
        return None
    return _embedded(str(path), path.stat().st_mtime).get(model_id)


# --- meshes in the part's frame -----------------------------------------------

def _down_face_height(xyz: np.ndarray, tris: np.ndarray) -> float | None:
    """Area-weighted height of the downward faces (the body's underside,
    over its leads' small feet), or None without any."""
    from heta.geometry.step_model import _outward_normals

    p0, p1, p2 = xyz[tris[:, 0]], xyz[tris[:, 1]], xyz[tris[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(cross, axis=1)
    ok = area2 > 0
    if not ok.any():
        return None
    sign, _fb = _outward_normals(xyz, tris, cross, area2)
    nz = np.zeros(len(tris))
    nz[ok] = cross[ok, 2] / area2[ok] * sign[ok]
    down = ok & (nz < -0.5)
    if not down.any():
        return None
    w = area2[down] * -nz[down]
    z = (p0[down, 2] + p1[down, 2] + p2[down, 2]) / 3.0
    return float((w * z).sum() / w.sum())


def _from_mesh(designator: str, xyz: np.ndarray, tris: np.ndarray, source: str,
               model: str) -> BodyShape:
    """A body from a mesh already in board XY with z up from the mounting
    face. The part of the model below the board (through-hole pins) is
    left out of the heights."""
    from heta.geometry.step_model import Mesh, body_metrics

    bm = body_metrics(Mesh(vertices=xyz, triangles=tris))
    z_top = max(bm.z_max_mm, 0.0)
    gap = _down_face_height(xyz, tris)
    z_bottom = min(max(gap if gap is not None else bm.z_min_mm, 0.0), z_top)
    return BodyShape(designator, bm.outline, z_bottom, z_top,
                     top_area_mm2=bm.top_area_mm2, side_area_mm2=bm.side_area_mm2,
                     bottom_area_mm2=bm.bottom_area_mm2, source=source, model=model,
                     mesh_xyz=np.asarray(xyz), mesh_tris=np.asarray(tris))


def _place(local_xyz: np.ndarray, cx: float, cy: float, rot_deg: float,
           bottom: bool) -> np.ndarray:
    """Part frame -> board XY (z stays height above the mounting face). A
    bottom-side part is seen through the board: its x is mirrored first."""
    v = np.array(local_xyz, dtype=np.float64)
    if bottom:
        v[:, 0] = -v[:, 0]
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    x, y = v[:, 0].copy(), v[:, 1].copy()
    v[:, 0] = cx + c * x - s * y
    v[:, 1] = cy + s * x + c * y
    return v


def _read(source) -> tuple[np.ndarray, np.ndarray]:
    from heta.geometry.step_model import read_step
    m = read_step(source)
    return np.asarray(m.vertices), np.asarray(m.triangles)


def _model_matrix(offset, rotate, scale=(1.0, 1.0, 1.0)) -> np.ndarray:
    from heta.geometry.step_model import placement_matrix
    return placement_matrix(translate=offset, rotate_deg=rotate, scale=scale)


def _apply(m: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    return xyz @ m[:3, :3].T + m[:3, 3]


# --- resolution ---------------------------------------------------------------

def part_bodies(board, parts: Iterable, *, design_dir: Path | None = None,
                project_dir: Path | None = None, need: set[str] | None = None
                ) -> tuple[dict[str, BodyShape], list[str]]:
    """``({designator: body}, notes)`` for *parts* (resolved parts). Only
    designators in *need* are resolved when it is given (the model asks for
    the parts it uses). Model paths entered by the user are relative to
    *project_dir*; the design's to *design_dir*."""
    x = board.extract
    design_dir = design_dir or Path(x.pcbdoc_path).parent
    project_dir = project_dir or design_dir
    index = {c.designator: i for i, c in enumerate(x.pcb_components)}
    records: dict[int, list] = {}
    for b in x.component_bodies:
        records.setdefault(b.component_index, []).append(b)
    out: dict[str, BodyShape] = {}
    notes: list[str] = []
    for rp in parts:
        if need is not None and rp.designator not in need:
            continue
        ci = index.get(rp.designator)
        if ci is None:
            continue
        try:
            body = _one_body(board, rp, ci, records.get(ci, []), design_dir, project_dir)
        except Exception as e:  # noqa: BLE001 - one part's body must not stop a run
            log.warning("%s: body not read: %s", rp.designator, e)
            notes.append(f"{rp.designator}: its 3D body could not be read ({e}).")
            body = None
        if body is not None:
            out[rp.designator] = body
            notes.extend(body.notes)
    return out, notes


def _one_body(board, rp, ci: int, records: list, design_dir: Path,
              project_dir: Path) -> BodyShape | None:
    comp = board.extract.pcb_components[ci]
    bottom = str(comp.layer_name).upper().startswith("B")
    cx, cy, rot = comp.center.x, comp.center.y, comp.rotation_deg
    des = rp.designator
    notes: list[str] = []

    # 1. A STEP model the user assigned.
    if rp.step_model:
        p = Path(rp.step_model)
        if not p.is_absolute():
            p = project_dir / p
        if p.is_file():
            try:
                xyz, tris = _read(p)
                xyz = _apply(_model_matrix(rp.step_offset, rp.step_rotate), xyz)
                body = _from_mesh(des, _place(xyz, cx, cy, rot, bottom), tris,
                                  SOURCE_ASSIGNED, str(p))
                body.notes = notes
                return body
            except Exception as e:  # noqa: BLE001
                notes.append(f"{des}: the STEP model {p.name} could not be read ({e}); "
                             "its body comes from the design or its package instead.")
        else:
            notes.append(f"{des}: the STEP model {p} is not there; its body comes from the "
                         "design or its package instead.")

    rec = max(records, key=lambda r: r.z_top_mm, default=None)
    rec_outline = (shapely.Polygon([(q.x, q.y) for q in rec.outline]).buffer(0)
                   if rec is not None and len(rec.outline) >= 3 else None)

    # 2. The design's own model.
    if rec is not None and rec.model:
        try:
            body = _design_model(board, des, rec, rec_outline, cx, cy, rot, bottom, design_dir,
                                 notes)
        except Exception as e:  # noqa: BLE001
            notes.append(f"{des}: its 3D model {rec.model} could not be read ({e}).")
            body = None
        if body is not None:
            body.notes = notes
            return body

    # 3. A body record with heights, or a height entered.
    if rec is not None and rec.z_top_mm > 0 and rec_outline is not None:
        # Gerber X3 gives a height but no standoff.
        body = _box(des, rec_outline, rec.z_bottom_mm, rec.z_top_mm, SOURCE_RECORD,
                    gap_assumed=rec.source == "gerber X3")
        body.notes = notes
        return body
    outline = rec_outline
    if rec is not None and rec.source == "kicad footprint" and rp.body_mm is not None:
        # A KiCad courtyard has a clearance round the body: a package size,
        # when given, is the body itself.
        outline = _package_outline(board, ci, rp) or outline
    if outline is None and not is_placed(comp.parameters):
        outline = _package_outline(board, ci, rp)
    if rp.body_height_mm and outline is not None:
        z0 = rp.standoff_mm or 0.0
        body = _box(des, outline, z0, z0 + rp.body_height_mm, SOURCE_ENTERED,
                    gap_assumed=rp.standoff_mm is None)
        body.notes = notes
        return body

    # 4. A two-resistor part: its package's size, a top-only case.
    if rp.two_resistor:
        if outline is None:
            return None
        a = float(outline.area)
        return BodyShape(des, outline, DEFAULT_GAP_MM, DEFAULT_GAP_MM, top_area_mm2=a,
                         side_area_mm2=0.0, bottom_area_mm2=a, source=SOURCE_PACKAGE,
                         height_known=False, gap_assumed=True, notes=notes)
    return None


def _package_outline(board, ci: int, rp) -> BaseGeometry | None:
    from heta.thermal.build import part_shapes
    comp = board.extract.pcb_components[ci]
    lid = 1 if not str(comp.layer_name).upper().startswith("B") else 32
    try:
        _pads, body, _ep = part_shapes(board, ci, lid, rp.body_mm)
    except Exception:  # noqa: BLE001
        return None
    return body if body is not None and not body.is_empty else None


def _design_model(board, des: str, rec, rec_outline, cx: float, cy: float, rot: float,
                  bottom: bool, design_dir: Path, notes: list[str]) -> BodyShape | None:
    xf = tuple(rec.model_transform)
    if rec.model.startswith("embedded:"):
        data = embedded_model(board, rec.model.split(":", 1)[1])
        if data is None:
            notes.append(f"{des}: its embedded 3D model is not in the design file.")
            return None
        src, label = data, "embedded model"
    else:
        path = resolve_model_path(rec.model, design_dir)
        if path is None:
            notes.append(f"{des}: its 3D model {rec.model} was not found (no STEP file).")
            return None
        src, label = path, str(path)
    xyz, tris = _read(src)
    if rec.source.startswith("altium") and len(xf) >= 7:
        # Altium: the model's own rotation, its lift, then its turn and
        # position on the board.
        x2, y2, dz, rx, ry, rz, r2 = xf[:7]
        xyz = _apply(_model_matrix((0.0, 0.0, dz), (rx, ry, rz)), xyz)
        placed = _place(xyz, 0.0, 0.0, r2, bottom)
        placed[:, 0] += x2
        placed[:, 1] += y2
        body = _from_mesh(des, placed, tris, SOURCE_DESIGN_MODEL, label)
        if rec.z_top_mm > 0 and abs(body.z_top_mm - rec.z_top_mm) > 0.25 + 0.1 * rec.z_top_mm:
            notes.append(f"{des}: its 3D model is {body.z_top_mm:.2f} mm tall but its body "
                         f"says {rec.z_top_mm:.2f} mm; the body's extrusion is used.")
            if rec_outline is not None:
                return _box(des, rec_outline, rec.z_bottom_mm, rec.z_top_mm, SOURCE_RECORD,
                            notes=notes)
        return body
    if len(xf) >= 9:
        # KiCad (as its 3D viewer): scale, rotate by minus the angles about
        # z, y, x, then offset, all in the footprint's frame.
        dx, dy, dz, rx, ry, rz, sx, sy, sz = xf[:9]
        xyz = _apply(_model_matrix((dx, dy, dz), (-rx, -ry, -rz), (sx, sy, sz)), xyz)
    return _from_mesh(des, _place(xyz, cx, cy, rot, bottom), tris, SOURCE_DESIGN_MODEL,
                      label)


def has_3d_data(board, rp) -> bool:
    """Whether *rp* has a body with a height, without reading any model: a
    STEP model or a height entered, or a design body with a model or a
    height (the Checklist's quick test)."""
    if rp.step_model or rp.body_height_mm:
        return True
    index = {c.designator: i for i, c in enumerate(board.extract.pcb_components)}
    ci = index.get(rp.designator)
    return any(b.component_index == ci and (b.model or b.z_top_mm > 0)
               for b in board.extract.component_bodies)


def summary(bodies: Mapping[str, BodyShape]) -> dict[str, int]:
    """Bodies by source, for messages and the report."""
    out: dict[str, int] = {}
    for b in bodies.values():
        out[b.source] = out.get(b.source, 0) + 1
    return out
