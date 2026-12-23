# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c). AGPL-3.0-or-later; see NOTICE.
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

A model's areas come from its triangles (:func:`fyta.geometry.step_model.body_metrics`),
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

from fyta.placed import is_placed
from fyta.safe_paths import on_other_share

log = logging.getLogger(__name__)

#: Assumption: the gap under a part whose standoff is not known (no 3D data):
#: a typical solder-joint height under a moulded SMD body (0.05 to 0.15 mm
#: for SOIC / QFP / QFN seating planes in JEDEC MS-012 and MO-220).
DEFAULT_GAP_MM = 0.1
#: Triangles of all the placed models together, about 1 GB of corners. The bodies
#: past it keep their figures and are drawn as extruded outlines.
MAX_PLACED_TRIANGLES = 10_000_000

SOURCE_ASSIGNED = "assigned STEP model"
SOURCE_DESIGN_MODEL = "design's 3D model"
SOURCE_RECORD = "design's 3D body"
SOURCE_ENTERED = "height entered"
SOURCE_PACKAGE = "package size, no height"


class Cancelled(Exception):
    """Raised by a :func:`part_bodies` progress callback to stop the read."""


def progress_text(stage: str, done: int, total: int) -> str:
    """A body read's progress, for its toast: stage ``"convert"`` (models
    not cached yet, converted several at once), then ``"read"`` per part."""
    if stage == "convert":
        return f"Converting new 3D models: {done} / {total}"
    if stage == "read":
        return f"Reading 3D bodies: {done} / {total}"
    return "Reading the parts' 3D bodies…"


def done_text(got: Mapping) -> str:
    """The message once a read lands: *got* as :func:`preview_read` gives it."""
    n = sum(1 for v in got.values() if v is not None)
    text = f"Loaded {n} 3D {'body' if n == 1 else 'bodies'}"
    if none := len(got) - n:
        text += f" ({none} {'part has' if none == 1 else 'parts have'} none)"
    return text + "."


@dataclass
class BodyShape:
    """A part's body in board millimetres. Heights are above its mounting
    face. ``mesh_xyz`` / ``mesh_tris``: the model's triangles in the same
    frame, for drawing (None for a box); ``mesh_rgb`` their colours from the
    STEP file (sRGB 0..1, NaN where a face has none; None without any)."""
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
    mesh_rgb: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    #: Mounted on the bottom side (heights then go down from the bottom face).
    bottom: bool = False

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
# KICAD9_3DMODEL_DIR, KICAD_USER_3DMODEL_DIR, KISYS3DMOD, KICAD8_3RD_PARTY, ...
_KICAD_MODEL_VAR = re.compile(r"KICAD\w*_3DMODEL_DIR|KISYS3DMOD|KICAD\w*_3RD_PARTY")
_MAX_CANDIDATES = 200


def _kicad_model_dirs(name: str) -> list[Path]:
    """Folders a KiCad ``${name}`` may mean: the environment, then KiCad's
    standard install folders (newest first)."""
    if not _KICAD_MODEL_VAR.fullmatch(name):
        # Only KiCad's own names: a design must not be able to put any other
        # environment variable (a password, say) into a path.
        return []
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
    # Absolute, so ${KIPRJMOD} expands to a path the joins below leave alone
    # (a relative design folder was joined on twice).
    design_dir = Path(design_dir).absolute()
    candidates: list[str] = [model]
    folders: list[str | Path] = [design_dir]
    done: set[str] = set()
    for m in _VAR.finditer(model):
        name = m.group(1) or m.group(2)
        if m.group(0) in done:
            continue
        done.add(m.group(0))
        if name == "KIPRJMOD":
            values = [str(design_dir)]
        else:
            values = [str(d) for d in _kicad_model_dirs(name)]
            folders += values
        candidates = [c.replace(m.group(0), v)
                      for c in candidates for v in values][:_MAX_CANDIDATES] or candidates
    paths: list[Path] = []
    for c in candidates:
        if on_other_share(c, *folders):
            continue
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
    from fyta.importers.altium.extract import embedded_models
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
    from fyta.geometry.step_model import _outward_normals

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


#: The metrics of the body meshes met so far (:func:`_mesh_metrics`), by
#: the mesh's content before it is placed on the board, so parts sharing a
#: model (a hundred 0402s) are measured once: a run reads the same bodies as
#: the last, and their plan outlines (a union of every triangle) were most
#: of its time. Also kept on disk (:func:`_metrics_disk_path`) for the next
#: session.
_METRICS: dict[bytes, tuple] = {}
_METRICS_MAX = 4096
#: Bump when the stored form changes.
_METRICS_SCHEMA = 1


@lru_cache(maxsize=1)
def _metrics_salt() -> bytes:
    """What the metrics are worked out by, mixed into their key so a change
    to it is never answered from old files: the code that works them out,
    or in a frozen build (no sources) FYTA's version."""
    import hashlib
    import inspect

    from fyta import __version__
    from fyta.geometry import step_model
    h = hashlib.blake2b(f"{_METRICS_SCHEMA}:{__version__}".encode(), digest_size=16)
    try:
        h.update(Path(step_model.__file__).read_bytes())
        h.update(inspect.getsource(_down_face_height).encode("utf-8"))
    except (OSError, TypeError):
        pass
    return h.digest()


def _metrics_key(xyz: np.ndarray, tris: np.ndarray) -> bytes:
    import hashlib
    h = hashlib.blake2b(_metrics_salt(), digest_size=20)
    h.update(np.asarray(xyz.shape + tris.shape, dtype=np.int64).tobytes())
    h.update(xyz.tobytes())
    h.update(tris.tobytes())
    return h.digest()


def _metrics_disk_path(key: bytes) -> Path | None:
    try:
        from fyta.board import _writable_cache_root
        return _writable_cache_root() / "body-metrics" / f"{key.hex()}.json"
    except Exception:  # noqa: BLE001 - a cache, never a failure
        log.debug("No body metrics cache folder", exc_info=True)
        return None


def _metrics_disk_get(key: bytes) -> tuple | None:
    path = _metrics_disk_path(key)
    if path is None or not path.is_file():
        return None
    try:
        import json

        from fyta.geometry.step_model import BodyMetrics
        d = json.loads(path.read_text(encoding="utf-8"))
        bm = BodyMetrics(z_min_mm=float(d["z_min"]), z_max_mm=float(d["z_max"]),
                         outline=shapely.from_wkb(bytes.fromhex(d["outline"])),
                         top_area_mm2=float(d["top"]), side_area_mm2=float(d["side"]),
                         bottom_area_mm2=float(d["bottom"]), total_area_mm2=float(d["total"]),
                         fallback_area_fraction=float(d["fallback"]))
        return bm, None if d["gap"] is None else float(d["gap"])
    except Exception:  # noqa: BLE001 - a damaged file is worked out again
        log.debug("Unreadable body metrics cache %s", path, exc_info=True)
        return None


def _metrics_disk_put(key: bytes, got: tuple) -> None:
    path = _metrics_disk_path(key)
    if path is None:
        return
    import json
    import threading
    bm, gap = got
    d = {"z_min": bm.z_min_mm, "z_max": bm.z_max_mm, "outline": shapely.to_wkb(bm.outline).hex(),
         "top": bm.top_area_mm2, "side": bm.side_area_mm2, "bottom": bm.bottom_area_mm2,
         "total": bm.total_area_mm2, "fallback": bm.fallback_area_fraction,
         "gap": None if gap is None else float(gap)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        log.debug("Could not write the body metrics cache %s", path, exc_info=True)


def _mesh_metrics(xyz: np.ndarray, tris: np.ndarray):
    """``(body_metrics, underside height or None)`` of a mesh, kept by its
    content (:data:`_METRICS`, then on disk)."""
    from fyta.geometry.step_model import Mesh, body_metrics

    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    tris = np.ascontiguousarray(tris, dtype=np.int64)
    key = _metrics_key(xyz, tris)
    got = _METRICS.get(key)
    if got is None:
        got = _metrics_disk_get(key)
        if got is None:
            got = (body_metrics(Mesh(vertices=xyz, triangles=tris)),
                   _down_face_height(xyz, tris))
            _metrics_disk_put(key, got)
        if len(_METRICS) >= _METRICS_MAX:
            _METRICS.clear()
        _METRICS[key] = got
    return got


def _from_mesh(designator: str, local_xyz: np.ndarray, tris: np.ndarray,
               at: tuple[float, float, float, bool], source: str, model: str,
               rgb: np.ndarray | None = None) -> BodyShape:
    """A body from a mesh in the part's frame, z up from the mounting face,
    placed on the board by *at* = ``(cx, cy, rotation, bottom)`` as
    :func:`_place` places it. The metrics are the unplaced mesh's: turning
    and moving it in the board's plane (mirrored or not) changes no area or
    height, so parts sharing a model share them, and only the outline is
    placed. The part of the model below the board (through-hole pins) is
    left out of the heights."""
    bm, gap = _mesh_metrics(local_xyz, tris)
    z_top = max(bm.z_max_mm, 0.0)
    z_bottom = min(max(gap if gap is not None else bm.z_min_mm, 0.0), z_top)
    return BodyShape(designator, _place_outline(bm.outline, *at), z_bottom, z_top,
                     top_area_mm2=bm.top_area_mm2, side_area_mm2=bm.side_area_mm2,
                     bottom_area_mm2=bm.bottom_area_mm2, source=source, model=model,
                     mesh_xyz=_place(local_xyz, *at), mesh_tris=np.asarray(tris),
                     mesh_rgb=None if rgb is None else np.asarray(rgb))


def _turn(rot_deg: float) -> tuple[float, float]:
    return float(np.cos(np.radians(rot_deg))), float(np.sin(np.radians(rot_deg)))


def _place(local_xyz: np.ndarray, cx: float, cy: float, rot_deg: float,
           bottom: bool) -> np.ndarray:
    """Part frame -> board XY (z stays height above the mounting face). A
    bottom-side part is seen through the board: its x is mirrored first."""
    v = np.array(local_xyz, dtype=np.float64)
    if bottom:
        v[:, 0] = -v[:, 0]
    c, s = _turn(rot_deg)
    x, y = v[:, 0].copy(), v[:, 1].copy()
    v[:, 0] = cx + c * x - s * y
    v[:, 1] = cy + s * x + c * y
    return v


def _place_outline(outline: BaseGeometry, cx: float, cy: float, rot_deg: float,
                   bottom: bool) -> BaseGeometry:
    """A plan outline in the part's frame placed as :func:`_place` places
    the mesh."""
    from shapely.affinity import affine_transform
    c, s = _turn(rot_deg)
    m = -1.0 if bottom else 1.0
    return affine_transform(outline, [c * m, -s, s * m, c, float(cx), float(cy)])


def _read(source) -> tuple[np.ndarray, np.ndarray]:
    xyz, tris, _rgb = _read_coloured(source)
    return xyz, tris


def _read_coloured(source) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``(vertices, triangles, triangle colours or None)`` of a STEP model."""
    from fyta.geometry.step_model import read_step
    m = read_step(source)
    return np.asarray(m.vertices), np.asarray(m.triangles), m.colors


def _model_matrix(offset, rotate, scale=(1.0, 1.0, 1.0)) -> np.ndarray:
    from fyta.geometry.step_model import placement_matrix
    return placement_matrix(translate=offset, rotate_deg=rotate, scale=scale)


def _apply(m: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    return xyz @ m[:3, :3].T + m[:3, 3]


# --- resolution ---------------------------------------------------------------

def part_bodies(board, parts: Iterable, *, design_dir: Path | None = None,
                project_dir: Path | None = None, need: set[str] | None = None,
                progress=None) -> tuple[dict[str, BodyShape], list[str]]:
    """``({designator: body}, notes)`` for *parts* (resolved parts). Only
    designators in *need* are resolved when it is given (the model asks for
    the parts it uses). Model paths entered by the user are relative to
    *project_dir*; the design's to *design_dir*.

    ``progress(stage, done, total)``, when given, is called as the read
    goes (see :func:`progress_text`); it may raise :class:`Cancelled`."""
    report = progress or (lambda *_: None)
    x = board.extract
    design_dir = design_dir or Path(x.pcbdoc_path).parent
    project_dir = project_dir or design_dir
    index = {c.designator: i for i, c in enumerate(x.pcb_components)}
    records: dict[int, list] = {}
    for b in x.component_bodies:
        records.setdefault(b.component_index, []).append(b)
    out: dict[str, BodyShape] = {}
    notes: list[str] = []
    parts = [rp for rp in parts
             if (need is None or rp.designator in need) and rp.designator in index]
    _prefetch_models(board, parts, index, records, design_dir, project_dir, report)
    room = MAX_PLACED_TRIANGLES
    for i, rp in enumerate(parts):
        report("read", i, len(parts))
        ci = index[rp.designator]
        try:
            body = _one_body(board, rp, ci, records.get(ci, []), design_dir, project_dir)
        except Exception as e:  # noqa: BLE001 - one part's body must not stop a run
            log.warning("%s: body not read: %s", rp.designator, e)
            notes.append(f"{rp.designator}: its 3D body could not be read ({e}).")
            body = None
        if body is not None:
            body.bottom = str(x.pcb_components[ci].layer_name).upper().startswith("B")
            if body.mesh_tris is not None:
                # Each part holds its own copy of its model's corners.
                room -= len(body.mesh_tris)
                if room < 0:
                    body.mesh_xyz = body.mesh_tris = body.mesh_rgb = None
            out[rp.designator] = body
            notes.extend(body.notes)
    if room < 0:
        notes.append(f"The parts' 3D models have more than {MAX_PLACED_TRIANGLES:,} triangles; "
                     "the rest are drawn as outlines.")
    report("read", len(parts), len(parts))
    return out, notes


def _prefetch_models(board, parts: list, index: dict[str, int], records: dict[int, list],
                     design_dir: Path, project_dir: Path, report) -> None:
    """Convert the STEP models *parts* use that are not cached yet, several
    at once (:func:`fyta.geometry.step_model.prefetch`), before they are
    read one part at a time. Each part's model is the one :func:`_one_body`
    tries first: the one assigned, else the design's."""
    from fyta.geometry.step_model import prefetch
    sources: list = []
    try:
        for rp in parts:
            if rp.step_model:
                p = Path(rp.step_model)
                if not p.is_absolute():
                    p = project_dir / p
                if p.is_file():
                    sources.append(p)
                    continue
            rec = max(records.get(index[rp.designator], []),
                      key=lambda r: (bool(r.model), r.z_top_mm), default=None)
            if rec is None or not rec.model:
                continue
            if rec.model.startswith("embedded:"):
                src = embedded_model(board, rec.model.split(":", 1)[1])
            else:
                src = resolve_model_path(rec.model, design_dir)
            if src is not None:
                sources.append(src)
        prefetch(sources, on_progress=lambda done, total: report("convert", done, total))
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - each model is still read on its own
        log.warning("Could not convert the 3D models ahead", exc_info=True)


def preview_bodies(board, parts: Iterable, cache: dict, *,
                   project_dir: Path | None = None) -> dict[str, tuple[BodyShape, bool]]:
    """The bodies of *parts* (fitted, not excluded) for drawing before a
    run: designator -> ``(body, on the bottom)``. *cache* (kept by the
    caller) holds each part's body under what it is made from (the part's
    placement, its body records and its entered body), so only parts that
    changed are read again (a placed part being dragged); entries for parts
    no longer as they were are dropped.

    The viewer reads a large design's bodies off the UI thread through the
    three steps this takes: :func:`preview_plan`, :func:`preview_read` (which
    leaves *cache* alone) and :func:`preview_from_cache`."""
    keys, missing = preview_plan(board, parts, cache, project_dir=project_dir)
    if missing:
        cache.update(preview_read(board, missing, keys, project_dir=project_dir))
    return preview_from_cache(keys, cache)


def preview_plan(board, parts: Iterable, cache: dict, *,
                 project_dir: Path | None = None) -> tuple[dict[str, tuple], list]:
    """``(keys, missing)`` for :func:`preview_bodies`: the cache key of each
    part to draw (designator -> key, in the parts' order) and the parts whose
    key *cache* does not hold. Drops the entries of parts no longer as they
    were."""
    x = board.extract
    index = {c.designator: i for i, c in enumerate(x.pcb_components)}
    records: dict[int, list] = {}
    for b in x.component_bodies:
        records.setdefault(b.component_index, []).append(b)
    missing, keys = [], {}
    for rp in parts:
        if not rp.fitted or rp.excluded:
            continue
        ci = index.get(rp.designator)
        if ci is None:
            continue
        key = (repr(x.pcb_components[ci]), repr(records.get(ci, [])), rp.step_model,
               rp.step_offset, rp.step_rotate, rp.body_height_mm, rp.standoff_mm,
               rp.body_mm, rp.two_resistor, str(project_dir))
        keys[rp.designator] = key
        if key not in cache:
            missing.append(rp)
    # Only what the parts are now: a dragged part leaves no trail.
    used = set(keys.values())
    for k in [k for k in cache if k not in used]:
        del cache[k]
    return keys, missing


def preview_read(board, parts: Iterable, keys: dict[str, tuple], *,
                 project_dir: Path | None = None, progress=None
                 ) -> dict[tuple, tuple[BodyShape, bool] | None]:
    """The cache entries of *parts* (key -> ``(body, on the bottom)``, or
    None for a part without a body), keyed as :func:`preview_plan` gave.
    ``progress``: as for :func:`part_bodies`."""
    parts = list(parts)
    got, _notes = part_bodies(board, parts, project_dir=project_dir, progress=progress)
    out: dict[tuple, tuple[BodyShape, bool] | None] = {}
    for rp in parts:
        b = got.get(rp.designator)
        out[keys[rp.designator]] = (None if b is None
                                    else (b, str(rp.side).upper().startswith("B")))
    return out


def preview_from_cache(keys: dict[str, tuple], cache: dict
                       ) -> dict[str, tuple[BodyShape, bool]]:
    """The bodies *cache* holds for *keys* (designator -> key)."""
    return {d: e for d, k in keys.items() if (e := cache.get(k)) is not None}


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
                xyz, tris, rgb = _read_coloured(p)
                xyz = _apply(_model_matrix(rp.step_offset, rp.step_rotate), xyz)
                body = _from_mesh(des, xyz, tris, (cx, cy, rot, bottom),
                                  SOURCE_ASSIGNED, str(p), rgb)
                body.notes = notes
                return body
            except Exception as e:  # noqa: BLE001
                notes.append(f"{des}: the STEP model {p.name} could not be read ({e}); "
                             "its body comes from the design or its package instead.")
        else:
            notes.append(f"{des}: the STEP model {p} is not there; its body comes from the "
                         "design or its package instead.")

    # 2. and 3. The design's own model, else its body records with heights.
    body = _from_design(board, des, records, cx, cy, rot, bottom, design_dir, notes)
    if body is not None:
        body.notes = notes
        return body

    # 3. Or a height entered.
    rec = max(records, key=lambda r: (bool(r.model), r.z_top_mm), default=None)
    outlines = [o for o in map(_record_outline, records) if o is not None]
    outline = shapely.union_all(outlines) if outlines else None
    if getattr(rp, "body_size_mm", None) is not None or (
            rec is not None and rec.source == "kicad footprint" and rp.body_mm is not None):
        # A body size entered is the body; and a KiCad courtyard has a
        # clearance round the body: a package size, when given, is the body.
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


def _from_design(board, des: str, records: list, cx: float, cy: float, rot: float,
                 bottom: bool, design_dir: Path, notes: list[str]) -> BodyShape | None:
    """The body the design gives on its own: its 3D model (a record with a
    model first, then the tallest), else its body records with heights. A
    part may be drawn as several extruded pieces (a chip's two end caps and
    its middle): its body is all of them together."""
    rec = max(records, key=lambda r: (bool(r.model), r.z_top_mm), default=None)
    if rec is not None and rec.model:
        try:
            body = _design_model(board, des, rec, _record_outline(rec), cx, cy, rot, bottom,
                                 design_dir, notes)
        except Exception as e:  # noqa: BLE001
            notes.append(f"{des}: its 3D model {rec.model} could not be read ({e}).")
            body = None
        if body is not None:
            return body
    tall = [r for r in records if r.z_top_mm > 0 and _record_outline(r) is not None]
    if tall:
        outline = shapely.union_all([_record_outline(r) for r in tall])
        # Gerber X3 gives a height but no standoff.
        return _box(des, outline, min(r.z_bottom_mm for r in tall),
                    max(r.z_top_mm for r in tall), SOURCE_RECORD,
                    gap_assumed=any(r.source == "gerber X3" for r in tall))
    return None


def design_body(board, designator: str, *, design_dir: Path | None = None
                ) -> tuple[BodyShape | None, list[str]]:
    """``(body, notes)``: the body *designator* has from the design alone
    (its 3D model or 3D body), whatever is entered for it. None when the
    design gives none; *notes* then say why a model it names was not used.
    With such a body, a height and standoff entered are not used."""
    x = board.extract
    ci = next((i for i, c in enumerate(x.pcb_components) if c.designator == designator), None)
    if ci is None:
        return None, []
    records = [b for b in x.component_bodies if b.component_index == ci]
    if not records:
        return None, []
    comp = x.pcb_components[ci]
    bottom = str(comp.layer_name).upper().startswith("B")
    notes: list[str] = []
    body = _from_design(board, designator, records, comp.center.x, comp.center.y,
                        comp.rotation_deg, bottom, Path(x.pcbdoc_path).parent, notes)
    if body is not None:
        body.bottom = bottom
    return body, notes


def _record_outline(rec) -> BaseGeometry | None:
    if len(rec.outline) < 3:
        return None
    poly = shapely.Polygon([(q.x, q.y) for q in rec.outline]).buffer(0)
    return None if poly.is_empty else poly


def _package_outline(board, ci: int, rp) -> BaseGeometry | None:
    from fyta.thermal.build import part_shapes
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
    xyz, tris, rgb = _read_coloured(src)
    if rec.source.startswith("altium") and len(xf) >= 7:
        # Altium: the model's own rotation, its lift, then its turn and
        # position on the board, all already in board terms. A bottom-side
        # body is stored as the part turned over about the board's x axis
        # and seen through the board, so the model is rotated as stored and
        # then mirrored in y. Mirroring in x before the rotation agrees only
        # for a model turned a quarter about z: any other is drawn half a
        # turn round (an upright connector facing into the board), and one
        # whose origin is far from its body is drawn far from its part.
        x2, y2, dz, rx, ry, rz, r2 = xf[:7]
        xyz = _apply(_model_matrix((0.0, 0.0, dz), (rx, ry, rz)), xyz)
        if bottom:
            xyz = xyz * np.array([1.0, -1.0, 1.0])
        body = _from_mesh(des, xyz, tris, (x2, y2, r2, False), SOURCE_DESIGN_MODEL,
                          label, rgb)
        if rec.z_top_mm > 0 and abs(body.z_top_mm - rec.z_top_mm) > 0.25 + 0.1 * rec.z_top_mm:
            # Altium draws the model, so it is kept when it sits where the
            # body record does (the record's height is then just stale).
            fits = (rec_outline is None or body.outline.is_empty
                    or body.outline.intersection(rec_outline).area
                    >= 0.5 * body.outline.union(rec_outline).area)
            if fits:
                notes.append(f"{des}: its 3D model is {body.z_top_mm:.2f} mm tall but its body "
                             f"says {rec.z_top_mm:.2f} mm; the model is used.")
                return body
            notes.append(f"{des}: its 3D model is {body.z_top_mm:.2f} mm tall but its body "
                         f"says {rec.z_top_mm:.2f} mm, and does not sit where the body does; "
                         "the body's extrusion is used.")
            return _box(des, rec_outline, rec.z_bottom_mm, rec.z_top_mm, SOURCE_RECORD,
                        notes=notes)
        return body
    if len(xf) >= 9:
        # KiCad (as its 3D viewer): scale, rotate by minus the angles about
        # z, y, x, then offset, all in the footprint's frame.
        dx, dy, dz, rx, ry, rz, sx, sy, sz = xf[:9]
        xyz = _apply(_model_matrix((dx, dy, dz), (-rx, -ry, -rz), (sx, sy, sz)), xyz)
    return _from_mesh(des, xyz, tris, (cx, cy, rot, bottom), SOURCE_DESIGN_MODEL,
                      label, rgb)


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
