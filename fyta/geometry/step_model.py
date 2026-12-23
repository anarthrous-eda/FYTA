# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c). AGPL-3.0-or-later; see NOTICE.
"""STEP 3D models of part bodies: a triangle mesh in millimetres, and the
body's surface metrics (top / side / bottom area, plan outline, height).

Reading
-------
:func:`read_step` converts a STEP file (a path, or the file's bytes, as Altium
stores embedded models) to GLB with ``cascadio`` (OpenCASCADE's STEP reader
and mesher), then parses the GLB here with numpy + json.

What cascadio 0.1.1 emits (checked against the synthetic models in
``tests/data/step``):

* **Units: metres.** OpenCASCADE converts the STEP file's length unit (mm,
  inch, ...) to millimetres on reading, and the glTF writer scales to metres.
  A 10 mm edge comes out as 0.01, and a 1 inch edge as 0.0254, whatever unit
  the file used. :func:`read_step` multiplies by 1000.
* **Axes: the STEP file's own, Z up.** glTF's convention is Y up, but
  cascadio writes no Z-up to Y-up rotation: a box spanning z 1..3 mm in the
  STEP comes out spanning z 0.001..0.003. So the mesh is returned in the
  STEP's axes unchanged.
* **Assemblies** become a node tree: one mesh per placed part, each node with
  a column-major ``matrix`` (translation in metres, float32 precision, so a
  20 mm offset reads 19.9999996 mm). Every node transform (``matrix`` or
  translation / rotation / scale, through parent chains) is applied here and
  all triangle primitives are merged into one :class:`Mesh`.
* **Tolerances** (``tol_linear``) are in millimetres whatever the file's own
  unit (OpenCASCADE meshes in its mm working unit).
* **Colours** of the STEP's styled items (a solid's colour, and a face's
  own over it) become glTF materials, one primitive per colour, with
  ``baseColorFactor`` in linear light (0.8 comes out as 0.604). They are
  returned per triangle in sRGB (:attr:`Mesh.colors`), as the STEP gave them.
* Unreadable input gives an empty GLB (OpenCASCADE prints its parse error to
  the process's stdout; it is not catchable here), raised as
  :class:`StepReadError`.

Meshes are cached in memory by (sha256 of the file bytes, tolerances), so a
model used by fifty parts is converted once, and on disk under the same key
(with the converter's version), so the next run does not convert it again
(OpenCASCADE takes seconds on a detailed model). Cached meshes' arrays are
read-only.

Conversions run in worker processes: cascadio holds the GIL while it
converts, which stalled the window for each model, and OpenCASCADE's reader
settings are process-wide, so in one process only one model converts at a
time. :func:`read_step` hands a conversion to one long-lived worker and waits;
:func:`prefetch` converts many models at once on a pool of workers before
they are read. A model that crashes its worker is reported as unreadable
instead of taking the application down. Where no process can be started the
conversion runs here.

Placement
---------
:func:`placement_matrix` builds a 4x4 placement (scale, then rotations about
the fixed X / Y / Z axes in a given order, then translation) and
:func:`transform` applies one to a mesh.

Metrics and winding
-------------------
:func:`body_metrics` splits the surface by facing (up / sideways / down) from
each triangle's unit normal. The side area uses ``hypot(n_x, n_y)``, which
does not depend on which way a triangle is wound; only the top / bottom split
does. The winding is made outward per connected piece of the mesh (vertices
welded on a 1e-4 mm grid):

* a piece that is a **closed, consistently wound** surface (every edge shared
  by exactly two triangles, traversed in opposite directions) keeps its
  winding if its signed volume is positive, and is flipped whole if negative
  (an inside-out solid);
* any **other** piece (open, or with mixed winding) has each triangle's normal
  turned to point away from that piece's area-weighted centroid. Right for
  convex bodies (package bodies, cylinders, leads as separate pieces);
  approximate for strongly concave ones. :attr:`BodyMetrics.fallback_area_fraction`
  reports how much of the area this rule decided.

The plan outline is the union of the triangles projected on XY (vertical
triangles dropped; of a closed, consistently wound piece only its up-facing
triangles, which cover the same plan), unioned with Clipper2 (``pyclipr``,
GEOS if that fails) on a 1e-4 mm grid so cracks between faces close, with
slivers under 1e-3 mm^2 removed and simplified by 0.002 mm. About 0.1 s for
20k triangles, 0.4 s for 100k.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from fyta.geometry.deep_stack import simplify
from fyta.limits import MAX_MODEL_BYTES, TooLargeError, check_size

log = logging.getLogger(__name__)

__all__ = [
    "BodyMetrics",
    "Mesh",
    "StepReadError",
    "body_metrics",
    "cache_clear",
    "cache_info",
    "placement_matrix",
    "prefetch",
    "read_step",
    "transform",
]

#: Converted meshes kept in memory (distinct model file + tolerance pairs).
CACHE_SIZE = 256

_M_TO_MM = 1000.0
# Weld grid for the winding analysis and snap grid for the outline union, mm.
_WELD_MM = 1e-4
# Projected triangles smaller than this (mm^2) are vertical: left out of the
# outline union.
_MIN_PROJECTED_AREA_MM2 = 1e-9
# Outline parts and holes smaller than this (mm^2) are slivers.
_SLIVER_AREA_MM2 = 1e-3
# Outline simplification tolerance, mm: well under the default tessellation
# deflection (0.05 mm), so it costs less area than the tessellation does
# (0.01 mm took 0.7 % off a 2 mm radius disc).
_SIMPLIFY_MM = 0.002
# Vertices are rounded to this grid, mm: the GLB holds float32 metres, so a
# 5 mm coordinate reads 4.99999989; 1e-5 mm is far below any model's detail.
_ROUND_MM = 1e-5


class StepReadError(Exception):
    """A STEP model could not be read or held no triangles."""


@dataclass(frozen=True)
class Mesh:
    """A triangle mesh in millimetres, with the model's own colours when it
    has any."""

    vertices: np.ndarray  # (N, 3) float64, mm
    triangles: np.ndarray  # (M, 3) int64 indices into vertices
    #: (M, 3) float32 sRGB 0..1, each triangle's colour from the STEP file
    #: (NaN where its face has none); None when the model has no colours.
    colors: np.ndarray | None = None

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(min xyz, max xyz) of the vertices used by triangles, mm."""
        if len(self.triangles) == 0:
            raise ValueError("empty mesh has no bounds")
        used = self.vertices[np.unique(self.triangles)]
        return used.min(axis=0), used.max(axis=0)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

_cache: OrderedDict[tuple[str, float, float], Mesh] = OrderedDict()
_cache_lock = threading.Lock()
# OpenCASCADE's STEP reader is serialised: its message and unit settings are
# process-wide.
_convert_lock = threading.Lock()
_stats = {"hits": 0, "misses": 0}


def cache_info() -> dict[str, int]:
    """Cache counters: ``hits``, ``misses`` (= conversions run) and ``size``."""
    with _cache_lock:
        return {**_stats, "size": len(_cache)}


def cache_clear() -> None:
    """Empty the mesh cache and reset its counters."""
    with _cache_lock:
        _cache.clear()
        _stats["hits"] = _stats["misses"] = 0


def _source(source: str | Path | bytes) -> tuple[bytes, str]:
    """``(the model's bytes, a label for messages)``."""
    if isinstance(source, bytes | bytearray | memoryview):
        return bytes(source), "STEP data"
    path = Path(source)
    try:
        check_size(path, MAX_MODEL_BYTES)
        return path.read_bytes(), str(path)
    except (OSError, TooLargeError) as e:
        raise StepReadError(f"cannot read STEP file {path}: {e}") from e


def _key(data: bytes, linear_deflection_mm: float,
         angular_deflection_rad: float) -> tuple[str, float, float]:
    return (hashlib.sha256(data).hexdigest(), float(linear_deflection_mm),
            float(angular_deflection_rad))


def _keep(key: tuple[str, float, float], mesh: Mesh) -> None:
    with _cache_lock:
        _cache[key] = mesh
        _cache.move_to_end(key)
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)


def read_step(
    source: str | Path | bytes,
    *,
    linear_deflection_mm: float = 0.05,
    angular_deflection_rad: float = 0.5,
) -> Mesh:
    """Read a STEP model to a triangle mesh in mm, in the STEP file's axes.

    ``source`` is a path to the file or the file's bytes. The tessellation
    deflects at most ``linear_deflection_mm`` from curved faces (mm, whatever
    the file's unit) and ``angular_deflection_rad`` between adjacent facets.
    Raises :class:`StepReadError` if the input is not a readable STEP model
    or holds no triangles.
    """
    data, label = _source(source)
    if not (linear_deflection_mm > 0 and angular_deflection_rad > 0):
        raise ValueError("deflection tolerances must be positive")
    if not data.strip():
        raise StepReadError(f"{label} is empty")

    key = _key(data, linear_deflection_mm, angular_deflection_rad)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            _stats["hits"] += 1
            return hit

    mesh = _disk_get(key)
    if mesh is None:
        mesh = _convert(data, label, linear_deflection_mm, angular_deflection_rad)
        _disk_put(key, mesh)

    with _cache_lock:
        _stats["misses"] += 1
    _keep(key, mesh)
    return mesh


def prefetch(
    sources: Iterable[str | Path | bytes],
    *,
    linear_deflection_mm: float = 0.05,
    angular_deflection_rad: float = 0.5,
    workers: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Convert the models among *sources* (paths or bytes, repeats allowed)
    that are cached neither in memory nor on disk, several at once on worker
    processes, so the :func:`read_step` calls that follow find them cached.
    Returns how many were converted. A model that cannot be read is left for
    :func:`read_step` to report; fewer than two to convert are left to it
    too (starting a pool would take longer).

    ``on_progress(finished, total)`` is called on the calling thread once
    the pool starts (``finished`` 0) and as each conversion ends, failed
    ones included. An exception it raises stops the prefetch: conversions
    not yet started are cancelled, the running ones are waited for, and the
    exception propagates."""
    todo: dict[tuple[str, float, float], tuple[bytes, str]] = {}
    seen: set = set()
    for src in sources:
        ident = id(src) if isinstance(src, bytes | bytearray | memoryview) else str(src)
        if ident in seen:
            continue
        seen.add(ident)
        try:
            data, label = _source(src)
        except StepReadError:
            continue
        if not _is_step(data):
            continue
        key = _key(data, linear_deflection_mm, angular_deflection_rad)
        if key in todo:
            continue
        with _cache_lock:
            if key in _cache:
                continue
        path = _disk_path(key)
        if path is not None and path.is_file():
            continue
        todo[key] = (data, label)
    if len(todo) < 2:
        return 0
    import concurrent.futures
    import multiprocessing
    n = min(len(todo), workers or _prefetch_workers())
    try:
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=n, mp_context=multiprocessing.get_context("spawn"))
    except Exception:  # noqa: BLE001 - read_step converts them one by one
        log.debug("No STEP converter pool", exc_info=True)
        return 0
    done = finished = 0
    try:
        if on_progress is not None:
            on_progress(0, len(todo))
        # Largest first, so the longest conversion starts earliest.
        order = sorted(todo, key=lambda k: -len(todo[k][0]))
        futures = {pool.submit(_convert_arrays, *todo[k], linear_deflection_mm,
                               angular_deflection_rad): k for k in order}
        for f in _finished(futures, lambda: on_progress is not None
                           and on_progress(finished, len(todo))):
            finished += 1
            try:
                arrays = f.result()
            except Exception:  # noqa: BLE001 - unreadable, or the pool broke
                arrays = None
            if arrays is not None:
                key = futures[f]
                mesh = _mesh(*arrays)
                _disk_put(key, mesh)
                _keep(key, mesh)
                done += 1
            if on_progress is not None:
                on_progress(finished, len(todo))
    except BaseException:
        _end(pool)
        raise
    if finished < len(futures):
        log.warning("A 3D model took more than %.0f s to convert", CONVERT_TIMEOUT_S)
        _too_slow.update(k for f, k in futures.items() if f.running())
        _end(pool)
    else:
        pool.shutdown(wait=True)
    return done


def _finished(futures, tick) -> Iterator:
    """Each future as it finishes. ``tick`` is called while there is none, so
    that a cancel is seen; the end comes early when none finishes in time."""
    import concurrent.futures

    left = set(futures)
    since = time.monotonic()
    while left and time.monotonic() - since < CONVERT_TIMEOUT_S:
        done, left = concurrent.futures.wait(
            left, timeout=0.5, return_when=concurrent.futures.FIRST_COMPLETED)
        if done:
            since = time.monotonic()
        yield from done
        if not done:
            tick()


def _prefetch_workers() -> int:
    """Worker processes for :func:`prefetch`: each holds its own
    OpenCASCADE, so a few, leaving a core for the window."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


#: Bump when the conversion or its rounding changes, so old files are not read.
#: 2: triangle colours.
_DISK_SCHEMA = 2


@functools.cache
def _converter_version() -> str:
    """cascadio's version (looked up once: a metadata scan per model read
    was most of a cached read's time)."""
    from importlib.metadata import version
    try:
        return version("cascadio")
    except Exception:  # noqa: BLE001 - not installed: nothing to convert with
        return "none"


def _disk_path(key: tuple[str, float, float]) -> Path | None:
    try:
        from fyta.board import _writable_cache_root
        conv = _converter_version()
        name = f"{key[0]}_{key[1]:g}_{key[2]:g}_{conv}_{_DISK_SCHEMA}.npz"
        return _writable_cache_root() / "step-meshes" / name
    except Exception:  # noqa: BLE001 - a cache, never a failure
        log.debug("No STEP mesh cache folder", exc_info=True)
        return None


def _disk_get(key: tuple[str, float, float]) -> Mesh | None:
    path = _disk_path(key)
    if path is None or not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            v = np.array(z["vertices"], dtype=np.float64)
            t = np.array(z["triangles"])
            c = np.array(z["colors"], dtype=np.float32) if "colors" in z.files else None
        for a in (v, t, c):
            if a is not None:
                a.setflags(write=False)
        return Mesh(vertices=v, triangles=t, colors=c)
    except Exception:  # noqa: BLE001 - a damaged file is converted again
        log.debug("Unreadable STEP mesh cache %s", path, exc_info=True)
        return None


def _disk_put(key: tuple[str, float, float], mesh: Mesh) -> None:
    path = _disk_path(key)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        with open(tmp, "wb") as f:
            if mesh.colors is None:
                np.savez(f, vertices=mesh.vertices, triangles=mesh.triangles)
            else:
                np.savez(f, vertices=mesh.vertices, triangles=mesh.triangles,
                         colors=mesh.colors)
        os.replace(tmp, path)
    except OSError:
        log.debug("Could not write the STEP mesh cache %s", path, exc_info=True)


def _is_step(data: bytes) -> bool:
    return data.lstrip()[:12].upper().startswith(b"ISO-10303-21")


#: The long-lived worker process :func:`_convert` hands conversions to
#: (started on first use), or None.
_converter = None
_converter_lock = threading.Lock()
#: Set when no worker process could be started: convert here from then on.
_no_converter = False
#: Seconds one model may take. A whole connector or fan takes a few.
CONVERT_TIMEOUT_S = 300.0
#: Models that took longer: not tried again until FYPA is restarted.
_too_slow: set[tuple[str, float, float]] = set()


def _end(pool) -> None:
    """Stop a pool whose worker is inside OpenCASCADE, which cannot be asked to."""
    workers = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for worker in workers:
        worker.terminate()


def _convert(data: bytes, label: str, tol_linear: float, tol_angular: float) -> Mesh:
    if not _is_step(data):
        raise StepReadError(f"{label} is not a STEP file (no ISO-10303-21 header)")
    key = _key(data, tol_linear, tol_angular)
    if key in _too_slow:
        raise StepReadError(f"{label} takes too long to convert")
    try:
        arrays = _convert_in_worker(data, label, tol_linear, tol_angular)
    except TimeoutError:
        _too_slow.add(key)
        raise StepReadError(f"{label} takes too long to convert") from None
    if arrays is None:
        with _convert_lock:
            arrays = _convert_arrays(data, label, tol_linear, tol_angular)
    return _mesh(*arrays)


def _converter_pool():
    """The worker process for :func:`_convert`, or None when none can be started."""
    global _converter, _no_converter
    with _converter_lock:
        if _converter is None and not _no_converter:
            import concurrent.futures
            import multiprocessing
            try:
                _converter = concurrent.futures.ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn"))
            except Exception:  # noqa: BLE001 - convert in this process instead
                log.debug("No STEP converter process", exc_info=True)
                _no_converter = True
            else:
                # Stopped before the interpreter tears its modules down: left
                # to the garbage collector then, the pool's clean-up fails.
                import atexit
                atexit.register(_stop_converter)
        return _converter


def _stop_converter() -> None:
    global _converter
    with _converter_lock:
        pool, _converter = _converter, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


def _drop_converter(pool) -> None:
    global _converter
    with _converter_lock:
        if _converter is pool:
            _converter = None
    pool.shutdown(wait=False, cancel_futures=True)


def _convert_in_worker(data: bytes, label: str, tol_linear: float, tol_angular: float
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """:func:`_convert_arrays` on the worker process (None: none could be
    started). A worker that dies is replaced and the model tried once more,
    since another model being converted may have been the one that killed
    it; a model that kills the second as well is unreadable."""
    from concurrent.futures.process import BrokenProcessPool
    for attempt in (1, 2):
        pool = _converter_pool()
        if pool is None:
            return None
        try:
            job = pool.submit(_convert_arrays, data, label, tol_linear, tol_angular)
        except BrokenProcessPool:
            _drop_converter(pool)
            continue
        except RuntimeError:
            # Shut down: the application closing, or a pool another thread
            # dropped meanwhile.
            continue
        try:
            waited = 0.0
            while True:
                try:
                    return job.result(timeout=1.0)
                except TimeoutError:
                    if job.done():  # finished just now
                        return job.result()
                    # Another model may be ahead of this one.
                    waited += 1.0 if job.running() else 0.0
                    if waited >= CONVERT_TIMEOUT_S:
                        _end(pool)
                        _drop_converter(pool)
                        raise
        except BrokenProcessPool:
            _drop_converter(pool)
            if attempt == 2:
                raise StepReadError(f"{label}: the STEP converter stopped while reading it "
                                    "(the model may be damaged)") from None
    return None


def _mesh(vertices: np.ndarray, triangles: np.ndarray, colors: np.ndarray | None) -> Mesh:
    for a in (vertices, triangles, colors):
        if a is not None:
            a.setflags(write=False)
    return Mesh(vertices=vertices, triangles=triangles, colors=colors)


def _convert_arrays(data: bytes, label: str, tol_linear: float, tol_angular: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``(vertices mm, triangles, colours or None)`` of a STEP model, by
    cascadio. Runs on a worker process (see the module doc)."""
    import cascadio

    try:
        glb = cascadio.load(
            data,
            file_type="step",
            tol_linear=float(tol_linear),
            tol_angular=float(tol_angular),
            merge_primitives=True,
        )
    except Exception as e:  # the extension's own errors
        raise StepReadError(f"cannot convert {label}: {e}") from e
    if not glb:
        raise StepReadError(f"{label} could not be read as a STEP model")
    try:
        vertices, triangles, colors = _glb_mesh(glb)
    except (ValueError, KeyError, IndexError, TypeError, struct.error) as e:
        raise StepReadError(f"{label}: unexpected mesh data from the converter: {e}") from e
    if len(triangles) == 0:
        raise StepReadError(f"{label} holds no solid or surface geometry")
    vertices = np.round(vertices * (_M_TO_MM / _ROUND_MM)) * _ROUND_MM
    if colors is not None and np.isnan(colors).all():
        colors = None
    return vertices, triangles, colors


# --------------------------------------------------------------------------
# GLB parsing
# --------------------------------------------------------------------------

_GLB_MAGIC = 0x46546C67  # "glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _glb_chunks(glb: bytes) -> tuple[dict, bytes]:
    magic, version, length = struct.unpack_from("<III", glb, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError("not a glTF 2 binary")
    doc: dict | None = None
    binary = b""
    off = 12
    end = min(length, len(glb))
    while off + 8 <= end:
        clen, ctype = struct.unpack_from("<II", glb, off)
        chunk = glb[off + 8 : off + 8 + clen]
        if ctype == _CHUNK_JSON:
            doc = json.loads(chunk)
        elif ctype == _CHUNK_BIN and not binary:
            binary = bytes(chunk)
        off += 8 + clen
    if doc is None:
        raise ValueError("GLB has no JSON chunk")
    return doc, binary


def _accessor(doc: dict, binary: bytes, index: int) -> np.ndarray:
    """An accessor's data as a (count, components) array."""
    acc = doc["accessors"][index]
    if "sparse" in acc:
        raise ValueError("sparse accessors are not supported")
    dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    ncomp = _TYPE_SIZES[acc["type"]]
    count = int(acc["count"])
    if "bufferView" not in acc:
        return np.zeros((count, ncomp), dtype=dtype)
    view = doc["bufferViews"][acc["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("external buffers are not supported")
    offset = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride", 0)) or dtype.itemsize * ncomp
    if count == 0:
        return np.zeros((0, ncomp), dtype=dtype)
    needed = offset + stride * (count - 1) + dtype.itemsize * ncomp
    if needed > len(binary):
        raise ValueError("accessor runs past the binary chunk")
    arr = np.ndarray(
        (count, ncomp), dtype=dtype, buffer=binary, offset=offset,
        strides=(stride, dtype.itemsize),
    )
    return np.array(arr)  # copy out of the GLB bytes


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T  # column-major
    m = np.eye(4)
    if "scale" in node:
        m = np.diag([*map(float, node["scale"]), 1.0]) @ m
    if "rotation" in node:
        x, y, z, w = map(float, node["rotation"])
        r = np.eye(4)
        r[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        m = r @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = [float(v) for v in node["translation"]]
        m = t @ m
    return m


def _primitive_triangles(doc: dict, binary: bytes, prim: dict) -> tuple[np.ndarray, np.ndarray]:
    mode = prim.get("mode", 4)
    pos = _accessor(doc, binary, prim["attributes"]["POSITION"]).astype(np.float64)
    if "indices" in prim:
        idx = _accessor(doc, binary, prim["indices"]).reshape(-1).astype(np.int64)
    else:
        idx = np.arange(len(pos), dtype=np.int64)
    if mode == 4:  # TRIANGLES
        tri = idx[: len(idx) // 3 * 3].reshape(-1, 3)
    elif mode == 5:  # TRIANGLE_STRIP
        n = max(len(idx) - 2, 0)
        k = np.arange(n)
        a, b, c = idx[k], idx[k + 1], idx[k + 2]
        odd = (k % 2) == 1
        a, b = np.where(odd, b, a), np.where(odd, a, b)
        tri = np.stack([a, b, c], axis=1)
    elif mode == 6:  # TRIANGLE_FAN
        n = max(len(idx) - 2, 0)
        k = np.arange(n)
        tri = np.stack([np.full(n, idx[0] if len(idx) else 0), idx[k + 1], idx[k + 2]], axis=1)
    else:  # points / lines: no surface
        tri = np.zeros((0, 3), dtype=np.int64)
    if len(tri) and (tri.min() < 0 or tri.max() >= len(pos)):
        raise ValueError("triangle index out of range")
    return pos, tri.astype(np.int64)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """glTF's linear-light colour components to sRGB, 0..1."""
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _material_rgb(doc: dict) -> list[np.ndarray | None]:
    """Each material's base colour in sRGB (None without one)."""
    out: list[np.ndarray | None] = []
    for mat in doc.get("materials", []):
        f = (mat.get("pbrMetallicRoughness") or {}).get("baseColorFactor")
        try:
            out.append(_linear_to_srgb(np.asarray(f, dtype=np.float64)[:3])
                       if f is not None and len(f) >= 3 else None)
        except (TypeError, ValueError):
            out.append(None)
    return out


def _glb_triangles(glb: bytes) -> tuple[np.ndarray, np.ndarray]:
    """All triangles of the GLB's scene, in its world frame (glTF units)."""
    v, t, _c = _glb_mesh(glb)
    return v, t


def _glb_mesh(glb: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """All triangles of the GLB's scene, in its world frame (glTF units), and
    each one's material colour in sRGB (NaN without one; None when no
    triangle has one)."""
    doc, binary = _glb_chunks(glb)
    mat_rgb = _material_rgb(doc)
    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])
    scenes = doc.get("scenes", [])
    if scenes:
        roots = list(scenes[doc.get("scene", 0)].get("nodes", []))
    else:  # no scene: every node that is nobody's child
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]

    verts: list[np.ndarray] = []
    tris: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    coloured = False
    base = 0
    prim_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    stack = [(i, np.eye(4), 0) for i in roots]
    while stack:
        ni, parent, depth = stack.pop()
        if depth > 1000:
            raise ValueError("node tree too deep (cycle?)")
        node = nodes[ni]
        world = parent @ _node_matrix(node)
        if "mesh" in node:
            mi = node["mesh"]
            flip = np.linalg.det(world[:3, :3]) < 0
            for pi, prim in enumerate(meshes[mi].get("primitives", [])):
                if (mi, pi) not in prim_cache:
                    prim_cache[(mi, pi)] = _primitive_triangles(doc, binary, prim)
                pos, tri = prim_cache[(mi, pi)]
                if len(tri) == 0:
                    continue
                p = pos @ world[:3, :3].T + world[:3, 3]
                if flip:  # a mirroring node: keep the winding outward
                    tri = tri[:, ::-1]
                verts.append(p)
                tris.append(tri + base)
                base += len(p)
                mat = prim.get("material")
                rgb = (mat_rgb[mat] if isinstance(mat, int) and 0 <= mat < len(mat_rgb)
                       else None)
                coloured = coloured or rgb is not None
                cols.append(np.tile(np.asarray(rgb if rgb is not None else [np.nan] * 3,
                                               dtype=np.float32), (len(tri), 1)))
        stack.extend((c, world, depth + 1) for c in node.get("children", []))
    if not tris:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None
    return (np.concatenate(verts), np.concatenate(tris),
            np.concatenate(cols) if coloured else None)


# --------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------


def _rotation(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    # Snap exact quarter turns so 90 deg rotations stay exact.
    c, s = (float(round(x)) if abs(x - round(x)) < 1e-15 else float(x) for x in (c, s))
    m = np.eye(4)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def placement_matrix(
    *,
    translate: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    rotate_deg: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    order: str = "xyz",
) -> np.ndarray:
    """A 4x4 placement acting on column vectors: ``p' = M @ [x, y, z, 1]``.

    The point is first scaled by ``scale`` (per axis, about the origin), then
    rotated about the **fixed** (world) axes, one axis at a time in ``order``
    (a permutation of ``"xyz"``), by ``rotate_deg`` = (about X, about Y,
    about Z) degrees, each counter-clockwise looking down the axis towards
    the origin (right-handed: +90 about Z takes +X to +Y), then translated
    by ``translate``. So for the default ``order="xyz"``::

        M = T(translate) @ Rz(rz) @ Ry(ry) @ Rx(rx) @ S(scale)

    which is the same as rotating about the body's own (moving) axes in the
    reverse order, z then y then x. To place a model then apply a further
    placement ``P2`` on top of ``P1``, use ``P2 @ P1``.
    """
    order = order.lower()
    if sorted(order) != ["x", "y", "z"]:
        raise ValueError(f"order must be a permutation of 'xyz', not {order!r}")
    angles = dict(zip("xyz", (float(v) for v in rotate_deg), strict=True))
    m = np.diag([*(float(v) for v in scale), 1.0])
    for axis in order:
        m = _rotation(axis, angles[axis]) @ m
    t = np.eye(4)
    t[:3, 3] = [float(v) for v in translate]
    return t @ m


def transform(mesh: Mesh, matrix: np.ndarray) -> Mesh:
    """``mesh`` moved by a 4x4 (or 3x4) placement matrix acting on column vectors.

    A mirroring matrix (negative determinant, e.g. a bottom-side flip)
    reverses the triangles' winding too, so outward faces stay outward.
    The triangles keep their order, so their colours carry over.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape not in ((4, 4), (3, 4)):
        raise ValueError(f"placement matrix must be 4x4 or 3x4, not {m.shape}")
    vertices = mesh.vertices @ m[:3, :3].T + m[:3, 3]
    triangles = np.array(mesh.triangles)
    if np.linalg.det(m[:3, :3]) < 0:
        triangles = triangles[:, ::-1].copy()
    return Mesh(vertices=vertices, triangles=triangles, colors=mesh.colors)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BodyMetrics:
    """Surface metrics of a part body (mm, mm^2), in the mesh's own frame."""

    z_min_mm: float
    z_max_mm: float
    outline: BaseGeometry  # plan (XY) projection: Polygon / MultiPolygon (empty if none)
    top_area_mm2: float  # sum(area * max(n_z, 0)): surface facing up
    side_area_mm2: float  # sum(area * hypot(n_x, n_y)): surface facing sideways
    bottom_area_mm2: float  # sum(area * max(-n_z, 0)): surface facing down
    total_area_mm2: float
    # Share of the area whose facing came from the centroid rule (open or
    # mixed-winding pieces), 0..1. Near 0 for a clean solid model.
    fallback_area_fraction: float = 0.0

    @property
    def height_mm(self) -> float:
        return self.z_max_mm - self.z_min_mm


def _outward_normals(v: np.ndarray, tri: np.ndarray, cross: np.ndarray,
                     area2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-triangle outward sign (+1 / -1) and a mask of centroid-rule triangles.

    ``cross`` is the (unnormalised) cross product per triangle and ``area2``
    its length (twice the area).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Weld coincident vertices (faces carry their own copies of edge vertices).
    q = np.round(v / _WELD_MM).astype(np.int64)
    _, weld = np.unique(q, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    t = weld[tri]
    nv = int(weld.max()) + 1 if len(weld) else 0

    # Connected pieces over welded vertices.
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(nv, nv))
    ncomp, labels = connected_components(graph, directed=False)
    comp = labels[t[:, 0]]

    # Edge consistency: every undirected edge used exactly twice, once each way.
    # Triangles with two welded-equal corners (slivers at sphere poles, seams)
    # take no part: their edges would double up on their neighbours'.
    proper = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    direction = np.where(a < b, 1, -1)
    keep = np.concatenate([proper, proper, proper])
    edge_comp = np.concatenate([comp, comp, comp])
    keys = lo[keep] * nv + hi[keep]
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    dir_sum = np.bincount(inv, weights=direction[keep], minlength=len(uniq))
    bad_edge = (counts != 2) | (dir_sum != 0)
    bad_comp = np.zeros(ncomp, dtype=bool)
    bad_comp[edge_comp[keep][bad_edge[inv]]] = True

    # Signed volume per piece (divergence theorem) for the closed ones.
    signed = np.einsum("ij,ij->i", v[tri[:, 0]], cross) / 6.0
    volume = np.bincount(comp, weights=signed, minlength=ncomp)

    sign = np.where(volume[comp] < 0, -1.0, 1.0)
    fallback = bad_comp[comp]
    if fallback.any():
        # Centroid rule: normal points away from the piece's area centroid.
        centre = v[tri].mean(axis=1)
        w = area2
        cx = np.stack(
            [np.bincount(comp, weights=w * centre[:, k], minlength=ncomp) for k in range(3)],
            axis=1,
        )
        wsum = np.bincount(comp, weights=w, minlength=ncomp)
        cx = cx / np.where(wsum > 0, wsum, 1.0)[:, None]
        away = np.einsum("ij,ij->i", cross, centre - cx[comp])
        sign = np.where(fallback, np.where(away < 0, -1.0, 1.0), sign)
    return sign, fallback


def body_metrics(mesh: Mesh) -> BodyMetrics:
    """Surface metrics and plan outline of a body mesh (see the module notes
    for how the facing of each triangle is decided)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    if len(tri) == 0:
        raise ValueError("body_metrics needs a mesh with triangles")
    p0, p1, p2 = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(cross, axis=1)
    ok = area2 > 0
    area = 0.5 * area2

    sign, fallback = _outward_normals(v, tri, cross, area2)
    n = np.zeros_like(cross)
    n[ok] = cross[ok] / area2[ok, None] * sign[ok, None]
    total = float(area.sum())
    top = float((area * np.maximum(n[:, 2], 0.0)).sum())
    bottom = float((area * np.maximum(-n[:, 2], 0.0)).sum())
    side = float((area * np.hypot(n[:, 0], n[:, 1])).sum())
    fb = float(area[fallback].sum() / total) if total > 0 else 0.0

    lo, hi = mesh.bounds
    return BodyMetrics(
        z_min_mm=float(lo[2]),
        z_max_mm=float(hi[2]),
        # A closed, consistently wound piece projects to the same plan as its
        # up-facing triangles alone (half the union work); other pieces use all.
        outline=_plan_outline(v, tri, cross, fallback | (n[:, 2] > 0)),
        top_area_mm2=top,
        side_area_mm2=side,
        bottom_area_mm2=bottom,
        total_area_mm2=total,
        fallback_area_fraction=fb,
    )


def _plan_outline(v: np.ndarray, tri: np.ndarray, cross: np.ndarray,
                  use: np.ndarray) -> BaseGeometry:
    """Union of the ``use`` triangles projected on XY, cleaned."""
    flat = use & (np.abs(cross[:, 2]) * 0.5 > _MIN_PROJECTED_AREA_MM2)
    if not flat.any():
        return shapely.Polygon()
    xy = np.array(v[tri[flat]][:, :, :2])  # (k, 3, 2)
    # All counter-clockwise, so a non-zero fill unions them (a clockwise
    # triangle would cancel one beneath it).
    cw = cross[flat, 2] < 0
    xy[cw] = xy[cw][:, ::-1]
    try:
        union = _clipper_union(xy)
    except Exception:  # pyclipr missing or failed: GEOS, slower (~0.7 s / 20k)
        rings = np.concatenate([xy, xy[:, :1]], axis=1)  # closed (k, 4, 2)
        union = shapely.union_all(shapely.polygons(rings), grid_size=_WELD_MM)
    return _clean_outline(union)


def _clipper_union(triangles_xy: np.ndarray) -> BaseGeometry:
    """Union of CCW (k, 3, 2) triangles with Clipper2 (pyclipr), on the
    1e-4 mm grid. ~20x faster than ``shapely.union_all`` on many triangles."""
    import pyclipr

    pc = pyclipr.Clipper()
    pc.scaleFactor = round(1.0 / _WELD_MM)
    pc.addPaths(list(triangles_xy), pyclipr.Subject, False)
    tree = pc.executeTree(pyclipr.Union, pyclipr.FillRule.NonZero)
    polys: list[shapely.Polygon] = []

    def walk(node) -> None:
        for child in node.children:
            if child.isHole:
                walk(child)
                continue
            if len(child.polygon) >= 3:
                holes = [h.polygon for h in child.children if h.isHole and len(h.polygon) >= 3]
                polys.append(shapely.Polygon(child.polygon, holes))
            for hole in child.children:  # islands inside its holes
                walk(hole)

    walk(tree)
    if not polys:
        return shapely.Polygon()
    return polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)


def _clean_outline(geom: BaseGeometry) -> BaseGeometry:
    """Drop sliver parts and pinhole holes, simplify slightly, make valid."""
    parts = []
    for poly in shapely.get_parts(geom):
        if not isinstance(poly, shapely.Polygon) or poly.area < _SLIVER_AREA_MM2:
            continue
        holes = [r for r in poly.interiors if shapely.Polygon(r).area >= _SLIVER_AREA_MM2]
        parts.append(shapely.Polygon(poly.exterior, holes))
    if not parts:
        return shapely.Polygon()
    out = shapely.union_all(parts) if len(parts) > 1 else parts[0]
    out = simplify(out, _SIMPLIFY_MM)
    if not out.is_valid:
        out = shapely.make_valid(out)
    return out
