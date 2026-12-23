"""FYPA heat files (``.fyheat``): each part's power and the copper's I²R heat
from a FYPA run, for FYTA to take in.

FYPA writes the file (File > Export > Heat for FYTA…); FYTA never imports
FYPA's code, so the format described in ``docs/developer-guide.md`` ("FYPA
heat files") is the whole contract between the two. A ``.fyheat`` is a zip
holding ``manifest.json``, and ``parts.csv`` and/or ``copper.npz``.

* :func:`read` gives a :class:`HeatFile`: the manifest, the parts' table
  text and the copper (:class:`CopperHeat`), each present only when the file
  has it.
* :func:`parts_table` turns the parts into a :class:`~fyta.importers.tables.Table`
  and the fixed :class:`~fyta.importers.part_data.ColumnMap` it is read by, for
  Import Part Data's review.
* :func:`write_copper` saves the copper alone (with its manifest), the copy
  the project keeps beside itself so the export file can move.
* :func:`design_warnings` compares the file with the design open.

No Qt here: the CLI and tests use it freely.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fyta.importers import part_data as pd
from fyta.importers.tables import Table, parse_text
from fyta.limits import MAX_HEAT_BYTES, TooLargeError, check_zip

FORMAT = "fyheat"
VERSION = 1
SUFFIX = ".fyheat"
FILE_FILTER = "FYPA heat files (*.fyheat);;All files (*)"

MANIFEST = "manifest.json"
PARTS = "parts.csv"
COPPER = "copper.npz"

#: parts.csv's columns, in order, and the part data parameter each is read as
#: (None: shown, not imported).
PART_COLUMNS: tuple[tuple[str, str | None], ...] = (
    ("Designator", pd.DESIGNATOR),
    ("Rail", pd.RAIL),
    ("Voltage (V)", pd.VOLTS),
    ("Current (A)", pd.AMPS),
    ("Output", pd.OUTPUT),
    ("Power (W)", pd.POWER_W),
    ("Kind", None),
    ("Note", None),
)

#: Outline bounds further apart than this (mm) mean the file is not this
#: board, or not in the same place.
BOUNDS_TOLERANCE_MM = 0.5


#: Hears how a long read or write is going: ``(what, done, total)``, steps
#: of the file (its part power, each copper layer, the vias).
Progress = Callable[[str, int, int], None]


class HeatFileError(ValueError):
    """The file is not a ``.fyheat`` this FYTA can read."""


@dataclass
class CopperLayer:
    """One copper layer's solved triangles: corners (M, 3, 2) in mm and each
    triangle's heat (M,) in W."""
    index: int
    layer_id: int
    name: str
    tri_xy: np.ndarray
    tri_w: np.ndarray

    @property
    def total_w(self) -> float:
        return float(np.sum(self.tri_w, dtype=np.float64))


@dataclass
class CopperHeat:
    """The copper's heat: by layer, and the vias (each its position, the
    indices of its first and last copper layer in :attr:`layers`, and its
    heat)."""
    #: Every copper layer the file names, top to bottom: ``(id, name)``.
    layer_table: list[tuple[int, str]]
    layers: list[CopperLayer]
    via_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    via_layers: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    via_w: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    @property
    def planes_w(self) -> float:
        """The heat in the planes and traces (W)."""
        return float(sum(la.total_w for la in self.layers))

    @property
    def vias_w(self) -> float:
        return float(np.sum(self.via_w, dtype=np.float64))

    @property
    def total_w(self) -> float:
        return self.planes_w + self.vias_w


@dataclass
class HeatFile:
    """A ``.fyheat`` as read."""
    path: Path | None
    manifest: dict[str, Any]
    #: parts.csv's text, None when the file has no parts.
    parts_csv: str | None = None
    copper: CopperHeat | None = None

    @property
    def producer(self) -> str:
        return str(self.manifest.get("producer") or "FYPA")

    @property
    def design_name(self) -> str:
        return str((self.manifest.get("design") or {}).get("name") or "")

    @property
    def design_sha256(self) -> str | None:
        v = (self.manifest.get("design") or {}).get("sha256")
        return str(v).lower() if v else None

    @property
    def run(self) -> str:
        return str(self.manifest.get("run") or "")

    @property
    def created(self) -> str:
        return str(self.manifest.get("created") or "")

    @property
    def copper_temperature_c(self) -> float | None:
        return _float(self.manifest.get("copper_temperature_c"))

    @property
    def bounds_mm(self) -> tuple[float, float, float, float] | None:
        b = self.manifest.get("board_bounds_mm")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            return None
        vals = [v for v in (_float(x) for x in b) if v is not None]
        if len(vals) != 4:
            return None
        return (vals[0], vals[1], vals[2], vals[3])

    def total(self, key: str) -> float | None:
        """``totals_w[key]`` (supplies, parts, copper, vias), None when the
        file gives none."""
        return _float((self.manifest.get("totals_w") or {}).get(key))

    @property
    def n_parts(self) -> int:
        """How many parts the parts table names."""
        if not self.parts_csv:
            return 0
        table = parse_text(self.parts_csv)
        return len({r[0].strip().upper() for r in table.rows[1:] if r and r[0].strip()})

    @property
    def parts_w(self) -> float | None:
        """The parts' power: the manifest's total, else worked out from the
        rows (rails in less rails out, and totals)."""
        given = self.total("parts")
        if given is not None or not self.parts_csv:
            return given
        return _parts_sum(parse_text(self.parts_csv))

    def describe(self) -> str:
        """Where the file came from, in a line."""
        bits = [self.producer]
        if self.run:
            bits.append(f"run {self.run}")
        if self.design_name:
            bits.append(self.design_name)
        if self.created:
            bits.append(self.created.replace("T", " ").rstrip("Z"))
        return ", ".join(bits)


def _float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _parts_sum(table: Table) -> float | None:
    if not table.rows:
        return None
    head = [c.strip().lower() for c in table.rows[0]]

    def col(name: str) -> int | None:
        return head.index(name.lower()) if name.lower() in head else None

    iv, ii, io_, ip = (col("Voltage (V)"), col("Current (A)"), col("Output"),
                       col("Power (W)"))
    total = 0.0
    for row in table.rows[1:]:
        def get(i: int | None, row: list[str] = row) -> str:
            return row[i] if i is not None and i < len(row) else ""
        p = _float(get(ip)) if get(ip).strip() else None
        if p is not None:
            total += p
            continue
        v, i = _float(get(iv)), _float(get(ii))
        if v is None or i is None:
            continue
        sign = -1.0 if get(io_).strip().lower() in ("yes", "y", "true", "1") else 1.0
        total += sign * abs(v) * abs(i)
    return total


# --- reading -------------------------------------------------------------------------

def read(path: str | Path, progress: Progress | None = None) -> HeatFile:
    """Read a ``.fyheat``; :class:`HeatFileError` when it is not one this
    FYTA can read. *progress* hears each step."""
    p = Path(path)
    if progress is not None:
        progress(f"Reading {p.name}", 0, 0)
    try:
        data = p.read_bytes()
    except OSError as e:
        raise HeatFileError(f"{p.name}: {e.strerror or e}") from e
    heat = read_bytes(data, name=p.name, progress=progress)
    heat.path = p
    return heat


def read_bytes(data: bytes, *, name: str = "the file",
               progress: Progress | None = None) -> HeatFile:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise HeatFileError(f"{name} is not a FYPA heat file (not a zip).") from e
    with zf:
        _check_unpacked(zf, name)
        names = set(zf.namelist())
        if MANIFEST not in names:
            raise HeatFileError(f"{name} is not a FYPA heat file (no {MANIFEST}).")
        try:
            manifest = json.loads(zf.read(MANIFEST).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise HeatFileError(f"{name}: its {MANIFEST} does not read ({e}).") from e
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise HeatFileError(f"{name} is not a FYPA heat file.")
        try:
            version = int(manifest.get("version", 0))
        except (TypeError, ValueError):
            version = 0
        if version < 1:
            raise HeatFileError(f"{name}: no format version.")
        if version > VERSION:
            raise HeatFileError(
                f"{name} was written in a newer format (version {version}; this FYTA reads "
                f"{VERSION}). Please update FYTA.")
        contents = manifest.get("contents") or {}
        n_layers = len(_layer_table(manifest))
        total = 1 + (n_layers + 2 if contents.get("copper") else 0)
        parts_csv = None
        if contents.get("parts") and PARTS in names:
            if progress is not None:
                progress("Reading the part power", 0, total)
            parts_csv = zf.read(PARTS).decode("utf-8-sig")
        copper = None
        if contents.get("copper") and COPPER in names:
            if progress is not None:
                progress("Unpacking the copper heating", 1, total)
            copper = _read_copper(zf.read(COPPER), manifest, name, progress, total)
    return HeatFile(None, manifest, parts_csv, copper)


def _check_unpacked(zf: zipfile.ZipFile, name: str) -> None:
    try:
        check_zip(zf, MAX_HEAT_BYTES, name)
    except TooLargeError as e:
        raise HeatFileError(f"{e}.") from None


def _layer_table(manifest: dict[str, Any]) -> list[tuple[int, str]]:
    out = []
    for la in manifest.get("layers") or ():
        if not isinstance(la, dict):
            continue
        try:
            lid = int(la.get("id"))
        except (TypeError, ValueError):
            lid = 0
        out.append((lid, str(la.get("name") or "")))
    return out


def _read_copper(blob: bytes, manifest: dict[str, Any], name: str,
                 progress: Progress | None = None, total: int = 0) -> CopperHeat:
    table = _layer_table(manifest)
    try:
        npz = np.load(io.BytesIO(blob), allow_pickle=False)
    except (ValueError, OSError, zipfile.BadZipFile) as e:
        raise HeatFileError(f"{name}: its {COPPER} does not read ({e}).") from e
    with npz:
        _check_unpacked(npz.zip, name)
        keys = set(npz.files)
        layers = []
        for k, (lid, lname) in enumerate(table):
            kx, kw = f"layer{k}_tri_xy", f"layer{k}_tri_w"
            if kx not in keys or kw not in keys:
                continue
            if progress is not None:
                progress(f"Reading the copper heating: {lname or f'layer {k + 1}'}", 2 + k,
                         total)
            xy = np.asarray(npz[kx], dtype=np.float64)
            w = np.asarray(npz[kw], dtype=np.float64)
            if xy.ndim != 3 or xy.shape[1:] != (3, 2) or w.shape != (xy.shape[0],):
                raise HeatFileError(f"{name}: layer {lname or k}'s triangles are not the "
                                    "expected shape.")
            ok = np.isfinite(w) & np.all(np.isfinite(xy), axis=(1, 2))
            layers.append(CopperLayer(k, lid, lname, xy[ok], w[ok]))
        via_xy = np.zeros((0, 2))
        via_layers = np.zeros((0, 2), np.int32)
        via_w = np.zeros(0)
        if {"via_xy", "via_layers", "via_w"} <= keys:
            if progress is not None:
                progress("Reading the copper heating: vias", total - 1, total)
            via_xy = np.asarray(npz["via_xy"], dtype=np.float64).reshape(-1, 2)
            via_layers = np.asarray(npz["via_layers"], dtype=np.int64).reshape(-1, 2)
            via_w = np.asarray(npz["via_w"], dtype=np.float64).ravel()
            if not len(via_xy) == len(via_layers) == len(via_w):
                raise HeatFileError(f"{name}: the via arrays differ in length.")
            ok = np.isfinite(via_w) & np.all(np.isfinite(via_xy), axis=1)
            via_xy, via_layers, via_w = via_xy[ok], via_layers[ok], via_w[ok]
    return CopperHeat(table, layers, via_xy, via_layers, via_w)


# --- the parts -----------------------------------------------------------------------

def parts_table(heat: HeatFile) -> tuple[Table, pd.ColumnMap] | None:
    """The parts as Import Part Data reads them: the table and its fixed
    column map (a row per part and rail; the total checked against the
    rails). None when the file has no parts."""
    if not heat.parts_csv:
        return None
    name = f"Part power in {heat.path.name}" if heat.path is not None else "Part power"
    read = parse_text(heat.parts_csv, name=name)
    if not read.rows:
        return None
    # Only the columns Import Part Data takes: one it does not (Kind, Note)
    # would hold its review back on the Columns step.
    params = {h.lower(): p for h, p in PART_COLUMNS}
    keep = [i for i, text in enumerate(read.rows[0])
            if params.get(text.strip().lower()) is not None]
    table = Table([[row[i] if i < len(row) else "" for i in keep] for row in read.rows],
                  name=name)
    columns = []
    for i, text in enumerate(table.rows[0]):
        param = params[text.strip().lower()]
        unit = {pd.VOLTS: "V", pd.AMPS: "A", pd.POWER_W: "W"}.get(param or "", "")
        columns.append(pd.Column(i, text, param, unit=unit, known=True))
    if not any(c.param == pd.DESIGNATOR for c in columns):
        return None
    cmap = pd.ColumnMap(header_row=0, layout=pd.LAYOUT_ROWS, columns=columns)
    pd.fill_samples(table, cmap)
    return table, cmap


# --- the copy beside the project ------------------------------------------------------

def copper_copy_path(project_path: str | Path) -> Path:
    """Where a project keeps its copy of the copper heat:
    ``<project>.copper.fyheat`` beside the project file."""
    p = Path(project_path)
    return p.with_name(p.stem + ".copper" + SUFFIX)


def write_copper(heat: HeatFile, path: str | Path, progress: Progress | None = None) -> Path:
    """Save *heat*'s copper alone (with its manifest, the parts left out) to
    *path*, atomically. Returns the path. *copper.npz* is stored in the zip
    as it is: it is compressed already, and deflating it again would double
    the time for nothing."""
    if heat.copper is None:
        raise HeatFileError("The file has no copper heating.")
    c = heat.copper
    manifest = dict(heat.manifest)
    manifest["contents"] = {"parts": False, "copper": True}
    if heat.path is not None:
        manifest["copied_from"] = heat.path.name
    arrays: dict[str, np.ndarray] = {}
    for la in c.layers:
        arrays[f"layer{la.index}_tri_xy"] = la.tri_xy.astype(np.float32)
        arrays[f"layer{la.index}_tri_w"] = la.tri_w.astype(np.float32)
    arrays["via_xy"] = c.via_xy.astype(np.float32)
    arrays["via_layers"] = c.via_layers.astype(np.int32)
    arrays["via_w"] = c.via_w.astype(np.float32)
    if progress is not None:
        progress("Compressing the copper heating", 0, 2)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)  # ty: ignore[invalid-argument-type]
    if progress is not None:
        progress("Saving the copper heating beside the project", 1, 2)
    out = Path(path)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(MANIFEST, json.dumps(manifest, indent=2))
        zf.writestr(COPPER, buf.getvalue(), compress_type=zipfile.ZIP_STORED)
    tmp.replace(out)
    return out


# --- does it fit the design? -----------------------------------------------------------

def board_document(board) -> Path | None:
    """The board document *board* was read from (the ``.PcbDoc`` or
    ``.kicad_pcb``), which the file's hash is of; None for other designs."""
    ext = getattr(board, "extract", None)
    p = getattr(ext, "pcbdoc_path", None)
    if p:
        return Path(p)
    p = getattr(board, "path", None)
    if p and Path(p).suffix.lower() in (".pcbdoc", ".kicad_pcb"):
        return Path(p)
    return None


#: Hashes worked out, by (path, size, modified time): the Checklist asks on
#: every refresh, and a board document can be tens of megabytes.
_HASHES: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path) -> str | None:
    """The file's SHA-256 (hex), None when it cannot be read."""
    try:
        st = Path(path).stat()
        key = (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
        if key in _HASHES:
            return _HASHES[key]
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    if len(_HASHES) > 64:
        _HASHES.clear()
    _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def outline_bounds(board) -> tuple[float, float, float, float] | None:
    """The bounds (mm) of *board*'s outline as the design draws it."""
    pts = getattr(getattr(board, "extract", None), "board_outline", None) or ()
    xs = [float(p.x) for p in pts]
    ys = [float(p.y) for p in pts]
    if len(xs) < 3:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def design_warnings(heat: HeatFile, board) -> list[str]:
    """What suggests the file is not of the design open: another board
    document (by its hash, else its name), or an outline elsewhere."""
    out = []
    doc = board_document(board)
    want = heat.design_sha256
    if doc is not None and want:
        got = file_sha256(doc)
        if got is not None and got != want:
            out.append(f"The file was exported from a different version of {doc.name}, "
                       "or another board.")
    elif doc is not None and heat.design_name and \
            Path(heat.design_name).stem.lower() != doc.stem.lower():
        out.append(f"The file was exported from {heat.design_name}, not {doc.name}.")
    b = heat.bounds_mm
    mine = outline_bounds(board)
    if b is not None and mine is not None:
        off = max(abs(a - c) for a, c in zip(mine, b, strict=True))
        if off > BOUNDS_TOLERANCE_MM:
            out.append(f"The board outline in the file is {off:.3g} mm away from this "
                       "board's: its heat may land in the wrong place.")
    return out


__all__ = [
    "COPPER", "FILE_FILTER", "FORMAT", "MANIFEST", "PARTS", "PART_COLUMNS", "SUFFIX",
    "VERSION", "CopperHeat", "CopperLayer", "HeatFile", "HeatFileError", "board_document",
    "copper_copy_path", "design_warnings", "file_sha256", "outline_bounds", "parts_table", "read",
    "read_bytes", "write_copper",
]
