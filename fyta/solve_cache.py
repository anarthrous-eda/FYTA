"""The last solve of a design, saved in its cache folder so that opening the
design again (not from clean) shows it without running again, as FYPA keeps
its ``solve.pkl``.

One file per variant: ``solve_<variant>.pkl.gz`` in
:func:`fyta.board.project_cache_dir`. A project file saved away from the
design (File > Save Project As…) is a version with runs of its own:
``solve_<variant>~<version>.pkl.gz``, ``<version>`` a hash of the project
file's path (:func:`version_tag`). It is gzip holding two pickles: a
header (the keys below, when it was saved, the outside files it read) and
the :class:`fyta.analysis.Analysis`. Opening reads the header first, so a
file that no longer fits costs little.

Two keys decide what opening does with a saved solve:

* the **design key**: the board file and its copper (the copper cache's
  fingerprint), the variant and FYTA's solver code. When it differs the
  saved mesh is not this board's, so the solve is thrown away.
* the **setup key**: what the ``.fyta`` gives the solve (conditions, part
  setups, stackup, plies, placed parts, copper heating) and the parts as resolved from the
  design. When only this differs, or an outside STEP file the solve read
  (part bodies, chassis) has changed, the results are shown marked out of
  date, as if the setup had been edited after the run.

The conduction matrix and the mesh's dense per-triangle arrays stay
out of the file. They are about three quarters of the pickle. A small
budget of sparse region and hole weights can go with the mesh. A new
build checks all mesher inputs before using that mesh, then each weight's
own geometry key.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import logging
import os
import pickle
import re
import struct
import time
import zlib
from contextlib import closing
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Bump when what is saved changes in a way an older file can't be read as.
SCHEMA = 1
_FORMAT = "fyta-solve"
#: gzip level 1: a 26 MB pickle to 6.5 MB in 0.2 s (higher levels gain little).
_COMPRESS_LEVEL = 1
#: Each member is an independent gzip stream. Readers decompress the
#: concatenation as one stream, including files saved before this split.
_BLOCK = 1024 * 1024

_PKG = Path(__file__).resolve().parent
#: Code that does not change a solve's numbers (viewer, report, command line).
_NOT_SOLVER = ("viewer", "report", "autosetup")
_NOT_SOLVER_FILES = ("cli.py", "cli_json.py", "solve_cache.py", "log_buffer.py")


@cache
def code_key() -> str:
    """FYTA's version and the code and data used in a solve. Include the
    optional board extension even in a frozen build without its sources."""
    from fyta import __version__
    h = hashlib.sha1(__version__.encode("utf-8"))
    thermal = _PKG / "thermal"
    files = sorted(p for p in _PKG.rglob("*") if "__pycache__" not in p.parts
                   and (p.suffix in (".py", ".json")
                        or (p.parent == thermal and p.suffix in (".cpp", ".h"))
                        or (p.parent == thermal and p.name.startswith("_board_setup.")
                            and p.suffix in (".pyd", ".so"))))
    for p in files:
        rel = p.relative_to(_PKG)
        if rel.parts[0] in _NOT_SOLVER or (len(rel.parts) == 1 and p.name in _NOT_SOLVER_FILES):
            continue
        try:
            h.update(rel.as_posix().encode("utf-8") + b"\0" + p.read_bytes())
        except OSError:
            pass
    return h.hexdigest()


def variant_name(board) -> str:
    """The variant the board was loaded as ("" for the base design)."""
    v = getattr(board, "variant", None)
    return "" if v is None or v.variant is None else str(v.name)


def design_key(board) -> dict | None:
    """What the saved mesh depends on, or None when the board's file can't
    be read (nothing is saved then)."""
    from fyta.copper import _copper_fingerprint
    fp = _copper_fingerprint(board)
    if fp is None:
        return None
    return {"schema": SCHEMA, "copper": fp, "variant": variant_name(board),
            "code": code_key()}


def _settings_as_solved(ts: dict) -> dict:
    """*ts* as the solve reads it: every setting, a missing one at its
    default (so a sparse dict and the Conditions tab's full one of the same
    values agree), and any key ThermalSettings doesn't know kept as it is."""
    from fyta.settings import ThermalSettings
    known = ThermalSettings.from_dict(ts).to_dict()
    return {**{k: v for k, v in ts.items() if k not in known}, **known}


def setup_key(board, project, normalise: bool = False) -> str:
    """What the solve takes from the setup: the ``.fyta``'s solve inputs and
    the parts as resolved from the design (powers from its parameters too).
    *normalise*: the thermal settings as the solve reads them
    (:func:`_settings_as_solved`), for the window to tell a setup changed
    back from one changed; the saved solves keep the plain key."""
    from fyta.parts import resolve_parts
    doc = {}
    if project is not None:
        ts = project.thermal_settings
        if normalise:
            ts = _settings_as_solved(ts or {})
        doc = {"thermal_settings": ts, "parts": project.parts,
               "stackup_overrides": project.stackup_overrides,
               "ply_materials": project.ply_materials,
               "placed_parts": project.placed_parts}
        if getattr(project, "copper_heat", None):
            doc["copper_heat"] = project.copper_heat
    h = hashlib.sha1(json.dumps(doc, sort_keys=True, default=str).encode("utf-8"))
    parts = resolve_parts(board, project.parts if project is not None else {})
    for p in sorted(parts, key=lambda p: p.designator):
        h.update(repr(p).encode("utf-8"))
    return h.hexdigest()


#: Between the variant and the version in a file name (not in a variant's slug).
_VERSION_SEP = "~"


def version_tag(project_path: str | Path | None) -> str:
    """The file-name tag of a project file saved away from its design: a
    hash of its path. ``""`` for None (the project file beside the design)."""
    if not project_path:
        return ""
    key = str(Path(project_path).resolve()).replace("\\", "/").lower()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def cache_path(cache_dir: str | Path, board, version: str | Path | None = None) -> Path:
    """The saved solve of *board*'s variant; *version* is the project file
    when it is not the one beside the design (see :func:`version_tag`)."""
    return variant_path(cache_dir, variant_name(board), version)


def variant_path(cache_dir: str | Path, variant: str | None,
                 version: str | Path | None = None) -> Path:
    """The file for a named variant, or the base design with no name."""
    v = variant or ""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", v)[:40]
    tag = f"{slug}_{hashlib.sha1(v.encode('utf-8')).hexdigest()[:8]}" if v else "base"
    ver = version_tag(version)
    if ver:
        tag += _VERSION_SEP + ver
    return Path(cache_dir) / f"solve_{tag}.pkl.gz"


def copy_runs(cache_dir: str | Path, from_version: str | Path | None,
              to_version: str | Path | None) -> int:
    """Copy one version's saved solves (every variant's) to another, for a
    project file saved as a new version: the same setup, so the same run.
    Returns how many were copied; a failure is logged, not raised."""
    import shutil
    src_tag, dst_tag = version_tag(from_version), version_tag(to_version)
    if src_tag == dst_tag:
        return 0
    n = 0
    for f in Path(cache_dir).glob("solve_*.pkl.gz"):
        stem = f.name[len("solve_"):-len(".pkl.gz")]
        variant, sep, tag = stem.partition(_VERSION_SEP)
        if (tag if sep else "") != src_tag:
            continue
        name = f"solve_{variant}{_VERSION_SEP + dst_tag if dst_tag else ''}.pkl.gz"
        try:
            shutil.copy2(f, f.with_name(name))
            n += 1
        except OSError as e:
            log.warning("Couldn't copy the saved solve %s (%s).", f.name, e)
    return n


def set_aside_runs(cache_dir: str | Path) -> int:
    """Rename the saved solves (every variant's) of the project file beside
    the design to ``<name>.bak``, for a clean open that set that file aside
    (:func:`fyta.project_file.set_aside_beside`): the next open must not
    bring back a run of the setup that went with it. Versions saved
    elsewhere keep theirs. Returns how many were set aside."""
    n = 0
    for f in Path(cache_dir).glob("solve_*.pkl.gz"):
        if _VERSION_SEP in f.name:
            continue
        try:
            f.replace(f.with_name(f.name + ".bak"))
            n += 1
        except OSError as e:
            log.warning("Couldn't set the saved solve %s aside (%s).", f.name, e)
    return n


def _file_stamp(path: str) -> tuple[str, int, int] | None:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return str(Path(path).resolve()), st.st_mtime_ns, st.st_size


def outside_files(analysis) -> list[tuple[str, int, int]]:
    """The STEP files the solve read, stamped: part bodies' and the chassis'."""
    paths = {b.model for b in (analysis.bodies or {}).values()
             if getattr(b, "model", "") and Path(b.model).is_file()}
    ch = getattr(analysis, "chassis", None)
    if ch is not None and getattr(ch.setup, "file", ""):
        paths.add(ch.setup.file)
    return sorted(s for s in map(_file_stamp, paths) if s is not None)


def _lean(analysis):
    """A copy of *analysis* without the model's rebuildable caches; the
    arrays are shared, not copied."""
    lean = copy.copy(analysis)
    lean.model = copy.copy(analysis.model)
    lean.model._k = None
    lean.model.mesh = copy.copy(analysis.model.mesh)
    lean.model.mesh._cache = analysis.model.mesh.sparse_weights()
    if getattr(getattr(analysis, "air", None), "_factor_token", None) is not None:
        # The numeric factorisation only lives in the current process.
        lean.air = copy.copy(analysis.air)
        lean.air._factor_token = None
    return lean


@dataclass
class Packed:
    """A solve pickled and ready to write (see :func:`pack`)."""
    path: Path
    header: dict
    body: bytes


def pack(analysis, board, setup: str, cache_dir: str | Path,
         version: str | Path | None = None) -> Packed | None:
    """Pickle *analysis* for :func:`write`. Quick (the arrays are copied as
    they are), so it can run before the results are handed on and changed.
    None when the board can't be keyed. *version*: :func:`cache_path`."""
    key = design_key(board)
    if key is None:
        return None
    header = {"format": _FORMAT, "design": key, "setup": setup,
              "files": outside_files(analysis), "saved_at": time.time()}
    body = pickle.dumps(_lean(analysis), protocol=pickle.HIGHEST_PROTOCOL)
    return Packed(cache_path(cache_dir, board, version), header, body)


def _ordered(fn, blocks, workers: int, limit: int):
    """A bounded queue keeps the stream in order and leaves room for the
    viewer. If no further worker can start, finish on the current thread."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    pending = deque()
    blocks = iter(blocks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in blocks:
            try:
                pending.append(pool.submit(fn, part))
            except RuntimeError as e:
                log.info("Continuing the saved solve on one thread (%s).", e)
                while pending:
                    yield pending.popleft().result()
                yield fn(part)
                yield from map(fn, blocks)
                return
            if len(pending) >= limit:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _write_gzip(path: Path, packed: Packed) -> None:
    """Each gzip member can be read independently. The header records
    compressed lengths in file order, including its own. An older reader
    still sees a normal gzip stream containing two pickles."""
    workers = min(8, (os.cpu_count() or 1) - 1, len(packed.body) // _BLOCK)
    if workers >= 2:
        body = memoryview(packed.body)
        starts = range(0, len(body), _BLOCK)
        lengths = bytearray(4 * (1 + len(starts)))

        def header():
            # A fixed-size byte array and level zero reserve the same
            # space before and after the compressed lengths are known.
            data = {**packed.header, "gzip_members": lengths}
            return zlib.compress(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL), 0, wbits=31)

        def compress(part):
            return zlib.compress(part, _COMPRESS_LEVEL, wbits=31)

        parts = (body[i:i + _BLOCK] for i in starts)
        with path.open("wb") as f, closing(_ordered(compress, parts, workers, 2 * workers)) as chunks:
            offset = len(header())
            f.seek(offset)
            struct.pack_into("<I", lengths, 0, offset)
            for i, block in enumerate(chunks, 1):
                struct.pack_into("<I", lengths, 4 * i, len(block))
                f.write(block)
            filled = header()
            if len(filled) == offset:
                f.seek(0)
                f.write(filled)
                return
    with gzip.open(path, "wb", compresslevel=_COMPRESS_LEVEL) as f:
        pickle.dump(packed.header, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.write(packed.body)


def write(packed: Packed) -> bool:
    """Compress and write *packed* (through a temporary file, so a crash
    leaves no half file). A failure is logged, not raised."""
    path = packed.path
    tmp = path.with_name(path.name + ".tmp")
    t0 = time.perf_counter()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_gzip(tmp, packed)
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001 - the next open just solves again
        log.warning("Couldn't save the solve for next time (%s).", e)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    log.info("Saved the solve for next time (%.1f MB, %.1f s).",
             path.stat().st_size / 1e6, time.perf_counter() - t0)
    return True


def save(analysis, board, setup: str, cache_dir: str | Path,
         version: str | Path | None = None) -> bool:
    packed = pack(analysis, board, setup, cache_dir, version)
    return packed is not None and write(packed)


@dataclass
class Restored:
    """A saved solve that fits the design (see :func:`load`)."""
    analysis: Any
    setup: str
    saved_at: float
    files: list[tuple[str, int, int]] = field(default_factory=list)

    def changed_files(self) -> list[str]:
        """The outside files the solve read that have changed or gone since."""
        out = []
        for path, mtime, size in self.files:
            now = _file_stamp(path)
            if now is None or now[1:] != (mtime, size):
                out.append(path)
        return out


class _Blocks(io.RawIOBase):
    """Let pickle fill its own arrays directly from ordered blocks."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.part = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, out):
        if not self.part:
            self.part = memoryview(next(self.blocks, b""))
        n = min(len(out), len(self.part))
        out[:n] = self.part[:n]
        self.part = self.part[n:]
        return n


def _inflate(block: bytes) -> bytes:
    """Require exactly one complete gzip member, including its checksum."""
    member = zlib.decompressobj(wbits=31)
    part = member.decompress(block, _BLOCK + 1)
    if not member.eof or member.unused_data or not 0 < len(part) <= _BLOCK:
        raise ValueError("invalid gzip member in the saved solve")
    return part


def _last_pickle(stream):
    result = pickle.load(stream)
    # A pickle can finish before gzip has checked the last checksum.
    if stream.read(1):
        raise ValueError("unexpected data after the saved solve")
    return result


def _read_body(raw, stream, index):
    if index is None:
        return _last_pickle(stream)
    offset, *lengths = (n for (n,) in struct.iter_unpack("<I", index))
    if (not lengths or min(lengths) < 18 or max(lengths) > max(64, 2 * _BLOCK)
            or offset + sum(lengths) != os.fstat(raw.fileno()).st_size):
        raise ValueError("invalid gzip member lengths in the saved solve")
    workers = min(8, (os.cpu_count() or 1) - 1, len(lengths))
    if workers < 2:
        return _last_pickle(stream)
    # Crossing into the body checks the header member's checksum. The
    # buffered gzip reader may have read ahead, so seek explicitly.
    if not stream.read(1):
        raise EOFError("missing saved solve")
    raw.seek(offset)
    parts = (raw.read(n) for n in lengths)
    with closing(_ordered(_inflate, parts, workers, workers + 1)) as blocks:
        with io.BufferedReader(_Blocks(blocks)) as body:
            return _last_pickle(body)


def load(cache_dir: str | Path, board, version: str | Path | None = None) -> Restored | None:
    """The saved solve for *board* (its variant) and project file *version*
    (:func:`cache_path`), or None when there is none or it was made from
    another board, variant or version of the solver."""
    path = cache_path(cache_dir, board, version)
    if not path.is_file():
        return None
    key = design_key(board)
    if key is None:
        return None
    t0 = time.perf_counter()
    try:
        with path.open("rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as f:
            header = pickle.load(f)
            if not isinstance(header, dict) or header.get("format") != _FORMAT:
                log.info("Saved solve: not a FYTA solve file - ignored.")
                return None
            if header.get("design") != key:
                log.info("Saved solve: the board, variant or solver has changed since - "
                         "not used.")
                return None
            analysis = _read_body(raw, f, header.get("gzip_members"))
        # A power or ambient change can leave the mesh exactly as it was.
        # The next build checks every geometry input and mesher setting.
        from fyta.thermal.build import remember_mesh
        remember_mesh(analysis.model.mesh, restored=True)
    except Exception as e:  # noqa: BLE001 - a bad file is just not used
        log.warning("The saved solve at %s couldn't be read (%s); not used.", path, e)
        return None
    log.info("Read the saved solve (%.1f MB, %.1f s).", path.stat().st_size / 1e6,
             time.perf_counter() - t0)
    return Restored(analysis, str(header.get("setup", "")),
                    float(header.get("saved_at", 0.0)), list(header.get("files") or ()))
