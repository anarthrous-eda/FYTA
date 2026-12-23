# The layer-mapping rules (validate_mapping) and the stackup defaults are
# adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/gerber/import_ui.py
# at commit e37b443, without Qt; the rest is FYTA's. AGPL-3.0-or-later; see NOTICE.
# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c).
"""A Gerber design: the ``.fyta`` file that *is* the design.

A Gerber set has no project file of its own, so (as FYPA does with ``.fypa``)
the FYTA project file is the design: ``source_kind`` ``"gerber"`` and the
``gerber`` section below. :func:`create_gerber_design` writes one;
:func:`load_gerber_extract` reads one into an :class:`ExtractedProject`.

The ``gerber`` section (:data:`GERBER_SCHEMA` 1)::

    {
      "schema": 1,
      "files": ["top.gbr", ...],          # every file picked (relative on disk)
      "roles": [1, 32, -11, ...],         # one role per file, see ROLE_*
      "stackup": [                        # copper layers, top to bottom
        {"layer_id": 1, "name": "TOP", "copper_thickness_mm": 0.035,
         "dielectric_thickness_mm": 1.5}, ...],
      "board_thickness_mm": 1.6,          # as stated on import (information)
      "soldermask_mm": {"top": 0.02, "bottom": 0.02}   # optional (job file)
    }

Roles are FYPA's layer ids: 1 top copper, 32 bottom, 2..31 inner copper,
33 / 34 silk, 37 / 38 solder mask (FYTA), -10 outline (profile), -11 drill, -12 ignored; and FYTA's
-20 / -21 top / bottom component layer (Gerber X3) and -22 the job file.

Classification (:func:`classify_paths`) takes, in order: the job file's
``FilesAttributes``, the file's own X2 ``.FileFunction``, then FYPA's
file-name rules.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fyta.importers.altium.extract import (
    STACK_PLY_COPPER,
    STACK_PLY_DIELECTRIC,
    STACK_PLY_SOLDERMASK,
    ExtractedProject,
    RawStackPly,
)
from fyta.importers.gerber.extract import (
    LAYER_ID_BOTTOM,
    LAYER_ID_DRILL,
    LAYER_ID_IGNORE,
    LAYER_ID_MASK_BOT,
    LAYER_ID_MASK_TOP,
    LAYER_ID_OUTLINE,
    LAYER_ID_SILK_BOT,
    LAYER_ID_SILK_TOP,
    LAYER_ID_TOP,
    MAX_INNER_LAYERS,
    GerberStackupLayer,
    classify_file,
)
from fyta.importers.gerber.jobfile import (
    DEFAULT_BOARD_MM,
    DEFAULT_COPPER_MM,
    JOB_SUFFIX,
    JobFile,
    find_job_file,
    job_stackup_rows,
    read_job_file,
)

log = logging.getLogger(__name__)

GERBER_SCHEMA = 1
SOURCE_KIND = "gerber"

ROLE_TOP = LAYER_ID_TOP
ROLE_BOTTOM = LAYER_ID_BOTTOM
ROLE_OUTLINE = LAYER_ID_OUTLINE
ROLE_DRILL = LAYER_ID_DRILL
ROLE_IGNORE = LAYER_ID_IGNORE
ROLE_SILK_TOP = LAYER_ID_SILK_TOP
ROLE_SILK_BOT = LAYER_ID_SILK_BOT
ROLE_MASK_TOP = LAYER_ID_MASK_TOP
ROLE_MASK_BOT = LAYER_ID_MASK_BOT
ROLE_COMPONENT_TOP = -20
ROLE_COMPONENT_BOT = -21
ROLE_JOB = -22

#: Where a file's role came from (shown in the import dialog).
FROM_JOB = "job file"
FROM_X2 = "X2 file function"
FROM_NAME = "file name"

#: ``(role, label)`` in the order the import dialog offers them.
ROLE_LABELS: list[tuple[int, str]] = (
    [(ROLE_IGNORE, "Ignore"), (ROLE_TOP, "Top")]
    + [(1 + n, f"Inner {n}") for n in range(1, MAX_INNER_LAYERS + 1)]
    + [(ROLE_BOTTOM, "Bottom"),
       (ROLE_SILK_TOP, "Top Silk"), (ROLE_SILK_BOT, "Bottom Silk"),
       (ROLE_MASK_TOP, "Top Mask"), (ROLE_MASK_BOT, "Bottom Mask"),
       (ROLE_OUTLINE, "Outline"), (ROLE_DRILL, "Drill (Excellon or Gerber X2)"),
       (ROLE_COMPONENT_TOP, "Top Components (X3)"),
       (ROLE_COMPONENT_BOT, "Bottom Components (X3)"),
       (ROLE_JOB, "Job file (.gbrjob)")]
)

#: Copper weight presets (label, mm), as FYPA's stackup page.
COPPER_WEIGHTS: list[tuple[str, float]] = [
    ("0.5 oz (0.0175 mm)", 0.0175),
    ("1 oz (0.035 mm)", 0.035),
    ("2 oz (0.070 mm)", 0.070),
]

EXTRACT_CACHE_NAME = "gerber_extract.pkl"
#: Written beside the extract cache whenever the Gerber inputs change; the
#: extract's ``pcbdoc_path`` names it, so caches keyed on that file's
#: size and time (fyta.copper) follow the Gerber files, not the .fyta.
INPUTS_STAMP_NAME = "gerber_inputs.json"
_EXTRACT_CACHE_SCHEMA = 1


def role_label(role: int) -> str:
    for r, label in ROLE_LABELS:
        if r == role:
            return label
    return f"Layer {role}"


def is_copper_role(role: int) -> bool:
    return role == ROLE_TOP or role == ROLE_BOTTOM or 2 <= role <= 31


def order_copper_layer_ids(ids: Iterable[int]) -> list[int]:
    """Top, Inner 1, Inner 2, ..., Bottom."""
    ids = list(ids)
    inner = sorted(i for i in ids if i not in (ROLE_TOP, ROLE_BOTTOM))
    return ([ROLE_TOP] if ROLE_TOP in ids else []) + inner + (
        [ROLE_BOTTOM] if ROLE_BOTTOM in ids else [])


# --- classification ------------------------------------------------------------

@dataclass(frozen=True)
class Classified:
    path: Path
    role: int
    source: str


def classify_paths(paths: Sequence[str | Path]) -> tuple[list[Classified], JobFile | None,
                                                          list[str]]:
    """Each file's best-guess role, the job file read (if one is among the
    paths) and notes."""
    from fyta.importers.gerber.attributes import read_file_function, role_from_file_function

    paths = [Path(p) for p in paths]
    notes: list[str] = []
    job = None
    jp = find_job_file(paths)
    if jp is not None:
        try:
            job = read_job_file(jp)
        except ValueError as e:
            notes.append(str(e))
    ffs = {p: read_file_function(p) for p in paths if p.suffix.lower() != JOB_SUFFIX}
    n_copper = job.layer_count if job is not None else None
    if n_copper is None:
        pos = [int(ff[1][1:]) for ff in ffs.values()
               if ff and ff[0].lower() == "copper" and len(ff) > 1 and ff[1][1:].isdigit()]
        n_copper = max(pos) if pos else None
    out: list[Classified] = []
    for p in paths:
        if p.suffix.lower() == JOB_SUFFIX:
            out.append(Classified(p, ROLE_JOB if p == jp else ROLE_IGNORE, FROM_NAME))
            continue
        role = None
        if job is not None:
            role = role_from_file_function(job.file_function(p), n_copper)
            if role is not None:
                out.append(Classified(p, role, FROM_JOB))
                continue
        role = role_from_file_function(ffs.get(p), n_copper)
        if role is not None:
            out.append(Classified(p, role, FROM_X2))
            continue
        out.append(Classified(p, classify_file(p), FROM_NAME))
    return out, job, notes


# --- mapping rules ----------------------------------------------------------------

@dataclass
class MappingCheck:
    """The outcome of :func:`validate_mapping`. ``problems`` block the
    import; ``notes`` are told to the user but don't."""
    copper: dict[int, Path] = field(default_factory=dict)
    drills: list[Path] = field(default_factory=list)
    outline: Path | None = None
    silk_top: Path | None = None
    silk_bot: Path | None = None
    mask_top: Path | None = None
    mask_bot: Path | None = None
    component_top: Path | None = None
    component_bot: Path | None = None
    job: Path | None = None
    ignored: list[Path] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def ordered_copper(self) -> list[int]:
        return order_copper_layer_ids(self.copper)


def validate_mapping(assignments: Sequence[tuple[Path, int]]) -> MappingCheck:
    """FYPA's rules: at least one file; exactly one Top and one Bottom
    copper file; inner layers numbered from Inner 1 with no gaps; at most
    one outline / silk file per side (extras ignored, with a note). FYTA:
    the same for component layers and the job file."""
    chk = MappingCheck()
    if not assignments:
        chk.problems.append("No files yet. Add the board's Gerber and drill files.")
        return chk
    copper: dict[int, list[Path]] = {}
    single: dict[int, list[Path]] = {}
    for path, role in assignments:
        if role == ROLE_IGNORE:
            chk.ignored.append(path)
        elif role == ROLE_DRILL:
            chk.drills.append(path)
        elif is_copper_role(role):
            copper.setdefault(role, []).append(path)
        else:
            single.setdefault(role, []).append(path)
    if ROLE_TOP not in copper:
        chk.problems.append("No file is set to Top copper.")
    if ROLE_BOTTOM not in copper:
        chk.problems.append("No file is set to Bottom copper.")
    for lid, ps in sorted(copper.items()):
        if len(ps) > 1:
            chk.problems.append(
                f"{role_label(lid)} is set on {len(ps)} files "
                f"({', '.join(p.name for p in ps)}). Each copper layer must come "
                "from a single Gerber.")
    inner = sorted(lid for lid in copper if lid not in (ROLE_TOP, ROLE_BOTTOM))
    if inner:
        expected = list(range(2, 2 + len(inner)))
        if inner != expected:
            chk.problems.append(
                "Inner layers must be numbered from Inner 1 with no gaps. Set: "
                f"{', '.join(role_label(i) for i in inner)}; expected: "
                f"{', '.join(role_label(i) for i in expected)}.")

    def first_only(role: int) -> Path | None:
        ps = single.get(role, [])
        if len(ps) > 1:
            chk.notes.append(f"{len(ps)} files are set to {role_label(role)}. Only the "
                             f"first ({ps[0].name}) is used; the others are ignored.")
            chk.ignored.extend(ps[1:])
        return ps[0] if ps else None

    chk.outline = first_only(ROLE_OUTLINE)
    chk.silk_top = first_only(ROLE_SILK_TOP)
    chk.silk_bot = first_only(ROLE_SILK_BOT)
    chk.mask_top = first_only(ROLE_MASK_TOP)
    chk.mask_bot = first_only(ROLE_MASK_BOT)
    chk.component_top = first_only(ROLE_COMPONENT_TOP)
    chk.component_bot = first_only(ROLE_COMPONENT_BOT)
    chk.job = first_only(ROLE_JOB)
    if not chk.drills and copper:
        chk.notes.append("No drill file: FYTA can't model vias, so heat won't pass "
                         "between copper layers through them.")
    if chk.outline is None and copper:
        chk.notes.append("No outline (profile) file: the board is taken as the "
                         "bounding box of its copper.")
    chk.copper = {lid: ps[0] for lid, ps in copper.items()}
    return chk


# --- stackup ---------------------------------------------------------------------

def default_layer_name(layer_id: int) -> str:
    """FYPA's default name: the role label upper-cased (``INNER_1``)."""
    return role_label(layer_id).upper().replace(" ", "_")


def default_stackup(ordered_ids: Sequence[int], job: JobFile | None = None,
                    board_thickness_mm: float | None = None,
                    copper_mm: float = DEFAULT_COPPER_MM) -> list[GerberStackupLayer]:
    """The stackup to offer: the job file's when its copper count matches,
    else ``copper_mm`` on every layer and the rest of the board thickness
    split evenly across the gaps (FYPA's default)."""
    ids = list(ordered_ids)
    rows = job_stackup_rows(job, len(ids)) if job is not None else []
    if rows:
        return [GerberStackupLayer(layer_id=lid, name=name or default_layer_name(lid),
                                   copper_thickness_mm=cu,
                                   dielectric_thickness_mm=below if i + 1 < len(ids) else 0.0)
                for i, (lid, (name, cu, below)) in enumerate(zip(ids, rows, strict=True))]
    total = board_thickness_mm or (job.board_thickness_mm if job else None) or DEFAULT_BOARD_MM
    n = len(ids)
    gap = max(0.0, total - copper_mm * n) / (n - 1) if n > 1 else 0.0
    return [GerberStackupLayer(layer_id=lid, name=default_layer_name(lid),
                               copper_thickness_mm=copper_mm,
                               dielectric_thickness_mm=gap if i + 1 < n else 0.0)
            for i, lid in enumerate(ids)]


def _stackup_rows(stackup: Iterable[GerberStackupLayer | Mapping[str, Any]]
                  ) -> list[GerberStackupLayer]:
    out = []
    for s in stackup:
        if isinstance(s, GerberStackupLayer):
            out.append(s)
        else:
            out.append(GerberStackupLayer(
                layer_id=int(s["layer_id"]), name=str(s.get("name") or ""),
                copper_thickness_mm=float(s.get("copper_thickness_mm", DEFAULT_COPPER_MM)),
                dielectric_thickness_mm=float(s.get("dielectric_thickness_mm", 0.0))))
    return out


def stack_plies(stackup: Sequence[GerberStackupLayer],
                soldermask_mm: Mapping[str, float] | None = None) -> tuple[RawStackPly, ...]:
    """The ply-by-ply stack: copper and the dielectric between, with the
    soldermask over the outer layers when its thickness is known."""
    sm = soldermask_mm or {}
    out: list[RawStackPly] = []
    if (sm.get("top") or 0.0) > 0:
        out.append(RawStackPly(name="Top Solder", kind=STACK_PLY_SOLDERMASK,
                               thickness_mm=float(sm["top"])))
    for i, s in enumerate(stackup):
        out.append(RawStackPly(name=s.name, kind=STACK_PLY_COPPER,
                               thickness_mm=s.copper_thickness_mm, layer_id=s.layer_id))
        if i + 1 < len(stackup):
            out.append(RawStackPly(name=f"Dielectric {i + 1}", kind=STACK_PLY_DIELECTRIC,
                                   thickness_mm=s.dielectric_thickness_mm))
    if (sm.get("bottom") or 0.0) > 0:
        out.append(RawStackPly(name="Bottom Solder", kind=STACK_PLY_SOLDERMASK,
                               thickness_mm=float(sm["bottom"])))
    return tuple(out)


# --- the design file ---------------------------------------------------------

def _assignments(files: Sequence[Path],
                 layer_assignments: Mapping[str | Path, int] | Sequence[int] | None
                 ) -> list[tuple[Path, int]]:
    if layer_assignments is not None and not isinstance(layer_assignments, Mapping):
        roles = [int(r) for r in layer_assignments]
        if len(roles) != len(files):
            raise ValueError("layer_assignments has one role per file")
        return list(zip(files, roles, strict=True))
    guessed = {c.path: c.role for c in classify_paths(files)[0]}
    given: dict[str, int] = {}
    for k, v in (layer_assignments or {}).items():
        given[str(Path(k).resolve()).lower()] = int(v)
        given.setdefault(Path(k).name.lower(), int(v))
    out = []
    for f in files:
        role = given.get(str(f.resolve()).lower(), given.get(f.name.lower()))
        out.append((f, guessed[f] if role is None else role))
    return out


def gerber_section(files: Sequence[str | Path], *,
                   layer_assignments: Mapping[str | Path, int] | Sequence[int] | None = None,
                   stackup: Iterable[GerberStackupLayer | Mapping[str, Any]] | None = None,
                   board_thickness_mm: float | None = None,
                   soldermask_mm: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The ``gerber`` section for a set of files. Roles not given are
    classified; a stackup not given comes from the job file or the
    defaults. Raises ``ValueError`` when the mapping has problems."""
    paths = [Path(f).resolve() for f in files]
    pairs = _assignments(paths, layer_assignments)
    chk = validate_mapping(pairs)
    if not chk.ok:
        raise ValueError("; ".join(chk.problems))
    job = None
    if chk.job is not None:
        try:
            job = read_job_file(chk.job)
        except ValueError as e:
            log.warning("%s", e)
    ordered = chk.ordered_copper
    rows = (_stackup_rows(stackup) if stackup is not None
            else default_stackup(ordered, job, board_thickness_mm))
    by_id = {r.layer_id: r for r in rows}
    missing = [role_label(i) for i in ordered if i not in by_id]
    if missing:
        raise ValueError(f"The stackup has no row for {', '.join(missing)}.")
    rows = [by_id[i] for i in ordered]
    if soldermask_mm is None and job is not None:
        soldermask_mm = {k: v for k, v in (("top", job.soldermask_top_mm),
                                           ("bottom", job.soldermask_bottom_mm)) if v}
    total = board_thickness_mm or (job.board_thickness_mm if job else None) or sum(
        r.copper_thickness_mm + r.dielectric_thickness_mm for r in rows)
    g: dict[str, Any] = {
        "schema": GERBER_SCHEMA,
        "files": [str(p) for p, _r in pairs],
        "roles": [int(r) for _p, r in pairs],
        "stackup": [{"layer_id": r.layer_id, "name": r.name or default_layer_name(r.layer_id),
                     "copper_thickness_mm": float(r.copper_thickness_mm),
                     "dielectric_thickness_mm": float(r.dielectric_thickness_mm)}
                    for r in rows],
        "board_thickness_mm": float(total),
    }
    if soldermask_mm:
        g["soldermask_mm"] = {k: float(v) for k, v in soldermask_mm.items() if v}
    return g


def create_gerber_design(files: Sequence[str | Path], out_path: str | Path, *,
                         layer_assignments: Mapping[str | Path, int] | Sequence[int]
                         | None = None,
                         stackup: Iterable[GerberStackupLayer | Mapping[str, Any]]
                         | None = None,
                         board_thickness_mm: float | None = None,
                         soldermask_mm: Mapping[str, float] | None = None) -> Path:
    """Write a Gerber design (``.fyta``) for ``files`` and return its path.

    ``layer_assignments`` maps a file (path or name) to its role, or gives
    one role per file; files left out are classified (job file, X2 file
    function, name). ``stackup`` is one row per copper layer
    (:class:`GerberStackupLayer` or its dict); left out, it comes from the
    job file or the defaults. An existing Gerber design at ``out_path``
    keeps its part setups and settings; only its Gerber section changes."""
    g = gerber_section(files, layer_assignments=layer_assignments, stackup=stackup,
                       board_thickness_mm=board_thickness_mm, soldermask_mm=soldermask_mm)
    return save_gerber_design(out_path, g)


def design_path_for(out_path: str | Path) -> Path:
    """``out_path`` with the design-file suffix (``.fyta``)."""
    from fyta.project_file import PROJECT_FILE_SUFFIX
    out = Path(out_path)
    return out if out.suffix.lower() == PROJECT_FILE_SUFFIX else \
        out.with_suffix(PROJECT_FILE_SUFFIX)


def save_gerber_design(out_path: str | Path, g: Mapping[str, Any]) -> Path:
    """Write the ``gerber`` section ``g`` (:func:`gerber_section`) as the
    Gerber design at ``out_path`` and return its path. An existing Gerber
    design there keeps everything but its Gerber section; another design's
    project file there is refused (``ValueError``)."""
    from fyta.project_file import ProjectFile

    out = design_path_for(out_path)
    pf = None
    if out.is_file():
        try:
            pf = ProjectFile.load(out, allow_shares=True)     # written over
        except (OSError, ValueError):
            pf = None
        if pf is not None and pf.source_kind != SOURCE_KIND:
            raise ValueError(f"{out.name} is the project file of another design; "
                             "choose another name for the Gerber design.")
    if pf is None:
        pf = ProjectFile()
    pf.design_path = str(out.resolve())
    pf.source_kind = SOURCE_KIND
    pf.variant = None
    pf.gerber = dict(g)
    out.parent.mkdir(parents=True, exist_ok=True)
    pf.save(out)
    return out


# --- reading it -------------------------------------------------------------------

@dataclass
class GerberInputs:
    """The files of a Gerber design, by role."""
    copper: dict[int, Path]
    drills: list[Path]
    outline: Path | None
    components: dict[str, Path]          # "TOP" / "BOTTOM" -> component layer
    stackup: list[GerberStackupLayer]
    soldermask_mm: dict[str, float]
    notes: list[str]
    #: FYTA: the silkscreen and solder mask files, by layer id (33 / 34, 37 / 38).
    art: dict[int, Path] = field(default_factory=dict)


def gerber_inputs(g: Mapping[str, Any]) -> GerberInputs:
    """The files and stackup a ``gerber`` section names. Raises
    ``ValueError`` on a section that can't be imported and
    ``FileNotFoundError`` when a file it needs is gone."""
    if not g or not g.get("files"):
        raise ValueError("The design has no Gerber files listed.")
    if int(g.get("schema", 1)) > GERBER_SCHEMA:
        raise ValueError("The Gerber section was written by a newer FYTA.")
    files = [Path(f) for f in g.get("files") or ()]
    roles = [int(r) for r in g.get("roles") or ()]
    if len(roles) != len(files):
        raise ValueError("The Gerber section has a role for each file only partly.")
    chk = validate_mapping(list(zip(files, roles, strict=True)))
    if not chk.ok:
        raise ValueError("; ".join(chk.problems))
    needed = [*chk.copper.values(), *chk.drills, chk.outline, chk.component_top,
              chk.component_bot]
    gone = [str(p) for p in needed if p is not None and not p.is_file()]
    if gone:
        raise FileNotFoundError("Gerber file(s) not found: " + ", ".join(gone))
    rows = _stackup_rows(g.get("stackup") or ())
    ordered = chk.ordered_copper
    by_id = {r.layer_id: r for r in rows}
    if any(i not in by_id for i in ordered):
        fill = {r.layer_id: r for r in default_stackup(ordered,
                                                       board_thickness_mm=g.get(
                                                           "board_thickness_mm"))}
        chk.notes.append("The stackup lacked some copper layers; defaults were used for "
                         "them.")
        by_id = {**fill, **by_id}
    comps = {}
    if chk.component_top is not None:
        comps["TOP"] = chk.component_top
    if chk.component_bot is not None:
        comps["BOTTOM"] = chk.component_bot
    sm = g.get("soldermask_mm") or {}
    # FYTA: the silkscreen and mask files, for the picture only: one gone
    # is left out.
    art = {lid: p for lid, p in ((ROLE_SILK_TOP, chk.silk_top), (ROLE_SILK_BOT, chk.silk_bot),
                                 (ROLE_MASK_TOP, chk.mask_top), (ROLE_MASK_BOT, chk.mask_bot))
           if p is not None and p.is_file()}
    return GerberInputs(
        copper=chk.copper, drills=chk.drills, outline=chk.outline, components=comps,
        stackup=[by_id[i] for i in ordered],
        soldermask_mm={str(k): float(v) for k, v in sm.items()} if isinstance(sm, dict)
        else {},
        notes=[n for n in chk.notes if not n.startswith("No drill") and
               not n.startswith("No outline")],
        art=art)


def gerber_source_files(design: str | Path) -> list[Path]:
    """The Gerber, drill and job files a Gerber design reads, for noticing
    that the design changed on disk. Not the ``.fyta`` itself: it is
    rewritten whenever a setup is saved. Empty when it can't be read."""
    from fyta.project_file import ProjectFile
    try:
        pf = ProjectFile.load(design)
    except (OSError, ValueError):
        return []
    g = pf.gerber or {}
    roles = list(g.get("roles") or ())
    files = [Path(f) for f in g.get("files") or ()]
    return [f for i, f in enumerate(files)
            if i >= len(roles) or int(roles[i]) != ROLE_IGNORE]


def _art_regions(art: Mapping[int, Path]) -> tuple[list, list[str]]:
    """FYTA: the silkscreen and solder mask files drawn as regions on their
    layers (33 / 34, 37 / 38): the board's look, not its copper. A file
    that can't be read is left out, with a note."""
    from fyta.importers.gerber.extract import (
        _polygon_to_shape_based_region,
        _polygons_in,
        render_gerber_to_shapely,
    )
    out, notes = [], []
    for lid, path in sorted(art.items()):
        try:
            geom = render_gerber_to_shapely(path)
        except Exception as e:  # noqa: BLE001 - the picture only
            notes.append(f"Couldn't read {role_label(lid)} file {path.name} "
                         f"({type(e).__name__}: {e}); the board is drawn without it.")
            continue
        out.extend(_polygon_to_shape_based_region(poly, lid)
                   for poly in _polygons_in(geom) if poly.area > 0)
    return out, notes


def _code_hash() -> str:
    from fyta import __version__
    h = hashlib.sha1(__version__.encode("utf-8"))
    here = Path(__file__).resolve().parent
    for name in ("extract.py", "attributes.py", "design.py", "jobfile.py"):
        try:
            h.update((here / name).read_bytes())
        except OSError:
            pass
    return h.hexdigest()


def _fingerprint(inp: GerberInputs) -> dict[str, Any]:
    def st(p: Path) -> list:
        s = p.stat()
        return [str(p.resolve()), s.st_mtime, s.st_size]
    return {
        "schema": _EXTRACT_CACHE_SCHEMA,
        "code": _code_hash(),
        "copper": {str(k): st(v) for k, v in sorted(inp.copper.items())},
        "drills": [st(p) for p in inp.drills],
        "outline": st(inp.outline) if inp.outline else None,
        "components": {k: st(v) for k, v in sorted(inp.components.items())},
        "stackup": [[s.layer_id, s.name, s.copper_thickness_mm, s.dielectric_thickness_mm]
                    for s in inp.stackup],
        "soldermask": inp.soldermask_mm,
        "art": {str(k): st(v) for k, v in sorted(inp.art.items())},
    }


def _write_stamp(cache_dir: Path, fp: dict[str, Any]) -> Path:
    """The inputs stamp, rewritten only when the inputs changed."""
    stamp = cache_dir / INPUTS_STAMP_NAME
    text = json.dumps(fp, sort_keys=True, indent=1)
    try:
        if not stamp.is_file() or stamp.read_text(encoding="utf-8") != text:
            cache_dir.mkdir(parents=True, exist_ok=True)
            stamp.write_text(text, encoding="utf-8")
    except OSError as e:
        log.warning("Couldn't write %s (%s).", stamp, e)
    return stamp


def extract_gerber_design(design: str | Path, g: Mapping[str, Any], *,
                          cache_dir: str | Path | None = None, read_cache: bool = True,
                          progress_cb=None) -> ExtractedProject:
    """Read a Gerber design's files into an :class:`ExtractedProject`:
    FYPA's copper, drill and outline extract, then the X2 / X3 attributes
    (:mod:`fyta.importers.gerber.attributes`) and the ply stack.

    With ``cache_dir`` the result is kept in :data:`EXTRACT_CACHE_NAME`
    there, reused while the files (size and time), roles, stackup and this
    code are unchanged; ``read_cache=False`` re-reads (and rewrites)."""
    from fyta.importers.gerber.attributes import apply_attributes, harvest_components
    from fyta.importers.gerber.extract import _open_film, extract_gerber_project

    design = Path(design)
    inp = gerber_inputs(g)
    fp = _fingerprint(inp)
    cdir = Path(cache_dir) if cache_dir is not None else None
    cache = cdir / EXTRACT_CACHE_NAME if cdir is not None else None
    if cache is not None and read_cache and cache.is_file():
        try:
            with open(cache, "rb") as f:
                if pickle.load(f) == fp:
                    proj = pickle.load(f)
                    if isinstance(proj, ExtractedProject):
                        log.info("Gerber extract cache hit (%s).", cache)
                        stamp = _write_stamp(cdir, fp) if cdir is not None else design
                        return replace(proj, prjpcb_path=design, pcbdoc_path=stamp)
        except Exception as e:  # noqa: BLE001 - a bad cache is just rebuilt
            log.warning("Gerber extract cache at %s couldn't be read (%s); re-reading.",
                        cache, e)

    harvests: dict = {}
    proj, warnings = extract_gerber_project(
        copper_files=inp.copper, drill_files=inp.drills, outline_file=inp.outline,
        stackup=inp.stackup, pseudo_prjpcb_path=design, progress_cb=progress_cb,
        harvests=harvests)
    comps = []
    for side, path in inp.components.items():
        try:
            comps.extend(harvest_components(_open_film(path), side))
        except Exception as e:  # noqa: BLE001 - parts are extra; the board still loads
            warnings.append(f"Couldn't read the component layer {path.name} "
                            f"({type(e).__name__}: {e}); its parts are left out.")
    proj, notes = apply_attributes(proj, harvests, comps)
    if not proj.pcb_components:
        notes.append("The Gerber files name no parts (no X2 .P / .C attributes and no X3 "
                     "component layer): place parts by hand to give them power.")
    art, art_notes = _art_regions(inp.art)
    proj = replace(proj, stack_plies=stack_plies(inp.stackup, inp.soldermask_mm),
                   shape_based_regions=(*proj.shape_based_regions, *art),
                   mask_from_layer=tuple(side for side, lid in (("top", ROLE_MASK_TOP),
                                                                ("bottom", ROLE_MASK_BOT))
                                         if lid in inp.art),
                   load_notes=(*inp.notes, *warnings, *notes, *art_notes))
    if cdir is not None and cache is not None:
        tmp = cache.with_name(cache.name + ".tmp")
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(fp, f, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(proj, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache)
        except Exception as e:  # noqa: BLE001
            log.warning("Couldn't write the Gerber extract cache (%s); ignoring.", e)
            try:
                tmp.unlink()
            except OSError:
                pass
        stamp = _write_stamp(cdir, fp)
    else:
        stamp = design
    return replace(proj, prjpcb_path=design, pcbdoc_path=stamp)
