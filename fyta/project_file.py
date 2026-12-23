# Adapted from FYSA (github.com/anarthrous-eda/FYSA) fysa/project_file.py at
# commit 4999f4b: the file handling (schema version, relative paths, atomic
# save, per-user fallback) is FYSA's; the content is FYTA's.
# AGPL-3.0-or-later; see NOTICE.
"""FYTA project files (``.fyta``): what the user set up on a design.

A small JSON document saved beside the design (``<design>.fyta``), in the
style of FYPA's ``.fypa`` (:mod:`fypa.project_file`): a schema version,
additive fields that older files simply lack, paths stored relative to the
file, and an atomic save. It holds:

* the design it belongs to and the assembly variant to load,
* the **thermal settings** (:class:`fyta.settings.ThermalSettings`: ambient,
  orientation, convection, radiation, mesh, materials),
* **part setups**: each part's power and thermal model as the user entered
  them (:class:`fyta.parts.PartSetup`), keyed by designator,
* **stackup overrides** (ply thickness) and **ply materials**, keyed by ply
  name,
* the viewer's settings, What-If scenarios, report settings and the
  Checklist items the user dismissed,
* the **copper heating** taken in from a FYPA run (:attr:`ProjectFile.copper_heat`):
  the copy of it kept beside the project, whether it is on, and where it
  came from.

When the design's folder can't be written, :func:`save_beside` falls back to
the design's per-user cache folder, as FYPA's setup sidecar does.

No Qt and no design-parser imports, so the CLI and tests use it freely.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fyta.atomic_write import write_text
from fyta.safe_paths import OtherComputerError, network_share, on_other_share, refuse_other_share

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROJECT_FILE_SUFFIX = ".fyta"
#: The suffix from before the rename to FYTA (the tool was HETA). Still read:
#: a ``.heta`` beside a design is loaded when there is no ``.fyta`` (the next
#: save writes the ``.fyta``), and a ``.heta`` Gerber design still opens.
LEGACY_PROJECT_FILE_SUFFIX = ".heta"
PROJECT_FILE_SUFFIXES = (PROJECT_FILE_SUFFIX, LEGACY_PROJECT_FILE_SUFFIX)
#: File name of the per-user copy inside the design's cache folder.
FALLBACK_NAME = "project.fyta"

#: Designs whose project file is the design itself: a Gerber design and a
#: sandbox board (fyta.importers.design_source).
SELF_DESIGN_KINDS = ("gerber", "sandbox")

#: Stackup override keys a ply may carry.
STACKUP_OVERRIDE_KEYS = ("thickness_mm",)


@dataclass
class ProjectFile:
    """In-memory model of a ``.fyta`` document. Paths are absolute in
    memory; :meth:`save` writes them relative to the file."""

    design_path: str | None = None
    source_kind: str = "altium"
    # None follows the variant Altium has selected; "" is the base design.
    variant: str | None = None
    # fyta.settings.ThermalSettings.to_dict(); additive.
    thermal_settings: dict[str, Any] = field(default_factory=dict)
    # Designator -> fyta.parts.PartSetup.to_dict(); additive.
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)
    stackup_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    # Ply name -> material library name (fyta/data/materials.json).
    ply_materials: dict[str, str] = field(default_factory=dict)
    viewer_settings: dict[str, Any] = field(default_factory=dict)
    what_ifs: list[dict[str, Any]] = field(default_factory=list)
    report_settings: dict[str, Any] = field(default_factory=dict)
    # Checklist items the user dismissed (fyta.checklist gap ids); additive.
    dismissed_gaps: list[str] = field(default_factory=list)
    # Parts placed by hand in editor mode or from a pick-and-place file
    # (fyta.placed.PlacedPart.to_dict()); their setups live in ``parts``.
    placed_parts: list[dict[str, Any]] = field(default_factory=list)
    # A pick-and-place (centroid) file and a BOM read into this project
    # (absolute in memory, relative on disk); None when there is none.
    placement_file: str | None = None
    bom_file: str | None = None
    # Gerber designs only (source_kind "gerber"): the files, their layer
    # assignments and the stackup confirmed on import (fyta.importers.gerber).
    gerber: dict[str, Any] = field(default_factory=dict)
    # Sandbox boards only (source_kind "sandbox"): the board's size and
    # stackup (fyta.importers.sandbox).
    sandbox: dict[str, Any] = field(default_factory=dict)
    # Copper heating from a FYPA heat file (fyta.importers.fyheat): ``file``
    # (the copy beside the project; absolute in memory, relative on disk),
    # ``on``, and the source's details (``source``, ``producer``, ``run``,
    # ``design``, ``created``, ``planes_w``, ``vias_w``,
    # ``copper_temperature_c``, ``design_sha256``). Empty when there is none.
    copper_heat: dict[str, Any] = field(default_factory=dict)

    # --- serialisation ---------------------------------------------------------

    def to_dict(self, base: Path) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "design_path": _rel(self.design_path, base),
            "source_kind": self.source_kind,
            "variant": self.variant,
            "thermal_settings": dict(self.thermal_settings),
            "parts": {k: _part_to_disk(v, base) for k, v in sorted(self.parts.items())},
            "stackup_overrides": {k: dict(v) for k, v in self.stackup_overrides.items()},
            "ply_materials": dict(self.ply_materials),
            "viewer_settings": dict(self.viewer_settings),
            "what_ifs": [dict(w) for w in self.what_ifs],
            "report_settings": dict(self.report_settings),
            "dismissed_gaps": sorted(self.dismissed_gaps),
            "placed_parts": [dict(d) for d in self.placed_parts],
            "placement_file": _rel(self.placement_file, base),
            "bom_file": _rel(self.bom_file, base),
            "gerber": _gerber_to_disk(self.gerber, base),
            **({"sandbox": dict(self.sandbox)} if self.sandbox else {}),
            **({"copper_heat": _copper_heat_to_disk(self.copper_heat, base)}
               if self.copper_heat else {}),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        write_text(path, json.dumps(self.to_dict(path.parent), indent=2))

    @classmethod
    def load(cls, path: str | Path, *, allow_shares: bool = False) -> ProjectFile:
        """Read the file. Raises :class:`~fyta.safe_paths.OtherComputerError`
        when it names files on another computer that the user has not allowed
        (:func:`fyta.safe_paths.allow_share`), unless *allow_shares*."""
        path = Path(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        ver = int(doc.get("schema_version", 0))
        if ver > SCHEMA_VERSION:
            raise ValueError(
                f"{path.name} was written by a newer version of FYTA (schema "
                f"{ver}; this build understands {SCHEMA_VERSION}). Please update FYTA.")
        if not allow_shares:
            for linked in _linked_paths(doc):
                refuse_other_share(linked, path)
        variant = doc.get("variant")
        parts = doc.get("parts") or {}
        return cls(
            design_path=_abs(doc.get("design_path"), path.parent),
            source_kind=str(doc.get("source_kind", "altium")),
            variant=None if variant is None else str(variant),
            thermal_settings=dict(doc.get("thermal_settings") or {}),
            parts={str(k): _part_from_disk(v, path.parent) for k, v in parts.items()
                   if isinstance(v, dict)}
            if isinstance(parts, dict) else {},
            stackup_overrides=_load_stackup_overrides(doc.get("stackup_overrides")),
            ply_materials={str(k): str(v) for k, v in
                           (doc.get("ply_materials") or {}).items()},
            viewer_settings=dict(doc.get("viewer_settings") or {}),
            what_ifs=[dict(w) for w in doc.get("what_ifs") or () if isinstance(w, dict)],
            report_settings=dict(doc.get("report_settings") or {}),
            dismissed_gaps=[str(g) for g in doc.get("dismissed_gaps") or ()
                            if isinstance(g, str)],
            placed_parts=[dict(d) for d in doc.get("placed_parts") or ()
                          if isinstance(d, dict)],
            placement_file=_abs(doc.get("placement_file"), path.parent),
            bom_file=_abs(doc.get("bom_file"), path.parent),
            gerber=_gerber_from_disk(doc.get("gerber"), path.parent),
            sandbox=dict(doc.get("sandbox") or {}) if isinstance(doc.get("sandbox"), dict)
            else {},
            copper_heat=_copper_heat_from_disk(doc.get("copper_heat"), path.parent),
        )


def _linked_paths(doc: Any) -> list[str]:
    """Every file path stored in a ``.fyta`` document, as written."""
    if not isinstance(doc, dict):
        return []

    def section(d: dict[str, Any], key: str) -> dict[str, Any]:
        v = d.get(key)
        return v if isinstance(v, dict) else {}

    paths = [doc.get(k) for k in ("design_path", "placement_file", "bom_file")]
    paths.append(section(doc, "copper_heat").get("file"))
    files = section(doc, "gerber").get("files")
    paths += files if isinstance(files, list) else []
    paths.append(section(section(doc, "thermal_settings"), "chassis").get("file"))
    paths.append(section(doc, "report_settings").get("folder"))
    setups = list(section(doc, "parts").values())
    for w in doc.get("what_ifs") or ():
        # A scenario holds its own changes to the parts and settings.
        paths += _file_values(w)
    for setup in setups:
        if isinstance(setup, dict):
            paths += [setup.get("step_model"), section(setup, "heatsink").get("step_model")]
    return [str(p) for p in paths if p]


def _file_values(value: Any) -> list[Any]:
    """What a JSON value holds under ``file`` and ``step_model``, at any depth."""
    out: list[Any] = []
    left = [value]
    while left:
        v = left.pop()
        if isinstance(v, dict):
            out += [v.get("file"), v.get("step_model")]
            left += v.values()
        elif isinstance(v, list):
            left += v
    return out


def other_shares(path: str | Path) -> list[str]:
    """The shares on other computers (``//server/share``) that the project
    file at *path* names and the user has not allowed."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return sorted({network_share(p) or "" for p in _linked_paths(doc)
                   if on_other_share(p, path)})


def _copper_heat_to_disk(c: dict[str, Any], base: Path) -> dict[str, Any]:
    out = dict(c)
    if out.get("file"):
        out["file"] = _rel(out["file"], base)
    return out


def _copper_heat_from_disk(c: Any, base: Path) -> dict[str, Any]:
    if not isinstance(c, dict) or not c.get("file"):
        return {}
    out = dict(c)
    out["file"] = _abs(out["file"], base)
    out["on"] = bool(out.get("on", True))
    return out


def _gerber_to_disk(g: dict[str, Any], base: Path) -> dict[str, Any]:
    """The Gerber section with its ``files`` list made relative."""
    out = dict(g or {})
    if "files" in out:
        out["files"] = [_rel(f, base) for f in out["files"]]
    return out


def _gerber_from_disk(g: Any, base: Path) -> dict[str, Any]:
    if not isinstance(g, dict):
        return {}
    out = dict(g)
    if "files" in out:
        out["files"] = [_abs(f, base) for f in out.get("files") or ()]
    return out


# --- where it lives ------------------------------------------------------------

def project_path_for(design: str | Path) -> Path:
    """``<design stem>.fyta`` beside the design file. For a Gerber design
    (itself a ``.fyta``, or a ``.heta`` from before the rename) that is the
    design file."""
    d = Path(design)
    if is_project_design(d):
        return d
    return d.with_name(d.stem + PROJECT_FILE_SUFFIX)


def legacy_project_path_for(design: str | Path) -> Path:
    """``<design stem>.heta``: where the project file was saved before the
    tool was renamed from HETA to FYTA."""
    d = Path(design)
    return d.with_name(d.stem + LEGACY_PROJECT_FILE_SUFFIX)


def is_project_design(design: str | Path) -> bool:
    """True when the project file *is* the design: a Gerber design or a
    sandbox board (``source_kind`` ``"gerber"`` / ``"sandbox"``), named by
    its own ``.fyta`` (or ``.heta``)."""
    return Path(design).suffix.lower() in PROJECT_FILE_SUFFIXES


def fallback_path_for(design: str | Path) -> Path:
    """The per-user copy, in the design's cache folder."""
    from fyta.board import project_cache_dir
    return project_cache_dir(Path(design)) / FALLBACK_NAME


def load_beside(design: str | Path) -> ProjectFile:
    """The design's project file: beside it, else the per-user copy, else a
    new empty one for this design.

    A Gerber design is its own project file; when the design's folder could
    not be written, the per-user copy is the newer of the two and is read."""
    candidates = [project_path_for(design), fallback_path_for(design)]
    if is_project_design(design) and all(p.is_file() for p in candidates):
        try:
            if candidates[1].stat().st_mtime > candidates[0].stat().st_mtime:
                candidates.reverse()
        except OSError:
            pass
    if not is_project_design(design):
        candidates.insert(1, legacy_project_path_for(design))
    for p in candidates:
        if p.is_file():
            try:
                return ProjectFile.load(p)
            except OtherComputerError:
                raise       # not a file to start over from, or to save over
            except (OSError, ValueError) as e:
                log.warning("Could not read %s (%s); starting a new project.", p, e)
                break
    from fyta.importers.design_source import kind_of_path
    return ProjectFile(design_path=str(Path(design).resolve()),
                       source_kind=kind_of_path(design))


#: Added to a project file set aside by a clean open (:func:`set_aside_beside`).
BACKUP_SUFFIX = ".bak"


def set_aside_beside(design: str | Path) -> list[Path]:
    """Rename the design's project file (the ``.fyta`` beside it, the
    ``.heta`` from before the rename and the per-user copy) to
    ``<name>.bak``, replacing an older backup, so the design opens with no
    setup - Open Design (Clean), as FYPA's clean import does. A Gerber
    design is its own project file and is left alone. Returns the backups
    made; a file that can't be renamed is logged and left in place."""
    if is_project_design(design):
        return []
    backups: list[Path] = []
    for path in (project_path_for(design), legacy_project_path_for(design),
                 fallback_path_for(design)):
        if not path.is_file():
            continue
        bak = path.with_name(path.name + BACKUP_SUFFIX)
        try:
            path.replace(bak)
        except OSError as e:
            log.warning("Couldn't set the project file %s aside: %s", path, e)
            continue
        log.info("Project file set aside for a clean open: %s", bak)
        backups.append(bak)
    return backups


def save_beside(project: ProjectFile, design: str | Path) -> Path:
    """Save beside the design; on a folder that can't be written, save the
    per-user copy instead. Returns the path written."""
    target = project_path_for(design)
    try:
        project.save(target)
        return target
    except OSError as e:
        fb = fallback_path_for(design)
        log.info("Can't write %s (%s); saving the project to %s", target, e, fb)
        fb.parent.mkdir(parents=True, exist_ok=True)
        project.save(fb)
        return fb


# --- versions saved elsewhere ---------------------------------------------------

def is_setup_file(path: str | Path) -> bool:
    """True for a ``.fyta`` (or ``.heta``) holding a design's setup, saved
    beside it or anywhere else (File > Save Project As…): the design is
    the file its ``design_path`` names. False for a Gerber design, which is
    its own design. Reads the file."""
    p = Path(path)
    if p.suffix.lower() not in PROJECT_FILE_SUFFIXES:
        return False
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (isinstance(doc, dict) and "schema_version" in doc
            and doc.get("source_kind") not in SELF_DESIGN_KINDS)


def design_of(path: str | Path) -> Path | None:
    """The design a setup file (:func:`is_setup_file`) belongs to, as it
    names it (None when it names none); it may no longer be there."""
    pf = ProjectFile.load(path)
    return Path(pf.design_path) if pf.design_path else None


def is_default_project_path(design: str | Path, project_path: str | Path | None) -> bool:
    """True when *project_path* is where the design's own project file is
    kept (:func:`project_path_for`, the ``.heta`` from before the rename or
    the per-user copy), or None."""
    if project_path is None:
        return True
    key = _path_key(project_path)
    return key in {_path_key(project_path_for(design)), _path_key(legacy_project_path_for(design)),
                   _path_key(fallback_path_for(design))}


def save_copy(project: ProjectFile, design: str | Path, target: str | Path) -> Path:
    """Write *project* to *target*, a ``.fyta`` anywhere (File > Save
    Project As… / Save a Copy…), with its paths relative to *target*; the
    design stays where it is. A Gerber design's copy is a Gerber design of
    its own (it names itself as the design). Returns the path written.

    Refused (``ValueError``): writing over a Gerber design other than this
    one."""
    from dataclasses import replace

    from fyta.importers.design_source import is_gerber_design_path, is_sandbox_design_path
    target = Path(target)
    if target.suffix.lower() != PROJECT_FILE_SUFFIX:
        target = target.with_name(target.name + PROJECT_FILE_SUFFIX)
    if _path_key(target) != _path_key(design):
        if is_gerber_design_path(target):
            raise ValueError(f"{target.name} is a Gerber design of its own; choose another "
                             "name.")
        if is_sandbox_design_path(target):
            raise ValueError(f"{target.name} is a sandbox board of its own; choose another "
                             "name.")
    out = project
    if is_project_design(design):
        out = replace(project, design_path=str(target.resolve()))
    out.save(target)
    return target


def _path_key(p: str | Path) -> str:
    return str(Path(p).resolve()).replace("\\", "/").lower()


# --- helpers -----------------------------------------------------------------

def _load_stackup_overrides(raw: Any) -> dict[str, dict[str, float]]:
    """Malformed or negative entries are dropped, so a hand-edited file still
    opens."""
    out: dict[str, dict[str, float]] = {}
    if not isinstance(raw, dict):
        return out
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        clean: dict[str, float] = {}
        for k in STACKUP_OVERRIDE_KEYS:
            try:
                v = float(entry[k])
            except (KeyError, TypeError, ValueError):
                continue
            if v >= 0.0:       # also rejects NaN
                clean[k] = v
        if clean:
            out[str(name)] = clean
    return out


def _rel(p: str | None, base: Path) -> str | None:
    if not p:
        return None
    ap = Path(p).resolve()
    try:
        return os.path.relpath(ap, base.resolve())
    except (ValueError, OSError):      # another drive on Windows
        return str(ap)


def _abs(p: str | None, base: Path) -> str | None:
    if not p:
        return None
    pp = Path(p)
    return str(pp if pp.is_absolute() or network_share(p) else (base / pp).resolve())


def _part_to_disk(setup: dict[str, Any], base: Path) -> dict[str, Any]:
    """A part setup with its STEP models' paths (its own and its
    heatsink's) relative to the file."""
    d = dict(setup)
    if d.get("step_model"):
        d["step_model"] = _rel(d["step_model"], base)
    if isinstance(d.get("heatsink"), dict) and d["heatsink"].get("step_model"):
        d["heatsink"] = {**d["heatsink"], "step_model": _rel(d["heatsink"]["step_model"], base)}
    return d


def _part_from_disk(setup: dict[str, Any], base: Path) -> dict[str, Any]:
    d = dict(setup)
    if d.get("step_model"):
        d["step_model"] = _abs(d["step_model"], base)
    if isinstance(d.get("heatsink"), dict) and d["heatsink"].get("step_model"):
        d["heatsink"] = {**d["heatsink"], "step_model": _abs(d["heatsink"]["step_model"], base)}
    return d
