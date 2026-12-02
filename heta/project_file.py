# Adapted from TYSA (github.com/anarthrous-eda/TYSA) tysa/project_file.py at
# commit 4999f4b: the file handling (schema version, relative paths, atomic
# save, per-user fallback) is TYSA's; the content is HETA's.
# AGPL-3.0-or-later; see NOTICE.
"""HETA project files (``.heta``): what the user set up on a design.

A small JSON document saved beside the design (``<design>.heta``), in the
style of FYPA's ``.fypa`` (:mod:`fypa.project_file`): a schema version,
additive fields that older files simply lack, paths stored relative to the
file, and an atomic save. It holds:

* the design it belongs to and the assembly variant to load,
* the **thermal settings** (:class:`heta.settings.ThermalSettings`: ambient,
  orientation, convection, radiation, mesh, materials),
* **part setups**: each part's power and thermal model as the user entered
  them (:class:`heta.parts.PartSetup`), keyed by designator,
* **stackup overrides** (ply thickness) and **ply materials**, keyed by ply
  name,
* the viewer's settings, What-If scenarios, report settings and the
  Checklist items the user dismissed.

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

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROJECT_FILE_SUFFIX = ".heta"
#: File name of the per-user copy inside the design's cache folder.
FALLBACK_NAME = "project.heta"

#: Stackup override keys a ply may carry.
STACKUP_OVERRIDE_KEYS = ("thickness_mm",)


@dataclass
class ProjectFile:
    """In-memory model of a ``.heta`` document. Paths are absolute in
    memory; :meth:`save` writes them relative to the file."""

    design_path: str | None = None
    source_kind: str = "altium"
    # None follows the variant Altium has selected; "" is the base design.
    variant: str | None = None
    # heta.settings.ThermalSettings.to_dict(); additive.
    thermal_settings: dict[str, Any] = field(default_factory=dict)
    # Designator -> heta.parts.PartSetup.to_dict(); additive.
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)
    stackup_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    # Ply name -> material library name (heta/data/materials.json).
    ply_materials: dict[str, str] = field(default_factory=dict)
    viewer_settings: dict[str, Any] = field(default_factory=dict)
    what_ifs: list[dict[str, Any]] = field(default_factory=list)
    report_settings: dict[str, Any] = field(default_factory=dict)
    # Checklist items the user dismissed (heta.checklist gap ids); additive.
    dismissed_gaps: list[str] = field(default_factory=list)

    # --- serialisation ---------------------------------------------------------

    def to_dict(self, base: Path) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "design_path": _rel(self.design_path, base),
            "source_kind": self.source_kind,
            "variant": self.variant,
            "thermal_settings": dict(self.thermal_settings),
            "parts": {k: dict(v) for k, v in sorted(self.parts.items())},
            "stackup_overrides": {k: dict(v) for k, v in self.stackup_overrides.items()},
            "ply_materials": dict(self.ply_materials),
            "viewer_settings": dict(self.viewer_settings),
            "what_ifs": [dict(w) for w in self.what_ifs],
            "report_settings": dict(self.report_settings),
            "dismissed_gaps": sorted(self.dismissed_gaps),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        doc = self.to_dict(path.parent)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> ProjectFile:
        path = Path(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        ver = int(doc.get("schema_version", 0))
        if ver > SCHEMA_VERSION:
            raise ValueError(
                f"{path.name} was written by a newer version of HETA (schema "
                f"{ver}; this build understands {SCHEMA_VERSION}). Please update HETA.")
        variant = doc.get("variant")
        parts = doc.get("parts") or {}
        return cls(
            design_path=_abs(doc.get("design_path"), path.parent),
            source_kind=str(doc.get("source_kind", "altium")),
            variant=None if variant is None else str(variant),
            thermal_settings=dict(doc.get("thermal_settings") or {}),
            parts={str(k): dict(v) for k, v in parts.items() if isinstance(v, dict)}
            if isinstance(parts, dict) else {},
            stackup_overrides=_load_stackup_overrides(doc.get("stackup_overrides")),
            ply_materials={str(k): str(v) for k, v in
                           (doc.get("ply_materials") or {}).items()},
            viewer_settings=dict(doc.get("viewer_settings") or {}),
            what_ifs=[dict(w) for w in doc.get("what_ifs") or () if isinstance(w, dict)],
            report_settings=dict(doc.get("report_settings") or {}),
            dismissed_gaps=[str(g) for g in doc.get("dismissed_gaps") or ()
                            if isinstance(g, str)],
        )


# --- where it lives ------------------------------------------------------------

def project_path_for(design: str | Path) -> Path:
    """``<design stem>.heta`` beside the design file."""
    d = Path(design)
    return d.with_name(d.stem + PROJECT_FILE_SUFFIX)


def fallback_path_for(design: str | Path) -> Path:
    """The per-user copy, in the design's cache folder."""
    from heta.board import project_cache_dir
    return project_cache_dir(Path(design)) / FALLBACK_NAME


def load_beside(design: str | Path) -> ProjectFile:
    """The design's project file: beside it, else the per-user copy, else a
    new empty one for this design."""
    for p in (project_path_for(design), fallback_path_for(design)):
        if p.is_file():
            try:
                return ProjectFile.load(p)
            except (OSError, ValueError) as e:
                log.warning("Could not read %s (%s); starting a new project.", p, e)
                break
    from heta.importers.design_source import kind_of_path
    return ProjectFile(design_path=str(Path(design).resolve()),
                       source_kind=kind_of_path(design))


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
    return str(pp if pp.is_absolute() else (base / pp).resolve())
