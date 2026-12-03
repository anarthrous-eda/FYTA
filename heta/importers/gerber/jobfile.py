"""The Gerber job file (``.gbrjob``): file functions and the stackup.

Written against the Ucamco *Gerber Job Format Specification*, revision
2020.08: a UTF-8 JSON document whose ``GeneralSpecs`` give the copper layer
count (``LayerNumber``) and the board thickness (``BoardThickness``, mm),
whose ``MaterialStackup`` lists the material layers top to bottom (``Type``:
Copper, Dielectric, SolderMask, Legend, ...; ``Thickness`` in mm; ``Name``;
``DielectricConstant``; ``Material``) and whose ``FilesAttributes`` give each
file's ``Path`` and ``FileFunction`` (the same values as the Gerber
``.FileFunction`` attribute).

HETA reads it to pre-fill the file classification and the stackup of a Gerber
import. Missing dielectric thicknesses are shared out of what the board
thickness leaves after the copper and soldermask.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

JOB_SUFFIX = ".gbrjob"

#: Copper thickness assumed for a copper layer the job file gives none (1 oz).
DEFAULT_COPPER_MM = 0.035
#: Board thickness assumed when the job file gives none.
DEFAULT_BOARD_MM = 1.6


@dataclass
class JobLayer:
    """One copper layer of the job's stackup, top to bottom."""
    name: str
    copper_mm: float | None
    #: Dielectric between this copper layer and the next (None: not given;
    #: 0 for the last layer).
    dielectric_below_mm: float | None
    dielectric_dk: float | None = None
    dielectric_material: str = ""


@dataclass
class JobFile:
    path: Path
    layer_count: int | None = None
    board_thickness_mm: float | None = None
    #: File name (as written in the job, forward slashes) -> FileFunction.
    file_functions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    copper: list[JobLayer] = field(default_factory=list)
    soldermask_top_mm: float | None = None
    soldermask_bottom_mm: float | None = None

    def file_function(self, path: Path) -> tuple[str, ...] | None:
        """The job's FileFunction for a file, matched on its name."""
        name = Path(path).name.lower()
        for k, v in self.file_functions.items():
            if Path(k.replace("\\", "/")).name.lower() == name:
                return v
        return None


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f >= 0.0 else None


def read_job_file(path: str | Path) -> JobFile:
    """Read a ``.gbrjob``. Raises ``ValueError`` when it is not JSON."""
    from heta.importers.gerber.attributes import parse_file_function

    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"{p.name} is not a readable Gerber job file ({e})") from e
    if not isinstance(doc, dict):
        raise ValueError(f"{p.name} is not a Gerber job file")
    job = JobFile(path=p)
    gs = doc.get("GeneralSpecs") or {}
    if isinstance(gs, dict):
        n = gs.get("LayerNumber")
        job.layer_count = int(n) if isinstance(n, (int, float)) and n > 0 else None
        job.board_thickness_mm = _num(gs.get("BoardThickness"))
    for fa in doc.get("FilesAttributes") or ():
        if isinstance(fa, dict) and fa.get("Path") and fa.get("FileFunction"):
            job.file_functions[str(fa["Path"])] = parse_file_function(str(fa["FileFunction"]))

    stack = [m for m in doc.get("MaterialStackup") or () if isinstance(m, dict)]
    types = [str(m.get("Type", "")).strip().lower() for m in stack]
    cu_at = [i for i, t in enumerate(types) if t == "copper"]
    for k, i in enumerate(cu_at):
        m = stack[i]
        below: float | None = 0.0
        dk = None
        material = ""
        if k + 1 < len(cu_at):
            gap = [stack[j] for j in range(i + 1, cu_at[k + 1])
                   if types[j] == "dielectric"]
            thick = [_num(g.get("Thickness")) for g in gap]
            below = None if not gap or any(t is None for t in thick) else sum(
                t for t in thick if t is not None)
            dks = [_num(g.get("DielectricConstant")) for g in gap]
            dk = next((d for d in dks if d), None)
            material = next((str(g.get("Material")) for g in gap if g.get("Material")), "")
        job.copper.append(JobLayer(
            name=str(m.get("Name") or "").strip(), copper_mm=_num(m.get("Thickness")),
            dielectric_below_mm=below, dielectric_dk=dk, dielectric_material=material))
    if cu_at:
        top = [_num(stack[j].get("Thickness")) for j in range(cu_at[0])
               if types[j] == "soldermask"]
        bot = [_num(stack[j].get("Thickness")) for j in range(cu_at[-1] + 1, len(stack))
               if types[j] == "soldermask"]
        job.soldermask_top_mm = top[0] if top else None
        job.soldermask_bottom_mm = bot[0] if bot else None
    if job.layer_count is None and job.copper:
        job.layer_count = len(job.copper)
    return job


def job_stackup_rows(job: JobFile, n_copper: int | None = None
                     ) -> list[tuple[str, float, float]]:
    """``(name, copper mm, dielectric below mm)`` per copper layer, top to
    bottom, with gaps the job leaves out shared from the board thickness.
    Empty when the job's copper count differs from ``n_copper``."""
    layers = list(job.copper)
    if not layers or (n_copper is not None and len(layers) != n_copper):
        return []
    cu = [L.copper_mm if L.copper_mm is not None else DEFAULT_COPPER_MM for L in layers]
    gaps = [L.dielectric_below_mm for L in layers[:-1]]
    missing = [i for i, g in enumerate(gaps) if g is None]
    if missing:
        total = job.board_thickness_mm or DEFAULT_BOARD_MM
        used = (sum(cu) + sum(g for g in gaps if g is not None)
                + (job.soldermask_top_mm or 0.0) + (job.soldermask_bottom_mm or 0.0))
        share = max(total - used, 0.0) / len(missing)
        gaps = [share if g is None else g for g in gaps]
    out = []
    for i, L in enumerate(layers):
        g = gaps[i] if i < len(gaps) else None
        out.append((L.name, float(cu[i]), float(g) if g is not None else 0.0))
    return out


def find_job_file(paths) -> Path | None:
    """The first ``.gbrjob`` among ``paths``."""
    for p in paths:
        if Path(p).suffix.lower() == JOB_SUFFIX:
            return Path(p)
    return None
