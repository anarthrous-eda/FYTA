"""File > Save Package…: a design, its setup and every file they read, in
one zip that someone without the design can unzip anywhere and open.

The zip holds one folder, named after the zip, with:

* the design's files (:func:`fyta.importers.design_source.design_source_files`:
  an Altium project and every document it lists, a KiCad board with its
  project and schematics, or a Gerber design's Gerber and drill files),
  laid out as they are on disk below the folder they share, so the
  design's own relative references still work;
* the project file (``.fyta``) beside the design, its paths rewritten to
  the copies in the zip;
* the files the setup reads (parts' and heatsinks' STEP models, the
  pick-and-place file and BOM, the chassis model): below the design's
  folder where they are below it on disk, else in ``external/``;
* a KiCad board's 3D models that sit below the design's folder (models
  from KiCad's own libraries are left out: the recipient's KiCad has them);
* optionally the reports written (``report/``);
* ``README.txt`` saying what to open.

The last run is not in it: a saved solve is a pickle, and opening one
from someone else's file would run whatever it holds. The recipient runs
again (the same setup gives the same results) or reads the report.

No Qt, so the tests use it directly.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from fyta.atomic_write import temporary_beside
from fyta.project_file import ProjectFile, is_project_design, project_path_for

#: Where the setup's files from outside the design's folder go.
EXTERNAL_DIR = "external"
_TABLE_SUFFIXES = (".csv", ".tsv", ".txt", ".pos", ".mnt", ".mnb", ".xy", ".xyrs", ".rpt",
                   ".asc", ".dat", ".bom", ".xlsx", ".xlsm", ".pnp")
REPORT_DIR = "report"
#: The kinds of file each setting can name. A setup from someone else can name
#: any file on this computer, and the package is made to be sent on.
_ROLE_SUFFIXES = {"model": (".step", ".stp"), "chassis": (".step", ".stp"),
                  "placement": _TABLE_SUFFIXES, "bom": _TABLE_SUFFIXES}
README_NAME = "README.txt"
#: An Altium project's side files, listed whether or not they exist.
_ALTIUM_SIDE_SUFFIXES = (".prjpcbstructure", ".annotation", ".prjpcbvariants")
#: The documents of an Altium project that are the design (its sheets,
#: boards, libraries and harnesses), not what it generates.
_ALTIUM_DESIGN_SUFFIXES = (".prjpcb", ".schdoc", ".pcbdoc", ".schlib", ".pcblib", ".intlib",
                           ".harness", ".pcbdwf", ".cmplib", ".dblib", ".svndblib",
                           ".dblink") + _ALTIUM_SIDE_SUFFIXES


@dataclass
class PackageFile:
    """One file copied into the package."""
    src: Path
    #: Its path in the package's folder (``/``-separated).
    arcname: str
    #: "design", "model", "placement", "bom", "chassis" or "report".
    role: str

    @property
    def size(self) -> int:
        try:
            return self.src.stat().st_size
        except OSError:
            return 0


@dataclass
class PackagePlan:
    """What :func:`write_package` puts in the zip (:func:`plan_package`)."""
    design: Path
    files: list[PackageFile] = field(default_factory=list)
    #: The project file's path in the package (written, not copied).
    project_arcname: str = ""
    #: Files the setup or design names that are not there, or left out.
    notes: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def arcname_of(self, path: str | Path) -> str | None:
        key = _key(path)
        for f in self.files:
            if _key(f.src) == key:
                return f.arcname
        return None


def plan_package(project: ProjectFile, design: str | Path,
                 project_path: str | Path | None = None, board=None,
                 reports: Iterable[str | Path] = ()) -> PackagePlan:
    """What a package of *design* with *project* holds. *project_path* is
    the open project file (None: the one beside the design), which names
    the ``.fyta`` in the package; *board* (the loaded design) adds a KiCad
    board's own 3D models; *reports* are added under ``report/``."""
    design = Path(design).resolve()
    plan = PackagePlan(design)
    gerber = is_project_design(design)

    # The design's files, and the folder they share.
    if gerber:
        design_files = [Path(f) for f in (project.gerber or {}).get("files") or ()]
    else:
        from fyta.importers.design_source import design_source_files
        # An Altium project also lists what it generates (Gerbers, reports,
        # OutJobs): only its design documents are the design.
        design_files = [f for f in design_source_files(design)
                        if f.suffix.lower() in _ALTIUM_DESIGN_SUFFIXES
                        or design.suffix.lower() != ".prjpcb"]
    present, missing = [], []
    for f in design_files:
        (present if Path(f).is_file() else missing).append(Path(f).resolve())
    for f in missing:
        # An Altium project's optional side files are listed whether or not they exist.
        if f.suffix.lower() not in _ALTIUM_SIDE_SUFFIXES:
            plan.notes.append(f"The design names {f.name}, which is not there "
                              f"({f.parent}); it is left out.")
    same_drive = [f for f in present if f.drive.lower() == design.drive.lower()]
    root = Path(os.path.commonpath([str(design.parent)] + [str(f.parent) for f in same_drive]))
    taken: set[str] = set()

    def add(src: Path, role: str, arcname: str | None = None) -> str:
        have = plan.arcname_of(src)
        if have is not None:
            return have
        if arcname is None:
            arcname = _below(src, root)
            if arcname is None:
                arcname = _free(f"{EXTERNAL_DIR}/{src.name}", taken)
        taken.add(arcname.lower())
        plan.files.append(PackageFile(src, arcname, role))
        return arcname

    for f in present:
        name = add(f, "design")
        if f not in same_drive or _below(f, root) is None:
            plan.notes.append(f"{f.name} is on another drive: it is in {name}, where the "
                              "design will not look for it.")
    if not gerber:
        add(design, "design")

    # The project file, beside the design.
    design_arc = _below(design, root) or design.name
    if gerber:
        plan.project_arcname = design_arc
    else:
        name = Path(project_path).name if project_path else project_path_for(design).name
        plan.project_arcname = _join(_parent(design_arc), name)
    taken.add(plan.project_arcname.lower())

    # The files the setup reads.
    for path, role in _setup_files(project, design):
        p = Path(path)
        if p.suffix.lower() not in _ROLE_SUFFIXES[role]:
            plan.notes.append(f"The setup names {p.name}, which is not a {role} file; it is "
                              "left out.")
        elif p.is_file():
            add(p.resolve(), role)
        else:
            plan.notes.append(f"The setup names {p.name}, which is not there ({p.parent}); "
                              "it is left out.")

    # A KiCad board's own 3D models below the design's folder.
    if board is not None and not gerber:
        left_out = 0
        for m in _board_models(board, design):
            if _below(m, design.parent) is not None:
                add(m, "model")
            else:
                left_out += 1
        if left_out:
            plan.notes.append(f"{left_out} 3D model(s) from outside the design's folder (a "
                              "KiCad library) are left out: the recipient's KiCad has them.")

    for r in reports:
        r = Path(r)
        if r.is_file():
            add(r.resolve(), "report", _free(f"{REPORT_DIR}/{r.name}", taken))
    return plan


def write_package(plan: PackagePlan, project: ProjectFile, zip_path: str | Path) -> Path:
    """Write the zip *plan* describes, with *project* rewritten to the
    copies in it. Through a temporary file, so a failure leaves no half
    zip. Returns the path written (``OSError`` when it can't be)."""
    zip_path = Path(zip_path)
    if zip_path.suffix.lower() != ".zip":
        zip_path = zip_path.with_name(zip_path.name + ".zip")
    top = zip_path.stem
    doc = _project_doc(plan, project)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_beside(zip_path) as tmp:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in plan.files:
                zf.write(f.src, f"{top}/{f.arcname}")
            zf.writestr(f"{top}/{plan.project_arcname}", json.dumps(doc, indent=2))
            zf.writestr(f"{top}/{README_NAME}", _readme(plan))
    return zip_path


# --- helpers ---------------------------------------------------------------------------

def _setup_files(project: ProjectFile, design: Path) -> list[tuple[str, str]]:
    """(path, role) for each file the setup names (absolute paths)."""
    out: list[tuple[str, str]] = []
    for setup in project.parts.values():
        if setup.get("step_model"):
            out.append((setup["step_model"], "model"))
        hs = setup.get("heatsink")
        if isinstance(hs, dict) and hs.get("step_model"):
            out.append((hs["step_model"], "model"))
    if project.placement_file:
        out.append((project.placement_file, "placement"))
    if project.bom_file:
        out.append((project.bom_file, "bom"))
    ch = _chassis_file(project, design)
    if ch:
        out.append((ch, "chassis"))
    return out


def _chassis_file(project: ProjectFile, design: Path) -> str:
    """The chassis model's path; the setup keeps it relative to the design's folder."""
    ch = (project.thermal_settings or {}).get("chassis")
    f = str(ch.get("file") or "") if isinstance(ch, dict) else ""
    if f and not Path(f).is_absolute():
        f = str((design.parent / f).resolve())
    return f


def _board_models(board, design: Path) -> list[Path]:
    """The STEP files a KiCad board's footprints name that are there
    (Altium's models are inside the board file)."""
    from fyta.bodies import resolve_model_path
    out: dict[str, Path] = {}
    extract = getattr(board, "extract", None)
    for b in getattr(extract, "component_bodies", None) or ():
        model = getattr(b, "model", "") or ""
        if not model or model.startswith("embedded:"):
            continue
        p = resolve_model_path(model, design.parent)
        if p is not None and p.is_file():
            out.setdefault(_key(p), p.resolve())
    return list(out.values())


def _project_doc(plan: PackagePlan, project: ProjectFile) -> dict:
    """The project file as it is written in the package: every path it
    names points at the copy in the package."""
    fake = Path(tempfile.gettempdir()).resolve() / "fyta-package"

    def moved(p: str | None) -> str | None:
        if not p:
            return p
        arc = plan.arcname_of(p)
        return str(fake / arc) if arc is not None else p

    pf = copy.deepcopy(project)
    pf.design_path = str(fake / plan.project_arcname) if is_project_design(plan.design) \
        else moved(str(plan.design))
    pf.placement_file = moved(pf.placement_file)
    pf.bom_file = moved(pf.bom_file)
    for setup in pf.parts.values():
        if setup.get("step_model"):
            setup["step_model"] = moved(setup["step_model"])
        hs = setup.get("heatsink")
        if isinstance(hs, dict) and hs.get("step_model"):
            setup["heatsink"] = {**hs, "step_model": moved(hs["step_model"])}
    if pf.gerber.get("files"):
        pf.gerber["files"] = [moved(f) for f in pf.gerber["files"]]
    ch = pf.thermal_settings.get("chassis")
    f = _chassis_file(project, plan.design)
    ch_arc = plan.arcname_of(f) if f else None
    if isinstance(ch, dict) and ch_arc is not None:
        new_design_dir = fake / _parent(plan.arcname_of(plan.design) or plan.project_arcname)
        rel = os.path.relpath(fake / ch_arc, new_design_dir)
        pf.thermal_settings = {**pf.thermal_settings,
                               "chassis": {**ch, "file": Path(rel).as_posix()}}
    return pf.to_dict((fake / plan.project_arcname).parent)


def _readme(plan: PackagePlan) -> str:
    from fyta import __version__
    lines = [f"A FYTA package (FYTA {__version__}).", "",
             f"Open {plan.project_arcname} in FYTA (File > Open Design...), then press Run "
             "to see the results (the last run is not in the package).", "",
             "Files:"]
    lines += [f"  {f.arcname}" for f in plan.files]
    lines += [f"  {plan.project_arcname}"]
    if plan.notes:
        lines += ["", "Left out:"] + [f"  {n}" for n in plan.notes]
    return "\r\n".join(lines) + "\r\n"


def _below(p: Path, root: Path) -> str | None:
    """*p* relative to *root* (``/``-separated), or None when it isn't below it."""
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def _parent(arcname: str) -> str:
    return arcname.rpartition("/")[0]


def _join(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


def _free(arcname: str, taken: set[str]) -> str:
    """*arcname*, or ``folder/2/name``… when another file has it."""
    if arcname.lower() not in taken:
        return arcname
    folder, _s, name = arcname.rpartition("/")
    n = 2
    while (cand := _join(folder, f"{n}/{name}")).lower() in taken:
        n += 1
    return cand


def _key(p: str | Path) -> str:
    return str(Path(p).resolve()).replace("\\", "/").lower()
