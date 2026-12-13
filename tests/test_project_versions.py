"""Project files saved away from the design (File > Save Project As… / Save a
Copy…) and packages (File > Save Package…), on a copy of the KiCad internal test design:
the saved runs per version, paths rewritten relative to the new file, and a
package that opens from wherever it is unzipped."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from fyta import package as pk
from fyta import solve_cache as sc
from fyta import project_file as pf
from fyta.project_file import ProjectFile
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


@pytest.fixture
def design(tmp_path) -> Path:
    d = tmp_path / "work" / "board"
    d.mkdir(parents=True)
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    return d / KICAD_INTERNAL_TEST_DESIGN.name


class _Board:
    variant = None


# --- saved runs per version -----------------------------------------------------------

def test_cache_path_per_version(tmp_path):
    board = _Board()
    assert sc.cache_path(tmp_path, board).name == "solve_base.pkl.gz"     # as before
    assert sc.cache_path(tmp_path, board, None) == sc.cache_path(tmp_path, board)
    a = sc.cache_path(tmp_path, board, tmp_path / "a.fyta")
    b = sc.cache_path(tmp_path, board, tmp_path / "b.fyta")
    assert a != b and a.name.startswith("solve_base~")
    # The same file however it is spelled.
    assert sc.cache_path(tmp_path, board, str(tmp_path / "A.fyta")) == a


def test_copy_runs(tmp_path):
    v = tmp_path / "v2.fyta"
    tag = sc.version_tag(v)
    for name in ("solve_base.pkl.gz", "solve_Lite_1234abcd.pkl.gz", "solve_base~other.pkl.gz"):
        (tmp_path / name).write_bytes(name.encode())
    assert sc.copy_runs(tmp_path, None, v) == 2
    assert (tmp_path / f"solve_base~{tag}.pkl.gz").read_bytes() == b"solve_base.pkl.gz"
    assert (tmp_path / f"solve_Lite_1234abcd~{tag}.pkl.gz").is_file()
    # And back: the version's runs replace the design's own.
    (tmp_path / f"solve_base~{tag}.pkl.gz").write_bytes(b"newer")
    assert sc.copy_runs(tmp_path, v, None) == 2
    assert (tmp_path / "solve_base.pkl.gz").read_bytes() == b"newer"
    assert sc.copy_runs(tmp_path, v, v) == 0


# --- clean open: the setup set aside ----------------------------------------------------

def test_set_aside_runs_keeps_versions(tmp_path):
    for name in ("solve_base.pkl.gz", "solve_Lite_1234abcd.pkl.gz", "solve_base~other.pkl.gz"):
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / "solve_base.pkl.gz.bak").write_bytes(b"older")
    assert sc.set_aside_runs(tmp_path) == 2
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "solve_Lite_1234abcd.pkl.gz.bak", "solve_base.pkl.gz.bak", "solve_base~other.pkl.gz"]
    # The older backup was replaced.
    assert (tmp_path / "solve_base.pkl.gz.bak").read_bytes() == b"solve_base.pkl.gz"
    assert sc.set_aside_runs(tmp_path / "missing") == 0


def test_set_aside_beside(design, tmp_path, monkeypatch):
    import fyta.board
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(fyta.board, "project_cache_dir", lambda _d: cache)
    project = ProjectFile(design_path=str(design), source_kind="kicad",
                          parts={"U1": {"power_w": 10.0}},
                          thermal_settings={"spread_power_w": 5.0})
    beside = pf.save_beside(project, design)
    project.save(pf.legacy_project_path_for(design))
    project.save(pf.fallback_path_for(design))
    beside.with_name(beside.name + pf.BACKUP_SUFFIX).write_text("older")
    baks = pf.set_aside_beside(design)
    assert [b.name for b in baks] == ["KiCad_InternalTestDesign.fyta.bak", "KiCad_InternalTestDesign.heta.bak",
                                      "project.fyta.bak"]
    assert not any(p.is_file() for p in (beside, pf.legacy_project_path_for(design),
                                         pf.fallback_path_for(design)))
    # Nothing left to load: the design opens with no setup, and the backup holds it.
    fresh = pf.load_beside(design)
    assert fresh.parts == {} and fresh.thermal_settings == {}
    assert ProjectFile.load(baks[0]).parts["U1"]["power_w"] == 10.0
    assert pf.set_aside_beside(design) == []


def test_set_aside_leaves_a_gerber_design(tmp_path):
    design = tmp_path / "board.fyta"
    ProjectFile(design_path=str(design), source_kind="gerber").save(design)
    assert pf.set_aside_beside(design) == []
    assert design.is_file()


# --- project files anywhere ---------------------------------------------------------------

def test_save_copy_elsewhere(design, tmp_path):
    model = tmp_path / "models" / "u1.step"
    model.parent.mkdir()
    model.write_text("ISO-10303-21;")
    project = ProjectFile(design_path=str(design), source_kind="kicad",
                          parts={"U1": {"power_w": 0.5, "step_model": str(model)}})
    pf.save_beside(project, design)
    target = tmp_path / "versions" / "fan_on"
    target.parent.mkdir()
    written = pf.save_copy(project, design, target)
    assert written == target.with_suffix(".fyta")            # .fyta added
    doc = json.loads(written.read_text(encoding="utf-8"))
    assert not Path(doc["design_path"]).is_absolute()        # relative to the new file
    assert pf.is_setup_file(written) and pf.design_of(written) == design.resolve()
    back = ProjectFile.load(written)
    assert Path(back.parts["U1"]["step_model"]) == model.resolve()
    assert pf.is_default_project_path(design, pf.project_path_for(design))
    assert pf.is_default_project_path(design, None)
    assert not pf.is_default_project_path(design, written)


def test_save_copy_refuses_a_gerber_design(design, tmp_path):
    other = tmp_path / "other.fyta"
    other.write_text(json.dumps({"schema_version": 1, "source_kind": "gerber"}))
    assert not pf.is_setup_file(other)
    with pytest.raises(ValueError):
        pf.save_copy(ProjectFile(design_path=str(design)), design, other)


def test_gerber_copy_names_itself(tmp_path):
    g = tmp_path / "g" / "board.fyta"
    g.parent.mkdir()
    gerber_file = tmp_path / "g" / "top.gtl"
    gerber_file.write_text("G04*")
    project = ProjectFile(design_path=str(g), source_kind="gerber",
                          gerber={"files": [str(gerber_file)], "roles": [1]})
    project.save(g)
    (tmp_path / "copy").mkdir()
    out = pf.save_copy(project, g, tmp_path / "copy" / "board2.fyta")
    back = ProjectFile.load(out)
    assert Path(back.design_path) == out.resolve()
    assert [Path(f) for f in back.gerber["files"]] == [gerber_file.resolve()]
    assert project.design_path == str(g)                      # the open one untouched


# --- packages -----------------------------------------------------------------------------

def test_package_round_trip(design, tmp_path):
    from fyta.board import load_board
    outside = tmp_path / "elsewhere" / "u1.step"
    outside.parent.mkdir()
    outside.write_text("ISO-10303-21; outside")
    pnp = design.parent / "pnp.csv"
    pnp.write_text("Designator,X,Y\n")
    box = tmp_path / "work" / "mech" / "box.step"
    box.parent.mkdir()
    box.write_text("ISO-10303-21; box")
    report = tmp_path / "reports" / "board_report.html"
    report.parent.mkdir()
    report.write_text("<html></html>")
    project = ProjectFile(
        design_path=str(design), source_kind="kicad",
        parts={"U1": {"power_w": 0.75, "step_model": str(outside)}},
        placement_file=str(pnp), bom_file=str(tmp_path / "gone.csv"),
        thermal_settings={"ambient_c": 40.0, "chassis": {"file": "../mech/box.step"}})
    version = tmp_path / "versions" / "hot_day.fyta"

    plan = pk.plan_package(project, design, version, reports=[report])
    names = {f.arcname for f in plan.files}
    # The design's folder is the package's; files from outside it go in external/.
    assert plan.project_arcname == "hot_day.fyta"
    assert {"KiCad_InternalTestDesign.kicad_pcb", "KiCad_InternalTestDesign.kicad_pro", "pnp.csv",
            "external/u1.step", "external/box.step", "report/board_report.html"} <= names
    assert any("gone.csv" in n for n in plan.notes)

    out = pk.write_package(plan, project, tmp_path / "share" / "hot_day")
    assert out.name == "hot_day.zip"
    with zipfile.ZipFile(out) as zf:
        assert "hot_day/README.txt" in zf.namelist()
        zf.extractall(tmp_path / "unzipped")
    root = tmp_path / "unzipped" / "hot_day"
    fyta = root / "hot_day.fyta"
    assert pf.is_setup_file(fyta)
    back = ProjectFile.load(fyta)
    assert Path(back.design_path) == (root / design.name).resolve()
    assert Path(back.parts["U1"]["step_model"]).read_text() == "ISO-10303-21; outside"
    assert Path(back.placement_file) == (root / "pnp.csv").resolve()
    assert back.thermal_settings["ambient_c"] == 40.0
    from fyta.chassis.setup import ChassisSetup
    ch = ChassisSetup.from_dict(back.thermal_settings["chassis"], Path(back.design_path).parent)
    assert Path(ch.file).read_text() == "ISO-10303-21; box"
    # The design in the package opens.
    board = load_board(back.design_path, use_cache=False)
    assert board.components


def test_package_of_the_design_beside_file(design, tmp_path):
    """Without a version, the .fyta is the one beside the design (opening the
    design in the package picks it up too)."""
    plan = pk.plan_package(ProjectFile(design_path=str(design)), design, None)
    assert plan.project_arcname == "KiCad_InternalTestDesign.fyta"
    assert all(not f.arcname.startswith("external/") for f in plan.files)
