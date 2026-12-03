"""Gerber import: a synthetic two-layer Gerber X2 / X3 set with a job file
(written to tmp_path), and a plain RS-274X set without attributes."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _c(v: float) -> str:
    """A coordinate in FSLAX46Y46 (mm, 6 decimals, no decimal point)."""
    return str(round(v * 1_000_000))


def _xy(x: float, y: float) -> str:
    return f"X{_c(x)}Y{_c(y)}"


HEADER = "%FSLAX46Y46*%\n%MOMM*%\n%LPD*%\nG01*\n"

# U1 (top, SOT-like, 4 pads), R1 (top, 2 pads), J1 (bottom, 2 pads; no X3).
U1_PADS = [((10.0, 10.0), "1", "VIN", "VIN"), ((12.0, 10.0), "2", "EN", "VIN"),
           ((10.0, 14.0), "3", "GND", "GND"), ((12.0, 14.0), "4", "SW", "OUT")]
R1_PADS = [((25.0, 10.0), "1", "", "VIN"), ((27.0, 10.0), "2", "", "OUT")]
J1_PADS = [((30.0, 5.0), "1", "", "GND"), ((32.0, 5.0), "2", "", "OUT")]


def _pads(ref: str, pads, aperture: str) -> str:
    out = [f"{aperture}*"]
    for (x, y), pin, func, net in pads:
        p = f"%TO.P,{ref},{pin}" + (f",{func}" if func else "") + "*%"
        out += [p, f"%TO.N,{net}*%", f"%TO.C,{ref}*%", f"{_xy(x, y)}D03*", "%TD*%"]
    return "\n".join(out) + "\n"


def top_copper(x2: bool = True) -> str:
    s = HEADER
    if x2:
        s += "%TF.FileFunction,Copper,L1,Top*%\n%TF.FilePolarity,Positive*%\n"
        s += "%TA.AperFunction,SMDPad,CuDef*%\n"
    s += "%ADD10R,1.000000X1.200000*%\n"
    if x2:
        s += "%TA.AperFunction,Conductor*%\n"
    s += "%ADD11C,0.250000*%\n"
    if x2:
        s += "%TD*%\n"
    if x2:
        s += _pads("U1", U1_PADS, "D10") + _pads("R1", R1_PADS, "D10")
    else:
        s += "D10*\n" + "".join(f"{_xy(x, y)}D03*\n" for (x, y), *_ in U1_PADS + R1_PADS)
    # A VIN track from U1.1 to R1.1, and a short GND track in the pour.
    s += "D11*\n" + ("%TO.N,VIN*%\n" if x2 else "")
    s += f"{_xy(10, 10)}D02*\n{_xy(25, 10)}D01*\n" + ("%TD*%\n" if x2 else "")
    s += ("%TO.N,GND*%\n" if x2 else "") + f"{_xy(6, 22)}D02*\n{_xy(8, 22)}D01*\n"
    s += "%TD*%\n" if x2 else ""
    # A GND pour (region; gerbonara keeps no object attributes on regions).
    s += "G36*\n" + f"{_xy(5, 20)}D02*\n{_xy(35, 20)}D01*\n{_xy(35, 26)}D01*\n"
    s += f"{_xy(5, 26)}D01*\n{_xy(5, 20)}D01*\nG37*\n"
    return s + "M02*\n"


def bottom_copper(x2: bool = True, file_function: bool = True) -> str:
    s = HEADER
    if x2 and file_function:
        s += "%TF.FileFunction,Copper,L2,Bot*%\n"
    if x2:
        s += "%TA.AperFunction,ComponentPad*%\n"
    s += "%ADD10C,1.000000*%\n"
    if x2:
        s += "%TD*%\n" + _pads("J1", J1_PADS, "D10")
    else:
        s += "D10*\n" + "".join(f"{_xy(x, y)}D03*\n" for (x, y), *_ in J1_PADS)
    s += "G36*\n" + f"{_xy(2, 2)}D02*\n{_xy(20, 2)}D01*\n{_xy(20, 28)}D01*\n"
    s += f"{_xy(2, 28)}D01*\n{_xy(2, 2)}D01*\nG37*\n"
    return s + "M02*\n"


def profile(x2: bool = True) -> str:
    s = HEADER
    if x2:
        s += "%TF.FileFunction,Profile,NP*%\n%TA.AperFunction,Profile*%\n"
    s += "%ADD10C,0.100000*%\n" + ("%TD*%\n" if x2 else "") + "D10*\n"
    pts = [(0, 0), (40, 0), (40, 30), (0, 30), (0, 0)]
    s += f"{_xy(*pts[0])}D02*\n" + "".join(f"{_xy(*p)}D01*\n" for p in pts[1:])
    return s + "M02*\n"


def drill(x2: bool = True) -> str:
    s = "M48\n"
    if x2:
        s += "; #@! TF.FileFunction,Plated,1,2,PTH\n"
    s += "METRIC\nT1C0.300\n%\nT1\nX7.0Y22.0\nX18.0Y24.0\nT0\nM30\n"
    return s


def components_top() -> str:
    s = HEADER + "%TF.FileFunction,Component,L1,Top*%\n%TF.FilePolarity,Positive*%\n"
    s += "%TA.AperFunction,ComponentMain*%\n%ADD10C,0.300000*%\n"
    s += "%TA.AperFunction,ComponentOutline,Body*%\n%ADD11C,0.100000*%\n"
    s += "%TA.AperFunction,ComponentOutline,Courtyard*%\n%ADD14C,0.100000*%\n"
    s += "%TA.AperFunction,ComponentPin*%\n%ADD12P,0.360000X4X0.0*%\n%ADD13C,0.100000*%\n"
    s += "%TD*%\n"
    # U1: with a height and a body outline.
    s += ("D10*\n%TO.C,U1*%\n%TO.CFtp,SOT-23-5*%\n%TO.CMPN,TPS62840DLCR*%\n"
          "%TO.CMfr,Texas\\u0020Instruments*%\n%TO.CVal,TPS62840*%\n%TO.CMnt,SMD*%\n"
          "%TO.CRot,90*%\n%TO.CHgt,1.100*%\n" + f"{_xy(11, 12)}D03*\n%TD*%\n")
    body = [(9.5, 9.5), (12.5, 9.5), (12.5, 14.5), (9.5, 14.5), (9.5, 9.5)]
    s += "D11*\n%TO.C,U1*%\n" + f"{_xy(*body[0])}D02*\n"
    s += "".join(f"{_xy(*p)}D01*\n" for p in body[1:]) + "%TD*%\n"
    s += "D12*\n%TO.P,U1,1,VIN*%\n" + f"{_xy(10, 10)}D03*\n" + "%TD*%\n"
    # R1: no height; its pin 1 function comes from here only.
    s += ("D10*\n%TO.C,R1*%\n%TO.CFtp,R_0603*%\n%TO.CVal,10k*%\n"
          "%TO.CMPN,RC0603FR-0710KL*%\n%TO.CRot,0*%\n" + f"{_xy(26, 10)}D03*\n%TD*%\n")
    court = [(24, 9), (28, 9), (28, 11), (24, 11), (24, 9)]
    s += "D14*\n%TO.C,R1*%\n" + f"{_xy(*court[0])}D02*\n"
    s += "".join(f"{_xy(*p)}D01*\n" for p in court[1:]) + "%TD*%\n"
    s += "D12*\n%TO.P,R1,1,A*%\n" + f"{_xy(25, 10)}D03*\n%TD*%\n"
    return s + "M02*\n"


def job(names: dict[str, str]) -> str:
    return json.dumps({
        "Header": {"GenerationSoftware": {"Vendor": "test", "Application": "test"}},
        "GeneralSpecs": {"LayerNumber": 2, "BoardThickness": 1.6,
                         "Size": {"X": 40.0, "Y": 30.0}},
        "FilesAttributes": [
            {"Path": names["top"], "FileFunction": "Copper,L1,Top", "FileFormat": "Gerber"},
            {"Path": names["bot"], "FileFunction": "Copper,L2,Bot", "FileFormat": "Gerber"},
            {"Path": names["profile"], "FileFunction": "Profile,NP", "FileFormat": "Gerber"},
            {"Path": names["drill"], "FileFunction": "Plated,1,2,PTH", "FileFormat": "NC"},
            {"Path": names["comp"], "FileFunction": "Component,L1,Top",
             "FileFormat": "Gerber"},
        ],
        "MaterialStackup": [
            {"Type": "Legend", "Color": "White"},
            {"Type": "SolderMask", "Thickness": 0.02, "Color": "Green"},
            {"Type": "Copper", "Thickness": 0.07, "Name": "F.Cu"},
            {"Type": "Dielectric", "Thickness": 1.44, "Material": "FR4",
             "DielectricConstant": 4.5},
            {"Type": "Copper", "Thickness": 0.035, "Name": "B.Cu"},
            {"Type": "SolderMask", "Thickness": 0.02, "Color": "Green"},
        ],
    }, indent=1)


@pytest.fixture(scope="module")
def x2_set(tmp_path_factory) -> list[Path]:
    """Names that say nothing, so the roles must come from X2 / the job."""
    d = tmp_path_factory.mktemp("x2")
    names = {"top": "board-a.gbr", "bot": "board-b.gbr", "profile": "board-c.gbr",
             "drill": "board-d.drl", "comp": "board-e.gbr"}
    files = {
        "top": top_copper(), "bot": bottom_copper(file_function=False),
        "profile": profile(), "drill": drill(), "comp": components_top(),
    }
    out = []
    for k, text in files.items():
        p = d / names[k]
        p.write_text(text, encoding="ascii")
        out.append(p)
    j = d / "board.gbrjob"
    j.write_text(job(names), encoding="utf-8")
    out.append(j)
    return out


@pytest.fixture(scope="module")
def x2_board(x2_set, tmp_path_factory):
    from heta.board import load_board
    from heta.importers.gerber import create_gerber_design
    out = create_gerber_design(x2_set, x2_set[0].parent / "board.heta")
    return load_board(out, use_cache=False)


def test_classification(x2_set):
    from heta.importers.gerber.design import (
        FROM_JOB,
        ROLE_COMPONENT_TOP,
        ROLE_DRILL,
        ROLE_JOB,
        ROLE_OUTLINE,
        classify_paths,
    )
    got, job, notes = classify_paths(x2_set)
    roles = {c.path.name: (c.role, c.source) for c in got}
    assert roles["board-a.gbr"][0] == 1
    assert roles["board-b.gbr"] == (32, FROM_JOB)      # only the job says so
    assert roles["board-c.gbr"][0] == ROLE_OUTLINE
    assert roles["board-d.drl"][0] == ROLE_DRILL
    assert roles["board-e.gbr"][0] == ROLE_COMPONENT_TOP
    assert roles["board.gbrjob"][0] == ROLE_JOB
    assert job is not None and job.layer_count == 2 and not notes


def test_x2_without_job_reads_file_functions(x2_set):
    from heta.importers.gerber.design import FROM_X2, classify_paths
    got, job, _ = classify_paths([p for p in x2_set if p.suffix != ".gbrjob"])
    roles = {c.path.name: (c.role, c.source) for c in got}
    assert job is None
    assert roles["board-a.gbr"] == (1, FROM_X2)
    assert roles["board-d.drl"][1] == FROM_X2


def test_design_file(x2_set, x2_board):
    from heta.importers.design_source import is_design_path, kind_of_path
    from heta.project_file import ProjectFile, load_beside
    path = x2_board.path
    assert is_design_path(path) and kind_of_path(path) == "gerber"
    pf = ProjectFile.load(path)
    assert pf.source_kind == "gerber"
    assert [Path(f).name for f in pf.gerber["files"]] == [p.name for p in x2_set]
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["gerber"]["files"][0] == "board-a.gbr"          # relative on disk
    assert raw["gerber"]["soldermask_mm"] == {"top": 0.02, "bottom": 0.02}
    assert load_beside(path).gerber["roles"] == pf.gerber["roles"]
    from heta.importers.gerber.design import gerber_source_files
    assert {p.name for p in gerber_source_files(path)} == {p.name for p in x2_set}
    # A project file beside another design is not a design.
    other = path.with_name("other.heta")
    ProjectFile(design_path=str(path.with_name("other.PrjPcb"))).save(other)
    assert not is_design_path(other)


def test_copper_vias_outline(x2_board):
    from heta.copper import build_copper
    b = x2_board
    assert b.kind == "gerber"
    x = b.extract
    assert x.enabled_copper_layer_ids() == [1, 32]
    copper = build_copper(b)
    layers = {lid for lid, _n in copper.shapes}
    assert layers == {1, 32}
    assert len(x.vias) == 2
    assert all(v.layer_start == 1 and v.layer_end == 32 for v in x.vias)
    assert {x.net_name(v.net_index) for v in x.vias} == {"GND"}
    xs = sorted(p.x for p in x.board_outline)
    assert xs[0] == pytest.approx(0.0, abs=0.1) and xs[-1] == pytest.approx(40.0, abs=0.1)
    # The pour (a region, no attributes of its own) is named by the track in it.
    assert copper.net_at(1, 30.0, 24.0) == "GND"
    assert copper.net_at(1, 18.0, 10.0) == "VIN"
    assert copper.net_at(32, 10.0, 10.0) == "GND"


def test_stackup_from_job(x2_board):
    st = x2_board.stackup
    assert [c.layer_id for c in st.copper] == [1, 32]
    assert st.copper[0].thickness_mm == pytest.approx(0.07)
    assert st.copper[1].thickness_mm == pytest.approx(0.035)
    assert st.dielectric_between(1, 32) == pytest.approx(1.44)
    assert st.copper[0].name == "F.Cu"
    assert st.copper[0].mask is not None and st.copper[0].mask.thickness_mm == pytest.approx(0.02)


def test_parts_pads_nets(x2_board):
    b = x2_board
    assert set(b.nets) == {"GND", "OUT", "VIN"}
    u1 = b.component("U1")
    assert u1.side == "TOP" and u1.footprint == "SOT-23-5"
    assert {p.designator: p.net for p in u1.pins} == {"1": "VIN", "2": "VIN", "3": "GND",
                                                      "4": "OUT"}
    assert u1.parameters["Manufacturer Part Number"] == "TPS62840DLCR"
    assert u1.parameters["Manufacturer"] == "Texas Instruments"
    assert u1.value_text == "TPS62840"
    x = b.extract
    ci = [c.designator for c in x.pcb_components].index("U1")
    comp = x.pcb_components[ci]
    assert (comp.center.x, comp.center.y) == pytest.approx((11.0, 12.0))
    assert comp.rotation_deg == 90.0
    names = {p.designator: p.pin_name for p in x.pads if p.component_index == ci}
    assert names == {"1": "VIN", "2": "EN", "3": "GND", "4": "SW"}
    pad = next(p for p in x.pads if p.component_index == ci)
    assert (pad.width_mm, pad.height_mm) == pytest.approx((1.0, 1.2))
    # R1: pin 1's name only on the component layer.
    r1 = [c.designator for c in x.pcb_components].index("R1")
    assert {p.designator: p.pin_name for p in x.pads if p.component_index == r1} == {
        "1": "A", "2": ""}
    assert b.component("R1").value_text == "10k"
    # J1: from the bottom copper only (no X3): centroid of its pads, bottom.
    j1 = b.component("J1")
    assert j1.side == "BOTTOM"
    jc = x.pcb_components[[c.designator for c in x.pcb_components].index("J1")].center
    assert (jc.x, jc.y) == pytest.approx((31.0, 5.0))
    assert {p.net for p in j1.pins} == {"GND", "OUT"}


def test_component_body(x2_board):
    x = x2_board.extract
    (body,) = x.component_bodies
    assert x.pcb_components[body.component_index].designator == "U1"
    assert body.z_bottom_mm == 0.0 and body.z_top_mm == pytest.approx(1.1)
    assert body.source == "gerber X3"
    xs = sorted({round(p.x, 3) for p in body.outline})
    assert xs == [9.5, 12.5]


def test_autosetup_sees_pin_names(x2_board):
    from heta.autosetup.design import design_parts
    parts = {p.designator: p for p in design_parts(x2_board)}
    u1 = parts["U1"]
    assert u1.mpn == "TPS62840DLCR"
    assert {p.pad: p.name for p in u1.pins}["1"] == "VIN"


def test_plain_rs274x(tmp_path):
    from heta.board import load_board
    from heta.importers.gerber import create_gerber_design
    from heta.importers.gerber.design import ROLE_DRILL, ROLE_OUTLINE, classify_paths
    files = {"board.GTL": top_copper(False), "board.GBL": bottom_copper(False),
             "board.GKO": profile(False), "board.drl": drill(False)}
    paths = []
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="ascii")
        paths.append(tmp_path / name)
    roles = {c.path.name: c.role for c in classify_paths(paths)[0]}
    assert roles == {"board.GTL": 1, "board.GBL": 32, "board.GKO": ROLE_OUTLINE,
                     "board.drl": ROLE_DRILL}
    out = create_gerber_design(paths, tmp_path / "plain", stackup=[
        {"layer_id": 1, "name": "TOP", "copper_thickness_mm": 0.035,
         "dielectric_thickness_mm": 1.5},
        {"layer_id": 32, "name": "BOTTOM", "copper_thickness_mm": 0.035,
         "dielectric_thickness_mm": 0.0}])
    assert out.suffix == ".heta"
    b = load_board(out, use_cache=False)
    assert b.components == () and b.nets == ()
    assert len(b.extract.vias) == 2
    assert {r.layer_id for r in b.extract.shape_based_regions} == {1, 32}
    assert b.stackup.dielectric_between(1, 32) == pytest.approx(1.5)
    assert any("name no parts" in n for n in b.extract.load_notes)


def test_bad_mapping_refused(tmp_path):
    from heta.importers.gerber import create_gerber_design
    p = tmp_path / "top.gtl"
    p.write_text(top_copper(False), encoding="ascii")
    with pytest.raises(ValueError, match="Bottom copper"):
        create_gerber_design([p], tmp_path / "x.heta")


def test_cache_and_stamp(x2_set, tmp_path, monkeypatch):
    """The extract is cached; the copper cache's stamp follows the Gerber
    files, not the .heta (which changes whenever a setup is saved)."""
    from heta.board import load_board
    from heta.importers.gerber import create_gerber_design
    from heta.importers.gerber.design import EXTRACT_CACHE_NAME, INPUTS_STAMP_NAME
    monkeypatch.setattr("heta.board.CACHE_ROOT", tmp_path / "cache")
    out = create_gerber_design(x2_set, tmp_path / "cached.heta")
    b1 = load_board(out)
    stamp = Path(b1.extract.pcbdoc_path)
    assert stamp.name == INPUTS_STAMP_NAME
    assert (stamp.parent / EXTRACT_CACHE_NAME).is_file()
    t1 = stamp.stat().st_mtime_ns
    from heta.project_file import ProjectFile
    pf = ProjectFile.load(out)
    pf.parts = {"U1": {"power_w": 0.5}}
    pf.save(out)
    b2 = load_board(out)
    assert stamp.stat().st_mtime_ns == t1
    assert [c.designator for c in b2.components] == [c.designator for c in b1.components]
    assert ProjectFile.load(out).gerber == pf.gerber


def test_analysis_solves(x2_board):
    from heta.analysis import run_analysis
    from heta.copper import build_copper
    from heta.project_file import ProjectFile
    copper = build_copper(x2_board)
    pf = ProjectFile(design_path=str(x2_board.path), source_kind="gerber")
    pf.parts = {"U1": {"power_w": 0.5, "package": "SOT-223"}}
    pf.thermal_settings = {"mesh_max_area_mm2": 4.0}
    res = run_analysis(x2_board, copper.shapes, pf)
    (row,) = [r for r in res.part_rows if r.designator == "U1"]
    assert row.t_junction_c > 25.0


def test_import_dialog_offscreen(x2_set, tmp_path):
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from heta.importers.gerber.design import ROLE_COMPONENT_TOP
    from heta.viewer.gerber_import import STEP_REVIEW, GerberImportWizard
    w = GerberImportWizard(None)
    w.files_page.add_files(list(x2_set))
    roles = dict(w.files_page.assignments())
    assert roles[x2_set[1]] == 32 and roles[x2_set[4]] == ROLE_COMPONENT_TOP
    w._go_to(1)
    rows = w.stackup_page.values()
    assert [r.copper_thickness_mm for r in rows] == pytest.approx([0.07, 0.035])
    assert rows[0].dielectric_thickness_mm == pytest.approx(1.44)
    w._go_to(STEP_REVIEW)
    out = w.write_design(tmp_path / "from_dialog.heta")
    assert out is not None and out.is_file()
    from heta.project_file import ProjectFile
    assert ProjectFile.load(out).gerber["stackup"][0]["name"] == "F.Cu"
    w.deleteLater()
    app.processEvents()
