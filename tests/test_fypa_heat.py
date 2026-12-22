"""FYPA heat files (``.fyheat``): reading them (:mod:`fyta.importers.fyheat`),
the part power through Import Part Data, the copper heating placed on the
mesh (:mod:`fyta.thermal.copper_heat`) and carried through a run, the
project file, the Checklist and the window. The files are made here, by the
format in docs/developer-guide.md, on the KiCad internal test design."""
from __future__ import annotations

import io
import json
import os
import shutil
import zipfile

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fyta.importers import fyheat  # noqa: E402
from fyta.importers import part_data as pd  # noqa: E402
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN  # noqa: E402

MESH = 4.0
#: The internal test design's copper layers and outline (mm).
LAYERS = [{"id": 1, "name": "F.Cu"}, {"id": 32, "name": "B.Cu"}]
BOUNDS = [90.0, -112.0, 130.0, -90.0]

PARTS_CSV = (
    "Designator,Rail,Voltage (V),Current (A),Output,Power (W),Kind,Note\n"
    "U1,+5V,4.9,0.2,,,load,\n"
    "U2,+5V,5.0,0.5,,,regulator,\n"
    "U2,+3V3,3.3,0.6,yes,,regulator,\n"
    "R1,,,,,0.04,series,\n"
)


def _grid_tris(x0, y0, x1, y1, n):
    """A square split into 2 n² triangles, corners (M, 3, 2)."""
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], ys[j]), (xs[i + 1], ys[j])
            c, d = (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])
            tris += [(a, b, c), (a, c, d)]
    return np.asarray(tris, dtype=np.float32)


def make_fyheat(path, *, parts=True, copper=True, layers=None, manifest=None,
                tri=None, vias=None):
    """Write a ``.fyheat``: *tri* {layer index: (xy, w)}, *vias* (xy, layers, w)."""
    layers = LAYERS if layers is None else layers
    if tri is None:
        xy = _grid_tris(100.0, -105.0, 110.0, -95.0, 4)
        tri = {0: (xy, np.full(len(xy), 0.5 / len(xy), np.float32)),
               1: (xy, np.full(len(xy), 0.25 / len(xy), np.float32))}
    if vias is None:
        vias = (np.array([[105.0, -100.0], [120.0, -100.0]], np.float32),
                np.array([[0, 1], [0, 1]], np.int32), np.array([0.1, 0.1], np.float32))
    m = {"format": "fyheat", "version": 1, "producer": "FYPA test",
         "created": "2026-12-18T10:00:00Z",
         "design": {"name": KICAD_INTERNAL_TEST_DESIGN.name, "sha256": None},
         "board_bounds_mm": BOUNDS, "run": "Run 1", "rails": ["+5V", "GND"],
         "copper_temperature_c": 25.0, "layers": layers,
         "contents": {"parts": parts, "copper": copper},
         "totals_w": {"supplies": 4.0, "parts": None, "copper": None, "vias": None}}
    m.update(manifest or {})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(m))
        if parts:
            zf.writestr("parts.csv", PARTS_CSV)
        if copper:
            arrays = {}
            for k, (xy, w) in tri.items():
                arrays[f"layer{k}_tri_xy"] = xy
                arrays[f"layer{k}_tri_w"] = w
            arrays["via_xy"], arrays["via_layers"], arrays["via_w"] = vias
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            zf.writestr("copper.npz", buf.getvalue())
    return path


# --- reading ------------------------------------------------------------------------

def test_read(tmp_path):
    h = fyheat.read(make_fyheat(tmp_path / "a.fyheat"))
    assert h.run == "Run 1" and h.copper_temperature_c == 25.0
    assert h.bounds_mm == tuple(BOUNDS)
    assert h.n_parts == 3
    # Loads and the regulator's loss (in less out) and the series part.
    assert h.parts_w == pytest.approx(4.9 * 0.2 + 5.0 * 0.5 - 3.3 * 0.6 + 0.04)
    c = h.copper
    assert c is not None and [la.name for la in c.layers] == ["F.Cu", "B.Cu"]
    assert c.planes_w == pytest.approx(0.75, rel=1e-6)
    assert c.vias_w == pytest.approx(0.2, rel=1e-6)
    assert "FYPA test" in h.describe() and "Run 1" in h.describe()


def test_read_only_what_the_file_has(tmp_path):
    h = fyheat.read(make_fyheat(tmp_path / "p.fyheat", copper=False))
    assert h.copper is None and h.parts_csv
    h = fyheat.read(make_fyheat(tmp_path / "c.fyheat", parts=False))
    assert h.parts_csv is None and h.copper is not None and fyheat.parts_table(h) is None


def test_read_refuses(tmp_path):
    bad = tmp_path / "x.fyheat"
    bad.write_bytes(b"not a zip")
    with pytest.raises(fyheat.HeatFileError, match="not a zip"):
        fyheat.read(bad)
    with pytest.raises(fyheat.HeatFileError, match="newer format"):
        fyheat.read(make_fyheat(tmp_path / "n.fyheat", manifest={"version": 2}))
    with pytest.raises(fyheat.HeatFileError, match="not a FYPA heat file"):
        fyheat.read(make_fyheat(tmp_path / "f.fyheat", manifest={"format": "other"}))
    with pytest.raises(fyheat.HeatFileError):
        fyheat.read(tmp_path / "missing.fyheat")


def test_write_copper_keeps_only_the_copper(tmp_path):
    h = fyheat.read(make_fyheat(tmp_path / "a.fyheat"))
    out = fyheat.write_copper(h, fyheat.copper_copy_path(tmp_path / "board.fyta"))
    assert out.name == "board.copper.fyheat"
    back = fyheat.read(out)
    assert back.parts_csv is None and back.manifest["copied_from"] == "a.fyheat"
    assert back.copper is not None
    assert back.copper.total_w == pytest.approx(h.copper.total_w, rel=1e-6)


# --- the parts ----------------------------------------------------------------------

def test_parts_go_through_import_part_data(tmp_path):
    from fyta.parts import PartSetup, resolve_part
    h = fyheat.read(make_fyheat(tmp_path / "a.fyheat"))
    table, cmap = fyheat.parts_table(h)
    assert cmap.layout == pd.LAYOUT_ROWS and pd.map_problems(cmap) == []
    data = pd.extract(table, cmap)
    nets = ("+5V", "+3V3", "GND")
    parts = [resolve_part(n, "SOIC-8_3.9x4.9mm", "top", True, {}, PartSetup())
             for n in ("U1", "U2", "R1")]
    plan = pd.plan(data, parts, {}, nets=nets)
    by = {p.designator: p for p in plan.parts}
    assert by["U1"].rails_power == pytest.approx(0.98)
    # The regulator's power is its loss: in less out.
    assert by["U2"].rails_power == pytest.approx(2.5 - 1.98)
    assert [k.delivers for k in by["U2"].sinks] == [False, True]
    assert by["R1"].fields[pd.POWER_W].new == pytest.approx(0.04)
    setups, changed = pd.apply({}, plan)
    assert changed == 3
    assert PartSetup.from_dict(setups["U2"]).sinks[1].delivers


# --- placing the copper ---------------------------------------------------------------

@pytest.fixture(scope="module")
def internal_test_design():
    from fyta.board import load_board
    from fyta.copper import build_copper
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    return board, build_copper(board).shapes


@pytest.fixture(scope="module")
def mesh(internal_test_design):
    from fyta.thermal.build import board_outline
    from fyta.thermal.mesh import build_mesh
    board, _shapes = internal_test_design
    outline = board_outline(board)
    return build_mesh(outline, [outline, outline], [1, 32], max_area_mm2=MESH)


def test_place_keeps_the_watts(tmp_path, mesh):
    from fyta.thermal import copper_heat as ch
    c = fyheat.read(make_fyheat(tmp_path / "a.fyheat")).copper
    q, info = ch.place(c, mesh, [1, 32], ["F.Cu", "B.Cu"])
    assert q.shape == (2, mesh.n_nodes)
    assert q.sum() == pytest.approx(c.total_w, rel=1e-6)
    assert q[0].sum() == pytest.approx(0.5 + 0.1, rel=1e-6)    # the vias half each
    assert q[1].sum() == pytest.approx(0.25 + 0.1, rel=1e-6)
    assert info.placed_w == pytest.approx(c.total_w, rel=1e-6)
    assert info.vias_w == pytest.approx(0.2, rel=1e-6) and not info.unmatched
    # The heat is where the file put it: the patch and the vias, not the far end.
    hot = mesh.xy[q[1] > 1e-9]
    assert hot[:, 0].max() < 121.0 + 2 * np.sqrt(2 * MESH)
    assert any(n.startswith("Copper heating from FYPA: 0.95 W") for n in ch.describe(info))


def test_place_matches_layers_by_id_then_name(tmp_path, mesh):
    from fyta.thermal import copper_heat as ch
    layers = [{"id": 99, "name": "f.cu"}, {"id": 7, "name": "In1"}, {"id": 32, "name": "Bot"}]
    xy = _grid_tris(100.0, -105.0, 110.0, -95.0, 2)
    w = np.full(len(xy), 0.1, np.float32)
    path = make_fyheat(tmp_path / "l.fyheat", layers=layers,
                       tri={0: (xy, w), 1: (xy, w), 2: (xy, w)},
                       vias=(np.array([[105.0, -100.0]], np.float32),
                             np.array([[0, 2]], np.int32), np.array([0.3], np.float32)))
    c = fyheat.read(path).copper
    assert ch.match_layers(c.layer_table, [1, 32], ["F.Cu", "B.Cu"]) == {0: 0, 2: 1}
    q, info = ch.place(c, mesh, [1, 32], ["F.Cu", "B.Cu"])
    assert info.unmatched == [("In1", pytest.approx(0.8))]
    # The via spans all three: its heat is shared by the two this board has.
    assert q[0].sum() == pytest.approx(0.8 + 0.15) and q[1].sum() == pytest.approx(0.95)
    assert any("In1 left out" in n for n in ch.describe(info))


def test_place_splits_large_triangles_and_snaps_strays(tmp_path, mesh):
    from fyta.thermal import copper_heat as ch
    # One triangle over most of the board: split, its heat spread, not at one node.
    big = np.array([[[90.0, -112.0], [130.0, -112.0], [110.0, -90.0]]], np.float32)
    # One whose centre is off the board.
    off = np.array([[[140.0, -100.0], [141.0, -100.0], [140.0, -99.0]]], np.float32)
    path = make_fyheat(tmp_path / "s.fyheat", tri={
        0: (np.concatenate([big, off]), np.array([1.0, 0.2], np.float32))},
        vias=(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.int32),
              np.zeros(0, np.float32)))
    q, info = ch.place(fyheat.read(path).copper, mesh, [1, 32], ["F.Cu", "B.Cu"])
    assert q[0].sum() == pytest.approx(1.2, rel=1e-6)
    assert info.off_mesh_w == pytest.approx(0.2, rel=1e-6)
    assert np.count_nonzero(q[0] > 1e-6) > 20
    assert q[0].max() < 0.25


# --- through a run --------------------------------------------------------------------

def _project(tmp_path, copper_on=True, **ts):
    from fyta.project_file import ProjectFile
    pf = ProjectFile(design_path=str(KICAD_INTERNAL_TEST_DESIGN))
    pf.parts = {"U1": {"power_w": 1.0, "package": "SOT-223"}}
    pf.thermal_settings = {"mesh_max_area_mm2": MESH, **ts}
    h = fyheat.read(make_fyheat(tmp_path / "a.fyheat", parts=False))
    copy = fyheat.write_copper(h, tmp_path / "board.copper.fyheat")
    pf.copper_heat = {"file": str(copy), "on": copper_on, "planes_w": 0.75, "vias_w": 0.2}
    return pf


def test_run_adds_the_copper_heating(internal_test_design, tmp_path):
    from fyta.analysis import run_analysis
    board, shapes = internal_test_design
    a = run_analysis(board, shapes, _project(tmp_path))
    assert a.result.power_in_w == pytest.approx(1.95, rel=1e-5)
    assert abs(a.result.balance_error_w) < 1e-6
    assert a.info.copper_heat_w == pytest.approx(0.95, rel=1e-5)
    assert a.to_dict()["copper_heat_w"] == pytest.approx(0.95, rel=1e-5)
    assert any(n.startswith("Copper heating from FYPA") for n in a.info.notes)
    # With the spread too: both in node_heat_w.
    a = run_analysis(board, shapes, _project(tmp_path, spread_power_w=1.0))
    assert a.model.node_heat_w.sum() == pytest.approx(1.95, rel=1e-5)
    off = run_analysis(board, shapes, _project(tmp_path, copper_on=False))
    assert off.result.power_in_w == pytest.approx(1.0)


def test_scenario_scales_the_copper_by_the_square(internal_test_design, tmp_path):
    from fyta.scenarios import Scenario, run_scenario
    board, shapes = internal_test_design
    r = run_scenario(board, shapes, _project(tmp_path), Scenario(power_scale=2.0))
    assert r.analysis.result.power_in_w == pytest.approx(2.0 + 4 * 0.95, rel=1e-5)


def test_missing_copy_is_noted(internal_test_design, tmp_path):
    from fyta.analysis import run_analysis
    board, shapes = internal_test_design
    pf = _project(tmp_path)
    pf.copper_heat["file"] = str(tmp_path / "gone.copper.fyheat")
    a = run_analysis(board, shapes, pf)
    assert a.result.power_in_w == pytest.approx(1.0)
    assert any("gone.copper.fyheat is missing" in n for n in a.info.notes)


# --- the project file, the Checklist and the design checks -------------------------------

def test_project_file_round_trip(tmp_path):
    from fyta.project_file import ProjectFile
    pf = _project(tmp_path)
    path = tmp_path / "board.fyta"
    pf.save(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["copper_heat"]["file"] == "board.copper.fyheat"         # relative on disk
    back = ProjectFile.load(path)
    assert back.copper_heat["file"] == str((tmp_path / "board.copper.fyheat").resolve())
    assert back.copper_heat["on"] is True
    assert "copper_heat" not in ProjectFile().to_dict(tmp_path)


def test_setup_key_sees_the_copper_heating(internal_test_design, tmp_path):
    from fyta.solve_cache import setup_key
    board, _shapes = internal_test_design
    pf = _project(tmp_path)
    k = setup_key(board, pf)
    pf.copper_heat = {**pf.copper_heat, "on": False}
    assert setup_key(board, pf) != k


def test_checklist(internal_test_design, tmp_path):
    from fyta.checklist import find_gaps
    board, _shapes = internal_test_design
    pf = _project(tmp_path)
    pf.parts = {}
    ids = {g.id for g in find_gaps(board, pf)}
    assert "no-power" not in ids and not {"copper-heat-missing", "copper-heat-stale"} & ids
    pf.copper_heat["design_sha256"] = "0" * 64
    assert "copper-heat-stale" in {g.id for g in find_gaps(board, pf)}
    pf.copper_heat["design_sha256"] = fyheat.file_sha256(fyheat.board_document(board))
    assert "copper-heat-stale" not in {g.id for g in find_gaps(board, pf)}
    pf.copper_heat["file"] = str(tmp_path / "gone.fyheat")
    assert "copper-heat-missing" in {g.id for g in find_gaps(board, pf)}
    pf.copper_heat["on"] = False
    assert "no-power" in {g.id for g in find_gaps(board, pf)}


def test_design_warnings(internal_test_design, tmp_path):
    board, _shapes = internal_test_design
    h = fyheat.read(make_fyheat(tmp_path / "a.fyheat"))
    assert fyheat.design_warnings(h, board) == []
    h.manifest["design"] = {"name": "Other.kicad_pcb", "sha256": None}
    h.manifest["board_bounds_mm"] = [0, 0, 40, 22]
    warn = fyheat.design_warnings(h, board)
    assert any("Other.kicad_pcb" in w for w in warn)
    assert any("outline" in w for w in warn)
    h.manifest["design"] = {"name": "x", "sha256": "f" * 64}
    assert any("different version" in w for w in fyheat.design_warnings(h, board))


# --- the window -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("qsettings")))
    app = QApplication.instance() or QApplication([])
    from fyta.viewer.prefs import save_show_setup_chooser
    save_show_setup_chooser(False)
    yield app


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    from fyta.viewer.window import FytaWindow
    d = tmp_path_factory.mktemp("kicad")
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    w = FytaWindow()
    w.show()
    w.open_design(d / KICAD_INTERNAL_TEST_DESIGN.name)
    assert w.wait_loaded(120000)
    yield w
    w.editor._baseline = None
    w.close()


def test_window_takes_in_the_copper_heating(window, tmp_path):
    from pathlib import Path
    w = window
    assert w.fypa_heat_act.isEnabled()
    w.fypa_heat_dialog = None
    # Read on a worker thread, the window staying live; the dialog when it lands.
    assert w.open_fypa_heat(make_fyheat(tmp_path / "a.fyheat"))
    assert w.wait_fypa_heat()
    dlg = w.fypa_heat_dialog
    assert dlg is not None
    assert dlg.parts.isChecked() and dlg.copper.isChecked() and "0.95 W" in dlg.copper.text()
    text = dlg.balance_text()
    assert "supplies deliver 4 W" in text and "1.51 W is in no part" in text
    # Within a percent: they agree, and there is nothing to say.
    totals = dlg.heat.manifest["totals_w"]
    totals["supplies"] = 2.4905
    assert dlg.balance_text() == ""
    totals["supplies"] = 2.0
    assert "490 mW more than the supplies deliver" in dlg.balance_text()
    totals["supplies"] = 4.0
    dlg.parts.setChecked(False)
    assert dlg.choice() == (False, True)
    dlg.accept()
    assert w.wait_fypa_heat()                   # the copy, also on a worker thread
    entry = w.project.copper_heat
    copy = Path(entry["file"])
    assert copy.is_file() and copy.name.endswith(".copper.fyheat") and entry["on"]
    assert entry["planes_w"] == pytest.approx(0.75, rel=1e-6)
    row = w.parts_tab.copper_heat
    assert not row.isHidden() and row.on.isChecked() and "0.95 W" in row.amount.text()
    assert "0.95 W copper" in w.parts_tab.summary.text()
    row.on.setChecked(False)
    assert w.project.copper_heat["on"] is False
    assert "copper" not in w.parts_tab.summary.text()
    w.remove_copper_heat()
    assert w.project.copper_heat == {} and not copy.exists() and row.isHidden()


def test_window_opens_the_part_power_on_the_review(window, tmp_path):
    w = window
    h = fyheat.read(make_fyheat(tmp_path / "a.fyheat", copper=False))
    dlg = w.take_fypa_heat(h, True, False)
    assert dlg is not None and dlg.pages.currentIndex() == 1
    by = {p.designator: p for p in dlg.plan.parts}
    assert by["U1"].rails_power == pytest.approx(0.98)
    dlg.reject()
    assert w.project.copper_heat == {}


def test_window_refuses_a_file_it_cannot_read(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    bad = tmp_path / "bad.fyheat"
    bad.write_bytes(b"nope")
    window.fypa_heat_dialog = None
    assert window.open_fypa_heat(bad)
    assert window.wait_fypa_heat()
    assert said and "not a zip" in said[0] and window.fypa_heat_dialog is None
