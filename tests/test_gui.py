"""The window and launcher on a copy of the public KiCad sandbox, off screen:
load, enter a part's power, run, the results tabs, stale marking, the board
view's readout and the report."""
from __future__ import annotations

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import KICAD_SANDBOX  # noqa: E402


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("qsettings")))
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    """A private copy, so the project file written beside it stays out of the repo."""
    d = tmp_path_factory.mktemp("kicad")
    for f in KICAD_SANDBOX.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    return d / KICAD_SANDBOX.name


@pytest.fixture(scope="module")
def window(qapp, design):
    from heta.viewer.window import HetaWindow
    w = HetaWindow()
    w.show()
    w.open_design(design)
    assert w.wait_loaded(120000)
    assert w.board is not None
    yield w
    w.close()


def _row(table, text: str) -> int:
    for r in range(table.rowCount()):
        it = table.item(r, 0)
        if it is not None and it.text() == text:
            return r
    raise AssertionError(f"{text} not in the table")


def test_launcher(qapp):
    from PySide6.QtWidgets import QLabel

    from heta.viewer.launcher import LauncherWindow
    lw = LauncherWindow()
    texts = " ".join(lab.text() for lab in lw.findChildren(QLabel))
    assert "Hotspot &amp; Electro-Thermal Analyser" in texts
    assert lw.findChild(QLabel, "heroBoard") is not None
    lw.close()


def test_load_and_before_run(window):
    w = window
    assert w.windowTitle().startswith("HETA -- ")
    assert w.layer_list.count() == 2
    assert w.analysis is None
    assert w.checklist.open_count() >= 1           # no part has a power yet
    assert w.temps_tab.parts.rowCount() == 0
    assert not w.scale.isVisible()


def test_enter_power_and_run(window, design):
    w = window
    w.project.thermal_settings = {"mesh_max_area_mm2": 4.0}
    w.conditions_tab.fill()
    t = w.parts_tab.table
    r = _row(t, "U1")
    t.item(r, w.parts_tab.C_P).setText("750mW")
    assert w.project.parts["U1"]["power_w"] == pytest.approx(0.75)
    assert design.with_suffix(".heta").exists()        # saved beside the design
    assert any(p.designator == "U1" and p.dissipates for p in w.parts)
    w.run()
    assert w.wait_solved(120000)
    a = w.analysis
    assert a is not None
    assert a.result.power_in_w == pytest.approx(0.75)
    assert a.result.t_max_c > a.result.ambient_c
    assert w.temps_tab.parts.rowCount() == 1
    assert w.temps_tab.layers.rowCount() == 2
    assert w.temps_tab.kpi.texts()[0].endswith("hottest point")
    # The board view reads the solution back at the hotspot.
    la = a.layer_rows[0]
    v = w.view.value_at(*la.hotspot_xy)
    assert v == pytest.approx(la.t_max_c, abs=1e-6)
    for i in range(w.mode_combo.count()):
        w.mode_combo.setCurrentIndex(i)
    w.view3d_act.setChecked(True)
    w.view3d_act.setChecked(False)


def test_setup_change_marks_results_stale(window):
    w = window
    assert w.analysis is not None and not w._stale
    w.conditions_tab.ambient.setValue(40.0)
    assert w._stale
    assert w.project.thermal_settings["ambient_c"] == 40.0
    assert "out of date" in w.run_label.text()


def test_package_gives_junction(window):
    w = window
    t = w.parts_tab.table
    r = _row(t, "U1")
    t.item(r, w.parts_tab.C_PKG).setText("SOT-223")
    w.run()
    assert w.wait_solved(120000)
    (row,) = [p for p in w.analysis.part_rows if p.designator == "U1"]
    assert row.level == "FEM + 2R"
    assert row.t_junction_c is not None and row.t_junction_c > row.t_board_c
    assert row.status in ("pass", "warn", "fail")
    assert not w._stale


def test_report_from_window(window, tmp_path):
    from heta.report import build_report, write_report
    w = window
    rep = build_report(w.board, w.project, analysis=w.analysis, shapes=w.copper.shapes)
    assert len(rep.figures) == 2
    (out,) = write_report(rep, tmp_path / "r.html")
    html = out.read_text(encoding="utf-8")
    assert "U1" in html and "Temperature maps" in html
    pdf = write_report(rep, tmp_path / "r.pdf")[0]
    assert pdf.read_bytes()[:4] == b"%PDF"
