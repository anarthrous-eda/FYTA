"""The 3D model in the window, off screen, on a copy of the chassis fixture:
import through the dialog, the 3D models panel, the 3D Model tab, the board
view drawing the model, a run with it and its temperatures."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

DATA = Path(__file__).resolve().parent / "data" / "chassis"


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
def design(tmp_path_factory):
    d = tmp_path_factory.mktemp("chassis")
    shutil.copytree(DATA, d, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return d / "carrier_board.kicad_pcb"


@pytest.fixture(scope="module")
def window(qapp, design):
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    w.open_design(design)
    assert w.wait_loaded(120000)
    w.project.thermal_settings = {**w.project.thermal_settings, "mesh_max_area_mm2": 40.0}
    yield w
    w.editor._baseline = None
    w.close()


def test_import_through_the_dialog(window, design, monkeypatch):
    from PySide6.QtWidgets import QDialog, QFileDialog

    from fyta.viewer import chassis_import
    w = window
    step = design.parent / "enclosure_cast_aluminium.step"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(step), ""))
    seen = {}

    def run_dialog(self):
        seen["found"] = self.proposal.found.part
        seen["pairs"] = self.pairs.rowCount()
        # The preview has the model's parts and the design's outline.
        seen["preview"] = len(self.preview._parts)
        self._accept()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(chassis_import.ImportModelDialog, "exec", run_dialog)
    w.chassis.import_model()
    assert seen["found"] == "PCBA/carrier_board"
    assert seen["pairs"] == 8                      # the board and its 7 parts
    assert seen["preview"] >= 20
    s = w.chassis.setup()
    assert s.placed and s.enclosure and s.board_part == "PCBA/carrier_board"
    assert s.file == str(step)
    # Saved relative to the design.
    assert w.project.thermal_settings["chassis"]["file"] == step.name
    assert w.view3d_act.isChecked()


def test_panel_lists_every_solid(window):
    from fyta.viewer.models_panel import G_BODIES, G_MODEL, G_REPLACED
    p = window.chassis.panel
    keys = set(p._items)
    assert {G_MODEL, G_REPLACED, G_BODIES} <= keys
    assert {"model:lid", "model:base", "model:gap_pad_U1", "model:PCBA/U1",
            "model:PCBA/carrier_board", "body:U1"} <= keys
    # Replaced parts are hidden unless asked for; the rest drawn.
    v = window.view
    assert "model:PCBA/U1" not in p.shown_replaced()
    assert {m.key for m in v.models} >= {"model:lid", "model:PCBA/carrier_board"}
    # Hiding the lid and fading the base reach the board view.
    p._rows["model:lid"].eye.setVisibleState(False)
    p._rows["model:base"].transp.setStep(4)
    assert "model:lid" in v.hidden_solids
    assert v.solid_alpha["model:base"] == pytest.approx(0.5)
    p._isolate("model:base")                       # Shift+click: only the base
    assert "body:U1" in v.hidden_solids and "model:base" not in v.hidden_solids
    p._isolate("model:base")                       # again: the rest back
    assert "body:U1" not in v.hidden_solids and "model:lid" in v.hidden_solids
    p.show_all()
    # The tab lists the parts and the contacts.
    tab = window.chassis.tab
    assert tab.parts.rowCount() >= 9
    assert tab.contacts.rowCount() >= 10


def test_role_from_the_panel_and_run(window):
    w = window
    w.chassis.set_role("PCBA/MEZZ_ASIC", "one temperature")
    w.chassis.set_material("base", "Aluminium 6061-T6")
    s = w.chassis.setup()
    assert s.solids["base"].material == "Aluminium 6061-T6"
    w.run()
    assert w.wait_solved(180000)
    from PySide6.QtWidgets import QApplication
    QApplication.processEvents()
    a = w.analysis
    assert a.chassis is not None and a.chassis.enclosure is not None
    cres = a.result.extras["chassis"]
    assert "lid" in cres.solids
    # Temperatures in the panel and on the tab; the model coloured by them.
    p = w.chassis.panel
    assert p._items["model:lid"].text(2)
    assert any(m.temps is not None for m in w.view.models)
    assert "Inside the model" in w.chassis.tab.results.text()


def test_remove(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    window.chassis.remove_model()
    assert not window.chassis.setup().file
    assert not window.view.models
    assert "group:model" not in window.chassis.panel._items
