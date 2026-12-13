"""Sandbox boards in the viewer, off screen: the board window (size, the
stackups offered, rows added, removed and changed), a new board opening in
editor mode, File > Edit Sandbox Board… keeping the setup, and the
launcher's Sandbox card."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fyta.importers import sandbox as sb  # noqa: E402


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


@pytest.fixture(autouse=True)
def _no_real_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    def refuse(box):
        raise AssertionError(f"a dialog opened in a test: {box.windowTitle()}: {box.text()}")
    monkeypatch.setattr(QMessageBox, "exec", refuse)


def _dialog(board=None):
    from fyta.viewer.sandbox_dialog import SandboxBoardDialog
    return SandboxBoardDialog(None, board)


def _ok(dlg):
    from PySide6.QtWidgets import QDialogButtonBox
    return dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)


def test_the_window_starts_on_the_4_layer_board(qapp):
    dlg = _dialog()
    assert dlg.preset_combo.currentText() == "4-layer"
    assert dlg.table.rowCount() == 4
    assert dlg.board().to_dict() == sb.board_from_preset("4-layer").to_dict()
    assert "1.60" in dlg.thickness_label.text()
    assert _ok(dlg).isEnabled() and not dlg.problem_label.isVisible()


def test_picking_a_stackup_keeps_the_size(qapp):
    dlg = _dialog()
    dlg.width_spin.setValue(120.0)
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("8-layer"))
    dlg._on_preset(dlg.preset_combo.currentIndex())
    b = dlg.board()
    assert b.n_layers == 8 and b.width_mm == 120.0 and b.preset == "8-layer"
    # The last row's dielectric is not editable: there is none below the bottom.
    assert not dlg._spin(7, 2).isEnabled() and dlg._spin(6, 2).isEnabled()


def test_a_changed_row_reads_custom(qapp):
    dlg = _dialog()
    dlg._fill(0).setCurrentIndex(dlg._fill(0).findData(sb.FILL_SOLID))
    assert dlg.preset_combo.currentText() == "Custom"
    b = dlg.board()
    assert b.layers[0].solid and b.layers[0].to_dict()["net"] == "GND"
    assert b.preset == ""


def test_add_and_remove_layers(qapp):
    dlg = _dialog()
    dlg.add_layer()
    names = [L.name for L in dlg.layers()]
    assert names == ["Top", "Inner 1", "Inner 2", "Inner 3", "Bottom"]
    assert not dlg.layers()[3].solid
    dlg.table.selectRow(1)
    dlg.remove_layer()
    names = [L.name for L in dlg.layers()]
    assert names == ["Top", "Inner 1", "Inner 2", "Bottom"]
    # The Inner 2 (power) plane is now Inner 1; the bare one added is Inner 2.
    assert [L.fill for L in dlg.layers()] == ["bare", "solid", "bare", "bare"]
    dlg.table.selectRow(0)
    dlg.remove_layer()                  # never the top or the bottom
    assert dlg.table.rowCount() == 4 and not dlg.remove_btn.isEnabled()


def test_two_layers_with_one_name_cannot_be_saved(qapp):
    dlg = _dialog()
    dlg.table.item(1, 0).setText("Top")
    assert not _ok(dlg).isEnabled()
    assert "differ" in dlg.problem_label.text()


def test_a_partial_layer_takes_a_coverage(qapp):
    dlg = _dialog()
    assert not dlg._spin(0, 4).isEnabled()
    dlg._fill(0).setCurrentIndex(dlg._fill(0).findData(sb.FILL_PARTIAL))
    assert dlg._spin(0, 4).isEnabled()
    dlg._spin(0, 4).setValue(40)
    top = dlg.board().layers[0]
    assert top.partial and top.coverage == pytest.approx(0.4)


def test_outline_holes_pours_and_part_copper(qapp):
    dlg = _dialog()
    assert not dlg.corner_spin.isEnabled() and not dlg.points_edit.isEnabled()
    dlg.shape_combo.setCurrentIndex(dlg.shape_combo.findData(sb.OUTLINE_ROUNDED))
    assert dlg.corner_spin.isEnabled()
    dlg.corner_spin.setValue(5.0)
    assert dlg.board().outline == sb.OUTLINE_ROUNDED and dlg.board().corner_mm == 5.0
    dlg.shape_combo.setCurrentIndex(dlg.shape_combo.findData(sb.OUTLINE_POLYGON))
    assert dlg.points_edit.isEnabled() and not dlg.width_spin.isEnabled()
    assert not _ok(dlg).isEnabled()                      # no corners yet
    dlg.points_edit.setPlainText("0, 0\n120, 0\n120, 70\n0, 70")
    assert _ok(dlg).isEnabled() and dlg.width_spin.value() == pytest.approx(120)
    dlg.points_edit.setPlainText("0, 0\nwhat")
    assert "Line 2" in dlg.problem_label.text()
    dlg.points_edit.setPlainText("0, 0\n120, 0\n120, 70\n0, 70")

    dlg.add_hole()
    assert dlg.board().holes == [sb.SandboxHole(4.0, 4.0, 3.2)]
    dlg.add_pour()
    pour = dlg.board().pours[0]
    assert (pour.layer, pour.w_mm, pour.net) == ("Top", 20.0, "GND")
    dlg.pours_table.cellWidget(0, 0).setCurrentText("Bottom")
    assert dlg.board().pours[0].layer == "Bottom"
    assert _ok(dlg).isEnabled()
    dlg.pours_table.selectRow(0)
    dlg.remove_pour()
    assert dlg.board().pours == []

    assert dlg.board().part_copper_mm == sb.DEFAULT_PART_COPPER_MM
    dlg.part_copper_check.setChecked(False)
    assert dlg.board().part_copper_mm is None and not dlg.part_copper_spin.isEnabled()


def test_the_edit_window_shows_the_stackup_tabs_changes(qapp, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from fyta.viewer import sandbox_dialog as sd
    seen = {}

    def accept(self):
        seen["board"] = self.board()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(sd.SandboxBoardDialog, "exec", accept)
    section = sb.board_from_preset("2-layer").to_dict()
    # Unchanged: nothing to save.
    assert sd.edit_sandbox_board(None, section) is None
    new = sd.edit_sandbox_board(None, section, {"Dielectric 1": {"thickness_mm": 1.0}})
    assert new is not None and new.layers[0].gap_below_mm == pytest.approx(1.0)
    assert seen["board"].preset == ""


def _opened(path):
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    w.open_design(path, clean=False)
    assert w.wait_loaded(120000) and w.board is not None
    return w


def _closed(w):
    w.editor._baseline = None
    w.close()


def test_a_new_board_opens_in_editor_mode_and_edits_keep_the_setup(qapp, tmp_path,
                                                                   monkeypatch):
    from PySide6.QtWidgets import QApplication

    from fyta.project_file import ProjectFile
    from fyta.viewer import help_tips
    monkeypatch.setattr(help_tips, "show_tip", lambda *a, **k: None)
    path = sb.create_sandbox_design(tmp_path / "gui", preset="4-layer", width_mm=80,
                                    height_mm=60)
    w = _opened(path)
    try:
        for _ in range(5):
            QApplication.processEvents()
        assert w.board.kind == "sandbox"
        assert w.editor_act.isChecked()
        assert w.edit_sandbox_act.isVisible() and w.edit_sandbox_act.isEnabled()
        ids = {g.id for g in w.checklist.gaps}
        assert "no-parts" in ids

        w.project.placed_parts = [{"designator": "U1", "x_mm": 40, "y_mm": 30, "w_mm": 8,
                                   "h_mm": 8}]
        w.project.parts = {"U1": {"power_w": 1.0}}
        w.project.stackup_overrides = {"Dielectric 2": {"thickness_mm": 1.0}}
        w._save_project()
        new = sb.board_from_preset("6-layer", 90, 70)
        from fyta.viewer import sandbox_dialog as sd
        monkeypatch.setattr(sd, "edit_sandbox_board", lambda *a, **k: new)
        w._on_edit_sandbox()
        assert w.wait_loaded(120000)
        assert [c.name for c in w.board.stackup.copper] == \
            ["Top", "Inner 1", "Inner 2", "Inner 3", "Inner 4", "Bottom"]
        assert [c.designator for c in w.board.components] == ["U1"]
        pf = ProjectFile.load(path)
        assert pf.parts == {"U1": {"power_w": 1.0}}
        assert pf.stackup_overrides == {}
        assert pf.sandbox["width_mm"] == 90
    finally:
        _closed(w)


def test_parts_placed_and_copper_drawn_in_editor_mode(qapp, tmp_path, monkeypatch):
    from fyta.project_file import ProjectFile
    from fyta.viewer import help_tips
    monkeypatch.setattr(help_tips, "show_tip", lambda *a, **k: None)
    path = sb.create_sandbox_design(tmp_path / "edit", preset="4-layer", width_mm=80,
                                    height_mm=60)
    w = _opened(path)
    try:
        ed = w.editor
        ed.set_active(True)
        assert ed.copper_btn.isVisible()

        def pads():
            x = w.board.extract
            return {x.nets[r.net_index].name for r in x.regions}
        # A part placed stands on copper at once, drawn in the view.
        ed.place_btn.setChecked(True)
        des = ed.place(30, 20, 40, 30)
        assert des is not None and f"{des}_PAD" in pads()
        assert any(net == f"{des}_PAD" for _lid, net in w.copper.shapes)
        # Place Copper on the layer shown.
        ed.copper_btn.setChecked(True)
        assert not ed.place_btn.isChecked()
        w.view.layer_index = 3                      # Bottom
        assert ed.place_copper(5, 5, 25, 15)
        assert not ed.copper_btn.isChecked()
        pours = ProjectFile.load(path).sandbox["pours"]
        assert pours == [{"layer": "Bottom", "x_mm": 5.0, "y_mm": 5.0, "w_mm": 20.0,
                          "h_mm": 10.0, "net": "GND"}]
        assert any(lid == 32 for lid, _net in w.copper.shapes)
        # Off the board: refused, nothing saved.
        assert not w.add_sandbox_pour("Top", 200, 200, 210, 210)
        assert len(ProjectFile.load(path).sandbox["pours"]) == 1
    finally:
        _closed(w)


def test_no_place_copper_on_other_designs(qapp):
    from tests.conftest import KICAD_INTERNAL_TEST_DESIGN
    w = _opened(KICAD_INTERNAL_TEST_DESIGN)
    try:
        w.editor.set_active(True)
        assert not w.editor.copper_btn.isVisible()
        w.editor.arm_copper()
        assert not w.editor.copper_btn.isChecked()
        assert not w.add_sandbox_pour("F.Cu", 0, 0, 5, 5)
    finally:
        w.editor.set_active(False)
        _closed(w)


def test_the_example_runs_in_the_window(qapp, tmp_path):
    import shutil

    from fyta.examples import example_designs
    src = next(p for _l, p, _d in example_designs() if p.name == "Sandbox_Board.fyta")
    copy = tmp_path / src.name
    shutil.copy(src, copy)
    w = _opened(copy)
    try:
        assert sorted(c.designator for c in w.board.components) == ["Q1", "U1", "U2"]
        assert not w.editor_act.isChecked()          # it has parts: no editor mode forced
        w.run()
        assert w.wait_solved(300000) and w.analysis is not None
        rows = {r.designator: r for r in w.analysis.part_rows}
        assert set(rows) == {"Q1", "U1", "U2"}
        assert all(r.t_junction_c is not None and r.t_junction_c > 40 for r in rows.values())
    finally:
        _closed(w)


def test_another_design_has_no_edit_sandbox_entry(qapp):
    from tests.conftest import KICAD_INTERNAL_TEST_DESIGN
    w = _opened(KICAD_INTERNAL_TEST_DESIGN)
    try:
        assert not w.edit_sandbox_act.isVisible()
    finally:
        _closed(w)


def test_the_launcher_has_a_sandbox_card(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QPushButton

    from fyta.viewer import sandbox_dialog as sd
    from fyta.viewer.launcher import LauncherWindow
    lw = LauncherWindow()
    try:
        buttons = [b for b in lw.findChildren(QPushButton) if b.text() == "New Sandbox Board…"]
        assert len(buttons) == 1
        opened = []
        monkeypatch.setattr(sd, "new_sandbox_dialog", lambda *a, **k: None)
        monkeypatch.setattr(lw, "open_design", lambda p, clean=False: opened.append(p))
        buttons[0].click()
        assert opened == []                 # cancelled: nothing opens
        made = tmp_path / "made.fyta"
        monkeypatch.setattr(sd, "new_sandbox_dialog", lambda *a, **k: made)
        buttons[0].click()
        assert opened == [made]
        lw.open_sandbox_example()
        assert opened[-1].name == "Sandbox_Board.fyta" and opened[-1].is_file()
    finally:
        lw.close()
