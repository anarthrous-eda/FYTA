"""Exercise the normal Setup controls against both targets on a disposable project."""
from __future__ import annotations

import os
import shutil

import pytest

from fyta.project_file import ProjectFile
from fyta.scenarios import CONDITION_LABELS, Scenario, ViaArray, load_scenarios
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from fyta.viewer.prefs import save_show_setup_chooser
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("setup-settings")))
    app = QApplication.instance() or QApplication([])
    save_show_setup_chooser(False)
    return app


@pytest.fixture
def win(app, tmp_path):
    from fyta.viewer.window import FytaWindow
    for file in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if file.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(file, tmp_path / file.name)
    board = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name
    project = ProjectFile(design_path=str(board), source_kind="kicad",
                          parts={"U1": {"power_w": 1.0, "tj_max_c": 125.0},
                                 "U2": {"power_w": 0.5, "excluded": True}},
                          thermal_settings={"ambient_c": 27.0, "emissivity": 0.85439,
                                            "mesh_max_area_mm2": 4.0})
    project.save(board.with_suffix(".fyta"))
    w = FytaWindow()
    w.resize(1060, 730)
    w.show()
    try:
        w.open_design(board)
        assert w.wait_loaded(30000)
        yield w
    finally:
        w.scenarios_tab.stop()
        assert w.scenarios_tab.wait(30)
        w.editor._baseline = None
        w.close()
        w.deleteLater()
        app.processEvents()


def test_select_edit_reset_and_reopen(win, monkeypatch, app):
    from PySide6.QtWidgets import QInputDialog

    tab, ui, c = win.scenarios_tab, win.setup_editor, win.conditions_tab
    assert c.fields.keys() <= CONDITION_LABELS.keys()
    assert c.field_pages.keys() == c.fields.keys()
    win.tabs.setCurrentWidget(tab)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("Moving air", True))
    tab.new_btn.click()
    s = tab.current()
    assert win.tabs.currentWidget() is c and ui.selector.currentData() == s.id
    assert not win.auto_act.isEnabled() and not win.part_data_act.isEnabled()
    assert "Editing" in win.scenario_indicator.open_button.text()
    assert win.run_btn.text() == "Run Scenario"
    c.show_page("convection")
    page = c.pages.currentRow()
    c.h_mode.setCurrentIndex(c.h_mode.findData("forced"))
    c.air_speed.setValue(2)
    assert s.conditions == {"h_mode": "forced", "air_speed_m_s": 2}
    assert c.h_mode.property("scenarioChange") and len(ui.items) == 2
    assert win.project.thermal_settings["emissivity"] == 0.85439
    assert "h_mode" not in win.project.thermal_settings
    ui.selector.setCurrentIndex(0)
    assert c.h_mode.currentData() == "natural" and not c.air_speed.isEnabled()
    assert c.pages.currentRow() == page and win.auto_act.isEnabled()
    assert not ui.panel.isVisible() and not c.h_mode.property("scenarioChange")
    c.ambient.setValue(31)
    ui.selector.setCurrentIndex(1)
    assert c.ambient.value() == 31 and c.air_speed.value() == 2
    assert c.pages.currentRow() == page and c.air_speed.isEnabled()
    c.mesh_quality.setCurrentIndex(c.mesh_quality.findData("draft"))
    c.enclosure.setChecked(True)
    c.box_l.setValue(315)
    c.air_input.setCurrentIndex(c.air_input.findData("volume"))
    c.duct_w.setValue(80)
    c._add_contact()
    assert s.conditions["mesh_quality"] == "draft" and s.conditions["box_l_mm"] == 315
    assert s.conditions["duct_width_mm"] == 80 and len(s.conditions["contacts"]) == 1
    assert "emissivity" not in s.conditions
    saved = ProjectFile.load(win._project_file())
    assert load_scenarios(saved) == [s]
    assert saved.thermal_settings["h_mode"] == "natural"
    tab.set_design(select_base=True)
    assert ui.selector.currentIndex() == 0
    ui.selector.setCurrentIndex(1)
    assert tab.current() == s and c.box_l.value() == 315 and c.contacts.rowCount() == 1
    item = next(x for x in ui.items if x.key == "box_l_mm")
    ui.focus(item)
    assert c.pages.currentRow() == c.field_pages["box_l_mm"]
    ui.reset(item)
    assert "box_l_mm" not in tab.current().conditions and c.box_l.value() == 200
    app.processEvents()
    assert win.width() == 1060
    win.scenario_indicator.base_button.click()
    assert win.editing_scenario is None and win.run_btn.text() == "Run"


def test_scenario_stackup_inherits_project_overrides(win):
    from fyta.viewer.stackup_view import CHOICE_ROLE, EDITED_ROLE

    tab, st = win.scenarios_tab, win.stackup_tab
    win.tabs.setCurrentWidget(st)
    cu = [i for i, ply in enumerate(st._plies) if ply.kind == "copper"]
    top, bottom = cu[0], cu[-1]
    d = next(i for i, ply in enumerate(st._plies) if ply.kind == "dielectric")
    name = st._plies[d].name
    front = st._plies[top].name
    st.table.item(top, st.C_TH).setText("0.06mm")
    st.table.item(d, st.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
    s = tab.new_scenario("Copper")
    assert not st.table.item(top, st.C_TH).data(EDITED_ROLE)
    st.mirror_btn.setChecked(True)
    st.table.item(top, st.C_TH).setText("0.07mm")
    assert s.stackup == {st._plies[i].name: {"thickness_mm": 0.07} for i in (top, bottom)}
    assert win.project.stackup_overrides == {front: {"thickness_mm": 0.06}}
    assert win.board.stackup.plies[top].thickness_mm == 0.06
    assert st.section._plies[top].thickness_mm == 0.07
    st.table.item(d, st.C_MAT).setData(CHOICE_ROLE, "FR-4 (generic)")
    assert s.ply_materials[name] == "FR-4 (generic)"
    assert win.project.ply_materials[name] == "Isola 370HR"
    assert load_scenarios(ProjectFile.load(win._project_file())) == [s]
    st.table.item(d, st.C_MAT).setData(CHOICE_ROLE, "(base design)")
    assert not s.ply_materials and st.table.item(d, st.C_MAT).text() == "Isola 370HR"
    st._reset_row(top)
    assert not s.stackup and st._plies[top].thickness_mm == 0.06
    st.table.item(top, st.C_TH).setText("1oz")
    st.reset_btn.click()
    assert not s.stackup and win.project.stackup_overrides[front]["thickness_mm"] == 0.06


def test_scenario_part_cells_and_reset_all(win, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QMessageBox

    from fyta.heatsinks import Heatsink
    from fyta.viewer.heatsink_dialog import HeatsinkDialog

    tab, p, ui = win.scenarios_tab, win.parts_tab, win.setup_editor
    s = tab.new_scenario("Trial")
    win.tabs.setCurrentWidget(p)
    p.focus_part("U1", p.C_P)
    p.paste_text("750mW")
    assert s.parts == {"U1": {"power_w": 0.75}}
    p.paste_text("invalid")
    assert s.parts == {"U1": {"power_w": 0.75}}
    assert win.project.parts["U1"]["power_w"] == 1
    p.table.currentItem().setText("")
    assert "U1" not in s.parts and p.table.currentItem().text() == "1"
    p.focus_part("U2", p.C_EX)
    p.table.currentItem().setCheckState(Qt.CheckState.Unchecked)
    assert s.parts["U2"]["excluded"] is False and win.project.parts["U2"]["excluded"]
    p.add_sink.click()
    assert len(s.parts["U2"]["sinks"]) == 1 and "sinks" not in win.project.parts["U2"]
    p.sinks.item(0, p.S_I).setText("20mA")
    assert s.parts["U2"]["sinks"][0]["current_a"] == 0.02
    p.focus_part("U1", p.C_HS)
    monkeypatch.setattr(HeatsinkDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(HeatsinkDialog, "heatsink", lambda self: Heatsink())
    p.sink_btn.click()
    assert s.parts["U1"]["heatsink"] and "heatsink" not in win.project.parts["U1"]
    win.project.copper_heat = {"file": "example.fyheat", "planes_w": 1.5, "vias_w": 0.5}
    ui.scale.setValue(1.5)
    assert s.power_scale == 1.5
    assert "4.5 W copper" in p.summary.text() and p.copper_heat.amount.text().startswith("4.5 W")
    assert win.project.copper_heat["planes_w"] == 1.5
    tab.fill_boxes[0].setChecked(True)
    tab.add_vias(ViaArray("U1"))
    tab.add_vias(ViaArray("U2"))
    assert load_scenarios(ProjectFile.load(win._project_file())) == [s]
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    ui.reset_all.click()
    assert s == Scenario(name=s.name, id=s.id) and not ui.items
    assert win.project.parts["U2"]["excluded"] and p.selected_part() == "U1"


def test_scenario_runs_stay_separate(win, app):
    from fyta.viewer.board_view import MODE_CHANGE

    tab, ui, c = win.scenarios_tab, win.setup_editor, win.conditions_tab
    win.run()
    assert win.wait_solved(60000)
    design = win.analysis
    win.tabs.setCurrentWidget(c)
    first = tab.new_scenario("Warm")
    c.ambient.setValue(38)
    assert win.run_act.isEnabled()
    win.run_act.trigger()
    assert tab.wait(60) and first.id in tab.results
    assert win.tabs.currentWidget() is tab
    assert tab.overview.rowCount() == 2 and tab.overview.item(1, 3).text().startswith("+")
    tab._duplicate()
    other = tab.current()
    assert other.id != first.id and ui.selector.currentData() == other.id
    win.tabs.setCurrentWidget(win.parts_tab)
    win.parts_tab.focus_part("U1", win.parts_tab.C_P)
    win.parts_tab.paste_text("0.6")
    win.run_btn.click()
    assert tab.wait(60) and len(tab.results) == 2
    assert tab.results[other.id].analysis.settings.ambient_c == 38
    assert tab.results[first.id].analysis.parts != tab.results[other.id].analysis.parts
    assert not first.parts and win.analysis is design and not win._stale
    tab.overview.setCurrentCell(1, 0)
    assert win.editing_scenario is first
    tab.board_btn.click()
    assert win._shown is tab.results[first.id] and win.view.mode == MODE_CHANGE
    win.tabs.setCurrentWidget(c)
    ui.selector.setCurrentIndex(2)
    c.ambient.setValue(39)
    assert first.id in tab.results and other.id not in tab.results
    assert win._shown is tab.results[first.id] and c.ambient.value() == 39
    assert win.analysis is design and not win._stale
    ui.selector.setCurrentIndex(0)
    c.ambient.setValue(21)
    assert win._stale and not tab.results and win._shown is None
    assert first.conditions == {"ambient_c": 38} and other.conditions == {"ambient_c": 39}
    app.processEvents()
