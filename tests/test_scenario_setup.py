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
    assert win.scenario_indicator.open_button.text() == "Scenario  ·  Moving air"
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
    from fyta.viewer.board_view import MODE_COPPER, MODE_TEMPERATURE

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
    assert win._shown is tab.results[first.id] and win.view.mode == MODE_TEMPERATURE
    win.tabs.setCurrentWidget(c)
    ui.selector.setCurrentIndex(2)
    c.ambient.setValue(39)
    assert first.id in tab.results and other.id not in tab.results
    assert win._shown is None and c.ambient.value() == 39
    assert win.view.mode == MODE_COPPER and win.view.analysis is None
    assert win.temps_tab.analysis is None and win.editing_scenario is other
    assert win.analysis is design and not win._stale
    ui.selector.setCurrentIndex(0)
    c.ambient.setValue(21)
    assert win._stale and not tab.results and win._shown is None
    assert first.conditions == {"ambient_c": 38} and other.conditions == {"ambient_c": 39}
    app.processEvents()


def test_model_list_follows_unrun_scenario_without_loading_3d(win, app, monkeypatch):
    from fyta.viewer.models_panel import G_BODIES

    w, tab, v = win, win.scenarios_tab, win.view
    panel = w.chassis.panel
    w.tabs.setCurrentWidget(w.board_page)
    assert G_BODIES not in panel._items
    for ref in ("U1", "U2"):
        w.project.parts[ref]["body_height_mm"] = 1.5
    w._on_parts_changed()
    assert not v.three_d and not v.preview_bodies and not w._preview_body_cache
    assert G_BODIES in panel._items and "body:U1" in panel._items
    assert "body:U2" not in panel._items  # excluded in the base
    bounds = []
    with monkeypatch.context() as m:
        m.setattr(v.viewer, "fit_to_bounds", lambda *args: bounds.append(args))
        w.chassis.zoom_to("body:U1")
    assert bounds and not v.preview_bodies

    w.run()
    assert w.wait_solved(60000)
    assert panel._items["body:U1"].text(2)
    scenario = tab.new_scenario("Before a run")
    w.tabs.setCurrentWidget(w.board_page)
    assert v.analysis is None and "body:U1" in panel._items
    assert not panel._items["body:U1"].text(2)
    assert not v.preview_bodies and not w._preview_body_cache
    w.view3d_act.setChecked(True)
    app.processEvents()
    assert "U1" in v.preview_bodies and "body:U1" in panel._items
    scenario.parts["U1"] = {"excluded": True}
    tab._save(scenario)
    assert "U1" not in v.preview_bodies and "body:U1" not in panel._items
    w.view3d_act.setChecked(False)
    app.processEvents()
    assert "body:U1" not in panel._items
    w.scenario_indicator.base_button.click()
    assert panel._items["body:U1"].text(2)


def test_selection_across_all_tabs_and_run_from_board(win, app):
    from fyta.viewer.board_view import MODE_COPPER, MODE_HEAT_FLOW, MODE_TEMPERATURE

    w, tab, v = win, win.scenarios_tab, win.view
    chip = w.scenario_indicator
    s = tab.new_scenario("Air test")
    orientation = w.conditions_tab.orientation
    orientation.setCurrentIndex(orientation.findData("vertical"))
    assert v.gravity_dir == (0, -1, 0)
    w.conditions_tab.ambient.setValue(36)
    w.parts_tab.focus_part("U1", w.parts_tab.C_P)
    w.parts_tab.paste_text("0.65")
    w.tabs.setCurrentWidget(w.board_page)
    app.processEvents()
    assert "Air test" in chip.banner.text() and "Run Scenario" in chip.banner.text()
    # Leave only enough room for the prompt and a few pixels of the name.
    fm = chip.banner.fontMetrics()
    narrow = 22 + fm.horizontalAdvance("Scenario  ·    ·  Run Scenario (F5)") + 16
    chip.place_banner(0, narrow, narrow // 2, chip.banner.y())
    assert chip.banner.isVisible() and chip.banner.width() <= narrow
    assert "Air test" in chip.banner.text() and "Run Scenario" in chip.banner.text()
    w.view_toolbar.centre_controls(v.viewer.width())
    chip.menu.aboutToShow.emit()
    assert [a.data() for a in chip.menu.actions() if a.isChecked()] == [s.id]
    assert v.mode == MODE_COPPER and v.analysis is None
    assert v.part_power["U1"] == 0.65
    assert w.run_act.isEnabled() and not w.editor_act.isEnabled()
    w.run_act.trigger()
    # The base run's dialog, naming the scenario.
    from PySide6.QtWidgets import QPushButton
    dlg = w._solve_dialog
    assert dlg is not None and dlg.isVisible() and dlg.isModal()
    assert dlg.windowTitle() == "Solving Air test - Correlations"
    assert [b.text() for b in dlg.findChildren(QPushButton)] == ["Stop"]
    assert not w.run_btn.isEnabled() and "Running" in chip.banner.text()
    assert tab.wait(60) and w.tabs.currentWidget() is w.board_page
    assert w._solve_dialog is None and w.run_btn.isVisible()
    r = tab.results[s.id]
    assert v.analysis is r.analysis and v.mode == MODE_TEMPERATURE
    assert w.temps_tab.analysis is r.analysis and w.analysis is r.base
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_HEAT_FLOW))
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        assert chip.isVisible() and chip.open_button.text() == "Scenario  ·  Air test"
        assert w.editing_scenario is s and w._shown is r
        assert w.run_btn.text() == "Run Scenario"
    w.tabs.setCurrentWidget(w.board_page)
    assert v.mode == MODE_HEAT_FLOW and v.field(v.mode) is not None
    chip.menu.aboutToShow.emit()
    assert [a.text() for a in chip.menu.actions()] == ["Base design", "Air test"]
    chip.menu.actions()[0].trigger()
    assert w.tabs.currentWidget() is w.board_page
    assert v.mode == MODE_HEAT_FLOW and w.temps_tab.analysis is r.base
    assert v.gravity_dir == (0, 0, -1)
    assert w.setup_editor.selector.currentIndex() == 0 and tab.current() is None
    assert w.editor_act.isEnabled()
    chip.menu.aboutToShow.emit()
    assert chip.menu.actions()[0].isChecked()
    chip.menu.actions()[1].trigger()
    assert w.tabs.currentWidget() is w.board_page
    assert v.analysis is r.analysis and w.setup_editor.selector.currentData() == s.id
    w.tabs.setCurrentWidget(w.temps_tab)
    chip.base_button.click()
    assert w.temps_tab.analysis is r.base and v.analysis is r.base
    assert w.editing_scenario is None and w.run_btn.text() == "Run"


def _comparison_grid(w):
    from fyta.viewer.board_mode_menu import ComparisonGrid
    w.view_toolbar.mode_menu()
    action, = w.view_toolbar.mode.menu().actions()
    grid = action.defaultWidget()
    assert isinstance(grid, ComparisonGrid)
    return grid


def test_board_scenario_pair_keeps_the_design_and_swaps_both_views(win, app):
    import numpy as np
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from fyta.viewer.board_view import MODE_CHANGE, MODE_HEAT_FLOW, MODE_SWIPE, MODE_TEMPERATURE

    w, tab, v = win, win.scenarios_tab, win.view
    tab.new_scenario("Not run")
    cool = tab.new_scenario("Cool")
    w.conditions_tab.ambient.setValue(20)
    tab.run()
    assert tab.wait(60)
    warm = tab.new_scenario("Warm")
    w.conditions_tab.ambient.setValue(47)
    tab.run()
    assert tab.wait(60)
    a, b = tab.results[cool.id], tab.results[warm.id]
    design = w.analysis
    tab.compare_btn.click()
    app.processEvents()
    menu = w.view_toolbar.mode.menu()
    menu.popup(QPoint(20, 20))
    grid = menu.actions()[0].defaultWidget()
    picker = grid.reference
    assert [picker.itemText(i) for i in range(picker.count())] == ["Base design", "Cool"]
    picker.setCurrentIndex(1)
    assert menu.isVisible() and tab.current() is warm
    assert v.analysis is b.analysis and v.base is a.analysis
    assert v.mode == MODE_SWIPE and w.analysis is design and b.base is design
    assert "Cool" in grid.cells[0, 2].toolTip()
    grid.cells[0, 1].click()
    app.processEvents()
    chip = w.scenario_indicator
    assert chip.swap_button.isVisible()
    assert chip.banner.text().startswith("Cool")
    chip.swap_button.click()
    assert tab.current() is cool and v.base is b.analysis and v.analysis is a.analysis
    menu.popup(QPoint(20, 20))
    grid = menu.actions()[0].defaultWidget()
    assert grid.reference.currentData() == warm.id
    QTest.keyClick(menu, Qt.Key.Key_Right)
    QTest.keyClick(grid.cells[0, 2], Qt.Key.Key_Return)
    assert not menu.isVisible() and v.mode == MODE_CHANGE
    before = v.field(MODE_CHANGE).copy()
    assert before.max() < 0
    chip.swap_button.click()
    assert tab.current() is warm and v.mode == MODE_CHANGE
    assert chip.banner.accessibleName() == "Δ = Warm − Cool"
    assert "Warm − Cool" in chip.banner.text()
    np.testing.assert_allclose(v.field(MODE_CHANGE), -before)
    assert w.analysis is design and b.base is design
    w._cycle_mode(1)
    assert v.field_mode == MODE_HEAT_FLOW and v.mode == MODE_CHANGE
    _comparison_grid(w).cells[1, 1].click()
    assert v.mode == MODE_SWIPE and v.field_mode == MODE_HEAT_FLOW
    w.view3d_act.setChecked(True)
    assert v.mode == MODE_HEAT_FLOW
    _comparison_grid(w).cells[0, 1].click()
    assert v.field_mode == MODE_TEMPERATURE and v.base is a.analysis
    picker = _comparison_grid(w).reference
    picker.setCurrentIndex(0)
    assert v.mode == MODE_SWIPE and v.base is design and chip.swap_button.isHidden()
    picker.setCurrentIndex(1)
    assert v.base is a.analysis and tab.current() is warm
    # An invalidated result must immediately stop supplying Board data.
    del tab.results[cool.id]
    tab.resultsChanged.emit()
    assert v.base is design and w._board_reference_id is None
    assert chip.swap_button.isHidden() and not _comparison_grid(w).reference.isEnabled()
    w._select_scenario(None)
    assert v.analysis is design and v.base is None


def test_all_board_comparison_fields_use_the_selected_quantity_and_units(win, app):
    import numpy as np
    from fyta import display_units as du
    from fyta.viewer.board_view import MODES, MODE_CHANGE, MODE_SWIPE, air_field, face_field

    w, tab, v = win, win.scenarios_tab, win.view
    s = tab.new_scenario("More heat")
    w.conditions_tab.ambient.setValue(42)
    tab.run()
    assert tab.wait(60)
    result = tab.results[s.id]
    tab.compare_btn.click()
    xy = v.part_bodies["U1"][1].centroid

    def fields(a):
        return (a.result.t_nodes, a.model.heat_flow_density(a.result),
                a.model.power_density(a.result), air_field(a), face_field(a, a.result.h_nodes, 0.0))

    try:
        w.temperature_units.setCurrentIndex(w.temperature_units.findData(du.FAHRENHEIT))
        for row, (left, right) in enumerate(zip(fields(result.base), fields(result.analysis), strict=True)):
            field, title, _, unit = MODES[row]
            temp = row in (0, 3)
            factor, offset = (1.8, 32) if temp else (1, 0)
            _comparison_grid(w).cells[row, 1].click()
            app.processEvents()
            assert v.mode == MODE_SWIPE and v.field_mode == field
            assert w.view_toolbar.mode.text() == title
            assert v.mode_label()[1] == (du.unit(du.TEMP) if temp else unit)
            np.testing.assert_allclose(v.base_field(), left * factor + offset)
            np.testing.assert_allclose(v.field(v.mode), right * factor + offset)
            v._on_hover(xy.x, xy.y, True)
            assert v.mode_label()[1] in v.readout.text()
            _comparison_grid(w).cells[row, 2].click()
            assert v.mode == MODE_CHANGE and v.field_mode == field
            assert v.mode_label()[1] == (du.unit(du.DTEMP) if temp else unit)
            np.testing.assert_allclose(v.field(v.mode), (right - left) * factor, atol=1e-9)
            lo, hi = v.data_range()
            assert lo == -hi
            assert w.view_toolbar.overlay.active() == (row == 0)
            _comparison_grid(w).cells[row, 0].click()
            assert v.mode == field and v.swipe.isHidden()
    finally:
        w.temperature_units.setCurrentIndex(w.temperature_units.findData(du.CELSIUS))


def test_swipe_two_meshes_and_keyboard(win, app, monkeypatch):
    import numpy as np
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from fyta.viewer.board_view import MODE_CHANGE, MODE_SWIPE, MODE_TEMPERATURE

    w, tab, v = win, win.scenarios_tab, win.view
    gl = v.viewer
    w.tabs.setCurrentWidget(tab)
    s = tab.new_scenario("Extra vias")
    w.conditions_tab.ambient.setValue(44)
    w.conditions_tab.mesh_area.setValue(0.25)
    tab.add_vias(ViaArray("U1", 2, 2))
    assert not tab.compare_btn.isEnabled() and w.mode_combo.findData(MODE_SWIPE) < 0
    tab.run()
    assert tab.wait(60) and s.id in tab.results
    assert tab.compare_btn.isEnabled()
    tab.compare_btn.click()
    app.processEvents()
    assert v.mode == MODE_SWIPE and not v.three_d and v.swipe.isVisible()
    assert "Base design" in w.scenario_indicator.banner.text()
    assert "Extra vias" in w.scenario_indicator.banner.text()
    assert w.scenario_indicator.open_button.text() == "Scenario  ·  Extra vias"
    assert v.analysis.model.mesh.n_nodes != v.base.model.mesh.n_nodes
    assert gl._swipe_runs and gl._swipe_lines and gl._swipe_markers
    left, right = v.base_field(), v.field(MODE_TEMPERATURE)
    layers = v._drawn_2d()
    assert v.data_range() == pytest.approx((min(left[layers].min(), right[layers].min()),
                                            max(left[layers].max(), right[layers].max())))
    assert v.levels == pytest.approx(v.data_range())
    xy = v.part_bodies["U1"][1].centroid
    a, b = v.swipe_values_at(xy.x, xy.y)
    assert a is not None and b is not None and abs(b - a) > 0.1
    assert v.swipe_values_at(-1e6, -1e6) == (None, None)
    v._on_hover(xy.x, xy.y, True)
    assert "Base " in v.readout.text() and "ΔT" in v.readout.text()
    pose = gl.view_center_scale()
    h = v.swipe
    with monkeypatch.context() as m:
        m.setattr(gl, "set_mesh", lambda *a, **kw: pytest.fail("drag rebuilt the mesh"))
        h.setFocus()
        QTest.keyClick(h, Qt.Key.Key_Home)
        assert h.fraction == 0 and v.value_at(xy.x, xy.y) == b
        QTest.keyClick(h, Qt.Key.Key_End)
        assert h.fraction == 1 and v.value_at(xy.x, xy.y) == a
        QTest.keyClick(h, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
        QTest.keyClick(h, Qt.Key.Key_Right)
        assert h.fraction == 0.91
        QTest.mouseDClick(h, Qt.MouseButton.LeftButton)
        assert h.fraction == 0.5
        start = QPoint(43, int(h.height() * 0.69))
        QTest.mousePress(h, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseRelease(h, Qt.MouseButton.LeftButton, pos=start + QPoint(-40, 0))
        assert h.fraction == pytest.approx(0.5 - 40 / gl.width(), abs=1e-4)
        assert gl.view_center_scale() == pose
    fraction = h.fraction
    grid = _comparison_grid(w)
    assert len(grid.cells) == 18
    assert all(not button.icon().isNull() for button in grid.cells.values())
    assert len({grid.cells[i, 0].icon().cacheKey() for i in range(6)}) == 6
    assert [k for k, button in grid.cells.items() if button.isChecked()] == [(0, 1)]
    assert not grid.reference.isEnabled()
    assert not grid.cells[5, 1].isEnabled() and not grid.cells[5, 2].isEnabled()
    grid.cells[0, 2].click()
    assert v.mode == MODE_CHANGE
    assert not v.readout.text()
    assert h.isHidden() and gl._swipe_runs is None and gl._swipe_markers is None
    assert np.isfinite(v.field(MODE_CHANGE)).all()
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_SWIPE))
    assert h.fraction == fraction
    lo, hi = right[layers].min(), right[layers].max()
    manual = (lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo))
    w.scale.bar.setSelectedRange(*manual, emit=True)
    _comparison_grid(w).cells[0, 0].click()
    assert v.levels == pytest.approx(manual)
    _comparison_grid(w).cells[0, 1].click()
    assert v.levels == pytest.approx(manual)
    # The base is cooler here. A window entirely below the scenario range
    # must not collapse the colours when we hide the base.
    cold = left[layers].min()
    assert cold < lo
    w.scale.bar.setSelectedRange(cold, (cold + lo) / 2, emit=True)
    _comparison_grid(w).cells[0, 0].click()
    assert v.levels == pytest.approx((lo, hi))
    _comparison_grid(w).cells[0, 1].click()
    w.view3d_act.setChecked(True)
    assert v.three_d and v.mode == MODE_TEMPERATURE and h.isHidden()
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_SWIPE))
    assert not v.three_d and h.isVisible() and h.fraction == fraction
    tab._delete()
    assert v.analysis is w.analysis and v.mode == MODE_TEMPERATURE
    assert h.isHidden() and w.mode_combo.findData(MODE_SWIPE) < 0


def test_swipe_air_stays_on_its_own_side(win, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from fyta.viewer.airflow import FlowStyle
    from fyta.viewer.colours import cmap_lut

    w, tab, v = win, win.scenarios_tab, win.view
    tab.new_scenario("Fan")
    c = w.conditions_tab
    c.h_mode.setCurrentIndex(c.h_mode.findData("forced"))
    c.air_speed.setValue(2)
    tab.run()
    assert tab.wait(60)
    tab.compare_btn.click()
    w.animate_act.setChecked(True)
    v._step_particles()
    assert v.particle_groups(0) and not v.particle_groups(0, base=True)
    w.animate_act.setChecked(False)

    # Supply deterministic velocity fields on the same sampling plane. A run
    # without solved air should leave its own half free of arrows.
    def flow(speed):
        return SimpleNamespace(velocity_at=lambda pts: np.tile((speed, 0., 0.), (len(pts), 1)))

    gl = v.viewer
    with monkeypatch.context() as m:
        m.setattr(v.analysis, "air", flow(2))
        w.surroundings_panel.set_velocity(True, FlowStyle(mode="Grid"))
        assert gl._swipe_arrows == 0 and gl._n_arrow_vertices > 0
        m.setattr(v.base, "air", flow(3))
        lut = cmap_lut(v.speed_cmap).astype(float)[:, :3] / 255
        for mode in ("Grid", "Adaptive", "Streamlines"):
            w.surroundings_panel.set_velocity(True, FlowStyle(mode=mode))
            v.push_air_arrows()
            assert v.speeds_shown[0] == 3
            split = gl._swipe_arrows
            assert 0 < split < gl._n_arrow_vertices and split % 2 == 0
            # Grid samples the same points. Adaptive density and path lengths can differ.
            if mode == "Grid":
                assert 2 * split == gl._n_arrow_vertices
            assert gl._flow_markers == (mode != "Grid")
            rgb = gl._pending_arrow_colors[:, :3]
            assert np.allclose(rgb[:split], lut[255])
            assert np.allclose(rgb[split:], lut[170])  # 2 m/s on the shared 0–3 m/s scale
        w.surroundings_panel.set_velocity(
            True, FlowStyle(mode="Streamlines", lines=False, animate=True))
        assert gl._swipe_arrows == split and gl._flow_timer.isActive() and not gl._flow_lines
        m.setattr(v.analysis, "air", None)
        v.push_air_arrows()
        w.view_toolbar.update_bar()
        assert not w.view_toolbar.arrows.isHidden()
        assert gl._swipe_arrows == gl._n_arrow_vertices > 0
    w.scenario_indicator.base_button.click()
    assert gl._swipe_arrows is None and gl._n_arrow_vertices == 0
    assert not gl._flow_timer.isActive()


def test_swipe_clips_to_framebuffer_and_releases_overlays(monkeypatch):
    from types import SimpleNamespace

    from fyta.viewer.fypa_copies.gl_mesh_viewer import GL, GLMeshViewer

    calls = []
    view = SimpleNamespace(_swipe_fraction=0.25)
    monkeypatch.setattr(GL, "glGetIntegerv", lambda key: (10, 20, 1500, 850))
    monkeypatch.setattr(GL, "glEnable", lambda key: calls.append(("on", key)))
    monkeypatch.setattr(GL, "glDisable", lambda key: calls.append(("off", key)))
    monkeypatch.setattr(GL, "glScissor", lambda *rect: calls.append(rect))

    def draw(start, end):
        calls.append((start, end))

    GLMeshViewer._swipe_passes(view, 5, 9, draw, start=2)
    assert calls == [("on", GL.GL_SCISSOR_TEST), (10, 20, 375, 850), (2, 5),
                     (385, 20, 1125, 850), (5, 9), ("off", GL.GL_SCISSOR_TEST)]
    for edge, span in [(0, (5, 9)), (1, (2, 5))]:
        view._swipe_fraction = edge
        calls.clear()
        GLMeshViewer._swipe_passes(view, 5, 9, draw, start=2)
        assert calls[1:-1] == [(10, 20, 1500, 850), span]

    def interrupted(start, end):
        raise RuntimeError

    with pytest.raises(RuntimeError):
        GLMeshViewer._swipe_passes(view, 5, 9, interrupted)
    assert calls[-1] == ("off", GL.GL_SCISSOR_TEST)
