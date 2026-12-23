"""The window and launcher on a copy of the KiCad internal test design, off screen:
load, enter a part's power, run, the results tabs, stale marking, the board
view's readout and the report."""
from __future__ import annotations

import math
import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import KICAD_INTERNAL_TEST_DESIGN  # noqa: E402


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("qsettings")))
    app = QApplication.instance() or QApplication([])
    # The setup chooser is modal: on a load nobody answers it would hang the
    # run (test_setup_chooser_* switch it on and answer it).
    from fyta.viewer.prefs import save_show_setup_chooser
    save_show_setup_chooser(False)
    yield app


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    """A private copy, so the project file written beside it stays out of the repo."""
    d = tmp_path_factory.mktemp("kicad")
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    return d / KICAD_INTERNAL_TEST_DESIGN.name


@pytest.fixture(scope="module")
def window(qapp, design):
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    w.open_design(design)
    assert w.wait_loaded(120000)
    assert w.board is not None
    yield w
    w.editor._baseline = None            # no Unsaved Changes box on closing
    w.close()


@pytest.fixture(autouse=True)
def _no_real_dialogs(monkeypatch):
    """A message box nobody answers would hang the run: fail instead
    (tests that expect one answer it, :func:`_answer_unsaved`)."""
    from PySide6.QtWidgets import QMessageBox

    def refuse(box):
        raise AssertionError(f"a dialog opened in a test: {box.windowTitle()}: {box.text()}")
    monkeypatch.setattr(QMessageBox, "exec", refuse)


def _row(table, text: str) -> int:
    for r in range(table.rowCount()):
        it = table.item(r, 0)
        if it is not None and it.text() == text:
            return r
    raise AssertionError(f"{text} not in the table")


def test_air_menu_runs_a_tighter_independent_check(qapp, tmp_path):
    from fyta.viewer.window import FytaWindow

    design = KICAD_INTERNAL_TEST_DESIGN
    for file in design.parent.iterdir():
        if file.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(file, tmp_path / file.name)
    w = FytaWindow()
    w.show()
    try:
        w.open_design(tmp_path / design.name)
        assert w.wait_loaded(120000) and w.board is not None
        table = w.parts_tab.table
        table.item(_row(table, "U1"), w.parts_tab.C_P).setText("750mW")
        w.set_air_model("solved")
        tab = w.conditions_tab
        tab.air_device.setCurrentIndex(tab.air_device.findData("cpu"))
        tab.air_quality.setCurrentIndex(tab.air_quality.findData("draft"))
        tab.air_limit.setValue(50)
        assert not w.air_check_act.isVisible()
        w.run()
        assert w.wait_solved(120000) and w.analysis.air_quality == "draft"
        assert "reduced accuracy" in w.run_btn.toolTip()
        title, tone = w._tab_strip.group_caption("results")
        assert "DRAFT" in title and tone == "warn"
        if w.analysis.air_unsettled and not w.analysis.air_unresolved:
            assert "UNSETTLED" in title
        assert w.air_check_act.isEnabled() and "Standard" in w.air_check_act.text()
        tab.air_limit.setValue(100)
        assert not w.air_check_act.isEnabled()
        tab.air_limit.setValue(50)
        assert w.air_check_act.isEnabled()
        for source, target in (("draft", "standard"), ("standard", "fine")):
            w.air_check_act.trigger()
            assert w._solver.compare_air and w._solver.air_start is None
            assert w.wait_solved(120000) and w.analysis.air_quality == target
            assert target.upper() in w._tab_strip.group_caption("results")[0]
            assert tab.air_quality.currentData() == target
            assert w.project.thermal_settings["air_quality"] == target
            assert f"{source.title()} to {target.title()}." in w.run_btn.toolTip()
            assert "Largest change" in w.run_btn.toolTip()
        assert not w.air_check_act.isVisible()
    finally:
        w.editor._baseline = None
        w.close()


def test_launcher(qapp):
    from PySide6.QtWidgets import QLabel

    from fyta.viewer.launcher import LauncherWindow
    lw = LauncherWindow()
    texts = " ".join(lab.text() for lab in lw.findChildren(QLabel))
    assert "FEM Ψ-parameter Thermal Analyser" in texts
    assert lw.findChild(QLabel, "heroDesign") is not None
    assert lw.findChild(QLabel, "heroSandbox") is not None
    lw.close()


def test_x_closes_completely_and_file_close_returns_to_launcher(qapp):
    """As in FYPA: the window's X closes the last window without bringing the
    launcher back (so the app quits); File > Close shows the launcher."""
    from fyta.viewer import launcher
    from fyta.viewer.window import FytaWindow

    def visible_launchers():
        return [w for w in qapp.topLevelWidgets()
                if isinstance(w, launcher.LauncherWindow) and w.isVisible()]

    for lw in visible_launchers():
        lw.close()
    w = FytaWindow()
    w.show()
    assert w.close()
    assert not visible_launchers()
    w = FytaWindow()
    w.show()
    assert launcher.close_to_launcher(w)
    assert not w.isVisible() and len(visible_launchers()) == 1
    for lw in visible_launchers():
        lw.close()
    launcher._launchers.clear()


def test_load_and_before_run(window):
    w = window
    assert w.windowTitle().startswith("FYTA -- ")
    assert len(w.layers_panel.eyes) == 2
    assert w.layers_panel.list.count() == 3           # All layers + 2
    assert w.analysis is None
    assert w.checklist.open_count() >= 1           # no part has a power yet
    assert w.temps_tab.parts.rowCount() == 0
    assert not w.scale.isVisible()
    # Before a run the Mode is Copper, the only one with anything to show:
    # the others stay listed, greyed out, and M / Shift+M stay put.
    from PySide6.QtCore import Qt
    from fyta.viewer.board_view import MODE_COPPER
    c = w.mode_combo
    assert c.currentData() == MODE_COPPER and w.view.mode == MODE_COPPER
    assert c.count() > 1
    assert [w._mode_enabled(i) for i in range(c.count())] == \
        [c.itemData(i) == MODE_COPPER for i in range(c.count())]
    assert "Run first" in c.itemData(0, Qt.ItemDataRole.ToolTipRole)
    w.view_toolbar.mode_menu()
    items = w.view_toolbar.mode.menu().actions()
    assert len(items) == c.count()
    assert all(a.isIconVisibleInMenu() and not a.icon().isNull() for a in items)
    assert "Run first" in items[0].toolTip()
    assert [a.isEnabled() for a in items] == [a.isChecked() for a in items]
    assert [a.text() for a in items if a.isChecked()] == ["Copper"]
    w._cycle_mode(+1)
    w._cycle_mode(-1)
    assert c.currentData() == MODE_COPPER
    # No thermal mesh before a run: View > Show Mesh is greyed.
    assert not w.show_mesh_act.isEnabled()


def test_part_bodies_in_3d_before_a_run(window):
    w = window
    saved_a, saved_shown = w.analysis, w._shown
    saved_setup = dict(w.project.parts.get("U1", {}))
    w.analysis, w._shown = None, None
    w.view.set_analysis(None)
    try:
        w.project.parts.setdefault("U1", {})["body_height_mm"] = 1.5
        w._on_parts_changed()
        assert not w.view.preview_bodies                   # 2D: nothing read
        w.view3d_act.setChecked(True)
        assert "U1" in w.view.preview_bodies
        assert ("body", "U1") in w.view.drawn_solids()
        pos, owner = w.view.body_triangles(1.0)
        assert len(pos) and owner.max() <= len(w.view.drawn_solids()) - 1
        assert float(pos[:, 2].max()) == pytest.approx(1.5, abs=1e-6)
        w.bodies_act.setChecked(False)
        assert not w.view.preview_bodies
        w.bodies_act.setChecked(True)
        assert "U1" in w.view.preview_bodies
    finally:
        w.view3d_act.setChecked(False)
        w.bodies_act.setChecked(True)
        w.project.parts["U1"] = saved_setup
        w._on_parts_changed()
        w.analysis, w._shown = saved_a, saved_shown
        w.view.set_analysis(saved_a)
    assert not w.view.preview_bodies


def test_part_bodies_read_in_the_background(window, monkeypatch):
    """Many parts' bodies (a large design's first 3D view) are read off the
    UI thread: the 3D view opens at once and draws them, and lists them in
    the 3D models panel, when the read lands. A read for a design no longer
    open is not kept."""
    w = window
    saved_a, saved_shown = w.analysis, w._shown
    saved_setup = dict(w.project.parts.get("U1", {}))
    w.analysis, w._shown = None, None
    w.view.set_analysis(None)
    monkeypatch.setattr(w, "_BODIES_AT_ONCE", 0)
    try:
        w.project.parts.setdefault("U1", {})["body_height_mm"] = 1.5
        w._on_parts_changed()
        w._preview_body_cache.clear()
        w.view3d_act.setChecked(True)
        assert w._bodies_reading and "U1" not in w.view.preview_bodies
        assert w.wait_part_bodies()
        assert "U1" in w.view.preview_bodies
        assert w.statusBar().progress_text(w._BODIES_TOAST) == ""   # the card has ended
        assert ("body", "U1") in w.view.drawn_solids()
        assert "body:U1" in w.chassis.panel._items
        w._on_bodies_read(w._bodies_generation - 1, {("stale",): None})
        assert ("stale",) not in w._preview_body_cache
        assert not w._bodies_reading and "U1" in w.view.preview_bodies
    finally:
        w.view3d_act.setChecked(False)
        w.project.parts["U1"] = saved_setup
        w._on_parts_changed()
        w.analysis, w._shown = saved_a, saved_shown
        w.view.set_analysis(saved_a)
    assert not w.view.preview_bodies


def test_model_colours_toggle(window):
    """View > Model Colours: a STEP model's own colours on its body in 3D,
    plain grey when off; remembered."""
    from pathlib import Path

    import numpy as np

    from fyta.viewer.prefs import load_model_colours
    w = window
    step = Path(__file__).parent / "data" / "step" / "box_coloured.step"
    saved_a, saved_shown = w.analysis, w._shown
    saved_setup = dict(w.project.parts.get("U1", {}))
    w.analysis, w._shown = None, None
    w.view.set_analysis(None)

    def colours():
        cols = w.view._body_fills(1.0)[1]
        return np.concatenate(cols) if cols else np.zeros((0, 4))

    try:
        w.project.parts.setdefault("U1", {})["step_model"] = str(step)
        w._on_parts_changed()
        w.view3d_act.setChecked(True)
        assert w.model_colours_act.isChecked() and w.view.model_colours
        c = colours()
        assert len(c)
        assert (c[:, 0] - c[:, 2] > 0.3).any()           # the red body
        assert (c[:, 2] - c[:, 0] > 0.3).any()           # its blue top
        w.model_colours_act.setChecked(False)
        assert not w.view.model_colours and not load_model_colours()
        c = colours()
        assert np.abs(c[:, 0] - c[:, 2]).max() < 0.1     # all grey
        # The selection tint still shows over a model's colours.
        w.model_colours_act.setChecked(True)
        w.view.set_solid_style(set(), {}, "body:U1")
        assert (colours()[:, :3] != c[:, :3]).any()
    finally:
        w.view.set_solid_style(set(), {}, None)
        w.model_colours_act.setChecked(True)
        w.view3d_act.setChecked(False)
        w.project.parts["U1"] = saved_setup
        w._on_parts_changed()
        w.analysis, w._shown = saved_a, saved_shown
        w.view.set_analysis(saved_a)
    assert load_model_colours()


def test_3d_bodies_kept_between_switches(window):
    """The bodies' triangles and hover pick index are built once and kept
    over a switch to 2D and back; a selection recolours without rebuilding
    them; a part's new body rebuilds them."""
    w = window
    saved_a, saved_shown = w.analysis, w._shown
    saved_setup = dict(w.project.parts.get("U1", {}))
    w.analysis, w._shown = None, None
    w.view.set_analysis(None)
    try:
        w.project.parts.setdefault("U1", {})["body_height_mm"] = 1.5
        w._on_parts_changed()
        w.view3d_act.setChecked(True)
        geo, pick = w.view._body_geo, w.view._pick_solids
        assert geo is not None and pick is not None and geo["fills"] is not None
        w.view3d_act.setChecked(False)
        assert w.view._pick_solids is None                 # no pick in 2D
        w.view3d_act.setChecked(True)
        assert w.view._body_geo is geo and w.view._pick_solids is pick
        fills = geo["fills"]
        w.view.set_solid_style(set(), {}, "body:U1")
        assert w.view._body_geo is geo and geo["fills"] is not fills
        assert w.view._pick_solids is pick
        w.project.parts["U1"]["body_height_mm"] = 2.5          # a new body
        w._on_parts_changed()
        assert w.view._body_geo is not geo
        pos, _owner = w.view.body_triangles(w.view._z_spacing())
        assert float(pos[:, 2].max()) == pytest.approx(2.5, abs=1e-6)
    finally:
        w.view.set_solid_style(set(), {}, None)
        w.view3d_act.setChecked(False)
        w.project.parts["U1"] = saved_setup
        w._on_parts_changed()
        w.analysis, w._shown = saved_a, saved_shown
        w.view.set_analysis(saved_a)


def test_enter_power_and_run(window, design):
    w = window
    w.project.thermal_settings = {"mesh_max_area_mm2": 4.0}
    w.conditions_tab.fill()
    t = w.parts_tab.table
    r = _row(t, "U1")
    t.item(r, w.parts_tab.C_P).setText("750mW")
    assert w.project.parts["U1"]["power_w"] == pytest.approx(0.75)
    assert design.with_suffix(".fyta").exists()        # saved beside the design
    assert any(p.designator == "U1" and p.dissipates for p in w.parts)
    w.run()
    # FYPA's solve dialog: modal, with Stop (the window has no other), closed
    # when the run ends.
    from PySide6.QtWidgets import QPushButton
    dlg = w._solve_dialog
    assert dlg is not None and dlg.isVisible()
    assert dlg.windowTitle() == "Solving - Correlations"      # the air model it solves
    assert [b.text() for b in dlg.findChildren(QPushButton)] == ["Stop"]
    stop = dlg.findChild(QPushButton)
    assert not stop.icon().isNull() and stop.width() >= stop.sizeHint().width()
    assert not hasattr(w, "stop_btn") and not hasattr(w, "stop_act")
    assert w.wait_solved(120000)
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid
    QApplication.processEvents()
    assert w._solve_dialog is None and not isValid(dlg)
    a = w.analysis
    assert a is not None
    assert a.result.power_in_w == pytest.approx(0.75)
    # Stop in the dialog stops the run and closes it.
    w.run()
    dlg = w._solve_dialog
    dlg.setRange(0, 6)
    dlg.setValue(3)
    btn = dlg.findChild(QPushButton)
    btn.click()                                      # its Stop button
    # The dialog stays up as it was (Qt's own cancel would hide it and empty
    # the bar, and the next stage show it again), the button greyed, and the
    # stage updates don't write over "Stopping…" while the run winds down.
    assert dlg.isVisible() and dlg.value() == 3
    assert not btn.isEnabled() and btn.text() == "Stop"
    dlg.close()                                      # the title bar's close
    assert dlg.isVisible()
    w._solve_updater._on_stage("Meshing the board…")
    assert dlg.labelText().startswith("Stopping…")
    assert w.wait_solved(120000)
    assert w._solve_dialog is None and w.analysis is a
    assert a.result.t_max_c > a.result.ambient_c
    assert w.temps_tab.parts.rowCount() == 1
    assert w.temps_tab.layers.rowCount() == 2
    assert w.temps_tab.parts_count.text() == "1 of 1 part(s)"
    assert w.temps_tab.kpi.texts()[0].endswith("hottest point")
    # The board view reads the solution back at the hotspot.
    la = a.layer_rows[0]
    v = w.view.value_at(*la.hotspot_xy)
    assert v == pytest.approx(la.t_max_c, abs=1e-6)
    # The colour strip sits on the board (bottom-left, as in FYPA), with a
    # legend top-right whose rows hide what they stand for when clicked.
    bar = w.scale.bar
    assert bar.parent() is w.view.viewer and bar.isVisible()
    assert bar.y() + bar.height() <= w.view.viewer.height()
    # No Min / Max boxes in the sidebar: the handles are double-clicked for
    # a value, which stays inside the bar and keeps Min below Max.
    from PySide6.QtWidgets import QLineEdit
    assert not w.scale.findChildren(QLineEdit)
    d_lo, d_hi = bar.dataRange()
    lo, hi = bar.selectedRange()
    mid = (lo + hi) / 2
    assert bar.handleValueError("low", d_lo - 1.0)       # below the bar
    assert bar.handleValueError("low", hi)               # not below the Max
    assert bar.handleValueError("high", d_hi + 1.0)      # above the bar
    assert bar.handleValueError("high", lo)              # not above the Min
    assert bar.handleValueError("high", d_hi) is None
    assert not bar.setHandleValue("high", lo - 1.0) and bar.selectedRange() == (lo, hi)
    answers = iter([f"{mid:.6g}", None])
    bar._prompt_value = lambda *a: next(answers)
    bar.editHandle("high")                               # typed, applied
    assert bar.selectedRange()[1] == pytest.approx(mid, rel=1e-5)
    bar.editHandle("low")                                # cancelled: unchanged
    assert bar.selectedRange()[0] == lo
    assert bar.setHandleValue("high", hi)
    del bar._prompt_value
    rows = w.view.legend_rows()
    # Star, power, U1's status; the vias are the Board Features panel's.
    assert [r.key for r in rows][:2] == ["star", "power"] and len(rows) == 3
    assert "vias" not in [r.key for r in rows]
    # 2D: the layer on screen's hottest point, the layer named.
    top_name = w.view.analysis.model.layers[0].name
    assert rows[0].symbol == "flame" and rows[0].label == f"Hottest on {top_name}"
    # Heat load: a red up triangle on U1, its watts on hover.
    from fyta.viewer.board_view import LEGEND_POWER, MODE_HTC
    keyed = {k: (d, p) for k, d, p in w.view.role_markers()}
    assert keyed[LEGEND_POWER][0] == ["U1"]
    u1 = w.view.part_bodies["U1"][1].centroid
    assert "dissipates 0.75 W" in w.view.heat_at(u1.x, u1.y, "U1")
    assert any(g.symbol == "tri_up" for g in w.view.viewer._markers)
    w.view.viewer.legendRowClicked.emit(LEGEND_POWER)
    assert not w.view.role_markers()
    w.view.viewer.legendRowClicked.emit(LEGEND_POWER)
    # The legend lists only what is drawn: on the bottom layer, where U1
    # is not, no heat load and no part outline colours.
    w.view.layer_index = len(w.view.analysis.model.layers) - 1
    keys = [r.key for r in w.view.legend_rows()]
    assert LEGEND_POWER not in keys and not {"fail", "warn", "pass", "unchecked"} & set(keys)
    w.view.layer_index = 0
    assert LEGEND_POWER in [r.key for r in w.view.legend_rows()]
    # The star where the peak is not a heat: the coefficient view.
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_HTC))
    assert w.view.peak_symbol() == "star" and not w.view.legend_rows()[0].symbol
    w.mode_combo.setCurrentIndex(0)
    w.view.viewer.legendRowClicked.emit("star")
    assert "star" in w.view.hidden_legend and w.view.legend_rows()[0].hidden
    w.view.viewer.legendRowClicked.emit("star")
    assert not w.view.hidden_legend
    for i in range(w.mode_combo.count()):
        w.mode_combo.setCurrentIndex(i)
    assert not bar.isVisible()          # Copper (the last mode) has no scale
    w.mode_combo.setCurrentIndex(0)
    assert bar.isVisible()
    # M / Shift+M cycle the Mode, wrapping, as FYPA's do; after a run every
    # mode can be picked.
    from PySide6.QtCore import Qt
    assert all(w._mode_enabled(i) for i in range(w.mode_combo.count()))
    assert w.mode_combo.itemData(0, Qt.ItemDataRole.ToolTipRole) is None
    w.view_toolbar.mode_menu()
    assert [a.text() for a in w.view_toolbar.mode.menu().actions()] == [
        w.mode_combo.itemText(i) for i in range(w.mode_combo.count())]
    assert w.scenario_indicator.isHidden()       # no scenarios in this design
    w._cycle_mode(-1)
    assert w.mode_combo.currentIndex() == w.mode_combo.count() - 1
    w._cycle_mode(+1)
    assert w.mode_combo.currentIndex() == 0
    assert {sc.key().toString() for sc in w._shortcuts} >= {"M", "Shift+M"}
    # Relief (FYPA's): Z from 2D goes to 3D with per-layer relief; the flame
    # sits on the surface at the top of the colour scale.
    gl = w.view.viewer
    assert not w.relief_row.isVisible()
    w._hotkey_toggle_relief()
    assert w.view3d_act.isChecked() and w.relief_combo.currentIndex() == 1
    assert w.relief_row.isVisible() and w.relief_height_slider.isVisible()
    assert w.layer_spacing_slider.isVisible()
    span = gl.relief_z_span()
    assert span > 0.0 and w.view.relief_active()
    x0, y0, x1, y1 = w.view.outline.bounds
    assert span == pytest.approx(0.25 * max(x1 - x0, y1 - y0))
    star_z = float(next(g for g in gl._markers if g.symbol == "flame").zs[0])
    assert star_z == pytest.approx(span)          # top layer, hottest = scale top
    # 3D with the cooler bottom layer active: the flame stays on the top
    # layer's peak (it read as the board's hottest point on the bottom),
    # and the legend calls it the hottest point, every layer being shown.
    n_lay = len(w.view.analysis.model.layers)
    w._on_layer(n_lay - 1)
    assert w.view._star is not None and w.view._star[3] == 0.0
    assert w.view._star[2] == pytest.approx(a.layer_rows[0].t_max_c)
    assert w.view.legend_rows()[0].label == "Hottest point"
    w._on_layer(0)
    # The board edge rides the surface all round: each end lifted by its
    # node's value, none dropped to the layer plane (sampling at the
    # node's xy missed the mesh at many boundary nodes).
    pushed = []
    gl.set_outlines = lambda pos, col, relief=None: pushed.append(relief)
    try:
        w.view._draw_outlines(0.0)
    finally:
        del gl.set_outlines
    n_edge = len(w.view._mesh_edges(w.view.layer_index)[0])
    assert n_edge and pushed[-1] is not None
    assert (pushed[-1][:n_edge, 1] == 1.0).all()
    # The Board Features panel's Copper outline row: near-black over the
    # results and in the Copper view too (in the layer's colour it vanished
    # over the copper's fill), faded by its transparency, gone when its eye
    # is off.
    import numpy as np
    drawn = []
    gl.set_outlines = lambda pos, col, relief=None: drawn.append(col)
    fp = w.features_panel
    near_black = np.array([0.08, 0.08, 0.08, 1.0], np.float32)

    def copper_rows() -> int:
        w.view._draw_outlines(0.0)
        return int(np.isclose(drawn[-1], near_black).all(axis=1).sum())

    try:
        with_copper = copper_rows()
        assert with_copper > 0
        w.mode_combo.setCurrentIndex(w.mode_combo.count() - 1)      # Copper
        assert copper_rows() > 0
        w.mode_combo.setCurrentIndex(0)
        fp.st["copper_outline"]["both"]["alpha_step"] = 2
        fp.changed.emit()
        w.view._draw_outlines(0.0)
        assert np.isclose(drawn[-1][:, :3], near_black[:3]).all(axis=1).sum() == with_copper
        assert drawn[-1][:, 3].min() < 1.0               # faded
        total = len(drawn[-1])
        fp.st["copper_outline"]["both"]["alpha_step"] = 0
        fp.st["copper_outline"]["both"]["vis"] = None
        fp.changed.emit()
        w.view._draw_outlines(0.0)
        assert len(drawn[-1]) == total - with_copper
        assert w.project.viewer_settings["board_features"]["rows"][
            "copper_outline"]["both"]["vis"] is None
    finally:
        del gl.set_outlines
        fp.st["copper_outline"]["both"]["vis"] = "on"
        fp.changed.emit()
    # Hovering the surface from a low angle reads its value: the ray march
    # must not step over the surface (600 coarse steps missed ~7 % here;
    # the few left are points on the surface's silhouette).
    import numpy as np
    from PySide6.QtWidgets import QApplication
    v, mesh = w.view, w.view.analysis.model.mesh
    pitch = gl._cam_pitch_deg
    gl._cam_pitch_deg = 8.0
    gl.update()
    QApplication.processEvents()
    missed = 0
    for i in np.random.default_rng(0).choice(len(mesh.xy), 300, replace=False):
        x, y = mesh.xy[i]
        gl._last_hover_pixel = gl.world_to_screen(
            x, y, v.relief_surface_z(0.0, v._shown_values[i]))
        missed += v.value_at(*v.pick(x, y)) is None
    gl._cam_pitch_deg = pitch
    gl._last_hover_pixel = None
    gl.update()
    assert missed <= 9
    w.relief_height_slider.setValue(50)
    assert gl.relief_z_span() == pytest.approx(2 * span)
    # Ignoring layers: one base, the ruler beside the board when ticked.
    w._hotkey_toggle_relief()
    assert gl.relief_ignores_layers() and w.relief_axis_box.isVisible()
    assert not w.layer_spacing_slider.isVisible()     # one base: nothing to space
    w.relief_axis_box.setChecked(True)
    assert gl.relief_axis_world() is not None
    w.relief_axis_box.setChecked(False)
    w._hotkey_toggle_relief()                     # -> off
    assert gl.relief_z_span() == 0.0 and not w.relief_height_slider.isVisible()
    # Layer spacing: the stack is rebuilt at the new gap (at most every
    # 60 ms while dragged); the view is never stretched as a whole, and the
    # air region is drawn at its true size whatever the spacing.
    assert w.layer_spacing_slider.isVisible() and w.layer_spacing_label.text() == "Layer spacing: 1×"
    dz1 = w.view._z_spacing()
    t = w.board.stackup.total_thickness_mm
    n_l = len(w.view.layers)
    assert dz1 == pytest.approx(t / (n_l - 1))           # 1x: the stackup's own thickness
    box1 = w.view.region_drawn()
    w.layer_spacing_slider.setValue(30)
    assert w.layer_spacing_label.text() == "Layer spacing: 30×"
    assert gl.vertical_exaggeration() == 1.0
    w._spacing_timer.timeout.emit()
    assert gl.vertical_exaggeration() == 1.0
    assert w.view._z_spacing() == pytest.approx(30 * dz1)
    assert w.view.region_drawn() == box1
    if box1 is not None:
        assert box1[0][2] == pytest.approx(w.view.air_region[0][2])
    w.layer_spacing_slider.setValue(1)
    w._spacing_timer.timeout.emit()
    w.view3d_act.setChecked(True)
    w.view3d_act.setChecked(False)
    assert gl.relief_z_span() == 0.0 and not w.relief_row.isVisible()
    assert not w.layer_spacing_slider.isVisible()


def test_shift_measure_reads_offset_and_difference(window, monkeypatch):
    """Holding Shift over the 2D board (FYPA's Shift probe) anchors a white
    line at the cursor; the readout adds the offset from it and the shown
    value's difference; releasing Shift clears both."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QKeyEvent

    from fyta.viewer import board_view as bv
    w = window
    v, gl = w.view, w.view.viewer
    assert w.analysis is not None and not v.three_d and not v.editing
    x0, y0, x1, y1 = v.outline.bounds
    ax, ay = x0 + 0.25 * (x1 - x0), y0 + 0.5 * (y1 - y0)
    bx, by = ax + 3.0, ay + 4.0
    # Shift down with the cursor over the board: anchored there.
    px, py = gl.world_to_screen(ax, ay)
    monkeypatch.setattr(bv.QCursor, "pos", staticmethod(
        lambda: gl.mapToGlobal(QPointF(px, py).toPoint())))
    monkeypatch.setattr(w, "isActiveWindow", lambda: True)
    monkeypatch.setattr(v, "isVisible", lambda: True)
    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Shift, Qt.KeyboardModifier.ShiftModifier)
    assert v.eventFilter(w, press) is False          # never consumed
    assert v._measure_anchor is not None and gl._measurement_line is not None
    v._measure_anchor = (ax, ay)                     # exact, past pixel rounding
    v.eventFilter(w, press)                          # seen again: no new anchor
    assert v._measure_anchor == (ax, ay)
    v._on_hover(bx, by, True)
    text = v.readout.text()
    assert "from Shift point" not in text and "distance" not in text
    assert "dx +3.00  dy +4.00 mm" in text
    va, vb = v.value_at(ax, ay), v.value_at(bx, by)
    assert va is not None and vb is not None
    assert f"Δ {vb - va:+.4g} °C" in text
    # In the settings' temperature unit: °F reads the difference in °F.
    from fyta import display_units as du
    with du.using(temperature=du.FAHRENHEIT):
        v.units_changed()
        v._on_hover(bx, by, True)
        fa, fb = v.value_at(ax, ay), v.value_at(bx, by)
        assert f"Δ {fb - fa:+.4g} °F" in v.readout.text()
        assert fb - fa == pytest.approx(1.8 * (vb - va), rel=1e-6)
    # In the settings' length unit: imperial reads mil.
    with du.using(distance=du.IMPERIAL):
        v._on_hover(bx, by, True)
        assert "dx +118  dy +157 mil" in v.readout.text()
    v.units_changed()
    v._on_hover(bx, by, True)
    assert gl._measurement_line == (ax, ay, bx, by)
    # Shift up: line and words gone, the readout read again.
    v.eventFilter(w, QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Shift,
                               Qt.KeyboardModifier.NoModifier))
    assert v._measure_anchor is None and gl._measurement_line is None
    assert "Δ" not in v.readout.text() and "dx " not in v.readout.text()
    assert v.readout.text()
    # Not in 3D, nor in editor mode (Shift adds parts there).
    v.editing = True
    v.begin_measure(ax, ay)
    assert v._measure_anchor is None
    v.editing = False
    v.begin_measure(ax, ay)
    w.view3d_act.setChecked(True)                    # switching ends it
    v._on_hover(bx, by, True)
    assert v._measure_anchor is None and gl._measurement_line is None
    w.view3d_act.setChecked(False)


def test_board_origin_menu(window):
    """View > Board origin (FYPA's): off by default, toggles the glyph at
    (0 mm, 0 mm), says its state and is remembered."""
    from fyta.viewer.prefs import load_show_board_origin
    w, gl, act = window, window.view.viewer, window.board_origin_act
    assert not gl.show_board_origin() and not load_show_board_origin()
    assert act.text() == "Board origin (0, 0) [hidden]"
    act.trigger()
    assert gl.show_board_origin() and load_show_board_origin()
    assert act.text() == "Board origin (0, 0) [shown]"
    w.view3d_act.setChecked(False)
    gl.grabFramebuffer()                    # paints the glyph without error
    act.trigger()
    assert not gl.show_board_origin() and not load_show_board_origin()
    assert act.text() == "Board origin (0, 0) [hidden]"


def test_scale_bar_menu(window):
    """View > Scale bar: on by default, 2D only, a round length whose bracket
    matches the zoom, mil in imperial, clear of the colour strip, says its
    state and is remembered."""
    from fyta import display_units as du
    from fyta.viewer.prefs import load_show_scale_bar
    w, gl, act = window, window.view.viewer, window.scale_bar_act
    w.view3d_act.setChecked(False)
    assert gl.show_scale_bar() and load_show_scale_bar()
    assert act.text() == "Scale bar [shown]"
    rect, bar_px, label = gl.scale_bar_layout()
    assert label.endswith((" mm", " µm"))
    value = float(label.split()[0]) * (0.001 if label.endswith("µm") else 1.0)
    assert bar_px == pytest.approx(value / gl._mm_per_pixel)
    assert 0 <= rect.left() and rect.right() <= gl.width()
    assert rect.bottom() <= gl.height()
    gl.grabFramebuffer()                    # paints the bar without error
    # Clear of a wide bottom-left widget.
    gl.set_bottom_left_inset(gl.width() / 2)
    rect2, _, _ = gl.scale_bar_layout()
    assert rect2.left() >= gl.width() / 2 or rect2.bottom() < rect.top()
    w._position_scale_overlay()             # the window puts back the real inset
    # Imperial.
    with du.using(distance=du.IMPERIAL):
        assert gl.scale_bar_layout()[2].split()[1] in ("mil", "in")
    assert gl.scale_bar_layout()[2].split()[1] in ("mm", "µm")
    # Not in 3D, orthographic or not.
    w.view3d_act.setChecked(True)
    assert gl.scale_bar_layout() is None
    w.view3d_act.setChecked(False)
    assert gl.scale_bar_layout() is not None
    act.trigger()
    assert not gl.show_scale_bar() and not load_show_scale_bar()
    assert act.text() == "Scale bar [hidden]" and gl.scale_bar_layout() is None
    act.trigger()
    assert gl.show_scale_bar() and load_show_scale_bar()


def test_show_mesh_menu(window):
    """View > Show Mesh, as FYPA's: after a run the thermal mesh's triangles
    drawn over the picture as a wireframe, the item saying what a click does.
    In the Copper view it shows over the copper (drawn after it), and in 3D
    it is lifted onto the lifted copper."""
    from fyta.viewer.board_view import MODE_COPPER
    w, gl, act = window, window.view.viewer, window.show_mesh_act
    assert w.analysis is not None and act.isEnabled()
    assert act.text() == "Show Mesh" and not w.view.show_mesh and not gl.show_mesh_edges()
    mode = w.mode_combo.currentIndex()
    w.view3d_act.setChecked(False)
    try:
        for m in (w.mode_combo.currentData(), MODE_COPPER):
            w.mode_combo.setCurrentIndex(w.mode_combo.findData(m))
            act.trigger()
            assert act.text() == "Hide Mesh" and gl.show_mesh_edges()
            gl.grabFramebuffer()                # paints the wireframe without error
            assert gl._mesh_edges_lift == 0.0
            act.trigger()
            assert act.text() == "Show Mesh" and not gl.show_mesh_edges()
        act.trigger()
        w.view3d_act.setChecked(True)               # Copper view, 3D
        assert gl.show_mesh_edges() and gl._mesh_edges_lift > 0.0
        gl.grabFramebuffer()
        w.view3d_act.setChecked(False)
        assert gl._mesh_edges_lift == 0.0
    finally:
        if w.view.show_mesh:
            act.trigger()
        w.view3d_act.setChecked(False)
        w.mode_combo.setCurrentIndex(mode)
    assert not gl.show_mesh_edges()


def test_view_menu_order(window):
    """The View menu follows FYPA's: its display entries, a separator, then
    Fit and Find; FYTA's camera and window entries in groups below."""
    from PySide6.QtWidgets import QMenu
    menu = next(m for m in window.menuBar().findChildren(QMenu) if m.title() == "&View")
    texts = ["---" if a.isSeparator() else a.text().split(" [")[0].replace("&", "")
             for a in menu.actions()]
    assert texts == [
        "3D View", "Relief View", "Relief axis", "Show Mesh", "Part Bodies in 3D", "Model Colours",
        "Realistic Board",
        "Animate Air Flow",
        "Board origin (0, 0)", "Scale bar", "---",
        "Fit to board", "Find part…", "---",
        "Reset 3D View", "Standard 3D Views", "Orthographic 3D", "---",
        "Cursor Tooltip", "Show / Hide Sidebar", "Editor Mode", "Placement Grid…"]


def _wait_view_animation(gl, timeout_ms: int = 3000) -> None:
    from PySide6.QtTest import QTest
    waited = 0
    while gl._view_anim is not None and waited < timeout_ms:
        QTest.qWait(20)
        waited += 20
    assert gl._view_anim is None, "the view animation never finished"


def _board_corners_on_screen(w, gl) -> bool:
    x0, y0, x1, y1 = w.view.outline.bounds
    for x in (x0, x1):
        for y in (y0, y1):
            px, py = gl.world_to_screen(x, y, 0.0)
            if not (0.0 <= px <= gl.width() and 0.0 <= py <= gl.height()):
                return False
    return True


def test_standard_views_and_projection(window):
    """View > Standard 3D Views turn the camera to face the board from each
    side and frame it, animated; from 2D they switch to 3D. View >
    Orthographic 3D swaps the projection, keeps the size at the target and
    is remembered."""
    from fyta.viewer.prefs import load_orthographic_3d
    w, gl = window, window.view.viewer
    assert not w.ortho_act.isChecked() and gl.projection() == "perspective"
    assert {n: a.shortcut().toString() for n, a in w.standard_view_acts.items()} == {
        "top": "Ctrl+1", "bottom": "Ctrl+2", "front": "Ctrl+3", "back": "Ctrl+4",
        "left": "Ctrl+5", "right": "Ctrl+6", "isometric": "Ctrl+7"}
    x0, y0, x1, y1 = w.view.outline.bounds
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    dx = (x1 - x0) * 0.25
    dy = (y1 - y0) * 0.25

    # From 2D the menu entry goes to 3D, then animates to the view.
    w.view3d_act.setChecked(False)
    w.standard_view_acts["top"].trigger()
    assert w.view3d_act.isChecked() and gl._view_anim is not None
    _wait_view_animation(gl)
    assert (gl._cam_yaw_deg, gl._cam_pitch_deg) == pytest.approx((0.0, 90.0))
    # Straight down, north up, as in 2D (no gimbal flip at 90 degrees).
    lx, ly = gl.world_to_screen(cx - dx, cy, 0.0)
    rx, ry = gl.world_to_screen(cx + dx, cy, 0.0)
    _, ny = gl.world_to_screen(cx, cy + dy, 0.0)
    assert rx > lx and ry == pytest.approx(ly, abs=0.5) and ny < ly
    assert _board_corners_on_screen(w, gl)

    # Bottom: turned over about Y, so +x is on the left and north stays up.
    gl.set_standard_view("bottom", animate=False)
    lx, _ = gl.world_to_screen(cx - dx, cy, 0.0)
    rx, ry = gl.world_to_screen(cx + dx, cy, 0.0)
    _, ny = gl.world_to_screen(cx, cy + dy, 0.0)
    assert rx < lx and ny < ry
    assert _board_corners_on_screen(w, gl)

    # Front: +x to the right, higher z higher on the screen.
    gl.set_standard_view("front", animate=False)
    lx, _ = gl.world_to_screen(cx - dx, cy, 0.0)
    rx, _ = gl.world_to_screen(cx + dx, cy, 0.0)
    _, low = gl.world_to_screen(cx, cy, 0.0)
    _, high = gl.world_to_screen(cx, cy, 1.0)
    assert rx > lx and high < low
    # Left and right look along x; back mirrors front.
    gl.set_standard_view("right", animate=False)
    nx, _ = gl.world_to_screen(cx, cy + dy, 0.0)
    sx, _ = gl.world_to_screen(cx, cy - dy, 0.0)
    assert nx > sx
    gl.set_standard_view("isometric", animate=False)
    assert _board_corners_on_screen(w, gl)
    gl.grabFramebuffer()

    # Orthographic: menu toggle, remembered, same size at the target.
    gl.set_standard_view("top", animate=False)
    before = gl.world_to_screen(cx + dx, cy + dy, gl._cam_target[2])
    w.ortho_act.trigger()
    assert gl.projection() == "orthographic" and load_orthographic_3d()
    after = gl.world_to_screen(cx + dx, cy + dy, gl._cam_target[2])
    assert after == pytest.approx(before, abs=0.5)
    m = gl._current_mvp()
    assert (m.row(3).x(), m.row(3).y(), m.row(3).z(), m.row(3).w()) == (0, 0, 0, 1)
    # Picking still unprojects onto a layer's plane.
    px, py = gl.world_to_screen(cx + dx, cy - dy, 0.0)
    assert gl.screen_to_world_at_z(px, py, 0.0) == pytest.approx((cx + dx, cy - dy), abs=1e-3)
    for name in gl.STANDARD_VIEWS:
        gl.set_standard_view(name, animate=False)
        gl.grabFramebuffer()                # paints every view without error
    gl.set_standard_view("front", animate=False)
    assert _board_corners_on_screen(w, gl)
    w.ortho_act.trigger()
    assert gl.projection() == "perspective" and not load_orthographic_3d()
    w.view3d_act.setChecked(False)
    gl.set_standard_view("top")              # 2D: ignored, no animation
    assert gl._view_anim is None


def test_view_cube(window):
    """The view cube: 3D only, in the bottom-right corner; it turns with the
    camera, and a click on a face, edge, corner or the house turns the view."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest

    from fyta.viewer import view_cube as vc
    w, gl, cube = window, window.view.viewer, window.view_cube
    assert vc.direction_angles((0, -1, 0)) == pytest.approx((0.0, 0.0))
    assert vc.direction_angles((1, 0, 0)) == pytest.approx((90.0, 0.0))
    assert vc.direction_angles((0, 0, -1)) == pytest.approx(gl.STANDARD_VIEWS["bottom"])
    assert vc.direction_angles((1, -1, 1)) == pytest.approx(gl.STANDARD_VIEWS["isometric"])

    w.view3d_act.setChecked(False)
    assert not cube.isVisible()
    w.view3d_act.setChecked(True)
    assert cube.isVisible()
    assert gl.bottom_right_chip_rect() is None     # no readout box
    g = cube.geometry()
    assert g.y() + g.height() == gl.height() - vc._MARGIN
    assert g.x() + g.width() == gl.width() - vc._MARGIN - gl._legend_right_inset

    gl.set_standard_view("top", animate=False)
    faces = {f[0][0] for f in cube.visible_faces()}
    assert faces == {"top"}                        # straight down: one face
    c = cube._centre()
    assert cube.target_at(c) == (0, 0, 1)
    assert cube.target_at(QPointF(c.x(), c.y() + vc._HALF * 0.85)) == (0, -1, 1)
    assert cube.target_at(QPointF(c.x() + vc._HALF * 0.85, c.y() + vc._HALF * 0.85)) \
        == (1, -1, 1)
    assert cube.target_at(QPointF(2, vc.SIZE - 2)) is None     # empty corner
    assert cube.target_at(vc._HOME.center()) == "home"
    assert cube.toolTip() == ""                   # no tooltips on the cube

    # A click on the top face's front-right corner: the isometric view.
    QTest.mouseClick(cube, Qt.MouseButton.LeftButton, pos=QPointF(
        c.x() + vc._HALF * 0.85, c.y() + vc._HALF * 0.85).toPoint())
    _wait_view_animation(gl)
    assert gl.view_angles() == pytest.approx(gl.STANDARD_VIEWS["isometric"])
    assert {f[0][0] for f in cube.visible_faces()} == {"top", "front", "right"}
    # The X axis, the thick edge from the origin corner along the front
    # bottom, paints red.
    right, up, _back = vc.camera_basis(*gl.view_angles())
    mid = cube._project((0, -1, -1), right, up)
    img = cube.grab().toImage()
    dpr = img.devicePixelRatio()
    px = img.pixelColor(round(mid.x() * dpr), round(mid.y() * dpr))
    assert px.red() > 180 and px.green() < 130 and px.blue() < 130
    # The axis marks pass behind the cube rather than vanishing: from Top
    # Front Right the Y corner is hidden by the nearer faces, X is not.
    right, up, back = vc.camera_basis(*gl.view_angles())
    faces = cube.visible_faces()
    for q, hidden in (((-1, 1, -1), True), ((1, -1, -1), False)):
        cover = cube._nearer_than(faces, right, up, vc._dot(q, back), skip=q)
        assert cover.contains(cube._project(q, right, up)) == hidden
    # A letter is a fixed point turning with the cube, so a small turn
    # moves it a little: it never jumps.
    corner = {0: (1, -1, -1), 1: (-1, 1, -1), 2: (-1, -1, 1)}
    for axis in range(3):
        last = None
        for yaw in range(0, 360, 2):
            r, u, _b = vc.camera_basis(yaw, 30.0)
            at = cube.letter_spot(axis, r, u)
            if last is not None:
                assert abs(at.x() - last.x()) + abs(at.y() - last.y()) < 4.0
            last = at
            # ... and stays close to its corner.
            c = cube._project(corner[axis], r, u)
            assert math.hypot(at.x() - c.x(), at.y() - c.y()) <= vc._LETTER_GAP + 0.01
    # An edge: the front-top diagonal.
    cube.activate((0, -1, 1))
    _wait_view_animation(gl)
    assert gl.view_angles() == pytest.approx((0.0, 45.0))
    cube.activate("home")
    _wait_view_animation(gl)
    assert gl.view_angles() == pytest.approx(
        (gl._CAM_DEFAULT_YAW_DEG, gl._CAM_DEFAULT_PITCH_DEG))
    cube._set_hover((1, -1, 1))
    cube.grab()                                    # paints, hover and all
    cube._set_hover(None)
    w.view3d_act.setChecked(False)
    assert not cube.isVisible()


def test_sidebar_sections_collapse(window):
    """The Physical layers, Board Features and 3D models titles collapse and
    expand their panels on a click, remembered across launches."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from fyta.viewer.prefs import load_sidebar_section_collapsed
    w = window
    for key, title, panel in (("layers", w.layers_section, w.layers_panel),
                              ("features", w.features_section, w.features_panel),
                              ("models", w.models_section, w.chassis.panel)):
        assert title.is_expanded() and panel.isVisible()
        QTest.mouseClick(title, Qt.MouseButton.LeftButton, pos=QPoint(4, 4))
        assert not title.is_expanded() and not panel.isVisible()
        collapsed = title.arrow.pixmap().toImage()
        assert not collapsed.isNull() and load_sidebar_section_collapsed(key)
        QTest.mouseClick(title, Qt.MouseButton.LeftButton, pos=QPoint(4, 4))
        assert title.is_expanded() and panel.isVisible()
        assert title.arrow.pixmap().toImage() != collapsed
        assert not title.toolTip() and not load_sidebar_section_collapsed(key)


def test_physical_layers_panel(window, monkeypatch):
    """FYSA's Physical layers rows: eye, transparency and wire / solid style
    the 3D view; a row click makes the layer active; Shift+click isolates."""
    w = window
    p, v, gl = w.layers_panel, w.view, w.view.viewer
    assert w.analysis is not None
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QColorDialog

    assert p.colours == ["#ff0000", "#0000ff"]
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor("#287a34"))
    p.swatches[1].click()
    assert v.layer_colours == ["#ff0000", "#287a34"]
    assert p.state()["colours"] == {p.names[1]: "#287a34"}
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: QColor("#0000ff"))
    p.swatches[1].click()
    assert "colours" not in p.state()
    w.view3d_act.setChecked(True)
    assert gl._mesh_ranges is None and gl._pending_alpha is None
    p.eyes[1].setVisibleState(False)                     # hide the bottom layer
    assert v.layer_visible == [True, False]
    assert gl._mesh_ranges is not None and len(gl._mesh_ranges[0]) == 1
    assert p._all_eye.isVisibleState()                   # one still shown
    p.transp[0].setStep(2)
    assert v.layer_alpha[0] < 1.0
    assert gl._pending_alpha is not None and float(gl._pending_alpha.min()) < 1.0
    p.fills[0].setSolid(False)                           # wire: outline only
    assert gl._mesh_ranges[0] == []
    assert not p._all_fill.isSolid()
    # All layers row fans out; Shift+click isolates, again inverts.
    p._on_all_eye(True)
    p._all_fill.setSolid(True)
    p._on_all_transp(0)
    assert v.layer_visible == [True, True] and v.layer_solid == [True, True]
    assert gl._pending_alpha is None
    p._isolate(1)
    assert v.layer_visible == [False, True]
    p._isolate(1)
    assert v.layer_visible == [True, False]
    p._on_all_eye(True)
    # A row click makes that layer the active one; clicking it again clears
    # it, and the view follows the topmost shown layer.
    p._on_item_clicked(p.items[1])
    assert v.layer_index == 1 and p.active == 1
    p._on_item_clicked(p.items[1])
    assert p.active is None and v.layer_index == 0
    p._on_item_clicked(p.items[0])
    w.view3d_act.setChecked(False)
    assert v.layer_index == 0
    # After a run each part is still hatched: an outline and a hatch apiece.
    shown = [d for d, (li, _b, s) in v.part_bodies.items()
             if li == 0 and s not in v.hidden_legend]
    assert shown and len(v._part_outline_groups(0)) == 2 * len(shown)
    # Copper only (the mesh's copper share is 0.0 / 1.0 per triangle) draws
    # the copper triangles, in 2D and 3D.
    w.copper_only.setChecked(True)
    n2d = gl._n_indices
    assert 0 < n2d < 3 * w.analysis.model.mesh.n_tris
    w.view3d_act.setChecked(True)
    assert gl._n_indices > n2d
    w.view3d_act.setChecked(False)
    w.copper_only.setChecked(False)
    # The Copper view draws the exact copper triangles over the plain board,
    # not the mesh's copper share: as before a run, every shown layer in its
    # own colour, the active one last (on top).
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
    keys = [d.key for d in gl._copper_draws]
    assert len(keys) == 2 and keys[-1] == v.layer_index
    for d in gl._copper_draws:
        assert tuple(d.passes[0][0][:3]) == tuple(v._layer_rgb(d.key))
    w.copper_only.setChecked(True)                       # the copper alone
    assert gl._n_indices == 0 and gl._copper_draws
    w.view3d_act.setChecked(True)
    assert len(gl._copper_draws) == 2
    w.view3d_act.setChecked(False)
    w.copper_only.setChecked(False)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    assert gl._copper_draws == []
    # Only the active layer's copper in 2D: no other layer is drawn over it.
    assert v._layer_outlines() == []
    # A wire layer lies behind the active one in 2D, not over it: its
    # outlines a step back, so the active layer's surface hides them.
    from fyta.viewer.board_view import WIRE_DZ_2D
    p.fills[1].setSolid(False)
    [(_segs, _rgb, z)] = v._layer_outlines()
    assert z == -WIRE_DZ_2D
    # The Copper view: the active copper writes its depth; the plain board
    # lies behind every wire layer.
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
    assert [d.key for d in gl._copper_draws if d.depth] == [0]
    assert gl._data_z_max == v._board_z_2d() < z
    # A see-through active layer hides nothing: its copper writes no depth,
    # so the wire layer, still on its own plane, shows over it.
    p.transp[0].setStep(2)
    assert not any(d.depth for d in gl._copper_draws)
    assert v._layer_outlines()[0][2] == -WIRE_DZ_2D
    p.fills[1].setSolid(True)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    # A field view: a solid layer behind a see-through active one is drawn
    # under it, its surface on its own plane writing depth and its copper
    # outlined; the active surface last, writing none.
    n_nodes = w.analysis.model.mesh.n_nodes
    assert v._behind_2d() == [1]
    assert gl._n_vertices == 2 * n_nodes
    assert gl._mesh_range_depth == [True, False]
    assert gl._pending_positions[0, 2] == -WIRE_DZ_2D
    assert gl._pending_positions[-1, 2] == 0.0
    [(_segs, _rgb, z)] = v._layer_outlines()
    assert z == -WIRE_DZ_2D
    # An opaque active layer hides it.
    p.transp[0].setStep(0)
    assert v._behind_2d() == [] and gl._n_vertices == n_nodes
    assert gl._mesh_ranges is None and v._layer_outlines() == []


def test_physical_layers_saved_in_project(window, design):
    """The panel's state goes into the project's viewer settings by layer
    name, is written to the .fyta shortly after, and comes back on load."""
    from fyta.project_file import ProjectFile
    from fyta.viewer.layers_panel import LayersPanel
    from fyta.viewer.window import LAYERS_KEY
    w = window
    p = w.layers_panel
    top, bottom = p.names
    p.eyes[0].setVisibleState(False)
    p.transp[1].setStep(4)
    p.fills[1].setSolid(False)
    p._on_item_clicked(p.items[1])
    st = w.project.viewer_settings[LAYERS_KEY]
    assert st == {"hidden": [top], "steps": {bottom: 4}, "wire": [bottom], "active": bottom}
    assert w._layers_save_timer.isActive()
    w._flush_layers_save()
    assert ProjectFile.load(design.with_suffix(".fyta")).viewer_settings[LAYERS_KEY] == st
    # Restored on a fresh panel; unknown names are ignored.
    q = LayersPanel()
    q.set_layers([top, bottom])
    q.set_state({**st, "hidden": [top, "Gone"]})
    assert q.visible() == [False, True] and q.solid() == [True, False]
    assert q.transp[1].step() == 4 and q.active == 1
    assert q._all_eye.isVisibleState() and not q._all_fill.isSolid()
    # Back to the default for the tests that follow.
    p.set_state({"active": top})
    w._on_layers_changed()
    w._on_layer(0)
    w._flush_layers_save()
    assert w.project.viewer_settings[LAYERS_KEY] == {
        "hidden": [], "steps": {}, "wire": [], "active": top}


def test_stackup_figures_and_cross_section_heights():
    from fyta.viewer.setup_tabs import stackup_figures
    from fyta.viewer.stackup_view import CrossSection, DrawnPly, copper_oz
    fig = stackup_figures([("copper", 0.035, 386.0, 386.0), ("dielectric", 1.5, 0.81, 0.29),
                           ("copper", 0.035, 386.0, 386.0)])
    total = 1.57
    assert fig["k_xy"] == pytest.approx((2 * 0.035 * 386 + 1.5 * 0.81) / total)
    assert fig["k_z"] == pytest.approx(total / (2 * 0.035 / 386 + 1.5 / 0.29))
    assert sum(fig["share"]) == pytest.approx(100.0)
    assert fig["share"][1] > 99.9 and fig["copper_share"] > 95
    assert copper_oz(0.035) == "1 oz" and copper_oz(0.0175) == "0.5 oz"
    assert copper_oz(0.07) == "2 oz" and copper_oz(0.003) == ""
    cs = CrossSection()
    cs.set_plies([DrawnPly("m", "soldermask", 0.01), DrawnPly("c", "copper", 0.035),
                  DrawnPly("d", "dielectric", 1.5), DrawnPly("c2", "copper", 0.035)])
    hs = cs.heights(300)
    assert sum(hs) == 300
    assert min(hs) >= CrossSection.MIN_PX - 1 and hs[2] == max(hs)


def test_setup_change_marks_results_stale(window):
    from fyta.viewer.fypa_copies.theme import _T
    w = window
    assert w.analysis is not None and not w._stale
    before = w.conditions_tab.ambient.value()
    w.conditions_tab.ambient.setValue(40.0)
    assert w._stale
    assert w.project.thermal_settings["ambient_c"] == 40.0
    assert "out of date" in w.run_btn.toolTip()
    # Temperatures says so on its page too, and its verdicts go grey.
    temps, grey = w.temps_tab, _T()["fg_dim"]
    assert "Out of date" in temps.headline.text()
    assert temps.parts.item(0, 1).foreground().color().name() == grey
    temps.show_analysis(w.view.analysis)            # as a change of units or theme does
    assert "Out of date" in temps.headline.text()
    assert temps.parts.item(0, 1).foreground().color().name() == grey
    # Run is green again: a plain run and F5 are back.
    assert not w.run_btn.up_to_date and w.run_act.isEnabled()
    # Set back as it was (the run's settings were sparse, the tab now
    # writes them all): the results are the setup's again.
    w.conditions_tab.ambient.setValue(before)
    assert not w._stale and w.run_btn.up_to_date and "out of date" not in w.run_btn.toolTip()
    assert "Out of date" not in temps.headline.text()
    assert w._tab_strip.group_caption("results")[0] == "RESULTS (CORRELATIONS)"
    w.conditions_tab.ambient.setValue(40.0)     # the tests after this one run at 40 °C
    assert w._stale


def test_run_greys_while_up_to_date_and_ctrl_click_forces(window):
    """Run sits at the tab row's right-hand end; with nothing changed since
    the last run it greys (Analysis > Run / F5 off, a plain click ignored),
    and a Ctrl+click solves again anyway."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    w = window
    assert w.run_btn.parent() is w._tab_strip.corner_widget()
    if w._stale or w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    assert w.run_btn.isEnabled() and w.run_btn.up_to_date
    assert not w.run_act.isEnabled()
    assert "solved in" in w.run_btn.toolTip() and "Ctrl+click" in w.run_btn.toolTip()
    a = w.analysis
    QTest.mouseClick(w.run_btn, Qt.MouseButton.LeftButton)
    assert w._solve_thread is None and w.analysis is a          # ignored
    QTest.mouseClick(w.run_btn, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ControlModifier)
    assert w._solve_thread is not None                          # forced
    assert not w.run_btn.isEnabled()                            # while it runs
    assert w.wait_solved(120000)
    assert w.analysis is not a and w.run_btn.up_to_date and not w.run_act.isEnabled()
    # A setup change turns it green: a plain click runs.
    ambient = w.conditions_tab.ambient.value()
    w.conditions_tab.ambient.setValue(ambient + 1.0)
    assert not w.run_btn.up_to_date and w.run_act.isEnabled()
    QTest.mouseClick(w.run_btn, Qt.MouseButton.LeftButton)
    assert w._solve_thread is not None
    assert w.wait_solved(120000) and w.run_btn.up_to_date
    # The tests after this one run at the ambient before.
    w.conditions_tab.ambient.setValue(ambient)
    w.run()
    assert w.wait_solved(120000) and w.run_btn.up_to_date


def test_air_model_chip_menu_and_results_label(window):
    """The chip beside Run and Analysis > Air name and pick the next run's
    air model, in step with the Conditions tab; the results name the model
    that made them (caption, Run's tooltip, the colour scale), not the one
    set since."""
    w = window
    if not any(p.dissipates for p in w.parts):
        # Running just this test still needs a source of heat. Otherwise
        # Run opens the no-power dialog and waits for a user.
        table = w.parts_tab.table
        table.item(_row(table, "U1"), w.parts_tab.C_P).setText("750mW")
    if w._stale or w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    combo = w.conditions_tab.air_model
    assert w.run_btn.parent() is w.air_chip.parent()
    # The chip is its icon; its name is in the tooltip (and for a screen reader).
    from PySide6.QtCore import Qt
    assert w.air_chip.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert not w.air_chip.icon().isNull()
    assert w.air_chip.isEnabled() and w.air_chip.text() == "Correlations"
    assert w.air_chip.toolTip().startswith("Air model: Correlations")
    corr_icon = w.air_chip.icon().cacheKey()
    assert w.air_model_acts["correlations"].isChecked()
    # The menu's items carry the icons beside their names, the current one bold.
    assert all(not a.icon().isNull() for a in w.air_model_acts.values())
    assert w.air_model_acts["correlations"].font().bold()
    assert not w.air_model_acts["solved"].font().bold()
    assert w._tab_strip.group_caption("results")[0] == "RESULTS (CORRELATIONS)"
    assert "Correlations: solved in" in w.run_btn.toolTip()
    assert w.scale.bar._label.endswith("(correlations)")
    try:
        w.air_model_acts["solved"].trigger()
        assert combo.currentData() == "solved"
        assert w.project.thermal_settings["air_model"] == "solved"
        assert w.air_chip.text() == "Solved air (CFD)" and not w.air_chip.overridden
        assert w.air_chip.toolTip().startswith("Air model: Solved air (CFD)")
        quality = w.conditions_tab.air_quality
        assert quality.isEnabled() and quality.currentData() == "standard"
        quality.setCurrentIndex(quality.findData("draft"))
        assert w.project.thermal_settings["air_quality"] == "draft"
        assert "reduced accuracy" in w.air_chip.toolTip()
        air = w.conditions_tab
        assert "reduced accuracy" in air.air_sizes.text()
        values = air.air_fine.value(), air.air_max.value()
        quality.setCurrentIndex(quality.findData("fine"))
        assert (air.air_fine.value(), air.air_max.value()) == values
        assert "Fine" in air.air_sizes.text()
        assert air.air_device.currentData() == "auto"
        air.air_device.setCurrentIndex(air.air_device.findData("gpu"))
        assert not air.air_nest.isEnabled()
        assert w.project.thermal_settings["air_device"] == "gpu"
        air.air_device.setCurrentIndex(air.air_device.findData("auto"))
        assert air.air_nest.isEnabled()
        quality.setCurrentIndex(quality.findData("standard"))
        assert w.air_chip.icon().cacheKey() != corr_icon
        assert w.air_model_acts["solved"].isChecked()
        assert w.air_model_acts["solved"].font().bold()
        # A 3D model that will take over: a warning on the icon, and why.
        solved_icon = w.air_chip.icon().cacheKey()
        w.air_chip.set_model("solved", True)
        assert w.air_chip.icon().cacheKey() != solved_icon
        assert "3D model" in w.air_chip.toolTip()
        w._refresh_air_chip()
        assert not w.air_chip.overridden
        # The results on screen are still the correlations', out of date.
        assert w._stale
        assert w._tab_strip.group_caption("results")[0] == \
            "RESULTS (CORRELATIONS) - OUT OF DATE"
        # The Conditions tab's combo moves the chip and the menu too.
        combo.setCurrentIndex(combo.findData("correlations"))
        assert not quality.isEnabled()
        assert w.air_chip.text() == "Correlations"
        assert w.air_model_acts["correlations"].isChecked()
        # Back on the air model they were solved with: up to date again.
        assert not w._stale and w.run_btn.up_to_date and not w.run_act.isEnabled()
        assert w._tab_strip.group_caption("results")[0] == "RESULTS (CORRELATIONS)"
        assert "Correlations: solved in" in w.run_btn.toolTip()
    finally:
        w.set_air_model("correlations")
    w.air_settings_act.trigger()
    assert w.tabs.currentWidget() is w.conditions_tab
    w.run()
    assert w.wait_solved(120000) and w.run_btn.up_to_date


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
    # Hovering the part reads its junction and case, after the board's.
    v = w.view
    pr = w.analysis.result.parts["U1"]
    u1 = v.part_bodies["U1"][1].centroid
    own = [f"junction {pr.t_junction_c:.4g} °C", f"case {pr.t_case_c:.4g} °C"]
    assert v.temps_at(u1.x, u1.y, "U1") == own
    assert v.temps_at(u1.x, u1.y, None) == []            # no part, no heatsink
    assert v.part_at(u1.x, u1.y) == "U1"
    v._on_hover(u1.x, u1.y, True)
    text = v.readout.text()
    at = [text.index(s) for s in ("Board temperature ", "part U1", *own, "dissipates ")]
    assert at == sorted(at)
    # The part's own values in brackets after its name.
    assert f"part U1 [{own[0]} · {own[1]} · dissipates " in text


def test_report_from_window(window, tmp_path):
    from fyta.report import build_report, write_report
    w = window
    rep = build_report(w.board, w.project, analysis=w.analysis, shapes=w.copper.shapes)
    assert len(rep.figures) == 2
    (out,) = write_report(rep, tmp_path / "r.html")
    html = out.read_text(encoding="utf-8")
    assert "U1" in html and "Temperature maps" in html
    pdf = write_report(rep, tmp_path / "r.pdf")[0]
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_report_dialog_and_background_build(window, tmp_path):
    """Reports > Generate Report…: the dialog's choices, the standard name it
    offers, the build off the GUI thread, both formats, and the choices (the
    folder among them) kept in the project file for the next report."""
    from fyta.report import ReportSettings
    from fyta.report import files as rf
    from fyta.viewer.report_dialog import ReportDialog, generate_report
    w = window
    dlg = ReportDialog(ReportSettings(), w.design, w)
    dlg.author.setText(" A. N. Other ")
    dlg.revision.setText("B")
    dlg.fmt.setCurrentIndex(dlg.fmt.findData("both"))
    dlg.open_after.setChecked(False)
    s = dlg.chosen()
    assert (s.author, s.revision, s.fmt, s.open_after) == ("A. N. Other", "B", "both", False)
    # It says where the report will go: Reports beside the design, named for
    # the board, the tool, the revision and the day.
    assert f"{w.design.stem}_FYTA_RevB_" in dlg.where.text()
    assert str(w.design.parent / "Reports") in dlg.where.text()
    dlg.deleteLater()

    out = tmp_path / "kept" / rf.report_file_name(w.design.stem, "B", "html")
    job = generate_report(w, out, s)
    assert job is not None and w._report_job is job
    assert generate_report(w, out, s) is None           # one at a time
    assert job.wait(120000) and not job.error
    assert w._report_job is None
    assert [p.suffix for p in job.written] == [".html", ".pdf"]
    assert all(p.is_file() and p.parent == out.parent for p in job.written)
    assert w.last_report == out
    html = out.read_text(encoding="utf-8")
    assert "A. N. Other" in html and "Fingerprint" in html
    assert str(w.design.parent) not in html
    # Remembered, on disk too: the next report starts in the same folder.
    from fyta.project_file import load_beside
    kept = ReportSettings.from_dict(load_beside(w.design).report_settings)
    assert (kept.author, kept.revision, kept.fmt) == ("A. N. Other", "B", "both")
    assert rf.report_dir(w.design, kept.folder) == out.parent
    assert rf.default_report_path(w.design, "B", "both", kept.folder).name == \
        out.with_name(out.stem + "_2.html").name


def test_units_setting(window):
    """Settings > Units: every view follows, the project file stays SI and
    the choice is kept for the app."""
    from fyta import display_units as du
    from fyta.viewer.board_view import MODE_LABEL, MODE_TEMPERATURE
    from fyta.viewer.prefs import load_units
    w = window
    assert w.analysis is not None
    before = dict(w.project.thermal_settings)
    ambient = w.conditions_tab.ambient.value()
    t_lo, t_hi = w.view.data_range() if w.view.mode == MODE_TEMPERATURE else (None, None)
    try:
        w.distance_units.setCurrentIndex(w.distance_units.findData(du.IMPERIAL))
        w.temperature_units.setCurrentIndex(w.temperature_units.findData(du.FAHRENHEIT))
        assert load_units() == (du.IMPERIAL, du.FAHRENHEIT)
        head = [w.temps_tab.parts.horizontalHeaderItem(c).text()
                for c in range(w.temps_tab.parts.columnCount())]
        assert "Tj (°F)" in head and "ΨJT (°F/W)" in head
        assert w.conditions_tab.ambient.text().endswith("°F")
        assert w.conditions_tab.ambient.value() == pytest.approx(ambient)   # still °C inside
        assert w.conditions_tab.duct_w.suffix() == " in"
        assert w.project.thermal_settings == before                       # nothing re-saved
        assert MODE_LABEL[MODE_TEMPERATURE][1] == "°F"
        if t_lo is not None:
            lo, hi = w.view.data_range()
            assert hi == pytest.approx(t_hi * 1.8 + 32, rel=1e-6)
        assert "°F" in w.run_btn.toolTip()
    finally:
        w.distance_units.setCurrentIndex(w.distance_units.findData(du.METRIC))
        w.temperature_units.setCurrentIndex(w.temperature_units.findData(du.CELSIUS))
    assert du.current() == du.Units(du.METRIC, du.CELSIUS)
    assert w.conditions_tab.ambient.text().endswith("°C")


def test_scenarios_tab(window, design):
    from fyta.project_file import ProjectFile
    from fyta.scenarios import ViaArray
    w = window
    tab = w.scenarios_tab
    s = tab.new_scenario("Hot day")
    w.conditions_tab.ambient.setValue(55.0)
    assert s.conditions["ambient_c"] == 55.0
    tab.add_vias(ViaArray("U1", 2, 2, 1.0, 0.3))
    saved = ProjectFile.load(design.with_suffix(".fyta"))
    assert saved.what_ifs[0]["name"] == "Hot day"
    assert saved.what_ifs[0]["via_arrays"][0]["designator"] == "U1"
    tab.run()
    assert tab.wait(180)
    res = tab.results.get(s.id)
    assert res is not None
    assert tab.table.rowCount() == 1
    assert "Hottest point" in tab.summary.text()
    # Board follows the selected scenario. Change from design is a separate mode.
    import numpy as np

    from fyta.viewer.board_view import MODE_CHANGE, MODE_TEMPERATURE
    assert tab.board_btn.isEnabled()
    indicator = w.scenario_indicator
    indicator.menu.aboutToShow.emit()
    assert [a.data() for a in indicator.menu.actions()] == [None, s.id]
    w.tabs.setCurrentWidget(w.board_page)
    assert "Hot day" in indicator.open_button.text()
    tab.board_btn.click()
    v = w.view
    assert v.analysis is res.analysis and v.mode == MODE_TEMPERATURE
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_CHANGE))
    assert w.tabs.currentWidget() is w.board_page
    assert v.analysis is res.analysis and v.base is res.base and v.mode == MODE_CHANGE
    assert indicator.open_button.text() == "Scenario  ·  Hot day"
    assert "Hot day − base design" in indicator.banner.text()
    d = v.field(MODE_CHANGE)
    assert d is not None and d.shape == res.analysis.result.t_nodes.shape
    # The vias add nodes, so the design is interpolated onto the scenario's
    # mesh. Away from U1 the board is 15 K warmer (ambient 40 -> 55 °C);
    # under U1 the vias cool it by more than that.
    assert res.analysis.model.mesh.n_nodes != res.base.model.mesh.n_nodes
    assert float(np.median(d)) == pytest.approx(15.0, abs=1.5)
    assert float(d.min()) < 0.0
    lo, hi = v.data_range()
    assert lo == pytest.approx(-hi)
    x, y = res.analysis.model.mesh.xy.mean(axis=0)
    assert v.value_at(float(x), float(y)) is not None
    assert "Scenario: Hot day" in v.source_label and v.cmap == "RdBu_r"
    # Hovering U1 reads its junction's and case's change from the design.
    pa, pb = res.analysis.result.parts["U1"], res.base.result.parts["U1"]
    assert pa.t_case_c is not None and pb.t_case_c is not None
    u1 = v.part_bodies["U1"][1].centroid
    assert v.temps_at(u1.x, u1.y, "U1") == [
        f"junction {pa.t_junction_c - pb.t_junction_c:+.3g} K",
        f"case {pa.t_case_c - pb.t_case_c:+.3g} K"]
    # Back to the design: no change view, the absolute scheme again.
    indicator.menu.actions()[0].trigger()
    assert v.base is None and v.mode == MODE_TEMPERATURE
    assert indicator.open_button.text() == "Base design" and indicator.base_button.isHidden()
    assert w.mode_combo.findData(MODE_CHANGE) < 0 and v.cmap != "RdBu_r"
    w.show_scenario_on_board(s.id)
    # Reset the condition. The scenario stays selected but loses its stale heatmap.
    w.setup_editor.reset(next(x for x in w.setup_editor.items if x.key == "ambient_c"))
    assert "ambient_c" not in s.conditions and s.id not in tab.results
    indicator.menu.aboutToShow.emit()
    selected = indicator.menu.actions()[1]
    assert selected.isChecked() and "Not run" in selected.text()
    assert w._shown is None and v.base is None and w.view.analysis is None
    assert w.temps_tab.analysis is None and "Hot day" in indicator.open_button.text()
    assert "Run Scenario" in indicator.banner.text()
    tab.select(None)
    # The routes show on the Temperatures tab.
    from fyta.analysis import ROUTE_KEYS
    t = w.temps_tab.parts
    col = w.temps_tab.C_ROUTES + ROUTE_KEYS.index("vias")
    assert t.item(0, col) is not None and t.item(0, col).text() != ""


def test_board_scenario_indicators(qapp, tmp_path, monkeypatch):
    """The selected scenario can supply a result before the first base run."""
    from PySide6.QtWidgets import QInputDialog

    from fyta.project_file import ProjectFile
    from fyta.viewer.board_view import MODE_CHANGE, MODE_COPPER, MODE_TEMPERATURE
    from fyta.viewer.window import FytaWindow

    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, tmp_path / f.name)
    pcb = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name
    ProjectFile(design_path=str(pcb), source_kind="kicad", parts={"U1": {"power_w": 1.0}},
                thermal_settings={"mesh_max_area_mm2": 4.0}).save(pcb.with_suffix(".fyta"))
    w = FytaWindow()
    w.show()
    try:
        w.open_design(pcb)
        assert w.wait_loaded(30000) and w.analysis is None
        tab, chip = w.scenarios_tab, w.scenario_indicator
        assert chip.isHidden() and chip.banner.isHidden()
        first = tab.new_scenario("Warmer")
        w.conditions_tab.ambient.setValue(40)
        tab.run()
        assert tab.wait(60) and first.id in tab.results
        assert w.show_scenario_on_board(first.id)
        assert w.view.mode == MODE_TEMPERATURE
        w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_CHANGE))
        qapp.processEvents()
        assert chip.isVisible() and chip.banner.isVisible()
        assert "Warmer − base design" in chip.banner.text()
        assert chip.banner.y() > w.view_toolbar.geometry().bottom()
        assert w.view.mode == MODE_CHANGE
        w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_TEMPERATURE))
        qapp.processEvents()
        assert "Scenario" in chip.banner.text() and "−" not in chip.banner.text()
        w.tabs.setCurrentWidget(w.temps_tab)
        other = tab.new_scenario("Another")
        assert chip.isVisible() and "Another" in chip.open_button.text()
        assert w.temps_tab.analysis is None and w.view.mode == MODE_COPPER
        w.tabs.setCurrentWidget(w.temps_tab)
        assert chip.open_button.menu() is chip.menu
        chip.menu.aboutToShow.emit()
        assert [a.isChecked() for a in chip.menu.actions()] == [False, False, True]
        chip.menu.actions()[1].trigger()
        assert w.tabs.currentWidget() is w.temps_tab and tab.current() is first
        assert w.temps_tab.analysis is tab.results[first.id].analysis
        chip.menu.aboutToShow.emit()
        chip.menu.actions()[2].trigger()
        assert w.tabs.currentWidget() is w.temps_tab and tab.current() is other
        tab._delete()
        tab.select(first.id)
        name = "Air & heat <1> " + "abc" * 100
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (name, True))
        tab._rename()
        chip.menu.aboutToShow.emit()
        choice = chip.menu.actions()[1]
        assert name in chip.open_button.toolTip() and name in choice.toolTip()
        assert "Air && heat" in choice.text() and choice.data() == first.id
        assert name in w.view.source_label
        previous = w._shown
        tab.run()
        assert tab.wait(60) and w._shown is tab.results[first.id] and w._shown is not previous
        assert w.view.analysis is w._shown.analysis
        w.tabs.setCurrentWidget(w.board_page)
        w.find_bar.open()
        qapp.processEvents()
        assert "Air & heat" in chip.banner.text() and len(chip.banner.text()) < len(name)
        assert not chip.banner.geometry().intersects(w.find_bar.geometry())
        title = w._title_bar
        assert chip.geometry().right() < title.minBtn.x()
        assert title.title_label.isHidden() or title.title_label.geometry().right() < chip.x()
        chip.base_button.click()
        qapp.processEvents()
        assert w._shown is None and w.view.mode == MODE_TEMPERATURE
        assert w.view.analysis is tab.results[first.id].base
        assert chip.banner.text() == "Base design" and chip.base_button.isHidden()
        assert w.show_scenario_on_board(first.id)
        tab._delete()
        assert chip.isHidden() and chip.banner.isHidden() and w._shown is None
    finally:
        w.editor._baseline = None
        w.close()


def test_supply_sinks_and_auto_setup(window):
    from PySide6.QtCore import Qt

    from fyta.parts import FROM_SINKS
    w = window
    tab = w.parts_tab
    t = tab.table
    r = _row(t, "U2")
    t.selectRow(r)
    assert tab._sink_part == "U2" and tab.add_sink.isEnabled()
    t.item(r, tab.C_SIMPLE).setCheckState(Qt.CheckState.Unchecked)
    assert w.project.parts["U2"]["power_mode"] == "sinks"
    u2 = next(p for p in w.parts if p.designator == "U2")
    assert u2.power_w is None and u2.sink_problems     # no sinks yet
    tab.add_sink.click()
    tab.sinks.item(0, tab.S_NET).setText("+5V")
    tab.sinks.item(0, tab.S_V).setText("5")
    tab.sinks.item(0, tab.S_I).setText("200mA")
    u2 = next(p for p in w.parts if p.designator == "U2")
    assert u2.power_w == pytest.approx(1.0) and u2.power_from == FROM_SINKS
    assert "Total 1 W" in tab.sink_total.text()
    # Tick Simple again: the single figure (none here) is used, the sink stays.
    r = _row(t, "U2")
    t.item(r, tab.C_SIMPLE).setCheckState(Qt.CheckState.Checked)
    assert w.project.parts["U2"]["sinks"][0]["current_a"] == pytest.approx(0.2)
    u2 = next(p for p in w.parts if p.designator == "U2")
    assert u2.power_w is None
    # Auto setup on a board without pin names finds nothing, and says why.
    dlg = w.open_autosetup()
    assert dlg is not None
    # One Go button, which reads Stop while the search runs.
    assert dlg.run_btn.text() == "Go" and not hasattr(dlg, "stop_btn")
    dlg.run_btn.click()
    assert dlg.run_btn.text() == "Stop" or dlg._thread is None
    assert dlg.wait(60)
    assert dlg.run_btn.text() == "Go" and dlg.run_btn.isEnabled()
    assert dlg.result is not None and not dlg.result.suggestions
    assert "no pin names" in dlg.notes.text()
    dlg.reject()


def test_ics_only_filter(window):
    from fyta.viewer.prefs import load_ic_designators
    w = window
    tab = w.parts_tab
    t = tab.table

    def shown() -> set[str]:
        return {t.item(r, tab.C_DES).text() for r in range(t.rowCount())
                if not t.isRowHidden(r)}

    assert load_ic_designators() == ["U?", "IC?"]
    everything = shown()
    assert {"U1", "U2"} <= everything                 # the internal test design has only U1, U2
    tab.only_ics.setChecked(True)
    assert shown() == everything
    # Settings: the list editor saves for the app and the filter follows.
    ed = w.ic_designators_editor
    ed.set_items(["IC?"])
    ed._emit()
    assert load_ic_designators() == ["IC?"]
    assert shown() == set()
    assert tab.count.text() == f"0 of {t.rowCount()} parts"
    ed.add_edit.setText("u2")                       # literal, case insensitive
    ed._add_from_edit()
    assert load_ic_designators() == ["IC?", "u2"]
    assert shown() == {"U2"}
    ed._reset()
    assert load_ic_designators() == ["U?", "IC?"]
    assert shown() == everything
    tab.only_ics.setChecked(False)


def _top_copper_point(board) -> tuple[float, float]:
    best = None
    for (lid, _net), g in board.copper_shapes.items():
        if lid != 1 or g.is_empty:
            continue
        for piece in getattr(g, "geoms", [g]):
            if best is None or piece.area > best.area:
                best = piece
    assert best is not None
    inner = best.buffer(-3.0)
    p = (inner if not inner.is_empty else best).representative_point()
    return p.x, p.y


def _answer_unsaved(monkeypatch, label: str) -> list[str]:
    """Answer the editor's Unsaved Changes box with the button *label*;
    the box's texts asked are listed."""
    from PySide6.QtWidgets import QMessageBox
    asked: list[str] = []

    def fake_exec(box):
        asked.append(box.text())
        box._picked = next(b for b in box.buttons() if b.text().replace("&", "") == label)
        return 0
    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box._picked)
    return asked


def test_editor_asks_before_leaving_unapplied_edits(window, monkeypatch):
    """Edits not applied are not lost by clicking off the part: Cancel stays,
    Discard drops them, Apply keeps them; an unedited part leaves quietly."""
    w = window
    ed = w.editor
    w.editor_act.setChecked(True)
    a, b = (c.designator for c in w.board.extract.pcb_components[:2])
    old_power = dict(w.project.parts.get(a) or {}).get("power_w")
    ed.select(a)
    asked = _answer_unsaved(monkeypatch, "Cancel")
    ed.select(b)                                 # nothing edited: no question
    assert not asked and ed.selected == b
    ed.select(a)
    ed.panel.power.setText("2.5")
    ed.select(b)
    assert asked and ed.selected == a and ed.panel.power.text() == "2.5"
    ed.select(None)                              # clicking empty board asks too
    assert len(asked) == 2 and ed.selected == a
    _answer_unsaved(monkeypatch, "Discard")
    ed.select(b)
    assert ed.selected == b
    assert dict(w.project.parts.get(a) or {}).get("power_w") == old_power
    ed.select(a)
    ed.panel.power.setText("2.5")
    asked = _answer_unsaved(monkeypatch, "Apply")
    ed.select(b)
    assert asked and ed.selected == b
    assert w.project.parts[a]["power_w"] == pytest.approx(2.5)
    # Leaving editor mode asks; Cancel keeps it on.
    ed.panel.power.setText("3")
    asked = _answer_unsaved(monkeypatch, "Cancel")
    w.editor_act.setChecked(False)
    assert asked and ed.active and ed.toggle_btn.isChecked() and w.editor_act.isChecked()
    _answer_unsaved(monkeypatch, "Discard")
    w.editor_act.setChecked(False)
    assert not ed.active and not ed.toggle_btn.isChecked() and not w.editor_act.isChecked()
    # The part selected is shown read only out of editor mode.
    assert ed.viewing == b and w.view.highlight == b
    # Leave the shared window as found: nothing shown, the power applied
    # above undone.
    w._on_escape()
    assert ed.viewing is None
    if old_power is None:
        w.project.parts[a].pop("power_w", None)
    else:
        w.project.parts[a]["power_w"] = old_power
    w._on_parts_changed()


def test_editor_body_fields_lock_for_a_design_model(window):
    """A part whose design has a 3D model: the panel says so, shows the
    model's height and standoff locked (Apply keeps what was entered), and
    the STEP field offers to replace it. Without one the fields are open,
    and a STEP model typed then cleared gives back what was entered."""
    from types import SimpleNamespace

    from fyta.bodies import SOURCE_DESIGN_MODEL
    from fyta.parts import PartSetup
    p = window.editor.panel
    setup = PartSetup(body_height_mm=4.0, standoff_mm=0.3)
    db = SimpleNamespace(source=SOURCE_DESIGN_MODEL, model="embedded model", height_mm=2.35,
                         z_bottom_mm=0.12, gap_assumed=False)
    p.show_part("U1", None, None, setup, design_body=db)
    assert not p.body_h.isEnabled() and not p.standoff.isEnabled()
    assert p.body_h.si() == pytest.approx(2.35) and p.standoff.si() == pytest.approx(0.12)
    assert "imported from the design" in p.model_info.text()
    assert p.step_label.text() == "Replace with" and not p.off[0].isEnabled()
    s = p.setup(setup)
    assert (s.body_height_mm, s.standoff_mm) == (4.0, 0.3)
    p.step.setText("x.step")
    assert p.off[0].isEnabled() and p.body_h.si() is None
    p.step.setText("")
    assert p.body_h.si() == pytest.approx(2.35)
    # No design model: open, and a typed STEP model locks them only while there.
    p.show_part("U1", None, None, setup)
    assert p.body_h.isEnabled() and p.body_h.si() == pytest.approx(4.0)
    assert p.step_label.text() == "STEP model" and not p.model_info.text()
    p.body_h.set_si(5.0)
    p.step.setText("x.step")
    assert not p.body_h.isEnabled() and p.setup(setup).body_height_mm == 4.0
    p.step.setText("")
    assert p.body_h.isEnabled() and p.body_h.si() == pytest.approx(5.0)
    assert p.setup(setup).body_height_mm == pytest.approx(5.0)
    p.clear()                                    # the window is shared


def test_editor_shows_a_design_parts_body_size(window):
    """A design part's Width and Height are its body's, in its own frame
    (not the spin boxes' minimum or the last placed part's); blank when
    not known. The read-only view lists the same size."""
    import shapely
    from shapely import affinity

    from fyta.parts import PartSetup
    from fyta.placed import PlacedPart
    from fyta.viewer.part_editor import body_size, part_details

    body = affinity.rotate(shapely.box(0, 0, 12.0, 8.0), 90, origin="centroid")
    assert body_size(body, 90) == pytest.approx((12.0, 8.0))
    assert body_size(shapely.Polygon(), 0) is None

    from fyta.importers.altium.extract import Pt2D
    comp = type("C", (), {"layer_name": "TOP", "center": Pt2D(5.0, 6.0), "rotation_deg": 90.0})()
    p = window.editor.panel
    p.show_part("Q9", PlacedPart(designator="Q9", x_mm=1, y_mm=2, w_mm=3, h_mm=4), None,
                PartSetup())
    p.show_part("U1", None, comp, PartSetup(), design_size=(12.0, 8.0))
    assert (p.size_w.value(), p.size_h.value()) == pytest.approx((12.0, 8.0))
    assert p.size_w.text() != " "
    p.show_part("U1", None, comp, PartSetup())
    assert p.size_w.text().strip() == "" and p.size_h.text().strip() == ""
    p.clear()
    rows = dict(part_details(None, comp, PartSetup(), design_size=(12.0, 8.0))[0][1])
    assert "12.00" in rows["Size"] and "8.00" in rows["Size"]


def test_editor_mode_places_parts_and_models(window, design, tmp_path):
    """Editor mode (FYPA's fashion): place a part by dragging a rectangle,
    set its values in the panel, give a design part a STEP model, run, and
    see the bodies in 3D."""
    from pathlib import Path

    from fyta.bodies import SOURCE_ASSIGNED, SOURCE_ENTERED
    from fyta.project_file import ProjectFile
    w = window
    ed = w.editor
    gl = w.view.viewer
    w.editor_act.setChecked(True)
    assert ed.active and ed.toggle_btn.isChecked() and ed.place_btn.isVisible()
    assert gl._editor_mode
    # FYPA's panel: open all through editor mode, flush right and full
    # height, the hint only until a part is selected; resized and collapsed
    # by its handle.
    p = ed.panel
    assert p.isVisible() and not p.form_host.isVisible() and ed.handle.isVisible()
    assert p.x() + p.width() == gl.width() and p.height() == gl.height()
    ed._on_panel_resized(10)
    assert p.width() == 200                              # FYPA's minimum
    ed._on_panel_resized(300)
    ed.toggle_panel()
    assert not p.isVisible() and gl._legend_right_inset == ed.handle.width()
    ed.toggle_panel()
    assert p.isVisible()
    x, y = _top_copper_point(w.board)
    ed.place_btn.setChecked(True)
    gl.editorMarqueeSelected.emit(x - 2.0, y - 1.5, x + 2.0, y + 1.5, False, False)
    assert ed.selected == "PP1" and ed.panel.isVisible() and not ed.place_btn.isChecked()
    assert any(c.designator == "PP1" for c in w.board.components)
    assert any(p.designator == "PP1" for p in w.parts)
    # Drawn (and boxed) before it has a power; editor mode outlines every part.
    from fyta.analysis import NO_POWER
    assert w.view.part_bodies["PP1"][2] == NO_POWER
    assert len(w.view.part_bodies) == len(w.parts)
    assert len(gl._editor_selection_bboxes) == 1
    # A placed part offers the heat margin, with its ⓘ help.
    assert ed.panel.heat_margin.isVisible() and ed.panel.heat_margin_help.isVisible()
    # The editor buttons sit in the corner, and the legend moves clear of the panel.
    assert ed.toggle_btn.pos().y() == 8
    assert gl._legend_right_inset > 0
    ed.panel.power.setText("500mW")
    ed.panel.body_h.setText("1.5")
    ed.apply()
    assert w.project.parts["PP1"]["power_w"] == pytest.approx(0.5)
    assert w.project.parts["PP1"]["body_height_mm"] == pytest.approx(1.5)
    saved = ProjectFile.load(design.with_suffix(".fyta"))
    assert saved.placed_parts[0]["designator"] == "PP1"
    # Drag it: placed parts move (a whole grid step here: the snap grid is on).
    assert ed._hit_placed(x, y)
    x_was = w.project.placed_parts[0]["x_mm"]
    gl.editorDragStarted.emit(x, y)
    gl.editorDragMoved.emit(x + 0.5, y)
    gl.editorDragReleased.emit(x + 1.0, y)
    assert w.project.placed_parts[0]["x_mm"] == pytest.approx(x_was + 1.0)
    # A design part: its position is the design's; a STEP model for its body.
    step = Path(__file__).parent / "data" / "step" / "box_10x6x2.step"
    ed.select("U1")
    power_before = dict(w.project.parts.get("U1") or {}).get("power_w")
    assert not ed.panel.des.isEnabled() and not ed.panel.pos_x.isEnabled()
    assert not ed.panel.delete_btn.isVisible()
    assert ed.panel.pn.isEnabled()                       # any part's part number
    assert not ed.panel.heat_margin.isVisible()          # placed parts only
    assert not ed.panel.heat_margin_help.isVisible()
    # Offset and rotate move only a STEP model chosen here; a chosen one
    # locks the height and standoff (it gives them), and Apply keeps them.
    assert not ed.panel.off[0].isEnabled() and not ed.panel.rotm[0].isEnabled()
    assert ed.panel.step_label.text() in ("STEP model", "Replace with")
    ed.panel.step.setText(str(step))
    assert ed.panel.off[0].isEnabled() and not ed.panel.body_h.isEnabled()
    assert not ed.panel.standoff.isEnabled() and ed.panel.model_info.text()
    for wgt, v in zip(ed.panel.off, (-10.0, -6.0, -1.0), strict=True):
        wgt.setValue(v)
    ed.apply()
    assert w.project.parts["U1"]["step_model"] == str(step)
    assert w.project.parts["U1"].get("power_w") == power_before     # kept
    w.run()
    assert w.wait_solved(120000)
    a = w.analysis
    assert a.bodies["PP1"].source == SOURCE_ENTERED
    assert a.bodies["U1"].source == SOURCE_ASSIGNED
    assert "PP1" in a.result.bodies_c and abs(a.result.balance_error_w) < 1e-3
    # 3D: the bodies stand on the board, coloured; hidden in the relief.
    w.view3d_act.setChecked(True)
    assert gl._n_ovl_vertices > 0
    w._hotkey_toggle_relief()
    assert gl._n_ovl_vertices == 0
    w._hotkey_toggle_relief()
    w._hotkey_toggle_relief()
    w.bodies_act.setChecked(False)
    # No bodies left: only the air region's faint faces (its veil), if any.
    assert gl._n_ovl_vertices == gl._n_ovl_veil_vertices
    w.bodies_act.setChecked(True)
    # The view toolbar mirrors the actions both ways; Shift+Z is the bodies key.
    tb = w.view_toolbar
    assert w.bodies_act.shortcut().toString() == "Shift+Z"
    assert tb.bodies_btn.isVisible() and tb.relief_btn.isVisible()
    # Each state selects its own icon.
    assert tb.view3d_btn.state == 1 and tb.bodies_btn.state == 1
    assert not tb.view3d_btn.isCheckable()          # a mode, not an on / off
    tb.bodies_btn.click()
    assert not w.bodies_act.isChecked() and gl._n_ovl_vertices == gl._n_ovl_veil_vertices
    assert tb.bodies_btn.state == 0 and "hidden" in tb.bodies_btn.toolTip()
    w.bodies_act.setChecked(True)
    assert tb.bodies_btn.state == 1 and gl._n_ovl_vertices > 0
    tb.relief_btn.click()
    assert w.relief_combo.currentIndex() == 1 and tb.relief_btn.state == 1
    tb.relief_btn.click()
    assert w.relief_combo.currentIndex() == 2 and tb.relief_btn.state == 2
    assert "ignoring layers" in tb.relief_btn.toolTip()
    tb.relief_btn.click()
    assert w.relief_combo.currentIndex() == 0 and tb.relief_btn.state == 0
    # Each mode has its own picture.
    def picture(button, state):
        button.set_state(state)
        return button.grab().toImage()
    for button, modes in ((tb.view3d_btn, 2), (tb.relief_btn, 3), (tb.bodies_btn, 2),
                          (tb.ortho_btn, 2)):
        was = button.state
        shots = [picture(button, s) for s in range(modes)]
        assert all(a != b for i, a in enumerate(shots) for b in shots[i + 1:])
        button.set_state(was)
    # Orthographic: the button and View > Orthographic 3D follow each other.
    assert tb.ortho_btn.isVisible() and tb.ortho_btn.state == 0
    tb.ortho_btn.click()
    assert w.ortho_act.isChecked() and gl.projection() == "orthographic"
    assert tb.ortho_btn.state == 1
    w.ortho_act.setChecked(False)
    assert tb.ortho_btn.state == 0 and gl.projection() == "perspective"
    tb.view3d_btn.click()
    assert not w.view3d_act.isChecked() and tb.view3d_btn.state == 0
    assert tb.view3d_btn.isVisible() and not tb.bodies_btn.isVisible()
    assert not tb.relief_btn.isVisible() and not tb.ortho_btn.isVisible()
    tb.view3d_btn.click()
    assert w.view3d_act.isChecked() and tb.view3d_btn.state == 1
    w.view3d_act.setChecked(False)
    # Delete the placed part; leave editor mode.
    ed.select("PP1")
    ed.delete()
    assert not w.project.placed_parts and "PP1" not in w.project.parts
    assert not any(c.designator == "PP1" for c in w.board.components)
    w.editor_act.setChecked(False)
    assert not ed.active and not ed.place_btn.isVisible() and not gl._editor_mode


def test_editor_snap_grid(window, monkeypatch):
    """The snap grid in editor mode: a part drawn has its corners on the grid
    from the board origin, a placed part moves in whole steps, Ctrl held
    (or the grid off) places freely, and Ctrl+G's menu sets the spacing in
    the shown units. Remembered, and in exported settings."""
    from fyta import display_units as du
    from fyta.viewer import prefs
    from fyta.viewer import settings_file as sf
    from fyta.viewer import snap_grid as sg
    w = window
    ed, gl = w.editor, w.view.viewer
    assert not w.grid_act.isEnabled()                    # editor mode only
    w.editor_act.setChecked(True)
    assert w.grid_act.isEnabled() and w.grid_act.shortcut().toString() == "Ctrl+G"
    assert ed.grid_btn.isVisible() and ed.grid_btn.isChecked()
    assert ed.grid.on and ed.grid.pitch_mm == pytest.approx(1.0)
    # Not placing: nothing of the grid shows (the editor's background grid
    # is its own), and toggling it changes nothing on the view.
    assert gl._snap_pitch_mm is None and gl.snap_line_step() is None
    ed.grid_btn.click()
    ed.grid_btn.click()
    assert ed.grid.on and gl._snap_pitch_mm is None and gl.cursor_readout() is None
    x, y = (float(round(v)) for v in _top_copper_point(w.board))     # a grid point
    ed.place_btn.setChecked(True)
    assert gl.snap_line_step() is not None and gl._marquee_snap is not None
    # The step drawn is a 1, 5, 10 ... multiple of the spacing, never too dense.
    step = gl.snap_line_step()
    assert any(math.isclose(step, k) for k in (1, 5, 10, 50, 100, 500, 1000))
    assert step / gl._mm_per_pixel >= gl._SNAP_LINE_MIN_PX - 1e-6
    # Hover: the snapped point and the grid beside the cursor.
    gl.mouseHoveredAt.emit(x + 0.3, y - 0.2, True)
    text = gl.cursor_readout()
    assert text is not None and "Grid 1 mm" in text
    assert gl._cursor_readout[1] == pytest.approx((x, y))
    # Dragging the band: its size on the grid.
    gl.editorMarqueeMoved.emit(x - 2.2, y - 1.4, x + 2.1, y + 1.6)
    assert gl.cursor_readout().startswith("4.00 × 3.00 mm")
    gl.editorMarqueeSelected.emit(x - 2.2, y - 1.4, x + 2.1, y + 1.6, False, False)
    des = ed.selected
    pp = next(d for d in w.project.placed_parts if d["designator"] == des)
    assert (pp["w_mm"], pp["h_mm"]) == pytest.approx((4.0, 3.0))
    for c, half in ((pp["x_mm"], 2.0), (pp["y_mm"], 1.5)):
        assert (c - half) == pytest.approx(round(c - half))       # corners on the grid
    assert gl.cursor_readout() is None and gl.snap_line_step() is None
    # Moved in whole steps: 1.4 mm of travel is one step, 1.6 two.
    cx, cy = pp["x_mm"], pp["y_mm"]
    gl.editorDragStarted.emit(cx, cy)
    assert gl.snap_line_step() is not None
    gl.editorDragMoved.emit(cx + 1.4, cy + 0.2)
    assert gl.cursor_readout().startswith(des)
    gl.editorDragReleased.emit(cx + 1.4, cy + 1.6)
    pp = next(d for d in w.project.placed_parts if d["designator"] == des)
    assert (pp["x_mm"], pp["y_mm"]) == pytest.approx((cx + 1.0, cy + 2.0))
    assert gl.cursor_readout() is None
    # Ctrl held: free.
    monkeypatch.setattr(sg, "snap_suspended", lambda: True)
    assert "free while Ctrl is held" in ed.grid.status()
    gl.editorDragStarted.emit(cx + 1.0, cy + 2.0)
    gl.editorDragReleased.emit(cx + 1.3, cy + 2.0)
    pp = next(d for d in w.project.placed_parts if d["designator"] == des)
    assert pp["x_mm"] == pytest.approx(cx + 1.3)
    monkeypatch.undo()
    ed.select(des)
    ed.delete()
    # Too small for the grid: nothing placed, and said why.
    notes = []
    monkeypatch.setattr(w, "notify", lambda text, *a, **k: notes.append(text))
    n = len(w.project.placed_parts)
    ed.place_btn.setChecked(True)
    gl.editorMarqueeSelected.emit(x + 0.1, y + 0.1, x + 0.3, y + 0.3, False, False)
    assert len(w.project.placed_parts) == n and notes and "grid step" in notes[0]
    monkeypatch.undo()
    # The button turns snapping off (remembered): drawn as dragged.
    ed.grid_btn.click()
    assert not ed.grid.on and not prefs.load_snap_grid()
    assert gl._snap_pitch_mm is None and gl.snap_line_step() is None
    assert ed.grid.snap(x + 0.3, y + 0.3) == (x + 0.3, y + 0.3)
    gl.mouseHoveredAt.emit(x, y, True)
    assert "Grid off" in gl.cursor_readout()
    # Ctrl+G's menu: a preset turns it back on with that spacing.
    m = ed.grid.menu()
    names = [a.text() for a in m.actions() if a.isCheckable()]
    assert names[0] == "Snap to Grid" and "0.25 mm" in names and "2.5 mm" in names
    next(a for a in m.actions() if a.text() == "0.5 mm").trigger()
    assert ed.grid.on and ed.grid_btn.isChecked() and ed.grid.pitch_mm == pytest.approx(0.5)
    assert prefs.load_grid_pitch_mm() == pytest.approx(0.5)
    assert "0.5 mm" in ed.grid_btn.toolTip()
    # Any other spacing, typed with a unit; out of range is refused.
    from PySide6.QtWidgets import QLineEdit
    m = ed.grid.menu()
    field = m.findChild(QLineEdit, "snapGridOther")
    field.setText("20mil")
    field.returnPressed.emit()
    assert ed.grid.pitch_mm == pytest.approx(0.508)
    m = ed.grid.menu()
    field = m.findChild(QLineEdit, "snapGridOther")
    assert field.text() == "0.508"                       # not a preset: shown
    field.setText("500")
    field.returnPressed.emit()
    assert ed.grid.pitch_mm == pytest.approx(0.508) and "e05050" in field.styleSheet()
    # G turns snapping off and on again, with a short note.
    keys = {sc.key().toString(): sc for sc in w._shortcuts}
    assert "G" in keys
    notes = []
    monkeypatch.setattr(w, "notify", lambda text, *a, **k: notes.append(text))
    keys["G"].activated.emit()
    assert not ed.grid.on and not ed.grid_btn.isChecked() and notes[-1] == "Snap to grid off"
    keys["G"].activated.emit()
    assert ed.grid.on and ed.grid_btn.isChecked() and notes[-1].startswith("Snap to grid on")
    monkeypatch.undo()
    # Imperial: presets in mil.
    with du.using(distance=du.IMPERIAL):
        names = [a.text() for a in ed.grid.menu().actions() if a.isCheckable()]
        assert "50 mil" in names and "100 mil" in names
    # Exported settings carry it; an imported change reaches the editor.
    assert sf.current_settings()["editor"] == {"snap_grid": True,
                                               "grid_pitch_mm": pytest.approx(0.508)}
    prefs.save_grid_pitch_mm(2.5)
    w.apply_saved_prefs()
    assert ed.grid.pitch_mm == pytest.approx(2.5) and gl._snap_pitch_mm == pytest.approx(2.5)
    ed.grid.set_pitch(1.0)
    # Ctrl+G opens the menu at once (not modal).
    from PySide6.QtWidgets import QMenu
    w.grid_act.trigger()
    menus = [m for m in gl.findChildren(QMenu, "snapGridMenu") if m.isVisible()]
    assert menus
    for m in menus:
        m.close()
    ed.place_btn.setChecked(False)
    w.editor_act.setChecked(False)
    assert not ed.grid_btn.isVisible() and not w.grid_act.isEnabled()
    assert gl.cursor_readout() is None
    ed.toggle_grid()                                     # G does nothing out of editor mode
    assert ed.grid.on


def test_editor_marquee_selects_parts_and_sets_them_together(window, monkeypatch):
    """FYPA's marquee in editor mode: a box round parts selects those wholly
    inside it (Shift adds, Ctrl toggles); a field they differ on shows *, and
    Apply writes only the fields edited, to every selected part."""
    w = window
    ed, v, gl, p = w.editor, w.view, w.view.viewer, w.editor.panel
    saved = {d: dict(s) for d, s in w.project.parts.items()}
    w.editor_act.setChecked(True)
    top = sorted((body.area, d) for d, (li, body, _s) in v.part_bodies.items()
                 if li == v.parts_layer())
    a, b = top[0][1], top[1][1]
    ba, bb = v.part_bodies[a][1].bounds, v.part_bodies[b][1].bounds
    box = (min(ba[0], bb[0]) - 0.01, min(ba[1], bb[1]) - 0.01,
           max(ba[2], bb[2]) + 0.01, max(ba[3], bb[3]) + 0.01)
    inside = v.parts_in(*box)
    assert a in inside and b in inside
    # Different powers, one shared θJB.
    w.project.parts.setdefault(a, {})["power_w"] = 0.1
    w.project.parts.setdefault(b, {})["power_w"] = 0.2
    for d in inside:
        w.project.parts.setdefault(d, {})["theta_jb"] = 12.0
    w._on_parts_changed()
    gl.editorMarqueeSelected.emit(*box, False, False)
    assert ed.multi == inside and ed.selected is None
    assert len(gl._editor_selection_bboxes) == len(inside)
    assert p.multi_host.isVisibleTo(p) and not p.form_host.isVisibleTo(p)
    assert p.m_power.text() == "*" and p.m_theta_jb.si() == pytest.approx(12.0)
    assert p.m_apply_btn.text() == f"Apply to {len(inside)}"
    # Apply untouched: nothing written.
    ed.apply()
    assert w.project.parts[a]["power_w"] == pytest.approx(0.1)
    # One power for all of them; θJB (not edited) kept.
    p.m_power.setText("250mW")
    p.m_power.textEdited.emit("250mW")
    assert ed.dirty()
    ed.apply()
    for d in inside:
        assert w.project.parts[d]["power_w"] == pytest.approx(0.25)
        assert w.project.parts[d]["theta_jb"] == pytest.approx(12.0)
    assert p.m_power.text() == "0.25" and not ed.dirty() and "Power" in p.m_status.text()
    # A bad value is refused, and nothing written.
    p.m_power.setText("lots")
    p.m_power.textEdited.emit("lots")
    ed.apply()
    assert "Power must be" in p.m_status.text()
    assert w.project.parts[a]["power_w"] == pytest.approx(0.25)
    # Leaving with edits not applied asks; Discard drops them.
    asked = _answer_unsaved(monkeypatch, "Discard")
    ed.select(None)
    assert asked and "selected parts" in asked[0] and not ed.multi
    assert not p.multi_host.isVisibleTo(p) and not gl._editor_selection_bboxes
    # One part boxed: its own form. Shift+drag adds; Ctrl+drag takes away.
    ed.select(a)
    assert ed.selected == a and not ed.multi
    gl.editorMarqueeSelected.emit(bb[0] - 0.01, bb[1] - 0.01, bb[2] + 0.01, bb[3] + 0.01,
                                  True, False)
    assert a in ed.multi and b in ed.multi
    gl.editorMarqueeSelected.emit(bb[0] - 0.01, bb[1] - 0.01, bb[2] + 0.01, bb[3] + 0.01,
                                  False, True)
    assert b not in ed.multi and (a in ed.multi or ed.selected == a)
    # Ctrl+click toggles the part under the cursor; Shift+click adds it.
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    pt = v.part_bodies[b][1].representative_point()
    assert v.part_at(pt.x, pt.y) == b
    monkeypatch.setattr(QApplication, "keyboardModifiers",
                        staticmethod(lambda: Qt.KeyboardModifier.ShiftModifier))
    ed.click(pt.x, pt.y)
    assert a in ed.multi and b in ed.multi
    monkeypatch.setattr(QApplication, "keyboardModifiers",
                        staticmethod(lambda: Qt.KeyboardModifier.ControlModifier))
    ed.click(pt.x, pt.y)
    assert b not in ed.multi
    monkeypatch.setattr(QApplication, "keyboardModifiers",
                        staticmethod(lambda: Qt.KeyboardModifier.NoModifier))
    # A box round nothing clears the selection; Esc clears a multi-selection.
    gl.editorMarqueeSelected.emit(*box, False, False)
    assert ed.multi
    w._on_escape()
    assert not ed.multi and ed.selected is None
    gl.editorMarqueeSelected.emit(*box, False, False)
    far = v.outline.bounds
    gl.editorMarqueeSelected.emit(far[2] + 50, far[3] + 50, far[2] + 60, far[3] + 60,
                                  False, False)
    assert not ed.multi and ed.selected is None
    w.editor_act.setChecked(False)
    w.project.parts.clear()
    w.project.parts.update(saved)
    w._on_parts_changed()


def test_editor_marquee_direction_picks_enclosed_or_touching(window):
    """A box dragged upward (press below release) takes only the parts wholly
    inside; dragged downward (press above release) it takes every part it
    touches."""
    w = window
    ed, v, gl = w.editor, w.view, w.view.viewer
    w.editor_act.setChecked(True)
    big = max((body.area, d) for d, (li, body, _s) in v.part_bodies.items()
              if li == v.parts_layer())[1]
    b = v.part_bodies[big][1].bounds
    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    # The box covers the part's lower-left quarter, clipping it.
    lo, hi = (b[0] - 0.01, b[1] - 0.01), (cx, cy)
    assert big not in v.parts_in(*lo, *hi)
    assert big in v.parts_in(*lo, *hi, touching=True)
    # Upward drag: press at the bottom corner.
    gl.editorMarqueeSelected.emit(lo[0], lo[1], hi[0], hi[1], False, False)
    assert big not in ed.multi and ed.selected != big
    # Downward drag over the same box: press at the top corner.
    gl.editorMarqueeSelected.emit(lo[0], hi[1], hi[0], lo[1], False, False)
    assert big in ed.multi or ed.selected == big
    far = v.outline.bounds
    gl.editorMarqueeSelected.emit(far[2] + 50, far[3] + 60, far[2] + 60, far[3] + 50,
                                  False, False)
    assert not ed.multi and ed.selected is None
    w.editor_act.setChecked(False)


def test_editor_mode_outlines_parts_whatever_the_active_layer(window, monkeypatch):
    """Editor mode draws and picks the parts of the side being edited while
    the active layer is hidden (a project saved with only another layer
    shown) and while it is an inner layer."""
    w = window
    v, p, gl = w.view, w.layers_panel, w.view.viewer
    drawn: list[int] = []
    real = gl.set_outlines
    monkeypatch.setattr(gl, "set_outlines",
                        lambda pos, col, relief=None: (drawn.append(len(pos)),
                                                       real(pos, col, relief=relief))[1])
    assert v.layer_index == 0 and not v.editing
    # The active layer hidden on the view (the panel no longer lets an
    # active layer be hidden; the view still copes).
    v.layer_visible = [False] + list(v.layer_visible[1:])
    v.redraw()
    without = drawn[-1]
    w.editor_act.setChecked(True)
    assert v.editing and v.parts_layer() == 0
    top = {d: body for d, (li, body, _s) in v.part_bodies.items() if li == 0}
    assert top and v._part_outline_groups(0)
    assert drawn[-1] > without
    pt = next(iter(top.values())).representative_point()
    assert v.part_at(pt.x, pt.y) in top
    # Board Features' Component outline row off: no outlines (but for the
    # highlighted part), and a part is still picked. Faded, the outlines
    # carry the row's alpha.
    from fyta.viewer.features import BOTH, ON
    fp = w.features_panel
    assert fp.row_shown("component_outline")
    row = fp.st["component_outline"][BOTH]
    v.highlight = None
    row["vis"] = None
    fp.changed.emit()
    assert v._part_outline_groups(0) == []
    assert v.part_at(pt.x, pt.y) in top
    row["vis"], row["alpha_step"] = ON, 1
    fp.changed.emit()
    assert all(c[3] < 1.0 for _s, c in v._part_outline_groups(0))
    row["alpha_step"] = 0
    fp.changed.emit()
    # An inner active layer: the top's parts; the bottom layer: its own.
    monkeypatch.setattr(v, "layers", [(k, f"L{k}") for k in range(1, 5)])
    for active, side in ((0, 0), (1, 0), (2, 0), (3, 3)):
        monkeypatch.setattr(v, "layer_index", active)
        assert v.parts_layer() == side
    monkeypatch.undo()
    w.editor_act.setChecked(False)
    assert not v.editing and v.parts_layer() == v.layer_index == 0
    w._push_layer_style()
    v.redraw()
    assert p.active == 0
    # Out of editor mode every part is still outlined and hatched, a part
    # with a power or not.
    assert v.part_bodies.keys() >= top.keys()
    assert len(v._part_outline_groups(0)) == 2 * len(
        [d for d in top if v.part_bodies[d][2] not in v.hidden_legend])
    # A click on a part highlights it where it is (no zoom) and opens the
    # editor's panel read only: its values as labels, no fields to type in.
    from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLineEdit
    ed, panel = w.editor, w.editor.panel
    zoomed: list = []
    monkeypatch.setattr(v, "zoom_to", lambda *a, **k: zoomed.append(a))
    w._on_board_click(pt.x, pt.y)
    des = v.highlight
    assert des in top and not zoomed
    assert not ed.active and ed.viewing == des
    assert panel.isVisible() and panel.view_host.isVisibleTo(panel)
    assert not panel.form_host.isVisibleTo(panel) and not panel.board_box.isVisibleTo(panel)
    assert "Part Details" in panel.heading.text() and des in panel.v_title.text()
    assert {"Part number", "Power", "θJC", "Body height", "Heatsink"} <= panel.v_values.keys()
    assert not any(panel.v_rows.findChildren(t) for t in (QLineEdit, QComboBox, QDoubleSpinBox))
    # A click off every part clears the highlight and closes the panel.
    bx0, by0, _bx1, _by1 = v.outline.bounds
    assert v.part_at(bx0 - 50.0, by0 - 50.0) is None
    w._on_board_click(bx0 - 50.0, by0 - 50.0)
    assert v.highlight is None and not w.view_toolbar.results.table.selectedItems()
    assert ed.viewing is None and not panel.isVisible()
    # Escape closes it too.
    w._on_board_click(pt.x, pt.y)
    assert ed.viewing == des and panel.isVisible()
    w._on_escape()
    assert ed.viewing is None and not panel.isVisible()
    # Edit (the panel's button, as E or the pencil) enters editor mode with
    # the part kept selected and the panel turned into its editable form.
    w._on_board_click(pt.x, pt.y)
    panel.edit_btn.click()
    assert ed.active and w.editor_act.isChecked() and ed.toggle_btn.isChecked()
    assert v.editing and v.highlight is None and ed.viewing is None
    assert ed.selected == des and v.selected == des
    assert panel.form_host.isVisibleTo(panel) and not panel.view_host.isVisibleTo(panel)
    assert "Part Editor" in panel.heading.text()
    # Leaving editor mode shows the part read only again.
    w.editor_act.setChecked(False)
    assert not ed.active and ed.selected is None
    assert v.highlight == des and ed.viewing == des and panel.view_host.isVisibleTo(panel)
    # Entering editor mode with nothing shown: no part selected, the board's form.
    w._on_escape()
    w.editor_act.setChecked(True)
    assert ed.selected is None and panel.board_box.isVisibleTo(panel)
    w.editor_act.setChecked(False)
    monkeypatch.undo()
    w._flush_layers_save()


def test_find_matches_ranks_and_wildcards():
    """Find's matching: a designator before a part number, a whole match
    before a start before a match inside, then designator order; * and ?
    match the whole of one; commas separate several."""
    from fyta.viewer.find_bar import find_matches
    parts = [("R10", "RC0402-10K"), ("R1", "RC0402-1K"), ("CR1", ""), ("U1", "LM317"),
             ("U2", "R1-REG"), ("R2", "RC0402-1K")]
    assert find_matches("r1", parts) == ["R1", "R10", "U2", "CR1"]
    assert find_matches("RC0402-1K", parts) == ["R1", "R2"]
    assert find_matches("u*", parts) == ["U1", "U2"]
    assert find_matches("r?", parts) == ["R1", "R2"]
    assert find_matches("lm*", parts) == ["U1"]
    assert find_matches("u2, R1*", parts) == ["R1", "R10", "U2"]
    assert find_matches("", parts) == find_matches(" , ", parts) == []
    assert find_matches("zz", parts) == []
    assert find_matches("[", parts) == []           # no pattern syntax but * and ?


def test_find_bar_selects_as_a_click(window, monkeypatch):
    """Ctrl+F on the Board tab: typing selects nothing; Enter selects the
    match as a click would (highlight and details, or the editor's selection
    after its Unsaved Changes question), on whichever side it is, and zooms
    when Zoom to is ticked (2D only)."""
    from fyta.viewer.prefs import load_find_zoom
    w = window
    v, ed, bar = w.view, w.editor, w.find_bar
    w.tabs.setCurrentWidget(w.parts_tab)
    assert not w.find_act.isEnabled()                # the Board tab's
    w.tabs.setCurrentWidget(w.board_page)
    assert w.find_act.isEnabled() and not bar.isVisible()
    w._on_escape()
    assert not ed.active and v.highlight is None and not w.view3d_act.isChecked()
    top = [d for d, (li, _b, _s) in v.part_bodies.items() if li == 0]
    a, b = top[:2]
    zoomed: list = []
    monkeypatch.setattr(v, "zoom_to", lambda *args, **kw: zoomed.append(args))

    w.find_act.trigger()
    assert bar.isVisible() and bar.zoom_box.isChecked() and bar.zoom_box.isEnabled()
    bar.edit.setText(a.lower())
    assert "match" in bar.count.text() and v.highlight is None and not zoomed
    assert bar.step()
    assert v.highlight == a and ed.viewing == a and len(zoomed) == 1
    assert bar.count.text().startswith(f"{a}   1 of ")
    # Zoom to off (remembered): selected where it is.
    bar.zoom_box.setChecked(False)
    assert not load_find_zoom()
    bar.edit.setText(b)
    assert bar.step() and v.highlight == b and ed.viewing == b and len(zoomed) == 1
    bar.zoom_box.setChecked(True)
    assert load_find_zoom()
    # Greyed in 3D, where a hit selects without framing.
    w.view3d_act.setChecked(True)
    assert not bar.zoom_box.isEnabled()
    bar.edit.setText(a)
    assert bar.step() and v.highlight == a and len(zoomed) == 1
    w.view3d_act.setChecked(False)
    assert bar.zoom_box.isEnabled()
    # Nothing found: said in the bar, and nothing changes.
    bar.edit.setText("no-such-part")
    assert bar.count.text() == "No matches" and not bar.next_btn.isEnabled()
    assert not bar.step() and v.highlight == a
    # By part number.
    pb = next(p for p in w.parts if p.designator == b)
    monkeypatch.setattr(pb, "part_number", "FIND-ME-77")
    bar.edit.setText("find-me*")
    assert bar.matches() == [b] and bar.count.text() == "1 match"
    assert bar.step() and v.highlight == b and bar.count.text() == f"{b}   1 of 1"
    # Every part in turn, round and round; one on the other side brings its
    # layer up.
    bar.edit.setText("*")
    every = bar.matches()
    assert sorted(every) == sorted(v.part_bodies) and len(every) >= 2
    w._find_step(+1)
    w._find_step(+1)
    assert v.highlight == every[1] and bar.current == every[1]
    assert bar.count.text() == f"{every[1]}   2 of {len(every)}"
    w._find_step(-1)
    w._find_step(-1)
    assert v.highlight == every[-1]
    for _ in every:                                  # all the way round
        w._find_step(+1)
    assert v.highlight == every[-1]
    last = len(v.layers) - 1
    assert last > 0 and v.layer_index == 0
    on_top = v.part_bodies[b]
    v.part_bodies[b] = (last, *on_top[1:])           # as if b were on the bottom
    bar.edit.setText(b)
    assert bar.step() and v.highlight == b and v.layer_index == last
    v.part_bodies[b] = on_top
    w._set_layer(0)
    # Esc closes the bar and keeps the part; again clears it.
    kept = v.highlight
    w._on_escape()
    assert not bar.isVisible() and v.highlight == kept
    w._on_escape()
    assert v.highlight is None and ed.viewing is None
    w._find_step(+1)                                 # F3 with the bar closed opens it
    assert bar.isVisible()

    # Editor mode: the hit is the selection, and leaving edits asks.
    w.editor_act.setChecked(True)
    bar.edit.setText(a)
    assert bar.step() and ed.selected == a and v.selected == a and not ed.multi
    ed.panel.power.setText("2.5")
    asked = _answer_unsaved(monkeypatch, "Cancel")
    bar.edit.setText(b)
    assert not asked                                 # typing selects nothing
    assert not bar.step()
    assert len(asked) == 1 and ed.selected == a and ed.panel.power.text() == "2.5"
    assert bar.current is None
    bar.edit.setText(a)                              # the same part: no question
    assert bar.step() and len(asked) == 1 and ed.panel.power.text() == "2.5"
    _answer_unsaved(monkeypatch, "Discard")
    bar.edit.setText(b)
    assert bar.step() and ed.selected == b
    ed.set_multi([a, b])                             # a hit replaces a multi-selection
    bar.edit.setText(a)
    assert bar.step() and ed.selected == a and not ed.multi
    on_top = v.part_bodies[b]
    v.part_bodies[b] = (last, *on_top[1:])           # the other side: its layer comes up
    assert v.parts_layer() == 0
    assert w.find_part(b, zoom=False) and ed.selected == b and v.parts_layer() == last
    v.part_bodies[b] = on_top
    w._set_layer(0)
    assert not w.find_part("no-such-part") and ed.selected == b
    ed.select(None)
    w.editor_act.setChecked(False)
    w._on_escape()
    assert not bar.isVisible()
    w._on_escape()
    monkeypatch.undo()
    w._flush_layers_save()


def test_click_active_layer_again_clears_it(window):
    """Clicking the active layer's row again leaves no active layer (as in
    FYPA): the view follows the topmost shown layer, and the panel's state
    keeps the choice. Hiding the active layer clears it too. The view's
    nearest shown layer to a hidden one is the closest shown in the stack."""
    w = window
    v, p = w.view, w.layers_panel
    n = len(p.names)
    assert n >= 2 and p.active == 0 == v.active_layer
    p._on_item_clicked(p.items[1])
    assert p.active == 1 == v.active_layer == v.layer_index
    p._on_item_clicked(p.items[1])
    assert p.active is None and v.active_layer is None
    assert v.layer_index == 0 and p.state()["active"] is None
    # With the top hidden the view follows the next shown layer.
    p.eyes[0].setVisibleState(False)
    assert v.layer_index == 1
    p.set_state(p.state())
    assert p.active is None
    p.eyes[0].setVisibleState(True)
    assert v.layer_index == 0
    # Hiding the active layer leaves none active; the view follows the
    # topmost shown layer.
    p._on_item_clicked(p.items[n - 1])
    assert p.active == n - 1 == v.active_layer
    for k in range(n):
        p.eyes[k].setVisibleState(k == 0)
    assert p.active is None and v.active_layer is None and v.layer_index == 0
    assert p.state()["active"] is None
    assert v.nearest_shown_layer(n - 1) == 0
    p.eyes[n - 1].setVisibleState(True)
    assert v.nearest_shown_layer(n - 1) == n - 1
    for k in range(n):
        p.eyes[k].setVisibleState(True)
    p._on_item_clicked(p.items[0])
    assert p.active == 0 == v.active_layer
    w._flush_layers_save()


def test_click_hidden_layer_shows_it(window):
    """Clicking a hidden layer's row selects it and turns its eye on; hiding
    the active layer (its eye, Shift+click on another, the All layers eye)
    leaves none active, so an active layer is never hidden."""
    w = window
    v, p = w.view, w.layers_panel
    assert p.active == 0
    p.eyes[1].setVisibleState(False)
    assert v.layer_visible[1] is False and p.active == 0
    p._on_item_clicked(p.items[1])
    assert p.active == 1 == v.active_layer
    assert p.eyes[1].isVisibleState() and v.layer_visible[1] is True
    p.eyes[1].setVisibleState(False)                     # hiding it clears it
    assert p.active is None and v.active_layer is None and v.layer_index == 0
    p._on_item_clicked(p.items[1])
    assert p.active == 1 and p.eyes[1].isVisibleState()
    p._isolate(0)                                        # only the top: clears it
    assert p.active is None and p.visible()[1] is False
    p._on_item_clicked(p.items[1])
    p._on_all_eye(False)                                 # every layer off
    assert p.active is None
    p._on_all_eye(True)
    # The window's pick shows a hidden layer it makes active.
    p.eyes[1].setVisibleState(False)
    w._set_layer(1)
    assert p.active == 1 and p.eyes[1].isVisibleState() and v.layer_visible[1] is True
    # A saved state with a hidden active layer loads with none active.
    p.set_state({"hidden": [p.names[1]], "active": p.names[1]})
    assert p.active is None
    p.set_state({"hidden": [], "active": p.names[0]})
    w._on_layers_changed()
    w._on_layer(0)
    assert p.active == 0 == v.active_layer
    w._flush_layers_save()


def test_import_pick_and_place(window, tmp_path):
    w = window
    x, y = _top_copper_point(w.board)
    pos = tmp_path / "board-top.pos"
    pos.write_text("Ref,Val,Package,PosX,PosY,Rot,Side\n"
                   f'"U1","X","SOIC-8",{x:.3f},{y:.3f},0,top\n'
                   f'"PX9","LDO","SOT-23-5",{x:.3f},{y:.3f},90,top\n', encoding="utf-8")
    bom = tmp_path / "bom.csv"
    bom.write_text("Designator,Manufacturer Part Number,Value\nPX9,TLV70033DDCR,3.3V\n",
                   encoding="utf-8")
    res = w.import_placement(pos, bom)
    assert res is not None and res.in_design == ["U1"] and len(res.parts) == 1
    p = res.parts[0]
    assert p.designator == "PX9" and p.mpn == "TLV70033DDCR" and res.frame == "as written"
    assert (p.w_mm, p.h_mm) == pytest.approx((2.9, 1.6))     # the SOT-23-5 package
    assert any(c.designator == "PX9" for c in w.board.components)
    comp = w.board.component("PX9")
    assert comp.parameters.get("Manufacturer Part Number") == "TLV70033DDCR"
    w.project.placed_parts = []
    w._on_editor_edited()


def test_heatsink_and_air_conditions(window):
    """The heatsink dialog, a sink on a part run and drawn, and the
    Conditions tab's airflow and chassis contacts saved and read back."""
    from PySide6.QtCore import Qt

    from fyta import heatsinks as hsm
    from fyta.heatsinks import Heatsink
    from fyta.viewer.heatsink_dialog import HeatsinkDialog
    w = window
    saved = dict(w.project.thermal_settings)
    dlg = HeatsinkDialog("U1", None)
    # Nothing chosen yet: nothing to confirm, nothing to edit.
    assert not dlg.ok_btn.isEnabled() and not dlg.edit_btn.isEnabled()
    assert "No heatsink chosen" in dlg.summary.text()
    dlg.use_generated(Heatsink(kind=hsm.KIND_PLATE, fin_count=6), "P6")
    assert dlg.heatsink().kind == hsm.KIND_PLATE and not dlg.heatsink().problems()
    assert dlg.ok_btn.isEnabled() and dlg.label.text() == "P6"
    assert "θSA" in dlg.preview.text() and "computed" in dlg.summary.text()
    assert dlg.ducted.isEnabled() and "fins along the part's X" in dlg.turn_hint.text()
    dlg.rotation.setValue(90.0)
    assert "along the part's Y" in dlg.turn_hint.text()
    dlg.close()

    w.project.parts.setdefault("U1", {})["power_w"] = 0.75
    w.project.parts["U1"]["heatsink"] = Heatsink(theta_sa=8.0, length_mm=10, width_mm=10,
                                                 height_mm=8).to_dict()
    w._on_parts_changed()
    r = _row(w.parts_tab.table, "U1")
    assert "rated θSA 8" in w.parts_tab.table.item(r, w.parts_tab.C_HS).text()
    assert w.view.heatsink_parts == {"U1": ()}
    # Before a run, the sink is drawn already: its outline, its marker at
    # its placed centre and (3D) its fins.
    from fyta.viewer.board_view import LEGEND_HEATSINK
    w.analysis, w._shown = None, None          # as on opening a project not yet run
    w.view.set_analysis(None)
    w._update_part_bodies()
    pre = w.view.preview_sinks["U1"]
    assert w.view.sink_places() == {"U1": pre}
    keyed = {k: (d, p) for k, d, p in w.view.role_markers()}
    assert tuple(keyed[LEGEND_HEATSINK][1][0]) == pytest.approx((pre.cx, pre.cy))
    w.view.three_d = True
    assert ("sink", "U1") in w.view.drawn_solids()
    pos, owner = w.view.body_triangles(1.0)
    assert len(pos) and owner.max() == len(w.view.drawn_solids()) - 1
    w.view.three_d = False

    c = w.conditions_tab
    c.h_mode.setCurrentIndex(c.h_mode.findData("forced"))
    c.flow_angle.setValue(90.0)
    c.air_heating.setChecked(True)
    c._add_contact()
    c.contacts.item(0, 3).setText("0 0 5 5")
    s = w.project.thermal_settings
    assert s["h_mode"] == "forced" and s["flow_angle_deg"] == 90.0 and s["air_heating"]
    assert s["contacts"][0]["rect"] == [0.0, 0.0, 5.0, 5.0]
    c.fill()
    assert c.contacts.rowCount() == 1 and c.flow_angle.value() == 90.0

    w.run()
    assert w.wait_solved(120000)
    a = w.analysis
    assert a is not None and len(a.sink_rows) == 1
    assert a.part_rows[0].t_sink_c is not None
    t = w.temps_tab.parts
    assert t.item(0, 6).text() != ""                    # T sink
    assert abs(a.result.balance_error_w) < 1e-3
    w.view.three_d = True
    assert ("sink", "U1") in w.view.drawn_solids()
    pos, owner = w.view.body_triangles(1.0)
    assert len(pos) and owner.max() == len(w.view.drawn_solids()) - 1
    # Switching the Heatsink row off in the key hides its fins too.
    w.view.show_bodies = True
    n_on = sum(len(p) for p in w.view._body_fills(1.0)[0])
    w.view._on_legend_row(LEGEND_HEATSINK)
    n_off = sum(len(p) for p in w.view._body_fills(1.0)[0])
    w.view._on_legend_row(LEGEND_HEATSINK)
    assert n_off < n_on
    w.view.three_d = False
    # The heatsink's marker at its placed centre, and its heat on hover.
    keyed = {k: (d, p) for k, d, p in w.view.role_markers()}
    sp = a.info.sink_places["U1"]
    assert keyed[LEGEND_HEATSINK][0] == ["U1"]
    assert tuple(keyed[LEGEND_HEATSINK][1][0]) == pytest.approx((sp.cx, sp.cy))
    # The run put it where the preview did.
    assert (sp.cx, sp.cy, sp.angle_deg) == pytest.approx((pre.cx, pre.cy, pre.angle_deg))
    assert LEGEND_HEATSINK in [r.key for r in w.view.legend_rows()]
    u1 = w.view.part_bodies["U1"][1].centroid
    assert any(s.startswith("to heatsink ") for s in w.view.heat_at(u1.x, u1.y, "U1"))
    # Hovering also reads the lumped temperatures, after the board's: U1's
    # junction and case, and its heatsink's.
    from fyta import display_units as du
    from fyta.viewer.board_view import MODE_HEAT_FLOW, MODE_TEMPERATURE
    v = w.view
    assert v.mode == MODE_TEMPERATURE
    pr, sr = a.result.parts["U1"], a.result.sinks["U1"]
    t_sink = f"{sr.t_c:.4g} °C"
    # (U1 has a junction model when test_package_gives_junction ran first.)
    own = ([f"junction {pr.t_junction_c:.4g} °C", f"case {pr.t_case_c:.4g} °C"]
           if pr.t_case_c is not None else [])
    assert v.temps_at(u1.x, u1.y, "U1") == [*own, f"heatsink {t_sink}"]
    assert v.part_at(u1.x, u1.y) == "U1"
    v._on_hover(u1.x, u1.y, True)
    text = v.readout.text()
    at = [text.index(s) for s in ("Board temperature ", "part U1", *own,
                                  f"heatsink {t_sink}", "dissipates ")]
    assert at == sorted(at)
    # Off the part, anywhere inside the sink's outline: the sink's, named by
    # its part; not outside the outline, nor with the Heatsink row hidden.
    assert v.temps_at(u1.x, u1.y, None) == [f"heatsink on U1 {t_sink}"]
    _sx0, _sy0, sx1, sy1 = sp.outline.bounds
    assert v.temps_at(sx1 + 1.0, sy1 + 1.0, None) == []
    v.hidden_legend.add(LEGEND_HEATSINK)
    assert v.temps_at(u1.x, u1.y, None) == []
    assert v.temps_at(u1.x, u1.y, "U1")[-1] == f"heatsink {t_sink}"   # the part's own
    v.hidden_legend.discard(LEGEND_HEATSINK)
    # In the chosen temperature unit, and only in the temperature views.
    with du.using(temperature=du.FAHRENHEIT):
        assert v.temps_at(u1.x, u1.y, None) == [
            f"heatsink on U1 {sr.t_c * 1.8 + 32.0:.4g} °F"]
    v.mode = MODE_HEAT_FLOW
    assert v.temps_at(u1.x, u1.y, "U1") == []
    v.mode = MODE_TEMPERATURE

    # 3D: the hover reads the body or heatsink the cursor is on, seen at the
    # tilted default, not the board point behind it.
    import numpy as np
    w.view3d_act.setChecked(True)
    gl = v.viewer
    v.show_bodies = True
    v.redraw()
    assert v.three_d and not v.relief_active()
    idx = v._pick_solids
    assert idx is not None and ("sink", "U1") in idx["solids"]

    def top_of(solid):
        """The middle of the highest triangle of *solid* (nothing above it)."""
        j = v._pick_solids["solids"].index(solid)
        tris = v._pick_solids["tris"][v._pick_solids["start"][j]:v._pick_solids["end"][j]]
        return tris[int(np.argmax(tris[:, :, 2].min(axis=1)))].mean(axis=0)

    def hover_at(p):
        gl.set_last_hover_pixel(*gl.world_to_screen(float(p[0]), float(p[1]), float(p[2])))
        v._on_hover(0.0, 0.0, True)
        return v.readout.text()

    top = top_of(("sink", "U1"))
    text = hover_at(top)
    assert v._hit_solid == ("sink", "U1") and v._last_pick == pytest.approx(
        (top[0], top[1]), abs=1e-3)
    assert f"heatsink on U1 {t_sink}" in text and "part U1" not in text
    assert "Board temperature " in text
    # The copper under the sink is hidden by it: no net is read there.
    assert "·   net " not in text
    # The board point the plane pick would have read lies elsewhere: parallax.
    px, py = gl.last_hover_pixel()
    assert np.hypot(*(np.subtract(gl.screen_to_world_at_z(px, py, 0.0), top[:2]))) > 0.5
    # Another part's body reads that part.
    for kind, des in idx["solids"]:
        if kind == "body" and des != "U1":
            text = hover_at(top_of((kind, des)))
            assert v._hit_solid == (kind, des) and f"part {des}" in text
            break
    # Bare board, far from the sink: no solid.
    corners = np.asarray(v.outline.exterior.coords)[:-1]
    far = corners[int(np.argmax(np.hypot(*(corners - [sp.cx, sp.cy]).T)))]
    far = far + 0.5 * np.sign(np.subtract(v.outline.centroid.coords[0], far))
    hover_at([far[0], far[1], 0.0])
    assert v._hit_solid is None
    # A sink made see-through, or its row hidden, lets the cursor through.
    v.set_solid_style(set(), {"sink:U1": 0.3}, None)
    assert "heatsink on U1" not in hover_at(top) and v._hit_solid != ("sink", "U1")
    v.set_solid_style(set(), {}, None)
    v._on_legend_row(LEGEND_HEATSINK)
    assert "heatsink on U1" not in hover_at(top) and v._hit_solid != ("sink", "U1")
    v._on_legend_row(LEGEND_HEATSINK)
    assert hover_at(top) and v._hit_solid == ("sink", "U1")
    w.view3d_act.setChecked(False)
    assert v._hit_solid is None or not v.three_d

    # The air temperature view and the flow arrows.
    import numpy as np

    from fyta.viewer.board_view import LEGEND_FLOW, MODE_AIR
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_AIR))
    assert w.view.mode == MODE_AIR
    assert w.view.peak_symbol() == "flame"           # the warmest air
    air = w.view.field(MODE_AIR)
    assert np.allclose(air[0], a.result.air_c["top"])
    assert air[0].max() > a.result.ambient_c
    assert w.view.flow_angle() == 90.0
    segs = w.view.flow_arrow_segments()
    assert len(segs) == 18                       # 3 arrows x (shaft + 2 head strokes)
    # Pointing along +y (90 deg): every shaft's tip is above its tail.
    assert all(segs[k + 1][1] > segs[k][1] for k in (0, 6, 12))
    rows = [r.key for r in w.view.legend_rows()]
    assert LEGEND_FLOW in rows
    w.view._on_legend_row(LEGEND_FLOW)
    assert len(w.view.flow_arrow_segments()) == 0
    w.view._on_legend_row(LEGEND_FLOW)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))

    # Back as it was, for any test after this one.
    del w.project.parts["U1"]["heatsink"]
    w.project.thermal_settings = saved
    w.conditions_tab.fill()
    w._on_parts_changed()
    assert Qt is not None


def test_coefficient_view_contacts_particles_and_box(window):
    """The convection coefficient view, air paths, a contact placed in editor
    mode and drawn, the air animation, the enclosure, and the sink dialog's
    library."""
    import numpy as np

    from fyta import heatsinks as hsm
    from fyta.viewer.board_view import LEGEND_CONTACT, LEGEND_PATHS, MODE_AIR, MODE_HTC
    from fyta.viewer.heatsink_dialog import HeatsinkDialog
    w = window
    saved = dict(w.project.thermal_settings)
    w.project.parts.setdefault("U1", {})["power_w"] = 0.75
    w.project.thermal_settings = {**saved, "mesh_max_area_mm2": 4.0, "h_mode": "forced",
                                  "air_speed_m_s": 1.0, "air_heating": True,
                                  "air_mixing_mm": 1.0, "wakes": True, "enclosure": True,
                                  "box_standoff_mm": 6.0}
    w.conditions_tab.fill()
    assert w.conditions_tab.enclosure.isChecked() and w.conditions_tab.wakes.isChecked()
    assert w.conditions_tab.box_standoff.isEnabled()
    assert w.conditions_tab.settings().box_standoff_mm == pytest.approx(6.0)
    # A contact dragged out in editor mode lands in the settings.
    ed = w.editor
    ed.set_active(True)
    # Esc disarms the chassis-contact tool, as it does Place Part.
    ed.contact_btn.setChecked(True)
    w._on_escape()
    assert not ed.contact_btn.isChecked() and ed.active
    ed.contact_btn.setChecked(True)
    x0, y0, x1, y1 = w.outline.bounds
    ed._on_marquee(x0 + 1, y0 + 1, x0 + 6, y0 + 6, False, False)
    assert not ed.contact_btn.isChecked()
    contacts = w.project.thermal_settings["contacts"]
    assert contacts[-1]["rect"] == [pytest.approx(x0 + 1), pytest.approx(y0 + 1),
                                    pytest.approx(x0 + 6), pytest.approx(y0 + 6)]
    assert w.conditions_tab.contacts.rowCount() == len(contacts)
    ed.set_active(False)
    w._on_parts_changed()
    w.run()
    assert w.wait_solved(120000)
    a = w.analysis
    assert a.box is not None and a.result.ambient_c > a.room_c
    assert abs(a.result.balance_error_w) < 1e-3
    # The coefficient view.
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_HTC))
    h = w.view.field(MODE_HTC)
    assert np.allclose(h[0], a.result.h_nodes["top"]) and h[0].max() > 0
    rows = [r.key for r in w.view.legend_rows()]
    assert LEGEND_CONTACT in rows
    # Each contact's heat, adding up to the routes' totals; read on hover.
    taken = a.result.contacts_w
    assert taken and sum(taken.values()) == pytest.approx(
        a.result.routes_w.get("chassis contacts", 0.0)
        + a.result.routes_w.get("fixed regions", 0.0))
    words = w.view.heat_at(x0 + 3.5, y0 + 3.5, None)
    assert any(s.startswith(f"chassis contact {contacts[-1]['name']} takes ") for s in words)
    # The air view's paths.
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_AIR))
    assert len(w.view.air_path_segments()) > 0
    assert LEGEND_PATHS in [r.key for r in w.view.legend_rows()]
    # Animated air: particles appear after a frame, coloured by the air.
    w.animate_act.setChecked(True)
    w.view._step_particles()
    groups = w.view.particle_groups(0.0)
    assert groups and sum(len(g.xs) for g in groups) > 10
    w.animate_act.setChecked(False)
    assert not w.view._particle_timer.isActive()
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    # The sink dialog's library and interface pickers.
    dlg = HeatsinkDialog("U1", None)
    assert dlg.use_library("MyHeatSinks S819-220-18-100") and not dlg.use_library("no such")
    assert dlg.label.text() == "MyHeatSinks S819-220-18-100" in dlg.summary.text()
    assert "from FYTA's library" in dlg.summary.text() and "rated" in dlg.summary.text()
    # Rated, its plate fins described: computed instead to check one against the other.
    assert dlg.compute_box.isVisibleTo(dlg) and not dlg.ducted.isEnabled()
    dlg.compute_box.setChecked(True)
    assert dlg.heatsink().kind == hsm.KIND_PLATE and dlg.heatsink().theta_sa == 2.98
    assert dlg.ducted.isEnabled() and "computed" in dlg.summary.text()
    dlg.compute_box.setChecked(False)
    hs = dlg.heatsink()
    assert hs.library == "MyHeatSinks S819-220-18-100" and hs.theta_sa == 2.98
    assert hs.curve[0] == [1.0, 0.43] and hs.length_mm == 100
    # The library browser: filters narrow the table, columns sort by value,
    # and what is picked fills the dialog.
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog

    from fyta.settings import ThermalSettings
    from fyta.viewer import heatsink_library as hl
    hl._last.clear()
    moving = ThermalSettings(h_mode="forced", air_speed_m_s=4.0)
    lib = hl.HeatsinkLibraryDialog(moving, dlg, part_size=(100.0, 210.0), part_name="U1")
    assert lib.speed.value() == 4.0
    everything = lib.shown()
    assert set(everything) == set(hsm.library()) and "heatsinks" in lib.count.text()
    lib.search.setText("s819-220")
    assert lib.shown() and all("S819-220" in n for n in lib.shown())
    assert f"of {len(everything)}" in lib.count.text()
    lib.table.sortByColumn(hl.C_STILL, Qt.SortOrder.AscendingOrder)
    still = [hsm.from_library(n).theta_sa for n in lib.shown()]
    assert still == sorted(still) and len(still) == 3
    lib.table.sortByColumn(hl.C_L, Qt.SortOrder.DescendingOrder)
    assert [hsm.from_library(n).length_mm for n in lib.shown()] == [300, 200, 100]
    lib.theta_max.setText("0.1")                     # in moving air (the run is forced)
    assert lib.theta_air.currentData() and lib.shown() == ["MyHeatSinks S819-220-18-300"]
    lib.theta_max.setText("0.0001")
    assert lib.shown() == [] and not lib.use_btn.isEnabled()
    lib.accept()                                     # nothing picked: stays open
    assert lib.picked == "" and lib.result() != QDialog.DialogCode.Accepted
    lib.clear_filters()
    assert lib.shown() and set(lib.shown()) == set(everything)
    # The header's column filters, as the Parts tab's: by value and by range.
    makers = {lib._by_name[n].manufacturer for n in everything} - {"MyHeatSinks"}
    lib.col_filter.set_state(hl.C_MAKER, excluded=makers)
    assert lib.shown() and all(n.startswith("MyHeatSinks ") for n in lib.shown())
    assert f"of {len(everything)}" in lib.count.text()
    lib.col_filter.set_state(hl.C_L, lo=250.0)
    assert lib.shown() == ["MyHeatSinks S819-220-18-300"]
    assert lib.current_name() == "MyHeatSinks S819-220-18-300"
    lib.col_filter.set_state(hl.C_L, hi=1.0)
    assert lib.shown() == [] and not lib.use_btn.isEnabled()
    lib.clear_filters()                              # clears the header's filters too
    assert not lib.col_filter.is_active() and set(lib.shown()) == set(everything)
    lib.near_part()                                  # 0.75 - 1.5 x the part's 210 x 100
    assert lib.ranges["length"][0].si() == pytest.approx(157.5)
    assert lib.ranges["width"][1].si() == pytest.approx(150.0)
    assert "MyHeatSinks S819-220-18-100" in lib.shown()
    assert "MyHeatSinks S811-0880-050" not in lib.shown()
    assert lib.select("MyHeatSinks S819-220-18-100")
    assert lib.sketch.triangle_count() > 2 * 12      # its fins, not a block
    assert "2.98" in lib.details.toPlainText() and "Source" in lib.details.toPlainText()
    lib.accept()
    assert lib.picked == "MyHeatSinks S819-220-18-100"
    # Left as it was for the next opening in the session.
    again = hl.HeatsinkLibraryDialog(None, dlg, current="MyHeatSinks S811-1900-095")
    assert again.current_name() == "MyHeatSinks S811-1900-095"
    assert not again.near_btn.isEnabled()
    again.reject()
    hl._last.clear()
    # The sketch's depth buffer: the nearer surface wins whatever the order.
    import numpy as np
    far = [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]
    img = hl.render(np.array([far, [[-9, -9, -5], [9, -9, -5], [0, 9, -5]]], float), 40, 40)
    assert img.shape == (40, 40, 4) and img[..., 3].any() and not img[0, 0, 3]
    # A library sink whose maker publishes a model: the dialog links to it, says
    # what the library leaves unstated, and fits a chosen model to the sink.
    assert dlg.model_link.text() == "" and not dlg.fit_btn.isEnabled()
    assert dlg.use_library("Wakefield 902-21-1-18-2-B-0")
    assert "902-21-1-18-X-B-0.STEP" in dlg.model_link.text()
    assert "no test condition" in dlg.preview.text()
    assert dlg.heatsink().curve[0] == [1.016, 4.95] and not dlg.fit_model()
    from pathlib import Path
    model = Path(__file__).parent / "data" / "step" / "box_10x6x2.step"
    from dataclasses import replace
    dlg.set_sink(replace(dlg.heatsink(), length_mm=10.0, width_mm=6.0, height_mm=2.0),
                 dlg.library_name)
    dlg.step.setText(str(model))
    dlg._on_step_edited()
    assert dlg.fit_btn.isEnabled() and "10 x 6 x 2" in dlg.fit_note.text()
    fitted = dlg.heatsink()
    assert fitted.step_model == str(model) and len(fitted.step_offset) == 3
    reopened = HeatsinkDialog("U1", fitted)
    assert reopened.heatsink().step_offset == fitted.step_offset
    assert reopened.heatsink().step_rotate == fitted.step_rotate
    reopened.close()
    dlg.step.setText("")
    dlg._on_step_edited()
    assert dlg.heatsink().step_offset == [] and dlg.heatsink().step_model is None
    name = next(iter(hsm.interfaces()))
    dlg._on_tim_library(dlg.tim_lib.findData(name))
    assert dlg.heatsink().tim_r_k_cm2_w == hsm.interfaces()[name]["r_k_cm2_w"]
    dlg.close()

    w.project.thermal_settings = saved
    w.conditions_tab.fill()
    w._on_parts_changed()


def test_outline_that_crosses_itself_by_nanometres():
    """An outline whose last edge crosses its first 10 nm past a corner: the
    repair leaves a sliver touching the board at that corner, on which Triangle
    ended the process. The outline is the board alone, and the picture's
    triangulation covers it."""
    from types import SimpleNamespace as NS

    import numpy as np
    import shapely

    from fyta.thermal.build import _board_pieces, board_outline
    from fyta.viewer.board_view import BoardView

    d = 1e-5
    pts = [(0, 0), (50, 0), (50, 40), (-d, 40), (0, 40 + d)]
    repaired = shapely.make_valid(shapely.Polygon(pts))
    assert len(shapely.get_parts(repaired)) == 2        # the board and the sliver
    board = NS(extract=NS(board_outline=[NS(x=x, y=y) for x, y in pts], regions=[],
                          shape_based_regions=[]))
    outline = board_outline(board)
    assert outline.geom_type == "Polygon"
    assert outline.area == pytest.approx(2000.0)
    # The picture's triangulation takes the repaired outline as it was, too.
    for geom in (outline, repaired):
        xy, tris = BoardView._outline_mesh(geom)
        p = xy[tris]
        area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])).sum()
        assert area == pytest.approx(2000.0, rel=1e-6)
    # Real pieces are kept; lines and points a repair can leave are not board.
    two = shapely.MultiPolygon([shapely.box(0, 0, 10, 10), shapely.box(20, 0, 30, 10)])
    assert _board_pieces(two).geom_type == "MultiPolygon"
    mixed = shapely.GeometryCollection([two, shapely.LineString([(0, 0), (5, 5)])])
    assert _board_pieces(mixed).area == pytest.approx(200.0)
    assert _board_pieces(shapely.LineString([(0, 0), (5, 5)])).is_empty


# --- Import Part Data ------------------------------------------------------------------

def _clean_parts(w, parts=None) -> None:
    """A known start for an import: these part setups only, metric units."""
    from fyta import display_units as du
    du.set_units(du.METRIC, du.CELSIUS)
    w.project.parts = dict(parts or {})
    w._on_parts_changed()


def test_import_part_data_from_a_file(window, tmp_path):
    """File > Import Part Data: the Columns step finds the heading row and
    what it knows, a column is pointed at a value by hand, the review shows
    new / changed / unreadable and rows not in the design, an edit carries
    the pencil, and Apply writes the parts and remembers the heading."""
    from fyta.importers import part_data as pd
    from fyta.viewer.part_import_dialog import _EDITED_ROLE
    from fyta.viewer.prefs import load_import_headings
    w = window
    _clean_parts(w, {"U2": {"power_w": 0.3}})
    f = tmp_path / "power.csv"
    f.write_text("Power budget,,,\n\nRefDes,Heat (mW),Theta JC,Tj max\n"
                 "U1,500,8,125\nU2,400,,hot\nU7,10,,\n", encoding="utf-8")
    assert w.part_data_act.isEnabled()
    dlg = w.open_part_import(f)
    assert dlg is not None and dlg.pages.currentIndex() == 0
    assert dlg.cmap.header_row == 2 and dlg.header_row.value() == 3
    assert dlg.layout_combo.currentData() == pd.LAYOUT_PART
    assert [c.param for c in dlg.cmap.columns] == [pd.DESIGNATOR, None, "theta_jc",
                                                   "tj_max_c"]
    assert dlg.rails_box.isHidden() and dlg.sheet.isHidden()
    dlg.set_column(1, pd.POWER_W)                    # "Heat" is not a heading FYTA knows
    assert dlg.columns.cellWidget(1, dlg.M_UNIT).currentText() == "mW"
    assert dlg.next_btn.isEnabled()
    # Two columns for one value stop the read, and say so.
    dlg.set_column(2, pd.POWER_W)
    assert not dlg.next_btn.isEnabled() and "2 columns" in dlg.problems.text()
    assert not dlg.show_review() and dlg.pages.currentIndex() == 0
    dlg.set_column(2, "theta_jc")
    assert dlg.show_review() and dlg.pages.currentIndex() == 1

    by = {p.designator: p for p in dlg.plan.parts}
    assert by["U1"].fields[pd.POWER_W].status == pd.NEW
    assert by["U2"].fields[pd.POWER_W].status == pd.CHANGED
    assert by["U2"].fields["tj_max_c"].status == pd.ERROR
    assert "U7 (row 6)" in dlg.unmatched.text()
    assert "1 not readable" in dlg.summary() and "2 of 2 parts ticked" in dlg.summary()
    tops = {pp.designator: top for top, pp in dlg._tops}
    col = dlg._col
    assert tops["U1"].text(col[pd.POWER_W]) == "0.5"
    assert tops["U2"].text(col[pd.POWER_W]) == "0.3 → 0.4"
    assert tops["U2"].text(col["tj_max_c"]) == "hot"
    assert dlg.tree.isColumnHidden(col[pd.PKG]) and dlg.tree.isColumnHidden(col["voltage"])
    assert not dlg.tree.isColumnHidden(col["theta_jc"])
    # Edit the value that did not read: the pencil, and it is imported.
    assert tops["U2"].icon(col["tj_max_c"]).isNull()
    dlg.edit_cell("U2", "tj_max_c", "110")
    assert not tops["U2"].icon(col["tj_max_c"]).isNull()
    assert tops["U2"].data(col["tj_max_c"], _EDITED_ROLE) is True
    assert tops["U2"].font(col["tj_max_c"]).bold()
    assert tops["U2"].icon(col[pd.POWER_W]).isNull()
    assert "not readable" not in dlg.summary()
    # Back to the columns and forward again keeps the edit.
    dlg.pages.setCurrentIndex(0)
    assert dlg.show_review()
    assert {p.designator: p for p in dlg.plan.parts}["U2"].fields["tj_max_c"].new == 110.0
    dlg.apply()
    assert dlg.applied == 2 and not dlg.isVisible()
    assert w.project.parts == {"U1": {"power_w": 0.5, "theta_jc": 8.0, "tj_max_c": 125.0},
                               "U2": {"power_w": 0.4, "tj_max_c": 110.0}}
    t = w.parts_tab.table
    assert t.item(_row(t, "U1"), w.parts_tab.C_P).text() == "0.5"
    assert next(p for p in w.parts if p.designator == "U2").tj_max_c == 110.0
    # The heading pointed at Power is one of its names now, here and in Settings.
    assert "Heat" in load_import_headings()[pd.POWER_W]
    assert "Heat" in w.import_headings_editor.editors[pd.POWER_W].items()
    dlg = w.open_part_import(f)
    assert dlg.cmap.columns[1].param == pd.POWER_W and dlg.cmap.columns[1].known
    dlg.reject()
    w.import_headings_editor._on_reset_all()
    assert "Heat" not in load_import_headings()[pd.POWER_W]


def test_parts_table_export_reads_back_unchanged(window, tmp_path):
    """The Parts tab's own export, imported: every value is the same as now,
    so nothing is ticked and a library value does not become the user's."""
    from fyta.importers import part_data as pd
    w = window
    _clean_parts(w, {"U1": {"power_w": 1.23456, "package": "SOIC-8", "theta_jb": 31.4159},
                     "U2": {"excluded": True}})
    f = tmp_path / "parts.csv"
    assert w.parts_tab.export.write_csv(str(f), full=True) == 2
    dlg = w.open_part_import(f)
    assert pd.map_problems(dlg.cmap) == [] and dlg.cmap.layout == pd.LAYOUT_PART
    held = {c.param for c in dlg.cmap.columns}
    assert {pd.DESIGNATOR, pd.POWER_W, pd.PKG, "theta_jc", "theta_jb", "theta_jc_bot",
            "tj_max_c", pd.EXCLUDED} <= held
    assert dlg.show_review()
    assert {p.designator for p in dlg.plan.parts} == {"U1", "U2"}
    assert not any(p.ticked for p in dlg.plan.parts)
    assert dlg.plan.counts()[pd.NEW] == dlg.plan.counts()[pd.CHANGED] == 0
    assert not dlg.apply_btn.isEnabled()
    dlg.reject()


def test_import_heading_names_belong_to_one_value(window):
    """Settings > Import heading names: a heading another value has is
    refused, naming the value that has it."""
    from fyta.importers import part_data as pd
    from fyta.viewer.prefs import load_import_headings
    ed = window.import_headings_editor
    defaults = pd.clean_headings(pd.default_headings())
    assert load_import_headings() == defaults
    assert not ed.add(pd.RAIL_POWER, "power (W)")           # the Power value's heading
    assert "already a heading of Power" in ed.warning.text()
    assert "power (W)" not in ed.editors[pd.RAIL_POWER].items()
    assert load_import_headings() == defaults
    assert ed.add(pd.POWER_W, "Heat") and not ed.warning.text()
    assert load_import_headings()[pd.POWER_W][-1] == "Heat"
    assert not ed.add("theta_jc", "HEAT")
    ed._on_reset_all()
    assert load_import_headings() == defaults


def test_import_part_data_rails_from_a_workbook(window, tmp_path):
    """A workbook with a column per rail and a total: the rails become
    supply sinks on the design's net, and a total that disagrees is flagged."""
    from openpyxl import Workbook

    from fyta.importers import part_data as pd
    from fyta.parts import FROM_SINKS
    w = window
    _clean_parts(w)
    wb = Workbook()
    ws = wb.active
    ws.title = "Budget"
    ws.append(["Part", "5V (mA)", "Total (W)"])
    ws.append(["U1", 200, 1.0])
    ws.append(["U2", 100, 0.9])
    wb.create_sheet("Notes").append(["ignore"])
    f = tmp_path / "budget.xlsx"
    wb.save(f)
    dlg = w.open_part_import(f)
    assert dlg is not None and not dlg.sheet.isHidden()
    assert [dlg.sheet.itemText(i) for i in range(dlg.sheet.count())] == ["Budget", "Notes"]
    assert dlg.cmap.layout == pd.LAYOUT_COLUMNS
    assert [(c.param, c.rail, c.unit) for c in dlg.cmap.columns] == [
        (pd.DESIGNATOR, "", ""), (pd.AMPS, "5V", "mA"), (pd.POWER_W, "", "W")]
    assert not dlg.rails_box.isHidden() and not dlg.power_from.isHidden()
    rail = dlg.rails["5V"]
    assert (rail.net, rail.in_design, rail.voltage) == ("+5V", True, 5.0)
    assert dlg.rails_table.cellWidget(0, dlg.R_NET).currentText() == "+5V"
    assert dlg.show_review()
    by = {p.designator: p for p in dlg.plan.parts}
    assert [(k.net, k.voltage, k.current) for k in by["U1"].sinks] == [("+5V", 5.0, 0.2)]
    assert by["U1"].notes == [] and any("0.9 W" in n for n in by["U2"].notes)
    tops = {pp.designator: top for top, pp in dlg._tops}
    col = dlg._col
    assert tops["U1"].text(col[pd.POWER_W]) == "1"
    assert tops["U1"].child(0).text(dlg.V_PART) == "+5V"
    assert tops["U1"].child(0).text(col["current"]) == "0.2"
    assert "sum of its rails" in tops["U2"].text(col["note"])
    dlg.edit_cell("U2", "current", "180mA", net="+5V")
    assert not tops["U2"].child(0).icon(col["current"]).isNull()
    assert tops["U2"].text(col[pd.POWER_W]) == "0.9"
    dlg.apply()
    assert dlg.applied == 2
    u1 = next(p for p in w.parts if p.designator == "U1")
    u2 = next(p for p in w.parts if p.designator == "U2")
    assert u1.power_w == pytest.approx(1.0) and u1.power_from == FROM_SINKS
    assert u2.power_w == pytest.approx(0.9)
    assert w.project.parts["U2"]["sinks"] == [
        {"net": "+5V", "voltage_v": 5.0, "current_a": 0.18, "note": "entered"}]
    # The same sheet again: U1 is as the sheet has it and is left unticked;
    # U2's current was edited, so the sheet's would change it back.
    dlg = w.open_part_import(f)
    assert dlg.show_review()
    by = {p.designator: p for p in dlg.plan.parts}
    assert not by["U1"].ticked and by["U1"].sinks[0].status == pd.SAME
    assert by["U2"].ticked and by["U2"].sinks[0].status == pd.CHANGED
    tops = {pp.designator: top for top, pp in dlg._tops}
    assert tops["U2"].child(0).text(col["current"]) == "0.18 → 0.1"
    dlg.reject()
    # The total instead, from a clean start: one figure each and no sinks.
    _clean_parts(w)
    dlg = w.open_part_import(f)
    dlg.power_from.setCurrentIndex(dlg.power_from.findData(pd.POWER_TOTAL))
    dlg._on_power_from(0)
    assert dlg.show_review()
    assert all(not p.sinks for p in dlg.plan.parts)
    assert dlg.tree.isColumnHidden(dlg._col["current"])
    dlg.apply()
    assert w.project.parts == {"U1": {"power_w": 1.0}, "U2": {"power_w": 0.9}}


def test_part_number_column_and_panel(window):
    """The part number: the design's by the Part number heading names, typed
    over in the Parts tab, shown in the board editor's panel; a change to the
    heading names reads the design's again."""
    from fyta.importers import part_data as pd
    from fyta.parts import FROM_USER, set_part_number_keys
    from fyta.viewer.prefs import load_import_headings, save_import_headings
    w = window
    _clean_parts(w)
    tab = w.parts_tab
    t = tab.table
    assert t.horizontalHeaderItem(tab.C_PN).text() == "Part number"
    assert tab.C_PN == tab.C_DES + 1
    u1 = next(c for c in w.board.components if c.designator == "U1")
    u1.parameters["Fyta Test PN"] = "DESIGN-PN-1"
    heads = load_import_headings()
    try:
        save_import_headings({**heads, pd.PART_NUMBER: ["Fyta Test PN"]})
        assert t.item(_row(t, "U1"), tab.C_PN).text() == "DESIGN-PN-1"
        w.editor.select("U1")
        panel = w.editor.panel
        assert panel.pn.text() == "DESIGN-PN-1"                  # the design's, shown
        assert panel.entered_part_number() is None
        assert panel.pn.toolTip().startswith("From the design")
        it = t.item(_row(t, "U1"), tab.C_PN)
        assert not it.font().italic() and it.toolTip().startswith("From the design")
        assert not w.editor.dirty()
        w.editor.apply()                                          # kept as the design's
        assert "part_number" not in (w.project.parts.get("U1") or {})
        w.editor.select(None)
        t.item(_row(t, "U1"), tab.C_PN).setText("MY-PN")         # typed over
        assert w.project.parts["U1"]["part_number"] == "MY-PN"
        p = next(p for p in w.parts if p.designator == "U1")
        assert (p.part_number, p.part_number_from) == ("MY-PN", FROM_USER)
        w.editor.select("U1")
        assert panel.pn.text() == "MY-PN" and panel.entered_part_number() == "MY-PN"
        assert not panel.pn.toolTip().startswith("From the design")
        panel.pn.setText("")                                      # back to the design's
        w.editor.apply()
        assert "part_number" not in (w.project.parts.get("U1") or {})
        assert t.item(_row(t, "U1"), tab.C_PN).text() == "DESIGN-PN-1"
        assert panel.pn.text() == "DESIGN-PN-1"
        w.editor.select(None)
    finally:
        save_import_headings(None)
        set_part_number_keys(None)
        u1.parameters.pop("Fyta Test PN", None)


def test_paste_into_the_parts_table(window, tmp_path):
    """Ctrl+V on the Parts table: one cell as typed; a block without headings
    where the selected cell is; a block with headings, or starting in the
    Part column, by designator. A dropped file opens the import too."""
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    from fyta.importers import part_data as pd
    from fyta.viewer.part_import_dialog import PartImportDialog
    w = window
    _clean_parts(w)
    tab = w.parts_tab
    t = tab.table
    # One cell: as if typed into the selected cell.
    t.setCurrentCell(_row(t, "U1"), tab.C_P)
    assert tab.paste_text("750mW") is None
    assert w.project.parts["U1"]["power_w"] == pytest.approx(0.75)
    # No headings: down the rows shown, from the selected cell.
    names = [t.item(r, tab.C_DES).text() for r in range(t.rowCount())
             if not t.isRowHidden(r)]
    assert len(names) == 2
    t.setCurrentCell(0, tab.C_P)
    dlg = tab.paste_text("0.25\tSOT-223\n0.5\tSOIC-8\n0.9\tSOIC-8\n")
    assert dlg is not None and dlg.pages.currentIndex() == 1        # straight to the review
    assert "1 pasted row(s)" in dlg.read_notes.text()
    assert [p.designator for p in dlg.plan.parts] == names
    assert [p.fields[pd.POWER_W].new for p in dlg.plan.parts] == [0.25, 0.5]
    assert dlg.plan.parts[0].fields[pd.PKG].new == "SOT-223"
    dlg.apply()
    assert w.project.parts[names[0]] == {"power_w": 0.25, "package": "SOT-223"}
    assert w.project.parts[names[1]] == {"power_w": 0.5, "package": "SOIC-8"}
    # Headings: by designator, whatever the order.
    dlg = tab.paste_text("Ref\tTj max\nU2\t110\nU1\t105\n")
    assert dlg is not None and dlg.pages.currentIndex() == 1
    dlg.apply()
    assert w.project.parts["U1"]["tj_max_c"] == 105.0
    assert w.project.parts["U2"]["tj_max_c"] == 110.0
    # Starting in the Part column: the block's own designators.
    t.setCurrentCell(0, tab.C_DES)
    dlg = tab.paste_text("U2\tPN-2\t-\t-\t-\t1.5\nU1\t-\t-\t-\t-\t1.25\n")
    assert dlg is not None
    assert {p.designator: p.fields[pd.POWER_W].new for p in dlg.plan.parts} == {
        "U2": 1.5, "U1": 1.25}
    assert {p.designator: p.fields[pd.PART_NUMBER].new for p in dlg.plan.parts} == {
        "U2": "PN-2", "U1": None}
    dlg.reject()
    assert w.project.parts["U2"]["power_w"] != 1.5                  # cancelled: nothing written
    # Nowhere a value can go.
    t.setCurrentCell(0, tab.C_FP)
    assert tab.paste_text("a\tb\nc\td\n") is None
    # A file dropped on the tab.
    f = tmp_path / "drop.csv"
    f.write_text("Ref,Power\nU1,2\n", encoding="utf-8")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(f))])
    tab.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime,
                             Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    open_now = [d for d in w.findChildren(PartImportDialog) if d.isVisible()]
    assert len(open_now) == 1 and open_now[0].table.name == "drop.csv"
    open_now[0].reject()
    _clean_parts(w)


def test_import_settings_preview_and_live_apply(window, tmp_path):
    """Import Settings: the preview lists only what differs, an unticked row is
    kept, and the window shows the imported settings at once."""
    import json

    from PySide6.QtCore import Qt

    from fyta.viewer import prefs
    from fyta.viewer import settings_file as sf
    from fyta.viewer.settings_file_dialog import ImportSettingsDialog
    w = window
    before = (prefs.load_orthographic_3d(), prefs.load_show_board_origin(),
              prefs.load_ic_designators())
    f = sf.export_settings(tmp_path / "team")
    assert f.suffix == ".json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    doc["settings"]["view"]["orthographic_3d"] = not before[0]
    doc["settings"]["view"]["show_board_origin"] = not before[1]
    doc["settings"]["parts"]["ic_designators"] = ["U?", "Q?"]
    f.write_text(json.dumps(doc), encoding="utf-8")
    dlg = ImportSettingsDialog(sf.read_settings_file(f), w)
    assert dlg.table.rowCount() == 3
    names = [dlg.table.item(r, dlg.C_NAME).text() for r in range(3)]
    keep = names.index("View: board origin")
    dlg.table.item(keep, dlg.C_TICK).setCheckState(Qt.CheckState.Unchecked)
    assert len(dlg.chosen()) == 2
    sf.apply_changes(dlg.chosen())
    w.apply_saved_prefs()
    try:
        assert w.ortho_act.isChecked() is (not before[0])
        assert prefs.load_show_board_origin() is before[1]           # unticked: kept
        assert w.ic_designators_editor.items() == ["U?", "Q?"]
    finally:
        w.ortho_act.setChecked(before[0])
        prefs.save_ic_designators(None)
        w.apply_saved_prefs()


def test_spread_power_from_every_entry(window, tmp_path):
    """The spread power: typed on the Parts tab, shown and edited in the
    board editor's panel, set by an OTHER row of an imported sheet (named
    in Settings), and a scenario condition; all in the project's settings."""
    from fyta.importers import part_data as pd
    from fyta.settings import ThermalSettings
    from fyta.viewer import prefs
    w = window
    _clean_parts(w, {"U1": {"power_w": 1.0}})
    tab = w.parts_tab

    def spread() -> ThermalSettings:
        return ThermalSettings.from_dict(w.project.thermal_settings)

    # The Parts tab: the power, then where it goes; the summary adds it on.
    f = tab.spread
    assert not f.region.isEnabled()                       # nothing to place yet
    f.power.setText("2.5")
    f.power.editingFinished.emit()
    assert spread().spread_power_w == 2.5 and f.region.isEnabled()
    assert "+ 2.5 W spread = 3.5 W" in tab.summary.text()
    assert spread().spread_region == "board" and spread().spread_sides == "by_area"
    f.sides.setCurrentIndex(f.sides.findData("top"))
    assert spread().spread_sides == "top"
    f.power.setText("lots")
    f.power.editingFinished.emit()
    assert spread().spread_power_w == 2.5 and "Not a power" in f.status.text()
    # The board editor: the same values with no part selected, and edits go back.
    w.editor.set_active(True)
    try:
        w.editor.select(None)
        p = w.editor.panel
        assert p.board_box.isVisibleTo(p) and p.board_spread.power.text() == "2.5"
        assert p.board_spread.sides.currentData() == "top"
        p.board_spread.power.setText("750mW")
        p.board_spread.power.editingFinished.emit()
        assert spread().spread_power_w == pytest.approx(0.75)
        assert tab.spread.power.text() == "0.75"            # the Parts tab follows
        p.board_spread.region.setCurrentIndex(p.board_spread.region.findData("unpowered"))
        assert spread().spread_region == "unpowered"
        w.editor.select("U1")
        assert not p.board_box.isVisibleTo(p)
        w.editor.select(None)
    finally:
        w.editor.set_active(False)
    # An imported sheet: OTHER and MISC rows add up into the spread.
    sheet = tmp_path / "budget.csv"
    sheet.write_text("Ref,Power (W)\nU1,1.2\nOther,0.5\nMisc,0.25\n", encoding="utf-8")
    dlg = w.open_part_import(sheet)
    assert dlg.show_review()
    sp = dlg.plan.parts[0]
    # 0.5 + 0.25 is the 0.75 W there is: the same, left unticked.
    assert sp.spread and sp.fields[pd.POWER_W].status == pd.SAME and not sp.ticked
    assert dlg._tops[0][0].text(dlg._col[pd.POWER_W]) == "0.75"
    dlg.edit_cell(pd.SPREAD_PART, pd.POWER_W, "1")         # changed in the review
    assert sp.ticked and dlg._tops[0][0].text(dlg._col[pd.POWER_W]) == "0.75 → 1"
    assert not dlg.unmatched.isVisible()
    dlg.apply()
    assert spread().spread_power_w == 1.0
    assert w.project.parts == {"U1": {"power_w": 1.2}}
    assert tab.spread.power.text() == "1"
    # Settings names the rows; a name taken off is a part again (not in the design).
    assert "OTHER" in [s.upper() for s in w.spread_names_editor.items()]
    prefs.save_spread_names(["PASSIVES"])
    try:
        dlg = w.open_part_import(sheet)
        assert dlg.show_review()
        assert not any(p.spread for p in dlg.plan.parts)
        assert "Other (row 3)" in dlg.unmatched.text()
        dlg.reject()
    finally:
        prefs.save_spread_names(None)
    # The same control edits a scenario without changing the base.
    sc = w.scenarios_tab.new_scenario("Spread")
    tab.spread.power.setText("650mW")
    tab.spread.power.editingFinished.emit()
    assert sc.conditions == {"spread_power_w": 0.65} and spread().spread_power_w == 1
    w.scenarios_tab._delete()
    assert tab.spread.power.text() == "1"
    # Off again: blank is none.
    tab.spread.power.setText("")
    tab.spread.power.editingFinished.emit()
    assert spread().spread_power_w == 0.0 and "spread" not in tab.summary.text()
    w.project.thermal_settings = {k: v for k, v in w.project.thermal_settings.items()
                                  if not k.startswith("spread_")}
    _clean_parts(w)


def test_densify_cuts_segments_evenly():
    """The relief's line cutter: each GL_LINES pair in equal pieces no longer
    than the step, end to end, as the segment it came from."""
    import numpy as np

    from fyta.viewer.board_view import BoardView
    segs = np.array([[0, 0], [1, 0], [2, 2], [2, 2.25], [0, 0], [0.3, 0.4]], np.float32)
    out = BoardView._densify(segs, 0.4)
    assert len(out) == 2 * (3 + 1 + 2)
    lengths = np.hypot(*(out[1::2] - out[0::2]).T)
    assert lengths.max() <= 0.4 + 1e-6
    assert out[0].tolist() == [0, 0] and out[5] == pytest.approx([1, 0])
    assert (out[2:5:2] == out[1:4:2]).all()                 # joined end to end
    assert out[6].tolist() == [2, 2] and out[7] == pytest.approx([2, 2.25])
    assert out[-1] == pytest.approx([0.3, 0.4])


def test_setup_chooser_cards(qapp):
    """Four cards; a Gerber design can't use the schematic route; the CAD
    card opens its how-to page instead of closing; Not now picks nothing."""
    from fyta.viewer.setup_chooser import (
        ROUTE_AUTO,
        ROUTE_BOARD,
        ROUTE_CAD,
        ROUTE_IMPORT,
        ROUTE_MANUAL,
        SetupChooserDialog,
    )
    dlg = SetupChooserDialog(None, tool="KiCad")
    assert set(dlg.card_buttons) == {ROUTE_CAD, ROUTE_BOARD, ROUTE_AUTO, ROUTE_MANUAL}
    assert all(b.isEnabled() for b in dlg.card_buttons.values())
    dlg.card_buttons[ROUTE_CAD].click()
    assert dlg.showing_cad_help() and dlg.route is None
    assert not dlg.dont_show_again()
    dlg._pick(ROUTE_IMPORT)
    assert dlg.route == ROUTE_IMPORT

    gerber = SetupChooserDialog(None, has_schematic=False, on_load=False)
    assert not gerber.card_buttons[ROUTE_CAD].isEnabled()
    assert gerber.card_buttons[ROUTE_BOARD].isEnabled()
    assert gerber._dont_show is None            # only offered on a load


def test_setup_chooser_on_load(window, monkeypatch):
    """A design with no powers offers the chooser after loading; the picked
    route is taken, and "Don't show this again" switches it off."""
    from fyta.viewer import prefs, setup_chooser
    from fyta.viewer import window as window_mod
    from fyta.viewer.setup_chooser import ROUTE_MANUAL, SetupChooserDialog

    shown = []

    def fake_exec(dlg):
        shown.append(dlg)
        if dlg._dont_show is not None:
            dlg._dont_show.setChecked(True)
        dlg._pick(ROUTE_MANUAL)
        return 1
    monkeypatch.setattr(SetupChooserDialog, "exec", fake_exec)
    monkeypatch.setattr(window_mod, "needs_setup", lambda w: True)
    monkeypatch.setattr(setup_chooser, "needs_setup", lambda w: True)
    prefs.save_show_setup_chooser(True)
    window.setup_chooser_check.setChecked(True)
    window.tabs.setCurrentWidget(window.board_page)
    try:
        window._offer_setup_chooser(window.design)
        assert len(shown) == 1 and shown[0].windowTitle() == "Set up part powers"
        assert shown[0].card_buttons["cad"].isEnabled()
        assert window.tabs.currentWidget() is window.parts_tab
        assert not prefs.load_show_setup_chooser()
        assert not window.setup_chooser_check.isChecked()
        # Switched off: no chooser, a status-bar line instead.
        window._offer_setup_chooser(window.design)
        assert len(shown) == 1
        # Design > Set up part powers… opens it either way, without the tick box.
        window.setup_chooser_act.trigger()
        assert len(shown) == 2 and shown[1]._dont_show is None
    finally:
        prefs.save_show_setup_chooser(False)


def test_auto_setup_is_in_the_design_menu(window):
    """Auto Setup sits with the other ways to enter part powers, not under Analysis."""
    from PySide6.QtWidgets import QMenu

    menus = {m.title(): m for m in window.menuBar().findChildren(QMenu)}
    assert menus["&Design"].actions() == [window.setup_chooser_act, window.auto_act]
    assert window.auto_act not in menus["&Analysis"].actions()
    assert not menus["&Analysis"].actions()[-1].isSeparator()


def test_last_solve_reopens(qapp, tmp_path):
    """A run's results come back on opening the design again (not from
    clean), up to date; out of date when the setup changed after the run;
    and not at all from clean."""
    from fyta.viewer.window import FytaWindow
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, tmp_path / f.name)
    design = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name

    def opened(clean: bool):
        w = FytaWindow()
        w.show()
        w.open_design(design, clean=clean)
        assert w.wait_loaded(120000) and w.board is not None
        return w

    def closed(w):
        w.editor._baseline = None
        w.close()

    w = opened(clean=True)
    assert w.analysis is None
    # Before a run the board has no heatmap to raise: no relief button in 3D.
    tb = w.view_toolbar
    w.view3d_act.setChecked(True)
    assert tb.bodies_btn.isVisible() and tb.ortho_btn.isVisible()
    assert not tb.relief_btn.isVisible()
    # Nor the sidebar's Relief list (the layer spacing stays); the View menu's
    # entry is off and Z does nothing, from 3D or from 2D.
    assert not w.relief_row.isVisible() and w.layer_spacing_slider.isVisible()
    assert not w.relief_act.isEnabled()
    w._hotkey_toggle_relief()
    assert w.relief_combo.currentIndex() == 0
    w.view3d_act.setChecked(False)
    w._hotkey_toggle_relief()
    assert not w.view3d_act.isChecked() and w.relief_combo.currentIndex() == 0
    w.view3d_act.setChecked(True)
    t = w.parts_tab.table
    t.item(_row(t, "U1"), w.parts_tab.C_P).setText("750mW")
    w.run()
    assert w.wait_solved(120000)
    assert tb.relief_btn.isVisible() and w.relief_row.isVisible()
    assert w.relief_act.isEnabled()
    w._hotkey_toggle_relief()
    assert w.relief_combo.currentIndex() == 1 and w.view.relief_active()
    w._hotkey_toggle_relief()
    w._hotkey_toggle_relief()
    w.view3d_act.setChecked(False)
    t_max = w.analysis.result.t_max_c
    closed(w)

    # Opened again: the run is back, as it was, and Run is grey.
    w = opened(clean=False)
    assert w.analysis is not None and w.analysis.result.t_max_c == t_max
    assert w.mode_combo.currentData() == "temperature"
    assert all(w._mode_enabled(i) for i in range(w.mode_combo.count()))
    assert not w._stale and w.run_btn.up_to_date
    assert "Restored the run of" in w.run_btn.toolTip()
    assert w.temps_tab.parts.rowCount() == 1
    # A setup change after it, then closed without running.
    t = w.parts_tab.table
    t.item(_row(t, "U1"), w.parts_tab.C_P).setText("1W")
    assert w._stale
    closed(w)

    # Shown, but out of date.
    w = opened(clean=False)
    assert w.analysis is not None and w.analysis.result.t_max_c == t_max
    assert w._stale and not w.run_btn.up_to_date and w.run_act.isEnabled()
    assert "setup has changed" in w.run_btn.toolTip()
    closed(w)

    # From clean: nothing from before.
    w = opened(clean=True)
    assert w.analysis is None
    closed(w)


def test_clean_open_sets_the_setup_aside(qapp, tmp_path):
    """Open Design (Clean) opens with no setup, the one beside the design kept
    as a .bak (as FYPA's clean import); Reload Design keeps the setup."""
    from fyta.viewer.window import FytaWindow
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, tmp_path / f.name)
    design = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name
    beside = design.with_suffix(".fyta")
    bak = beside.with_name(beside.name + ".bak")

    def power(w):
        return w.project.parts.get("U1", {}).get("power_w")

    w = FytaWindow()
    w.show()
    try:
        w.open_design(design)
        assert w.wait_loaded(120000) and w.board is not None
        t = w.parts_tab.table
        t.item(_row(t, "U1"), w.parts_tab.C_P).setText("750mW")
        assert power(w) == pytest.approx(0.75) and beside.is_file()

        # Reload Design reads the design again but keeps the setup.
        w.reload_act.trigger()
        assert w.wait_loaded(120000)
        assert power(w) == pytest.approx(0.75) and not bak.exists()

        # Open Design (Clean): nothing from before, the setup in the backup.
        w.open_design(design, clean=True)
        assert w.wait_loaded(120000)
        assert power(w) is None and bak.is_file()
        assert "set aside as KiCad_InternalTestDesign.fyta.bak" in w.statusBar().currentMessage()

        # Taken off .bak and reloaded, it is back.
        bak.replace(beside)
        w.reload_act.trigger()
        assert w.wait_loaded(120000)
        assert power(w) == pytest.approx(0.75)
    finally:
        w.editor._baseline = None
        w.close()


def test_symmetry_mismatches():
    from fyta.viewer.setup_tabs import symmetry_mismatches
    sm, cu, di = "soldermask", "copper", "dielectric"
    even = [(sm, 0.01, "LPI"), (cu, 0.035, "Cu"), (di, 0.2, "FR-4"), (cu, 0.035, "Cu"),
            (di, 1.0, "FR-4"), (cu, 0.035, "Cu"), (di, 0.2, "FR-4"), (cu, 0.035, "Cu"),
            (sm, 0.01, "LPI")]
    assert symmetry_mismatches(even) == []
    # Within the tolerance is still symmetric; the middle ply has no mirror.
    near = list(even)
    near[6] = (di, 0.2015, "FR-4")
    near[4] = (di, 3.0, "Rogers")
    assert symmetry_mismatches(near) == []
    off = list(even)
    off[6] = (di, 0.25, "370HR")
    off[0] = (cu, 0.01, "Cu")
    assert symmetry_mismatches(off) == [(0, 8, ("kind",)), (2, 6, ("thickness", "material"))]


def test_stackup_tab(window):
    from PySide6.QtCore import Qt

    from fyta.viewer.stackup_view import CHOICE_ROLE, DEFAULT_ROLE, EDITED_ROLE, KIND_ROLE
    w = window
    st = w.stackup_tab
    st.fill()
    t = st.table
    kinds = [t.item(r, st.C_PLY).data(KIND_ROLE) for r in range(t.rowCount())]
    assert "copper" in kinds and "dielectric" in kinds
    d = kinds.index("dielectric")
    name = t.item(d, st.C_PLY).text()
    shares = [t.item(r, st.C_SHARE).data(Qt.ItemDataRole.UserRole) for r in range(t.rowCount())]
    assert sum(shares) == pytest.approx(100.0)
    assert st.t_copper.value.text().startswith(str(len(w.board.stackup.copper)))
    # The cross-section follows the table's selection, and a click on it selects.
    st.table_select(d)
    assert st.section._selected == {d}
    st.section.plyClicked.emit(0)
    assert t.currentRow() == 0
    # A material picked from the drop-down is saved; back to the default clears it.
    assert t.item(d, st.C_MAT).data(DEFAULT_ROLE)
    t.item(d, st.C_MAT).setData(CHOICE_ROLE, "Isola 370HR")
    assert w.project.ply_materials[name] == "Isola 370HR"
    assert not t.item(d, st.C_MAT).data(DEFAULT_ROLE)
    t.item(d, st.C_MAT).setData(CHOICE_ROLE, st.DEFAULT)
    assert name not in w.project.ply_materials
    # An edited thickness is badged, and its ↺ puts the design's back.
    t.item(d, st.C_TH).setText("1.2")
    assert w.project.stackup_overrides[name]["thickness_mm"] == pytest.approx(1.2)
    assert t.item(d, st.C_TH).data(EDITED_ROLE)
    assert "1 edited" in st.reset_btn.text()
    st._reset_row(d)
    assert name not in w.project.stackup_overrides
    assert not t.item(d, st.C_TH).data(EDITED_ROLE) and not st.reset_btn.isEnabled()
    # Symmetry: thickening one outer copper flags it and its mirror.
    from fyta.viewer.stackup_view import ASYM_ROLE
    assert "Symmetric" in st.t_symmetry.value.text()
    cu_rows = [r for r, k in enumerate(kinds) if k == "copper"]
    top, bottom = cu_rows[0], cu_rows[-1]
    t.item(top, st.C_TH).setText("0.07")
    assert "1</span>" in st.t_symmetry.value.text()
    assert "thickness" in t.item(bottom, st.C_TH).data(ASYM_ROLE)
    assert "mirror" in t.item(bottom, st.C_TH).toolTip()
    assert st.section._plies[top].asym and st.section._plies[bottom].asym
    st._reset_row(top)
    assert "Symmetric" in st.t_symmetry.value.text()
    # The export keeps the kind and the full source.
    csv = st.export.csv_text(full=True)
    assert f"{name} (dielectric)" in csv and "Azar and Graebner, " in csv


def test_heatsink_generator(qapp, tmp_path, monkeypatch):
    """The generator from the heatsink dialog's Create…: its defaults, the
    preview and readout following the entries, the mouse as on the board's
    3D view, a STEP export, the sink kept in the library under a maker of the
    user's choosing, the dialog filled from it and reopened as made; a rated
    sink entered from its data sheet; the user's own edited and deleted in
    the browser, FYTA's not."""
    import math

    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from fyta import heatsink_shape as hshape
    from fyta import heatsinks as hsm
    from fyta.geometry.step_model import read_step
    from fyta.viewer import heatsink_generator as hg
    from fyta.viewer.heatsink_dialog import HeatsinkDialog
    from fyta.viewer.heatsink_library import HeatsinkLibraryDialog
    from fyta.viewer.heatsink_rated import RatedHeatsinkDialog
    monkeypatch.setenv(hsm.USER_LIBRARY_ENV, str(tmp_path / "mine.json"))
    dlg = HeatsinkDialog("U1", None, part_size=(27.0, 25.0))
    assert dlg.create_btn.text() == "Create…"
    gen = hg.HeatsinkGeneratorDialog(dlg.heatsink(), dlg.settings, dlg, fresh=True,
                                     part_size=(27.0, 25.0), part_name="U1")
    # A new sink starts small: 30 x 30 x 30 mm on a 5 mm base, 5 fins.
    d = gen.design()
    assert (d.kind, d.length, d.width, d.height, d.base, d.fin_count) == (
        hsm.KIND_PLATE, 30.0, 30.0, 30.0, 5.0, 5)
    assert gen.view.triangle_count() == 12 * (1 + 5)
    assert "5</b> fins" in gen.readout.text() and "θSA" in gen.readout.text()
    gen.match_part()
    gen.refresh()
    assert (gen.length_box.value(), gen.width_box.value()) == (27.0, 25.0)
    # Set by thickness and gap: the count follows and is shown, not typed.
    gen.fin_mode.setCurrentIndex(gen.fin_mode.findData(hg.FINS_THICK_GAP))
    gen.fin_gap.setValue(2.0)
    gen.refresh()
    assert not gen.fin_count.isEnabled()
    t = gen.fin_t.value()
    assert gen.fin_count.value() == math.floor((25 + 2.0) / (t + 2.0))
    # Elliptical pins, long axis along Y.
    gen.style_box.setCurrentIndex(gen.style_box.findData(hsm.KIND_ELLIPTIC))
    gen.along.setCurrentIndex(gen.along.findData(hg.ALONG_WIDTH))
    gen.pins_x.setValue(6)
    gen.pins_y.setValue(5)
    gen.pin_long.setValue(3.0)
    gen.pin_short.setValue(1.5)
    gen.refresh()
    assert gen.pin_long.isVisibleTo(gen) and not gen.fin_count.isVisibleTo(gen)
    assert gen.along_label.text() == "Long axis along"
    assert gen.view.triangle_count() == 12 + 30 * 24 * 3
    assert "6 x 5</b> = 30 pins" in gen.readout.text()
    assert "Approximation" in gen.readout.text() and gen.use_btn.isEnabled()
    gen.pin_mode.setCurrentIndex(gen.pin_mode.findData(hg.PINS_GAP))
    gen.pin_gap.setValue(2.0)
    gen.refresh()
    assert not gen.pins_x.isEnabled()
    assert (gen.pins_x.value(), gen.pins_y.value()) == (math.floor(27 / 3.5), 25 // 5)
    # Something impossible: said, and nothing to use or export.
    gen.base_box.setValue(40.0)
    gen.refresh()
    assert "Not complete" in gen.readout.text() and not gen.use_btn.isEnabled()
    gen.base_box.setValue(5.0)
    gen.refresh()
    # The preview draws (OpenGL, or the sketch without it), and the mouse
    # works as on the board's 3D view.
    gen.show()
    qapp.processEvents()
    v = gen.view
    assert not v.grab().isNull()

    def drag(button, dx, dy, shift=False):
        mods = (Qt.KeyboardModifier.ShiftModifier if shift
                else Qt.KeyboardModifier.NoModifier)
        p0 = QPointF(120.0, 120.0)
        p1 = p0 + QPointF(dx, dy)
        for kind, pos, b, held in (
                (QEvent.Type.MouseButtonPress, p0, button, button),
                (QEvent.Type.MouseMove, p1, Qt.MouseButton.NoButton, button),
                (QEvent.Type.MouseButtonRelease, p1, button, Qt.MouseButton.NoButton)):
            QApplication.sendEvent(v, QMouseEvent(kind, pos, v.mapToGlobal(pos), b, held, mods))

    yaw, pitch, target, dist = v.yaw, v.pitch, v.target.copy(), v.distance
    drag(Qt.MouseButton.LeftButton, 40, 20)                 # nothing, as on the board
    assert (v.yaw, v.pitch, v.distance) == (yaw, pitch, dist)
    drag(Qt.MouseButton.RightButton, 40, 20, shift=True)    # turns
    assert v.yaw == pytest.approx((yaw - 40 / hg.ROTATE_PX_PER_DEG) % 360)
    assert v.pitch == pytest.approx(pitch + 20 / hg.ROTATE_PX_PER_DEG)
    assert v.target == pytest.approx(target)
    drag(Qt.MouseButton.RightButton, 40, 20)                # moves
    assert v.target != pytest.approx(target) and v.distance == dist
    drag(Qt.MouseButton.MiddleButton, 0, -hg.MIDDLE_ZOOM_PX)    # up: zooms in
    assert v.distance == pytest.approx(dist / 2)
    v.set_view("Top")
    assert v.pitch == hg.VIEWS["Top"][1]
    # STEP, as the preview shows it: X along the Length.
    step = tmp_path / "gen.step"
    gen.export_step(step)
    lo, hi = read_step(step).bounds
    assert hi - lo == pytest.approx([27.0, 25.0, 30.0], abs=1e-6)
    # Kept in the library under the maker it came from, with where it was found.
    assert gen.maker.currentText() == hsm.CUSTOM_MAKER and gen.maker.isVisibleTo(gen)
    gen.keep.setChecked(False)
    assert not gen.maker.isVisibleTo(gen) and not gen.link.isVisibleTo(gen)
    gen.keep.setChecked(True)
    assert gen.maker.findText("MyHeatSinks") >= 0          # the library's makers offered
    gen.maker.setCurrentText("Acme Thermal")
    gen.link.setText("https://example.com/acme-u1")
    gen.name.setText("U1 elliptic")
    gen.accept()
    name = "Acme Thermal U1 elliptic"
    assert gen.library_name == name and name in hsm.library()
    assert hsm.library_meta(name)["product_url"] == "https://example.com/acme-u1"
    assert "Acme Thermal" in hsm.manufacturers()
    dlg.use_generated(gen.heatsink(), gen.part_number, gen.library_name)
    hs = dlg.heatsink()
    assert hs.kind == hsm.KIND_ELLIPTIC and hs.rotation_deg == 90.0
    assert (hs.length_mm, hs.width_mm, hs.pins_x, hs.pins_y) == (25.0, 27.0, 5, 7)
    assert (hs.pin_diameter_mm, hs.pin_minor_mm) == (3.0, 1.5)
    assert dlg.label.text() == "U1 elliptic" and name in dlg.summary.text()
    assert "from your library" in dlg.summary.text() and "computed" in dlg.summary.text()
    assert "long axis along the part's Y" in dlg.turn_hint.text()
    assert "Approximation" in dlg.preview.text() and not dlg.compute_box.isVisibleTo(dlg)
    # Reopened for Edit…: as it was made, under its maker.
    again = hg.HeatsinkGeneratorDialog(hs, dlg.settings, dlg, name=name, keep=True)
    d = again.design()
    assert (d.kind, d.along, d.length, d.width) == (hsm.KIND_ELLIPTIC, hg.ALONG_WIDTH, 27, 25)
    assert (d.pins_x, d.pins_y) == (7, 5)
    assert again.maker.currentText() == "Acme Thermal" and again.name.text() == "U1 elliptic"
    again.reject()
    # A rated sink from its data sheet, its size and fins read from the maker's model.
    plate = tmp_path / "plate.step"
    hshape.write_step(hshape.shape_of(hsm.Heatsink(
        kind=hsm.KIND_PLATE, length_mm=40, width_mm=30, height_mm=12, base_mm=3,
        fin_count=7, fin_thickness_mm=1.3)), plate)
    rd = RatedHeatsinkDialog(None, dlg, keep=True)
    assert not rd.ok_btn.isEnabled()                        # no rating yet
    rd.maker.setCurrentText("Acme Thermal")
    rd.part_number.setText("AT-40")
    rd.read_step(plate)
    assert rd.fin_count.value() == 7 and rd.length_box.value() == pytest.approx(40)
    rd.theta.setText("6.5")
    rd.set_curve([[1.0, 3.2], [2.0, 2.4]])
    rd.datasheet.setText("https://example.com/at-40.pdf")
    assert rd.ok_btn.isEnabled()
    rd.accept()
    assert rd.library_name == "Acme Thermal AT-40"
    entry = hsm.from_library("Acme Thermal AT-40")
    assert entry.kind == hsm.KIND_RATED and entry.theta_sa == 6.5 and len(entry.curve) == 2
    assert hsm.library_meta("Acme Thermal AT-40")["datasheet"].endswith("at-40.pdf")
    dlg.use_rated(rd.heatsink(), rd.library_name)
    assert "rated" in dlg.summary.text() and dlg.compute_box.isVisibleTo(dlg)
    # The browser: the user's own can be edited and deleted, FYTA's cannot.
    lib = HeatsinkLibraryDialog(None, dlg, current=name)
    assert lib.current_name() == name
    assert lib.edit_btn.isEnabled() and lib.delete_btn.isEnabled()
    assert "made in the heatsink generator" in lib.details.toPlainText()
    assert "computed by FYTA" in lib.details.toPlainText()
    assert lib.maker.findData("Acme Thermal") >= 0
    assert lib.select("MyHeatSinks S819-220-18-100")
    assert not lib.edit_btn.isEnabled() and not lib.delete_btn.isEnabled()
    assert lib.delete_user(name) and not lib.delete_user("MyHeatSinks S819-220-18-100")
    assert name not in lib.shown() and name not in hsm.library()
    assert lib.delete_user("Acme Thermal AT-40")
    assert lib.maker.findData("Acme Thermal") < 0           # gone with its last sink
    lib.reject()
    gen.close()
    dlg.close()



def test_conditions_pages(window):
    """The Conditions tab's pages: the list opens them, each row says how its
    page is set, and the Checklist's links land on a page."""
    from fyta.checklist import Gap
    from fyta.viewer.setup_tabs import PAGE_ROLE, STATUS_ROLE
    w = window
    tab = w.conditions_tab
    saved = dict(w.project.thermal_settings)
    keys = [tab.pages.item(i).data(PAGE_ROLE) for i in range(tab.pages.count())]
    assert keys == ["surroundings", "radiation", "air", "convection", "enclosure",
                    "contacts", "materials", "coins", "mesh"]
    assert tab.stack.count() == len(keys)
    tab.show_page("mesh")
    assert tab.pages.currentRow() == keys.index("mesh")
    assert tab.stack.currentIndex() == tab.pages.currentRow()

    def status(key: str) -> str:
        return tab.pages.item(keys.index(key)).data(STATUS_ROLE)

    w.project.thermal_settings = {**saved, "h_mode": "forced", "enclosure": True,
                                  "radiation": False, "ambient_c": 40.0}
    tab.fill()
    assert status("convection") == "forced" and status("enclosure") == "in a box"
    assert status("radiation") == "off" and status("surroundings").startswith("40")
    assert status("air") == "correlations"
    assert status("coins") == "none"
    assert tab.air_device.isHidden() and tab.board_device.isEnabled()
    assert tab.settings().board_device == "cpu"
    tab.board_device.setCurrentIndex(tab.board_device.findData("gpu"))
    assert status("air") == "correlations, GPU requested"
    tab.air_model.setCurrentIndex(tab.air_model.findData("solved"))
    assert status("air").startswith("solved, 2") and tab.air_nest.isEnabled()
    assert tab.board_device.isHidden() and tab.air_device.isEnabled()
    assert tab.settings().air_device == "auto"
    tab.air_quality.setCurrentIndex(tab.air_quality.findData("fine"))
    assert status("air").startswith("solved, 1.6") and status("air").endswith(", fine")
    tab.air_quality.setCurrentIndex(tab.air_quality.findData("draft"))
    assert status("air").startswith("solved, 2") and status("air").endswith(", draft")
    tab.air_quality.setCurrentIndex(tab.air_quality.findData("standard"))
    tab.air_model.setCurrentIndex(tab.air_model.findData("correlations"))
    assert not tab.air_nest.isEnabled()
    assert tab.board_device.currentData() == "gpu" and tab.settings().board_device == "gpu"
    tab.board_device.setCurrentIndex(tab.board_device.findData("cpu"))
    tab.h_mode.setCurrentIndex(tab.h_mode.findData("natural"))
    assert status("convection") == "natural"
    n = tab.contacts.rowCount()
    assert status("contacts") == (str(n) if n else "none")
    # The mesh's quality: said beside the page's name unless Standard, and saved.
    assert status("mesh") == "automatic" and tab.mesh_quality.currentData() == "standard"
    tab.mesh_quality.setCurrentIndex(tab.mesh_quality.findData("draft"))
    assert status("mesh") == "automatic, draft"
    assert tab.settings().mesh_quality == "draft"
    tab.mesh_quality.setCurrentIndex(tab.mesh_quality.findData("standard"))
    # Links into the tab land on a page.
    w._go_to_tab("Conditions", "contacts")
    assert w.tabs.currentWidget() is tab and tab.pages.currentRow() == keys.index("contacts")
    assert Gap("no-fan-curve", "high", "", "", (), "Conditions", "").page == "convection"
    assert Gap("no-power", "high", "", "", (), "Parts", "").page == ""
    w.project.thermal_settings = saved
    tab.fill()


def test_settings_pages(window):
    """The Settings tab's pages, as the Conditions tab's: the list opens them
    and each row says how its page is set."""
    from fyta import display_units as du
    from fyta.viewer.page_list import STATUS_ROLE
    w = window
    tab = w.settings_tab
    keys = tab.page_keys()
    assert keys == ["appearance", "units", "startup", "tips", "variant", "import", "share",
                    "updates"]
    assert tab.stack.count() == len(keys)
    tab.show_page("import")
    assert tab.pages.currentRow() == keys.index("import")
    assert tab.stack.currentIndex() == tab.pages.currentRow()
    # Every setting is still on the window, now on its page.
    page = tab.stack.widget(keys.index("import"))
    for wdg in (w.ic_designators_editor, w.spread_names_editor, w.import_headings_editor):
        assert page.isAncestorOf(wdg)
    assert tab.stack.widget(keys.index("units")).isAncestorOf(w.distance_units)
    assert tab.stack.widget(keys.index("variant")).isAncestorOf(w.variant_combo)
    assert tab.stack.widget(keys.index("tips")).isAncestorOf(w.help_tips_switch)

    def status(key: str) -> str:
        return tab.pages.item(keys.index(key)).data(STATUS_ROLE)

    assert status("appearance") in ("dark", "light")
    assert status("share") is None
    was = w.setup_chooser_check.isChecked()
    w.setup_chooser_check.setChecked(True)
    assert status("startup") == "chooser on"
    w.setup_chooser_check.setChecked(False)
    assert status("startup") == "chooser off"
    w.setup_chooser_check.setChecked(was)
    assert status("variant") == {None: "design default", "": "none"}.get(
        w.project.variant, w.project.variant)
    u = du.current()
    try:
        w.distance_units.setCurrentIndex(w.distance_units.findData(du.IMPERIAL))
        w.temperature_units.setCurrentIndex(w.temperature_units.findData(du.FAHRENHEIT))
        assert status("units") == "imperial, °F"
    finally:
        w.distance_units.setCurrentIndex(w.distance_units.findData(u.distance))
        w.temperature_units.setCurrentIndex(w.temperature_units.findData(u.temperature))
    from fyta.viewer import prefs
    saved = (prefs.load_ic_designators(), prefs.load_spread_names(),
             prefs.load_import_headings())
    try:
        for save in (prefs.save_ic_designators, prefs.save_spread_names,
                     prefs.save_import_headings):
            save(None)
        w.apply_saved_prefs()
        assert status("import") == "defaults"
        ed = w.ic_designators_editor
        ed.set_items(["U?", "Q?"])
        ed.changed.emit(ed.items())
        assert status("import") == "edited"
        ed.set_items(list(prefs.DEFAULT_IC_DESIGNATORS))
        ed.changed.emit(ed.items())
        assert status("import") == "defaults"
    finally:
        prefs.save_ic_designators(saved[0])
        prefs.save_spread_names(saved[1])
        prefs.save_import_headings(saved[2])
        w.apply_saved_prefs()


def test_the_solve_bar_counts_finished_stages(qapp):
    """The progress bar shows the stages done, not the one running: the
    last stage starts at 4 of 5 (it read 100 % through the whole solved-air
    stage before)."""
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QProgressDialog

    from fyta.viewer.fypa_copies.solve_progress import _SolveProgressUpdater

    class Worker(QObject):
        stage_changed = Signal(str)
        substage_changed = Signal(str)
        total_stages = Signal(int)

    dlg = QProgressDialog()
    wk = Worker()
    up = _SolveProgressUpdater(dlg, wk)
    wk.total_stages.emit(5)
    seen = []
    for k in range(5):
        wk.stage_changed.emit(f"stage {k}")
        seen.append(dlg.value())
    assert seen == [0, 1, 2, 3, 4] and dlg.maximum() == 5
    del up
    dlg.deleteLater()

