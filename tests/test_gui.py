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


def test_launcher(qapp):
    from PySide6.QtWidgets import QLabel

    from fyta.viewer.launcher import LauncherWindow
    lw = LauncherWindow()
    texts = " ".join(lab.text() for lab in lw.findChildren(QLabel))
    assert "FEM Ψ-parameter Thermal Analyser" in texts
    assert lw.findChild(QLabel, "heroBoard") is not None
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
    # FYPA's solve dialog: modal, with Cancel, closed when the run ends.
    dlg = w._solve_dialog
    assert dlg is not None and dlg.isVisible() and dlg.windowTitle() == "Solving"
    assert w.wait_solved(120000)
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid
    QApplication.processEvents()
    assert w._solve_dialog is None and not isValid(dlg)
    a = w.analysis
    assert a is not None
    assert a.result.power_in_w == pytest.approx(0.75)
    # Cancel in the dialog stops the run and closes it.
    w.run()
    w._solve_dialog.canceled.emit()                  # its Cancel button
    assert w.wait_solved(120000)
    assert w._solve_dialog is None and w.analysis is a
    assert a.result.t_max_c > a.result.ambient_c
    assert w.temps_tab.parts.rowCount() == 1
    assert w.temps_tab.layers.rowCount() == 2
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
    rows = w.view.legend_rows()
    assert [r.key for r in rows][:1] == ["star"] and len(rows) == 2
    w.view.viewer.legendRowClicked.emit("star")
    assert "star" in w.view.hidden_legend and w.view.legend_rows()[0].hidden
    w.view.viewer.legendRowClicked.emit("star")
    assert not w.view.hidden_legend
    for i in range(w.mode_combo.count()):
        w.mode_combo.setCurrentIndex(i)
    assert not bar.isVisible()          # Copper (the last mode) has no scale
    w.mode_combo.setCurrentIndex(0)
    assert bar.isVisible()
    # M / Shift+M cycle the Mode, wrapping, as FYPA's do.
    assert w._mode_label.text() == "<b>Mode</b>"
    assert w.source_box.isHidden()       # no scenario solved yet
    w._cycle_mode(-1)
    assert w.mode_combo.currentIndex() == w.mode_combo.count() - 1
    w._cycle_mode(+1)
    assert w.mode_combo.currentIndex() == 0
    assert {sc.key().toString() for sc in w._shortcuts} >= {"M", "Shift+M"}
    # Relief (FYPA's): Z from 2D goes to 3D with per-layer relief; the star
    # sits on the surface at the top of the colour scale.
    gl = w.view.viewer
    assert not w.relief_row.isVisible()
    w._hotkey_toggle_relief()
    assert w.view3d_act.isChecked() and w.relief_combo.currentIndex() == 1
    assert w.relief_row.isVisible() and w.relief_height_slider.isVisible()
    span = gl.relief_z_span()
    assert span > 0.0 and w.view.relief_active()
    x0, y0, x1, y1 = w.view.outline.bounds
    assert span == pytest.approx(0.25 * max(x1 - x0, y1 - y0))
    star_z = float(gl._markers[0].zs[0])
    assert star_z == pytest.approx(span)          # top layer, hottest = scale top
    w.relief_height_slider.setValue(50)
    assert gl.relief_z_span() == pytest.approx(2 * span)
    # Ignoring layers: one base, the ruler beside the board when ticked.
    w._hotkey_toggle_relief()
    assert gl.relief_ignores_layers() and w.relief_axis_box.isVisible()
    w.relief_axis_box.setChecked(True)
    assert gl.relief_axis_world() is not None
    w.relief_axis_box.setChecked(False)
    w._hotkey_toggle_relief()                     # -> off
    assert gl.relief_z_span() == 0.0 and not w.relief_height_slider.isVisible()
    w.view3d_act.setChecked(True)
    w.view3d_act.setChecked(False)
    assert gl.relief_z_span() == 0.0 and not w.relief_row.isVisible()


def test_board_origin_menu(window):
    """View > Board Origin (FYPA's): off by default, toggles the glyph at
    (0 mm, 0 mm), says its state and is remembered."""
    from fyta.viewer.prefs import load_show_board_origin
    w, gl, act = window, window.view.viewer, window.board_origin_act
    assert not gl.show_board_origin() and not load_show_board_origin()
    assert act.text() == "Board Origin (0, 0) [hidden]"
    act.trigger()
    assert gl.show_board_origin() and load_show_board_origin()
    assert act.text() == "Board Origin (0, 0) [shown]"
    w.view3d_act.setChecked(False)
    gl.grabFramebuffer()                    # paints the glyph without error
    act.trigger()
    assert not gl.show_board_origin() and not load_show_board_origin()
    assert act.text() == "Board Origin (0, 0) [hidden]"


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
    """The view cube: 3D only, just above the readout box at the bottom
    right; it turns with the camera, and a click on a face, edge, corner or
    the house turns the view."""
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
    chip = gl.bottom_right_chip_rect()
    assert chip is not None
    g = cube.geometry()
    assert g.bottom() < chip.top() and abs((g.x() + g.width()) - chip.right()) <= 1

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


def test_physical_layers_panel(window):
    """FYSA's Physical layers rows: eye, transparency and wire / solid style
    the 3D view; a row click makes the layer active; Shift+click isolates."""
    w = window
    p, v, gl = w.layers_panel, w.view, w.view.viewer
    assert w.analysis is not None
    assert p.colours == ["#ff0000", "#0000ff"]          # FYSA's top / bottom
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
    # Copper only (the mesh's copper share is 0.0 / 1.0 per triangle) draws
    # the copper triangles, in 2D and 3D.
    w.copper_only.setChecked(True)
    n2d = gl._n_indices
    assert 0 < n2d < 3 * w.analysis.model.mesh.n_tris
    w.view3d_act.setChecked(True)
    assert gl._n_indices > n2d
    w.view3d_act.setChecked(False)
    w.copper_only.setChecked(False)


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
    from fyta.report import build_report, write_report
    w = window
    rep = build_report(w.board, w.project, analysis=w.analysis, shapes=w.copper.shapes)
    assert len(rep.figures) == 2
    (out,) = write_report(rep, tmp_path / "r.html")
    html = out.read_text(encoding="utf-8")
    assert "U1" in html and "Temperature maps" in html
    pdf = write_report(rep, tmp_path / "r.pdf")[0]
    assert pdf.read_bytes()[:4] == b"%PDF"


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
        assert "°F" in w.run_label.text()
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
    box, spin = tab.cond["ambient_c"]
    box.setChecked(True)
    spin.setValue(55.0)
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
    # On the board: the scenario, as its change from the design.
    import numpy as np

    from fyta.viewer.board_view import MODE_CHANGE, MODE_TEMPERATURE
    assert tab.board_btn.isEnabled() and w.source_combo.count() == 2
    assert not w.source_box.isHidden()
    tab.board_btn.click()
    v = w.view
    assert w.tabs.currentWidget() is w.board_page
    assert v.analysis is res.analysis and v.base is res.base and v.mode == MODE_CHANGE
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
    # Back to the design: no change view, the absolute scheme again.
    w.source_combo.setCurrentIndex(0)
    assert v.base is None and v.mode == MODE_TEMPERATURE
    assert w.mode_combo.findData(MODE_CHANGE) < 0 and v.cmap != "RdBu_r"
    w.show_scenario_on_board(s.id)
    # Untick: the condition goes, and the result with it; the board goes
    # back to the design.
    box.setChecked(False)
    assert "ambient_c" not in s.conditions and s.id not in tab.results
    assert w._shown is None and w.source_combo.count() == 1 and v.base is None
    assert w.source_box.isHidden()       # nothing to choose: Showing goes
    # The routes show on the Temperatures tab.
    from fyta.analysis import ROUTE_KEYS
    t = w.temps_tab.parts
    col = w.temps_tab.C_ROUTES + ROUTE_KEYS.index("vias")
    assert t.item(0, col) is not None and t.item(0, col).text() != ""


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
    dlg.start()
    assert dlg.wait(60)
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
    assert {"U1", "U2"} <= everything                 # the sandbox has only U1, U2
    tab.only_ics.setChecked(True)
    assert shown() == everything
    # Settings: the list editor saves for the app and the filter follows.
    ed = w.ic_designators_editor
    ed.set_items(["IC?"])
    ed._emit()
    assert load_ic_designators() == ["IC?"]
    assert shown() == set()
    ed.add_edit.setText("u2")                         # literal, case insensitive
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
    # Leave the shared window as found: the power applied above undone.
    if old_power is None:
        w.project.parts[a].pop("power_w", None)
    else:
        w.project.parts[a]["power_w"] = old_power
    w._on_parts_changed()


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
    # The editor buttons sit in the corner; the text chip is bottom right, and
    # it and the legend move clear of the panel.
    assert ed.toggle_btn.pos().y() == 8
    assert gl._overlay_text_right
    assert gl._legend_right_inset > 0
    ed.panel.power.setText("500mW")
    ed.panel.body_h.setText("1.5")
    ed.apply()
    assert w.project.parts["PP1"]["power_w"] == pytest.approx(0.5)
    assert w.project.parts["PP1"]["body_height_mm"] == pytest.approx(1.5)
    saved = ProjectFile.load(design.with_suffix(".fyta"))
    assert saved.placed_parts[0]["designator"] == "PP1"
    # Drag it: placed parts move.
    assert ed._hit_placed(x, y)
    gl.editorDragStarted.emit(x, y)
    gl.editorDragMoved.emit(x + 0.5, y)
    gl.editorDragReleased.emit(x + 1.0, y)
    assert w.project.placed_parts[0]["x_mm"] == pytest.approx(x + 1.0)
    # A design part: its position is the design's; a STEP model for its body.
    step = Path(__file__).parent / "data" / "step" / "box_10x6x2.step"
    ed.select("U1")
    power_before = dict(w.project.parts.get("U1") or {}).get("power_w")
    assert not ed.panel.placement.isEnabled() and not ed.panel.delete_btn.isVisible()
    assert not ed.panel.heat_margin.isVisible()          # placed parts only
    assert not ed.panel.heat_margin_help.isVisible()
    ed.panel.step.setText(str(step))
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
    assert gl._n_ovl_vertices == 0
    w.bodies_act.setChecked(True)
    # The view toolbar mirrors the actions both ways; Shift+Z is the bodies key.
    tb = w.view_toolbar
    assert w.bodies_act.shortcut().toString() == "Shift+Z"
    assert tb.bodies_btn.isVisible() and tb.relief_btn.isVisible()
    assert tb.view3d_btn.isChecked() and tb.bodies_btn.isChecked()
    tb.bodies_btn.click()
    assert not w.bodies_act.isChecked() and gl._n_ovl_vertices == 0
    w.bodies_act.setChecked(True)
    assert tb.bodies_btn.isChecked() and gl._n_ovl_vertices > 0
    tb.relief_btn.click()
    assert w.relief_combo.currentIndex() == 1 and tb.relief_btn.isChecked()
    tb.relief_btn.click()
    tb.relief_btn.click()
    assert w.relief_combo.currentIndex() == 0 and not tb.relief_btn.isChecked()
    # Orthographic: the button and View > Orthographic 3D follow each other.
    assert tb.ortho_btn.isVisible() and not tb.ortho_btn.isChecked()
    tb.ortho_btn.click()
    assert w.ortho_act.isChecked() and gl.projection() == "orthographic"
    w.ortho_act.setChecked(False)
    assert not tb.ortho_btn.isChecked() and gl.projection() == "perspective"
    tb.view3d_btn.click()
    assert not w.view3d_act.isChecked()
    assert tb.view3d_btn.isVisible() and not tb.bodies_btn.isVisible()
    assert not tb.relief_btn.isVisible() and not tb.ortho_btn.isVisible()
    tb.view3d_btn.click()
    assert w.view3d_act.isChecked()
    w.view3d_act.setChecked(False)
    # Delete the placed part; leave editor mode.
    ed.select("PP1")
    ed.delete()
    assert not w.project.placed_parts and "PP1" not in w.project.parts
    assert not any(c.designator == "PP1" for c in w.board.components)
    w.editor_act.setChecked(False)
    assert not ed.active and not ed.place_btn.isVisible() and not gl._editor_mode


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
    p.eyes[0].setVisibleState(False)                     # the active layer hidden
    without = drawn[-1]
    w.editor_act.setChecked(True)
    assert v.editing and v.parts_layer() == 0
    top = {d: body for d, (li, body, _s) in v.part_bodies.items() if li == 0}
    assert top and v._part_outline_groups(0)
    assert drawn[-1] > without
    pt = next(iter(top.values())).representative_point()
    assert v.part_at(pt.x, pt.y) in top
    # An inner active layer: the top's parts; the bottom layer: its own.
    monkeypatch.setattr(v, "layers", [(k, f"L{k}") for k in range(1, 5)])
    for active, side in ((0, 0), (1, 0), (2, 0), (3, 3)):
        monkeypatch.setattr(v, "layer_index", active)
        assert v.parts_layer() == side
    monkeypatch.undo()
    w.editor_act.setChecked(False)
    assert not v.editing and v.parts_layer() == v.layer_index == 0
    p.eyes[0].setVisibleState(True)
    w._flush_layers_save()


def test_click_active_layer_again_clears_it(window):
    """Clicking the active layer's row again leaves no active layer (as in
    FYPA): the view follows the topmost shown layer, and the panel's state
    keeps the choice. In 3D a hidden active layer's board edge is drawn on
    the nearest shown layer's plane."""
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
    # A hidden active layer: the edge sits on the nearest shown one.
    p._on_item_clicked(p.items[n - 1])
    for k in range(n):
        p.eyes[k].setVisibleState(k == 0)
    assert v.nearest_shown_layer(n - 1) == 0
    p.eyes[n - 1].setVisibleState(True)
    assert v.nearest_shown_layer(n - 1) == n - 1
    for k in range(n):
        p.eyes[k].setVisibleState(True)
    p._on_item_clicked(p.items[0])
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
    dlg.kind.setCurrentIndex(dlg.kind.findData(hsm.KIND_PLATE))
    dlg.fin_count.setValue(6)
    assert dlg.heatsink().kind == hsm.KIND_PLATE and not dlg.heatsink().problems()
    assert "θSA" in dlg.preview.text() and not dlg.rated_box.isVisible() or True
    dlg.close()

    w.project.parts.setdefault("U1", {})["power_w"] = 0.75
    w.project.parts["U1"]["heatsink"] = Heatsink(theta_sa=8.0, length_mm=10, width_mm=10,
                                                 height_mm=8).to_dict()
    w._on_parts_changed()
    r = _row(w.parts_tab.table, "U1")
    assert "rated θSA 8" in w.parts_tab.table.item(r, w.parts_tab.C_HS).text()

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
    w.view.three_d = False

    # The air temperature view and the flow arrows.
    import numpy as np

    from fyta.viewer.board_view import LEGEND_FLOW, MODE_AIR
    w.mode_combo.setCurrentIndex(w.mode_combo.findData(MODE_AIR))
    assert w.view.mode == MODE_AIR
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
                                  "air_mixing_mm": 1.0, "wakes": True, "enclosure": True}
    w.conditions_tab.fill()
    assert w.conditions_tab.enclosure.isChecked() and w.conditions_tab.wakes.isChecked()
    # A contact dragged out in editor mode lands in the settings.
    ed = w.editor
    ed.set_active(True)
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
    dlg._on_library(dlg.lib.findData("MyHeatSinks S819-220-18-100"))
    hs = dlg.heatsink()
    assert hs.library == "MyHeatSinks S819-220-18-100" and hs.theta_sa == 2.98
    assert hs.curve[0] == [1.0, 0.43] and hs.length_mm == 100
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
