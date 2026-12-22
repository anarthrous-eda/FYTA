"""The air region in the window, off screen: drawn round the board, the
Surroundings panel, selected and dragged in editor mode, its form, and the
Conditions tab's box following it (fyta.viewer.region_editor)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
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
def window(qapp, tmp_path_factory):
    d = tmp_path_factory.mktemp("air_region")
    shutil.copytree(DATA, d, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.py", "__pycache__", "*.step"))
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    w.open_design(d / "carrier_board.kicad_pcb")
    assert w.wait_loaded(120000)
    yield w
    w.editor._baseline = None
    w.close()


def _settings(w):
    from fyta.settings import ThermalSettings
    return ThermalSettings.from_dict(w.project.thermal_settings)


def test_region_drawn_round_the_board_in_open_air(window):
    from fyta.cfd.region import OPENING, AirRegion
    w = window
    env = w.editor.region.env()
    assert env is not None and w.view.air_region is not None
    lo, hi = w.view.air_region
    assert lo[0] < env.x0 and hi[0] > env.x1 and lo[2] < -env.thickness and hi[2] > 0
    r = w.editor.region.region()
    assert r == AirRegion.open_air(env) and r.faces == (OPENING,) * 6
    groups = w.view.region_line_groups()
    assert groups and len(groups[0][0]) == 8          # the plan view's four edges


def test_surroundings_panel_hides_and_styles_it(window):
    w = window
    sp = w.surroundings_panel
    sp.st["air_region"]["shown"] = False
    sp.changed.emit()
    assert not any(len(p) == 8 for p, _c in w.view.region_line_groups())
    sp.st["air_region"]["shown"] = True
    sp.changed.emit()
    assert w.project.viewer_settings["surroundings"]["air_region"]["shown"] is True


def test_3d_draws_the_box_and_its_faces(window):
    w = window
    w.view.three_d = True
    try:
        groups = w.view.region_line_groups()
        assert len(groups[0][0]) == 24                # twelve edges
        assert any(len(p) == 6 for p, _c in groups)   # the gravity arrow
        pos, _col = w.view._region_fills()
        assert len(pos) == 1 and len(pos[0]) == 36
    finally:
        w.view.three_d = False
        w.view.redraw()


def test_3d_depth_range_holds_the_whole_region(window):
    """A region reaching well past the board stays inside the orthographic
    depth slab, so its far corner is not cut away."""
    import math
    w = window
    v = w.view.viewer
    w.view.three_d = True
    w.view.redraw()
    try:
        lo, hi = w.view.region_drawn()
        assert v._scene_extra_box is not None
        assert v._scene_extra_box[0] == pytest.approx(lo)
        assert v._scene_extra_box[1] == pytest.approx(hi)
        r = v._scene_radius_about_target()
        tx, ty, tz = v._cam_target
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    assert math.dist((x, y, z), (tx, ty, tz)) < r
    finally:
        w.view.three_d = False
        w.view.redraw()
    assert v._scene_extra_box is None


def test_gravity_arrow_named_under_the_cursor(window):
    w = window
    w.view.three_d = True
    w.view.redraw()
    try:
        from fyta.viewer import air_region_view as arv
        seg = arv.gravity_arrow(*w.view.region_drawn(), w.view.gravity_dir)
        mid = 0.5 * (seg[0] + seg[1])
        px, py = w.view.viewer.world_to_screen(*mid)
        assert w.view.gravity_under(px, py)
        assert not w.view.gravity_under(px + 40.0, py + 40.0)
        w.surroundings_panel.st["gravity"]["shown"] = False
        w.surroundings_panel.changed.emit()
        assert not w.view.gravity_under(px, py)
    finally:
        w.surroundings_panel.st["gravity"]["shown"] = True
        w.surroundings_panel.changed.emit()
        w.view.three_d = False
        w.view.redraw()


def test_gravity_arrow_light_green_and_old_white_follows(window):
    from fyta.viewer.surroundings_panel import DEFAULT_COLOURS, GRAVITY
    sp = window.surroundings_panel
    assert DEFAULT_COLOURS[GRAVITY] == (0.60, 0.92, 0.60)
    saved = sp.state()
    try:
        sp.set_state({GRAVITY: {"rgb": [0.92, 0.92, 0.92]}})    # the old default
        assert sp.st[GRAVITY]["rgb"] == list(DEFAULT_COLOURS[GRAVITY])
        sp.set_state({GRAVITY: {"rgb": [1.0, 0.0, 0.0]}})       # a chosen colour stays
        assert sp.st[GRAVITY]["rgb"] == [1.0, 0.0, 0.0]
    finally:
        sp.set_state(saved)


def test_select_and_drag_a_wall_with_snapping(window):
    w = window
    ed = w.editor
    ed.set_active(True)
    try:
        env = ed.region.env()
        r0 = ed.region.region()
        lo, hi = w.view.air_region
        ymid = 0.5 * (lo[1] + hi[1])
        # A click on the right wall selects the region and shows its form.
        assert ed.click(hi[0], ymid)
        assert ed.region.selected and w.view.region_selected
        assert ed.region.form.isVisibleTo(ed.panel)
        # Drag it out by 7.3 mm: it lands on the 1 mm grid.
        ed.region.snap_on, ed.region.snap_mm = True, 1.0
        ed._on_drag_start(hi[0], ymid)
        ed._on_drag_move(hi[0] + 3.0, ymid)
        from fyta.viewer.region_editor import dimension_text
        assert w.view.viewer.cursor_readout() == dimension_text(
            r0.with_clear("right", round(hi[0] + 3.0) - env.x1), env, "right")
        ed._on_drag_end(hi[0] + 7.3, ymid)
        assert w.view.viewer.cursor_readout() is None
        r1 = ed.region.region()
        x_wall = env.x1 + r1.clear("right")
        assert x_wall == pytest.approx(round(hi[0] + 7.3), abs=1e-9)
        assert r1.clear("left") == pytest.approx(r0.clear("left"))
        s = _settings(w)
        assert s.air_region["clear_mm"]["right"] == pytest.approx(r1.clear("right"))
        # The box the correlations read follows it.
        assert s.box_l_mm == pytest.approx(r1.size(env)[0] + 2 * s.box_wall_mm)
        # A wall cannot cross the board.
        ed._on_drag_start(env.x1 + r1.clear("right"), ymid)
        ed._on_drag_end(env.x0 + 1.0, ymid)
        assert ed.region.region().clear("right") == 0.0
        # A click away from the walls lets it go.
        ed.click(0.5 * (env.x0 + env.x1), 0.5 * (env.y0 + env.y1))
        assert not ed.region.selected
    finally:
        ed.set_active(False)


def test_selected_out_of_editor_mode_read_only(window):
    """Out of editor mode a click on a wall selects the region as one on a
    part does: yellow, its values read only in the panel (no form), carried
    into editor mode by Edit and back out again; a part clicked, a click
    off it or Escape lets it go."""
    from fyta import display_units as du
    from fyta.viewer.region_editor import region_details
    w = window
    ed = w.editor
    assert not ed.active
    env = ed.region.env()
    r0 = ed.region.region()
    lo, hi = w.view.air_region
    ymid = 0.5 * (lo[1] + hi[1])
    w._on_board_click(hi[0], ymid)
    try:
        assert ed.region.selected and w.view.region_selected
        assert ed.panel_open() and ed.panel.view_host.isVisibleTo(ed.panel)
        assert not ed.region.form.isVisibleTo(ed.panel)
        shown = {lab: v for _h, rows in region_details(r0, env) for lab, v in rows}
        assert ed.panel.v_values == shown
        assert du.fmt(r0.size(env)[0], du.LENGTH_BIG) in ed.panel.v_values.values()
        # Nothing to drag or type out of editor mode: the region is unchanged.
        assert ed.region.region() == r0
        # Edit: editor mode with the region still selected, its form up.
        ed.panel.edit_btn.click()
        assert ed.active and ed.region.selected
        assert ed.region.form.isVisibleTo(ed.panel)
        # Back out: still selected, read only again.
        ed.set_active(False)
        assert not ed.active and ed.region.selected
        assert ed.panel.view_host.isVisibleTo(ed.panel)
        # Escape lets it go and closes the panel.
        w._on_escape()
        assert not ed.region.selected and not w.view.region_selected
        assert not ed.panel_open()
        # A click on a part after it: the part's details take the panel.
        w._on_board_click(lo[0], ymid)
        assert ed.region.selected
        des = next(iter(w.view.part_bodies))
        w.show_part(des, switch=False, frame=False)
        assert not ed.region.selected and ed.viewing == des
        # A click off everything lets both go.
        w._on_board_click(lo[0] - 1000.0, lo[1] - 1000.0)
        assert not ed.region.selected and ed.viewing is None and not ed.panel_open()
    finally:
        ed.set_active(False)
        ed.region.select(False)
        w.show_part(None)


def test_3d_click_on_an_edge_selects_it(window):
    from fyta.viewer import air_region_view as arv
    w = window
    ed = w.editor
    w.view.three_d = True
    w.view.redraw()
    try:
        segs = arv.box_edges(*w.view.region_drawn())
        v = w.view.viewer
        px, py = v.world_to_screen(*(0.5 * (segs[0] + segs[1])))
        assert w.view.region_under_px(px, py)
        v.set_last_hover_pixel(px, py)
        assert ed.click(0.0, 0.0) and ed.region.selected
        v.set_last_hover_pixel(-5000.0, -5000.0)
        assert not ed.click(0.0, 0.0) and not ed.region.selected
    finally:
        ed.region.select(False)
        w.view.three_d = False
        w.view.redraw()


def test_form_size_and_clearance_edits(window):
    w = window
    ed = w.editor
    ed.set_active(True)
    try:
        env = ed.region.env()
        lo, hi = w.view.air_region
        ed.click(lo[0], 0.5 * (lo[1] + hi[1]))
        f = ed.region.form
        f.clear["above"].setValue(42.0)
        f._emit()
        assert ed.region.region().clear("above") == pytest.approx(42.0)
        f.size_fields[1].setValue(env.size[1] + 30.0)
        f._emit_size(1)
        r = ed.region.region()
        assert r.size(env)[1] == pytest.approx(env.size[1] + 30.0)
        assert r.clear("front") + r.clear("back") == pytest.approx(30.0)
        f.faces["left"].setCurrentIndex(f.faces["left"].findData("wall"))
        assert ed.region.region().face("left") == "wall"
    finally:
        ed.set_active(False)


def test_3d_handles_drag_a_face_along_its_axis(window):
    from fyta.viewer import air_region_view as arv
    w = window
    ed = w.editor
    ed.set_active(True)
    w.view3d_act.setChecked(True)
    try:
        handles = w.view.region_handles()
        assert set(handles) == {"left", "right", "front", "back", "above", "below"}
        # Each handle outlined thick in its axis's colour (x red, y green,
        # z blue, as the view cube's).
        from fyta.viewer.board_view import HANDLE_AXIS_RGB
        marks = w.view._region_handle_markers()
        assert len(marks) == 6 and all(m.edge_width >= 2.0 for m in marks)
        by_colour = {m.edge_color for m in marks}
        assert by_colour == set(HANDLE_AXIS_RGB)
        v = w.view.viewer
        reg = ed.region
        reg.snap_on = False
        for side in ("right", "above"):
            r0 = reg.region()
            p = handles[side]
            px, py = v.world_to_screen(*p)
            assert reg.handle_hit(px, py)
            # 12 mm further out, as it looks on screen.
            axis, sign = arv.axis_of(side)
            q = list(p)
            q[axis] += 12.0 * sign
            qx, qy = v.world_to_screen(q[0], q[1], q[2])
            reg.handle_start(px, py)
            assert w.view.region_active_side == side
            # Live, beside the cursor: the clearance being changed and the
            # region's size along it.
            reg.handle_move(qx, qy)
            text = v.cursor_readout()
            assert text is not None and text.startswith(
                "Right of the board: " if side == "right" else "Above the top face: ")
            assert f"Region in {'xyz'[axis]}: " in text
            reg.handle_end(qx, qy)
            assert v.cursor_readout() is None
            # The drag is read along the axis's straight on-screen image, so
            # perspective shortens or stretches it a little (under 1 %).
            assert reg.region().clear(side) == pytest.approx(r0.clear(side) + 12.0, abs=0.15)
            handles = w.view.region_handles()
        # Snapped: the above clearance lands on whole millimetres.
        reg.snap_on, reg.snap_mm = True, 1.0
        p = handles["above"]
        px, py = v.world_to_screen(*p)
        qx, qy = v.world_to_screen(p[0], p[1], p[2] + 3.4)
        reg.handle_start(px, py)
        reg.handle_end(qx, qy)
        c = reg.region().clear("above")
        assert c == pytest.approx(round(c))
        # Off-handle presses are not taken.
        assert not reg.handle_hit(-1000.0, -1000.0)
    finally:
        w.view3d_act.setChecked(False)
        ed.set_active(False)
        # Run the 3D toggle's deferred refreshes now, while the window lives.
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()
    assert w.view.region_handles() == {}


def test_conditions_box_size_moves_the_region(window):
    w = window
    env = w.editor.region.env()
    ts = dict(w.project.thermal_settings)
    ts["enclosure"] = True
    ts["box_l_mm"] = float(ts["box_l_mm"]) + 20.0
    w.project.thermal_settings = ts
    before = w.editor.region.region()
    w._on_conditions_changed()
    after = w.editor.region.region()
    assert after.size(env)[0] == pytest.approx(before.size(env)[0] + 20.0)
    assert np.isclose(after.size(env)[1], before.size(env)[1])


def test_reset_forgets_the_region(window):
    w = window
    w.editor.region.reset()
    assert _settings(w).air_region == {}


def test_air_velocity_arrows_and_their_speed_scale(window, monkeypatch):
    """Surroundings: Air velocity draws arrows over any colour mode after a
    run with solved air (here a stand-in air moving along x, faster higher
    up), the Air speed scale shows with them; the plane is kept with the
    project."""
    from types import SimpleNamespace

    from fyta.viewer.surroundings_panel import AIR_VELOCITY
    w = window

    def velocity_at(pts):
        v = np.zeros((len(pts), 3))
        v[:, 0] = 0.1 + 0.01 * np.maximum(pts[:, 2], 0.0)
        return v

    sp = w.surroundings_panel
    w.view.arrows_3d = False        # lines (Settings > Appearance; solid below)
    assert w.view.air_arrows()[0].shape == (0, 3)      # before a run: none
    fake = SimpleNamespace(air=SimpleNamespace(velocity_at=velocity_at))
    monkeypatch.setattr(w.view, "analysis", fake)
    # Keep the 5 mm lattice below the volume cap, independent of any
    # enclosure edits made by earlier tests on this shared window.
    x0, y0, x1, y1 = w.view.outline.bounds
    monkeypatch.setattr(w.view, "air_region", ((x0, y0, -10.), (x1, y1, 30.)))
    # Saved before the display selector, this project should keep Grid.
    sp.set_state({AIR_VELOCITY: {"shown": True}})
    # (the styles set directly: a whole redraw needs a real run's model)
    w.view.surround_styles = sp.styles()
    segs, col, fastest = w.view.air_arrows()
    assert len(segs) and len(segs) % 6 == 0 and col.shape == segs.shape
    assert fastest == pytest.approx(0.1 + 0.01 * 5.0)  # the level plane at 5 mm
    assert np.all(segs[:, 2] == 0.0)                    # flat in the plan view
    w.view.three_d = True
    try:
        sp.st[AIR_VELOCITY]["plane"] = "along_x"
        w.view.surround_styles = sp.styles()
        segs3, _c, fastest3 = w.view.air_arrows()
        # Settings > Appearance, 3D: the arrows solid (fills, no lines)
        w.view.arrows_3d = True
        lines, _sc, _f = w.view.air_arrows()
        assert len(lines) == 0 and w.view._arrow_cones is not None
        from fyta.viewer import air_region_view as arv
        assert len(w.view._arrow_cones[0]) == len(segs3) // 6 * arv.ARROW_TRIANGLES * 3
        w.view.arrows_3d = False
        w.view.air_arrows()
        assert w.view._arrow_cones is None
        assert np.ptp(segs3[:, 2]) > 0 and fastest3 > fastest   # upright: up to the top
        w.view.push_air_arrows()
        assert w.view.speeds_shown[:2] == (pytest.approx(fastest3), True)
        assert w.view.speeds_shown[2].startswith("5.0 × 5.0")      # x by z
        assert "arrows every 5.0 × 5.0" in w.speed_scale.title_label.text()
        # 3D: the whole region, x, y and z each 5 mm apart
        sp.st[AIR_VELOCITY]["plane"] = "volume"
        w.view.surround_styles = sp.styles()
        segs_v, _c, _f = w.view.air_arrows()
        z_drawn = np.unique(np.round(segs_v[0::6, 2], 6))
        assert len(z_drawn) > 2 and np.diff(z_drawn) == pytest.approx(5.0)
        sp.st[AIR_VELOCITY]["plane"] = "along_x"
        w.view.surround_styles = sp.styles()
        assert w.speed_scale.isVisibleTo(w) or not w.isVisible()
        hi = w.speed_scale.selectedRange()[1]
        assert hi == pytest.approx(fastest3, rel=1e-6)
        # narrowing the scale shortens the arrows
        w._on_speed_range(0.0, 10.0 * fastest3)
        short = w.view.air_arrows()[0]
        assert np.linalg.norm(short[1] - short[0]) < np.linalg.norm(segs3[1] - segs3[0])
    finally:
        monkeypatch.undo()
        w.view.three_d = False
        sp.st[AIR_VELOCITY]["shown"] = False
        sp.changed.emit()
    w.view.push_air_arrows()
    assert w.view.speeds_shown[1] is False
    state = sp.state()
    assert state[AIR_VELOCITY]["plane"] == "along_x"
    sp.set_state({AIR_VELOCITY: {"plane": "nonsense", "offset_mm": 12.0,
                                 "spacing_mm": [2.0, 3.0, 4.0]}})
    assert sp.st[AIR_VELOCITY]["plane"] == "along_x" and sp.st[AIR_VELOCITY]["offset_mm"] == 12.0
    assert sp.styles()[AIR_VELOCITY].spacing_mm == (2.0, 3.0, 4.0)
    # the plane's own spacing boxes show (upright along x: x and z)
    sp.spacing_button.click()
    assert [box.isVisible() for _tag, box in sp.spacing_boxes] == [True, False, True]
    sp.spacing_button.click()
    assert not sp.spacing_button.popup.isVisible()
    sp.set_state({AIR_VELOCITY: {"spacing_mm": [0.0, 3.0, 4.0]}})      # refused
    assert sp.st[AIR_VELOCITY]["spacing_mm"] == [2.0, 3.0, 4.0]
    sp.reset_state()


def test_arrow_style_is_an_appearance_setting(window, monkeypatch):
    """Settings > Appearance > Air velocity arrows sets the board view's
    arrows flat or solid (3D by default) and keeps the choice for the app."""
    from fyta.viewer import prefs
    w = window
    saved = []
    monkeypatch.setattr(prefs, "save_air_arrows_3d", saved.append)
    monkeypatch.setattr(w.view, "push_air_arrows", lambda: None)
    assert not hasattr(w.surroundings_panel, "arrow_style")    # no longer on the row
    monkeypatch.setattr(prefs, "_load_bool", lambda _k, default: default)
    assert prefs.load_air_arrows_3d()                          # 3D by default
    w.arrow_style_combo.setCurrentIndex(0)
    w.arrow_style_combo.setCurrentIndex(1)
    assert w.view.arrows_3d and saved[-1] is True
    w.arrow_style_combo.setCurrentIndex(0)
    assert not w.view.arrows_3d and saved[-1] is False


def test_volume_streamlines_respond_to_each_spacing_box(window, monkeypatch):
    from types import SimpleNamespace
    from fyta.viewer.airflow import FlowStyle
    from fyta.viewer.surroundings_panel import AIR_VELOCITY

    view, sp = window.view, window.surroundings_panel
    sp.reset_state()
    view.surround_styles = sp.styles()
    air = SimpleNamespace(velocity_at=lambda pts: np.broadcast_to([1., 0., 0.], pts.shape))
    try:
        monkeypatch.setattr(view, "analysis", SimpleNamespace(air=air))
        monkeypatch.setattr(view, "air_region", ((0., 0., 0.), (240., 120., 120.)))
        monkeypatch.setattr(view, "three_d", True)
        sp.velocity_plane.setCurrentIndex(sp.velocity_plane.findData("volume"))
        sp.set_velocity(True, FlowStyle(mode="Streamlines", density=21))
        sp.spacing_button.click()
        before = view.viewer._pending_arrow_positions
        assert before is not None and len(before)
        for axis, (_, box) in enumerate(sp.spacing_boxes):
            assert box.isVisible()
            box.setValue(2.)
            assert view.surround_styles[AIR_VELOCITY].spacing_mm[axis] == 2.
            assert not np.array_equal(view.viewer._pending_arrow_positions, before)
            sp.spacing_button.popup.reset()
            np.testing.assert_array_equal(view.viewer._pending_arrow_positions, before)
    finally:
        sp.spacing_button.popup.close()
        monkeypatch.undo()
        sp.reset_state()
        sp.changed.emit()


def test_velocity_cog_visibility_resets_and_saved_mode(window, qapp, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QEvent, QPoint, QPointF, QSize, Qt
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolButton
    from fyta.viewer.airflow import GRID, FlowStyle
    from fyta.viewer.surroundings_panel import AIR_VELOCITY

    w = window
    view, bar, sp = w.view, w.view_toolbar, w.surroundings_panel
    arrow, cog, panel = bar.arrows, bar.flow_cog, bar.flow_controls
    sp.reset_state()
    sp.set_state(sp.state())
    assert sp.styles()[AIR_VELOCITY].flow == FlowStyle()
    view.surround_styles = sp.styles()
    bar.update_bar()
    assert arrow.isHidden()
    calls = []

    def velocity_at(points):
        calls.append(len(points))
        return np.tile([1., .2, .1], (len(points), 1))

    air = SimpleNamespace(velocity_at=velocity_at)
    monkeypatch.setattr(view, "analysis", SimpleNamespace(air=air))
    try:
        bar.update_bar()
        assert not arrow.isHidden()
        pos = QPointF(arrow.rect().center())
        qapp.sendEvent(arrow, QEnterEvent(pos, pos, QPointF(arrow.mapToGlobal(pos))))
        assert cog.isVisible() and cog.size() == QSize(24, 20)
        assert cog.iconSize() == QSize(14, 14)
        qapp.sendEvent(arrow, QEvent(QEvent.Type.Leave))
        qapp.sendEvent(cog, QEnterEvent(pos, pos, QPointF(cog.mapToGlobal(pos))))
        assert not cog._leave.isActive()
        cog.click()
        assert sp.velocity_eye.isVisibleState() and arrow.isChecked()
        assert panel.isVisible() and panel.options() == FlowStyle()
        panel.mode.setCurrentText("Streamlines")
        gl = view.viewer
        assert gl._flow_markers and gl._flow_lines
        before, n = gl._pending_arrow_positions, len(calls)
        panel.animate.setChecked(True)
        panel.lines.setChecked(False)
        assert gl._flow_timer.isActive() and not gl._flow_lines
        assert before is gl._pending_arrow_positions and len(calls) == n
        panel.minimum.setValue(12)
        panel.density.setValue(19)
        panel.arrow_size.setValue(130)
        values = panel.findChildren(QToolButton, "flowValue")
        values[1].click()
        assert panel.arrow_size.value() == 100 and panel.minimum.value() == 12
        panel.reset.click()
        assert panel.options() == FlowStyle(mode="Streamlines")
        assert not gl._flow_timer.isActive()
        panel.colour.setCurrentText("Black")
        assert np.all(gl._pending_arrow_colors[:, :3] == 0)
        panel.arrow_size.setValue(115)
        QTest.mouseClick(panel, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(-5, 10))
        assert panel.isHidden() and arrow.isChecked()
        saved = sp.state()
        sp.velocity_eye.click()
        assert not arrow.isChecked() and not gl._n_arrow_vertices
        sp.set_state(saved)
        sp.changed.emit()
        bar.open_flow_settings()
        assert panel.options() == FlowStyle(mode="Streamlines", colour="Black", size=115)
        QTest.keyClick(panel.mode, Qt.Key.Key_Escape)
        assert panel.isHidden()
        sp.reset_state()
        sp.set_state({AIR_VELOCITY: {"shown": True}})
        assert sp.styles()[AIR_VELOCITY].flow == GRID
    finally:
        panel.hide()
        monkeypatch.undo()
        sp.reset_state()
        sp.changed.emit()
