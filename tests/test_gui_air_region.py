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
        ed._on_drag_end(hi[0] + 7.3, ymid)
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
            reg.handle_end(qx, qy)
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
