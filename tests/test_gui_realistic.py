"""View > Realistic Board in the window, off screen: the lit pass takes over
from the layers' copper, in 2D and 3D, follows the colours in Settings, and
gives way to the result views."""
from __future__ import annotations

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import REPO  # noqa: E402

KICAD_QFN = REPO / "ExampleDesigns" / "KiCad_QFN_10W"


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
    d = tmp_path_factory.mktemp("qfn")
    for f in KICAD_QFN.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    w.open_design(d / "KiCad_QFN_10W.kicad_pcb")
    assert w.wait_loaded(120000)
    yield w
    w.editor._baseline = None
    w.close()


def _keys(w):
    return [d.key for d in w.view.viewer._lit.draws]


def test_realistic_board_in_2d_and_3d(window):
    w = window
    v = w.view
    w.view3d_act.setChecked(False)
    assert not v.realistic and not _keys(w)
    assert w.realistic_act.isVisible() and w.view_toolbar.style_btn.isVisible()
    w.realistic_act.setChecked(True)
    assert w.view.wait_realistic()
    assert v.realistic_shown()
    keys = _keys(w)
    assert keys[0] == ("rl", "board") and ("copper", 0) in keys
    assert any(k[1].startswith("cu:") for k in keys if k[0] == "rl")
    assert not v.viewer._copper_draws                 # the lit pass draws the copper
    assert w.view_toolbar.style_btn.state == 1
    v.viewer.grabFramebuffer()                        # paints without error
    w.view3d_act.setChecked(True)
    keys = _keys(w)
    assert ("rl", "walls") in keys and keys.count(("rl", "board")) == 2
    # Drawn to scale: the bottom face at the board's thickness.
    t = float(v.board.stackup.total_thickness_mm)
    assert abs(v._board_depth() - t) < 1e-6
    assert w.layer_spacing_slider.isHidden()
    v.viewer.grabFramebuffer()
    w.view3d_act.setChecked(False)
    w.realistic_act.setChecked(False)
    assert not _keys(w) and v.viewer._copper_draws


def test_realistic_board_built_in_the_background(window):
    """The geometry is built off the window's thread: the plain board is drawn
    until it lands, then the realistic one; a build for a design no longer
    shown is dropped."""
    w = window
    v = w.view
    w.realistic_act.setChecked(False)
    v._rl = None                                      # as a design not yet drawn so
    w.realistic_act.setChecked(True)
    assert v.realistic_building() and not v.realistic_shown()
    assert not _keys(w) and v.viewer._copper_draws
    assert v.wait_realistic()
    assert v.realistic_shown() and _keys(w)[0] == ("rl", "board")
    rl = v._rl
    v._on_realistic_built(None, v._rl_token - 1)
    assert v._rl is rl and not v._rl_failed and v.realistic_shown()
    w.realistic_act.setChecked(False)


def test_realistic_colours_follow_settings(window):
    w = window
    w.realistic_act.setChecked(True)
    assert w.view.wait_realistic()
    combo = w.realistic_combos["finish"]
    combo.setCurrentIndex(combo.findData("hasl"))
    assert w.view.look.finish == "hasl"
    from fyta.viewer.prefs import load_realistic_look
    assert load_realistic_look().finish == "hasl"
    metal = [d for d in w.view.viewer._lit.draws if d.metal]
    assert metal and all(abs(d.rgba[0] - 0xC9 / 255) < 1e-6 for d in metal)
    w.realistic_act.setChecked(False)


def test_bottom_face_in_2d(window):
    w = window
    v = w.view
    w.realistic_act.setChecked(True)
    assert w.view.wait_realistic()
    v.layer_index = len(v.layers) - 1
    v.redraw()
    assert w.view_cube.flip.isChecked()
    assert v.realistic_face() == "bottom"
    assert ("copper", len(v.layers) - 1) in _keys(w)
    v.layer_index = 0
    v.redraw()
    assert not w.view_cube.flip.isChecked()
    w.realistic_act.setChecked(False)


def test_board_turn_in_both_dimensions(window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from fyta.viewer.view_cube import _HOME

    w = window
    v, cube = w.view, w.view_cube
    gl, turn = v.viewer, cube.flip
    w.view3d_act.setChecked(False)
    w._set_layer(0)
    last = len(v.layers) - 1
    eyes = list(v.layer_visible)
    centre = gl.view_center_scale()
    pos = turn.pos()
    assert turn.size() == _HOME.size().toSize()
    assert turn.isVisible() and cube.isHidden()
    assert turn.toolTip() == "View from bottom"
    QTest.mouseClick(turn, Qt.MouseButton.LeftButton)
    assert turn.isChecked() and turn.toolTip() == "View from top"
    assert v.layer_index == w.layers_panel.active == last
    assert v.layer_visible == eyes
    assert v._board_z_2d() > v._plane_z_2d(0) > v._plane_z_2d(last)
    assert gl.view_center_scale() == centre
    w.realistic_act.setChecked(True)
    assert v.wait_realistic() and v.realistic_face() == "bottom"
    assert ("copper", last) in _keys(w)
    assert gl._lit._camera(gl)["back"][2] == -1
    w.view3d_act.setChecked(True)
    assert gl.from_bottom and cube.isVisible() and turn.pos() == pos
    assert turn.x() == cube.x() + _HOME.x()
    monkeypatch.setattr(v, "_body_pick", lambda *_: None)
    x, y = v.outline.centroid.coords[0]
    gl.set_last_hover_pixel(*gl.world_to_screen(x, y, -v._board_depth()))
    assert v.pick(0.0, 0.0) == pytest.approx((x, y), abs=0.01)
    yaw, pitch = gl.view_angles()
    distance = gl._cam_distance
    turn.click()
    assert gl.view_angles() == pytest.approx((yaw - 180, -pitch))
    assert gl._cam_distance == distance
    assert not gl.from_bottom and v.layer_index == w.layers_panel.active == 0
    gl.set_standard_view("bottom", animate=False)
    assert turn.isChecked()
    w.view3d_act.setChecked(False)
    assert v.layer_index == w.layers_panel.active == last
    turn.click()
    assert not turn.isChecked()
    w.realistic_act.setChecked(False)
    assert turn.isVisible() and turn.pos() == pos


@pytest.fixture()
def realistic(window):
    """Start from the same board in Copper for each panel check."""
    import copy

    w = window
    panel = w.features_panel
    saved = copy.deepcopy(panel.state())
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
    w.realistic_act.setChecked(True)
    assert w.view.wait_realistic()
    try:
        yield w
    finally:
        w.view3d_act.setChecked(False)
        w.realistic_act.setChecked(False)
        panel.reset_state()
        panel.set_state(saved)
        panel.changed.emit()


def _eye(panel, name):
    from PySide6.QtWidgets import QLabel

    from fyta.viewer.fypa_copies.widgets import EyeButton

    for i in range(panel.list.count()):
        row = panel.list.itemWidget(panel.list.item(i))
        if any(label.text() == name for label in row.findChildren(QLabel)):
            return row.findChild(EyeButton)
    raise AssertionError(name)


@pytest.mark.parametrize("three_d", [False, True])
def test_realistic_feature_eyes(realistic, three_d):
    from fyta.viewer.realistic import COPPER_RAW, LAMINATE, _hex

    w = realistic
    v, p = w.view, w.features_panel
    w.view3d_act.setChecked(three_d)
    geometry = v._rl
    original = v.viewer._lit.draws
    for label, name in (("Overlay", "silk:top"), ("Pads", "cu:top"),
                        ("Vias", "tented:top:vias:through")):
        eye = _eye(p, label)
        assert ("rl", name) in _keys(w)
        eye.setVisibleState(False)
        assert ("rl", name) not in _keys(w)
        assert v._rl is geometry
        eye.setVisibleState(True)
        assert v.viewer._lit.draws == original

    _eye(p, "Solder mask").setVisibleState(False)
    rows = {d.key: d for d in v.viewer._lit.draws}
    assert rows["rl", "board"].rgba == pytest.approx((*_hex(LAMINATE), 1))
    assert rows["copper", 0].rgba == pytest.approx((*_hex(COPPER_RAW), 1))
    assert ("rl", "open:top") not in rows and ("rl", "cu:top") in rows
    _eye(p, "Pads").setVisibleState(False)
    assert ("rl", "cu:top") not in _keys(w)
    assert ("rl", "pads:top") in _keys(w)  # cover the pads in the merged copper buffer
    _eye(p, "Board outline").setVisibleState(False)
    assert not v._realistic_outlines()
    _eye(p, "Copper outline").setVisibleState(True)
    assert len(v._realistic_outlines()) == (2 if three_d else 1)


def test_realistic_designators_are_printed(realistic):
    """Designators are ink on the board, not screen labels, and follow their row."""
    w = realistic
    v, p = w.view, w.features_panel
    _eye(p, "Designators").setVisibleState(True)
    assert ("rl", "desig:top") in _keys(w)
    assert not v.viewer._overlay_labels
    w.view3d_act.setChecked(True)
    assert ("rl", "desig:top") in _keys(w)
    _eye(p, "Designators").setVisibleState(False)
    assert ("rl", "desig:top") not in _keys(w)
    w.view3d_act.setChecked(False)
    w.realistic_act.setChecked(False)
    _eye(p, "Designators").setVisibleState(True)
    assert any(key == "designators" for key, *_ in v._feature_runs())
    assert not v.viewer._overlay_labels


def test_realistic_split_styles_and_saved_rows(realistic, qapp):
    from fyta.viewer.features import BOTTOM, ON, TOP
    from fyta.viewer.features_panel import FEATURES_KEY, FeaturesPanel

    w = realistic
    v, p = w.view, w.features_panel
    w.view3d_act.setChecked(True)
    p._on_split("soldermask", True)
    qapp.processEvents()
    _eye(p, "Bottom Solder mask").setVisibleState(False)
    faces = [d for d in v.viewer._lit.draws if d.key == ("rl", "board")]
    assert len(faces) == 2 and faces[0].rgba != faces[1].rgba
    p.st["silkscreen"]["both"]["alpha_step"] = 4
    p._on_colour("silkscreen", "both", (0.1, 0.5, 0.7))
    silk = next(d for d in v.viewer._lit.draws if d.key == ("rl", "silk:top"))
    assert silk.rgba == pytest.approx((0.1, 0.5, 0.7, 0.5))
    p.st["silkscreen"]["both"]["solid"] = False
    p.changed.emit()
    assert ("rl", "silk:top") not in _keys(w)
    assert any(c == silk.rgba and z > 0 for _, c, z in v._realistic_outlines())
    saved = w.project.viewer_settings[FEATURES_KEY]
    w.realistic_act.setChecked(False)
    assert v.feature_styles["pads", TOP].vis is None
    assert not p.st["soldermask"]["split"]
    w.realistic_act.setChecked(True)
    assert w.view.wait_realistic()
    assert v.feature_styles["soldermask", TOP].vis == ON
    assert v.feature_styles["soldermask", BOTTOM].vis is None
    restored = FeaturesPanel()
    restored.set_board(v.features, has_outline=True, has_copper=True)
    restored.set_state(saved)
    restored.set_look(v.look)
    assert restored.styles() == p.styles()
    restored.deleteLater()


def test_after_a_run_copper_view_only(window):
    """After a run the realistic board is the Copper view's; the result views
    draw their heatmap over the layers as before."""
    w = window
    v = w.view
    if not any(p.dissipates for p in w.parts):
        t = w.parts_tab.table
        r = next(i for i in range(t.rowCount())
                 if t.item(i, 0) is not None and t.item(i, 0).text() == "U1")
        t.item(r, w.parts_tab.C_P).setText("2W")
    w.realistic_act.setChecked(True)
    assert w.view.wait_realistic()
    w.run()
    assert w.wait_solved(300000) and w.analysis is not None
    assert v.mode != "copper" and not v.realistic_shown() and not _keys(w)
    w.view_cube.flip.click()
    assert v.layer_index == len(v.layers) - 1
    assert v._shown_values is not None
    assert v._shown_values.tolist() == v.field(v.mode)[-1].tolist()
    w.view_cube.flip.click()
    assert v.layer_index == 0
    assert not w.realistic_act.isVisible() and not w.realistic_act.isEnabled()
    assert not w.view_toolbar.style_btn.isVisible()
    w.copper_only.setChecked(True)
    assert not w.realistic_act.isVisible()
    w.copper_only.setChecked(False)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
    assert w.realistic_act.isVisible() and w.realistic_act.isEnabled()
    assert w.view_toolbar.style_btn.isVisible() and w.realistic_act.isChecked()
    assert v.realistic_shown() and _keys(w)
    w.view3d_act.setChecked(True)
    assert ("rl", "walls") in _keys(w)
    v.viewer.grabFramebuffer()
    w.view3d_act.setChecked(False)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    assert not w.realistic_act.isVisible() and not w.view_toolbar.style_btn.isVisible()
    assert not _keys(w)
    w.realistic_act.setChecked(False)
