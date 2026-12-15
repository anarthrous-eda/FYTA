"""Bench board controls, result readings and editor graphics on a Sandbox copy."""

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QToolButton  # noqa: E402

from fyta.viewer import prefs
from fyta.viewer.fypa_copies import theme


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    from fyta.viewer.window import FytaWindow

    root = tmp_path_factory.mktemp("bench")
    path = root / "Sandbox_Board.fyta"
    source = Path(__file__).resolve().parents[1] / "ExampleDesigns" / "Sandbox_Board" / path.name
    data = json.loads(source.read_text(encoding="utf-8"))
    data["thermal_settings"]["air_model"] = "correlations"
    path.write_text(json.dumps(data), encoding="utf-8")
    app = QApplication.instance() or QApplication([])
    with pytest.MonkeyPatch.context() as patch:
        settings = QSettings(str(root / "prefs.ini"), QSettings.Format.IniFormat)
        patch.setattr(prefs, "_settings", lambda: settings)
        prefs.save_show_setup_chooser(False)
        theme.apply_app_theme(app, "dark", scheme="original")
        w = FytaWindow()
        w.resize(1500, 945)
        w.show()
        w.open_design(path)
        assert w.wait_loaded(30000)
        app.processEvents()
        yield w
        w.editor._baseline = None
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_sidebar_and_toolbar(window):
    w = window
    b = w.view_toolbar
    assert w.mode_combo.isHidden() and b.mode.isVisible()
    assert b.large.isChecked() and b.summary.isChecked()
    assert b.floating.isChecked() and b.parentWidget() is w.view.viewer
    assert not b.labels.isChecked() and not b.compact.isChecked()
    for title in (w.layers_section, w.features_section, w.surroundings_section, w.models_section):
        for _ in range(2):
            QTest.qWait(20)
            centres = [
                widget.geometry().center().y() for widget in (title.arrow, title.mark, title.label)
            ]
            assert max(centres) - min(centres) <= 1
            assert not title.toolTip()
            title.set_expanded(not title.is_expanded())


def test_board_style_icons(window):
    from fyta.viewer.bench_style import BOARD_ICONS, DEFAULT_BOARD_ICONS, icon

    w = window
    b = w.view_toolbar
    style = b.style_btn
    assert b.pair == DEFAULT_BOARD_ICONS == "Finish"
    b.choose_icons()
    dialog = b.icon_dialog
    assert dialog.group.checkedButton().text() == "Surface finish"
    assert len(dialog.group.buttons()) == len(BOARD_ICONS)
    assert len(dialog.previews) == 4 * len(BOARD_ICONS)
    previous = w.mode_combo.currentIndex(), w.realistic_act.isChecked()
    try:
        w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
        QTest.qWait(50)
        assert style.isVisible()
        for index, (key, (_, layers, realistic)) in enumerate(BOARD_ICONS.items()):
            dialog.group.buttons()[index].click()
            assert b.pair == key
            assert prefs._settings().value("bench/boardIcons") == key
            for size in (16, 22):
                b.large.setChecked(size == 22)
                shapes = []
                for on, glyph in ((False, layers), (True, realistic)):
                    w.realistic_act.setChecked(on)
                    QTest.qWait(15)
                    assert style.accessibleName() == ("Realistic" if on else "Layers")
                    expected = icon(
                        glyph, theme.current_theme()["accent" if on else "fg_muted"]
                    )
                    assert style.iconSize().width() == size
                    assert style.icon().cacheKey() == expected.cacheKey()
                    pix = style.icon().pixmap(size).toImage()
                    shapes.append(pix.convertToFormat(QImage.Format.Format_Alpha8))
                assert shapes[0] != shapes[1]
        dialog.previews[0][0].click()
        assert b.pair == "Contacts"
        dialog.previews[-1][0].click()
        assert b.pair == DEFAULT_BOARD_ICONS
    finally:
        dialog.close()
        w.realistic_act.setChecked(previous[1])
        w.mode_combo.setCurrentIndex(previous[0])
        b.large.setChecked(True)


def test_theme_and_colour_scheme(window):
    from PySide6.QtGui import QColor, QPalette

    from fyta.viewer.fypa_copies.widgets import _eye_pixmap

    w = window
    assert (w.theme_combo.currentText(), w.scheme_combo.currentText()) == ("Dark", "Original")
    original = theme._THEME_PRESETS["dark"].copy()
    eye = _eye_pixmap(True).toImage()
    cmap = w._cmaps.copy()
    for mode, scheme, bg, canvas in (
        ("dark", "blue", "#1c232e", "#0d1520"),
        ("light", "blue", "#f4f6fa", "#0d1520"),
        ("light", "original", "#f5f5f5", "#1f1f1f"),
        ("dark", "original", "#2b2b2b", "#1f1f1f"),
    ):
        w.theme_combo.setCurrentIndex(w.theme_combo.findData(mode))
        w.scheme_combo.setCurrentIndex(w.scheme_combo.findData(scheme))
        QTest.qWait(90)
        assert theme.current_theme()["bg"] == bg
        assert w.palette().color(QPalette.ColorRole.Window).name() == bg
        assert QColor.fromRgbF(*w.view.viewer._bg_normal).name() == canvas
        assert prefs.load_theme_mode() == mode
        assert prefs.load_colour_scheme() == scheme
        assert w._cmaps == cmap
        if mode == "dark":
            assert (_eye_pixmap(True).toImage() == eye) == (scheme == "original")
    assert theme.current_theme() == original


def test_toolbar_captions_in_appearance(window):
    w = window
    b = w.view_toolbar
    w.tabs.setCurrentIndex(w._tab_settings)
    w.settings_tab.show_page("appearance")
    QTest.qWait(40)
    assert b.labels.isVisible() and not b.labels.isChecked()
    assert not any("caption" in action.text().lower() for action in b.options.actions())
    assert not any(
        "caption" in button.toolTip().lower()
        for button in b.findChildren(QToolButton, "benchAction")
    )
    b.controls_menu()
    assert not any(action.text() == "Labels" for action in b.more.menu().actions())
    for on in (True, False):
        b.labels.click()
        assert prefs._load_bool("bench/captions", not on) == on
        w.tabs.setCurrentIndex(w._tab_board)
        QTest.qWait(40)
        style = Qt.ToolButtonStyle
        expected = style.ToolButtonTextBesideIcon if on else style.ToolButtonIconOnly
        assert b.fit.toolButtonStyle() == expected
        if on:
            w.tabs.setCurrentIndex(w._tab_settings)


def test_view_switch_is_icon_only(window):
    w = window
    b = w.view_toolbar
    switch = b.view3d_btn
    for floating in (False, True):
        b.floating.setChecked(floating)
        for captions in (True, False):
            b.labels.setChecked(captions)
            for name in ("3D", "2D"):
                switch.click()
                QTest.qWait(30)
                assert switch.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
                assert switch.accessibleName() == name
                assert switch.toolTip() and not switch.icon().isNull()
    b.floating.setChecked(True)


def test_part_bar_before_and_after_solve(window):
    w = window
    r = w.view_toolbar.results
    assert r.isVisible() and r.loads and not r.solved
    # Hit-test the actual child under the pointer, including labels and blank space.
    for solved in (False, True):
        if solved:
            w.run()
            assert w.wait_solved(120000) and w.analysis is not None
            QTest.qWait(80)
        for fraction in (0.04, 0.25, 0.52, 0.89, 0.98):
            collapsed = r.toggle.mapTo(w, QPoint(0, 0))
            for opened in (True, False):
                pos = r.toggle.mapTo(w, QPoint(round(r.toggle.width() * fraction), 18))
                target = w.childAt(pos)
                assert target is r.toggle
                QTest.mouseClick(target, Qt.MouseButton.LeftButton, pos=target.mapFrom(w, pos))
                QTest.qWait(30)
                assert r.table.isVisible() == opened
                if not opened:
                    assert r.toggle.mapTo(w, QPoint(0, 0)) == collapsed
                if opened:
                    assert r.toggle.geometry().bottom() < r.table.y()
                    assert r.toggle.mapTo(w, QPoint(0, 0)).y() < collapsed.y()
                    assert r.table.isColumnHidden(4) != solved
                    r.table.selectRow(1)
                    assert w.view.highlight == r.table.item(1, 0).text()


def test_cursor_and_manual_pin(window):
    w = window
    b = w.view_toolbar
    if w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    QTest.qWait(80)
    bar = w.scale.bar
    x, y = w.analysis.layer_rows[0].hotspot_xy
    w.view.viewer.mouseHoveredAt.emit(x, y, True)
    assert b.pin.value is not None
    b.tracking.trigger()
    w.view.viewer.mouseHoveredAt.emit(x, y, True)
    assert b.pin.value is None
    assert not prefs._load_bool("bench/tracking", True)
    QTest.mouseClick(
        bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, bar.rect().center()
    )
    assert b.pin.pinned
    QTest.mouseClick(bar, Qt.MouseButton.RightButton)
    assert not b.pin.pinned and b.pin.value is None


def test_isotherms_follow_active_layer(window):
    import numpy as np

    w = window
    if w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    v, bar = w.view, w.view_toolbar
    gl = v.viewer
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    w.view3d_act.setChecked(False)
    bar.iso.setChecked(True)
    original = v.layer_index, v.layer_spacing, v.levels
    try:
        v.layer_index = len(v.layers) - 1
        v.redraw()
        z, lo, inv_step, count = gl._isotherms
        assert z == 0 and count == 10
        field = v.field(v.mode)[v.layer_index]
        np.testing.assert_allclose(
            lo + np.arange(1, 11) / inv_step, np.linspace(field.min(), field.max(), 12)[1:-1]
        )
        w.view3d_act.setChecked(True)
        assert not bar.iso.isHidden() and bar.tags.isHidden()
        for spacing in (1, 8):
            v.set_layer_spacing(spacing)
            plane = -v.layer_index * v._z_spacing()
            for relief in (0, 1, 2):
                w.relief_combo.setCurrentIndex(relief)
                assert gl._isotherms == (plane, lo, inv_step, count)
        w._on_scale_range(lo + 2 / inv_step, lo + 8 / inv_step)
        assert gl._isotherms == (plane, lo, inv_step, count)
        bar.iso.click()
        assert gl._isotherms[-1] == 0
        bar.iso.click()
        assert gl._isotherms[-1] == 10
        w.copper_only.setChecked(True)
        assert not bar.iso.isEnabled() and gl._isotherms[-1] == 0
        w.copper_only.setChecked(False)
        assert gl._isotherms[-1] == 10
        w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
        assert bar.iso.isHidden() and gl._isotherms[-1] == 0
    finally:
        w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
        w.copper_only.setChecked(False)
        w.relief_combo.setCurrentIndex(0)
        w.view3d_act.setChecked(False)
        v.layer_index, spacing, v.levels = original
        v.set_layer_spacing(spacing)
        v.redraw()


def test_isotherm_projection(window):
    """A linear ramp crosses every 10 mm, even with a clipped colour window."""
    import numpy as np

    from fyta.viewer.fypa_copies.gl_mesh_viewer import GLMeshViewer

    gl = GLMeshViewer()
    gl.resize(760, 480)
    gl.set_vertical_exaggeration(1)
    x = np.array([0, 110, 110, 0], float)
    y = np.array([0, 0, 54, 54], float)
    gl.set_mesh(x, y, np.array([[0, 1, 2], [2, 3, 0]]))
    gl.set_values(x)
    gl.set_levels(25, 80)
    gl.fit_to_data()

    def frame():
        img = gl.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
        if img.isNull():
            pytest.skip("OpenGL unavailable on this Qt platform")
        return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4).copy()

    for mode, projection, lift in (
        ("2d", "orthographic", 0),
        ("3d", "perspective", 0),
        ("3d", "orthographic", 12),
    ):
        shade = 255 if lift else 0
        gl.set_colormap(np.tile(np.array([shade, shade, shade, 255], np.uint8), (256, 1)))
        gl.set_view_mode(mode)
        gl.set_projection(projection)
        if mode == "3d":
            gl.set_view_angles(25, 43, animate=False)
        gl.set_relief_height(lift)
        gl.set_isotherms()
        before = frame()
        gl.set_isotherms(0, (0, 110))
        delta = frame()[:, :, 0].astype(float) - before[:, :, 0]
        rows, cols = np.nonzero(delta)
        assert len(rows)
        assert delta.min() < -30 if shade else delta.max() > 30
        for level in range(10, 110, 10):
            px, py = gl.world_to_screen(level, 27, lift * level / 110)
            distance = np.hypot(
                cols + 0.5 - px * gl.devicePixelRatio(), rows + 0.5 - py * gl.devicePixelRatio()
            )
            assert distance.min() < 1.5
        gl.set_isotherms(-1, (0, 110))
        assert np.array_equal(frame(), before)
    gl.close()
    gl.deleteLater()


def test_3d_button_shapes(window):
    w = window
    if w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    w.view3d_act.setChecked(True)
    QTest.qWait(40)


    def shape(button):
        # Compare the silhouette so a change of tint alone cannot pass.
        image = button.icon().pixmap(button.iconSize()).toImage()
        assert not image.isNull()
        return image.convertToFormat(QImage.Format.Format_Alpha8)

    for button, count in ((w.view_toolbar.relief_btn, 3), (w.view_toolbar.bodies_btn, 2)):
        assert button.isVisible()
        shapes = []
        for _ in range(count):
            current = shape(button)
            assert current not in shapes
            shapes.append(current)
            button.click()
            QTest.qWait(30)
        assert shape(button) == shapes[0]
    w.view3d_act.setChecked(False)


def test_floating_controls(window):
    w = window
    b = w.view_toolbar
    viewer = w.view.viewer
    old_size = w.size()
    if w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    switch = b.view3d_btn

    def check_gaps(gap):
        assert switch.isVisible() and b.iso.isVisible()
        if b.floating.isChecked():
            edit = w.editor.toggle_btn.geometry()
            assert b.mode.parentWidget() is viewer
            assert b.mode.x() - edit.right() - 1 == 12
            assert b.mode.y() == edit.y()
            assert b.mode.geometry().right() < b.x()
        else:
            assert b.mode.parentWidget() is b
            left = switch.mapTo(b, QPoint()).x()
            assert left - b.mode.geometry().right() - 1 == 3 * gap
        assert b.iso.x() - switch.geometry().right() - 1 == gap

    w.resize(1600, 900)
    b.floating.setChecked(False)
    QTest.qWait(50)
    docked = viewer.height()
    check_gaps(3)
    assert not prefs._load_bool("bench/floating", True)
    b.floating.trigger()
    assert prefs._load_bool("bench/floating", False)
    QTest.qWait(50)
    assert b.parentWidget() is viewer and viewer.height() > docked
    assert b.mode.isVisible() and not b.more.isVisible()
    for three_d in (True, False):
        w.view3d_act.setChecked(three_d)
        QTest.qWait(50)
        check_gaps(4)
        assert abs(2 * b.x() + b.width() - viewer.width()) <= 1
        assert b.size() == b.sizeHint()
        positions = [btn.mapTo(viewer, QPoint()) for btn in (switch, b.fit)]
        for mode in ("heat_flow", "power_density", "copper", "temperature"):
            w.mode_combo.setCurrentIndex(w.mode_combo.findData(mode))
            QTest.qWait(40)
            assert b.mode.text() == w.mode_combo.currentText()
            assert b.mode.x() - w.editor.toggle_btn.geometry().right() - 1 == 12
            assert b.style_btn.isVisible() == (mode == "copper")
            assert b.iso.isVisible() == (mode != "copper")
            assert b.tags.isVisible() == (not three_d)
            if mode != "temperature":
                assert not b.iso.isEnabled() and not b.tags.isEnabled()
            assert [btn.mapTo(viewer, QPoint()) for btn in (switch, b.fit)] == positions
        b.centre_controls(280)
        assert b.more.isVisible() and not b.mode.geometry().intersects(b.geometry())
        b.update_bar()
    b.floating.trigger()
    QTest.qWait(50)
    assert w.view.layout().indexOf(b) == 0 and viewer.height() == docked
    check_gaps(3)
    b.floating.setChecked(True)
    w.resize(old_size)


def test_relief_height_reset(window):
    from fyta.viewer.board_view import RELIEF_DEFAULT_PCT

    w = window
    if w.analysis is None:
        w.run()
        assert w.wait_solved(120000)
    w.view3d_act.setChecked(True)
    reset = w.relief_height_reset
    assert reset.isHidden()
    for mode in (1, 2):
        w.relief_combo.setCurrentIndex(mode)
        assert not reset.isHidden()
        assert str(RELIEF_DEFAULT_PCT) in reset.text()
        assert not reset.isEnabled()
        w.relief_height_slider.setValue(44)
        assert w.view.relief_pct == 44 and reset.isEnabled()
        reset.click()
        assert w.view.relief_pct == w.relief_height_slider.value() == RELIEF_DEFAULT_PCT
        assert not reset.isEnabled() and w.relief_combo.currentIndex() == mode
    w.view3d_act.setChecked(False)
    assert reset.isHidden()
    w.relief_combo.setCurrentIndex(0)


def test_arrow_spacing_toggle(window):
    button = window.surroundings_panel.spacing_button
    popup = button.popup
    button.click()
    assert popup.isVisible()
    button.click()
    assert not popup.isVisible()

    # A native popup receives outside presses before the widget under the pointer.
    for target in (button, window.view.viewer, button):
        button.click()
        assert popup.isVisible()
        point = target.mapToGlobal(target.rect().center())
        pos = popup.mapFromGlobal(point)
        QTest.mouseClick(popup.windowHandle(), Qt.MouseButton.LeftButton, pos=pos)
        # Headless platforms can skip the replay even without the flag.
        assert popup.testAttribute(Qt.WidgetAttribute.WA_NoMouseReplay) == (target is button)
        QTest.qWait(30)
        assert not popup.isVisible()


def test_bench_view_and_editor_defaults(window):
    from PySide6.QtGui import QVector4D

    from fyta.viewer.bench_overlay import board_plane_inverse

    w = window
    b = w.view_toolbar
    gl = w.view.viewer
    assert gl.draw_backdrop == b.backdrop.draw
    assert b.ortho_btn.images == ("focus_fan", "focus_parallel")
    previous = w.view3d_act.isChecked(), w.ortho_act.isChecked()
    try:
        w.editor.set_active(True)
        assert gl._editor_mode
        for three_d, ortho in ((False, False), (True, False), (True, True)):
            w.view3d_act.setChecked(three_d)
            w.ortho_act.setChecked(ortho)
            QTest.qWait(40)
            inverse, valid = board_plane_inverse(gl)
            assert valid
            for x, y in ((0, 0), (32.5, 19), (71, 50)):
                clip = gl._current_mvp().map(QVector4D(x, y, 0, 1))
                point = inverse.map(QVector4D(clip.x() / clip.w(), clip.y() / clip.w(), 0, 1))
                assert point.x() / point.w() == pytest.approx(x, abs=0.001)
                assert point.y() / point.w() == pytest.approx(y, abs=0.001)
            if not three_d:
                gl.set_snap_grid(0.3)
                assert gl.editor_grid_step() == gl.snap_line_step()
                gl.set_snap_grid(None)
            if gl._gl_ok:
                assert not gl.grabFramebuffer().isNull()
                assert b.backdrop.program.isLinked()
    finally:
        gl.set_snap_grid(None)
        w.editor.set_active(False)
        w.view3d_act.setChecked(previous[0])
        w.ortho_act.setChecked(previous[1])
    assert not gl._editor_mode and gl.draw_backdrop == b.backdrop.draw


def test_arrow_spacing_axes_and_cancel(window):
    from fyta.viewer.air_region_view import arrow_axes

    panel = window.surroundings_panel
    button = panel.spacing_button
    assert not button.text() and not button.icon().isNull()
    for plane in ("level", "along_x", "along_y", "volume"):
        panel.velocity_plane.setCurrentIndex(panel.velocity_plane.findData(plane))
        height = panel.list.height()
        button.click()
        assert button.popup.isVisible() and panel.list.height() == height
        assert tuple(
            i for i, (_, box) in enumerate(panel.spacing_boxes) if box.isVisible()
        ) == arrow_axes(plane)
        button.click()
    button.click()
    x = panel.spacing_boxes[0][1]
    original = x.value()
    x.setValue(7.5)
    QTest.keyClick(x, Qt.Key.Key_Escape)
    assert not button.popup.isVisible() and x.value() == original
    button.click()
    x.setValue(8.5)
    QTest.keyClick(x, Qt.Key.Key_Return)
    assert not button.popup.isVisible() and x.value() == 8.5
