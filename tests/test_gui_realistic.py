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
    w.realistic_act.setChecked(True)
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


def test_realistic_colours_follow_settings(window):
    w = window
    w.realistic_act.setChecked(True)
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
    v.layer_index = len(v.layers) - 1
    v.redraw()
    assert v.realistic_face() == "bottom"
    assert ("copper", len(v.layers) - 1) in _keys(w)
    v.layer_index = 0
    v.redraw()
    w.realistic_act.setChecked(False)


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
    w.run()
    assert w.wait_solved(300000) and w.analysis is not None
    assert v.mode != "copper" and not v.realistic_shown() and not _keys(w)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("copper"))
    assert v.realistic_shown() and _keys(w)
    w.view3d_act.setChecked(True)
    assert ("rl", "walls") in _keys(w)
    v.viewer.grabFramebuffer()
    w.view3d_act.setChecked(False)
    w.mode_combo.setCurrentIndex(w.mode_combo.findData("temperature"))
    assert not _keys(w)
    w.realistic_act.setChecked(False)
