"""The sidebar's Board Features panel on a copy of the Altium sandbox, off
screen: its rows, the two eyes (follows the layers / everywhere), what the
board view draws for them, the via sub-rows and saving the state."""
from __future__ import annotations

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import SANDBOX  # noqa: E402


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
    from fyta.viewer.window import FytaWindow

    d = tmp_path_factory.mktemp("sandbox")
    for f in SANDBOX.parent.iterdir():
        shutil.copy(f, d / f.name)
    w = FytaWindow()
    w.show()
    w.open_design(d / SANDBOX.name)
    assert w.wait_loaded(120000)
    yield w
    w.editor._baseline = None
    w.close()


def _labels(panel) -> list[str]:
    from PySide6.QtWidgets import QLabel

    out = []
    for i in range(panel.list.count()):
        row = panel.list.itemWidget(panel.list.item(i))
        out += [lab.text() for lab in row.findChildren(QLabel) if lab.text()]
    return out


def _eyes(panel, label: str):
    """``(follows-the-layers eye or None, everywhere eye)`` of the row *label*."""
    from PySide6.QtWidgets import QLabel

    from fyta.viewer.fypa_copies.widgets import EyeButton
    for i in range(panel.list.count()):
        row = panel.list.itemWidget(panel.list.item(i))
        if any(lab.text() == label for lab in row.findChildren(QLabel)):
            eyes = row.findChildren(EyeButton)
            return (eyes[0], eyes[1]) if len(eyes) == 2 else (None, eyes[0])
    raise AssertionError(f"no row {label!r}")


def test_rows_and_defaults(window):
    from fyta.viewer.features import ALL, LAYERS, TOP

    p = window.features_panel
    labels = _labels(p)
    # What the sandbox has: pads, designators, vias, plated holes, the outline;
    # no Components row, no silkscreen.
    assert "Pads" in labels and "Designators" in labels and "Vias" in labels
    assert "Board outline" in labels and "Components" not in labels
    assert "Overlay" not in labels
    st = window.view.feature_styles
    assert st[("vias", "through")].vis == LAYERS
    assert st[("board_outline", "")].vis == ALL
    assert st[("pads", TOP)].vis is None
    # The vias are no longer in the key.
    assert "vias" not in [r.key for r in window.view.legend_rows()]


def test_pads_and_designators_draw_and_follow_the_layers(window):
    from fyta.viewer.features import BOTTOM, TOP

    w, v = window, window.view
    p = w.features_panel
    gl = v.viewer
    before = gl._n_ovl_vertices
    layers_eye, all_eye = _eyes(p, "Pads")
    all_eye.setVisibleState(True)                      # pads everywhere
    assert v.feature_styles[("pads", TOP)].vis == "all"
    assert gl._n_ovl_vertices > before                 # solid pads in the fill batch
    # Following the layers: hiding the top copper hides the top pads only.
    layers_eye.setVisibleState(True)
    assert v.feature_styles[("pads", TOP)].vis == "layers"
    with_both = gl._n_ovl_vertices
    w.layers_panel.eyes[0].setVisibleState(False)
    assert 0 < gl._n_ovl_vertices < with_both
    w.layers_panel.eyes[0].setVisibleState(True)
    assert gl._n_ovl_vertices == with_both
    # Wire style: outlines instead of triangles.
    p.st["pads"]["both"]["solid"] = False
    p.changed.emit()
    assert gl._n_ovl_vertices == before
    p.st["pads"]["both"]["solid"] = True
    layers_eye.setVisibleState(False)
    assert gl._n_ovl_vertices == before
    # Designators: labels in the viewer, faded by the row's transparency.
    _l, d_all = _eyes(p, "Designators")
    d_all.setVisibleState(True)
    labels = gl._overlay_labels
    assert labels and all(lab["color"].startswith("#ff") for lab in labels)
    p.st["designators"]["both"]["alpha_step"] = 2
    p.changed.emit()
    assert not gl._overlay_labels[0]["color"].startswith("#ff")
    # A merged row's bottom side takes the bottom colour.
    assert v.feature_styles[("designators", BOTTOM)].rgb != v.feature_styles[
        ("designators", TOP)].rgb
    p.st["designators"]["both"]["alpha_step"] = 0
    d_all.setVisibleState(False)
    assert gl._overlay_labels == []


def test_split_and_state_saved(window):
    from fyta.viewer.features import ALL, BOTTOM, TOP
    from fyta.viewer.features_panel import FEATURES_KEY, FeaturesPanel

    w = window
    p = w.features_panel
    p._on_split("pads", True)
    p.st["pads"][TOP]["vis"] = ALL
    p.changed.emit()
    st = w.view.feature_styles
    assert st[("pads", TOP)].vis == ALL and st[("pads", BOTTOM)].vis is None
    saved = w.project.viewer_settings[FEATURES_KEY]
    assert saved["rows"]["pads"]["split"] is True
    assert saved["rows"]["pads"][TOP]["vis"] == ALL
    # A fresh panel restores it.
    q = FeaturesPanel()
    q.set_board(w.features, has_outline=True)
    q.set_state(saved)
    assert q.styles()[("pads", TOP)].vis == ALL
    q.deleteLater()
    p._on_split("pads", False)
    p.st["pads"]["both"]["vis"] = None
    p.changed.emit()


def test_via_rows_follow_the_shown_barrels(window, qapp):
    from fyta.viewer.features import ADDED

    p = window.features_panel
    kinds, added, pths = window.view.barrel_counts()
    assert kinds and added == 0
    assert p.kind_counts == kinds and p.pth_count == pths
    # A scenario's added vias get their own row, which hides them alone.
    p.set_barrels({"through": 3, "blind": 2}, 4, pths)
    labels = _labels(p)
    assert "Added by scenario (4)" in labels
    assert "Through (3)" not in labels                 # the kinds fold away
    p._toggle_kinds()
    qapp.processEvents()
    assert "Through (3)" in _labels(p) and "Blind (2)" in _labels(p)
    layers_eye, _all = _eyes(p, "Added by scenario (4)")
    layers_eye.setVisibleState(False)
    qapp.processEvents()
    st = p.styles()
    assert st[("vias", ADDED)].vis is None and st[("vias", "through")].vis == "layers"
    # Back like the rest: the sub-row folds into the Vias row's state again.
    layers_eye, _all = _eyes(p, "Added by scenario (4)")
    layers_eye.setVisibleState(True)
    qapp.processEvents()
    assert p.st["vias"]["kinds"] == {}
    p._toggle_kinds()
    p.set_barrels(*window.view.barrel_counts())
    qapp.processEvents()
    assert not any(t.startswith("Added by scenario") for t in _labels(p))
