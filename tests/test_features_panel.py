"""The sidebar's Board Features panel on a copy of the Altium internal test design, off
screen: its rows, the one eye per row (shown where the Physical layers show
their copper), what the board view draws for them, the via sub-rows and
saving the state."""
from __future__ import annotations

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import INTERNAL_TEST_DESIGN  # noqa: E402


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

    d = tmp_path_factory.mktemp("internal_test_design")
    for f in INTERNAL_TEST_DESIGN.parent.iterdir():
        shutil.copy(f, d / f.name)
    w = FytaWindow()
    w.show()
    w.open_design(d / INTERNAL_TEST_DESIGN.name)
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


def _eye(panel, label: str):
    """The eye of the row *label* (each row has one)."""
    from PySide6.QtWidgets import QLabel

    from fyta.viewer.fypa_copies.widgets import EyeButton
    for i in range(panel.list.count()):
        row = panel.list.itemWidget(panel.list.item(i))
        if any(lab.text() == label for lab in row.findChildren(QLabel)):
            eyes = [e for e in row.findChildren(EyeButton) if not e.isHidden()]
            assert len(eyes) == 1
            return eyes[0]
    raise AssertionError(f"no row {label!r}")


def test_rows_and_defaults(window):
    from fyta.viewer.features import ON, TOP

    p = window.features_panel
    labels = _labels(p)
    # What the internal test design has: pads, designators, vias, plated holes, the outline;
    # no Components row, no silkscreen.
    assert "Pads" in labels and "Designators" in labels and "Vias" in labels
    assert "Board outline" in labels and "Components" not in labels
    assert "Copper outline" in labels
    assert "Overlay" not in labels
    st = window.view.feature_styles
    assert st[("vias", "through")].vis == ON
    assert st[("board_outline", "")].vis == ON
    # The copper outline: shown, near-black, lines only (no wire / solid).
    assert st[("copper_outline", "")].vis == ON
    assert st[("copper_outline", "")].rgb == (0.08, 0.08, 0.08)
    # A project saved before the row opens with it shown.
    from fyta.viewer.features_panel import FeaturesPanel
    q = FeaturesPanel()
    q.set_board(window.features, has_outline=True, has_copper=True)
    q.set_state({"rows": {"pads": {"both": {"vis": None}}}})
    assert q.styles()[("copper_outline", "")].vis == ON
    q.set_board(window.features, has_outline=True)          # no copper: no row
    assert q.styles()[("copper_outline", "")].vis is None
    q.deleteLater()
    assert st[("pads", TOP)].vis is None
    # The vias are no longer in the key.
    assert "vias" not in [r.key for r in window.view.legend_rows()]


def test_copper_outline_before_a_run(window):
    """Before a run (the Copper view) the row draws the copper's edges over
    its fill too, and its eye hides them."""
    import numpy as np

    w, v = window, window.view
    assert w.analysis is None
    gl = v.viewer
    drawn = []
    gl.set_outlines = lambda pos, col, relief=None: drawn.append(col)
    near_black = np.array([0.08, 0.08, 0.08, 1.0], np.float32)
    p = w.features_panel
    try:
        v._draw_outlines(0.0)
        assert np.isclose(drawn[-1], near_black).all(axis=1).sum() > 0
        _eye(p, "Copper outline").setVisibleState(False)
        v._draw_outlines(0.0)
        assert not np.isclose(drawn[-1], near_black).all(axis=1).any()
    finally:
        del gl.set_outlines
        _eye(p, "Copper outline").setVisibleState(True)


def test_pads_and_designators_draw_and_follow_the_layers(window):
    from fyta.viewer.features import BOTTOM, TOP

    w, v = window, window.view
    p = w.features_panel
    gl = v.viewer
    before = gl._n_ovl_vertices
    eye = _eye(p, "Pads")
    eye.setVisibleState(True)
    assert v.feature_styles[("pads", TOP)].vis == "on"
    assert gl._n_ovl_vertices > before                 # solid pads in the fill batch
    # Following the layers: hiding the top copper hides the top pads only.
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
    eye.setVisibleState(False)
    assert gl._n_ovl_vertices == before
    # Designators: printed geometry in the fill batch (not screen labels),
    # faded by the row's transparency.
    d_eye = _eye(p, "Designators")
    d_eye.setVisibleState(True)
    assert gl._n_ovl_vertices > before and not gl._overlay_labels

    def designator_alphas():
        return {st.alpha for key, _side, _mesh, st in v._feature_runs() if key == "designators"}

    assert designator_alphas() == {1.0}
    p.st["designators"]["both"]["alpha_step"] = 2
    p.changed.emit()
    assert designator_alphas() and max(designator_alphas()) < 1.0
    # A merged row's bottom side takes the bottom colour.
    assert v.feature_styles[("designators", BOTTOM)].rgb != v.feature_styles[
        ("designators", TOP)].rgb
    p.st["designators"]["both"]["alpha_step"] = 0
    d_eye.setVisibleState(False)
    assert gl._n_ovl_vertices == before


def test_split_and_state_saved(window):
    from fyta.viewer.features import BOTTOM, ON, TOP
    from fyta.viewer.features_panel import FEATURES_KEY, FeaturesPanel

    w = window
    p = w.features_panel
    p._on_split("pads", True)
    p.st["pads"][TOP]["vis"] = ON
    p.changed.emit()
    st = w.view.feature_styles
    assert st[("pads", TOP)].vis == ON and st[("pads", BOTTOM)].vis is None
    saved = w.project.viewer_settings[FEATURES_KEY]
    assert saved["rows"]["pads"]["split"] is True
    assert saved["rows"]["pads"][TOP]["vis"] == ON
    # A fresh panel restores it.
    q = FeaturesPanel()
    q.set_board(w.features, has_outline=True)
    q.set_state(saved)
    assert q.styles()[("pads", TOP)].vis == ON
    # A project saved with the two eyes: either one's state is on.
    q.reset_state()
    q.set_barrels({"through": 1}, 0, 0)
    q.set_state({"rows": {"pads": {"both": {"vis": "all"}},
                          "designators": {"both": {"vis": "layers"}},
                          "vias": {"both": {"vis": None}, "kinds": {"through": "all"}}}})
    old = q.styles()
    assert old[("pads", TOP)].vis == ON and old[("designators", TOP)].vis == ON
    assert old[("vias", "through")].vis == ON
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
    _eye(p, "Added by scenario (4)").setVisibleState(False)
    qapp.processEvents()
    st = p.styles()
    assert st[("vias", ADDED)].vis is None and st[("vias", "through")].vis == "on"
    assert _eye(p, "Vias").isPartialState()               # its sub-rows differ
    # Back like the rest: the sub-row folds into the Vias row's state again.
    _eye(p, "Added by scenario (4)").setVisibleState(True)
    qapp.processEvents()
    assert p.st["vias"]["kinds"] == {}
    p._toggle_kinds()
    p.set_barrels(*window.view.barrel_counts())
    qapp.processEvents()
    assert not any(t.startswith("Added by scenario") for t in _labels(p))
