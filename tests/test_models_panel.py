"""The sidebar's 3D models panel on its own, off screen: a collapsed group's rows
get their widgets only when it is expanded, their state is kept as data
meanwhile, and the same solids listed again keep their rows."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


BODIES = [f"U{i}" for i in range(1, 201)]
PARTS = [("model:lid", "lid", "solid", False), ("model:PCBA/U1", "PCBA/U1", "", True)]


@pytest.fixture
def panel(qapp):
    from fyta.viewer.models_panel import ModelsPanel
    p = ModelsPanel()
    p.set_items("box.step", PARTS, BODIES, ["HS1"])
    return p


def test_collapsed_rows_have_no_widgets_until_expanded(panel):
    from fyta.viewer.models_panel import G_BODIES, G_MODEL
    # Every row is listed; the model's rows (expanded) have widgets, the
    # bodies' (collapsed) not yet.
    assert {"body:U1", "body:U200", "sink:HS1", "model:lid"} <= set(panel._items)
    assert "model:lid" in panel._rows and G_BODIES in panel._rows
    assert "body:U1" not in panel._rows
    assert panel._items[G_MODEL].isExpanded()
    panel._items[G_BODIES].setExpanded(True)
    assert "body:U1" in panel._rows and "body:U200" in panel._rows


def test_state_held_while_rows_have_no_widgets(panel):
    from fyta.viewer.models_panel import G_BODIES
    seen = []
    panel.styleChanged.connect(lambda: seen.append(1))
    panel._isolate("body:U7")
    assert panel.hidden() >= {"body:U1", "model:lid", "sink:HS1"}
    assert "body:U7" not in panel.hidden()
    panel._on_transp(G_BODIES, 4)
    assert panel.alpha()["body:U3"] == pytest.approx(0.5)
    # The widgets made later show the state.
    panel._items[G_BODIES].setExpanded(True)
    assert not panel._rows["body:U1"].eye.isVisibleState()
    assert panel._rows["body:U7"].eye.isVisibleState()
    assert panel._rows["body:U3"].transp.step() == 4
    assert panel._rows[G_BODIES].eye.isPartialState()
    panel._isolate("body:U7")
    assert panel.hidden() == set()
    assert seen


def test_same_solids_keep_their_rows(panel):
    from fyta.viewer.models_panel import G_BODIES
    panel._items[G_BODIES].setExpanded(True)
    row, item = panel._rows["body:U5"], panel._items["body:U5"]
    panel.set_items("box.step", PARTS, BODIES, ["HS1"],
                    state={"hidden": ["body:U5"], "alpha": {}, "shown_replaced": []})
    assert panel._rows["body:U5"] is row and panel._items["body:U5"] is item
    assert panel.hidden() == {"body:U5"} and not row.eye.isVisibleState()
    # Another list rebuilds, keeping the state.
    panel.set_items("box.step", PARTS, BODIES[:10], ["HS1"])
    assert panel._items["body:U5"] is not item
    assert panel.hidden() == {"body:U5"}
