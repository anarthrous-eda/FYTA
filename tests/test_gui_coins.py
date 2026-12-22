"""Copper coins in the window, off screen on a copy of the KiCad internal test
design: the Conditions tab's Copper coins page, Place Copper Coin in editor
mode, a run with a coin (the board view's outline, 3D walls and readout, the
part's coin route) and a scenario's coin under a part."""
from __future__ import annotations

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
    from fyta.viewer.prefs import save_show_setup_chooser
    save_show_setup_chooser(False)
    yield app


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    from fyta.viewer.window import FytaWindow
    d = tmp_path_factory.mktemp("kicad")
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, d / f.name)
    w = FytaWindow()
    w.show()
    w.open_design(d / KICAD_INTERNAL_TEST_DESIGN.name)
    assert w.wait_loaded(120000)
    yield w
    w.editor._baseline = None
    w.close()


def test_coins_in_the_window(window):
    from fyta.coins import PRESS_FIT, Coin, coin_region
    from fyta.viewer.board_view import LEGEND_COIN
    w = window
    w.project.parts.setdefault("U1", {})["power_w"] = 0.5
    w.project.thermal_settings = {**w.project.thermal_settings, "mesh_max_area_mm2": 4.0}
    w.conditions_tab.fill()
    c = w.conditions_tab
    x0, y0, x1, y1 = w.outline.bounds

    # The page: add a coin, give it a rectangle and a press-fit bond.
    c._add_coin()
    assert c.coins.rowCount() == 1
    c.coins.item(0, 4).setText(f"{x0 + 2:g} {y0 + 2:g} {x0 + 6:g} {y0 + 5:g}")
    c.coins.item(0, 6).setText("Press-fit")
    coins = w.project.thermal_settings["coins"]
    assert coins[0]["rect"] == pytest.approx([x0 + 2, y0 + 2, x0 + 6, y0 + 5])
    assert coins[0]["bond"] == PRESS_FIT
    c.fill()
    assert c.coins.rowCount() == 1 and c.coins.item(0, 6).text() == "Press-fit"

    # An outline read from a layer keeps its polygon through the table.
    c._append_coins([{"name": "Drawn", "origin": "User.1",
                      "polygon": [[x0 + 8, y0 + 2], [x0 + 12, y0 + 2], [x0 + 10, y0 + 6]]}])
    coins = w.project.thermal_settings["coins"]
    assert len(coins) == 2 and len(coins[1]["polygon"]) == 3
    assert "outline from User.1" in c.coins.item(1, 4).text()
    c.coins.selectRow(1)
    c._remove_coin()
    assert len(w.project.thermal_settings["coins"]) == 1

    # Place Copper Coin: a rectangle dragged in editor mode.
    ed = w.editor
    ed.set_active(True)
    ed.coin_btn.setChecked(True)
    w._on_escape()
    assert not ed.coin_btn.isChecked() and ed.active
    ed.coin_btn.setChecked(True)
    ed._on_marquee(x0 + 10, y0 + 10, x0 + 14, y0 + 13, False, False)
    assert not ed.coin_btn.isChecked()
    coins = w.project.thermal_settings["coins"]
    assert len(coins) == 2 and coins[1]["name"] == "Coin 2"
    assert c.coins.rowCount() == 2
    ed.set_active(False)

    # A run: the coins on the board view, in 3D and in the readout.
    w._on_parts_changed()
    w.run()
    assert w.wait_solved(120000)
    a = w.analysis
    assert [r[0] for r in a.info.coin_regions] == ["Coin 1", "Coin 2"]
    v = w.view
    assert any(row.key == LEGEND_COIN for row in v.legend_rows())
    region = coin_region(w.board, Coin.from_dict(coins[1]))
    assert region is not None
    cx, cy = region.centroid.x, region.centroid.y
    assert v.coin_at(cx, cy) == ["copper coin Coin 2 (bonded)"]
    v.three_d = True
    pos, col = v.coin_walls(1.0)
    assert len(pos) and len(pos) == len(col) and col.shape[1] == 4
    v.three_d = False
    assert "coin" in a.part_rows[0].routes

    # A scenario's coin under a part.
    tab = w.scenarios_tab
    tab.new_scenario("Coin")
    tab.coin_part.setCurrentText("U1")
    tab._add_coin()
    s = tab.current()
    assert s is not None and s.coins and s.coins[0]["designator"] == "U1"
    assert tab.coin_list.count() == 1
    tab.coin_list.setCurrentRow(0)
    tab._remove_coin()
    assert not s.coins
    tab._delete()
    tab.select(None)


def test_a_scenario_has_its_own_coins(window):
    from fyta.scenarios import Scenario
    from fyta.viewer.board_view import COIN_RGB, MODE_SWIPE, _rgb
    from fyta.viewer.scenario_setup import changes
    w = window
    c, tab = w.conditions_tab, w.scenarios_tab
    saved = dict(w.project.thermal_settings)
    x0, y0, _x1, _y1 = w.outline.bounds
    w.project.parts.setdefault("U1", {})["power_w"] = 0.5
    w.project.thermal_settings = {**saved, "coins": [], "mesh_max_area_mm2": 4.0}
    c.fill()
    c._append_coins([{"name": "Design", "rect": [x0 + 2, y0 + 2, x0 + 4, y0 + 4]}])
    w._on_parts_changed()

    # One added under a part, on top of the design's.
    s = tab.new_scenario("Coin")
    assert not changes(w, s) and c.coins.rowCount() == 1
    tab.coin_part.setCurrentText("U1")
    tab._add_coin()
    assert [(i.tab, i.key, i.label) for i in changes(w, s)] == [
        ("Scenarios", "coins", "Copper coin")]

    # Swipe draws each run's own coins on its own side.
    tab.run()
    assert tab.wait(240)
    tab._compare_on_board()
    v = w.view
    assert v.mode == MODE_SWIPE
    drawn = {base: sum(colour == _rgb(COIN_RGB) for _p, colour, _z in
                       v._run_outlines(0.0, 0.0, 0.0, base=base)[1]) for base in (True, False)}
    assert drawn == {True: 1, False: 2}

    # The Conditions page edits the scenario's copy of the list, not the design's.
    c._add_coin()
    names = [layer.name for layer in w.board.stackup.copper]
    c.base_layer.setCurrentIndex(c.base_layer.findData(names[-1]))
    assert len(s.conditions["coins"]) == 2 and s.conditions["base_layer"] == names[-1]
    assert len(w.project.thermal_settings["coins"]) == 1
    assert not w.project.thermal_settings["base_layer"]
    assert "metal base " + names[-1] in s.changes()
    back = Scenario.from_dict(s.to_dict())
    assert back.coins == s.coins and back.conditions == s.conditions

    # The two lists share a name. Resetting one leaves the other.
    editor = w.setup_editor
    editor.refresh()
    editor.reset(next(i for i in editor.items if (i.tab, i.key) == ("Conditions", "coins")))
    assert "coins" not in s.conditions and len(s.coins) == 1 and c.coins.rowCount() == 1
    editor.reset(next(i for i in editor.items if (i.tab, i.key) == ("Scenarios", "coins")))
    assert not s.coins and tab.coin_list.count() == 0
    assert [i.key for i in changes(w, s)] == ["base_layer"]

    # Back on the design, its own coin and no metal base.
    tab.select(None)
    assert c.coins.rowCount() == 1 and c.base_layer.currentData() == ""
    tab.select(s.id)
    tab._delete()
    tab.select(None)
    w.project.thermal_settings = saved
    c.fill()


def test_a_metal_base_and_a_pedestal_in_the_window(window):
    from fyta.coins import KIND_PEDESTAL
    w = window
    saved = dict(w.project.thermal_settings)
    w.project.parts.setdefault("U1", {})["power_w"] = 0.5
    w.project.thermal_settings = {**saved, "coins": [], "mesh_max_area_mm2": 4.0}
    c = w.conditions_tab
    c.fill()
    names = [layer.name for layer in w.board.stackup.copper]
    assert [c.base_layer.itemData(i) for i in range(c.base_layer.count())] == ["", *names]
    c.base_layer.setCurrentIndex(c.base_layer.findData(names[-1]))
    c.base_metal.setCurrentIndex(c.base_metal.findData("Aluminium 5052-H32"))
    s = w.project.thermal_settings
    assert s["base_layer"] == names[-1] and s["base_metal"] == "Aluminium 5052-H32"

    x0, y0, _x1, _y1 = w.outline.bounds
    c._add_coin()
    c.coins.item(0, 4).setText(f"{x0 + 2:g} {y0 + 2:g} {x0 + 5:g} {y0 + 4:g}")
    c.coins.item(0, 8).setText("Pedestal")
    c.coins.item(0, 9).setText(names[0])
    coin = w.project.thermal_settings["coins"][0]
    assert coin["kind"] == KIND_PEDESTAL and coin["top"] == names[0]
    c.fill()
    assert c.coins.item(0, 8).text() == "Pedestal" and c.coins.item(0, 9).text() == names[0]
    assert c.base_layer.currentData() == names[-1]

    w._on_parts_changed()
    w.run()
    assert w.wait_solved(120000)
    regions = w.analysis.info.coin_regions
    assert [(r[0], r[3], r[4], r[5]) for r in regions] == [
        ("Coin 1", 0, len(names) - 1, KIND_PEDESTAL)]
    assert any(row.label == "Copper coin / pedestal" for row in w.view.legend_rows())
    assert any("Metal base:" in n for n in w.analysis.info.notes)
    w.project.thermal_settings = saved
    c.fill()
