"""Small parts into the spread power: Import Part Data's small-parts rule
(:func:`fyta.importers.part_data.mark_small`, :func:`spread_after`) gives a
part under the figure no power and adds its power to the spread power, with
each part's share kept so importing again does not count it twice; and the
review's notes kept readable on a large sheet."""
from __future__ import annotations

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fyta.importers import part_data as pd  # noqa: E402
from fyta.importers.tables import parse_text  # noqa: E402
from fyta.parts import PartSetup, resolve_part  # noqa: E402
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN  # noqa: E402

NETS = ("+3V3", "+5V", "GND")
SHEET = ("Designator,Rail,Voltage (V),Current (A)\n"
         "U1,+3V3,3.3,0.5\n"          # 1.65 W
         "FB1,+3V3,0.001,0.068\n"     # 68 µW
         "R7,+5V,5,0.001\n")          # 5 mW


def _plan(setups=None, text=SHEET):
    setups = setups or {}
    table = parse_text(text)
    cmap = pd.detect(table, nets=NETS)
    parts = [resolve_part(n, "R_0603", "top", True, {}, PartSetup.from_dict(setups.get(n)))
             for n in ("U1", "FB1", "R7")]
    return pd.plan(pd.extract(table, cmap), parts, setups, nets=NETS)


def _apply(plan, setups=None, spread=0.0, shares=None):
    out, _n = pd.apply(setups or {}, plan)
    return out, *pd.spread_after(plan, spread, shares or {})


def test_rule_gives_small_parts_no_power_and_spreads_it():
    plan = _plan()
    small = pd.mark_small(plan, 0.01)
    assert sorted(pp.designator for pp in small) == ["FB1", "R7"]
    by = {pp.designator: pp for pp in plan.parts}
    assert by["FB1"].power_after() == pytest.approx(68e-6)
    setups, spread, shares = _apply(plan)
    # Not applied to the parts at all: only U1 has a setup.
    assert set(setups) == {"U1"}
    assert spread == pytest.approx(68e-6 + 0.005)
    assert shares == {"FB1": pytest.approx(68e-6), "R7": pytest.approx(0.005)}
    # A lower figure: R7 is given its power.
    plan = _plan()
    assert [pp.designator for pp in pd.mark_small(plan, 0.001)] == ["FB1"]
    setups, spread, shares = _apply(plan)
    assert set(setups) == {"U1", "R7"} and set(shares) == {"FB1"}


def test_importing_again_replaces_each_parts_share():
    plan = _plan()
    pd.mark_small(plan, 0.01)
    setups, spread, shares = _apply(plan, spread=1.0)        # 1 W typed by the user
    assert spread == pytest.approx(1.0 + 68e-6 + 0.005)
    # The same sheet again: the same spread, not twice the small parts.
    again = _plan(setups)
    pd.mark_small(again, 0.01)
    _s, spread2, shares2 = _apply(again, setups, spread, shares)
    assert spread2 == pytest.approx(spread) and shares2 == shares
    # R7 now draws more: it gets its power and its share comes out of the spread.
    plan = _plan(setups, SHEET.replace("R7,+5V,5,0.001", "R7,+5V,5,0.1"))
    pd.mark_small(plan, 0.01)
    out, spread3, shares3 = _apply(plan, setups, spread, shares)
    assert spread3 == pytest.approx(1.0 + 68e-6) and set(shares3) == {"FB1"}
    assert PartSetup.from_dict(out["R7"]).power_w is None        # its rails: sinks mode
    assert PartSetup.from_dict(out["R7"]).sinks
    # A sheet that does not give FB1 a power leaves its share alone.
    only_u1 = "Designator,Rail,Voltage (V),Current (A)\nU1,+3V3,3.3,0.5\n"
    plan = _plan(out, only_u1)
    pd.mark_small(plan, 0.01)
    _s, spread4, shares4 = _apply(plan, out, spread3, shares3)
    assert spread4 is None and shares4 == shares3


def test_a_part_with_a_power_loses_it_into_the_spread():
    setups = {"FB1": {"power_w": 0.2}}
    plan = _plan(setups)
    pd.mark_small(plan, 0.01)
    by = {pp.designator: pp for pp in plan.parts}
    assert by["FB1"].had_power and by["FB1"].writes()
    out, spread, _shares = _apply(plan, setups)
    assert "FB1" not in out                                  # nothing left on it
    assert spread == pytest.approx(68e-6 + 0.005)


def test_settings_keep_the_shares():
    from fyta.settings import ThermalSettings
    s = ThermalSettings.from_dict({"spread_power_w": 1.0,
                                   "spread_parts": {"FB1": 0.001, "R7": "x", "R8": -1}})
    assert s.spread_parts == {"FB1": 0.001} and s.spread_parts_w == pytest.approx(0.001)
    assert ThermalSettings.from_dict(s.to_dict()) == s


def test_many_doubled_rails_are_one_note():
    rows = "".join(f"U{i},+3V3,3.3,0.1\nU{i},+3V3,3.3,0.1\n" for i in range(12))
    table = parse_text("Designator,Rail,Voltage (V),Current (A)\n" + rows)
    data = pd.extract(table, pd.detect(table, nets=NETS))
    (note,) = data.notes
    assert note.startswith("12 rails are on more than one row") and "and 4 more" in note
    few = parse_text("Designator,Rail,Voltage (V),Current (A)\nU1,+3V3,3.3,0.1\n"
                     "U1,+3V3,3.3,0.1\n")
    (note,) = pd.extract(few, pd.detect(few, nets=NETS)).notes
    assert note.startswith("U1: +3V3 is on rows")


# --- the window ---------------------------------------------------------------------------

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


def test_review_rule_and_parts_tab(window, tmp_path):
    from PySide6.QtWidgets import QPlainTextEdit

    from fyta.viewer.prefs import load_small_parts
    w = window
    w.project.parts = {}
    w._on_parts_changed()
    f = tmp_path / "p.csv"
    f.write_text("Designator,Rail,Voltage (V),Current (A)\nU1,+5V,5,0.2\nU2,+5V,5,0.0001\n"
                 "U2,+5V,5,0.0001\nU9,+5V,5,1\n", encoding="utf-8")
    dlg = w.open_part_import(f, review=True)
    assert dlg.pages.currentIndex() == 1
    assert load_small_parts() == (True, 0.01) and dlg.small_on.isChecked()
    assert dlg.small_count.text() == "1 part, 1 mW"
    by = {pp.designator: pp for pp in dlg.plan.parts}
    assert by["U2"].to_spread and not by["U1"].to_spread
    # The notes sit in a small box that scrolls, one a line.
    assert isinstance(dlg.plan_notes, QPlainTextEdit) and dlg.plan_notes.isReadOnly()
    assert "U2: +5V is on rows" in dlg.plan_notes.toPlainText()
    # A lower figure, remembered: U2 stays a heat load.
    dlg.small_w.setText("0.5 mW")
    dlg._on_small_parts()
    assert load_small_parts() == (True, pytest.approx(0.0005))
    assert not {pp.designator: pp for pp in dlg.plan.parts}["U2"].to_spread
    dlg.small_w.setText("10 mW")
    dlg._on_small_parts()
    dlg.apply()
    # U2 is not given a power; its 1 mW is the spread power.
    assert "U2" not in w.project.parts
    ts = w.project.thermal_settings
    assert ts["spread_power_w"] == pytest.approx(0.001)
    assert ts["spread_parts"] == {"U2": pytest.approx(0.001)}
    spread = w.parts_tab.spread
    assert spread.power.text() == "0.001"
    assert spread.from_parts.text() == "includes 1 mW from 1 small part"
    assert spread.region.isEnabled()


def test_a_rail_drawn_from_and_fed_is_one_row_of_the_difference():
    """A driver's output row and its load's row under the driver's designator,
    on one net: the currents are not added as if both were fed."""
    text = ("Designator,Rail,Voltage (V),Current (A),Output\n"
            "U1,+3V3,3.3,0.2,\nU1,+5V,2,0.2,yes\nU1,+5V,2,0.2,\n")
    table = parse_text(text)
    data = pd.extract(table, pd.detect(table, nets=NETS))
    (u1,) = data.parts
    (r5,) = [rr for rr in u1.rails if rr.rail == "+5V"]
    assert r5.power.value == pytest.approx(0.0) and not r5.output.value
    assert any("both drawn from and fed" in n for n in data.notes)
    plan = pd.plan(data, [resolve_part("U1", "R_0603", "top", True, {}, PartSetup())],
                   {}, nets=NETS)
    assert plan.parts[0].rails_power == pytest.approx(0.66)


def test_a_negative_part_is_not_small_and_is_flagged():
    text = ("Designator,Rail,Voltage (V),Current (A),Output\n"
            "U1,+3V3,3.3,0.01,\nU1,+5V,5,0.2,yes\n")
    table = parse_text(text)
    plan = pd.plan(pd.extract(table, pd.detect(table, nets=NETS)),
                   [resolve_part("U1", "R_0603", "top", True, {}, PartSetup())], {},
                   nets=NETS)
    (pp,) = plan.parts
    assert pp.rails_power < 0
    assert pd.mark_small(plan, 0.01) == [] and not pp.to_spread
    assert any("feeds out more than it draws" in n for n in pp.notes)


def test_plural_and_watts():
    from fyta import display_units as du
    assert du.plural(1, "part") == "1 part" and du.plural(3, "part") == "3 parts"
    assert du.plural(0, "part") == "0 parts"
    assert du.watts(1.54) == "1.54 W" and du.watts(0.00684) == "6.84 mW"
    assert du.watts(6.845e-05) == "68.5 µW" and du.watts(0) == "0 W"
