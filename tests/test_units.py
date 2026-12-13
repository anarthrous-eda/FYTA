"""Units: what numbers are shown and typed in (fyta.display_units), the
fields that follow them, the CLI's --units / --temp and the report."""
from __future__ import annotations

import os

import pytest

from fyta import display_units as du

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _metric_celsius():
    """Every test starts and ends in metric, °C (the setting is app-wide)."""
    du.set_units(du.METRIC, du.CELSIUS)
    yield
    du.set_units(du.METRIC, du.CELSIUS)


def test_metric_celsius_is_as_before():
    assert du.fmt(85.0, du.TEMP) == "85.0 °C"
    assert du.fmt(12.5, du.DTEMP) == "12.5 K"
    assert du.fmt(10.0, du.TRES, ".3g") == "10 °C/W"
    assert du.fmt(0.254, du.LENGTH, ".2f") == "0.25 mm"
    assert du.fmt_dims((200, 150, 60)) == "200 x 150 x 60 mm"
    assert du.fmt(0.035, du.THIN, ".4f") == "35.0 µm"
    assert du.unit(du.CONTACT_RES) == "K·cm²/W"


def test_absolute_temperature_has_the_offset_a_difference_has_not():
    with du.using(temperature=du.FAHRENHEIT):
        assert du.to_display(85.0, du.TEMP) == pytest.approx(185.0)
        assert du.to_display(20.0, du.DTEMP) == pytest.approx(36.0)
        assert du.to_display(10.0, du.TRES) == pytest.approx(18.0)
        assert du.unit(du.DTEMP) == "°F"
    with du.using(temperature=du.KELVIN):
        assert du.to_display(85.0, du.TEMP) == pytest.approx(358.15)
        assert du.to_display(20.0, du.DTEMP) == pytest.approx(20.0)
        assert du.unit(du.TRES) == "K/W"


def test_imperial_lengths_and_air():
    with du.using(du.IMPERIAL):
        assert du.fmt(0.254, du.LENGTH, ".2f") == "10 mil"        # 2 places of mm: 0 of mil
        assert du.fmt_dims((25.4, 50.8)) == "1 x 2 in"
        assert du.to_display(0.035, du.THIN) == pytest.approx(1.378, abs=1e-3)
        assert du.to_display(1.016, du.SPEED) == pytest.approx(200.0)       # LFM
        assert du.to_display(16.990108, du.FLOW) == pytest.approx(10.0)     # CFM
        assert du.to_display(249.08891, du.PRESSURE) == pytest.approx(1.0)  # inH2O
        assert du.unit(du.CONTACT_RES) == "K·in²/W"
    with du.using(du.IMPERIAL, du.FAHRENHEIT):
        assert du.to_display(6.4516 / 1.8, du.CONTACT_RES) == pytest.approx(1.0)


@pytest.mark.parametrize(("text", "kind", "si"), [
    ("10", du.LENGTH, 0.254), ("10mil", du.LENGTH, 0.254), ("0.5 in", du.LENGTH_BIG, 12.7),
    ("1oz", du.THIN, 0.035), ("35um", du.THIN, 0.035), ("1,5 mm", du.LENGTH, 1.5),
    ("77", du.TEMP, 25.0), ("25 °C", du.TEMP, 25.0), ("298.15K", du.TEMP, 25.0),
    ("9", du.DTEMP, 5.0), ("5 K", du.DTEMP, 5.0), ("18", du.TRES, 10.0),
    ("10 °C/W", du.TRES, 10.0), ("200 LFM", du.SPEED, 1.016), ("1 m/s", du.SPEED, 1.0),
    ("10 cfm", du.FLOW, 16.990108), ("100 Pa", du.PRESSURE, 100.0),
    ("1 K·cm²/W", du.CONTACT_RES, 1.0),
])
def test_typed_values_imperial_fahrenheit(text, kind, si):
    """A bare number is in the shown unit; a typed unit wins."""
    with du.using(du.IMPERIAL, du.FAHRENHEIT):
        assert du.parse(text, kind) == pytest.approx(si)


def test_not_a_value():
    for text, kind in (("", du.TEMP), ("-", du.TEMP), ("10 m", du.LENGTH),
                       ("5 Pa", du.TEMP), ("abc", du.SPEED)):
        assert du.try_parse(text, kind) is None
    with pytest.raises(ValueError):
        du.parse("10 furlongs", du.LENGTH)


def test_listeners_and_using():
    seen = []

    def hook() -> None:
        seen.append(du.current())

    du.add_listener(hook)
    try:
        with du.using(du.IMPERIAL, du.KELVIN):
            assert du.current() == du.Units(du.IMPERIAL, du.KELVIN)
        assert du.current() == du.Units(du.METRIC, du.CELSIUS)
        du.set_units(du.METRIC, du.CELSIUS)          # no change: no call
    finally:
        du.remove_listener(hook)
    assert seen == [du.Units(du.IMPERIAL, du.KELVIN), du.Units(du.METRIC, du.CELSIUS)]
    with pytest.raises(ValueError):
        du.set_units("cubits")


# --- fields ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_spin_box_holds_si_and_follows_the_units(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from fyta.viewer.unit_widgets import UnitSpinBox
    s = UnitSpinBox(du.LENGTH, 0.001, 0.2, 0.005, 3)
    s.setKeyboardTracking(False)
    s.setValue(0.025)
    assert s.text() == "0.025 mm"
    s.lineEdit().setText("1mil")
    QTest.keyClick(s, Qt.Key.Key_Return)
    assert s.value() == pytest.approx(0.0254)
    du.set_units(du.IMPERIAL)
    assert s.text() == "1.0 mil" and s.value() == pytest.approx(0.0254)
    # Enter on the shown (rounded) text keeps the value as held.
    du.set_units(du.METRIC)
    assert s.text() == "0.025 mm"
    QTest.keyClick(s, Qt.Key.Key_Return)
    assert s.value() == pytest.approx(0.0254)

    t = UnitSpinBox(du.TEMP, -60, 200, 1, 1)
    t.setValue(25.0)
    du.set_units(temperature=du.FAHRENHEIT)
    assert t.text() == "77.0 °F"
    t.lineEdit().setText("30 C")
    QTest.keyClick(t, Qt.Key.Key_Return)
    assert t.value() == pytest.approx(30.0) and t.text() == "86.0 °F"
    t.stepBy(1)                                    # a 2 °F step
    assert t.text() == "88.0 °F"


def test_line_edit_and_table_cell(qapp):
    from fyta.viewer.unit_widgets import UnitLineEdit, item_si, unit_item
    e = UnitLineEdit(du.TRES, "{unit} (blank: none)")
    e.set_si(12.345)
    assert e.si() == 12.345 and e.placeholderText() == "°C/W (blank: none)"
    du.set_units(temperature=du.FAHRENHEIT)
    assert e.text() == "22.22" and e.si() == 12.345          # exact, not the rounded text
    assert e.placeholderText() == "°F/W (blank: none)"
    e.setText("18")
    assert e.si() == pytest.approx(10.0)
    e.setText("")
    assert e.si() is None
    e.setText("hot")
    assert e.si_or_none() is None

    it = unit_item(25.0, du.TEMP)
    assert it.text() == "77" and item_si(it, du.TEMP) == 25.0
    it.setText("212")
    assert item_si(it, du.TEMP) == pytest.approx(100.0)


# --- command line and report ---------------------------------------------------

def test_cli_units_flags(capsys):
    from fyta.cli import main
    from tests.conftest import INTERNAL_TEST_DESIGN
    assert main(["summary", str(INTERNAL_TEST_DESIGN), "--units", "imperial"]) == 0
    out = capsys.readouterr().out
    assert "9.45 x 5.12 in" in out and "Top Layer          1.40 mil" in out
    assert du.current() == du.Units(du.IMPERIAL, du.CELSIUS)


def test_run_and_report_in_fahrenheit(tmp_path, capsys):
    from fyta.cli import main
    from tests.conftest import KICAD_INTERNAL_TEST_DESIGN
    code = main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--power", "U1=500mW", "--mesh-area", "4",
                 "--temp", "F", "--ambient", "77"])
    out = capsys.readouterr().out
    assert code == 0
    assert "ambient 77 °F" in out and "Temperatures in °F" in out

    from fyta.board import load_board
    from fyta.project_file import load_beside
    from fyta.report import build_report, write_report
    board = load_board(KICAD_INTERNAL_TEST_DESIGN)
    project = load_beside(KICAD_INTERNAL_TEST_DESIGN)
    project.parts["U1"] = {"power_w": 0.5}
    project.thermal_settings = {"mesh_max_area_mm2": 4.0}
    with du.using(du.IMPERIAL, du.FAHRENHEIT):
        report = build_report(board, project)
    assert report.units == (du.IMPERIAL, du.FAHRENHEIT)
    assert report.ambient_c == pytest.approx(25.0)          # the numbers stay SI
    # Rendered in its own units whatever is set now.
    html = (tmp_path / "r.html")
    write_report(report, html)
    text = html.read_text(encoding="utf-8")
    assert "Tj (°F)" in text and "Tj (°C)" not in text and "imperial, °F" in text
    assert "77 °F" in text
