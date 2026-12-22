"""A number typed outside a box's limits is refused aloud: the old value
comes back and a notice names the limit."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    from fyta.viewer.wheel_guard import install_wheel_guard
    app = QApplication.instance() or QApplication([])
    install_wheel_guard(app)
    return app


@pytest.fixture(autouse=True)
def _clear(qapp):
    from fyta.viewer.input_limits import hide_notice
    hide_notice()
    yield
    hide_notice()


def _box(kind: str, lo, hi, value, decimals=0, suffix="", tracking=False):
    from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox

    from fyta.viewer.unit_widgets import UnitSpinBox
    if kind == "int":
        s = QSpinBox()
    elif kind == "float":
        s = QDoubleSpinBox()
        s.setDecimals(decimals)
    else:
        s = UnitSpinBox(kind, lo, hi, 1, decimals)
    s.setRange(lo, hi)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(tracking)
    s.setValue(value)
    s.show()
    return s


def _type(s, text: str, enter: bool = True) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    s.selectAll()
    QTest.keyClicks(s, text)
    if enter:
        QTest.keyClick(s, Qt.Key.Key_Return)


@pytest.mark.parametrize("tracking", [False, True])
@pytest.mark.parametrize(("args", "typed", "says"), [
    (("temp", -60, 200, 30, 1), "300", "Maximum is 200 °C. Kept 30.0 °C."),
    (("temp", -60, 200, 30, 1), "-100", "Minimum is -60 °C. Kept 30.0 °C."),
    (("float", -400, 11000, 0, 0, " m"), "20000", "Maximum is 11000 m. Kept 0 m."),
    (("float", 0.01, 1, 0.9, 2), "5", "Maximum is 1. Kept 0.90."),
    (("float", 0.01, 1, 0.9, 2), "0", "Minimum is 0.01. Kept 0.90."),
    (("float", 0, 5000, 100, 0), "-50", "Minimum is 0. Kept 100."),
    (("int", 2, 400, 10), "500", "Maximum is 400. Kept 10."),
    (("int", 2, 400, 10), "1", "Minimum is 2. Kept 10."),
])
def test_refused_entry_keeps_the_old_value_and_says_why(qapp, args, typed, says, tracking):
    from fyta import display_units as du
    from fyta.viewer.input_limits import notice_text
    kind = du.TEMP if args[0] == "temp" else args[0]
    s = _box(kind, *args[1:], tracking=tracking)
    before, text = s.value(), s.text()
    _type(s, typed)
    assert (s.value(), s.text()) == (before, text)
    assert notice_text() == says
    s.close()


def test_entries_within_the_limits_are_taken_quietly(qapp):
    from fyta import display_units as du
    from fyta.viewer.input_limits import notice_text
    for args, typed, value in [((du.TEMP, -60, 200, 30, 1), "200", 200),
                               ((du.TEMP, -60, 200, 30, 1), "-60", -60),
                               (("float", -400, 11000, 0), "11000", 11000),
                               (("int", 2, 400, 10), "400", 400)]:
        s = _box(*args)
        _type(s, typed)
        assert s.value() == pytest.approx(value)
        assert notice_text() == ""
        s.close()


def test_the_limit_is_in_the_shown_units_and_can_be_typed(qapp):
    from fyta import display_units as du
    from fyta.viewer.input_limits import notice_text
    with du.using(distance=du.IMPERIAL):
        for lo, hi in ((0.3, 10), (0.001, 0.2), (0.1, 2.0)):
            for typed, side in (("99999", "Maximum"), ("0", "Minimum")):
                s = _box(du.LENGTH, lo, hi, (lo + hi) / 2, 2)
                _type(s, typed)
                said = notice_text()
                assert said.startswith(f"{side} is ") and " mil. Kept " in said
                figure = said.split(" is ")[1].split(" mil")[0]
                _type(s, figure)
                assert s.value() == pytest.approx(hi if side == "Maximum" else lo, rel=0.02)
                assert notice_text() == ""
                s.close()


def test_leaving_the_box_refuses_too(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication

    from fyta.viewer.input_limits import notice_text
    s = _box("int", 2, 400, 10, tracking=True)
    _type(s, "500", enter=False)
    QApplication.sendEvent(s, QFocusEvent(QEvent.Type.FocusOut))
    assert s.value() == 10 and notice_text().startswith("Maximum is 400")
    s.close()


def _two_boxes(qapp):
    from PySide6.QtWidgets import QPushButton, QSpinBox, QVBoxLayout, QWidget
    page = QWidget()
    lay = QVBoxLayout(page)
    s = QSpinBox()
    s.setRange(2, 400)
    s.setValue(10)
    other = QPushButton("Other")
    lay.addWidget(s)
    lay.addSpacing(120)             # clear of the notice under the box
    lay.addWidget(other)
    page.show()
    page.activateWindow()
    s.setFocus()
    qapp.processEvents()
    return page, s, other


def _click(widget) -> None:
    """A click through the window, as the mouse makes it: Qt moves the focus."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    win = widget.window()
    QTest.mouseClick(win.windowHandle(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier,
                     widget.mapTo(win, widget.rect().center()))


def test_a_click_elsewhere_closes_the_notice_and_still_acts(qapp):
    from fyta.viewer.input_limits import notice_text
    page, s, other = _two_boxes(qapp)
    clicks = []
    other.clicked.connect(lambda: clicks.append(1))
    _type(s, "500")
    qapp.processEvents()
    assert notice_text().startswith("Maximum is 400")
    _click(other)
    assert notice_text() == "" and clicks == [1]
    page.close()


def test_the_click_that_refuses_an_entry_leaves_its_notice_up(qapp):
    from fyta.viewer.input_limits import notice_text
    page, s, other = _two_boxes(qapp)
    if not s.hasFocus():
        pytest.skip("no keyboard focus on this platform")
    _type(s, "500", enter=False)
    _click(other)
    qapp.processEvents()
    assert s.value() == 10 and notice_text().startswith("Maximum is 400")
    _click(other)
    assert notice_text() == ""
    page.close()


def test_enter_on_a_refused_entry_leaves_the_dialog_open(qapp):
    from PySide6.QtWidgets import QDialog, QPushButton, QSpinBox, QVBoxLayout
    d = QDialog()
    lay = QVBoxLayout(d)
    s = QSpinBox()
    s.setRange(1, 20)
    lay.addWidget(s)
    ok = QPushButton("OK")
    ok.setDefault(True)
    ok.clicked.connect(d.accept)
    lay.addWidget(ok)
    d.show()
    _type(s, "50")
    assert d.isVisible() and s.value() == 1
    _type(s, "5")
    assert not d.isVisible() and s.value() == 5


def test_snap_grid_field_names_its_limit(qapp):
    from PySide6.QtWidgets import QLineEdit

    from fyta.viewer.input_limits import notice_text
    from fyta.viewer.snap_grid import MAX_PITCH_MM, GridControl, describe_pitch
    m = GridControl().menu()
    field = m.findChild(QLineEdit, "snapGridOther")
    field.setText("5000")
    field.returnPressed.emit()
    assert notice_text() == f"Maximum is {describe_pitch(MAX_PITCH_MM)}."
