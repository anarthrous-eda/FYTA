"""Help tips (fyta.viewer.help_tips) and their toast card (ToastBar.tip), off
screen: the card's width against a status card's, Don't show again and Undo,
Hide all tips and its question, and Settings > Help tips."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

LONG = ("Editor mode: click a part to give it a power and a package, or drag a "
        "rectangle to place a part. Press Run (F5) when done.")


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


@pytest.fixture(autouse=True)
def _fresh_tips(qapp):
    """Tips on and none hidden before each test."""
    from fyta.viewer import prefs
    prefs.save_help_tips(True)
    prefs.save_hidden_tips([])
    yield


def _make_window():
    """What help_tips needs of a window: its toasts, and a count of the
    times it was told the tip settings changed."""
    from PySide6.QtWidgets import QMainWindow, QWidget

    from fyta.viewer.fypa_copies.toast import ToastBar

    class Window(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setCentralWidget(QWidget())
            self.resize(1000, 700)
            self.bar = ToastBar(self)
            self.changed = 0

        def statusBar(self):  # noqa: N802 - Qt override
            return self.bar

        def help_tips_changed(self) -> None:
            self.changed += 1

    w = Window()
    w.show()
    return w


@pytest.fixture
def win(qapp):
    w = _make_window()
    yield w
    w.bar.close_tips()
    w.close()


def _answer_hide_all(monkeypatch, button_text: str | None) -> list:
    """Answer the "Turn off all help tips?" box with the button showing
    *button_text* (None: Cancel). Returns the boxes asked."""
    from PySide6.QtWidgets import QMessageBox
    asked = []

    def answer(box):
        asked.append(box.text())
        for b in box.buttons():
            if (b.text() == button_text if button_text is not None
                    else box.buttonRole(b) == QMessageBox.ButtonRole.RejectRole):
                b.click()
                break
        return 0
    monkeypatch.setattr(QMessageBox, "exec", answer)
    return asked


def test_a_collected_toast_bar_ignores_its_windows_events(win):
    """Garbage collection can take a closed window's toast bar's attributes
    while Qt is still sending the window events: the bar lets them pass."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    bar = win.bar
    kept = dict(vars(bar))
    vars(bar).clear()
    try:
        for kind in (QEvent.Type.LayoutRequest, QEvent.Type.ChildRemoved):
            assert bar.eventFilter(win, QEvent(kind)) is False
        QApplication.sendEvent(win, QEvent(QEvent.Type.LayoutRequest))
    finally:
        vars(bar).update(kept)
    # With them back, a resize still moves the card to the corner.
    bar.showMessage("Saved")
    x = bar._status.x()
    win.resize(win.width() + 200, win.height())
    QApplication.processEvents()
    assert bar._status.x() == x + 200


# --- the card --------------------------------------------------------------------

def test_tip_card_as_wide_as_a_status_card(win):
    """A long tip is exactly as wide as a status card with the same text;
    the status card's width is the one it always had."""
    from fyta.viewer.fypa_copies.toast import _MARGIN_L, card_width
    bar = win.bar
    for text in (LONG, "Opened a design: 4 layers, 12 parts, 3 with a power", "Saved"):
        bar.showMessage(text)
        assert bar._status.width() == card_width(bar._status.label.fontMetrics(), text)
    bar.showMessage(LONG)
    card = bar.tip("t", LONG)
    need = card.actions.sizeHint().width() + 2 * _MARGIN_L + 2
    assert card.width() == max(bar._status.width(), need)
    if need <= bar._status.width():      # real fonts: always, for a long tip
        assert card.width() == bar._status.width()
    # Stacked above the status card, right edges lined up.
    assert card.geometry().right() == bar._status.geometry().right()
    assert card.geometry().bottom() < bar._status.geometry().top()


def test_tip_key_shows_once(win):
    bar = win.bar
    a = bar.tip("a", "First tip")
    bar.tip("b", "Second tip")
    again = bar.tip("a", "First tip, reworded")
    assert again is a
    assert [c.key for c in bar.tips()] == ["b", "a"]     # moved to the top
    assert a.body.text() == "First tip, reworded"
    a.got_btn.click()
    assert [c.key for c in bar.tips()] == ["b"]


def test_tip_waits_under_the_mouse(win):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QEnterEvent
    card = win.bar.tip("a", "A tip", 20000)
    assert card.timer.isActive()
    card.enterEvent(QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
    assert not card.timer.isActive()
    card.leaveEvent(QEvent(QEvent.Type.Leave))
    assert card.timer.isActive() and card.timer.remainingTime() > 15000


# --- hiding ----------------------------------------------------------------------

def test_dont_show_again_and_undo(win):
    from fyta.viewer import help_tips as ht
    from fyta.viewer import prefs
    from fyta.viewer.fypa_copies.toast import UNDO_TIMEOUT_MS
    assert ht.show_tip(win, "editor_mode")
    card = win.bar.tips()[0]
    assert card.body.text() == ht.TIPS["editor_mode"].text
    full = card.width()
    card.hide_btn.click()
    assert card.hidden and card.isVisible()
    assert card.undo_part.isVisible() and not card.tip_part.isVisible()
    assert card.undo_label.text() == "Tip hidden."
    assert card.width() < full
    assert card.timer.interval() == UNDO_TIMEOUT_MS
    assert prefs.load_hidden_tips() == ["editor_mode"]
    assert win.changed == 1
    assert not ht.show_tip(win, "editor_mode")       # hidden: not shown again
    card.undo_btn.click()
    assert not card.hidden and card.tip_part.isVisible() and card.width() == full
    assert prefs.load_hidden_tips() == []
    assert win.changed == 2


def test_hide_all_asks(win, monkeypatch):
    from fyta.viewer import help_tips as ht
    from fyta.viewer import prefs
    ht.show_tip(win, "editor_mode")
    ht.show_tip(win, "parts_powers")
    asked = _answer_hide_all(monkeypatch, None)          # Cancel
    win.bar.tips()[0].hide_all_btn.click()
    assert asked == ["Turn off all help tips?"]
    assert prefs.load_help_tips() and len(win.bar.tips()) == 2
    asked = _answer_hide_all(monkeypatch, "Turn off tips")
    win.bar.tips()[0].hide_all_btn.click()
    assert asked == ["Turn off all help tips?"]
    assert not prefs.load_help_tips()
    assert win.bar.tips() == []
    assert not ht.show_tip(win, "contacts")              # off: none shows


def test_hidden_keys_kept_in_order(qapp):
    from fyta.viewer import help_tips as ht
    from fyta.viewer import prefs
    prefs.save_hidden_tips(["contacts", "from_a_newer_version", "editor_mode", "contacts"])
    assert prefs.load_hidden_tips() == ["contacts", "from_a_newer_version", "editor_mode"]
    assert ht.hidden_tips() == ["editor_mode", "contacts"]     # known ones, TIPS order


def test_shared_in_settings_file(qapp):
    from fyta.viewer import settings_file as sf
    assert sf.current_settings()["help_tips"] == {"show": True}


# --- in the window ---------------------------------------------------------------

def test_settings_page_and_routes(qapp, monkeypatch):
    """Settings > Help tips lists the hidden tips with Show again, says how
    tips are set beside its name, and turns them off and on; the setup
    chooser's manual route shows its tip."""
    from fyta.viewer import prefs
    from fyta.viewer.setup_chooser import ROUTE_BOARD, ROUTE_MANUAL, run_setup_route
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    try:
        tab = w.settings_tab
        from fyta.viewer.page_list import STATUS_ROLE

        def status() -> str:
            return tab.pages.item(tab.page_keys().index("tips")).data(STATUS_ROLE)
        assert w.help_tips_switch.isChecked()
        assert w.hidden_tips_title.text() == "Hidden tips"
        assert not w.show_all_tips_btn.isEnabled()

        run_setup_route(w, ROUTE_MANUAL)
        card = w.statusBar().tips()[-1]
        assert card.key == "parts_powers"
        card.hide_btn.click()
        assert w.hidden_tips_title.text() == "Hidden tips (1)"
        assert w.show_all_tips_btn.isEnabled()
        assert status() == "on, 1 hidden"
        again = w.hidden_tips_box.findChild(type(w.show_all_tips_btn), "showTip_parts_powers")
        assert again is not None
        again.click()
        qapp.processEvents()
        assert prefs.load_hidden_tips() == []
        assert w.hidden_tips_title.text() == "Hidden tips"

        prefs.save_hidden_tips(["editor_mode", "contacts"])
        w.help_tips_changed()
        assert w.hidden_tips_title.text() == "Hidden tips (2)"
        w.show_all_tips_btn.click()
        qapp.processEvents()
        assert prefs.load_hidden_tips() == []

        if w.editor_act.isChecked():
            w.editor_act.setChecked(False)
        monkeypatch.setattr(w.editor_act, "setChecked", lambda _on: None)
        run_setup_route(w, ROUTE_BOARD)
        assert any(c.key == "editor_mode" for c in w.statusBar().tips())
        w.help_tips_switch.click()                       # off: the tips close
        assert not prefs.load_help_tips()
        assert w.statusBar().tips() == []
        assert status() == "off"
        w.help_tips_switch.click()
        assert prefs.load_help_tips()
    finally:
        w.close()
