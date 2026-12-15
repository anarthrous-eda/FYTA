"""Win32 window calls only reach real windows.

The offscreen platform (tests, CI) numbers its windows 1, 2, 3...: an id
like that passed to Win32 or COM as a window handle is undefined behaviour,
and timers left by one window could make those calls during a later test."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_offscreen_windows_make_no_native_calls(app, monkeypatch):
    if app.platformName() != "offscreen":
        pytest.skip("needs the offscreen platform")
    from fyta.viewer import assets, title_bar
    from fyta.viewer.title_bar import TitledWindow

    calls = []
    monkeypatch.setattr(assets, "_set_window_aumid", lambda w: calls.append("aumid"))
    monkeypatch.setattr(assets, "_force_native_window_icon", lambda w: calls.append("icon"))
    monkeypatch.setattr(title_bar, "_set_frame_colour", lambda *a, **k: calls.append("frame"))
    w = TitledWindow()
    try:
        w.show()
        assets.apply_window_icon(w)
        w.setPalette(w.palette())
        QTest.qWait(50)
        assert int(w.winId()) and w.windowHandle() is not None
        assert not assets.native_windows() and assets.native_hwnd(w) is None
        assert calls == []
    finally:
        w.close()
