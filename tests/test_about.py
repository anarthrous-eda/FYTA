"""Help > About FYTA: the main window and the launcher show the same box, and
it names the altium_monkey release FYTA reads Altium designs with."""
from __future__ import annotations

import tomllib
from pathlib import Path

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu

from fyta import __version__
from fyta.viewer import about


def _pinned_altium_monkey() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    (dep,) = [d for d in deps if d.startswith("altium-monkey")]
    name, _, pinned = dep.partition("==")
    assert pinned, "altium-monkey must be pinned to one release (==)"
    return pinned.strip()


def test_installed_altium_monkey_is_the_pinned_release():
    assert about.altium_monkey_version() == _pinned_altium_monkey()


def test_about_text_names_fyta_and_altium_monkey_versions():
    text = about.about_text()
    assert __version__ in text
    assert f"altium_monkey {_pinned_altium_monkey()}" in text


def _help_menu(window) -> QMenu:
    (menu,) = [m for m in window.menuBar().findChildren(QMenu) if m.title() == "&Help"]
    return menu


def test_launcher_help_menu_has_updates_and_about(monkeypatch):
    QApplication.instance() or QApplication([])
    from fyta.viewer import launcher
    shown = []
    monkeypatch.setattr(about, "show_about", lambda parent: shown.append(parent))
    lw = launcher.LauncherWindow()
    acts = [a for a in _help_menu(lw).actions() if not a.isSeparator()]
    assert [a.text() for a in acts] == ["Check for &updates…", "&About FYTA"]
    acts[1].trigger()
    assert shown == [lw]
    lw.close()


def test_window_about_shows_shared_box(monkeypatch):
    QApplication.instance() or QApplication([])
    from fyta.viewer.window import FytaWindow
    shown = []
    monkeypatch.setattr(about, "show_about", lambda parent: shown.append(parent))
    w = FytaWindow()
    (act,) = [a for a in _help_menu(w).actions() if a.text() == "&About FYTA"]
    assert isinstance(act, QAction)
    act.trigger()
    assert shown == [w]
    w.close()
