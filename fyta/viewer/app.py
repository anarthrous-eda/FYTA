# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/app.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# FYTA applies the same Segoe UI font in the launcher and board windows.
# _load_behind is adapted from FYPA (github.com/anarthrous-eda/FYPA)
# fypa/viewer/app.py at commit e56d595.
"""Application entry point: ``python FYTA.py gui [DESIGN]``."""
from __future__ import annotations

import sys
from pathlib import Path


# Time for the launcher to draw itself before imports compete with it.
_LOAD_DELAY_MS = 50
_LOAD_POLL_MS = 50


def _load_behind(launcher) -> None:
    """Load the board window and the solver while *launcher* is already on
    screen."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    from fyta import startup

    def loaded() -> None:
        if startup.load_error is not None:
            QMessageBox.critical(
                launcher, "FYTA couldn't start",
                "Part of FYTA could not be loaded, so it can't open designs. "
                f"Reinstalling it may help.\n\n{startup.load_error}")
            launcher.close()

    timer = QTimer(launcher)
    timer.setInterval(_LOAD_POLL_MS)

    def poll() -> None:
        if not startup.still_loading():
            timer.stop()
            startup.finish_loading()

    timer.timeout.connect(poll)

    def start() -> None:
        startup.load_in_background(loaded)
        timer.start()

    QTimer.singleShot(_LOAD_DELAY_MS, launcher, start)


def main(design: Path | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from fyta.surface_format import _install_default_surface_format
    from fyta.viewer.fypa_copies.theme import apply_app_theme, load_saved_theme_mode

    _install_default_surface_format()
    # Before any window: Windows then shows FYTA's icon in the taskbar, not
    # python.exe's (FYPA's AppUserModelID approach).
    from fyta.viewer.assets import _set_windows_app_user_model_id, load_app_icon
    _set_windows_app_user_model_id()
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    app.setApplicationName("FYTA")
    from PySide6.QtGui import QFont
    app.setFont(QFont("Segoe UI", 9))
    # The wheel scrolls the page, not a hovered spin box or combo box.
    from fyta.viewer.wheel_guard import install_wheel_guard
    install_wheel_guard(app)
    # Preferences saved before the rename from HETA.
    from fyta.viewer.prefs import migrate_legacy_settings
    migrate_legacy_settings()
    apply_app_theme(app, load_saved_theme_mode())
    icon = load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    from fyta.viewer.update_ui import update_session
    update_session().start_automatic()
    if design is None:
        # No design: the launcher, as FYPA starts.
        from fyta.viewer.launcher import LauncherWindow
        launcher = LauncherWindow()
        launcher.show()
        _load_behind(launcher)
        return app.exec()
    from fyta.viewer.window import FytaWindow
    win = FytaWindow()
    win.show()
    win.open_design(design)
    return app.exec()
