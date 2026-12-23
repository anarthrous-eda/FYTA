# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/app.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# FYTA applies the same Segoe UI font in the launcher and board windows.
"""Application entry point: ``python FYTA.py gui [DESIGN]``."""
from __future__ import annotations

import sys
from pathlib import Path


def main(design: Path | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from fyta import splash
    from fyta.surface_format import _install_default_surface_format
    from fyta.viewer.fypa_copies.theme import apply_app_theme, load_saved_theme_mode

    _install_default_surface_format()
    # Before any window: Windows then shows FYTA's icon in the taskbar, not
    # python.exe's (FYPA's AppUserModelID approach).
    from fyta.viewer.assets import _set_windows_app_user_model_id, load_app_icon
    _set_windows_app_user_model_id()
    # The splash panel, when there is one, has already made it.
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
        splash.step("Opening the launcher", 0.9)
        launcher = LauncherWindow()
        launcher.show()
        splash.close()
        return app.exec()
    from fyta.viewer.window import FytaWindow
    splash.step("Opening the board window", 0.9)
    win = FytaWindow()
    win.show()
    splash.close()
    win.open_design(design)
    return app.exec()
