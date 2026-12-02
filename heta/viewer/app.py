# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/viewer/app.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
"""Application entry point: ``python HETA.py gui [DESIGN]``."""
from __future__ import annotations

import sys
from pathlib import Path


def main(design: Path | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    from heta.viewer.fypa_copies.gl_mesh_viewer import _install_default_surface_format
    from heta.viewer.fypa_copies.theme import apply_app_theme, load_saved_theme_mode
    from heta.viewer.window import HetaWindow

    _install_default_surface_format()
    # Before any window: Windows then shows HETA's icon in the taskbar, not
    # python.exe's (FYPA's AppUserModelID approach).
    from heta.viewer.assets import _set_windows_app_user_model_id, load_app_icon
    _set_windows_app_user_model_id()
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    app.setApplicationName("HETA")
    # Closing the last window returns to the launcher; File > Exit quits.
    from heta.viewer.launcher import RETURN_PROPERTY
    app.setProperty(RETURN_PROPERTY, True)
    apply_app_theme(app, load_saved_theme_mode())
    icon = load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    if design is None:
        # No design: the launcher, as FYPA starts.
        from heta.viewer.launcher import LauncherWindow
        launcher = LauncherWindow()
        launcher.show()
        return app.exec()
    win = HetaWindow()
    win.show()
    win.open_design(design)
    return app.exec()
