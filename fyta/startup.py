# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/startup.py at commit
# db028e9, with the log file left out and names changed for FYTA.
# AGPL-3.0-or-later; see NOTICE.
"""Open the launcher first, then load the board window and the solver behind it.

Those take most of a start-up, and the launcher needs neither. So
:func:`show_launcher` (``FYTA`` with no arguments) imports only what the
launcher is made of, and the rest is imported on a thread once it is up.
Whatever needs the rest calls :func:`finish_loading` first.

Nothing here may import numpy, the solver or the board window at module level.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from collections.abc import Callable

from fyta.app_dirs import user_data_dir

log = logging.getLogger(__name__)


def keep_matplotlib_cache() -> None:
    """Let a packaged FYTA keep matplotlib's list of the installed fonts.

    PyInstaller gives matplotlib an empty temporary folder on every launch, so
    the first report of each session searched all the fonts again. matplotlib
    stores the paths of its own fonts relative to itself, so the list outlives
    an update. Call before matplotlib is first imported.
    """
    if getattr(sys, "frozen", False):
        os.environ["MPLCONFIGDIR"] = str(user_data_dir() / "matplotlib")


_thread: threading.Thread | None = None
_on_loaded: Callable[[], None] | None = None
#: Why the rest could not be imported, if it could not.
load_error: Exception | None = None


def _load() -> None:
    global load_error
    try:
        import fyta.cli
        import fyta.viewer.window  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - shown by the launcher
        load_error = exc
        log.exception("Couldn't load the rest of FYTA.")


def load_in_background(on_loaded: Callable[[], None]) -> None:
    """Import the rest on a thread. *on_loaded* then runs once, on the thread
    that calls :func:`finish_loading`."""
    global _thread, _on_loaded
    _on_loaded = on_loaded
    # Not a daemon: see the end of show_launcher().
    _thread = threading.Thread(target=_load, name="FYTA start-up import")
    _thread.start()


def still_loading() -> bool:
    return _thread is not None and _thread.is_alive()


def finish_loading() -> None:
    """Return once the rest is imported. Call it (on the GUI thread) before
    anything that opens a design; does nothing when nothing is being loaded."""
    global _thread, _on_loaded
    if _thread is None:
        return
    if _thread.is_alive():
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            _thread.join()
        finally:
            QApplication.restoreOverrideCursor()
    _thread = None
    done, _on_loaded = _on_loaded, None
    if done is not None:
        done()


def show_launcher() -> int:
    """``FYTA`` with no arguments: the launcher."""
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    from fyta import log_buffer
    log_buffer.install()
    from fyta.viewer.app import main
    try:
        return main(None)
    finally:
        # Closed straight away: an import can't finish once Python has begun
        # to shut down. The window is already gone, so nobody waits for this.
        if _thread is not None:
            _thread.join()
