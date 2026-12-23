# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/startup.py at commit
# 1a288a7, with the steps and names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""What happens before :mod:`fyta.cli` is imported.

Everything FYTA needs is loaded before its first window opens, which takes a few
seconds, so :func:`load_behind_splash` does it behind a panel that says what is
being loaded (:mod:`fyta.splash`).

Nothing here may import numpy, the solver or the board window at module level.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from importlib import import_module

from fyta import splash
from fyta.app_dirs import user_data_dir

# What the pill says, how much is loaded by then (0 to 1), and what is imported.
_STEPS = (
    ("Loading the design readers", 0.1, "fyta.cli"),
    ("Loading the 2D and 3D viewer", 0.3, "fyta.viewer.fypa_copies.gl_mesh_viewer"),
    ("Loading the thermal solver", 0.45, "fyta.analysis"),
    ("Loading the board window", 0.7, "fyta.viewer.window"),
)


def keep_matplotlib_cache() -> None:
    """Let a packaged FYTA keep matplotlib's list of the installed fonts.

    PyInstaller gives matplotlib an empty temporary folder on every launch, so
    the first report of each session searched all the fonts again. matplotlib
    stores the paths of its own fonts relative to itself, so the list outlives
    an update. Call before matplotlib is first imported.
    """
    if getattr(sys, "frozen", False):
        os.environ["MPLCONFIGDIR"] = str(user_data_dir() / "matplotlib")


def opens_a_window(args: Sequence[str]) -> bool:
    """Whether FYTA started with these arguments (without the program's own
    name) opens a window: the launcher, or ``gui``. The other commands only
    print or write files."""
    if not args:
        return True
    if any(arg in ("-h", "--help", "--version") for arg in args):
        return False
    return next((arg for arg in args if not arg.startswith("-")), None) == "gui"


def load_behind_splash() -> None:
    """Show the splash panel and import the program behind it. The panel stays
    up until :func:`fyta.viewer.app.main` has opened a window."""
    splash.show("Starting FYTA")
    if not splash.is_open():
        return
    for text, done, module in _STEPS:
        splash.step(text, done)
        import_module(module)
