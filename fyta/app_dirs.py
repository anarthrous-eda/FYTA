# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/app_dirs.py, from the
# feature/velopack-installer working tree based on commit 31298a6, with
# FYTA's folder names.
# AGPL-3.0-or-later; see NOTICE.
"""Where FYTA keeps the files it writes for itself.

A packaged FYTA must write nothing into its own program folder: an installer
such as Velopack swaps that whole folder for the new version on every update,
and Program Files is read-only anyway. Only the standard library is imported
here.
"""
from __future__ import annotations

import os
from pathlib import Path


def user_data_dir() -> Path:
    """FYTA's own per-user folder: ``%LOCALAPPDATA%\\FYTA`` on Windows,
    ``~/.cache/FYTA`` elsewhere. Its ``cache`` holds the extract, copper and
    solve caches and ``ExampleDesigns`` the user's copies of the examples. It
    is not the folder an installer puts the program in.
    """
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "FYTA"
