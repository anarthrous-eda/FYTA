#!/usr/bin/env python3
"""FYTA launcher shim.

The implementation lives in the :mod:`fyta` package; see ``fyta/cli.py``.
This shim stays at the repository root so ``python FYTA.py <subcommand> ...``
and a later PyInstaller build have one fixed entry point, as FYPA.py does.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _sync_venv_if_stale() -> None:
    """Bring the project's .venv up to date when a pull changed its dependencies.

    ``uv run`` syncs before every run, but launching ``.venv\\Scripts\\python.exe
    FYTA.py`` directly (as VS Code's Run button does) skips that, so a pull that
    adds a dependency would fail with ModuleNotFoundError. A stamp file in the
    venv records the last sync; when pyproject.toml or uv.lock is newer, run
    ``uv sync --inexact`` (--inexact keeps opt-in extras and groups installed).
    Does nothing in a frozen build, outside the project's own .venv, or without uv.
    """
    if getattr(sys, "frozen", False):
        return
    root = Path(__file__).resolve().parent
    venv = root / ".venv"
    try:
        if not os.path.samefile(sys.prefix, venv):
            return
    except OSError:
        return
    uv = shutil.which("uv")
    if uv is None:
        return
    stamp = venv / ".fyta-synced"
    sources = [root / "pyproject.toml", root / "uv.lock"]
    try:
        stamp_time = stamp.stat().st_mtime
    except OSError:
        stamp_time = 0.0
    if all(not p.exists() or p.stat().st_mtime <= stamp_time for p in sources):
        return
    print("FYTA: dependencies changed, running 'uv sync'...", file=sys.stderr)
    result = subprocess.run([uv, "sync", "--inexact"], cwd=root)
    if result.returncode == 0:
        stamp.touch()
    else:
        print("FYTA: 'uv sync' failed; run it by hand to see why.", file=sys.stderr)


if __name__ == "__main__":
    _sync_venv_if_stale()

    # Required on Windows when frozen with PyInstaller: worker processes
    # started with 'spawn' would otherwise re-enter main(). No-op in a dev
    # checkout and on POSIX.
    import multiprocessing

    multiprocessing.freeze_support()

    from fyta.cli import main

    sys.exit(main())
