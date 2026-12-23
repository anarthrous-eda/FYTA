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


def _nvidia_card() -> bool:
    """Whether this computer has an NVIDIA graphics card: its driver puts
    ``nvidia-smi`` on the path (Windows: System32; Linux: /usr/bin), and on
    Linux /proc/driver/nvidia. Quick, and nothing is started."""
    if shutil.which("nvidia-smi"):
        return True
    windir = os.environ.get("SystemRoot") or os.environ.get("windir")
    if windir and (Path(windir) / "System32" / "nvidia-smi.exe").is_file():
        return True
    return Path("/proc/driver/nvidia/version").is_file()


def _has_cupy() -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec("cupy") is not None
    except (ImportError, ValueError):
        return False


def _sync_venv_if_stale() -> None:
    """Bring the project's .venv up to date when a pull changed its dependencies,
    and give solved air the graphics card when there is one.

    ``uv run`` syncs before every run, but launching ``.venv\\Scripts\\python.exe
    FYTA.py`` directly (as VS Code's Run button does) skips that, so a pull that
    adds a dependency would fail with ModuleNotFoundError. A stamp file in the
    venv records the last sync; when pyproject.toml or uv.lock is newer, run
    ``uv sync --inexact`` (--inexact keeps opt-in extras and groups installed).
    On a computer with an NVIDIA card the sync takes the ``gpu`` extra (CuPy,
    with its CUDA libraries), and it is run once when that is not installed
    yet, so solved air uses the card by default (``air_device`` "auto") with
    nothing to install by hand; if it fails, the processor solves.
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
    stale = any(p.exists() and p.stat().st_mtime > stamp_time for p in sources)
    card = _nvidia_card()
    gave_up = venv / ".fyta-gpu-failed"  # a failed install is tried again only after a pull
    gpu_missing = card and not _has_cupy() and (stale or not gave_up.exists())
    if not stale and not gpu_missing:
        return
    cmd = [uv, "sync", "--inexact"] + (["--extra", "gpu"] if card else [])
    if gpu_missing:
        print("FYTA: an NVIDIA graphics card is here: installing its library for solved air "
              "(once; a few minutes)...", file=sys.stderr)
    else:
        print("FYTA: dependencies changed, running 'uv sync'...", file=sys.stderr)
    result = subprocess.run(cmd, cwd=root)
    if result.returncode == 0:
        stamp.touch()
        gave_up.unlink(missing_ok=True)
    elif gpu_missing and not stale:
        gave_up.touch()
        print("FYTA: the graphics card's library could not be installed; solved air runs on "
              "the processor. Run 'uv sync --extra gpu' by hand to see why.", file=sys.stderr)
        stamp.touch()
    else:
        print("FYTA: 'uv sync' failed; run it by hand to see why.", file=sys.stderr)


if __name__ == "__main__":
    # The current folder can be that of a design. Worker processes must not
    # import modules from it, nor Windows look there for uv. A FYTA started
    # from this one gets the settings too, so name this folder.
    os.environ["PYTHONSAFEPATH"] = "1"
    os.environ["NoDefaultCurrentDirectoryInExePath"] = "1"
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)

    _sync_venv_if_stale()

    from fyta.startup import keep_matplotlib_cache, load_behind_splash, opens_a_window

    # Before freeze_support(), so worker processes get it too.
    keep_matplotlib_cache()

    # Required on Windows when frozen with PyInstaller: worker processes
    # started with 'spawn' would otherwise re-enter main(). No-op in a dev
    # checkout and on POSIX.
    import multiprocessing

    multiprocessing.freeze_support()

    # An installed build is also started by its installer, to finish an
    # install, update or uninstall. Answer that before loading the program.
    # After freeze_support(), so solver worker processes never get here.
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        from fyta.updates import run_startup_hook

        run_startup_hook()

    if opens_a_window(sys.argv[1:]):
        load_behind_splash()

    from fyta.cli import main

    sys.exit(main())
