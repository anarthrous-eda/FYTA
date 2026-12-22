# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/updates.py, from the
# feature/velopack-installer working tree based on commit 31298a6, with names
# changed for FYTA.
# AGPL-3.0-or-later; see NOTICE.
"""Check for, download and apply FYTA updates through Velopack.

Only a packaged Windows build that Velopack installed can update itself.
Everywhere else (a source checkout, a plain unzipped build, another system,
no ``velopack`` package) :class:`UpdatesUnavailable` says why, and FYTA runs
as before.

:func:`run_startup_hook` must run at the very start of every packaged launch,
after ``multiprocessing.freeze_support()``: Velopack's installer starts the
program with ``--veloapp-...`` arguments to finish an install, update or
uninstall, and the hook answers those and exits.

TRIAL: the :func:`trial_main` part at the end is a test driver for the
packaged program and is not meant to ship. Nothing here is connected to the
user interface yet.
"""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class UpdatesUnavailable(RuntimeError):
    """This copy of FYTA cannot update itself; the message says why."""


@dataclass(frozen=True)
class Update:
    """A newer version found by :func:`check`."""

    version: str
    full_size: int
    #: Sizes of the delta packages from the installed version; empty when
    #: only the full package can be used.
    delta_sizes: tuple[int, ...]
    notes: str
    #: Velopack's own object, handed back to it by download and apply.
    info: Any = field(repr=False, compare=False)


def is_packaged_windows() -> bool:
    return sys.platform == "win32" and bool(getattr(sys, "frozen", False))


def run_startup_hook() -> None:
    """Answer Velopack's installer calls. Does nothing outside a packaged
    Windows build or without the ``velopack`` package.

    A downloaded update is never applied just because FYTA was started: the
    user is to choose when.
    """
    if not is_packaged_windows():
        return
    try:
        import velopack
    except ImportError:
        return
    velopack.App().set_auto_apply_on_startup(False).run()


def _manager(source: str) -> Any:
    if not is_packaged_windows():
        raise UpdatesUnavailable(
            "Only the installed Windows version of FYTA can update itself.")
    try:
        import velopack
    except ImportError as exc:
        raise UpdatesUnavailable(
            "This build of FYTA has no updater in it.") from exc
    try:
        return velopack.UpdateManager(source)
    except Exception as exc:  # velopack raises its own errors as RuntimeError
        raise UpdatesUnavailable(
            f"This copy of FYTA was not set up by its installer ({exc}).") from exc


def installed_version(source: str) -> str:
    """The installed version, as the installer knows it."""
    return str(_manager(source).get_current_version())


def check(source: str) -> Update | None:
    """The newest version at *source* (a feed folder or URL), or ``None``
    when the installed one is up to date."""
    info = _manager(source).check_for_updates()
    if info is None:
        return None
    target = info.TargetFullRelease
    return Update(version=target.Version, full_size=target.Size,
                  delta_sizes=tuple(d.Size for d in info.DeltasToTarget),
                  notes=target.NotesMarkdown, info=info)


def download(source: str, update: Update,
             progress: Callable[[int], None] | None = None) -> None:
    """Download *update*. *progress* gets a percentage, 0 to 100."""
    _manager(source).download_updates(update.info, progress)


def apply_after_exit(source: str, update: Update,
                     restart_args: Sequence[str] = ()) -> None:
    """Start the updater, which waits for this process to end, swaps the
    program folder and starts the new version with *restart_args*. The caller
    must then exit promptly."""
    _manager(source).wait_exit_then_apply_updates(
        update.info, silent=True, restart=True, restart_args=list(restart_args))


# --- TRIAL ONLY ---------------------------------------------------------------
# FYTA.exe --trial-update check  --out FILE --feed FOLDER
# FYTA.exe --trial-update apply  --out FILE --feed FOLDER
# FYTA.exe --trial-update report --out FILE
# FYTA.exe --trial-update example --out FILE
# The packaged program has no console, so each step appends one JSON line to
# FILE. After "apply" the new version is restarted with "report".

TRIAL_FLAG = "--trial-update"


def _trial_record(out: Path, event: str, **values: object) -> None:
    line = {"time": time.time(), "event": event, **values}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def trial_main(argv: Sequence[str]) -> int:
    """TRIAL ONLY: drive an update of the packaged program from a script."""
    import argparse
    import os

    parser = argparse.ArgumentParser(prog=f"FYTA {TRIAL_FLAG}")
    parser.add_argument("action", choices=("check", "apply", "report", "example"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feed")
    args = parser.parse_args(argv)
    out: Path = args.out
    try:
        from fyta import __version__
        from fyta.board import _writable_cache_root
        _trial_record(out, "running", action=args.action, version=__version__,
                      pid=os.getpid(), exe=sys.executable,
                      cache=str(_writable_cache_root()))
        if args.action == "report":
            return 0
        if args.action == "example":        # as the launcher's example menu does
            from fyta.examples import example_designs, working_copy
            _trial_record(out, "examples", opened=[
                [str(p), str(working_copy(p))] for _label, p, _desc in example_designs()])
            return 0
        if not args.feed:
            raise ValueError("--feed is needed")
        start = time.perf_counter()
        update = check(args.feed)
        _trial_record(out, "checked", installed=installed_version(args.feed),
                      seconds=time.perf_counter() - start,
                      found=update and update.version,
                      full_size=update and update.full_size,
                      delta_sizes=update and update.delta_sizes)
        if update is None or args.action == "check":
            return 0
        start = time.perf_counter()
        steps: list[int] = []
        download(args.feed, update, steps.append)
        _trial_record(out, "downloaded", seconds=time.perf_counter() - start,
                      progress=steps[:3] + steps[-3:])
        apply_after_exit(args.feed, update,
                         [TRIAL_FLAG, "report", "--out", str(out)])
        _trial_record(out, "apply-started")
        return 0
    except Exception as exc:  # noqa: BLE001 - the file is the only output
        _trial_record(out, "error", error=f"{type(exc).__name__}: {exc}")
        return 1
