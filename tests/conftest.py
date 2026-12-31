# Copied from FYSA (github.com/anarthrous-eda/FYSA) tests/conftest.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
from __future__ import annotations

import gc
import os
import sys

# As fyta/__init__.py: one OpenBLAS thread (set before anything imports numpy).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# In parallel (pytest -n 4) one solver thread per worker: with a full set each,
# the workers' threads wait on one another and a run takes far longer. The
# tests marked `threads` are also run on their own, with every thread.
if "PYTEST_XDIST_WORKER" in os.environ:
    for _name in ("NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(_name, "1")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from fyta.board import Board, load_board  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
INTERNAL_TEST_DESIGN = REPO / "InternalTestDesigns" / "Altium" / "InternalTestDesign.PrjPcb"
KICAD_INTERNAL_TEST_DESIGN = REPO / "InternalTestDesigns" / "KiCad" / "KiCad_InternalTestDesign.kicad_pcb"


@pytest.fixture(scope="session", autouse=True)
def _delete_qt_windows_at_end():
    """Delete every window the tests left behind while Qt is still running.

    Closing a window only hides it, so a run ends with every window and
    dialog the tests made still alive (over a thousand widgets). Left to the
    interpreter's shutdown they are destroyed in no set order, around the
    QApplication's own teardown, and now and then that crashes the process
    after the last test has passed: pytest reports success, the exit code is
    not 0. Deleted here (deleteLater, not close: no Unsaved Changes box can
    open once the tests' dialog patches are gone) the shutdown has nothing
    of Qt's left to destroy."""
    yield
    _delete_windows()


@pytest.fixture(scope="module", autouse=True)
def _delete_qt_windows_of_the_file():
    """Delete the windows a test file leaves behind once its fixtures are done
    with them. Every board view filters the whole application's events and a
    theme change restyles every widget, so each window left alive slows all
    the tests after it. The input limit notice stays: it is one label that
    fyta.viewer.input_limits makes once and shows again."""
    yield
    limits = sys.modules.get("fyta.viewer.input_limits")
    _delete_windows([getattr(limits, "_notice", None)])


@pytest.fixture(autouse=True)
def _delete_qt_windows_of_the_test():
    """The same after each test, for the windows opened during it. Those of
    the file's shared fixtures are there before this one starts, so they stay."""
    before = _windows()
    yield
    limits = sys.modules.get("fyta.viewer.input_limits")
    keep = [*before, getattr(limits, "_notice", None)]
    if any(w not in keep for w in _windows()):
        _delete_windows(keep)


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item):
    """Carry out the deleteLater() calls of the test and its fixtures. They
    wait for an event loop to return to, and most tests never run one."""
    if "PySide6.QtWidgets" in sys.modules:
        _delete_now()


def _delete_now() -> None:
    from PySide6.QtCore import QCoreApplication, QEvent
    if QCoreApplication.instance() is not None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _windows() -> list:
    """The windows there are now."""
    if "PySide6.QtWidgets" not in sys.modules:
        return []
    from PySide6.QtWidgets import QApplication
    if QApplication.instance() is None:
        return []
    # Qt also lists owned popups as top-level widgets. Let their owners
    # destroy them, since deleting a tool button's menu first can crash Qt.
    return [w for w in QApplication.topLevelWidgets() if w.parentWidget() is None]


def _delete_windows(keep=()) -> None:
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for w in _windows():
        if w not in keep:
            w.deleteLater()
    _delete_now()
    app.processEvents()
    gc.collect()


@pytest.fixture(scope="session", autouse=True)
def _user_heatsinks_kept_apart(tmp_path_factory):
    """The user's own heatsinks (fyta.heatsinks.user_library) go to a
    temporary file, so a run neither reads nor writes the real one."""
    from fyta.heatsinks import USER_LIBRARY_ENV
    old = os.environ.get(USER_LIBRARY_ENV)
    os.environ[USER_LIBRARY_ENV] = str(tmp_path_factory.mktemp("user") / "heatsinks.json")
    yield
    if old is None:
        os.environ.pop(USER_LIBRARY_ENV, None)
    else:
        os.environ[USER_LIBRARY_ENV] = old


@pytest.fixture(scope="session")
def internal_test_design() -> Board:
    return load_board(INTERNAL_TEST_DESIGN, use_cache=False)


@pytest.fixture(scope="session")
def kicad_internal_test_design() -> Board:
    return load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
