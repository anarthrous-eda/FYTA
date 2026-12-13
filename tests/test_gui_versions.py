"""File > Save Project As… / Save a Copy… / Save Package… in the window, off
screen, on a copy of the KiCad internal test design: a version keeps its own setup and
its own last run, opening a .fyta opens its design with it, and a package
opens from where it is unzipped."""
from __future__ import annotations

import os
import shutil
import zipfile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import KICAD_INTERNAL_TEST_DESIGN  # noqa: E402


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("qsettings")))
    app = QApplication.instance() or QApplication([])
    from fyta.viewer.prefs import save_show_setup_chooser
    save_show_setup_chooser(False)
    yield app


@pytest.fixture(autouse=True)
def _no_real_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    def refuse(box):
        raise AssertionError(f"a dialog opened in a test: {box.windowTitle()}: {box.text()}")
    monkeypatch.setattr(QMessageBox, "exec", refuse)


def _power(w, des: str, text: str) -> None:
    t = w.parts_tab.table
    for r in range(t.rowCount()):
        if t.item(r, 0) is not None and t.item(r, 0).text() == des:
            t.item(r, w.parts_tab.C_P).setText(text)
            return
    raise AssertionError(f"{des} not in the parts table")


def _opened(path, project_path=None):
    from fyta.viewer.window import FytaWindow
    w = FytaWindow()
    w.show()
    w.open_design(path, clean=False, project_path=project_path)
    assert w.wait_loaded(120000) and w.board is not None
    return w


def _closed(w):
    w.editor._baseline = None
    w.close()


def test_versions_keep_their_own_setup_and_run(qapp, tmp_path):
    from fyta.project_file import ProjectFile, project_path_for
    work = tmp_path / "design"
    work.mkdir()
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, work / f.name)
    design = work / KICAD_INTERNAL_TEST_DESIGN.name
    beside = project_path_for(design)

    w = _opened(design)
    assert w.project_path is None and w._project_file() == beside
    _power(w, "U1", "750mW")
    w.run()
    assert w.wait_solved(120000)
    t_design = w.analysis.result.t_max_c

    # Save a Copy: written, but the window stays on the design's own file.
    copy = w.save_project_as(tmp_path / "snap.fyta", keep_working=True)
    assert copy.is_file() and w.project_path is None
    assert ProjectFile.load(copy).parts["U1"]["power_w"] == pytest.approx(0.75)

    # Save As: the window goes on in the version; edits land there only.
    (tmp_path / "versions").mkdir()
    version = w.save_project_as(tmp_path / "versions" / "hot.fyta")
    assert w.project_path == version and version.name in w.windowTitle()
    assert w.run_btn.up_to_date                       # the same setup, the same run
    _power(w, "U1", "1.5W")
    assert ProjectFile.load(version).parts["U1"]["power_w"] == pytest.approx(1.5)
    assert ProjectFile.load(beside).parts["U1"]["power_w"] == pytest.approx(0.75)
    w.run()
    assert w.wait_solved(120000)
    t_version = w.analysis.result.t_max_c
    assert t_version > t_design
    _closed(w)

    # Each opens with its own last run, up to date.
    w = _opened(design)
    assert w.project_path is None
    assert w.analysis is not None and w.analysis.result.t_max_c == t_design
    assert not w._stale
    _closed(w)
    w = _opened(version)                               # the .fyta itself
    assert w.design == design and w.project_path == version
    assert w.analysis is not None and w.analysis.result.t_max_c == t_version
    assert not w._stale

    # A package of the version opens from wherever it is unzipped.
    from fyta.viewer.package_dialog import plan_for_window, write_for_window
    plan = plan_for_window(w)
    out = write_for_window(w, plan, tmp_path / "share" / "hot.zip")
    assert out is not None and out.is_file()
    _closed(w)
    with zipfile.ZipFile(out) as zf:
        zf.extractall(tmp_path / "unzipped")
    w = _opened(tmp_path / "unzipped" / "hot" / "hot.fyta")
    assert w.design == (tmp_path / "unzipped" / "hot" / design.name)
    assert w.project.parts["U1"]["power_w"] == pytest.approx(1.5)
    assert w.analysis is None                          # the run is not in a package
    _closed(w)
