"""Reading the parts' 3D bodies in the background: the parallel conversion's
progress, the read's progress and cancellation, and the toast card that shows
them (ToastBar.progress), off screen."""
from __future__ import annotations

import concurrent.futures
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("qsettings")))
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def bar(qapp):
    from PySide6.QtWidgets import QMainWindow, QWidget

    from fyta.viewer.fypa_copies.toast import ToastBar
    win = QMainWindow()
    win.setCentralWidget(QWidget())
    win.resize(800, 600)
    win.show()
    yield ToastBar(win)
    win.close()
    win.deleteLater()


def test_progress_card_updates_in_place_and_ends_as_a_message(bar):
    bar.progress("job", "Working: 0 / 4", 0, 4)
    card = bar._progress["job"]
    assert card.isVisible() and card.bar.isVisible() and card.bar.maximum() == 4
    width = card.width()
    bar.progress("job", "Working: 3 / 4", 3, 4)
    assert bar._progress["job"] is card and card.bar.value() == 3
    assert card.width() == width            # the count going up does not resize it
    bar.progress("job", "Busy…")
    assert card.bar.maximum() == 0          # no count: a busy bar
    bar.end_progress("job", "Done.", 5000)
    assert "job" not in bar._progress
    assert card.isVisible() and card.label.text() == "Done."
    assert not card.bar.isVisible() and card.timer.isActive()


def test_progress_card_waits_its_delay_and_a_quick_job_shows_nothing(bar):
    from PySide6.QtTest import QTest
    bar.progress("quick", "Working…", delay_ms=200)
    assert not bar._progress["quick"].isVisible()
    bar.end_progress("quick", "Done.")
    assert not any(t.isVisible() for t in bar._extra)
    bar.progress("slow", "Working…", delay_ms=50)
    QTest.qWait(150)
    assert bar._progress["slow"].isVisible()
    # A failure is told even when the job ended within the delay.
    bar.progress("fails", "Working…", delay_ms=10000)
    bar.end_progress("fails", "It failed.", always=True)
    assert any(t.isVisible() and t.label.text() == "It failed." for t in bar._extra)


def test_closed_progress_card_stays_closed_until_its_job_ends(bar):
    bar.progress("job", "Working: 1 / 4", 1, 4)
    bar._close(bar._progress["job"])        # its x, or swiped off
    bar.progress("job", "Working: 2 / 4", 2, 4)
    assert bar.progress_text("job") == ""
    bar.end_progress("job", "Done.")
    assert not any(t.isVisible() for t in bar._extra)
    bar.progress("job", "Working again")
    assert bar.progress_text("job") == "Working again"


def test_progress_cards_leave_help_tips_alone(bar):
    tip = bar.tip("job", "A tip under the same key.", 0)
    bar.progress("job", "Working…")
    bar._close(tip)
    assert bar.progress_text("job") == "Working…"


def test_prefetch_reports_each_conversion_and_stops_when_told(monkeypatch, tmp_path):
    from fyta.geometry import step_model

    monkeypatch.setattr(step_model, "_disk_path", lambda key: tmp_path / f"{key[0]}.npz")
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor",
                        lambda max_workers, mp_context: concurrent.futures.ThreadPoolExecutor(1))
    tri = (np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]), None)

    def convert(data, label, *_):
        if b"bad" in data:
            raise step_model.StepReadError("bad")
        return tri

    monkeypatch.setattr(step_model, "_convert_arrays", convert)
    step_model.cache_clear()
    files = []
    for name in ("a", "b", "bad"):
        f = tmp_path / f"{name}.step"
        f.write_bytes(b"ISO-10303-21;" + name.encode())
        files.append(f)
    seen = []
    done = step_model.prefetch(files + files[:1], on_progress=lambda d, n: seen.append((d, n)))
    assert done == 2
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]     # the failure counts as finished

    step_model.cache_clear()
    for f in files:
        f.write_bytes(f.read_bytes() + b"2")

    class Stop(Exception):
        pass

    def stop(d, n):
        if d:
            raise Stop

    with pytest.raises(Stop):
        step_model.prefetch(files, on_progress=stop)
    step_model.cache_clear()


def test_part_bodies_report_progress_and_stop_when_told(kicad_internal_test_design):
    from fyta.bodies import Cancelled, part_bodies
    from fyta.parts import resolve_parts
    from fyta.placed import PlacedPart, with_placed_parts

    b2 = with_placed_parts(kicad_internal_test_design,
                           [PlacedPart(f"HX{i}", 10.0 + i, 10.0, 2.0, 2.0) for i in range(3)])
    setups = {f"HX{i}": {"power_w": 0.1, "body_height_mm": 1.0} for i in range(3)}
    parts = [p for p in resolve_parts(b2, setups) if p.designator.startswith("HX")]
    seen = []
    bodies, _ = part_bodies(b2, parts, progress=lambda *a: seen.append(a))
    assert sorted(bodies) == ["HX0", "HX1", "HX2"]
    assert seen == [("read", 0, 3), ("read", 1, 3), ("read", 2, 3), ("read", 3, 3)]

    def cancel(stage, done, total):
        if done == 1:
            raise Cancelled

    with pytest.raises(Cancelled):
        part_bodies(b2, parts, progress=cancel)


def test_body_read_toast_texts():
    from fyta.bodies import done_text, progress_text
    assert progress_text("convert", 3, 40) == "Converting new 3D models: 3 / 40"
    assert progress_text("read", 10, 300) == "Reading 3D bodies: 10 / 300"
    assert progress_text("", 0, 0) == "Reading the parts' 3D bodies…"
    assert done_text({("a",): (object(), False)}) == "Loaded 1 3D body."
    assert done_text({("a",): (object(), False), ("b",): None, ("c",): None}) == (
        "Loaded 1 3D body (2 parts have none).")
