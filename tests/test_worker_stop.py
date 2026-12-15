"""The Stop button remains active until the result is handed to the viewer."""
from __future__ import annotations

import gzip

import pytest

from fyta import analysis, solve_cache
from fyta.board import load_board
from fyta.project_file import ProjectFile
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


@pytest.fixture(scope="module")
def board():
    return load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)


@pytest.mark.parametrize(("at", "expected"), [
    ("analysis", ["analysis", "stopped"]),
    ("pack", ["analysis", "pack", "stopped"]),
    ("view", ["analysis", "pack", "view", "stopped"]),
    ("done", ["analysis", "pack", "view", "done"]),
    ("normal", ["analysis", "pack", "view", "done"]),
    ("unsaved", ["analysis", "view", "done"]),
    ("cancelled", ["analysis", "stopped"]),
    ("failure", ["analysis", "failed"]),
])
def test_worker_stop_leaves_previous_solve_intact(monkeypatch, board, tmp_path, at, expected):
    from fyta.viewer import window

    previous, answer = object(), object()
    worker = window._SolveWorker(board, {}, ProjectFile(), air_start=previous)
    path = tmp_path / "saved.gz"
    path.write_bytes(b"previous")
    events = []

    def step(name):
        events.append(name)
        if at == name:
            worker.cancel = True

    def solve(*args, **kwargs):
        assert kwargs["air_start"] is previous
        step("analysis")
        if at == "failure":
            raise ValueError("test failure")
        if at == "cancelled":
            raise analysis.Cancelled()
        return answer

    def pack(a, *args):
        assert a is answer
        step("pack")
        return solve_cache.Packed(path, {}, b"new result")

    def done(a):
        events.append("done" if a is answer and path.read_bytes() == b"previous" else "stale")
        if at == "done":
            # Publication has already happened. Finish the promised save.
            worker.cancel = True

    monkeypatch.setattr(window, "project_cache_dir", lambda path: tmp_path)
    monkeypatch.setattr(analysis, "run_analysis", solve)
    monkeypatch.setattr(solve_cache, "setup_key",
                        lambda *args, **kwargs: None if at == "unsaved" else "key")
    monkeypatch.setattr(solve_cache, "pack", pack)
    monkeypatch.setattr(window, "prepare_view", lambda a: step("view"))
    worker.done.connect(done)
    worker.stopped.connect(lambda: events.append("stopped"))
    worker.failed.connect(lambda msg: events.append("failed"))
    worker.run()
    assert events == expected
    assert worker.air_start is None and worker.board_start is None
    if at in ("normal", "done"):
        assert gzip.decompress(path.read_bytes()).endswith(b"new result")
    else:
        assert path.read_bytes() == b"previous"
