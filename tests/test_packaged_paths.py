# Adapted from FYPA (github.com/anarthrous-eda/FYPA) tests/test_packaged_paths.py, from the
# feature/velopack-installer working tree based on commit 31298a6, with names
# and cache folder changed for FYTA.
# AGPL-3.0-or-later; see NOTICE.
"""A packaged FYTA writes nothing into its own program folder.

An installer replaces that whole folder on every update, so the cache, the log
and an opened example must live in the user's own FYTA folder.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fyta import examples
from fyta.app_dirs import user_data_dir

REPO_ROOT = Path(__file__).resolve().parents[1]

_PRINT_PATHS = """
import os, sys
if sys.argv[1] == "frozen":
    sys.frozen = True
from fyta.board import _writable_cache_root
import fyta.cfd
print(_writable_cache_root())
print(os.environ.get("NUMBA_CACHE_DIR", ""))
"""


def _paths(mode: str, local: Path) -> list[str]:
    env = {**os.environ, "LOCALAPPDATA": str(local)}
    env.pop("NUMBA_CACHE_DIR", None)
    out = subprocess.run(
        [sys.executable, "-c", _PRINT_PATHS, mode], cwd=REPO_ROOT, check=True,
        capture_output=True, text=True, env=env)
    return out.stdout.splitlines()[-2:]


def test_packaged_build_keeps_its_caches_in_the_user_folder(tmp_path):
    assert _paths("frozen", tmp_path) == [
        str(tmp_path / "FYTA" / "cache"), str(tmp_path / "FYTA" / "numba-cache")]


def test_source_checkout_keeps_its_cache_in_the_checkout(tmp_path):
    assert _paths("source", tmp_path) == [str(REPO_ROOT / ".cache"), ""]


def test_user_folder_without_localappdata(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert user_data_dir() == tmp_path / ".cache" / "FYTA"


@pytest.fixture
def shipped(monkeypatch, tmp_path):
    """A packaged FYTA with one example; returns its main file."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    main = tmp_path / "program" / "ExampleDesigns" / "Board" / "Board.PrjPcb"
    main.parent.mkdir(parents=True)
    main.write_text("project 1", encoding="utf-8")
    (main.parent / "Board.PcbDoc").write_text("board 1", encoding="utf-8")
    return main


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_source_checkout_opens_the_example_in_place(tmp_path):
    main = tmp_path / "Board.PrjPcb"
    assert examples.working_copy(main, tmp_path / "copies") == main
    assert not (tmp_path / "copies").exists()


def test_packaged_build_opens_a_copy(shipped, tmp_path):
    copy = examples.working_copy(shipped, tmp_path / "copies")
    assert copy == tmp_path / "copies" / "Board" / "Board.PrjPcb"
    assert _text(copy) == "project 1"
    assert _text(copy.with_name("Board.PcbDoc")) == "board 1"
    assert examples.working_copy(shipped, tmp_path / "copies") == copy


def test_untouched_copy_follows_a_new_version(shipped, tmp_path):
    copy = examples.working_copy(shipped, tmp_path / "copies")
    shipped.write_text("project 2", encoding="utf-8")
    shipped.with_name("Board.PcbDoc").unlink()
    assert examples.working_copy(shipped, tmp_path / "copies") == copy
    assert _text(copy) == "project 2"
    assert not copy.with_name("Board.PcbDoc").exists()


@pytest.mark.parametrize("change", ["edit", "add", "remove"])
def test_a_changed_copy_is_never_touched(shipped, tmp_path, change):
    copy = examples.working_copy(shipped, tmp_path / "copies")
    board = copy.with_name("Board.PcbDoc")
    if change == "edit":
        board.write_text("my board", encoding="utf-8")
    elif change == "add":
        copy.with_name("Board.fyta").write_text("my setup", encoding="utf-8")
    else:
        board.unlink()
    before = {p.name: p.read_bytes() for p in copy.parent.iterdir()}
    shipped.write_text("project 2", encoding="utf-8")
    assert examples.working_copy(shipped, tmp_path / "copies") == copy
    assert {p.name: p.read_bytes() for p in copy.parent.iterdir()} == before


def test_a_folder_fyta_did_not_make_is_left_alone(shipped, tmp_path):
    mine = tmp_path / "copies" / "Board" / "notes.txt"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="is missing"):
        examples.working_copy(shipped, tmp_path / "copies")
    assert [p.name for p in mine.parent.iterdir()] == ["notes.txt"]


def test_every_shipped_example_opens_from_its_copy(monkeypatch, tmp_path):
    """The projects name their design by a relative path, so a whole folder is
    copied, and two examples in one folder share one copy."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    shipped = [path for _label, path, _desc in examples.example_designs()]
    assert shipped
    for path in shipped:
        copy = examples.working_copy(path, tmp_path)
        assert copy == tmp_path / path.parent.name / path.name
        assert examples._hashes(copy.parent) == examples._hashes(path.parent)


def test_updates_are_off_in_a_source_checkout():
    """Neither needs the velopack package, which only Windows installs."""
    from fyta import updates
    updates.run_startup_hook()
    with pytest.raises(updates.UpdatesUnavailable):
        updates.check("stable")


def test_startup_hook_without_velopack(monkeypatch):
    from fyta import updates
    monkeypatch.setattr(updates, "is_packaged_windows", lambda: True)
    monkeypatch.setitem(sys.modules, "velopack", None)
    updates.run_startup_hook()
