"""The launcher installs the graphics card's library when there is an NVIDIA card."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fyta_launcher", ROOT / "FYTA.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / ".venv").mkdir()
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setattr(mod, "__file__", str(tmp_path / "FYTA.py"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(mod.shutil, "which", lambda name: "uv" if name == "uv" else None)
    calls = []

    class Done:
        returncode = 0

    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, cwd: calls.append(cmd) or Done())
    return mod, tmp_path, calls


def test_card_without_cupy_installs_the_gpu_extra(launcher, monkeypatch):
    mod, root, calls = launcher
    (root / ".venv" / ".fyta-synced").touch()
    import os
    os.utime(root / "pyproject.toml", (0, 0))  # not stale
    monkeypatch.setattr(mod, "_nvidia_card", lambda: True)
    monkeypatch.setattr(mod, "_has_cupy", lambda: False)
    mod._sync_venv_if_stale()
    assert calls == [["uv", "sync", "--inexact", "--extra", "gpu"]]


def test_card_with_cupy_and_nothing_stale_does_nothing(launcher, monkeypatch):
    mod, root, calls = launcher
    (root / ".venv" / ".fyta-synced").touch()
    import os
    os.utime(root / "pyproject.toml", (0, 0))
    monkeypatch.setattr(mod, "_nvidia_card", lambda: True)
    monkeypatch.setattr(mod, "_has_cupy", lambda: True)
    mod._sync_venv_if_stale()
    assert calls == []


def test_stale_sync_keeps_the_gpu_extra_only_with_a_card(launcher, monkeypatch):
    mod, _root, calls = launcher  # no stamp: stale
    monkeypatch.setattr(mod, "_has_cupy", lambda: True)
    monkeypatch.setattr(mod, "_nvidia_card", lambda: True)
    mod._sync_venv_if_stale()
    monkeypatch.setattr(mod, "_nvidia_card", lambda: False)
    (_root / ".venv" / ".fyta-synced").unlink()
    mod._sync_venv_if_stale()
    assert calls == [["uv", "sync", "--inexact", "--extra", "gpu"], ["uv", "sync", "--inexact"]]


def test_a_failed_gpu_install_is_not_retried_each_start(launcher, monkeypatch):
    mod, root, calls = launcher
    (root / ".venv" / ".fyta-synced").touch()
    import os
    os.utime(root / "pyproject.toml", (0, 0))
    monkeypatch.setattr(mod, "_nvidia_card", lambda: True)
    monkeypatch.setattr(mod, "_has_cupy", lambda: False)

    class Failed:
        returncode = 1

    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, cwd: calls.append(cmd) or Failed())
    mod._sync_venv_if_stale()
    mod._sync_venv_if_stale()  # the next start
    assert len(calls) == 1
