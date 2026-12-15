"""Preparing imports ahead must leave result selection to the normal loader."""
from __future__ import annotations

from types import SimpleNamespace

from fyta import solve_cache as sc
from fyta.cfd import warmup


def test_restore_preparation_needs_the_requested_version_and_variant(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(warmup._pool, "submit", calls.append)
    project = SimpleNamespace(variant="Lite", thermal_settings={"air_model": "solved"})
    version = tmp_path / "other.fyta"
    warmup.prepare_restore(tmp_path, project, version)
    board = SimpleNamespace(variant=SimpleNamespace(name="Lite", variant=object()))
    sc.cache_path(tmp_path, board).touch()
    sc.variant_path(tmp_path, None, version).touch()
    warmup.prepare_restore(tmp_path, project, version)
    assert not calls
    sc.cache_path(tmp_path, board, version).touch()
    warmup.prepare_restore(tmp_path, project, version)
    project.thermal_settings["chassis"] = {"file": "surround.step"}
    warmup.prepare_restore(tmp_path, project, version)
    project.thermal_settings = {"air_model": "correlations"}
    warmup.prepare_restore(tmp_path, project, version)
    project.thermal_settings = {}
    warmup.prepare_restore(tmp_path, project, version)
    assert calls == [warmup._restore]


def test_restore_preparation_is_optional(tmp_path, monkeypatch):
    project = SimpleNamespace(variant=None, thermal_settings={"air_model": "solved"})
    sc.variant_path(tmp_path, None).touch()

    def unavailable(job):
        raise RuntimeError("no thread available")

    monkeypatch.setattr(warmup._pool, "submit", unavailable)
    assert warmup.prepare_restore(tmp_path, project) is None


def test_solver_version_includes_mesh_air_equations_and_presets(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "_PKG", tmp_path)
    solver = ("thermal/mesh.py", "thermal/build.py", "thermal/fem.py", "cfd/coupling.py",
              "cfd/quality.py", "cfd/fv3d.py", "cfd/gpu_fv3d.py", "settings.py", "fluids.json")
    other = ("viewer/mesh_locator.py", "solve_cache.py")

    def stamp():
        sc.code_key.cache_clear()
        return sc.code_key()

    try:
        for name in (*solver, *other):
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"v1")
        base = stamp()
        for name in solver:
            path = tmp_path / name
            path.write_bytes(b"v2")
            assert stamp() != base
            path.write_bytes(b"v1")
        for name in other:
            (tmp_path / name).write_bytes(b"v2")
        assert stamp() == base
    finally:
        sc.code_key.cache_clear()
