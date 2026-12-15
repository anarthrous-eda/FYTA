"""Source and compiled board changes invalidate restored solves."""
from __future__ import annotations

import pytest

from fyta import solve_cache


@pytest.mark.parametrize("name", ["_board_setup.cpp", "_board_native.h", "_board_product.h",
                                  "_board_setup.pyd", "_board_setup.cp312-win_amd64.pyd",
                                  "_board_setup.cpython-312-x86_64-linux-gnu.so"])
def test_native_board_sources_and_binary_affect_the_code_key(tmp_path, monkeypatch, name):
    monkeypatch.setattr(solve_cache, "_PKG", tmp_path)
    thermal = tmp_path / "thermal"
    thermal.mkdir()
    # Read the files afresh as each new process would, without changing
    # the cached code key of the test process.
    key = solve_cache.code_key.__wrapped__
    empty = key()
    (thermal / "_board_setup.obj").write_bytes(b"intermediate")
    (thermal / "other.pyd").write_bytes(b"unrelated")
    assert key() == empty
    f = thermal / name
    f.write_bytes(b"one")
    first = key()
    f.write_bytes(b"two")
    assert len({empty, first, key()}) == 3


def test_only_the_matching_extension_can_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fyta.thermal import _native

    src = tmp_path / "_board_setup.cpp"
    header = tmp_path / "_board_product.h"
    src.write_bytes(b"// build\r\n")
    header.write_bytes(b"first")
    library = SimpleNamespace(source_id=_native.source_id(tmp_path))
    monkeypatch.setattr(_native, "__file__", str(tmp_path / "_native.py"))
    monkeypatch.setattr(_native, "import_module", lambda name: library)
    load = _native.board_setup.__wrapped__
    assert load() is library
    src.write_bytes(b"// build\n")
    assert load() is library
    header.write_bytes(b"second")
    assert load() is None
    header.write_bytes(b"first")
    src.write_bytes(b"// build changed\n")
    assert load() is None
    library.source_id = _native.source_id(tmp_path)
    assert load() is library
    del library.source_id
    assert load() is None
