"""A solved-air run names its device, and carries on on the processor when
the graphics card fails partway (its memory, its driver, a kernel that will
not build), but not when it is stopped."""
from __future__ import annotations

import pytest

from fyta.cfd import coupling, fv3d, gpu


def _vented(max_its: int = 60):
    from fyta.copper import build_copper
    from studies.vented_chassis import case as c
    b = c.board()
    st = c.settings(fine_mm=4.0, max_mm=8.0)
    st.air_max_iterations = max_its
    return b, build_copper(b).shapes, st, c.part_setups(0.33)


def test_a_failing_card_hands_the_run_to_the_processor(monkeypatch):
    from fyta.analysis import run_analysis
    real = fv3d.solve
    devices = []

    def solve(*a, device="cpu", **k):
        devices.append(device)
        if device == "gpu":
            raise RuntimeError("out of memory on the card")
        return real(*a, device=device, **k)

    monkeypatch.setattr(coupling, "air_device", lambda _s: "gpu")
    monkeypatch.setattr(gpu, "device_name", lambda: "Test card")
    monkeypatch.setattr(fv3d, "solve", solve)
    b, shapes, st, parts = _vented()
    said = []
    a = run_analysis(b, shapes, None, settings=st, part_setups=parts, detail=said.append)
    assert "Solving on the graphics card (Test card)" in said
    assert any("graphics card failed" in s for s in said)
    assert devices[0] == "gpu" and set(devices[1:]) == {"cpu"}   # once tried, then not
    assert abs(a.result.balance_error_w) < 1e-6


def test_a_stopped_run_is_not_handed_on(monkeypatch):
    from fyta.analysis import Cancelled, run_analysis

    def solve(*_a, **_k):
        raise Cancelled()

    monkeypatch.setattr(coupling, "air_device", lambda _s: "gpu")
    monkeypatch.setattr(gpu, "device_name", lambda: "")
    monkeypatch.setattr(fv3d, "solve", solve)
    b, shapes, st, parts = _vented()
    said = []
    with pytest.raises(Cancelled):
        run_analysis(b, shapes, None, settings=st, part_setups=parts, detail=said.append)
    assert "Solving on the graphics card" in said
    assert not any("failed" in s for s in said)


def test_the_processor_is_named():
    from fyta.analysis import run_analysis
    b, shapes, st, parts = _vented(max_its=20)
    st.air_device = "cpu"
    said = []
    run_analysis(b, shapes, None, settings=st, part_setups=parts, detail=said.append)
    assert "Solving on the processor" in said
