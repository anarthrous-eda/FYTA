"""Preparing an optional accelerator must leave the actual solve independent."""
from __future__ import annotations

import dataclasses
import threading

import pytest

from fyta.cfd import warmup
from fyta.settings import ThermalSettings


def test_air_preparation_depends_on_the_device_and_model(monkeypatch):
    monkeypatch.setattr(warmup, "_jobs", {})
    seen = []

    def record(precision):
        seen.append((precision, threading.get_ident()))

    monkeypatch.setattr(warmup, "_prepare_gpu", record)
    cpu = ThermalSettings(air_model="solved", air_device="cpu")
    assert warmup.start(dataclasses.replace(cpu, air_model="correlations")) is None
    assert warmup.start(dataclasses.replace(cpu, chassis={"active": True})) is None
    warmup.start(cpu).result(timeout=15)
    assert not seen
    single = dataclasses.replace(cpu, air_device="auto", air_precision="single")
    worker = warmup.start(single)
    assert worker is warmup.start(dataclasses.replace(single, air_device="gpu"))
    warmup.wait_for_gpu(single)
    double = dataclasses.replace(single, air_precision="double")
    assert worker is not warmup.start(double)
    warmup.wait_for_gpu(double)
    assert [key for key, _ in seen] == ["single", "double"]
    assert all(ident != threading.get_ident() for _, ident in seen)


def test_preparation_error_leaves_normal_card_detection_in_charge(monkeypatch):
    from fyta.cfd import coupling, gpu

    monkeypatch.setattr(warmup, "_jobs", {})

    def fail(_precision):
        raise RuntimeError("cold compiler unavailable")

    monkeypatch.setattr(warmup, "_prepare_gpu", fail)
    settings = ThermalSettings(air_model="solved", air_device="auto")
    warmup.start(settings)
    for available, result in ((False, "cpu"), (True, "gpu")):
        monkeypatch.setattr(gpu, "available", lambda available=available: available)
        assert coupling.air_device(settings) == result


def test_real_card_preparation_does_not_allocate_from_the_solvers_pool(monkeypatch):
    from fyta.cfd import gpu

    if not gpu.available():
        pytest.skip("needs an NVIDIA card and CuPy")
    pool = gpu._cp.get_default_memory_pool()
    private = []
    create = gpu._cp.cuda.MemoryPool

    def track(*args, **kwargs):
        local = create(*args, **kwargs)
        private.append(local)
        return local

    monkeypatch.setattr(gpu._cp.cuda, "MemoryPool", track)
    used = pool.used_bytes()
    warmup._prepare_gpu("single")
    assert pool.used_bytes() <= used
    assert private and all(p.total_bytes() == 0 for p in private)
