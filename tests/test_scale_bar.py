"""The scale bar's round length (fyta.viewer.scale_bar)."""
from __future__ import annotations

import math

import pytest

from fyta.viewer.scale_bar import MAX_PX, pick_length


@pytest.mark.parametrize(("mm_per_px", "label"), [
    (1.0, "100 mm"),
    (0.25, "20 mm"),
    (0.06, "5 mm"),
    (0.004, "0.5 mm"),
    (0.001, "0.1 mm"),
    (0.0004, "50 µm"),
    (10.0, "1 m"),
])
def test_metric_labels(mm_per_px, label):
    assert pick_length(mm_per_px)[1] == label


@pytest.mark.parametrize(("mm_per_px", "label"), [
    (0.004, "20 mil"),
    (0.06, "200 mil"),
    (0.25, "1 in"),
    (1.0, "5 in"),
])
def test_imperial_labels(mm_per_px, label):
    assert pick_length(mm_per_px, imperial=True)[1] == label


@pytest.mark.parametrize("imperial", [False, True])
def test_always_1_2_5_and_fits(imperial):
    """Across six decades of zoom the bar is a 1, 2 or 5 x 10^n and between
    40 % and 100 % of the most it may be."""
    base = 0.0254 if imperial else 1.0
    mpp = 1e-4
    while mpp < 100:
        length_mm, _label = pick_length(mpp, imperial)
        px = length_mm / mpp
        assert 0.4 * MAX_PX - 1e-6 <= px <= MAX_PX + 1e-6
        v = length_mm / base
        mant = v / 10 ** math.floor(math.log10(v) + 1e-9)
        assert min(abs(mant - m) for m in (1.0, 2.0, 5.0)) < 1e-6
        mpp *= 1.07


def test_unusable_scale():
    assert pick_length(0.0) is None
    assert pick_length(float("nan")) is None
    assert pick_length(-1.0) is None
