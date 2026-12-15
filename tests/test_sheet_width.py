"""Single-sheet sorting on boards with more than 2³² possible coordinates."""
from __future__ import annotations

import numpy as np

from fyta.thermal import fem as F


def test_sheet_pattern_matches_the_wide_key_fallback(monkeypatch):
    rows = np.array([85_000, 10, 85_000, 88_888, 74_123, 10])
    cols = np.array([50_000, 12, 50_000, 99_999, 66_789, 14])
    fast = F._SheetPattern(rows, cols, 100_000)
    monkeypatch.setattr(F._SheetPattern, "_by_rows", staticmethod(lambda *_: None))
    fallback = F._SheetPattern(rows, cols, 100_000)
    assert list(zip(fast.rows, fast.indices, strict=True)) == sorted(set(zip(rows, cols, strict=True)))
    np.testing.assert_array_equal(fast.rows, fallback.rows)
    np.testing.assert_array_equal(fast.indices, fallback.indices)
    values = np.array([1.0, -1.0, 1e-6, 9.0, 2.0, 3.0])
    np.testing.assert_array_equal(fast.values(values), fallback.values(values))
