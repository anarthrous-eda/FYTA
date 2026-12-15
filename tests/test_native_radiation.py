"""Keep the same temperature checks and order on every side and every ray."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fyta.cfd import radiation as R


def _native():
    func = getattr(R.board_setup(), "mean_fourth", None)
    if func is None:
        pytest.skip("Optional radiation mean not built")
    return func


@pytest.mark.parametrize(("n", "rays"), [(0, 1), (1, 3), (11, 95), (256, 96), (2051, 123)])
def test_compiled_mean_preserves_order_and_bad_temperature_rules(n, rays):
    compiled = _native()
    rng = np.random.default_rng(235)
    hits = rng.integers(-6, 20, (n, rays), dtype=np.int32)
    cells = rng.uniform(-500., 1000., 20)
    cells[:4] = (np.nan, np.inf, -np.inf, -R.KELVIN)
    sides = np.array([-30., 0., 40., 123.5, 234.75, 300.])
    for top in (300., -11., np.nan):
        sides[5] = top
        expected = np.empty(n)
        R._mean_fourth(hits, cells, sides, expected)
        for workers in (1, 3, 8, 32):
            out = compiled(hits, cells, sides, R.KELVIN, workers)
            assert out.dtype == np.float64
            np.testing.assert_array_equal(out, expected)


def test_bad_indices_do_not_read_outside_the_grid():
    compiled = _native()
    hits = np.zeros((512, 96), np.int32)
    cells, sides = np.arange(10.), np.arange(6.)
    for index in [-7, 10, -(2**31), 2**31 - 1]:
        hits[-2, -1] = index
        with pytest.raises(IndexError):
            compiled(hits, cells, sides, R.KELVIN, 4)
    hits.fill(-1)
    for bad in (hits.ravel(), hits[:, ::2], hits.astype('>i4'), hits.astype(np.int64),
                hits[:, :0]):
        with pytest.raises(ValueError):
            compiled(bad, cells, sides, R.KELVIN, 4)
    for wrong in (cells[::-1], cells[None], cells.astype(np.float32)):
        with pytest.raises(ValueError):
            compiled(hits, wrong, sides, R.KELVIN, 4)
    with pytest.raises(ValueError):
        compiled(hits, cells, sides[:-1], R.KELVIN, 4)
    with pytest.raises(ValueError):
        compiled(hits, cells, sides, R.KELVIN, 0)


def test_older_missing_or_unsupported_extensions_take_the_usual_path(monkeypatch):
    hits = np.array([[-2, 0, 1, -4]], np.int32)
    view = R.View(hits, (2,))
    cells = np.array([-400., 275.])
    sides = [11., 29., 17., 31., 25., 50.]
    called = []

    def unsupported(*args):
        called.append(True)
        raise ValueError

    def fallback(h, c, s, out):
        np.testing.assert_array_equal(h, hits)
        np.testing.assert_array_equal(c, cells)
        np.testing.assert_array_equal(s, np.array(sides) + R.KELVIN)
        out[:] = 16

    monkeypatch.setattr(R, "_mean_fourth", fallback)
    for extension in (None, SimpleNamespace(), SimpleNamespace(mean_fourth=unsupported)):
        monkeypatch.setattr(R, "board_setup", lambda extension=extension: extension)
        np.testing.assert_array_equal(view.surroundings(cells, sides), [2. - R.KELVIN])
    assert called == [True]
