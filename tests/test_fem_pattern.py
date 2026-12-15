"""Assembly of a stack's sorted pattern and its coefficient maps."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.thermal import fem as F


@pytest.mark.parametrize("inner", [(), (0,), (3,), (2, 0, 1)])
@pytest.mark.parametrize("empty", [False, True])
def test_base_pattern_keeps_sorted_entries_and_all_coefficient_maps(inner, empty):
    # Row 3 has no diagonal. Row 4 is isolated. Row 1 has two entries at
    # the same column before the sheet's usual reduction.
    nn = 5
    rows = np.array([] if empty else [3, 0, 2, 1, 1, 1, 0], dtype=np.int64)
    cols = np.array([] if empty else [0, 1, 2, 0, 1, 0, 0], dtype=np.int64)
    layer_count = len(inner) + 1
    sheet = F._SheetPattern(rows, cols, nn)
    pattern = F._Base(sheet, layer_count, inner)
    sheet_count = layer_count + sum(inner)
    n = sheet_count * nn
    planar = [(k * nn + r, k * nn + c)
              for k in range(sheet_count) for r, c in sorted(set(zip(rows, cols, strict=True)))]
    diagonal = [(i, i) for i in range(n)]
    offset = layer_count
    links = []
    for layer, count in enumerate(inner):
        chain = [layer, *range(offset, offset + count), layer + 1]
        offset += count
        for a, b in zip(chain[:-1], chain[1:], strict=True):
            for src, dst in ((a, b), (b, a)):
                links.extend((src * nn + i, dst * nn + i) for i in range(nn))
    entries = list(zip(np.repeat(np.arange(n), np.diff(pattern.indptr)), pattern.indices,
                       strict=True))
    assert entries == sorted(set(planar + links + diagonal))
    assert [entries[i] for i in pattern.sheet_at] == planar
    assert [entries[i] for i in pattern.link_at] == links
    assert [entries[i] for i in pattern.diag_at] == diagonal


def test_shift_and_insert_do_not_mutate_the_shared_pattern():
    sheet = F._SheetPattern(np.array([0, 1]), np.array([1, 0]), 3)
    base = F._Base(sheet, 3, (1, 0))
    before = {k: v.copy() for k, v in vars(base).items() if isinstance(v, np.ndarray)}
    for single, extra in ((0, 0), (3, 0), (2, 2)):
        n = base.n + single + extra
        rows = np.asarray([3, 0, n - 1, n - 1, 0, 0])
        cols = np.asarray([3, 4, 0, 0, n - 1, 0])
        st = F._Structure(base, single, extra, rows, cols)
        rr = np.repeat(np.arange(n), np.diff(st.indptr))
        np.testing.assert_array_equal(st.indices[st.diag_at], np.arange(n))
        np.testing.assert_array_equal(rr[st.diag_at], np.arange(n))
        at = st.loose_at[-len(rows):]
        np.testing.assert_array_equal(st.indices[at], cols)
        np.testing.assert_array_equal(rr[at], rows)
        for key, value in before.items():
            np.testing.assert_array_equal(getattr(base, key), value)
