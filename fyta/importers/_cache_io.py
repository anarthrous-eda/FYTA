# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/importers/_cache_io.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/cli.py at commit
# a2c931c: the _GilYieldingWriter class only, which the extract cache uses.
# AGPL-3.0-or-later; see NOTICE.
"""Pickle writer that lets a GUI thread repaint during a long cache write."""
from __future__ import annotations

import time


class _GilYieldingWriter:
    """File wrapper that drops the GIL on every pickle ``write()`` call,
    rate-limited to once every ``min_interval_s`` seconds.

    ``pickle.dump`` of a large board is one long C call that holds the GIL.
    Each time the C pickler flushes its buffer it calls ``write()`` here; a
    short ``time.sleep`` releases the GIL so a GUI thread can repaint. The
    throttle caps the overhead at one yield per ~30 ms."""

    def __init__(self, f, min_interval_s: float = 0.030) -> None:
        self._f = f
        self._min_interval_s = min_interval_s
        self._next_yield = time.monotonic()

    def write(self, data) -> int:
        n = self._f.write(data)
        now = time.monotonic()
        if now >= self._next_yield:
            time.sleep(0.001)
            self._next_yield = time.monotonic() + self._min_interval_s
        return n
