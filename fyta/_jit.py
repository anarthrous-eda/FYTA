"""Load Numba on the first CPU kernel in a mixed CPU and GPU module."""
from __future__ import annotations

import sys
from functools import wraps
from threading import Lock

from fyta.thermal._native import board_setup


def cpu_kernels():
    """Return njit and prange for one module's private CPU kernels."""
    if 'numba' in sys.modules or board_setup() is None:
        from numba import njit, prange
        return njit, prange

    pending, ready = {}, {}
    lock = Lock()

    def defer(**options):
        def register(fn):
            @wraps(fn)
            def first(*args, **kwargs):
                import numba
                with lock:
                    if not ready:
                        # A kernel can call another in the same file. Publish
                        # the entire set before compiling the first signature.
                        calls = {f: numba.njit(**opts)(f) for f, (_, opts) in pending.items()}
                        scope = fn.__globals__
                        scope.update({f.__name__: call for f, call in calls.items()
                                      if scope.get(f.__name__) is pending[f][0]},
                                     prange=numba.prange)
                        ready.update(calls)
                # Also works for a reference imported before first use.
                return ready[fn](*args, **kwargs)

            pending[fn] = first, options
            return first
        return register
    return defer, range
