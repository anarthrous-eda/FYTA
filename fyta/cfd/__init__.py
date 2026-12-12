"""Solved air: FYTA's own air solve (the "Solved air (CFD)" air model).

* :mod:`fyta.cfd.region`: the air region round the board (one object with
  the enclosure), placed by clearances;
* :mod:`fyta.cfd.mesh`, :mod:`fyta.cfd.geometry`: the Cartesian grid over it,
  round the board, the part bodies and the heatsinks' fins;
* :mod:`fyta.cfd.fv3d`, :mod:`fyta.cfd.linsolve`, :mod:`fyta.cfd.turbulence`:
  the air solve (multithreaded), its multigrid solvers, LVEL turbulence;
* :mod:`fyta.cfd.radiation`: view factors from the board's faces;
* :mod:`fyta.cfd.coupling`: the exchange with the board model;
* :mod:`fyta.cfd.fv2d`: the 2D prototype the method was checked with
  (docs/cfd-engine-study.md).

Numba compiles the solver's loops on first use and caches them. A frozen
(PyInstaller) build cannot write beside its own files, so its cache goes to
the user's local application data instead (``NUMBA_CACHE_DIR``, set here
before Numba is first imported, unless already set).
"""
from __future__ import annotations

import os
import sys

if getattr(sys, "frozen", False) and "NUMBA_CACHE_DIR" not in os.environ:
    _base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(_base, "FYTA", "numba-cache")
