"""Optional compiled board operations, independent of the air solver."""
from __future__ import annotations

import os
import sys
from functools import cache
from importlib import import_module
from pathlib import Path


def worker_count() -> int:
    """Honour the CPU thread mask without starting Numba just to read it."""
    if ("numba" in sys.modules or "NUMBA_NUM_THREADS" in os.environ
            or os.path.isfile(".numba_config.yaml")):
        from numba import get_num_threads
        return min(24, get_num_threads())
    return min(24, os.cpu_count() or 1)


def indices(a):
    """Windows can give C int and C long different NumPy type numbers.
    The extension expects the native NumPy int32 type for either encoding.
    Keep int64 offsets, non-native byte order and strides for validation.
    """
    import numpy as np

    if a.dtype == np.int32 and a.dtype.num != np.dtype(np.int32).num:
        return a.view(np.int32)
    return a


def source_id(folder: Path) -> str:
    """A changed header also needs a rebuild, even on the same Python ABI."""
    import hashlib

    h = hashlib.sha256()
    for file in [folder / "_board_setup.cpp", *sorted(folder.glob("_board_*.h"))]:
        h.update(file.name.encode() + b"\0" + file.read_bytes().replace(b"\r\n", b"\n"))
    return "v" + h.hexdigest()


@cache
def board_setup():
    """The compiled board library, or None to use the portable path.
    Says once which it is, so a missing or stale build is not silent."""
    import logging

    log = logging.getLogger(__name__)
    try:
        module = import_module("fyta.thermal._board_setup")
    except ModuleNotFoundError:
        log.info("Native board library not built; using the portable path")
        return None
    except (ImportError, OSError) as exc:
        log.warning("Native board library could not be loaded (%s); using the portable path",
                    exc)
        return None
    if getattr(module, "source_id", None) != source_id(Path(__file__).parent):
        log.warning("Native board library is older than its sources; using the portable "
                    "path until it is rebuilt (tools/build_board_setup.py)")
        return None
    log.info("Native board library in use")
    return module
