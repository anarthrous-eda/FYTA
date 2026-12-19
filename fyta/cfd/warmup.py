"""Prepare the optional air runtime while the GUI opens or the model builds."""
from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fyta-air-load")
_lock = threading.Lock()
_jobs: dict[str, Future[None]] = {}


def _board_available() -> bool:
    """Load just the board solver alongside the mesh, without compiling the air equations."""
    try:
        from fyta.cfd import gpu
        if gpu.available():
            from fyta.thermal import gpu_board  # noqa: F401 - import outside the solve
            return True
    except Exception:
        logging.getLogger(__name__).debug("Board card unavailable", exc_info=True)
    return False


def prepare_board() -> Future[bool]:
    return _pool.submit(_board_available)


def _simple_board(model) -> bool:
    return not (model.extras or model.fixed or model.sinks or model.contacts
                or model.top.stream is not None or model.bottom.stream is not None)


def preparing_correlation_card(model) -> bool:
    """Skip CPU reordering only for an eligible board and a detected card."""
    from fyta.cfd import gpu
    if gpu._cp is None or not _simple_board(model):
        return False
    from fyta.thermal.gpu_board import MIN_ROWS
    return model.n_unknowns >= MIN_ROWS


def correlation_solver(model, available: Future[bool], previous=None):
    """An open board may reuse a hierarchy after a validated live edit."""
    from fyta.thermal import _board_cache
    if _simple_board(model) and available.result():
        from fyta.thermal.gpu_board import MIN_ROWS, BoardSolver
        if model.n_unknowns >= MIN_ROWS:
            return _board_cache.take(model, previous) or BoardSolver()
    _board_cache.release()
    return None


def _restore() -> None:
    """Import what unpickling and preparing the hover lookup will need.
    Leave graphics card setup to the normal warm-up after opening."""
    try:
        from fyta import solve_cache
        solve_cache.code_key()
        from fyta.cfd import coupling  # noqa: F401 - load the saved air classes
        from scipy import spatial  # noqa: F401 - the mesh locator
    except Exception:
        logging.getLogger(__name__).debug("Restore preparation failed", exc_info=True)


def prepare_restore(cache_dir, project, version=None) -> Future[None] | None:
    """Use the requested variant as a hint while loading the board. Only
    the normal load, with the resolved variant, may read a saved solve."""
    settings = project.thermal_settings or {}
    if settings.get("air_model") != "solved" or settings.get("chassis"):
        return None
    from fyta import solve_cache
    try:
        if not solve_cache.variant_path(cache_dir, project.variant, version).is_file():
            return None
        return _pool.submit(_restore)
    except (OSError, RuntimeError):
        logging.getLogger(__name__).debug("No restore preparation", exc_info=True)
        return None


def _prepare_gpu(precision: str) -> None:
    """Compile and load the actual equations on a small, private grid.

    A fresh CuPy cache can cost several seconds. Use an independent stream
    and allocator. No project, device arrays or CUDA graphs survive the job.
    """
    import numpy as np

    from fyta.cfd import fv3d, gpu, gpu_fv3d

    if not gpu.available():
        return
    cp = gpu._cp
    stream = cp.cuda.Stream(non_blocking=True)

    def allocate(size):
        # Allocate the tiny warm-up grid directly. A throwaway CuPy pool
        # can retain free blocks, especially on a failed compilation.
        return cp.cuda.MemoryPointer(cp.cuda.Memory(size), 0)

    with stream, cp.cuda.using_allocator(allocate):
        faces = np.linspace(0.0, 0.1, 17)
        sides = [fv3d.Side3D.uniform((16, 16), fv3d.OPENING, t=25.0) for _ in range(6)]
        fluid = fv3d.Fluid.air(25.0, g=(0.0, 0.0, 0.0))
        case = fv3d.Case3D(faces, faces, faces, fluid, sides)
        gpu_fv3d.solve(case, max_iter=1, tol=1e-5, alpha_u=0.7, alpha_p=1.0, alpha_t=1.0,
                       blend=1.0, u_ref=None, dt_ref=None, init=None,
                       inner_rtol=0.4, p_rtol=0.1, precision=precision,
                       on_iter=None, should_stop=None, variable_properties=True)
        stream.synchronize()


def _board_kernels() -> None:
    """Load the board's compiled exchange kernels from Numba's cache. The
    first load in a process sets Numba up, which takes about a third of a
    second; doing it here keeps it out of the first board solve. With the
    compiled board library those kernels are not used, and Numba stays
    unloaded until something needs it."""
    import numpy as np

    from fyta import _jit
    if _jit.board_setup() is not None:
        return
    from fyta.thermal import _exchange

    values = np.linspace(300.0, 400.0, 8)
    _exchange.cube(values, np.empty_like(values))
    _exchange.maximum(values, values)


def _load(key: str) -> None:
    try:
        from fyta.cfd import coupling  # noqa: F401 - shared air solver
        _board_kernels()
        if key == "cpu":
            from fyta.cfd import linsolve  # noqa: F401 - load Numba alongside the board
        else:
            _prepare_gpu(key)
    except Exception:
        # Optional preparation cannot prevent opening a project. The
        # actual solve will try normally and can fall back to the CPU.
        logging.getLogger(__name__).debug("Air preparation failed", exc_info=True)


def start(settings) -> Future[None] | None:
    """At most one background load per precision. Never pass a board to the worker."""
    if settings.air_model != "solved" or settings.chassis:
        return None
    key = "cpu" if settings.air_device == "cpu" else settings.air_precision
    with _lock:
        if key not in _jobs:
            _jobs[key] = _pool.submit(_load, key)
        return _jobs[key]


def wait_for_gpu(settings) -> None:
    """Synchronise with any compilation started for this precision."""
    with _lock:
        job = _jobs.get(getattr(settings, "air_precision", "double"))
    if job is not None:
        job.result()
