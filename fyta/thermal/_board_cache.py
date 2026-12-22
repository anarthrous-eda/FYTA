"""Retain at most one board hierarchy between edits to a live model.

The model owns no card resources. A weak reference drops the hierarchy
when its owner disappears. Taking it removes the entry under the lock,
so two workers cannot use the same stream or allocator concurrently.
"""
from __future__ import annotations

import logging
import threading
import weakref
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from fyta.thermal.fem import ThermalModel
    from fyta.thermal.gpu_board import BoardSolver


class _Entry(NamedTuple):
    owner: weakref.ReferenceType[ThermalModel]
    conduction: weakref.ReferenceType
    solver: BoardSolver
    device: int


_lock = threading.Lock()
_held: _Entry | None = None
_log = logging.getLogger(__name__)


def _swap(new: _Entry | None, owner=None) -> _Entry | None:
    global _held
    with _lock:
        if owner is not None and (_held is None or _held.owner is not owner):
            return None
        old, _held = _held, new
        return old


def _discard(old: _Entry | None) -> None:
    if old is not None:
        old.solver.disable()


def release(owner=None) -> None:
    _discard(_swap(None, owner))


def _fits(solver: BoardSolver, mixed: bool = False) -> bool:
    """Check both memory budgets again at checkout. Other work may now be live.
    *mixed*: the precision of preconditioner the caller wants. Correlations
    use only double precision."""
    from fyta.cfd import gpu
    from fyta.thermal import fem

    system = solver.system
    if (not fem.KEEP_FACTOR or solver.disabled or system is None or solver.mixed != mixed
            or solver.stream.device_id != gpu._cp.cuda.runtime.getDevice()):
        return False
    # Include two pinned answers even if only one is currently live.
    host = system.slots.nbytes + system.packed.nbytes + 16 * system.n
    if host > 64 * 2**20 or not fem._fits_factor(host / 2**20):
        return False
    free, total = gpu._cp.cuda.runtime.memGetInfo()
    return solver.pool.total_bytes() <= min(2**30, total // 5, free // 4)


def keep(model: ThermalModel, solver: BoardSolver) -> bool:
    """Keep a completed solve only after its private stream has finished."""
    try:
        if model._k is not None and _fits(solver, solver.mixed):
            solver.stream.synchronize()
            entry = _Entry(weakref.ref(model, release), weakref.ref(model._k),
                           solver, solver.stream.device_id)
            old = _swap(entry)
            if old is not None and old.solver is not solver:
                _discard(old)
            return True
    except Exception:
        _log.debug("Unable to keep the board hierarchy", exc_info=True)
    return False


def take_same(model: ThermalModel, mixed: bool) -> BoardSolver | None:
    """A solved-air run on the identical conduction matrix: a rerun after an
    edit to a power or a condition. Its levels only precondition the new
    matrix, whose every answer is checked on the host, so the model that
    kept them need not be the one that runs. *mixed*: the precision the run
    wants (:class:`fyta.thermal.gpu_board.BoardSolver`). Any other entry is
    released."""
    old = _swap(None)
    if old is not None:
        try:
            if (model._k is not None and old.conduction() is model._k
                    and old.solver.stream.device_id == old.device
                    and _fits(old.solver, mixed)):
                old.solver.resume()
                return old.solver
        except Exception:
            _log.debug("Rebuilding the board hierarchy", exc_info=True)
        _discard(old)
    return None


def take(model: ThermalModel, previous: ThermalModel | None) -> BoardSolver | None:
    """Accept only the previous live model already validated for an edited start."""
    old = _swap(None)
    if old is not None:
        try:
            if (previous is not None and old.owner() is previous
                    and model._k is not None and model._k is previous._k is old.conduction()
                    and old.solver.stream.device_id == old.device and _fits(old.solver)):
                old.solver.resume()
                return old.solver
        except Exception:
            _log.debug("Rebuilding the board hierarchy", exc_info=True)
        _discard(old)
    return None
