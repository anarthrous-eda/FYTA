"""Acceleration of the thermal boundary between stacked boards."""
from __future__ import annotations

import numpy as np


class StackPreview:
    """Predict only intermediate wall temperatures on natural-convection stacks.

    The back of the next board warms with this one. This feedback can make a
    simple exchange take dozens of steps. Draft mixes the last two
    updates. Fine only extrapolates an established geometric trend. After
    a prediction, use actual temperatures for at least three exchanges
    in Draft and twenty in Fine before testing for a stop.
    """

    def __init__(self, *, fine: bool = False):
        from fyta.thermal.fem import _Anderson

        self._mix = _Anderson(2)
        self._previous: np.ndarray | None = None
        self._actual: np.ndarray | None = None
        self._off = False
        self._fine = fine
        self._plain = 20 if fine else 3
        self._remaining = 0
        self._delta: np.ndarray | None = None
        self._last = 0

    @staticmethod
    def _put(case, values: np.ndarray) -> None:
        top = case.sides[5]
        held = np.isfinite(case.tfix)
        n = np.count_nonzero(held)
        case.tfix[held] = values[:n]
        top.t[top.t_fixed] = values[n:]

    def apply(self, case, step: int, left: int) -> bool:
        """Set the next air boundary. Return whether a stop is allowed."""
        self._remaining = max(0, self._remaining - 1)
        self._actual = None
        if self._off or left < self._plain or step >= (80 if self._fine else 30):
            return self._remaining == 0
        top = case.sides[5]
        wall = np.r_[case.tfix[np.isfinite(case.tfix)], top.t[top.t_fixed]]
        prev, self._previous = self._previous, wall
        if prev is None or step < 3 or not wall.size:
            return self._remaining == 0
        delta = wall - prev
        change = float(np.max(np.abs(delta)))
        if not np.isfinite(change) or change <= (0.004 if self._fine else 0.055):
            self._off = True
            return self._remaining == 0
        if self._fine:
            correction = self._trend(step, delta, change)
        else:
            correction = self._mix.next(prev, wall) - wall
            extra = float(np.max(np.abs(correction)))
            if not (extra > 0 and np.isfinite(extra)):
                return self._remaining == 0
            correction *= min(1.0, 6 * change / extra, 14.0 / extra)
        if correction is not None:
            self._actual = wall
            self._previous = wall + correction
            self._put(case, self._previous)
            self._last = step
            self._remaining = self._plain
        return self._remaining == 0

    def _trend(self, step: int, delta: np.ndarray, change: float) -> np.ndarray | None:
        """Estimate the remaining warming when both faces move together.

        For successive changes d, r d, the tail after the current one
        is r / (1 − r) times the current change. Estimate r by projecting
        onto the previous change. Allow time for the air to adjust between
        predictions and ignore growing, rotating or rapidly dying trends.
        """
        prev, self._delta = self._delta, delta
        if prev is None or step - self._last < 6:
            return None
        a = float(np.sum(prev * prev))
        b = float(np.sum(delta * delta))
        c = float(np.sum(prev * delta))
        if c < 0.997 * (a * b) ** 0.5 or not 0.3 * a < c < a:
            return None
        return min(c / (a - c), 18.0, 24.0 / change) * delta

    def restore(self, case) -> bool:
        """Undo a failed prediction and keep actual walls from here on."""
        self._off = True
        if self._actual is None:
            return False
        self._put(case, self._actual)
        self._actual = None
        return True
