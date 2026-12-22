"""Single-setting experiments. These levels exist only in a measurement child."""
from __future__ import annotations

import runpy
import sys
from dataclasses import replace
from pathlib import Path

VARIANTS = ("board-pass", "cadence", "relaxation", "settling", "larger-grid-cells",
            "smaller-grid-cells", "tighter-tests", "double", "no-nesting", "long-run",
            "draft-cadence", "draft-settling", "thin-pressure", "acceleration",
            "iteration-budget", "extra-fine", "early-tolerance", "growing-interval",
            "estimated-drift", "mesh-transfer", "fine-double", "reference", "nudge",
            "plain-exchange", "plain-nudge", "no-trend", "long-reference", "full-pressure")
#: Exchanges with no extrapolation, stopped by the change per exchange and
#: the two windows of means alone.
PLAIN = {"remaining_share": 0.0, "remaining_floor_k": 0.0, "follow_trend": False}
#: A reference run goes on until the board moves this little per exchange,
#: or for this many air iterations where a plume or wake never lets it.
#: A stack that warms slowly needs the longer one.
REFERENCE_TOL_K = 0.001
REFERENCE_ITERATIONS = 4000
LONG_REFERENCE_ITERATIONS = 20000
#: Far below any tolerance, and enough to move an unsteady wake.
NUDGE_K = 1e-12


def estimated_settle(track, ambient_c, *, window, share, floor_k):
    """An additional stop for readings approaching a limit monotonically.

    For a change shrinking by r at every step, its geometric tail is
    change × r / (1 − r). Use the slowest of the last three ratios.
    Unsteady flows can still settle on the original two-window test.
    """
    import numpy as np

    if len(track) < 6 or len({len(t) for t in track[-5:]}) != 1:
        return False
    changes = np.diff(track[-5:], axis=0)
    if not np.isfinite(changes).all() or np.any(changes[:-1] * changes[1:] < 0):
        return False
    step = np.abs(changes)
    if np.any(step[1:] > step[:-1]):
        return False
    ratio = np.divide(step[1:], step[:-1], out=np.zeros_like(step[1:]),
                      where=step[:-1] > 0).max(axis=0)
    allowed = np.maximum(floor_k, share * np.abs(track[-1] - ambient_c))
    return bool(np.all(step[-1] * ratio < allowed * (1.0 - ratio)))


def configure(name: str) -> list[str]:
    """Change one aspect of Standard, retaining the other settings."""
    from fyta.cfd.quality import AIR_QUALITIES, DRAFT, FINE, STANDARD, AirQuality

    if name == "double":
        return ["air_quality=standard", "air_precision=double"]
    if name == "no-nesting":
        return ["air_quality=standard", "air_nest=false"]
    if name in ("early-tolerance", "growing-interval"):
        class Adaptive(AirQuality):
            def exchange(self, every, remaining, tol_k, change_k):
                if name == "early-tolerance":
                    # A stop candidate is always recomputed at full tolerance.
                    early = 0.02 if change_k is None else min(0.02, 0.02 * change_k)
                    tol_k = max(tol_k, early)
                elif change_k is not None and change_k < 0.5:
                    every *= 2
                return min(every, remaining), tol_k

        key = f"trial-{name}"
        AIR_QUALITIES[key] = Adaptive(key, count_air_steps=name == "growing-interval")
        return [f"air_quality={key}"]
    # Keep these first experiments reproducible after tuning the Draft preset.
    choices = {
        "board-pass": {"single_board_pass": True},
        "cadence": {"every": 15},
        "relaxation": {"relax": 1.0},
        "settling": {"settle_iters": 75, "min_window": 5, "settle_share": 0.01,
                     "settle_floor_k": 0.3, "couple_tol_k": 0.1},
        "larger-grid-cells": {"grid_scale": 1.2},
        "smaller-grid-cells": {"grid_scale": FINE.grid_scale},
        "tighter-tests": {"air_tol": FINE.air_tol, "couple_tol_k": FINE.couple_tol_k,
                          "board_tol_scale": FINE.board_tol_scale,
                          "settle_share": FINE.settle_share, "settle_floor_k": FINE.settle_floor_k},
        "draft-cadence": {"every": DRAFT.every},
        "draft-settling": {"settle_iters": DRAFT.settle_iters, "min_window": DRAFT.min_window,
                           "settle_share": DRAFT.settle_share, "settle_floor_k": DRAFT.settle_floor_k,
                           "couple_tol_k": DRAFT.couple_tol_k},
        "thin-pressure": {"thin_pressure": True},
        "mesh-transfer": {"mesh_transfer": True},
        "acceleration": {"accelerate_stack": True},
        "iteration-budget": {},
        "estimated-drift": {},
        "extra-fine": {"grid_scale": FINE.grid_scale ** 2, "resolve_board": True},
        "fine-double": {},
        # Disable the early stops. Continue to test full convergence,
        # including mass, velocities and temperatures.
        "long-run": {"settle_iters": 100001, **PLAIN},
        # The settled answer a faster Standard is judged against
        # (studies/solve_times/budget.py reads the recorded exchanges).
        "reference": {"settle_iters": 10**7, "couple_tol_k": REFERENCE_TOL_K, **PLAIN},
        # Air iterations left over when a stretch converges early go to
        # further exchanges.
        "long-reference": {"settle_iters": 10**7, "couple_tol_k": REFERENCE_TOL_K,
                           "count_air_steps": True, **PLAIN},
        # Standard's exchanges as they were before the second round, to
        # separate their effect from the faster board solvers.
        "plain-exchange": PLAIN,
        "plain-nudge": PLAIN,
        "nudge": {},
        "no-trend": {"follow_trend": False},
        "full-pressure": {"thin_pressure": False},
    }
    trial = f"trial-{name}"
    base = FINE if name in ("extra-fine", "fine-double") else STANDARD
    AIR_QUALITIES[trial] = replace(base, name=trial, **choices[name])
    settings = [f"air_quality={trial}"]
    if name == "nudge":
        # The same solve as Standard, under Standard's own name.
        return ["air_quality=standard"]
    if name == "long-run":
        settings.append("air_max_iterations=3000")
    if name == "reference":
        settings.append(f"air_max_iterations={REFERENCE_ITERATIONS}")
    if name == "long-reference":
        settings.append(f"air_max_iterations={LONG_REFERENCE_ITERATIONS}")
    if name == "iteration-budget":
        settings.append("air_max_iterations=300")
    if name == "fine-double":
        settings.append("air_precision=double")
    return settings


def main() -> None:
    name = sys.argv.pop(1)
    # Loading the settings imports FYTA and can set OPENBLAS_NUM_THREADS.
    # Match the control's import order before touching any solver module.
    if "--app-start" not in sys.argv:
        import numpy  # noqa: F401
    for setting in configure(name):
        sys.argv += ["--set", setting]
    profile = Path(__file__).resolve().parents[2] / "tools/profile_solve.py"
    if name.endswith("nudge"):
        from unittest.mock import patch

        from fyta.cfd import coupling

        original_solve = coupling._solve_coupled

        def nudged(*args, ambient_c, **kwargs):
            return original_solve(*args, ambient_c=ambient_c + NUDGE_K, **kwargs)

        with patch.object(coupling, "_solve_coupled", nudged):
            runpy.run_path(str(profile), run_name="__main__")
        return
    if name == "estimated-drift":
        from unittest.mock import patch

        from fyta.cfd import coupling

        original = coupling.settled

        def settled(*args, **kwargs):
            return original(*args, **kwargs) or estimated_settle(*args, **kwargs)

        with patch.object(coupling, "settled", settled):
            runpy.run_path(str(profile), run_name="__main__")
        return
    runpy.run_path(str(profile), run_name="__main__")


if __name__ == "__main__":
    main()
