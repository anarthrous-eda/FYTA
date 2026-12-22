"""Solved-air presets, independent of the board mesh and the chosen physics.

Keep this module light. Reading project settings and displaying the effective
grid in a report should not load the CFD solver, Numba or CuPy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TypedDict

MISSING_BOARD = ("The air grid missed the board. The air cannot carry heat from the board "
                 "faces. Reduce the smallest air cell size and rerun before using these results.")

# A comparison with Standard measures sensitivity to the faster solver.
# It cannot bound the difference from a physical temperature measurement.
DRAFT_TARGET_PERCENT = 3.0
DRAFT_GUIDANCE = (f"The screening target is a change of at most {DRAFT_TARGET_PERCENT:g}% "
                  "of each part's temperature rise on Standard. Larger changes are possible. "
                  "Check temperatures and margins with Standard.")
DRAFT_WARNING = "Draft solved air has reduced accuracy. " + DRAFT_GUIDANCE


class SettlingRange(TypedDict):
    """The widest swing among the readings in the mean-temperature test."""
    at: str
    window: int
    minimum_c: float
    maximum_c: float
    range_k: float
    mean_change_k: float


def settling_note(span: SettlingRange | None) -> str:
    if span is None:
        return ""
    return (f"The largest range among monitored temperatures over the last {span['window']} "
            f"exchanges was {span['range_k']:.3g} K at {span['at']}. Its mean changed by "
            f"{span['mean_change_k']:.3g} K from the preceding window.")


@dataclass(frozen=True)
class AirQuality:
    name: str
    every: int = 25
    relax: float = 0.7
    air_tol: float = 1e-5
    couple_tol_k: float = 0.05
    settle_iters: int = 250
    min_window: int = 5
    settle_share: float = 0.005
    settle_floor_k: float = 0.2
    grid_scale: float = 1.0
    board_tol_scale: float = 1.0
    single_board_pass: bool = False
    mesh_transfer: bool = False
    thin_pressure: bool = False
    accelerate_stack: bool = False
    resolve_board: bool = False
    check_stack: bool = False
    count_air_steps: bool = False
    #: Stop on the change still to come (:func:`fyta.cfd.coupling.stop_test`):
    #: every watched temperature within this share of its rise, or this many
    #: kelvin, of where it is heading. Both zero: the two tests above.
    remaining_share: float = 0.0
    remaining_floor_k: float = 0.0
    #: Follow a steady trend in the air beside the board ahead of the
    #: exchanges (:class:`fyta.cfd.coupling.Trend`).
    follow_trend: bool = False

    @property
    def estimates(self) -> bool:
        return self.remaining_share > 0 or self.remaining_floor_k > 0

    @property
    def approximate(self) -> bool:
        return self.name == "draft"

    @property
    def label(self) -> str:
        return "Draft (reduced accuracy)" if self.approximate else self.name.title()

    def grid(self, fine_mm: float, max_mm: float) -> tuple[float, float]:
        """Refine the entered cell sizes without overwriting them on save."""
        return fine_mm * self.grid_scale, max_mm * self.grid_scale

    def for_flow(self, *, nested: bool, forced: bool, stack: bool = False) -> AirQuality:
        """Give a forced wake time to pass between grids and a stack time to stop warming."""
        if self == DRAFT and nested and forced:
            return replace(self, every=25, relax=0.7, settle_iters=100, min_window=4)
        if self.check_stack and stack and not forced:
            # The back of the neighbouring board follows this one. On the
            # vented example a change of 0.025 K still left 0.42 K of drift.
            return replace(self, couple_tol_k=0.001, settle_share=0.0, settle_floor_k=0.01,
                           accelerate_stack=True, count_air_steps=True)
        return self

    def exchange(self, every: int, remaining: int, tol_k: float,
                 change_k: float | None) -> tuple[int, float]:
        """Air step allowance and board tolerance for the next exchange."""
        return min(every, remaining), tol_k

    def describe(self, tol_k: float) -> str:
        steps = "one board pass per exchange, a full solve at the end, " if self.single_board_pass else ""
        detail = ""
        if self.mesh_transfer:
            detail += " The air samples temperatures directly on the board mesh."
        if self.accelerate_stack:
            detail += " A stack may use predicted wall temperatures between board solves."
        if self.resolve_board:
            detail += " Thin boards get finer cells through their thickness if their faces would merge."
        if self.check_stack and not self.count_air_steps:
            detail += (" For natural flow between stacked boards the change test is 0.001 K"
                       " and the mean test is 0.01 K. Early wall temperatures may be predicted.")
        cadence = str(self.every)
        if self == DRAFT:
            cadence += " (25 for forced flow on nested grids)"
        if self.estimates:
            stop = (f"The change still to come in each monitored temperature must be within "
                    f"{self.remaining_share:.3%} of its rise or {self.remaining_floor_k:g} K, "
                    f"whichever is larger. Where the temperatures wander, the board is solved "
                    f"against the mean air of several exchanges.")
        else:
            stop = (f"The air must converge and the board move less than {self.couple_tol_k:g} K, "
                    f"or the mean temperatures must settle within {self.settle_share:.2%} of "
                    f"their rise or {self.settle_floor_k:g} K, whichever is larger.")
        if self.follow_trend:
            detail += " A steady trend in the air beside the board may be followed ahead."
        return (f"{self.label}. Up to {cadence} air iterations per exchange, "
                f"{steps}board tolerance {tol_k * self.board_tol_scale:g} K. {stop}{detail}")


# Half of the 0.2 K or 0.25 % that Standard may differ from a settled run
# (studies/solve_times/budget.py). The other half is for a plume's wander.
# Where the air converges before an exchange is due, as between stacked
# boards, the iterations left over go to further exchanges.
# The shorter pressure calculation on thin grids moves a stacked board's
# answer by about 0.01 K against its settled run. Sampling the board on its
# own elements interpolates the finite-element field as the board model
# has it, and needs no triangulation of every node (2 s on a large board).
STANDARD = AirQuality("standard", remaining_share=0.00125, remaining_floor_k=0.1,
                      follow_trend=True, count_air_steps=True, thin_pressure=True,
                      mesh_transfer=True)
DRAFT = AirQuality("draft", every=12, relax=1.0, couple_tol_k=0.1, settle_iters=36, min_window=3,
                   settle_share=0.0125, settle_floor_k=0.3, single_board_pass=True,
                   thin_pressure=True, accelerate_stack=True, mesh_transfer=True)
FINE = AirQuality("fine", grid_scale=0.8, air_tol=5e-6, couple_tol_k=0.025, resolve_board=True,
                  check_stack=True,
                  settle_share=0.0025, settle_floor_k=0.1, board_tol_scale=0.5)
AIR_QUALITIES = {q.name: q for q in (DRAFT, STANDARD, FINE)}


def quality_for(settings) -> AirQuality:
    return AIR_QUALITIES.get(getattr(settings, "air_quality", "standard"), STANDARD)
