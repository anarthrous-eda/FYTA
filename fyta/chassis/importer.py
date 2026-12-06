"""Importing a 3D model: read it, find the board, propose a setup.

:func:`propose` reads the file and looks for the design's board in it
(:mod:`fyta.chassis.detect`). With the board found, its placement and the
parts it pairs with the design's are proposed; :func:`setup_for` makes the
:class:`fyta.chassis.setup.ChassisSetup` from the user's choice (a match,
or a placement by hand when the board is not in the file), with a first
role and material for every other part from its name and size.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fyta.chassis.detect import (
    BoardMatch,
    DesignPart,
    PartMatches,
    board_outline,
    choose_orientation,
    design_parts,
    find_board,
)
from fyta.chassis.model import ModelFile, read_model
from fyta.chassis.setup import ChassisSetup, guess


@dataclass
class Proposal:
    model: ModelFile
    matches: list[BoardMatch] = field(default_factory=list)
    design: list[DesignPart] = field(default_factory=list)
    #: The best match's placement after choosing among its equal
    #: orientations, and the parts it pairs.
    placement: np.ndarray | None = None
    paired: PartMatches | None = None

    @property
    def found(self) -> BoardMatch | None:
        return self.matches[0] if self.matches and self.matches[0].detected else None


def propose(path: str | Path, board, bodies: dict | None = None) -> Proposal:
    mf = read_model(path)
    outline = board_outline(board)
    thickness = float(board.stackup.total_thickness_mm)
    design = design_parts(board, bodies)
    out = Proposal(mf, find_board(mf, outline, thickness), design)
    if out.matches:
        out.placement, out.paired = choose_orientation(mf, out.matches[0], outline, design)
    return out


def pairing(proposal: Proposal, board, match: BoardMatch) -> tuple[np.ndarray, PartMatches]:
    """The placement and pairs for one of the proposal's matches."""
    return choose_orientation(proposal.model, match, board_outline(board), proposal.design)


def setup_for(model: ModelFile, to_assembly: np.ndarray, *, board_part: str | None = None,
              paired: PartMatches | None = None, keep: set[str] | None = None) -> ChassisSetup:
    """A setup for *model* placed by *to_assembly*: the board's plate and
    its paired parts left out (those in *keep* stay), the rest with a first
    role and material."""
    m = np.asarray(to_assembly, dtype=np.float64)
    s = ChassisSetup(file=model.path, to_assembly=[[float(x) for x in row] for row in m],
                     board_part=board_part)
    keep = keep or set()
    if paired is not None:
        s.board_parts = {d: p for d, p in paired.paired.items() if p not in keep}
    left = s.left_out()
    for p in model.parts:
        if p.path in left:
            continue
        s.solids[p.path] = guess(p.path, p.product, p.volume_mm3)
    return s


def manual_placement(model: ModelFile, board, *, turn_deg: float = 0.0, flipped: bool = False,
                     offset: tuple[float, float, float] | None = None) -> np.ndarray:
    """A placement by hand: the board turned about the file's z, flipped
    (upside down) if asked, its outline's centre at *offset* (default: the
    model's centre, the board's top face at its middle height)."""
    from fyta.chassis.detect import _placement
    outline = board_outline(board)
    c = outline.centroid
    lo, hi = model.bounds
    if offset is None:
        offset = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]))
    s = -1 if flipped else 1
    m = _placement(2, turn_deg, s, (0.0, 0.0), 0.0)
    # Where the outline's centre goes with no translation; move it there.
    p = m[:3, :3] @ np.array([c.x, c.y, 0.0])
    m[:3, 3] = np.asarray(offset, dtype=np.float64) - p
    return m
