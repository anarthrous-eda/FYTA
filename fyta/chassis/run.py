"""The chassis in a run: from the settings to the add-on, the air map and
the solve (:func:`fyta.analysis.run_analysis` calls :func:`prepare` after
building the board's model and :func:`solve` instead of the model's own
solve when there is a chassis)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fyta.chassis.setup import ROLE_OFF, ChassisSetup

log = logging.getLogger(__name__)


@dataclass
class ChassisRun:
    setup: ChassisSetup
    model_file: Any
    solids: Any                       # ChassisSolids
    air: Any = None                   # AirMap, enclosure only
    enclosure: Any = None             # EnclosureResult after the solve
    notes: list[str] = field(default_factory=list)
    #: Board frame triangles of every drawn part, for the viewer.
    to_board: np.ndarray | None = None


def setup_of(settings, design_dir: Path | None) -> ChassisSetup | None:
    s = ChassisSetup.from_dict(settings.chassis, design_dir)
    return s if s.placed and s.active else None


def air_voxel_mm(lo: np.ndarray, hi: np.ndarray) -> float:
    """The inside / outside map's voxel: a 250th of the model's diagonal,
    0.5 to 3 mm (walls thinner than it still block the air: their surface
    is marked)."""
    return float(np.clip(np.linalg.norm(hi - lo) / 250.0, 0.5, 3.0))


def prepare(settings, board, model, bodies: dict | None, design_dir: Path | None,
            detail=None) -> ChassisRun | None:
    """The chassis add-on for *model*, appended to its extras; None when
    there is no placed, active chassis or nothing in it to solve."""
    setup = setup_of(settings, design_dir)
    if setup is None:
        return None
    from fyta.chassis.detect import board_outline
    from fyta.chassis.model import prism_tris, read_model
    from fyta.chassis.thermal import build_chassis
    try:
        mf = read_model(setup.file)
    except Exception as e:  # noqa: BLE001 - the board solves without it
        log.warning("Chassis model %s not read: %s", setup.file, e)
        return ChassisRun(setup, None, None, notes=[f"The 3D model {Path(setup.file).name} "
                                                    f"could not be read ({e}); left out."])
    outline = board_outline(board)
    thickness = float(board.stackup.total_thickness_mm)
    to_board = setup.to_board()
    notes: list[str] = []
    air = None
    enclosed = False
    if setup.enclosure:
        from fyta.chassis.voxel import air_map
        skip = setup.left_out()
        tris = [p.transformed(to_board).tris for p in mf.parts
                if p.path not in skip and setup.solid(p.path).role != ROLE_OFF]
        tris.append(prism_tris(outline, -thickness, 0.0))
        allv = np.concatenate([t.reshape(-1, 3) for t in tris])
        h = air_voxel_mm(allv.min(axis=0), allv.max(axis=0))
        air = air_map(tris, h)
        c = outline.representative_point()
        where = air.classify(np.array([[c.x, c.y, 0.75 * h + 0.5]]))[0]
        if not air.enclosed:
            notes.append("The 3D model does not close around the board (an opening wider "
                         f"than about {h:.1f} mm): taken as open, its parts in the room's air.")
            air = None
        elif where != 2:
            notes.append("The board is not inside the 3D model's enclosed air: taken as "
                         "open, its parts in the room's air.")
            air = None
        else:
            enclosed = True
            notes.append(f"Enclosed air {air.inside_volume_mm3 / 1e6:.3g} L "
                         f"(found on a {h:.2g} mm grid).")
    solids = build_chassis(setup, mf, outline, thickness, model, bodies, air=air,
                           settings=settings, enclosed=enclosed)
    if solids is None:
        return ChassisRun(setup, mf, None, notes=notes + [
            "No part of the 3D model takes part in the solve (every part is shown only, "
            "left out or replaced by the design)."])
    model.extras.append(solids)
    model._k = None              # the conduction matrix gains the solids
    if detail is not None:
        n = solids.size(model)
        detail(f"chassis: {len(solids.solids)} solid(s), {n} unknown(s), "
               f"{len(solids.links)} contact(s)")
    run = ChassisRun(setup, mf, solids, air=air, notes=notes, to_board=to_board)
    return run


def solve(run: ChassisRun, model, settings, solve_settings, board, *, tol_k: float,
          on_step=None, detail=None):
    """The board's solve with the chassis: in its enclosure when it is one."""
    if run.solids is not None and run.solids.enclosed:
        from fyta.chassis.enclosure import solve_enclosed
        result, enc = solve_enclosed(model, run.solids, settings, tol_k=tol_k,
                                     on_step=on_step)
        run.enclosure = enc
        return result
    return model.solve(solve_settings.ambient_c, tol_k=tol_k, on_step=on_step,
                       t_surround_c=solve_settings.t_surround_c)
