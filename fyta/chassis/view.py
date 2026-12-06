"""What the viewer draws of a 3D model: each part's triangles in the board's
frame, its role, and its temperature after a run (one value for a solid of
one temperature; for a conducting one, each triangle the temperature of the
voxel just inside it). No Qt."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fyta.chassis.setup import ROLE_OFF, ROLE_SHOWN, ChassisSetup

KEY_PREFIX = "model:"


def key_of(path: str) -> str:
    return KEY_PREFIX + path


@dataclass
class DrawnPart:
    key: str
    path: str
    tris: np.ndarray                    # (k, 3, 3), board frame, mm
    role: str
    material: str
    #: Replaced by the design (drawn only when asked for, ghosted).
    replaced: bool = False
    #: Deg C: one value, one per triangle, or None (not solved / no run).
    temps: float | np.ndarray | None = None


def drawn_parts(setup: ChassisSetup, model_file, result=None) -> list[DrawnPart]:
    """Every part of the model, placed in the board's frame (module doc).
    *result*: the run's :class:`fyta.chassis.thermal.ChassisResult`."""
    if model_file is None or setup.to_assembly is None:
        return []
    to_board = setup.to_board()
    left = setup.left_out()
    out: list[DrawnPart] = []
    solved = result.solids if result is not None else {}
    for p in model_file.parts:
        bp = p.transformed(to_board)
        replaced = p.path in left
        ss = setup.solids.get(p.path)
        role = "replaced by the design" if replaced else (ss.role if ss else ROLE_SHOWN)
        temps = None
        sr = solved.get(p.path)
        if sr is not None:
            if sr.t_voxels is not None and sr.centres is not None and len(sr.centres):
                temps = _triangle_temps(bp, sr.centres, sr.t_voxels, sr.h_mm)
            else:
                temps = sr.t_c
        out.append(DrawnPart(key_of(p.path), p.path, bp.tris, role,
                             ss.material if ss else "", replaced, temps))
    return out


def hidden_by_role(parts: list[DrawnPart]) -> set[str]:
    """Parts left out by their role: not drawn unless the user shows them."""
    return {d.key for d in parts if d.role == ROLE_OFF}


def _triangle_temps(part, centres: np.ndarray, temps: np.ndarray, h: float) -> np.ndarray:
    from scipy.spatial import cKDTree
    probe = part.tris.mean(axis=1) - part.normals * (0.5 * h)
    _d, idx = cKDTree(centres).query(probe)
    return np.asarray(temps)[idx]
