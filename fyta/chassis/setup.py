"""What the user set up for a 3D model around the board.

:class:`ChassisSetup` is kept in :attr:`fyta.settings.ThermalSettings.chassis`
(a dict), so a scenario can change it like any other condition (take the lid
away, change a gap pad, make the walls steel). It holds:

* the model's **file** (absolute in memory; stored relative to the design's
  folder when it is under it) and the 4x4 **placement** of the board's frame
  in the file's (:attr:`to_assembly`; None until the model is placed);
* the board's own plate in the file and the parts the design replaces
  (:attr:`replaced`), left out of the solve and the drawing;
* each other part's :class:`SolidSetup`: its **role**, material, emissivity
  and any power of its own;
* the user's choices on the proposed **contacts** (on / off, the interface's
  area resistance), keyed by the pair, so they survive the contacts being
  found again;
* whether the model **is the enclosure** (its inside air found from its own
  balance) and the voxel size for conducting parts (None: automatic).

The board's frame is FYTA's: x, y as the design's, z = 0 on the top face,
the board from z = -thickness to 0.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

ROLE_SOLID = "one temperature"
ROLE_CONDUCTING = "conducting"
ROLE_SHOWN = "shown only"
ROLE_OFF = "left out"
ROLES = (ROLE_SOLID, ROLE_CONDUCTING, ROLE_SHOWN, ROLE_OFF)
#: Roles that take part in the solve.
SOLVED = (ROLE_SOLID, ROLE_CONDUCTING)

DEFAULT_MATERIAL = "Aluminium 6061-T6"
#: Assumption: a dry metal-to-metal joint at light screw pressure, no
#: interface material: 3 K cm^2/W, a joint conductance of about 3 300
#: W/(m^2 K) (bare aluminium joints at low pressure are of the order of 1 - 5
#: K cm^2/W in the contact-resistance literature reviewed by Yovanovich,
#: IEEE Trans. Components and Packaging Technologies 28 (2005); not a value
#: read from a table). Set an interface where there is one.
DEFAULT_JOINT_K_CM2_W = 3.0


@dataclass(frozen=True)
class ChassisMaterial:
    name: str
    k: float
    emissivity: float
    note: str = ""


@cache
def materials() -> dict[str, ChassisMaterial]:
    p = Path(__file__).resolve().parents[1] / "data" / "chassis_materials.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    return {n: ChassisMaterial(n, float(d["k"]), float(d["emissivity"]), d.get("note", ""))
            for n, d in doc["materials"].items()}


def material(name: str | None) -> ChassisMaterial:
    m = materials()
    return m.get(name or "", m[DEFAULT_MATERIAL])


@dataclass
class SolidSetup:
    role: str = ROLE_SOLID
    material: str = DEFAULT_MATERIAL
    #: None: the material's.
    emissivity: float | None = None
    #: Heat it makes itself (W): a power supply, another board's chip.
    power_w: float = 0.0
    #: None: the material's.
    k: float | None = None

    def k_w_mk(self) -> float:
        return self.k if self.k is not None else material(self.material).k

    def eps(self) -> float:
        return self.emissivity if self.emissivity is not None else material(
            self.material).emissivity

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "material": self.material}
        if self.emissivity is not None:
            d["emissivity"] = self.emissivity
        if self.power_w:
            d["power_w"] = self.power_w
        if self.k is not None:
            d["k"] = self.k
        return d

    @classmethod
    def from_dict(cls, d: Any) -> SolidSetup:
        out = cls()
        if not isinstance(d, dict):
            return out
        if d.get("role") in ROLES:
            out.role = d["role"]
        if isinstance(d.get("material"), str):
            out.material = d["material"]
        for k in ("emissivity", "k"):
            try:
                v = d.get(k)
                setattr(out, k, None if v is None else float(v))
            except (TypeError, ValueError):
                pass
        try:
            out.power_w = max(float(d.get("power_w", 0.0) or 0.0), 0.0)
        except (TypeError, ValueError):
            pass
        return out


@dataclass
class ContactChoice:
    on: bool = True
    #: The interface's area resistance (K cm^2/W); None: by the gap (air
    #: across a gap, :data:`DEFAULT_JOINT_K_CM2_W` for a dry joint).
    r_k_cm2_w: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"on": self.on}
        if self.r_k_cm2_w is not None:
            d["r_k_cm2_w"] = self.r_k_cm2_w
        return d


@dataclass
class ChassisSetup:
    file: str = ""
    #: Board frame -> file frame, 4x4; None until placed.
    to_assembly: list[list[float]] | None = None
    board_part: str | None = None
    #: Board parts the design replaces (designator -> part path).
    board_parts: dict[str, str] = field(default_factory=dict)
    #: Further parts left out because the design replaces them.
    replaced: list[str] = field(default_factory=list)
    solids: dict[str, SolidSetup] = field(default_factory=dict)
    contacts: dict[str, ContactChoice] = field(default_factory=dict)
    enclosure: bool = False
    #: Voxel size for conducting parts (mm); None: automatic.
    voxel_mm: float | None = None
    #: Off: the model is kept but not solved (nor its contacts).
    active: bool = True

    @property
    def placed(self) -> bool:
        return bool(self.file) and self.to_assembly is not None

    def matrix(self) -> np.ndarray:
        return np.asarray(self.to_assembly if self.to_assembly is not None else np.eye(4),
                          dtype=np.float64)

    def to_board(self) -> np.ndarray:
        """File frame -> board frame."""
        return np.linalg.inv(self.matrix())

    def left_out(self) -> set[str]:
        out = set(self.replaced) | set(self.board_parts.values())
        if self.board_part:
            out.add(self.board_part)
        return out

    def solid(self, path: str) -> SolidSetup:
        if path not in self.solids:
            self.solids[path] = SolidSetup()
        return self.solids[path]

    def contact(self, key: str) -> ContactChoice:
        return self.contacts.get(key, ContactChoice())

    # --- persistence ----------------------------------------------------------

    def to_dict(self, design_dir: Path | None = None) -> dict[str, Any]:
        f = self.file
        if f and design_dir is not None:
            try:
                f = Path(f).resolve().relative_to(Path(design_dir).resolve()).as_posix()
            except ValueError:
                pass
        return {
            "file": f,
            "to_assembly": self.to_assembly,
            "board_part": self.board_part,
            "board_parts": dict(self.board_parts),
            "replaced": list(self.replaced),
            "solids": {k: v.to_dict() for k, v in sorted(self.solids.items())},
            "contacts": {k: v.to_dict() for k, v in sorted(self.contacts.items())},
            "enclosure": self.enclosure,
            "voxel_mm": self.voxel_mm,
            "active": self.active,
        }

    @classmethod
    def from_dict(cls, d: Any, design_dir: Path | None = None) -> ChassisSetup:
        out = cls()
        if not isinstance(d, dict) or not d:
            return out
        f = str(d.get("file") or "")
        if f and design_dir is not None and not Path(f).is_absolute():
            f = str(Path(design_dir) / f)
        out.file = f
        m = d.get("to_assembly")
        try:
            arr = np.asarray(m, dtype=np.float64)
            if arr.shape == (4, 4) and np.isfinite(arr).all():
                out.to_assembly = [[float(x) for x in row] for row in arr]
        except (TypeError, ValueError):
            pass
        bp = d.get("board_part")
        out.board_part = str(bp) if bp else None
        if isinstance(d.get("board_parts"), dict):
            out.board_parts = {str(k): str(v) for k, v in d["board_parts"].items()}
        out.replaced = [str(x) for x in d.get("replaced") or () if isinstance(x, str)]
        if isinstance(d.get("solids"), dict):
            out.solids = {str(k): SolidSetup.from_dict(v) for k, v in d["solids"].items()}
        if isinstance(d.get("contacts"), dict):
            for k, v in d["contacts"].items():
                if isinstance(v, dict):
                    r = v.get("r_k_cm2_w")
                    try:
                        r = None if r is None else max(float(r), 0.0)
                    except (TypeError, ValueError):
                        r = None
                    out.contacts[str(k)] = ContactChoice(bool(v.get("on", True)), r)
        out.enclosure = bool(d.get("enclosure", False))
        try:
            v = d.get("voxel_mm")
            out.voxel_mm = None if v in (None, "", 0) else max(float(v), 0.05)
        except (TypeError, ValueError):
            out.voxel_mm = None
        out.active = bool(d.get("active", True))
        return out


_HARDWARE = re.compile(r"screw|bolt|nut\b|washer|rivet|insert|clip", re.I)
_GUESSES = (
    (re.compile(r"pad|tim\b|thermal.?interface", re.I), "Gap pad (3 W/(m K))"),
    (re.compile(r"standoff|spacer|stand.?off", re.I), "Brass (C36000)"),
    (re.compile(r"steel|sheet|cover_st|_st\b", re.I), "Steel, low carbon (AISI 1010)"),
    (re.compile(r"cast|die|lid|base|heat.?spread", re.I), "Aluminium A380 (die cast)"),
    (re.compile(r"plastic|abs|shell|housing|boss", re.I), "ABS"),
    (re.compile(r"pcb|board|card|mezz", re.I), "Circuit board (effective)"),
    (re.compile(r"asic|chip|ic\b|bga|qfn|package", re.I), "Package (moulded plastic)"),
)


def guess(path: str, product: str, volume_mm3: float) -> SolidSetup:
    """A first role and material for a part, from its name and size: small
    hardware (screws, nuts) shown only; the rest one temperature, of a
    material its name suggests. The user confirms them."""
    name = f"{path} {product}"
    s = SolidSetup()
    if _HARDWARE.search(name) or volume_mm3 < 20.0:
        s.role = ROLE_SHOWN
        s.material = "Steel, low carbon (AISI 1010)"
        return s
    for rx, mat in _GUESSES:
        if rx.search(name):
            s.material = mat
            break
    return s


def contact_key(a: str, b: str) -> str:
    return f"{a}|{b}"
