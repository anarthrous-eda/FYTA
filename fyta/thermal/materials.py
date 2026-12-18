"""The sourced material and package libraries (``fyta/data/*.json``).

Every entry carries a ``source`` (where the number was read) and, where
something was taken as given, an ``assumption``; the report lists the ones a
run used. The files are data, bundled with the frozen build
(``packaging/FYTA.spec``).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DEFAULT_CONDUCTOR = "Copper (PCB foil)"
DEFAULT_DIELECTRIC = "FR-4 (generic)"
DEFAULT_SOLDERMASK = "Soldermask (LPI)"
DEFAULT_EMISSIVITY = "Soldermask / laminate"
DEFAULT_PACKAGE_EMISSIVITY = "Package (moulded plastic)"
#: What fills a plated barrel's bore (``via_fills`` in materials.json).
FILL_EPOXY = "Non-conductive epoxy"
FILL_PASTE = "Conductive paste (silver-coated copper epoxy)"
FILL_SOLDER = "Solder (SAC305)"
FILL_COPPER = "Copper (plated shut)"
#: The fill taken for a via the design says is filled without naming a
#: material FYTA knows: the usual one, and the one that changes least.
DEFAULT_VIA_FILL = FILL_EPOXY
#: A copper coin's material (``coins`` in materials.json) when none is chosen.
DEFAULT_COIN = "Copper C1100 (ETP)"
#: Solar (short-wave) absorptivity (``solar_absorptivity`` in materials.json).
DEFAULT_SOLAR_BOARD = "Soldermask, green"
DEFAULT_SOLAR_PACKAGE = "Package (black moulding)"
DEFAULT_SOLAR_BOX = "Aluminium, anodised"
#: Peak sun used for outdoor equipment tests: MIL-STD-810 Method 505's
#: 1120 W/m^2 ("the requirement for peak radiation intensity at 1120 W/m2
#: has changed little over the history of the Solar Radiation test",
#: https://nts.com/?p=4313, search snippet read 6 Dec 2026).
SUN_PEAK_W_M2 = 1120.0


def _data_dir() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        return base / "fyta" / "data"
    return Path(__file__).resolve().parents[1] / "data"


@cache
def _load(name: str) -> dict:
    with open(_data_dir() / name, encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True, slots=True)
class Dielectric:
    name: str
    k_xy: float
    k_z: float
    source: str
    assumption: str


@dataclass(frozen=True, slots=True)
class Conductor:
    name: str
    k: float
    source: str
    assumption: str


@dataclass(frozen=True, slots=True)
class Emissivity:
    name: str
    value: float
    source: str
    assumption: str


@dataclass(frozen=True, slots=True)
class ViaFill:
    """What fills a barrel's bore. ``k`` (W/(m K)) is None for copper plated
    shut: the board's own conductor is used."""
    name: str
    k: float | None
    source: str
    assumption: str


@dataclass(frozen=True, slots=True)
class Package:
    """A library package's JEDEC metrics (C/W); ``None`` where the data
    sheet gives none."""
    name: str
    example_part: str
    package: str
    body_mm: tuple[float, float]
    theta_ja: float | None
    theta_jc_top: float | None
    theta_jb: float | None
    psi_jt: float | None
    psi_jb: float | None
    theta_jc_bot: float | None
    tj_max_c: float | None
    source: str
    note: str

    @property
    def two_resistor(self) -> bool:
        return self.theta_jb is not None and self.theta_jc_top is not None


def dielectrics() -> dict[str, Dielectric]:
    return {k: Dielectric(k, float(v["k_xy"]), float(v["k_z"]), v["source"], v["assumption"])
            for k, v in _load("materials.json")["dielectrics"].items()}


def conductors() -> dict[str, Conductor]:
    return {k: Conductor(k, float(v["k"]), v["source"], v["assumption"])
            for k, v in _load("materials.json")["conductors"].items()}


def emissivities() -> dict[str, Emissivity]:
    return {k: Emissivity(k, float(v["value"]), v["source"], v["assumption"])
            for k, v in _load("materials.json")["emissivity"].items()}


def solar_absorptivities() -> dict[str, Emissivity]:
    """Solar absorptivities, as :class:`Emissivity` records (a value with
    its source and assumption)."""
    return {k: Emissivity(k, float(v["value"]), v["source"], v["assumption"])
            for k, v in _load("materials.json")["solar_absorptivity"].items()}


def via_fills() -> dict[str, ViaFill]:
    return {k: ViaFill(k, None if v["k"] is None else float(v["k"]), v["source"],
                       v["assumption"])
            for k, v in _load("materials.json")["via_fills"].items()}


def coin_materials() -> dict[str, Conductor]:
    """Solid metals a copper coin can be made of, as :class:`Conductor`
    records (isotropic: one k)."""
    return {k: Conductor(k, float(v["k"]), v["source"], v["assumption"])
            for k, v in _load("materials.json")["coins"].items()}


def packages() -> dict[str, Package]:
    out: dict[str, Package] = {}
    for k, v in _load("packages.json")["packages"].items():
        out[k] = Package(
            name=k, example_part=v["example_part"], package=v["package"],
            body_mm=(float(v["body_mm"][0]), float(v["body_mm"][1])),
            theta_ja=v["theta_ja"], theta_jc_top=v["theta_jc_top"], theta_jb=v["theta_jb"],
            psi_jt=v["psi_jt"], psi_jb=v["psi_jb"], theta_jc_bot=v["theta_jc_bot"],
            tj_max_c=v["tj_max_c"], source=v["source"], note=v["note"])
    return out
