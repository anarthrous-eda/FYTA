"""The sourced material and package libraries (``heta/data/*.json``).

Every entry carries a ``source`` (where the number was read) and, where
something was taken as given, an ``assumption``; the report lists the ones a
run used. The files are data, bundled with the frozen build
(``packaging/HETA.spec``).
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


def _data_dir() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        return base / "heta" / "data"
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
