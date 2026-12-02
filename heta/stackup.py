# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/stackup.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
"""The board stackup as signal-integrity work needs it.

Built from the importer's ply list (:class:`RawStackPly`) when the design has
one, otherwise from FYPA's flattened per-copper-layer gaps
(:class:`RawStackupLayer`). Gives, for each copper layer, the dielectric to
the copper above and below (thickness and Dk) and the soldermask over the
outer layers.

Conventions: millimetres; ``z`` is depth below the top surface of the top
copper, increasing downwards. A gap made of several plies reports the
series-combined Dk ``h / sum(h_i / Dk_i)``, which is exact for a field running
straight through the plies (parallel-plate capacitance). FYPA's importer uses
a thickness-weighted mean instead; the two differ by a few percent when the
plies' Dk differ.

What is left out: copper roughness, resin-rich regions, Dk frequency
dependence, and anisotropy.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from heta.importers.altium.extract import (
    STACK_PLY_COPPER,
    STACK_PLY_DIELECTRIC,
    STACK_PLY_SOLDERMASK,
    ExtractedProject,
    RawStackPly,
)

#: Dk used for a dielectric ply that stores none. FYPA's AC default.
DEFAULT_DIELECTRIC_DK = 4.5
#: Dk used for a soldermask ply that stores none (typical LPI mask).
DEFAULT_SOLDERMASK_DK = 3.5


@dataclass(frozen=True, slots=True)
class Ply:
    """One physical layer. ``dk_assumed`` is True when the design stored no
    Dk and a default was used; ``overridden`` names the values the user
    changed in the stackup editor."""
    name: str
    kind: str
    thickness_mm: float
    dk: float | None
    df: float | None
    dk_assumed: bool
    layer_id: int
    z_top_mm: float
    overridden: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Gap:
    """The dielectric between two adjacent copper layers."""
    plies: tuple[Ply, ...]

    @property
    def thickness_mm(self) -> float:
        return sum(p.thickness_mm for p in self.plies)

    @property
    def dk(self) -> float:
        """Series-combined Dk across the plies (see module docstring)."""
        h = self.thickness_mm
        if h <= 0.0:
            return 1.0
        return h / sum(p.thickness_mm / (p.dk or 1.0) for p in self.plies)

    @property
    def dk_assumed(self) -> bool:
        return any(p.dk_assumed for p in self.plies)


@dataclass(frozen=True, slots=True)
class CopperLayer:
    """A copper layer with the dielectric on each side.

    ``above`` / ``below`` are ``None`` on the outer faces; the soldermask
    there is :attr:`mask` instead."""
    layer_id: int
    name: str
    index: int
    thickness_mm: float
    z_top_mm: float
    is_plane: bool
    plane_net: str | None
    above: Gap | None
    below: Gap | None
    mask: Ply | None

    @property
    def is_outer(self) -> bool:
        return self.above is None or self.below is None


@dataclass(frozen=True, slots=True)
class Stackup:
    plies: tuple[Ply, ...]
    copper: tuple[CopperLayer, ...]
    notes: tuple[str, ...]

    @property
    def total_thickness_mm(self) -> float:
        return sum(p.thickness_mm for p in self.plies)

    def layer(self, layer_id: int) -> CopperLayer:
        for c in self.copper:
            if c.layer_id == layer_id:
                return c
        raise KeyError(f"no copper layer with id {layer_id}")

    def has_layer(self, layer_id: int) -> bool:
        return any(c.layer_id == layer_id for c in self.copper)

    def dielectric_between(self, a: int, b: int) -> float:
        """Distance in mm between the facing surfaces of copper layers *a*
        and *b*: the dielectric between them plus any copper layers in
        between (which count as their full thickness)."""
        la, lb = self.layer(a), self.layer(b)
        upper, lower = (la, lb) if la.index < lb.index else (lb, la)
        if upper.index == lower.index:
            return 0.0
        return lower.z_top_mm - (upper.z_top_mm + upper.thickness_mm)


def _with_defaults(raw: RawStackPly) -> tuple[float | None, bool]:
    if raw.kind == STACK_PLY_COPPER:
        return None, False
    if raw.dk is not None:
        return raw.dk, False
    if raw.kind == STACK_PLY_SOLDERMASK:
        return DEFAULT_SOLDERMASK_DK, True
    return DEFAULT_DIELECTRIC_DK, True


def _plies_from_flat(proj: ExtractedProject) -> list[RawStackPly]:
    """Plies rebuilt from FYPA's per-copper-layer gaps, for a design with no
    physical stack. The gap stored below the last copper layer is dropped:
    it is not between two copper layers (on Altium boards it is the bottom
    soldermask)."""
    by_id = {s.layer_id: s for s in proj.stackup}
    order = proj.enabled_copper_layer_ids()
    out: list[RawStackPly] = []
    for i, lid in enumerate(order):
        s = by_id[lid]
        out.append(RawStackPly(name=s.name, kind=STACK_PLY_COPPER,
                               thickness_mm=s.copper_thickness_mm, layer_id=lid))
        if i + 1 < len(order) and s.dielectric_thickness_mm > 0.0:
            out.append(RawStackPly(
                name=f"{s.name} gap", kind=STACK_PLY_DIELECTRIC,
                thickness_mm=s.dielectric_thickness_mm,
                dk=s.dielectric_dk, df=s.dielectric_df))
    return out


def build_stackup(proj: ExtractedProject,
                  overrides: Mapping[str, Mapping[str, float]] | None = None
                  ) -> Stackup:
    """The :class:`Stackup` of an imported design.

    ``overrides`` maps a ply name to new ``thickness_mm`` / ``dk`` / ``df``
    values (the stackup editor's changes, saved in the project file). Dk is
    not overridden on copper plies. An override naming no ply is reported in
    the notes."""
    overrides = overrides or {}
    notes: list[str] = []
    enabled = proj.enabled_copper_layer_ids()
    raw = list(proj.stack_plies)
    if raw:
        ply_ids = [p.layer_id for p in raw if p.kind == STACK_PLY_COPPER]
        unmatched = [p.name for p in raw if p.kind == STACK_PLY_COPPER and p.layer_id == 0]
        if unmatched or sorted(ply_ids) != sorted(enabled):
            notes.append(
                "The physical stack does not match the enabled copper layers "
                f"({', '.join(unmatched) or 'layer set differs'}); "
                "using the per-layer stackup instead.")
            raw = []
    if not raw:
        raw = _plies_from_flat(proj)
        if raw:
            notes.append("No ply-by-ply stack in the design: dielectric gaps "
                         "come from the per-layer stackup and no soldermask "
                         "is modelled.")

    plies: list[Ply] = []
    z = 0.0
    # z = 0 is the top face of the top copper; a top mask sits above it.
    first_cu = next((i for i, p in enumerate(raw) if p.kind == STACK_PLY_COPPER), 0)
    z -= sum(p.thickness_mm for p in raw[:first_cu])
    for p in raw:
        dk, assumed = _with_defaults(p)
        thickness, df = p.thickness_mm, p.df
        changed: list[str] = []
        ov = overrides.get(p.name) or {}
        if "thickness_mm" in ov:
            thickness = float(ov["thickness_mm"])
            changed.append("thickness_mm")
        if p.kind != STACK_PLY_COPPER:
            if "dk" in ov:
                dk, assumed = float(ov["dk"]), False
                changed.append("dk")
            if "df" in ov:
                df = float(ov["df"])
                changed.append("df")
        plies.append(Ply(name=p.name, kind=p.kind, thickness_mm=thickness,
                         dk=dk, df=df, dk_assumed=assumed,
                         layer_id=p.layer_id, z_top_mm=z,
                         overridden=tuple(changed)))
        z += thickness
    unknown = sorted(set(overrides) - {p.name for p in raw})
    if unknown:
        notes.append(f"Stackup overrides for {', '.join(unknown)} match no layer "
                     "in the design and are not used.")

    assumed_names = [p.name for p in plies if p.dk_assumed]
    if assumed_names:
        notes.append(f"No Dk stored for {', '.join(assumed_names)}; assumed "
                     f"{DEFAULT_DIELECTRIC_DK:g} (dielectric) / "
                     f"{DEFAULT_SOLDERMASK_DK:g} (soldermask).")

    by_id = {s.layer_id: s for s in proj.stackup}
    cu_idx = [i for i, p in enumerate(plies) if p.kind == STACK_PLY_COPPER]
    copper: list[CopperLayer] = []
    for n, i in enumerate(cu_idx):
        p = plies[i]
        prev_i = cu_idx[n - 1] if n > 0 else None
        next_i = cu_idx[n + 1] if n + 1 < len(cu_idx) else None
        above = Gap(tuple(plies[prev_i + 1:i])) if prev_i is not None else None
        below = Gap(tuple(plies[i + 1:next_i])) if next_i is not None else None
        mask = None
        if above is None:
            mask = next((q for q in reversed(plies[:i]) if q.kind == STACK_PLY_SOLDERMASK), None)
        elif below is None:
            mask = next((q for q in plies[i + 1:] if q.kind == STACK_PLY_SOLDERMASK), None)
        rs = by_id.get(p.layer_id)
        copper.append(CopperLayer(
            layer_id=p.layer_id, name=rs.name if rs else p.name, index=n,
            thickness_mm=p.thickness_mm, z_top_mm=p.z_top_mm,
            is_plane=bool(rs and rs.is_plane),
            plane_net=rs.plane_net_name if rs else None,
            above=above, below=below, mask=mask))
    return Stackup(plies=tuple(plies), copper=tuple(copper), notes=tuple(notes))
