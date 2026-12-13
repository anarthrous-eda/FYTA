# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/board.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""The board model FYTA works on, built from an imported design.

:func:`load_board` reads an Altium ``.PrjPcb`` / ``.PcbDoc``, a KiCad
``.kicad_pcb`` / ``.kicad_pro`` or a Gerber design (a ``.fyta`` naming a set
of Gerber + drill files, :mod:`fyta.importers.gerber`) through the importers
and returns a
:class:`Board`: components with their pins, parameters and values, net
names with a role (signal, power, ground), and the stackup.

The importer's record (:class:`ExtractedProject`) stays available as
:attr:`Board.extract`; everything here is derived from it.
"""
from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from fyta.importers.altium.extract import NO_NET, ExtractedProject, Pt2D, extract_project
from fyta.importers.altium.variants import (
    VariantChoice,
    apply_param_overrides,
    bind_to_board,
    read_variants,
    resolve_variant,
)
from fyta.importers.design_source import GERBER, SANDBOX, kind_of_path
from fyta.netclass import designator_prefix, is_ground, looks_like_rail
from fyta.stackup import Stackup, build_stackup

NET_SIGNAL = "signal"
NET_POWER = "power"
NET_GROUND = "ground"

#: Parameters read, in order, for a part's value (as FYPA's capacitor and
#: 0 ohm checks read them).
VALUE_PARAM_KEYS: tuple[str, ...] = ("Value", "Val", "Comment")
_EMPTY_VALUES = frozenset({"", "*", "-", "~", "?"})

_REPO_ROOT = Path(__file__).resolve().parent.parent
if getattr(sys, "frozen", False):
    CACHE_ROOT: Path = Path(sys.executable).parent / ".cache"
else:
    CACHE_ROOT = _REPO_ROOT / ".cache"


#: :func:`_writable_cache_root`'s answer for each :data:`CACHE_ROOT` asked
#: about: its write probe (a file made and deleted) is made once, not on
#: every model read.
_ROOT_CHOSEN: dict[Path, Path] = {}


def _writable_cache_root() -> Path:
    """:data:`CACHE_ROOT`, or a per-user folder when it cannot be written
    (an install under Program Files), as FYPA falls back."""
    chosen = _ROOT_CHOSEN.get(CACHE_ROOT)
    if chosen is not None:
        try:   # cheap; puts back a folder deleted since
            chosen.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return chosen
    try:
        CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        probe = CACHE_ROOT / ".write_test"
        probe.write_bytes(b"")
        probe.unlink()
        chosen = CACHE_ROOT
    except OSError:
        import os
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
        chosen = Path(base) / "FYTA" / "cache"
    _ROOT_CHOSEN[CACHE_ROOT] = chosen
    return chosen


@dataclass(frozen=True, slots=True)
class Pin:
    designator: str
    net: str
    center: Pt2D
    layer_id: int


@dataclass(frozen=True, slots=True)
class Component:
    designator: str
    footprint: str
    value_text: str
    side: str
    fitted: bool
    pins: tuple[Pin, ...]
    parameters: Mapping[str, str] = field(default_factory=dict)

    @property
    def prefix(self) -> str:
        return designator_prefix(self.designator)

    @property
    def nets(self) -> frozenset[str]:
        return frozenset(p.net for p in self.pins if p.net)


def value_text(parameters: Mapping[str, str] | None) -> str:
    """The part's value string from the first populated of
    :data:`VALUE_PARAM_KEYS`. An Altium ``Comment`` of ``=Value`` names
    another parameter and is followed."""
    if not parameters:
        return ""
    lowered = {str(k).strip().lower(): str(v).strip() for k, v in parameters.items()}
    for key in VALUE_PARAM_KEYS:
        v = lowered.get(key.lower(), "")
        if v.startswith("="):
            v = lowered.get(v[1:].strip().lower(), "")
        if v not in _EMPTY_VALUES:
            return v
    return ""


def net_role(name: str, power_nets: frozenset[str] = frozenset()) -> str:
    """:data:`NET_GROUND`, :data:`NET_POWER` or :data:`NET_SIGNAL`.

    Ground and supply rails are told by name with FYPA's rules
    (:mod:`fyta.netclass`); ``power_nets`` adds nets known to be supplies
    from the design itself (plane nets, power symbols)."""
    if is_ground(name):
        return NET_GROUND
    if name in power_nets or looks_like_rail(name):
        return NET_POWER
    return NET_SIGNAL


def unique_net_names(proj: ExtractedProject) -> tuple[str, ...]:
    """A display name per net index, unique across the design.

    A design can hold two different nets with the same name (Altium allows
    it: two unrelated nets both called ``NRST``). FYTA keys nets by name, so
    the second and later ones are called ``NRST#2``, ``NRST#3`` ... in
    net-index order. The "no net" entry stays ``""``."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for n in proj.nets:
        name = n.name
        if name:
            k = seen.get(name, 0) + 1
            seen[name] = k
            if k > 1:
                name = f"{name}#{k}"
        out.append(name)
    return tuple(out)


def project_cache_dir(design: Path) -> Path:
    """``.cache/<stem>_<hash>/`` for a design, as FYPA lays its cache out."""
    digest = hashlib.sha1(str(design.resolve()).encode("utf-8")).hexdigest()[:16]
    return _writable_cache_root() / f"{design.stem}_{digest}"


def netlist_power_port_nets(compiled_netlist) -> frozenset[str]:
    """Upper-cased names of the nets an Altium compiled netlist saw a power
    port symbol on (as FYPA's auto setup reads them). The symbol's style
    (ground or supply) is not in the netlist, so ground is still told by
    name."""
    out: set[str] = set()
    for net in getattr(compiled_netlist, "nets", None) or ():
        graphical = getattr(net, "graphical", None)
        if graphical is not None and getattr(graphical, "power_ports", None):
            name = (getattr(net, "name", "") or "").strip().upper()
            if name:
                out.add(name)
    return frozenset(out)


@dataclass
class Board:
    """An imported design. ``extract`` already has the chosen assembly
    variant's alternate-part values applied; :attr:`variant` records the
    choice, and its Not Fitted parts are :attr:`Component.fitted` False."""
    path: Path
    kind: str
    extract: ExtractedProject
    variant: VariantChoice | None = None
    stackup_overrides: dict[str, dict[str, float]] = field(default_factory=dict)

    @cached_property
    def net_names(self) -> tuple[str, ...]:
        """Unique net name per net index (see :func:`unique_net_names`)."""
        return unique_net_names(self.extract)

    def net_name(self, net_index: int) -> str:
        if 0 <= net_index < len(self.net_names):
            return self.net_names[net_index]
        return ""

    @cached_property
    def nets(self) -> tuple[str, ...]:
        """Net names in the design, without the empty "no net" entry."""
        return tuple(n for n in self.net_names if n)

    @cached_property
    def power_nets(self) -> frozenset[str]:
        """Nets the design itself marks as supplies: plane-layer nets,
        split-plane nets and power-port symbols (KiCad power symbols, Altium
        power ports from the compiled netlist). Ground nets are included here
        too; :func:`net_role` tests ground first."""
        x = self.extract
        out = {s.plane_net_name for s in x.stackup if s.is_plane and s.plane_net_name}
        out |= {self.net_name(sp.net_index) for sp in x.split_planes}
        out |= set(x.power_port_nets)
        ports = netlist_power_port_nets(x.compiled_netlist)
        out |= {n for n in self.nets if n.upper() in ports}
        out.discard("")
        return frozenset(out)

    @cached_property
    def not_fitted(self) -> frozenset[str]:
        """Upper-cased designators of parts left off this build: the chosen
        variant's Not Fitted parts and the design's own Do-not-populate
        marks (KiCad)."""
        out = {d.upper() for d in self.extract.not_fitted_designators}
        if self.variant is not None:
            out |= set(self.variant.not_fitted)
        return frozenset(out)

    def net_role(self, name: str) -> str:
        return net_role(name, self.power_nets)

    @cached_property
    def components(self) -> tuple[Component, ...]:
        x = self.extract
        sch_params: dict[str, Mapping[str, str]] = {}
        for sc in x.sch_components:
            sch_params.setdefault(sc.designator.upper(), sc.parameters)
        pins: dict[int, dict[str, Pin]] = {}
        for pad in x.pads:
            if pad.component_index < 0:
                continue
            by_des = pins.setdefault(pad.component_index, {})
            net = self.net_name(pad.net_index) if pad.net_index != NO_NET else ""
            old = by_des.get(pad.designator)
            # A pin drawn as several pads keeps the first one with a net.
            if old is None or (not old.net and net):
                by_des[pad.designator] = Pin(designator=pad.designator, net=net,
                                             center=pad.center, layer_id=pad.layer_id)
        # An Altium board keeps a component's Comment as its comment text, not
        # as a parameter: read it as the "Comment" parameter, so a board
        # imported without its schematic still has it (a part number, often).
        comments: dict[int, str] = {}
        for t in getattr(x, "texts", ()) or ():
            text = (t.text or "").strip()
            if t.is_comment and t.component_index >= 0 and text \
                    and not text.startswith((".", "=")):
                comments.setdefault(t.component_index, text)
        not_fitted = self.not_fitted
        out: list[Component] = []
        for i, c in enumerate(x.pcb_components):
            lookup = (c.source_designator or c.designator).upper()
            params = dict(c.parameters or {})
            if i in comments and not any(str(k).strip().lower() == "comment" for k in params):
                params["Comment"] = comments[i]
            params.update(sch_params.get(lookup, {}))
            out.append(Component(
                designator=c.designator,
                footprint=c.footprint,
                value_text=value_text(params),
                side=c.layer_name,
                fitted=c.designator.upper() not in not_fitted,
                pins=tuple(sorted(pins.get(i, {}).values(), key=lambda p: p.designator)),
                parameters=params,
            ))
        return tuple(out)

    def component(self, designator: str) -> Component:
        for c in self.components:
            if c.designator == designator:
                return c
        raise KeyError(designator)

    @cached_property
    def stackup(self) -> Stackup:
        return build_stackup(self.extract, self.stackup_overrides)

    def set_stackup_overrides(self, overrides: Mapping[str, Mapping[str, float]]) -> None:
        """Apply stackup-editor changes (ply name -> values) and rebuild the
        stackup."""
        self.stackup_overrides = {k: dict(v) for k, v in overrides.items()}
        self.__dict__.pop("stackup", None)

    def attach_copper(self, shapes: Mapping[tuple[int, str], object]) -> None:
        """Keep the per-(layer, net) copper shapes
        (:attr:`fyta.copper.BoardCopper.shapes`) with the board, for
        the thermal model, which meshes the real copper."""
        self.__dict__["copper_shapes"] = shapes
        self.__dict__.pop("_copper_index", None)

    @property
    def copper_shapes(self) -> Mapping[tuple[int, str], object] | None:
        return self.__dict__.get("copper_shapes")


def load_board(path: str | Path, *, use_cache: bool = True,
               read_cache: bool = True, variant: str | None = None) -> Board:
    """Read a design into a :class:`Board`.

    ``use_cache`` keeps FYPA's two extract caches (board and schematic
    halves) in :func:`project_cache_dir`; ``read_cache=False`` ignores what
    is there and re-extracts (still writing the cache). KiCad boards are not
    cached (the read is fast). A Gerber design's extract is cached there too.

    ``variant`` picks the assembly variant as FYPA does: ``None`` follows
    the variant Altium has selected (KiCad records none, so the base
    design), ``""`` (FYPA's ``NO_VARIATIONS``) is the base design with every
    part fitted, and a name picks that variant."""
    p = Path(path)
    cache_dir = project_cache_dir(p) if use_cache else None
    kind = kind_of_path(p)
    if kind == SANDBOX:
        # FYTA: a board made in FYTA (fyta.importers.sandbox): no variants;
        # an inputs stamp in the cache folder stands for its files.
        from fyta.importers.sandbox import load_sandbox_design
        extract = load_sandbox_design(p, cache_dir=cache_dir)
        return Board(path=p, kind=SANDBOX, extract=extract,
                     variant=resolve_variant(read_variants(None), variant))
    if kind == GERBER:
        # FYTA: a Gerber design has no variants; its extract is cached in the
        # same folder (fyta.importers.gerber.design.EXTRACT_CACHE_NAME).
        from fyta.importers.gerber.loader import load_gerber_design
        extract = load_gerber_design(p, cache_dir=cache_dir, read_cache=read_cache)
        return Board(path=p, kind=GERBER, extract=extract,
                     variant=resolve_variant(read_variants(None), variant))
    extract = extract_project(p, cache_dir=cache_dir, read_cache=read_cache)
    choice = resolve_variant(read_variants(p), variant)
    if choice.variant is not None:
        bound = bind_to_board(choice.variant, extract.pcb_components)
        choice = replace(choice, variant=bound)
        extract = apply_param_overrides(extract, bound)
    return Board(path=p, kind=kind, extract=extract, variant=choice)
