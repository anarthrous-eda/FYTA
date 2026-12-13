# Copied from FYSA (github.com/anarthrous-eda/FYSA) tests/design_builder.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Build small synthetic designs in code, for tests that need parts or
routing the internal test designs don't have."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from fyta.board import Board
from fyta.importers.altium.extract import (
    NO_NET,
    NO_POLYGON,
    ExtractedProject,
    Pt2D,
    RawArc,
    RawNet,
    RawPad,
    RawPcbComponent,
    RawRegion,
    RawStackPly,
    RawStackupLayer,
    RawTrack,
    RawVia,
)


def two_layer_stackup(gap_mm: float = 1.5, dk: float | None = 4.2
                      ) -> tuple[RawStackupLayer, ...]:
    return (
        RawStackupLayer(layer_id=1, name="Top", copper_thickness_mm=0.035,
                        dielectric_thickness_mm=gap_mm, next_layer_id=32,
                        is_plane=False, plane_net_name=None, mech_enabled=True,
                        dielectric_dk=dk),
        RawStackupLayer(layer_id=32, name="Bottom", copper_thickness_mm=0.035,
                        dielectric_thickness_mm=0.0, next_layer_id=0,
                        is_plane=False, plane_net_name=None, mech_enabled=True),
    )


@dataclass
class DesignBuilder:
    """Collects nets, parts and copper, then makes an ExtractedProject."""
    nets: list[str] = field(default_factory=lambda: [""])
    tracks: list[RawTrack] = field(default_factory=list)
    arcs: list[RawArc] = field(default_factory=list)
    pads: list[RawPad] = field(default_factory=list)
    components: list[RawPcbComponent] = field(default_factory=list)
    stackup: tuple[RawStackupLayer, ...] = field(default_factory=two_layer_stackup)
    plies: tuple[RawStackPly, ...] = ()
    not_fitted: list[str] = field(default_factory=list)
    power_ports: list[str] = field(default_factory=list)
    regions: list[RawRegion] = field(default_factory=list)
    vias: list[RawVia] = field(default_factory=list)

    def net(self, name: str) -> int:
        if name == "":
            return NO_NET
        if name not in self.nets:
            self.nets.append(name)
        return self.nets.index(name)

    def part(self, designator: str, value: str, pins: dict[str, str],
             *, fitted: bool = True, at: tuple[float, float] | None = None,
             names: dict[str, str] | None = None, params: dict[str, str] | None = None,
             footprint: str = "TEST") -> DesignBuilder:
        """A part with pins ``{pin: net}`` (``""`` = unconnected), placed at
        *at* (default: in a row along y = 0), pins 1 mm apart in x.
        *names* gives pins their schematic names (``{pin: "VDD"}``), as a
        KiCad board carries them; *params* adds part parameters. (FYTA's
        additions.)"""
        ci = len(self.components)
        x0, y0 = at if at is not None else (ci * 5.0, 0.0)
        self.components.append(RawPcbComponent(
            designator=designator, center=Pt2D(x0, y0), rotation_deg=0.0,
            layer_name="TOP", footprint=footprint,
            parameters={"Value": value, **(params or {})}))
        for k, (pin, net) in enumerate(pins.items()):
            self.pads.append(RawPad(
                center=Pt2D(x0 + k, y0), width_mm=0.5, height_mm=0.5,
                hole_mm=0.0, shape=2, rotation_deg=0.0, layer_id=1,
                net_index=self.net(net), designator=pin, component_index=ci,
                is_through_hole=False, is_smt=True,
                pin_name=(names or {}).get(pin, "")))
        if not fitted:
            self.not_fitted.append(designator)
        return self

    def track(self, net: str, a: tuple[float, float], b: tuple[float, float],
              width: float = 0.2, layer: int = 1, *, polygon: int = NO_POLYGON,
              outline: bool = False, component: int = -1,
              keepout: bool = False) -> DesignBuilder:
        self.tracks.append(RawTrack(
            a=Pt2D(*a), b=Pt2D(*b), width_mm=width, layer_id=layer,
            net_index=self.net(net), polygon_index=polygon,
            is_polygon_outline=outline, component_index=component,
            is_keepout=keepout))
        return self

    def arc(self, net: str, center: tuple[float, float], radius: float,
            start_deg: float, end_deg: float, width: float = 0.2,
            layer: int = 1) -> DesignBuilder:
        self.arcs.append(RawArc(
            center=Pt2D(*center), radius_mm=radius, start_angle_deg=start_deg,
            end_angle_deg=end_deg, width_mm=width, layer_id=layer,
            net_index=self.net(net), is_keepout=False))
        return self

    def pour(self, net: str, x0: float, y0: float, x1: float, y1: float,
             layer: int) -> DesignBuilder:
        """A rectangular copper region (a pour or plane area)."""
        self.regions.append(RawRegion(
            outline=(Pt2D(x0, y0), Pt2D(x1, y0), Pt2D(x1, y1), Pt2D(x0, y1)), holes=(),
            layer_id=layer, net_index=self.net(net), kind=0, is_polygon_outline=False,
            is_keepout=False, is_board_cutout=False))
        return self

    def via(self, net: str, x: float, y: float, start: int = 1, end: int = 32,
            diameter: float = 0.6, hole: float = 0.3) -> DesignBuilder:
        self.vias.append(RawVia(center=Pt2D(x, y), diameter_mm=diameter,
                                hole_diameter_mm=hole, layer_start=start, layer_end=end,
                                net_index=self.net(net)))
        return self

    def project(self) -> ExtractedProject:
        return ExtractedProject(
            prjpcb_path=Path("synthetic.PrjPcb"),
            pcbdoc_path=Path("synthetic.PcbDoc"),
            tracks=tuple(self.tracks), arcs=tuple(self.arcs), vias=tuple(self.vias),
            pads=tuple(self.pads), regions=tuple(self.regions), shape_based_regions=(),
            fills=(),
            pcb_components=tuple(self.components),
            nets=tuple(RawNet(n) for n in self.nets),
            stackup=self.stackup, sch_components=(),
            not_fitted_designators=tuple(self.not_fitted),
            power_port_nets=tuple(self.power_ports),
            stack_plies=self.plies,
        )

    def board(self) -> Board:
        return Board(path=Path("synthetic.PrjPcb"), kind="altium",
                     extract=self.project())
