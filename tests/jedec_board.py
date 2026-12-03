"""A JEDEC JESD51-7 high-effective-conductivity (2s2p) test board, built in
code, for comparing HETA's junction temperatures with data-sheet theta_JA
(docs/validation.md, "JEDEC theta_JA").

The board, as vendor application notes summarise the standards (the JEDEC
documents themselves were not read):

* 114.3 x 76.2 mm (4.5 x 3 in), 1.6 mm FR-4 (Renesas TB379 Appendix A; TI
  SPRA953);
* top signal layer 2 oz (0.070 mm); two buried solid planes of 1 oz
  (0.035 mm), 74.2 x 74.2 mm (2.92 in square), not connected to the device;
  bottom layer 2 oz with nothing on it (TB379; TI SZZA017A Table 1);
* the planes' depth is not given by these sources: 0.525 mm below each
  surface is assumed, from TI's JEDEC-style board in SLMA002H Fig. 17;
* traces 0.254 mm wide, 2 oz, from every lead to 25 mm beyond the package
  (TB379, "fanout to at least 25 mm from package"; SZZA017A: 24.9 mm); their
  pattern is not specified: here each runs straight out from its lead;
* exposed pads (JESD51-5): 0.3 mm vias on a 1.2 mm array under the pad,
  25 um plating, joined to the upper buried plane only (TB379); the pad is
  joined to nothing else;
* still air, board horizontal, device on top (JESD51-2A, as TB379 and
  electronics-cooling.com describe it).

The land patterns are approximate (IPC-7351-style nominal sizes for each
package family), not the vendors' own: the comparison is of the thermal
chain, which they move by a few percent at most.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from heta.importers.altium.extract import (
    Pt2D,
    RawPad,
    RawPcbComponent,
    RawStackupLayer,
)
from tests.design_builder import DesignBuilder

BOARD_W, BOARD_H = 114.3, 76.2
PLANE = 74.2
TRACE_W = 0.254
FANOUT_MM = 25.0
VIA_PITCH, VIA_DRILL = 1.2, 0.3
CX, CY = BOARD_W / 2, BOARD_H / 2
TOP, PLANE1, PLANE2, BOTTOM = 1, 2, 3, 32


def jedec_stackup() -> tuple[RawStackupLayer, ...]:
    """2 oz / 1 oz / 1 oz / 2 oz, 1.6 mm, planes 0.525 mm below each face."""
    cu_out, cu_in = 0.070, 0.035
    d_out = 0.525 - cu_out
    d_mid = 1.6 - 2 * cu_out - 2 * cu_in - 2 * d_out

    def lay(lid, name, cu, gap, nxt):
        return RawStackupLayer(layer_id=lid, name=name, copper_thickness_mm=cu,
                               dielectric_thickness_mm=gap, next_layer_id=nxt,
                               is_plane=False, plane_net_name=None, mech_enabled=True,
                               dielectric_dk=4.5)
    return (lay(TOP, "Top", cu_out, d_out, PLANE1),
            lay(PLANE1, "Plane1", cu_in, d_mid, PLANE2),
            lay(PLANE2, "Plane2", cu_in, d_out, BOTTOM),
            lay(BOTTOM, "Bottom", cu_out, 0.0, 0))


@dataclass
class Land:
    """A pad: centre, size (x, y), and the direction its trace leaves in
    (``None``: an exposed pad or tab, no trace)."""
    x: float
    y: float
    w: float
    h: float
    out: tuple[int, int] | None


def _dual(n_side: int, pitch: float, row_x: float, pad_l: float, pad_w: float,
          n_other: int | None = None) -> list[Land]:
    out = []
    for side, n in ((-1, n_side), (1, n_other if n_other is not None else n_side)):
        for k in range(n):
            y = (k - 0.5 * (n - 1)) * pitch
            out.append(Land(side * row_x, y, pad_l, pad_w, (side, 0)))
    return out


def _quad(n_side: int, pitch: float, row: float, pad_l: float, pad_w: float,
          ep: float) -> list[Land]:
    out = []
    for k in range(n_side):
        s = (k - 0.5 * (n_side - 1)) * pitch
        out += [Land(-row, s, pad_l, pad_w, (-1, 0)), Land(row, s, pad_l, pad_w, (1, 0)),
                Land(s, -row, pad_w, pad_l, (0, -1)), Land(s, row, pad_w, pad_l, (0, 1))]
    return out + [Land(0, 0, ep, ep, None)]


#: Approximate lands per library package, and whether the data sheet's
#: theta_JA board has JESD51-5 vias under its exposed pad.
LANDS: dict[str, tuple[list[Land], bool]] = {
    "SOT-23-5": (_dual(3, 0.95, 1.25, 1.1, 0.6, n_other=2), False),
    "SOT-23-6": (_dual(3, 0.95, 1.25, 1.1, 0.6), False),
    "SOIC-8": (_dual(4, 1.27, 2.7, 1.55, 0.6), False),
    "VSSOP-8": (_dual(4, 0.65, 2.2, 1.45, 0.45), False),
    "TSSOP-14": (_dual(7, 0.65, 2.9, 1.45, 0.45), False),
    "TSSOP-16": (_dual(8, 0.65, 2.9, 1.45, 0.45), False),
    "TSSOP-20": (_dual(10, 0.65, 2.9, 1.45, 0.45), False),
    "HTSSOP-16 PowerPAD": (_dual(8, 0.65, 2.9, 1.45, 0.45) + [Land(0, 0, 3.0, 3.4, None)],
                           True),
    "WQFN-16 4x4": (_quad(4, 0.65, 1.95, 0.8, 0.35, 2.6), True),
    "VQFN-16 3x3": (_quad(4, 0.5, 1.45, 0.8, 0.3, 1.7), True),
    "VQFN-20 5x5": (_quad(5, 0.65, 2.45, 0.8, 0.35, 3.1), True),
    "SOT-223": ([Land(-2.3, -3.15, 1.2, 2.0, (0, -1)), Land(0, -3.15, 1.2, 2.0, (0, -1)),
                 Land(2.3, -3.15, 1.2, 2.0, (0, -1)), Land(0, 3.15, 3.5, 2.0, None)], False),
    "TO-252 (DPAK)": ([Land(-2.28, -4.2, 1.1, 2.2, (0, -1)),
                       Land(2.28, -4.2, 1.1, 2.2, (0, -1)), Land(0, 1.7, 6.2, 5.8, None)], True),
    "TO-263 (D2PAK)": ([Land(-2.54, -6.4, 1.1, 3.0, (0, -1)),
                        Land(2.54, -6.4, 1.1, 3.0, (0, -1)), Land(0, 2.0, 10.8, 9.0, None)],
                       True),
}


def jedec_board(package: str, vias: bool | None = None):
    """The board with one part ``U1`` of *package* at its centre; *vias*
    overrides whether its exposed pad gets JESD51-5 vias."""
    from heta.thermal import materials as mt
    lands, default_vias = LANDS[package]
    vias = default_vias if vias is None else vias
    body = mt.packages()[package].body_mm or (3.0, 3.0)
    b = DesignBuilder(stackup=jedec_stackup())
    b.components.append(RawPcbComponent(designator="U1", center=Pt2D(CX, CY),
                                        rotation_deg=0.0, layer_name="TOP",
                                        footprint=package, parameters={}))
    half = 0.5 * max(body[0], body[1])
    for i, ld in enumerate(lands):
        net = "" if ld.out is None else f"N{i}"
        b.pads.append(RawPad(center=Pt2D(CX + ld.x, CY + ld.y), width_mm=ld.w,
                             height_mm=ld.h, hole_mm=0.0, shape=2, rotation_deg=0.0,
                             layer_id=TOP, net_index=b.net(net or "EP"),
                             designator=str(i + 1), component_index=0,
                             is_through_hole=False, is_smt=True))
        if ld.out is not None:
            dx, dy = ld.out
            end = half + FANOUT_MM
            a = (CX + ld.x, CY + ld.y)
            e = (CX + (end if dx > 0 else -end if dx < 0 else ld.x),
                 CY + (end if dy > 0 else -end if dy < 0 else ld.y))
            b.track(net, a, e, width=TRACE_W, layer=TOP)
        elif vias:
            nx = max(int((ld.w - VIA_DRILL) // VIA_PITCH) + 1, 1)
            ny = max(int((ld.h - VIA_DRILL) // VIA_PITCH) + 1, 1)
            for ix in range(nx):
                for iy in range(ny):
                    b.via("EP", CX + ld.x + (ix - 0.5 * (nx - 1)) * VIA_PITCH,
                          CY + ld.y + (iy - 0.5 * (ny - 1)) * VIA_PITCH,
                          start=TOP, end=PLANE1, diameter=VIA_DRILL + 0.05, hole=VIA_DRILL)
    p0, p1 = CX - PLANE / 2, CY - PLANE / 2
    b.pour("PLANE1", p0, p1, p0 + PLANE, p1 + PLANE, layer=PLANE1)
    b.pour("PLANE2", p0, p1, p0 + PLANE, p1 + PLANE, layer=PLANE2)
    board = b.board()
    outline = (Pt2D(0, 0), Pt2D(BOARD_W, 0), Pt2D(BOARD_W, BOARD_H), Pt2D(0, BOARD_H))
    board.extract = dataclasses.replace(board.extract, board_outline=outline)
    return board


def theta_ja(package: str, *, exposed_pad_path: bool = True, rise_k: float = 40.0,
             mesh_max_area_mm2: float = 0.0, vias: bool | None = None) -> tuple[float, float, str]:
    """``(HETA's theta_JA, the data sheet's, model level)``: U1 dissipating
    the power that gives about *rise_k* at the data sheet's theta_JA."""
    from heta.analysis import run_analysis
    from heta.copper import build_copper
    from heta.settings import ThermalSettings
    from heta.thermal import materials as mt
    pkg = mt.packages()[package]
    assert pkg.theta_ja is not None
    power = rise_k / pkg.theta_ja
    board = jedec_board(package, vias)
    shapes = build_copper(board).shapes
    settings = ThermalSettings(ambient_c=25.0, orientation="horizontal", h_mode="natural",
                               radiation=True, exposed_pad_path=exposed_pad_path,
                               mesh_max_area_mm2=mesh_max_area_mm2)
    a = run_analysis(board, shapes, None, settings=settings,
                     part_setups={"U1": {"power_w": power, "package": package}})
    (row,) = a.part_rows
    assert row.t_junction_c is not None
    return (row.t_junction_c - 25.0) / power, float(pkg.theta_ja), row.level
