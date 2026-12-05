"""Chassis contacts: where a board face touches something that takes heat away.

A board is often bolted to a chassis, sits on a cold plate, or has a gap pad
under it to a case wall. A :class:`Contact` is one such region on the top or
bottom face, given as a rectangle (``rect``, board mm) or as a part's
footprint (``designator``: a mounting hole, a standoff), and is either

* **held at a temperature** (``mode`` :data:`MODE_FIXED`, ``t_c``): an ideal
  heat sink such as a large cold plate; or
* **joined through a contact resistance** (``mode`` :data:`MODE_RESISTANCE`,
  ``r_k_cm2_w``, an area resistance in K cm^2/W, the unit gap-pad and
  interface data sheets give) to a chassis at ``t_c`` (blank: the ambient).

The region loses no heat to the air where it is covered. Saved in the
settings (``ThermalSettings.contacts``), so a scenario can change them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import shapely
from shapely.geometry.base import BaseGeometry

MODE_FIXED = "fixed"
MODE_RESISTANCE = "resistance"
MODES = (MODE_FIXED, MODE_RESISTANCE)
SIDES = ("top", "bottom")


@dataclass
class Contact:
    name: str = "Contact"
    side: str = "bottom"
    #: ``[x0, y0, x1, y1]`` in board mm; used when ``designator`` is blank.
    rect: list[float] = field(default_factory=list)
    designator: str = ""
    mode: str = MODE_RESISTANCE
    #: The chassis temperature (C); None: the ambient.
    t_c: float | None = None
    #: Area resistance, K cm^2/W (resistance mode).
    r_k_cm2_w: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, "", [])}

    @classmethod
    def from_dict(cls, d: Any) -> Contact:
        c = cls()
        if not isinstance(d, dict):
            return c
        c.name = str(d.get("name", c.name))
        c.side = d.get("side") if d.get("side") in SIDES else "bottom"
        c.mode = d.get("mode") if d.get("mode") in MODES else MODE_RESISTANCE
        c.designator = str(d.get("designator") or "")
        try:
            r = [float(x) for x in d.get("rect") or ()]
            c.rect = r if len(r) == 4 else []
        except (TypeError, ValueError):
            c.rect = []
        for k in ("t_c", "r_k_cm2_w"):
            try:
                if d.get(k) is not None:
                    setattr(c, k, float(d[k]))
            except (TypeError, ValueError):
                pass
        return c

    @property
    def h_w_m2k(self) -> float:
        """The contact's conductance per area, W/(m^2 K)."""
        return 1.0 / max(self.r_k_cm2_w * 1e-4, 1e-12)

    def describe(self, ambient_c: float | None = None) -> str:
        from fyta import display_units as du
        where = (f"{self.designator}'s footprint" if self.designator else
                 ("rectangle " + du.fmt_dims(self.rect, du.LENGTH, sep=" ")
                  if self.rect else "no region"))
        t = self.t_c if self.t_c is not None else ambient_c
        ts = du.fmt_g(t, du.TEMP) if t is not None else "ambient"
        if self.mode == MODE_FIXED:
            return f"{self.name}: {self.side} face, {where}, held at {ts}"
        return (f"{self.name}: {self.side} face, {where}, "
                f"{du.fmt_g(self.r_k_cm2_w, du.CONTACT_RES)} to a "
                f"chassis at {ts}")


def contact_region(board, contact: Contact) -> BaseGeometry | None:
    """The contact's region on the board (None when it has none: no
    rectangle and an unknown designator)."""
    if contact.designator:
        from fyta.thermal.build import _mount_index, part_shapes
        comps = board.extract.pcb_components
        ci = next((i for i, c in enumerate(comps) if c.designator == contact.designator), None)
        if ci is None:
            return None
        layers = board.stackup.copper
        li = _mount_index(contact.side.upper(), len(layers))
        pads, body, _ep = part_shapes(board, ci, layers[li].layer_id, None)
        g = body.union(pads) if not pads.is_empty else body
        return g if not g.is_empty else None
    if len(contact.rect) == 4:
        x0, y0, x1, y1 = contact.rect
        if x1 == x0 or y1 == y0:
            return None
        return shapely.box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return None


def load_contacts(settings) -> list[Contact]:
    return [Contact.from_dict(d) for d in getattr(settings, "contacts", ()) or ()]
