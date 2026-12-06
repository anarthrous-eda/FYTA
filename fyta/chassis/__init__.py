"""Chassis and other 3D models around the board: imported, placed, and
solved with it.

A STEP assembly (an enclosure, brackets, a lid, a heat spreader, another
board) is read part by part (:mod:`fyta.chassis.model`). If the design's
own board is in it, :mod:`fyta.chassis.detect` finds it (a plate as thick as
the stackup whose outline matches the board's, turned or flipped) and the
parts standing on it, so they can be left out and the design used in their
place; otherwise the model is placed by hand. Each remaining part gets a
role (:mod:`fyta.chassis.setup`):

* **one temperature**: an isothermal node, like a heatsink, losing heat to
  the air from its own surfaces and joined to the board, the parts' bodies
  and the other solids through contacts (:mod:`fyta.chassis.contacts`
  proposes them from faces that touch or nearly touch);
* **conducting**: heat spreads through it, on a voxel grid
  (:mod:`fyta.chassis.voxel`), for steel and plastic walls a single
  temperature would flatter;
* **shown only** (drawn, not solved), or **left out**.

With the model treated as the enclosure (:mod:`fyta.chassis.enclosure`), its
surfaces facing the air inside see the box's air, found from its own heat
balance; the outsides see the room. :mod:`fyta.chassis.thermal` puts the
solids into the board's solve (:class:`fyta.thermal.fem.Extra`).
"""
