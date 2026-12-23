"""A heatsink's solid shape: what is drawn and what is exported as STEP.

One description (:class:`SinkShape`) in the sink's own frame -- x along the
fins, origin at the base's centre, z up from the base's underside -- gives

* the triangles drawn on the board, in the library's sketch and in the
  generator's preview (:func:`triangles`), and
* a STEP AP214 file of the sink as one closed solid, in millimetres
  (:func:`step_text`, :func:`write_step`): flat faces for the base and plate
  fins, true cylinders for round pins, elliptic cylinders for elliptical ones.

:func:`shape_of` turns a :class:`fyta.heatsinks.Heatsink` into its shape:
plate fins sit flush with the base's sides, one at each edge; cross-cut fins
are plate fins cut across by evenly spaced slots, the end pieces flush with
the base's ends; pins sit at the centres of an even grid, half a gap in from
the edges.

The STEP writer makes a boundary representation directly (no geometry
kernel): the base's top face is the base less the fins' footprints, and every
edge where the base and a fin meet is split at every corner on it, so each
edge bounds exactly two faces.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field

import numpy as np

#: Rectangles standing on the base: ``(x0, y0, x1, y1)``.
Rect = tuple[float, float, float, float]
#: Elliptic (or round) pins: ``(cx, cy, a, b)``, semi-axes along x and y.
Oval = tuple[float, float, float, float]


@dataclass(frozen=True)
class SinkShape:
    """A base plate ``length`` x ``width`` x ``base`` with ``rects`` and
    ``ovals`` standing on it up to ``height`` (overall, base included). mm."""
    length: float
    width: float
    base: float
    height: float
    rects: tuple[Rect, ...] = ()
    ovals: tuple[Oval, ...] = ()
    notes: tuple[str, ...] = field(default=(), compare=False)

    @property
    def top(self) -> float:
        return max(self.height, self.base)

    def turned(self) -> SinkShape:
        """The shape turned a quarter turn anticlockwise about z: x becomes
        y (fins along x then run along y)."""
        return SinkShape(self.width, self.length, self.base, self.height,
                         tuple((-y1, x0, -y0, x1) for x0, y0, x1, y1 in self.rects),
                         tuple((-cy, cx, b, a) for cx, cy, a, b in self.ovals), self.notes)


# --- from a heatsink ---------------------------------------------------------------

def shape_of(hs) -> SinkShape:
    """The solid shape of *hs* (a :class:`fyta.heatsinks.Heatsink`). A rated
    sink with fins described is drawn with them; without, as a block."""
    from fyta import heatsinks as hsm
    length, width = max(hs.length_mm, 0.01), max(hs.width_mm, 0.01)
    base = max(hs.base_mm, 0.05)
    lx, ly = length / 2.0, width / 2.0
    top = max(hs.height_mm, base)
    rects: list[Rect] = []
    ovals: list[Oval] = []
    kind = hs.kind
    if kind == hsm.KIND_RATED:
        kind = (hsm.KIND_PLATE if hs.fin_count >= 2 and hsm.fin_gap_mm(hs) > 0
                else "block")
    if kind in (hsm.KIND_PLATE, hsm.KIND_CROSSCUT) and hs.fin_count >= 1:
        t = min(max(hs.fin_thickness_mm, 0.01), width)
        if hs.fin_count == 1:
            ys = [-t / 2.0]
        else:
            pitch = (width - t) / (hs.fin_count - 1)
            ys = [-ly + i * pitch for i in range(hs.fin_count)]
        xs = [(-lx, lx)]
        if kind == hsm.KIND_CROSSCUT and hs.cuts >= 1:
            slot = max(hs.cut_mm, 0.0)
            seg = (length - hs.cuts * slot) / (hs.cuts + 1)
            if seg > 0 and slot > 0:
                xs = [(-lx + k * (seg + slot), -lx + k * (seg + slot) + seg)
                      for k in range(hs.cuts + 1)]
                xs[-1] = (xs[-1][0], lx)              # flush, whatever the rounding
        rects = [(x0, y0, x1, y0 + t) for y0 in ys for x0, x1 in xs]
    elif kind in (hsm.KIND_PIN, hsm.KIND_ELLIPTIC):
        nx, ny = max(hs.pins_x, 1), max(hs.pins_y, 1)
        px, py = length / nx, width / ny
        a = max(hs.pin_diameter_mm, 0.01) / 2.0
        b = a if kind == hsm.KIND_PIN else max(hs.pin_minor_mm, 0.01) / 2.0
        ovals = [(-lx + (i + 0.5) * px, -ly + (j + 0.5) * py, a, b)
                 for i in range(nx) for j in range(ny)]
    elif kind == "block" and top > base:
        rects = [(-lx, -ly, lx, ly)]

    def snap(v: float, edge: float) -> float:
        # Flush is flush: a fin's side a rounding error inside the base's
        # would leave a sliver of base between them.
        return math.copysign(edge, v) if abs(abs(v) - edge) < 1e-7 else round(v, 9)
    rects = [(snap(x0, lx), snap(y0, ly), snap(x1, lx), snap(y1, ly))
             for x0, y0, x1, y1 in rects]
    return SinkShape(length, width, base, top, tuple(rects), tuple(ovals))


# --- triangles ---------------------------------------------------------------------

def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
    """A box's 12 triangles (36 corners), wound outwards."""
    c = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return c[np.array(faces).ravel()]


def _oval(cx: float, cy: float, a: float, b: float, z0: float, z1: float,
          n: int) -> np.ndarray:
    """An elliptic prism's sides and top (its foot is on the base), wound
    outwards."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xs, ys = cx + a * np.cos(ang), cy + b * np.sin(ang)
    j = np.roll(np.arange(n), -1)
    p0 = np.stack([xs, ys, np.full(n, z0)], axis=1)
    p1 = np.stack([xs[j], ys[j], np.full(n, z0)], axis=1)
    q0 = np.stack([xs, ys, np.full(n, z1)], axis=1)
    q1 = np.stack([xs[j], ys[j], np.full(n, z1)], axis=1)
    centre = np.tile([cx, cy, z1], (n, 1))
    tri = np.stack([p0, p1, q1, p0, q1, q0, centre, q0, q1], axis=1)
    return tri.reshape(-1, 3)


def triangles(shape: SinkShape, segments: int = 16) -> np.ndarray:
    """The shape's triangles, ``(3k, 3)`` corners, wound outwards; round and
    elliptical pins as *segments*-sided prisms."""
    lx, ly = shape.length / 2.0, shape.width / 2.0
    parts = [_box(-lx, lx, -ly, ly, 0.0, shape.base)]
    if shape.top > shape.base:
        parts += [_box(x0, x1, y0, y1, shape.base, shape.top) for x0, y0, x1, y1 in shape.rects]
        n = max(int(segments), 3)
        parts += [_oval(cx, cy, a, b, shape.base, shape.top, n) for cx, cy, a, b in shape.ovals]
    return np.concatenate(parts).astype(np.float64)


# --- measures ----------------------------------------------------------------------

def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's second approximation (exact for a circle; within 0.04 %
    up to a 5 : 1 ellipse)."""
    if a <= 0 or b <= 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def volume_mm3(shape: SinkShape) -> float:
    """The solid's volume (pins as true ellipses)."""
    fins = shape.top - shape.base
    v = shape.length * shape.width * shape.base
    v += sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in shape.rects) * fins
    v += sum(math.pi * a * b for _cx, _cy, a, b in shape.ovals) * fins
    return v


def area_mm2(shape: SinkShape) -> float:
    """The solid's whole surface (base underside included)."""
    fins = shape.top - shape.base
    plan = shape.length * shape.width
    sides = 2.0 * (shape.length + shape.width) * shape.base
    walls = (sum(2.0 * ((x1 - x0) + (y1 - y0)) for x0, y0, x1, y1 in shape.rects)
             + sum(ellipse_perimeter(a, b) for _cx, _cy, a, b in shape.ovals)) * fins
    # Underside + base top (less the feet) + fin tops (= the feet) + sides.
    # Faces flush with the base's sides count once each: they are not shared.
    return 2.0 * plan + sides + walls


# --- STEP --------------------------------------------------------------------------

def _f(v: float) -> str:
    """A STEP real: always a decimal point, no float noise."""
    v = round(float(v), 9) + 0.0
    s = repr(v).upper()
    if "E" in s:
        mant, exp = s.split("E")
        return (mant if "." in mant else mant + ".") + "E" + exp
    return s if "." in s else s + "."


def _text(s: str) -> str:
    """A STEP string's content: quotes and backslashes doubled, anything
    outside printable ASCII as ``\\X2\\hhhh\\X0\\``."""
    out = []
    for ch in s:
        if ch == "'":
            out.append("''")
        elif ch == "\\":
            out.append("\\\\")
        elif 32 <= ord(ch) < 127:
            out.append(ch)
        elif ord(ch) <= 0xFFFF:
            out.append(f"\\X2\\{ord(ch):04X}\\X0\\")
    return "".join(out)


_Key = tuple[float, float, float]


def _key(p) -> _Key:
    return (round(float(p[0]), 9) + 0.0, round(float(p[1]), 9) + 0.0,
            round(float(p[2]), 9) + 0.0)


class _Brep:
    """Entities of one solid: vertices and straight edges shared by key."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._vertex: dict[_Key, int] = {}
        self._edge: dict[tuple[_Key, _Key], tuple[int, _Key]] = {}
        #: How many times each straight edge is used, by direction: a closed
        #: solid uses each once each way.
        self.uses: dict[tuple[_Key, _Key], int] = {}

    def add(self, text: str) -> int:
        self.lines.append(text)
        return len(self.lines)

    def point(self, p) -> int:
        return self.add(f"CARTESIAN_POINT('',({_f(p[0])},{_f(p[1])},{_f(p[2])}))")

    def direction(self, d) -> int:
        return self.add(f"DIRECTION('',({_f(d[0])},{_f(d[1])},{_f(d[2])}))")

    def axis(self, origin, z, x) -> int:
        o, zz, xx = self.point(origin), self.direction(z), self.direction(x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{o},#{zz},#{xx})")

    def vertex(self, p) -> int:
        k = _key(p)
        if k not in self._vertex:
            self._vertex[k] = self.add(f"VERTEX_POINT('',#{self.point(k)})")
        return self._vertex[k]

    def line_edge(self, a, b) -> str:
        """An ORIENTED_EDGE from *a* to *b* (the edge made once)."""
        ka, kb = _key(a), _key(b)
        pair = (ka, kb) if ka <= kb else (kb, ka)
        if pair not in self._edge:
            p, q = np.asarray(pair[0]), np.asarray(pair[1])
            d = q - p
            length = float(np.linalg.norm(d))
            vec = self.add(f"VECTOR('',#{self.direction(d / length)},{_f(length)})")
            line = self.add(f"LINE('',#{self.point(pair[0])},#{vec})")
            e = self.add(f"EDGE_CURVE('',#{self.vertex(pair[0])},#{self.vertex(pair[1])},"
                         f"#{line},.T.)")
            self._edge[pair] = (e, pair[0])
        e, start = self._edge[pair]
        self.uses[(ka, kb)] = self.uses.get((ka, kb), 0) + 1
        return self.oriented(e, start == ka)

    def oriented(self, edge: int, same: bool) -> str:
        oe = self.add(f"ORIENTED_EDGE('',*,*,#{edge},{_tf(same)})")
        return f"#{oe}"

    def loop(self, oriented: list[str], outer: bool) -> int:
        lp = self.add("EDGE_LOOP('',({}))".format(",".join(oriented)))
        return self.add(f"{'FACE_OUTER_BOUND' if outer else 'FACE_BOUND'}('',#{lp},.T.)")

    def polygon(self, pts) -> list[str]:
        return [self.line_edge(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]

    def plane_face(self, bounds: list[int], origin, normal) -> int:
        n = np.asarray(normal, dtype=float)
        x = (1.0, 0.0, 0.0) if abs(n[2]) > 0.9 else (0.0, 0.0, 1.0)
        plane = self.add(f"PLANE('',#{self.axis(origin, n, x)})")
        return self.add("ADVANCED_FACE('',({}),#{},.T.)".format(
            ",".join(f"#{b}" for b in bounds), plane))


def _tf(v: bool) -> str:
    return ".T." if v else ".F."


def _ccw(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    a = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1],
                                                             strict=True))
    return ring if a > 0 else ring[::-1]


def _split(ring: list[tuple[float, float]], points: list[tuple[float, float]],
           eps: float = 1e-7) -> list[tuple[float, float]]:
    """*ring* with every one of *points* lying on one of its edges put in."""
    out: list[tuple[float, float]] = []
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    for i, p in enumerate(ring):
        q = ring[(i + 1) % len(ring)]
        out.append(p)
        d = np.subtract(q, p)
        ll = float(d @ d)
        if ll <= 0 or not len(pts):
            continue
        rel = pts - p
        t = rel @ d / ll
        off = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / math.sqrt(ll)
        on = (t > 1e-9) & (t < 1 - 1e-9) & (off < eps)
        for k in np.argsort(t[on]):
            mid = tuple(float(c) for c in pts[on][k])
            if not out or (abs(mid[0] - out[-1][0]) > eps or abs(mid[1] - out[-1][1]) > eps):
                out.append((mid[0], mid[1]))
    return out


def _solid(w: _Brep, shape: SinkShape, name: str) -> int:
    """The shape as a MANIFOLD_SOLID_BREP."""
    import shapely

    lx, ly = shape.length / 2.0, shape.width / 2.0
    zb, zt = shape.base, shape.top
    finned = zt > zb + 1e-9
    base_ring = [(-lx, -ly), (lx, -ly), (lx, ly), (-lx, ly)]
    rects = [r for r in shape.rects if finned]
    ovals = [o for o in shape.ovals if finned]
    feet = [_ccw([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) for x0, y0, x1, y1 in rects]
    # The base's top: the base less the rectangles' footprints.
    region = shapely.box(-lx, -ly, lx, ly)
    if feet:
        region = region.difference(shapely.union_all([shapely.Polygon(f) for f in feet]))
    polys = [g for g in getattr(region, "geoms", [region]) if not g.is_empty and g.area > 1e-12]
    top_rings: list[tuple[list, list[list]]] = []
    for g in polys:
        ext = _ccw([(float(x), float(y)) for x, y in list(g.exterior.coords)[:-1]])
        holes = [_ccw([(float(x), float(y)) for x, y in list(r.coords)[:-1]])[::-1]
                 for r in g.interiors]
        top_rings.append((ext, holes))
    # Every corner at the base's top, for splitting the edges that meet there.
    corners = [*base_ring, *(p for f in feet for p in f),
               *(p for ext, holes in top_rings for r in (ext, *holes) for p in r)]

    faces: list[int] = []
    # Underside, looking down.
    under = [(x, y, 0.0) for x, y in base_ring[::-1]]
    faces.append(w.plane_face([w.loop(w.polygon(under), True)], under[0], (0, 0, -1)))
    # The base's sides: their top edges split where fins stand flush.
    side_top = _split(base_ring, corners)
    for i, (x, y) in enumerate(base_ring):
        nx_, ny_ = base_ring[(i + 1) % 4]
        top_run = _between(side_top, (x, y), (nx_, ny_))
        loop = [(x, y, 0.0), (nx_, ny_, 0.0), (nx_, ny_, zb),
                *((px, py, zb) for px, py in reversed(top_run)), (x, y, zb)]
        normal = (ny_ - y, -(nx_ - x), 0.0)
        faces.append(w.plane_face([w.loop(w.polygon(loop), True)], loop[0],
                                  np.asarray(normal) / np.linalg.norm(normal)))
    # Curved pins: their foot and top edges, made before the faces that use them.
    pins = [_pin_edges(w, o, zb, zt) for o in ovals]
    # The base's top.
    for ext, holes in top_rings:
        bounds = [w.loop(w.polygon([(x, y, zb) for x, y in _split(ext, corners)]), True)]
        bounds += [w.loop(w.polygon([(x, y, zb) for x, y in _split(h, corners)]), False)
                   for h in holes]
        poly = shapely.Polygon(ext, holes)
        for (cx, cy, _a, _b), pin in zip(ovals, pins, strict=True):
            if poly.contains(shapely.Point(cx, cy)):
                bounds.append(w.loop([w.oriented(pin["foot"], False)], False))
        faces.append(w.plane_face(bounds, (ext[0][0], ext[0][1], zb), (0, 0, 1)))
    # Rectangular fins: walls (their feet split where the base's top meets
    # them) and tops.
    for f in feet:
        foot = _split(f, corners)
        for i, (x, y) in enumerate(f):
            nx_, ny_ = f[(i + 1) % len(f)]
            run = _between(foot, (x, y), (nx_, ny_))
            loop = [(x, y, zb), *((px, py, zb) for px, py in run), (nx_, ny_, zb),
                    (nx_, ny_, zt), (x, y, zt)]
            normal = np.array([ny_ - y, -(nx_ - x), 0.0])
            faces.append(w.plane_face([w.loop(w.polygon(loop), True)], loop[0],
                                      normal / np.linalg.norm(normal)))
        cap = [(x, y, zt) for x, y in f]
        faces.append(w.plane_face([w.loop(w.polygon(cap), True)], cap[0], (0, 0, 1)))
    # Pins: walls and tops.
    for (cx, cy, _a, _b), pin in zip(ovals, pins, strict=True):
        wall = [w.oriented(pin["foot"], True), w.oriented(pin["seam"], True),
                w.oriented(pin["head"], False), w.oriented(pin["seam"], False)]
        faces.append(w.add(f"ADVANCED_FACE('',(#{w.loop(wall, True)}),#{pin['surface']},.T.)"))
        plane = w.add(f"PLANE('',#{w.axis((cx, cy, zt), (0, 0, 1), (1, 0, 0))})")
        cap = w.loop([w.oriented(pin["head"], True)], True)
        faces.append(w.add(f"ADVANCED_FACE('',(#{cap}),#{plane},.T.)"))
    shell = w.add("CLOSED_SHELL('',({}))".format(",".join(f"#{x}" for x in faces)))
    return w.add(f"MANIFOLD_SOLID_BREP('{_text(name)}',#{shell})")


def _between(ring: list[tuple[float, float]], a: tuple[float, float],
             b: tuple[float, float], eps: float = 1e-9) -> list[tuple[float, float]]:
    """The points of split *ring* strictly between its corners *a* and *b*
    (consecutive in the unsplit ring)."""
    def same(p, q):
        return abs(p[0] - q[0]) <= eps and abs(p[1] - q[1]) <= eps
    i = next(k for k, p in enumerate(ring) if same(p, a))
    out = []
    k = (i + 1) % len(ring)
    while not same(ring[k], b):
        out.append(ring[k])
        k = (k + 1) % len(ring)
    return out


def _pin_edges(w: _Brep, oval: Oval, zb: float, zt: float) -> dict[str, int]:
    """A pin's foot and head curves (counter-clockwise from above), its seam
    and its wall's surface. The curve's x direction runs along its longer
    semi-axis (OpenCASCADE wants the first semi-axis the major one)."""
    cx, cy, a, b = oval
    major_x = a >= b
    xdir = (1.0, 0.0, 0.0) if major_x else (0.0, 1.0, 0.0)
    r1, r2 = (a, b) if major_x else (b, a)
    start = (cx + a, cy) if major_x else (cx, cy + b)
    round_pin = abs(a - b) <= 1e-9

    def curve(z: float) -> int:
        place = w.axis((cx, cy, z), (0.0, 0.0, 1.0), xdir)
        if round_pin:
            return w.add(f"CIRCLE('',#{place},{_f(a)})")
        return w.add(f"ELLIPSE('',#{place},{_f(r1)},{_f(r2)})")

    v0 = w.vertex((start[0], start[1], zb))
    v1 = w.vertex((start[0], start[1], zt))
    c0, c1 = curve(zb), curve(zt)
    foot = w.add(f"EDGE_CURVE('',#{v0},#{v0},#{c0},.T.)")
    head = w.add(f"EDGE_CURVE('',#{v1},#{v1},#{c1},.T.)")
    vec = w.add(f"VECTOR('',#{w.direction((0.0, 0.0, 1.0))},{_f(zt - zb)})")
    seam_line = w.add(f"LINE('',#{w.point((start[0], start[1], zb))},#{vec})")
    seam = w.add(f"EDGE_CURVE('',#{v0},#{v1},#{seam_line},.T.)")
    if round_pin:
        surface = w.add(f"CYLINDRICAL_SURFACE('',#{w.axis((cx, cy, zb), (0, 0, 1), xdir)},"
                        f"{_f(a)})")
    else:
        surface = w.add(f"SURFACE_OF_LINEAR_EXTRUSION('',#{c0},#{vec})")
    return {"foot": foot, "head": head, "seam": seam, "surface": surface}


def step_text(shape: SinkShape, name: str = "Heatsink", *,
              when: _dt.datetime | None = None) -> str:
    """The shape as an AP214 STEP file: one product, one solid, mm."""
    w = _Brep()
    app = w.add("APPLICATION_CONTEXT('automotive design')")
    w.add("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',"
          f"2000,#{app})")
    pctx = w.add(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    pdctx = w.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    nm = _text(name)
    prod = w.add(f"PRODUCT('{nm}','{nm}','',(#{pctx}))")
    w.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
    pdf = w.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pd = w.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdctx})")
    pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    mm = w.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
    rad = w.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    sr = w.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    unc = w.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{mm},"
                "'distance_accuracy_value','confusion accuracy')")
    ctx = w.add("( GEOMETRIC_REPRESENTATION_CONTEXT(3) "
                f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) "
                f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{sr})) "
                "REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )")
    origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    solid = _solid(w, shape, name)
    rep = w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{nm}',(#{solid},#{origin}),#{ctx})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    stamp = (when or _dt.datetime.now()).strftime("%Y-%m-%dT%H:%M:%S")
    head = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('Heatsink generated by FYTA'),'2;1');",
        f"FILE_NAME('{nm}.step','{stamp}',(''),(''),'FYTA heatsink generator','FYTA','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
    ]
    body = [f"#{i}={text};" for i, text in enumerate(w.lines, start=1)]
    return "\n".join([*head, *body, "ENDSEC;", "END-ISO-10303-21;", ""])


def open_edges(shape: SinkShape) -> int:
    """How many straight edges of the written solid are not used exactly once
    each way (0 for a closed solid): a check on the writer."""
    w = _Brep()
    _solid(w, shape, "check")
    bad = 0
    for (a, b), n in w.uses.items():
        if n != 1 or w.uses.get((b, a), 0) != 1:
            bad += 1
    return bad


def write_step(shape: SinkShape, path, name: str = "Heatsink") -> None:
    from fyta.atomic_write import replacing
    with replacing(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(step_text(shape, name))


__all__ = ["SinkShape", "area_mm2", "ellipse_perimeter", "open_edges", "shape_of",
           "step_text", "triangles", "volume_mm3", "write_step"]
