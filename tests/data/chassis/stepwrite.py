"""A small AP214 STEP writer for the chassis fixtures (tests/data/chassis).

Solids are vertical prisms over a plan outline, with holes, bounded by planar
faces only (round things are polygons), so OpenCASCADE reads them without
any curved-surface tessellation. A :class:`Product` holds solids or placed
children (instances of other products, each with its own name and 4x4
placement), so a file can carry a nested assembly with one part used many
times, the way mechanical CAD exports them. Instance names become the node
names the converter reports; product names its mesh names.

Written for these fixtures only; not a general STEP library.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Vec = tuple[float, float, float]


def f(v: float) -> str:
    """A STEP real: always a decimal point, no float noise."""
    v = round(float(v), 9) + 0.0
    s = repr(v).upper()
    if "E" in s:
        mant, exp = s.split("E")
        return (mant if "." in mant else mant + ".") + "E" + exp
    return s if "." in s else s + "."


def _unit(a) -> tuple[float, float, float]:
    a = np.asarray(a, dtype=np.float64)
    return tuple(float(x) for x in a / np.linalg.norm(a))


def ring_area(ring) -> float:
    """Signed plan area: positive counter-clockwise."""
    a = 0.0
    for i, (x0, y0) in enumerate(ring):
        x1, y1 = ring[(i + 1) % len(ring)]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def ccw(ring):
    ring = [(float(x), float(y)) for x, y in ring]
    return ring if ring_area(ring) > 0 else ring[::-1]


def circle(cx: float, cy: float, r: float, n: int = 24):
    """A regular n-gon through radius r, counter-clockwise."""
    return [(cx + r * np.cos(2 * np.pi * k / n), cy + r * np.sin(2 * np.pi * k / n))
            for k in range(n)]


def rect(x0: float, y0: float, x1: float, y1: float):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


@dataclass
class Solid:
    """A prism over ``outer`` (minus ``holes``) from ``z0`` to ``z1``."""
    outer: list
    z0: float
    z1: float
    holes: list = field(default_factory=list)


def box(x0, y0, z0, x1, y1, z1) -> Solid:
    return Solid(rect(x0, y0, x1, y1), z0, z1)


def cylinder(cx, cy, r, z0, z1, n: int = 24) -> Solid:
    return Solid(circle(cx, cy, r, n), z0, z1)


@dataclass
class Product:
    name: str
    solids: list[Solid] = field(default_factory=list)
    #: ``(instance name, product, 4x4 placement in this product's frame)``
    children: list = field(default_factory=list)

    def add(self, name: str, product: Product, placement=None) -> None:
        self.children.append((name, product, np.eye(4) if placement is None
                              else np.asarray(placement, dtype=np.float64)))


def placement(rot_z_deg: float = 0.0, translate: Vec = (0.0, 0.0, 0.0),
              flip_x: bool = False) -> np.ndarray:
    """A placement: optionally turned over about X first (y and z negated,
    a part on the far side), then turned about Z, then moved."""
    m = np.eye(4)
    if flip_x:
        m = np.diag([1.0, -1.0, -1.0, 1.0])
    a = np.radians(rot_z_deg)
    c, s = np.cos(a), np.sin(a)
    c, s = (float(round(x)) if abs(x - round(x)) < 1e-12 else float(x) for x in (c, s))
    rz = np.eye(4)
    rz[:2, :2] = [[c, -s], [s, c]]
    t = np.eye(4)
    t[:3, 3] = translate
    return t @ rz @ m


class _Writer:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, text: str) -> int:
        self.lines.append(text)
        return len(self.lines)

    def point(self, p) -> int:
        return self.add(f"CARTESIAN_POINT('',({f(p[0])},{f(p[1])},{f(p[2])}))")

    def direction(self, d) -> int:
        return self.add(f"DIRECTION('',({f(d[0])},{f(d[1])},{f(d[2])}))")

    def axis(self, origin, z, x) -> int:
        o, zz, xx = self.point(origin), self.direction(z), self.direction(x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{o},#{zz},#{xx})")


def _newell(pts) -> tuple[float, float, float]:
    """A polygon's normal (Newell), right for concave loops too."""
    n = np.zeros(3)
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        n += [(p[1] - q[1]) * (p[2] + q[2]), (p[2] - q[2]) * (p[0] + q[0]),
              (p[0] - q[0]) * (p[1] + q[1])]
    return _unit(n)


def _brep(w: _Writer, s: Solid, name: str) -> int:
    """A MANIFOLD_SOLID_BREP of a prism with holes."""
    outer = ccw(s.outer)
    holes = [ccw(h)[::-1] for h in s.holes]          # clockwise
    rings = [outer, *holes]
    verts: list[Vec] = []
    bot_rings, top_rings = [], []
    for ring in rings:
        base = len(verts)
        verts.extend((x, y, s.z0) for x, y in ring)
        verts.extend((x, y, s.z1) for x, y in ring)
        n = len(ring)
        bot_rings.append([base + i for i in range(n)])
        top_rings.append([base + n + i for i in range(n)])
    faces: list[list[list[int]]] = []
    # Top: rings as they are (outer CCW, holes CW seen from +z); bottom:
    # every ring reversed.
    faces.append(top_rings)
    faces.append([r[::-1] for r in bot_rings])
    for b, t in zip(bot_rings, top_rings, strict=True):
        n = len(b)
        for i in range(n):
            j = (i + 1) % n
            faces.append([[b[i], b[j], t[j], t[i]]])

    vp = [w.add(f"VERTEX_POINT('',#{w.point(v)})") for v in verts]
    edges: dict[tuple[int, int], int] = {}
    face_ids = []
    for loops in faces:
        bounds = []
        for li, loop in enumerate(loops):
            oes = []
            for i, a in enumerate(loop):
                b = loop[(i + 1) % len(loop)]
                key = (min(a, b), max(a, b))
                if key not in edges:
                    pa, pb = verts[key[0]], verts[key[1]]
                    d = np.subtract(pb, pa)
                    vec = w.add(f"VECTOR('',#{w.direction(_unit(d))},{f(np.linalg.norm(d))})")
                    line = w.add(f"LINE('',#{w.point(pa)},#{vec})")
                    edges[key] = w.add(f"EDGE_CURVE('',#{vp[key[0]]},#{vp[key[1]]},#{line},.T.)")
                same = ".T." if (a, b) == key else ".F."
                oes.append(w.add(f"ORIENTED_EDGE('',*,*,#{edges[key]},{same})"))
            loop_id = w.add("EDGE_LOOP('',({}))".format(",".join(f"#{o}" for o in oes)))
            kind = "FACE_OUTER_BOUND" if li == 0 else "FACE_BOUND"
            bounds.append(w.add(f"{kind}('',#{loop_id},.T.)"))
        pts = [verts[k] for k in loops[0]]
        normal = _newell(pts)
        xdir = _unit(np.subtract(pts[1], pts[0]))
        plane = w.add(f"PLANE('',#{w.axis(pts[0], normal, xdir)})")
        face_ids.append(w.add("ADVANCED_FACE('',({}),#{},.T.)".format(
            ",".join(f"#{b}" for b in bounds), plane)))
    shell = w.add("CLOSED_SHELL('',({}))".format(",".join(f"#{x}" for x in face_ids)))
    return w.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")


def _context(w: _Writer) -> int:
    mm = w.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
    rad = w.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    sr = w.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    unc = w.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{mm},"
                "'distance_accuracy_value','confusion accuracy')")
    return w.add("( GEOMETRIC_REPRESENTATION_CONTEXT(3) "
                 f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) "
                 f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{sr})) "
                 "REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )")


def write(root: Product, path, description: str = "FYTA synthetic chassis fixture") -> None:
    """Write *root* and everything under it to *path*."""
    w = _Writer()
    app = w.add("APPLICATION_CONTEXT('automotive design')")
    w.add("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',"
          f"2000,#{app})")
    pctx = w.add(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    pdctx = w.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    ctx = _context(w)
    done: dict[int, tuple[int, int, int]] = {}   # id(product) -> (pd, rep, origin)

    def emit(p: Product) -> tuple[int, int, int]:
        if id(p) in done:
            return done[id(p)]
        prod = w.add(f"PRODUCT('{p.name}','{p.name}','',(#{pctx}))")
        w.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
        pdf = w.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
        pd = w.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdctx})")
        pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
        origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        places = [w.axis(m[:3, 3], m[:3, 2], m[:3, 0]) for _n, _c, m in p.children]
        solids = [_brep(w, s, f"{p.name}_{i}") for i, s in enumerate(p.solids)]
        items = ",".join(f"#{i}" for i in [*solids, origin, *places])
        kind = "ADVANCED_BREP_SHAPE_REPRESENTATION" if solids else "SHAPE_REPRESENTATION"
        rep = w.add(f"{kind}('{p.name}',({items}),#{ctx})")
        w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
        done[id(p)] = (pd, rep, origin)
        for (name, child, _m), place in zip(p.children, places, strict=True):
            c_pd, c_rep, c_origin = emit(child)
            nauo = w.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{name}','{name}','',#{pd},"
                         f"#{c_pd},$)")
            nauo_pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',#{nauo})")
            idt = w.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{c_origin},#{place})")
            rr = w.add(f"( REPRESENTATION_RELATIONSHIP('','',#{c_rep},#{rep}) "
                       f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt}) "
                       "SHAPE_REPRESENTATION_RELATIONSHIP() )")
            w.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{rr},#{nauo_pds})")
        return done[id(p)]

    emit(root)
    head = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(('{description}'),'2;1');",
        f"FILE_NAME('{root.name}.step','2026-01-01T00:00:00',('FYTA'),('FYTA'),"
        "'tests/data/chassis/generate.py','FYTA','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
    ]
    body = [f"#{i}={text};" for i, text in enumerate(w.lines, start=1)]
    text = "\n".join([*head, *body, "ENDSEC;", "END-ISO-10303-21;", ""])
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
