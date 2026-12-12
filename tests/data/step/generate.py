"""Write the synthetic STEP files used by tests/test_step_model.py.

Every file here is authored by this script (no vendor models). Run from the
repo root to regenerate:

    uv run python tests/data/step/generate.py

The files are AP214 (AUTOMOTIVE_DESIGN) B-rep solids bounded by planar faces:
straight edges (LINE), planes (PLANE), one CLOSED_SHELL per solid.

- box_10x6x2.step: a 10 x 6 x 2 mm box spanning x 5..15, y 3..9, z 1..3.
- stepped_block.step: an L-shaped prism (plan: 10 x 6 with a 4 x 3 notch cut
  from the +x+y corner, area 48 mm^2), z 0..2, as a single solid.
- assembly_two_boxes.step: one 4 x 2 x 1 mm box product (spanning 0..4,
  0..2, 0..1 in its own frame) used twice by an assembly: instance A at
  (+20, 0, 0); instance B rotated +90 deg about Z then moved to (0, 10, 0).
- box_inch.step: a 1 x 0.5 x 0.25 inch box at the origin, in INCH units.
- cylinder_r2_h1.step: a radius 2 mm cylinder on the Z axis, z 0..1 (curved
  faces, so the tessellation tolerances matter).
- box_coloured.step: box_10x6x2's box styled as a CAD tool colours a model:
  the solid red (0.8, 0.1, 0.1) and its top face blue (0.1, 0.2, 0.9) over
  that.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent


class _Writer:
    def __init__(self) -> None:
        self.lines: list[str] = []
        #: The ADVANCED_FACE ids of the last solid written, in its face order.
        self.last_faces: list[int] = []

    def add(self, text: str) -> int:
        self.lines.append(text)
        return len(self.lines)

    def point(self, p: tuple[float, float, float]) -> int:
        return self.add(f"CARTESIAN_POINT('',({_f(p[0])},{_f(p[1])},{_f(p[2])}))")

    def direction(self, d: tuple[float, float, float]) -> int:
        return self.add(f"DIRECTION('',({_f(d[0])},{_f(d[1])},{_f(d[2])}))")

    def axis(self, origin, z, x) -> int:
        o, zz, xx = self.point(origin), self.direction(z), self.direction(x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{o},#{zz},#{xx})")


def _f(v: float) -> str:
    s = repr(float(v)).upper()
    if "E" in s:
        mant, exp = s.split("E")
        return (mant if "." in mant else mant + ".") + "E" + exp
    return s if "." in s else s + "."


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = (a[0] ** 2 + a[1] ** 2 + a[2] ** 2) ** 0.5
    return (a[0] / n, a[1] / n, a[2] / n)


def _solid(w: _Writer, verts, faces, name: str) -> int:
    """A MANIFOLD_SOLID_BREP from vertices and outward counter-clockwise faces."""
    vp = [w.add(f"VERTEX_POINT('',#{w.point(v)})") for v in verts]
    edges: dict[tuple[int, int], int] = {}
    face_ids = []
    for face in faces:
        oes = []
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            key = (min(a, b), max(a, b))
            if key not in edges:
                pa, pb = verts[key[0]], verts[key[1]]
                d = _sub(pb, pa)
                length = sum(c * c for c in d) ** 0.5
                vec = w.add(f"VECTOR('',#{w.direction(_unit(d))},{_f(length)})")
                line = w.add(f"LINE('',#{w.point(pa)},#{vec})")
                edges[key] = w.add(f"EDGE_CURVE('',#{vp[key[0]]},#{vp[key[1]]},#{line},.T.)")
            same = ".T." if (a, b) == key else ".F."
            oes.append(w.add(f"ORIENTED_EDGE('',*,*,#{edges[key]},{same})"))
        loop = w.add("EDGE_LOOP('',({}))".format(",".join(f"#{o}" for o in oes)))
        bound = w.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        p0, p1, p2 = verts[face[0]], verts[face[1]], verts[face[-1]]
        normal = _unit(_cross(_sub(p1, p0), _sub(p2, p0)))
        plane = w.add(f"PLANE('',#{w.axis(p0, normal, _unit(_sub(p1, p0)))})")
        face_ids.append(w.add(f"ADVANCED_FACE('',(#{bound}),#{plane},.T.)"))
    shell = w.add("CLOSED_SHELL('',({}))".format(",".join(f"#{f}" for f in face_ids)))
    w.last_faces = face_ids
    return w.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")


def _styled(w: _Writer, item: int, rgb: tuple[float, float, float]) -> int:
    """A STYLED_ITEM giving *item* (a solid or a face) a surface colour."""
    col = w.add(f"COLOUR_RGB('',{_f(rgb[0])},{_f(rgb[1])},{_f(rgb[2])})")
    fill_col = w.add(f"FILL_AREA_STYLE_COLOUR('',#{col})")
    fill = w.add(f"FILL_AREA_STYLE('',(#{fill_col}))")
    area = w.add(f"SURFACE_STYLE_FILL_AREA(#{fill})")
    side = w.add(f"SURFACE_SIDE_STYLE('',(#{area}))")
    usage = w.add(f"SURFACE_STYLE_USAGE(.BOTH.,#{side})")
    psa = w.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{usage}))")
    return w.add(f"STYLED_ITEM('color',(#{psa}),#{item})")


def _coloured_box_file(name: str) -> str:
    """box_10x6x2's box, the solid red and its top face blue."""
    w = _Writer()
    pctx, pdctx = _header(w)
    _pd, pds = _product(w, name, pctx, pdctx)
    ctx = _context(w, inch=False)
    origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    solid = _solid(w, *_box(5.0, 3.0, 1.0, 15.0, 9.0, 3.0), f"{name}_0")
    top = w.last_faces[1]                      # _prism's faces: bottom, top, sides
    rep = w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',(#{solid},#{origin}),#{ctx})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    styles = [_styled(w, solid, (0.8, 0.1, 0.1)), _styled(w, top, (0.1, 0.2, 0.9))]
    w.add("MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({}),#{})".format(
        ",".join(f"#{i}" for i in styles), ctx))
    return _wrap(name, w)


def _prism(outline, z0: float, z1: float):
    """Vertices and faces of a vertical prism over a CCW plan outline."""
    n = len(outline)
    verts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
    bottom = list(reversed(range(n)))
    top = [n + i for i in range(n)]
    sides = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return verts, [bottom, top, *sides]


def _box(x0, y0, z0, x1, y1, z1):
    return _prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1)


def _context(w: _Writer, inch: bool) -> int:
    mm = w.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
    length = mm
    if inch:
        factor = w.add(f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#{mm})")
        dims = w.add("DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)")
        length = w.add(
            f"( CONVERSION_BASED_UNIT('INCH',#{factor}) LENGTH_UNIT() NAMED_UNIT(#{dims}) )"
        )
    rad = w.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    sr = w.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    unc = w.add(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{length},"
        "'distance_accuracy_value','confusion accuracy')"
    )
    return w.add(
        "( GEOMETRIC_REPRESENTATION_CONTEXT(3) "
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) "
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{rad},#{sr})) "
        "REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )"
    )


def _product(w: _Writer, name: str, pctx: int, pdctx: int) -> tuple[int, int]:
    """PRODUCT_DEFINITION and PRODUCT_DEFINITION_SHAPE ids of a new product."""
    prod = w.add(f"PRODUCT('{name}','{name}','',(#{pctx}))")
    w.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
    pdf = w.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pd = w.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdctx})")
    pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    return pd, pds


def _header(w: _Writer) -> tuple[int, int]:
    app = w.add("APPLICATION_CONTEXT('automotive design')")
    w.add(
        f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})"
    )
    pctx = w.add(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    pdctx = w.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    return pctx, pdctx


def _part_file(name: str, solids, inch: bool = False) -> str:
    """A single-product file holding one or more solids."""
    w = _Writer()
    pctx, pdctx = _header(w)
    _pd, pds = _product(w, name, pctx, pdctx)
    ctx = _context(w, inch)
    origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    ids = [_solid(w, v, f, f"{name}_{i}") for i, (v, f) in enumerate(solids)]
    items = ",".join(f"#{i}" for i in [*ids, origin])
    rep = w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',({items}),#{ctx})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    return _wrap(name, w)


def _cylinder(w: _Writer, r: float, z0: float, z1: float, name: str) -> int:
    """A solid right circular cylinder on the Z axis (one seam edge)."""
    z, x = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
    v0 = w.add(f"VERTEX_POINT('',#{w.point((r, 0.0, z0))})")
    v1 = w.add(f"VERTEX_POINT('',#{w.point((r, 0.0, z1))})")
    c0 = w.add(f"CIRCLE('',#{w.axis((0.0, 0.0, z0), z, x)},{_f(r)})")
    c1 = w.add(f"CIRCLE('',#{w.axis((0.0, 0.0, z1), z, x)},{_f(r)})")
    e0 = w.add(f"EDGE_CURVE('',#{v0},#{v0},#{c0},.T.)")
    e1 = w.add(f"EDGE_CURVE('',#{v1},#{v1},#{c1},.T.)")
    vec = w.add(f"VECTOR('',#{w.direction(z)},{_f(z1 - z0)})")
    seam_line = w.add(f"LINE('',#{w.point((r, 0.0, z0))},#{vec})")
    seam = w.add(f"EDGE_CURVE('',#{v0},#{v1},#{seam_line},.T.)")

    def face(surface: int, edges: list[tuple[int, bool]]) -> int:
        oes = [
            w.add(f"ORIENTED_EDGE('',*,*,#{e},{'.T.' if same else '.F.'})") for e, same in edges
        ]
        loop = w.add("EDGE_LOOP('',({}))".format(",".join(f"#{o}" for o in oes)))
        bound = w.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        return w.add(f"ADVANCED_FACE('',(#{bound}),#{surface},.T.)")

    side_surf = w.add(f"CYLINDRICAL_SURFACE('',#{w.axis((0.0, 0.0, z0), z, x)},{_f(r)})")
    side = face(side_surf, [(e0, True), (seam, True), (e1, False), (seam, False)])
    bottom_plane = w.add(f"PLANE('',#{w.axis((0.0, 0.0, z0), (0.0, 0.0, -1.0), x)})")
    bottom = face(bottom_plane, [(e0, False)])
    top_plane = w.add(f"PLANE('',#{w.axis((0.0, 0.0, z1), z, x)})")
    top = face(top_plane, [(e1, True)])
    shell = w.add(f"CLOSED_SHELL('',(#{side},#{bottom},#{top}))")
    return w.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")


def _cylinder_file(name: str, r: float, z0: float, z1: float, inch: bool = False) -> str:
    w = _Writer()
    pctx, pdctx = _header(w)
    _pd, pds = _product(w, name, pctx, pdctx)
    ctx = _context(w, inch)
    origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    solid = _cylinder(w, r, z0, z1, name)
    rep = w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',(#{solid},#{origin}),#{ctx})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")
    return _wrap(name, w)


def _assembly_file(name: str) -> str:
    """Root assembly with two placed instances of one 4 x 2 x 1 box product."""
    w = _Writer()
    pctx, pdctx = _header(w)
    ctx = _context(w, inch=False)

    asm_pd, asm_pds = _product(w, name, pctx, pdctx)
    asm_origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    # Placements of the two instances in the assembly frame.
    place_a = w.axis((20.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    place_b = w.axis((0.0, 10.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    asm_rep = w.add(
        f"SHAPE_REPRESENTATION('{name}',(#{asm_origin},#{place_a},#{place_b}),#{ctx})"
    )
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{asm_pds},#{asm_rep})")

    part_pd, part_pds = _product(w, "small_box", pctx, pdctx)
    part_origin = w.axis((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    verts, faces = _box(0.0, 0.0, 0.0, 4.0, 2.0, 1.0)
    solid = _solid(w, verts, faces, "small_box")
    part_rep = w.add(
        f"ADVANCED_BREP_SHAPE_REPRESENTATION('small_box',(#{solid},#{part_origin}),#{ctx})"
    )
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{part_pds},#{part_rep})")

    for label, place in (("A", place_a), ("B", place_b)):
        nauo = w.add(
            f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{label}','{label}','',#{asm_pd},#{part_pd},$)"
        )
        nauo_pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',#{nauo})")
        idt = w.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{part_origin},#{place})")
        rr = w.add(
            f"( REPRESENTATION_RELATIONSHIP('','',#{part_rep},#{asm_rep}) "
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt}) "
            "SHAPE_REPRESENTATION_RELATIONSHIP() )"
        )
        w.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{rr},#{nauo_pds})")
    return _wrap(name, w)


def _wrap(name: str, w: _Writer) -> str:
    head = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('FYTA synthetic test model'),'2;1');",
        f"FILE_NAME('{name}.step','2026-01-01T00:00:00',('FYTA'),('FYTA'),"
        "'tests/data/step/generate.py','FYTA','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
    ]
    body = [f"#{i}={text};" for i, text in enumerate(w.lines, start=1)]
    return "\n".join([*head, *body, "ENDSEC;", "END-ISO-10303-21;", ""])


def main() -> None:
    files = {
        "box_10x6x2.step": _part_file("box_10x6x2", [_box(5.0, 3.0, 1.0, 15.0, 9.0, 3.0)]),
        "stepped_block.step": _part_file(
            "stepped_block",
            [_prism([(0, 0), (10, 0), (10, 3), (6, 3), (6, 6), (0, 6)], 0.0, 2.0)],
        ),
        "assembly_two_boxes.step": _assembly_file("assembly_two_boxes"),
        "box_inch.step": _part_file("box_inch", [_box(0.0, 0.0, 0.0, 1.0, 0.5, 0.25)], inch=True),
        "cylinder_r2_h1.step": _cylinder_file("cylinder_r2_h1", 2.0, 0.0, 1.0),
        "box_coloured.step": _coloured_box_file("box_coloured"),
    }
    for fname, text in files.items():
        (HERE / fname).write_text(text, encoding="ascii", newline="\n")
        print("wrote", fname)


if __name__ == "__main__":
    main()
