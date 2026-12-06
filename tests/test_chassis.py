"""The 3D model around the board (fyta.chassis), on the chassis fixtures:
board detection and pairing, contacts, the air inside, and the solve with
solids of one temperature, as the enclosure and conducting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import shapely

DATA = Path(__file__).resolve().parent / "data" / "chassis"
TRUTH = json.loads((DATA / "truth.json").read_text(encoding="ascii"))
DESIGN = DATA / "carrier_board.kicad_pcb"
WITH_BOARD = [f for f, t in TRUTH["assemblies"].items() if t["board_in_file"]]


@pytest.fixture(scope="module")
def board():
    from fyta.board import load_board
    return load_board(DESIGN, use_cache=False)


@pytest.fixture(scope="module")
def bodies(board):
    from fyta.bodies import part_bodies
    from fyta.parts import resolve_parts
    return part_bodies(board, resolve_parts(board))[0]


@pytest.fixture(scope="module")
def proposals(board, bodies):
    from fyta.chassis.importer import propose
    return {fn: propose(DATA / fn, board, bodies) for fn in TRUTH["assemblies"]}


def _setup(proposals, fn):
    from fyta.chassis.importer import setup_for
    p = proposals[fn]
    return setup_for(p.model, p.placement, board_part=p.found.part, paired=p.paired)


# --- reading and detection ---------------------------------------------------------

def test_parts_are_read_apart_with_their_names(proposals):
    mf = proposals["enclosure_cast_aluminium.step"].model
    names = {p.path for p in mf.parts}
    assert {"base", "lid", "PCBA/carrier_board", "PCBA/U1", "standoff_3"} <= names
    plate = mf.part("PCBA/carrier_board")
    # The plate's volume: the outline less the four holes, 1.6 mm thick.
    holes = 4 * 0.5 * 24 * 1.6 ** 2 * np.sin(2 * np.pi / 24)
    want = (TRUTH["board"]["outline_area_mm2"] - holes) * 1.6
    assert plate.volume_mm3 == pytest.approx(want, rel=1e-3)
    # Outward normals: the lid's pedestals face down, the floor's top up.
    base = mf.part("base")
    up = base.normals[:, 2] > 0.999
    assert np.isclose(base.tris[up][:, :, 2], 3.0).any()


@pytest.mark.parametrize("fn", WITH_BOARD)
def test_board_found_turned_and_flipped(proposals, fn):
    t = TRUTH["assemblies"][fn]
    p = proposals[fn]
    assert p.found is not None and p.found.part == t["board_instance"]
    assert p.found.flipped == t["flipped"]
    assert np.allclose(p.placement, t["board_to_assembly"], atol=1e-3)
    # Its parts, by designator; standoffs and screws are not the design's.
    assert p.paired.paired == t["board_parts"]
    assert all("standoff" in u for u in p.paired.unpaired)
    # The second 1.6 mm plate (a mezzanine card) is not taken for the board.
    assert all(m.part != "PCBA/mezzanine_card" and m.part != "mezzanine_card"
               for m in p.matches)


def test_no_board_in_the_plastic_housing(proposals, board):
    from fyta.chassis.detect import board_outline
    from fyta.chassis.importer import manual_placement
    p = proposals["enclosure_plastic_no_board.step"]
    assert p.found is None and not p.matches
    m = manual_placement(p.model, board, turn_deg=90.0, offset=(62.5, 92.5, 12.1))
    c = board_outline(board).centroid
    got = m @ np.array([c.x, c.y, 0.0, 1.0])
    assert got[:3] == pytest.approx([62.5, 92.5, 12.1])
    t = TRUTH["assemblies"]["enclosure_plastic_no_board.step"]["board_to_assembly"]
    assert np.allclose(np.asarray(m)[:3, :3], np.asarray(t)[:3, :3])


# --- contacts ----------------------------------------------------------------------

def _contacts(proposals, board, bodies, fn):
    from fyta.chassis.contacts import board_targets, body_targets, find_contacts
    from fyta.chassis.detect import board_outline
    from fyta.chassis.setup import SOLVED
    s = _setup(proposals, fn)
    tb = s.to_board()
    parts = {q.path: q.transformed(tb) for q in proposals[fn].model.parts
             if q.path in s.solids and s.solids[q.path].role in SOLVED}
    return find_contacts(parts, board_targets(board_outline(board), 1.6)
                         + body_targets(bodies, 1.6))


@pytest.mark.parametrize("fn", WITH_BOARD)
def test_contacts_as_the_truth_has_them(proposals, board, bodies, fn):
    t = TRUTH["assemblies"][fn]
    found = {frozenset((c.lower, c.upper)): c for c in
             _contacts(proposals, board, bodies, fn)}
    rename = {p: f"part:{d}" for d, p in t["board_parts"].items()}
    for c in t["contacts"]:
        a, b = (rename.get(x, x) for x in (c["upper"], c["lower"]))
        if "screw" in a or "screw" in b:
            continue                  # screws are shown only: not solved
        if t["board_instance"] in (a, b):
            other = b if a == t["board_instance"] else a
            hit = [k for k in found if other in k and ({"board:top", "board:bottom"} & k)]
            assert hit, (fn, c)
            continue
        k = frozenset((a, b))
        assert k in found, (fn, c, sorted(map(sorted, found)))
        assert found[k].gap_mm == pytest.approx(c["gap_mm"], abs=1e-3)
        # A design part's body is its model's plan hull (leads included).
        rel = 0.1 if any(x.startswith("part:") for x in k) else 1e-3
        assert found[k].area_mm2 == pytest.approx(c["area_mm2"], rel=rel)


# --- the air inside ----------------------------------------------------------------

def test_air_inside_the_cast_box_and_an_opened_one(proposals, board):
    from fyta.chassis.detect import board_outline
    from fyta.chassis.model import prism_tris
    from fyta.chassis.voxel import air_map
    s = _setup(proposals, "enclosure_cast_aluminium.step")
    tb = s.to_board()
    mf = proposals["enclosure_cast_aluminium.step"].model
    left = s.left_out()
    tris = [p.transformed(tb).tris for p in mf.parts if p.path not in left]
    tris.append(prism_tris(board_outline(board), -1.6, 0.0))
    closed = air_map(tris, 1.0)
    assert closed.enclosed
    # About the inside's volume: 170 x 110 x 26 less what stands in it.
    assert 0.35e6 < closed.inside_volume_mm3 < 0.49e6
    opened = air_map([t for t, p in zip(tris, [q for q in mf.parts if q.path not in left]
                                         + [None], strict=True)
                      if p is None or p.path != "lid"], 1.0)
    assert not opened.enclosed


def test_voxel_fill_of_a_plate_with_holes(board):
    from fyta.chassis.detect import board_outline
    from fyta.chassis.model import prism_tris
    from fyta.chassis.voxel import Grid, fill
    outline = board_outline(board).difference(shapely.Point(40, 40).buffer(10))
    tris = prism_tris(outline, -1.6, 0.0)
    g = Grid.around(tris.reshape(-1, 3).min(axis=0), tris.reshape(-1, 3).max(axis=0), 0.4)
    occ = fill(tris, g)
    assert occ.sum() * 0.4 ** 3 == pytest.approx(outline.area * 1.6, rel=0.03)


def test_setup_round_trip(tmp_path, proposals):
    from fyta.chassis.setup import ChassisSetup
    s = _setup(proposals, "enclosure_cast_aluminium.step")
    s.enclosure = True
    s.contacts["a|b"] = type(s.contact("x"))(False, 1.5)
    d = s.to_dict(DATA)
    assert d["file"] == "enclosure_cast_aluminium.step"
    back = ChassisSetup.from_dict(json.loads(json.dumps(d)), DATA)
    assert Path(back.file) == DATA / "enclosure_cast_aluminium.step"
    assert back.enclosure and back.contacts["a|b"].r_k_cm2_w == 1.5
    assert np.allclose(back.matrix(), s.matrix())
    assert {k: v.to_dict() for k, v in back.solids.items()} == \
        {k: v.to_dict() for k, v in s.solids.items()}


# --- the solve ---------------------------------------------------------------------

def _run(board, s, *, mesh=40.0, **kw):
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    from fyta.settings import ThermalSettings
    pf = ProjectFile.load(DATA / "carrier_board.fyta")
    st = ThermalSettings.from_dict({"mesh_max_area_mm2": mesh,
                                    "chassis": s.to_dict() if s is not None else {}, **kw})
    return run_analysis(board, build_copper(board).shapes, pf, settings=st)


def _tj(a, des):
    return {r.designator: r.t_junction_c for r in a.part_rows}[des]


@pytest.fixture(scope="module")
def bare(board):
    return _run(board, None)


def test_lid_through_a_gap_pad_cools_the_processor(board, proposals, bare):
    s = _setup(proposals, "enclosure_cast_aluminium.step")
    a = _run(board, s)
    r = a.result
    assert r.converged and abs(r.balance_error_w) < 1e-3
    assert r.power_in_w == pytest.approx(bare.result.power_in_w)
    assert _tj(a, "U1") < _tj(bare, "U1") - 30.0
    cres = r.extras["chassis"]
    pad = {c.key: c for c in cres.contacts}["part:U1|gap_pad_U1"]
    assert pad.heat_w > 3.0               # most of U1's heat goes up into the lid
    assert a.to_dict()["chassis"]["solids"]


def test_the_cast_box_as_the_enclosure(board, proposals):
    s = _setup(proposals, "enclosure_cast_aluminium.step")
    s.enclosure = True
    a = _run(board, s)
    r = a.result
    assert r.converged and abs(r.balance_error_w) < 1e-2
    enc = a.chassis.enclosure
    cres = r.extras["chassis"]
    walls = cres.solids["lid"].t_c
    # Sealed: the inside air sits between the walls and the hottest point,
    # the walls above the room.
    assert a.settings.ambient_c < walls < enc.t_air_c < r.t_max_c
    assert enc.vent_w == pytest.approx(0.0)
    # Everything leaves through the outside of the box.
    assert sum(r.routes_w.values()) == pytest.approx(r.power_in_w, abs=1e-2)


def test_conducting_steel_walls(board, proposals):
    s = _setup(proposals, "enclosure_sheet_steel.step")
    for k in ("base", "cover", "bracket_Q1"):
        s.solids[k].role = "conducting"
    s.voxel_mm = 2.0
    s.enclosure = True
    a = _run(board, s)
    r = a.result
    assert r.converged and abs(r.balance_error_w) < 1e-2
    cres = r.extras["chassis"]
    cover = cres.solids["cover"]
    assert cover.t_voxels is not None and cover.t_max_c - cover.t_min_c > 0.5
    # The same box lumped is warmer inside but in the same range.
    for k in ("base", "cover", "bracket_Q1"):
        s.solids[k].role = "one temperature"
    lumped = _run(board, s)
    assert abs(lumped.chassis.enclosure.t_air_c - a.chassis.enclosure.t_air_c) < 10.0
    assert any("flatters" in n for n in lumped.info.notes)
