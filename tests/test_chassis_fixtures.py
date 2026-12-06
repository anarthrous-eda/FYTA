"""The chassis fixtures (tests/data/chassis): they regenerate unchanged, the
board loads and solves with its bodies from the part models, and each
enclosure holds its parts where truth.json says, touching where it says."""
from __future__ import annotations

import fnmatch
import functools
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely

DATA = Path(__file__).resolve().parent / "data" / "chassis"
TRUTH = json.loads((DATA / "truth.json").read_text(encoding="ascii"))
DESIGN = DATA / "carrier_board.kicad_pcb"


def _generated(root: Path) -> list[Path]:
    return sorted(p.relative_to(root) for p in root.rglob("*")
                  if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts)


def test_generator_reproduces_the_committed_files(tmp_path):
    spec = importlib.util.spec_from_file_location("chassis_generate", DATA / "generate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        mod.main(tmp_path)
    finally:
        sys.modules.pop(spec.name, None)
    assert _generated(tmp_path) == _generated(DATA)
    for rel in _generated(DATA):
        assert (tmp_path / rel).read_bytes() == (DATA / rel).read_bytes(), rel


# --- the board ------------------------------------------------------------------

@pytest.fixture(scope="module")
def board():
    from fyta.board import load_board
    return load_board(DESIGN, use_cache=False)


def test_board_outline_stackup_and_parts(board):
    tb = TRUTH["board"]
    pts = [(p.x, p.y) for p in board.extract.board_outline]
    assert shapely.Polygon(pts).area == pytest.approx(tb["outline_area_mm2"])
    assert shapely.Polygon(pts).symmetric_difference(
        shapely.Polygon(tb["outline"])).area < 1e-6
    assert len(board.stackup.copper) == 4
    assert board.stackup.total_thickness_mm == pytest.approx(tb["thickness_mm"])
    des = {c.designator for c in board.components}
    assert set(tb["parts"]) | {"H1", "H2", "H3", "H4"} <= des


def test_bodies_come_from_the_part_models(board):
    from fyta.bodies import SOURCE_DESIGN_MODEL, part_bodies
    from fyta.parts import resolve_parts
    bodies, notes = part_bodies(board, resolve_parts(board))
    assert not notes
    gen = _generator()
    for des, spec in TRUTH["board"]["parts"].items():
        b = bodies[des]
        boxes = gen.BODIES[spec["model"]]
        assert b.source == SOURCE_DESIGN_MODEL, des
        assert b.bottom == (spec["side"] == "bottom"), des
        assert b.z_top_mm == pytest.approx(max(x[5] for x in boxes), abs=1e-6), des
        cx, cy = b.outline.centroid.x, b.outline.centroid.y
        if spec["model"] != "DPAK":            # the DPAK's body is off its centre
            assert (cx, cy) == pytest.approx((spec["x"], spec["y"]), abs=1e-6), des


@functools.cache
def _generator():
    spec = importlib.util.spec_from_file_location("chassis_generate_q", DATA / "generate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_board_solves_with_its_powers(tmp_path, capsys):
    from fyta.cli import main
    work = tmp_path / "c"
    shutil.copytree(DATA, work, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    main(["run", str(work / DESIGN.name), "--json", "--mesh-area", "20"])
    doc = json.loads(capsys.readouterr().out)
    assert doc["power_w"] == pytest.approx(sum(TRUTH["board"]["powers_w"].values()))
    assert abs(doc["solver"]["balance_error_w"]) < 1e-4
    levels = {p["designator"]: p["level"] for p in doc["parts"]}
    assert levels["U1"] == "FEM + 2R" and levels["U3"] == "FEM + 2R"
    # In still air on its own, the processor is over its limit: the reason
    # for a chassis.
    (u1,) = [p for p in doc["parts"] if p["designator"] == "U1"]
    assert u1["t_junction_c"] > 100.0


# --- the assemblies ---------------------------------------------------------------

def _node_meshes(path: Path) -> dict[str, np.ndarray]:
    """Each named instance's triangles (k, 3, 3) in the file's frame, mm,
    keyed by its path of instance names below the root."""
    import cascadio

    from fyta.geometry.step_model import _glb_chunks, _node_matrix, _primitive_triangles
    glb = cascadio.load(path.read_bytes(), file_type="step", tol_linear=0.05,
                        tol_angular=0.5, merge_primitives=True)
    doc, binary = _glb_chunks(glb)
    nodes, meshes = doc["nodes"], doc["meshes"]
    (root,) = doc["scenes"][doc.get("scene", 0)]["nodes"]
    out: dict[str, list[np.ndarray]] = {}
    world_root = _node_matrix(nodes[root])
    stack = [(c, world_root, "") for c in nodes[root].get("children", [])]
    while stack:
        ni, parent, prefix = stack.pop()
        node = nodes[ni]
        world = parent @ _node_matrix(node)
        name = prefix + node.get("name", f"#{ni}")
        if "mesh" in node:
            for prim in meshes[node["mesh"]]["primitives"]:
                pos, tri = _primitive_triangles(doc, binary, prim)
                p = (pos @ world[:3, :3].T + world[:3, 3]) * 1000.0
                out.setdefault(name, []).append(p[tri])
        stack.extend((c, world, name + "/") for c in node.get("children", []))
    return {k: np.concatenate(v) for k, v in out.items()}


ASSEMBLIES = sorted(TRUTH["assemblies"])


@pytest.fixture(scope="module")
def meshes() -> dict[str, dict[str, np.ndarray]]:
    return {fn: _node_meshes(DATA / fn) for fn in ASSEMBLIES}


@pytest.mark.parametrize("fn", ASSEMBLIES)
def test_assembly_bounds_and_names(meshes, fn):
    t = TRUTH["assemblies"][fn]
    m = meshes[fn]
    allv = np.concatenate([v.reshape(-1, 3) for v in m.values()])
    assert allv.min(axis=0) == pytest.approx(t["bounds_mm"][0], abs=1e-3)
    assert allv.max(axis=0) == pytest.approx(t["bounds_mm"][1], abs=1e-3)
    names = set(m)
    if t["board_in_file"]:
        assert t["board_instance"] in names
        assert set(t["board_parts"].values()) <= names
    assert set(t["not_in_design"]) <= names
    for c in t["contacts"]:
        assert c["upper"] in names and c["lower"] in names
    for pattern in t["materials"]:
        assert fnmatch.filter(names, pattern), pattern


def _apply(m, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ np.asarray(m)[:3, :3].T + np.asarray(m)[:3, 3]


@pytest.mark.parametrize("fn", [f for f in ASSEMBLIES
                                if TRUTH["assemblies"][f]["board_in_file"]])
def test_board_sits_where_the_truth_says(meshes, fn):
    """The board's corners (top and bottom faces) carried by the truth's
    placement are the plate's own vertices, and its parts' models sit on it."""
    t = TRUTH["assemblies"][fn]
    tb = TRUTH["board"]
    plate = meshes[fn][t["board_instance"]].reshape(-1, 3)
    for z in (0.0, -tb["thickness_mm"]):
        corners = _apply(t["board_to_assembly"], [(x, y, z) for x, y in tb["outline"]])
        d = np.linalg.norm(plate[None, :, :] - corners[:, None, :], axis=2).min(axis=1)
        assert d.max() < 1e-3, (fn, z, d)
    # The board's top face is where its z = 0 goes; flipped, it faces down.
    m = np.asarray(t["board_to_assembly"])
    assert (m[2, 2] < 0) == t["flipped"]
    gen = _generator()
    for des, node in t["board_parts"].items():
        local = np.array([[b[0], b[1], b[2]] for b in gen.BODIES[tb["parts"][des]["model"]]]
                         + [[b[3], b[4], b[5]] for b in gen.BODIES[tb["parts"][des]["model"]]])
        lo, hi = local.min(axis=0), local.max(axis=0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])])
        want = _apply(m @ gen.part_placement(des), corners)
        got = meshes[fn][node].reshape(-1, 3)
        assert got.min(axis=0) == pytest.approx(want.min(axis=0), abs=1e-3), (fn, des)
        assert got.max(axis=0) == pytest.approx(want.max(axis=0), abs=1e-3), (fn, des)


def _flat_at(tris: np.ndarray, z: float) -> shapely.Geometry:
    """The plan area of the horizontal triangles at height z."""
    flat = np.all(np.abs(tris[:, :, 2] - z) < 1e-4, axis=1)
    polys = [shapely.Polygon(t[:, :2]) for t in tris[flat]]
    polys = [p for p in polys if p.area > 1e-9]
    return shapely.union_all(polys) if polys else shapely.Polygon()


@pytest.mark.parametrize("fn", ASSEMBLIES)
def test_contacts_touch_where_the_truth_says(meshes, fn):
    """Each contact: the upper solid has a downward face *gap* above an
    upward face of the lower one, overlapping by the truth's area."""
    m = meshes[fn]
    for c in TRUTH["assemblies"][fn]["contacts"]:
        up, low, gap = m[c["upper"]], m[c["lower"]], c["gap_mm"]
        best = 0.0
        for z in np.unique(np.round(up[:, :, 2], 4)):
            a = _flat_at(up, z)
            if a.is_empty:
                continue
            b = _flat_at(low, z - gap)
            if not b.is_empty:
                best = max(best, a.intersection(b).area)
        assert best == pytest.approx(c["area_mm2"], rel=1e-4), (fn, c)
