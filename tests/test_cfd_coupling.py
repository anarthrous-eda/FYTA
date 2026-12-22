"""Solved air coupled to the board model (fyta.cfd.coupling), on the chassis
fixture board with a coarse air grid so the test stays short."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fyta.cfd import mesh
from fyta.cfd.coupling import forced_faces, inlet_speed
from fyta.cfd.region import AirRegion
from fyta.settings import ThermalSettings

DATA = Path(__file__).resolve().parent / "data" / "chassis"


def test_forced_faces_follow_the_flow():
    open_air = AirRegion((5,) * 6, ("opening",) * 6)
    still = ThermalSettings()
    assert forced_faces(open_air, still) == (None, None)
    for angle, inlet in ((0, "left"), (180, "right"), (90, "front"), (270, "back"),
                         (30, "left"), (100, "front")):
        s = ThermalSettings(h_mode="forced", flow_angle_deg=angle)
        got = forced_faces(open_air, s)
        assert got[0] == inlet
    # a side marked air in wins
    marked = open_air.with_face("above", "inlet")
    assert forced_faces(marked, still) == ("above", "below")


def test_inlet_speed_from_a_volume():
    g = mesh.Grid3D(np.array([0.0, 100.0]), np.array([0.0, 50.0]), np.array([0.0, 20.0]),
                    np.zeros((1, 1, 1), np.int32), [])
    s = ThermalSettings(h_mode="forced", air_input="volume", air_volume_m3_h=3.6)
    # 3.6 m^3/h = 1e-3 m^3/s through 50 x 20 mm = 1e-3 m^2: 1 m/s
    assert inlet_speed(g, "left", s) == pytest.approx(1.0)
    assert inlet_speed(g, "left", ThermalSettings(air_speed_m_s=2.5)) == 2.5


@pytest.fixture(scope="module")
def runs():
    from fyta.analysis import run_analysis
    from fyta.board import load_board
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    board = load_board(DATA / "carrier_board.kicad_pcb", use_cache=False)
    shapes = build_copper(board).shapes
    pf = ProjectFile.load(DATA / "carrier_board.fyta")
    # U1 with a plate-fin heatsink, so the air flows between its fins.
    from fyta.heatsinks import KIND_PLATE, Heatsink
    pf.parts["U1"] = {**pf.parts.get("U1", {}), "heatsink": Heatsink(
        kind=KIND_PLATE, length_mm=20, width_mm=20, height_mm=12, base_mm=2, fin_count=6,
        fin_thickness_mm=1.2).to_dict()}
    out = {}
    for model in ("correlations", "solved"):
        st = ThermalSettings.from_dict({"mesh_max_area_mm2": 60.0, "air_model": model,
                                        "air_fine_mm": 5.0, "air_max_mm": 15.0,
                                        "air_max_iterations": 400})
        declared, said = [], []
        out[model] = run_analysis(board, shapes, pf, settings=st, stages=declared.append,
                                  progress=said.append, detail=lambda _t: None)
        out[model].stages_seen = (declared, said)       # (for the stage test)
    return out


def test_each_model_runs_the_stages_it_declares(runs):
    """The progress bar's count: as many stages announced as declared, with
    solved air's own stage in place of the convection one."""
    for model, a in runs.items():
        declared, said = a.stages_seen
        assert declared and len(said) == declared[0], (model, said)
        air = any("air round the board" in t for t in said)
        assert air == (model == "solved")


def test_solved_air_runs_and_balances(runs):
    a = runs["solved"]
    assert a.air is not None and a.air.grid.n_air > 0
    assert abs(a.result.balance_error_w) < 1e-6
    # the air between the room and the board: within 2 K below the room on
    # this coarse grid, where the plume never quite settles and the bounded
    # scheme's lagged correction leaves a little undershoot
    t_air = a.air.result.T[a.air.grid.owner < 0]
    assert t_air.min() > a.settings.ambient_c - 2.0
    hottest = max([float(a.result.t_nodes.max()), *a.result.bodies_c.values(),
                   *(r.t_c for r in a.result.sinks.values())])
    assert t_air.max() < hottest + 0.5             # no hotter than the hottest solid
    # the views get the local air and a coefficient to the room
    assert set(a.result.air_c) == {"top", "bottom"}
    assert 0 < a.result.face_h["top"].h < 50
    assert "Solved air" in " ".join(a.info.notes)


def test_every_exchange_is_recorded(runs):
    """A study can try a stopping test on the readings of a finished run."""
    from fyta.cfd.coupling import readings
    air, result = runs["solved"].air, runs["solved"].result
    assert len(air.trace) == len(air.history_k) > 1
    seconds, iterations, _converged, values = zip(*air.trace, strict=True)
    assert all(len(v) == len(air.reading_names) for v in values)
    assert list(seconds) == sorted(seconds) and iterations[-1] == air.air_iterations
    assert air.reading_names[0] == "peak" and "U1 junction" in air.reading_names
    np.testing.assert_array_equal(values[-1], readings(result))
    assert values[-1][0] == result.t_nodes.max()


def test_solved_and_correlations_are_the_same_board(runs):
    """Not a check of either: the same powers, so the parts come out within
    a few tens of kelvin of each other on any grid."""
    tj = {m: {r.designator: r.t_junction_c for r in a.part_rows if r.t_junction_c}
          for m, a in runs.items()}
    for d, t in tj["correlations"].items():
        assert abs(tj["solved"][d] - t) < 0.5 * (t - 25.0)


def test_the_heatsink_conducts_in_the_air(runs):
    """A plate-fin sink (not a rated one) is conducting cells of the grid:
    the board model's sink node is its base, the field hottest at the base
    over the part and coolest at the fin tips."""
    from fyta.cfd.coupling import sink_field
    a = runs["solved"]
    names = [x.name for x in a.air.grid.solids]
    assert "sink:U1" in names
    k = names.index("sink:U1")
    assert (a.air.grid.owner == k).any()
    sink = next(s for s in a.model.sinks if s.designator == "U1")
    assert sink.solved_conducting and sink.solved_g is not None and sink.solved_g > 0
    sp = a.info.sink_places["U1"]
    tri = np.asarray(sp.triangles, float).reshape(-1, 3, 3)
    cen = tri.mean(axis=1)
    t = sink_field(a.air, "U1", cen)
    assert t is not None and np.isfinite(t).sum() > len(t) // 2
    z = cen[:, 2]
    base = np.isfinite(t) & (z < z.min() + 1.0)
    tips = np.isfinite(t) & (z > z.max() - 1.0)
    assert t[base].mean() > t[tips].mean()
    # the base's temperature is the board model's sink node's
    assert t[base].max() == pytest.approx(a.result.sinks["U1"].t_c, abs=3.0)


def _box_case(n: int, t_ref: float = 25.0):
    from fyta.cfd import fv3d
    from fyta.cfd.fv2d import Fluid
    f = np.linspace(0.0, 0.1, n + 1)
    sides = [fv3d.Side3D.uniform((n, n), fv3d.WALL) for _ in range(6)]
    return fv3d.Case3D(f.copy(), f.copy(), f.copy(), Fluid.air(t_ref), sides)


def _air_of(case, flow, fill):
    """An AirSolution whose fields are *fill*(x, y, z) at each one's own
    (staggered) positions."""
    from fyta.cfd import fv3d
    from fyta.cfd.coupling import AirSolution
    c = [0.5 * (f[1:] + f[:-1]) for f in (case.xf, case.yf, case.zf)]
    fc = (case.xf, case.yf, case.zf)

    def at(stag):
        ax = [fc[a] if a == stag else c[a] for a in range(3)]
        return fill(*np.meshgrid(*ax, indexing="ij"))
    res = fv3d.Result3D(case, at(0), at(1), at(2), at(None), at(None), 10, True, 0.0, [])
    return AirSolution(None, None, case, res, 1, flow=flow)


def test_the_last_runs_air_is_the_start():
    """Same grid: taken as it is (as rises over the room); another grid:
    interpolated on each field's own staggered positions (a linear field
    exactly); another kind of flow, or none kept: from rest."""
    from fyta.cfd.coupling import start_from
    flow = ((0.0, 0.0, -1.0), None, None, "laminar")

    def lin(x, y, z):
        return 30.0 + 100.0 * x + 20.0 * y - 50.0 * z
    prev = _air_of(_box_case(8), flow, lin)
    same = start_from(prev, _box_case(8, t_ref=35.0), flow, 35.0)
    assert same is not None
    assert np.array_equal(same.u, prev.result.u)
    assert np.allclose(same.T, prev.result.T + 10.0)          # the room 10 K warmer
    finer = _box_case(13)
    got = start_from(prev, finer, flow, 25.0)
    assert got is not None and got.u.shape == (14, 13, 13) and got.T.shape == (13, 13, 13)
    want = _air_of(finer, flow, lin).result
    # exact inside the old grid's centres; nearest-held beyond them
    c_old = 0.5 * (prev.case.xf[1:] + prev.case.xf[:-1])
    c_new = 0.5 * (finer.xf[1:] + finer.xf[:-1])
    inner = (c_new >= c_old[0]) & (c_new <= c_old[-1])
    sl = np.ix_(inner, inner, inner)
    assert np.allclose(got.T[sl], want.T[sl])
    assert np.allclose(got.u[:, inner][:, :, inner], want.u[:, inner][:, :, inner])
    assert start_from(prev, finer, ((0.0, -1.0, 0.0), None, None, "laminar"), 25.0) is None
    assert start_from(None, finer, flow, 25.0) is None


def test_a_rerun_starts_from_the_last_air(runs):
    """The same board again from the last run's air: its first exchange
    moves the board far less than a run from rest did."""
    from fyta.analysis import run_analysis
    from fyta.board import load_board
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    cold = runs["solved"]
    board = load_board(DATA / "carrier_board.kicad_pcb", use_cache=False)
    shapes = build_copper(board).shapes
    pf = ProjectFile.load(DATA / "carrier_board.fyta")
    from fyta.heatsinks import KIND_PLATE, Heatsink
    pf.parts["U1"] = {**pf.parts.get("U1", {}), "heatsink": Heatsink(
        kind=KIND_PLATE, length_mm=20, width_mm=20, height_mm=12, base_mm=2, fin_count=6,
        fin_thickness_mm=1.2).to_dict()}
    st = ThermalSettings.from_dict({"mesh_max_area_mm2": 60.0, "air_model": "solved",
                                    "air_fine_mm": 5.0, "air_max_mm": 15.0,
                                    "air_max_iterations": 100})
    lines: list[str] = []
    warm = run_analysis(board, shapes, pf, settings=st, air_start=cold.air,
                        detail=lines.append)
    assert any("last run's air" in s for s in lines)
    assert warm.air is not None and warm.air.flow == cold.air.flow
    assert warm.air.history_k[0] < 0.5 * cold.air.history_k[0]


def test_settled_by_the_means_not_each_exchange():
    """A board creeping up and wandering by a tenth of a kelvin each exchange
    settles once its 5-exchange means stop moving (0.5 % of the rise, at
    least 0.2 K); still climbing, or with too few exchanges, it has not."""
    from fyta.cfd.coupling import settled
    rng = np.random.default_rng(1)
    rise = 90.0 * (1.0 - np.exp(-np.arange(40) / 4.0))
    track = [np.array([25.0 + r + rng.normal(0, 0.1), 60.0 + 0.3 * r]) for r in rise]
    first = next(k for k in range(1, 41) if settled(track[:k], 25.0))
    assert 10 < first < 40
    assert abs(track[first - 1][0] - (25.0 + 90.0)) < 2.0
    assert not settled(track[:9], 25.0)
    climbing = [np.array([25.0 + 2.0 * k]) for k in range(20)]
    assert not settled(climbing, 25.0)


def test_the_air_velocity_at_points():
    """AirSolution.velocity_at: the cell centre's velocity (the mean of its
    faces'), NaN in solids and outside the region."""
    from types import SimpleNamespace

    from fyta.cfd.coupling import AirSolution
    xf = np.array([0.0, 1.0, 2.0])
    yf = np.array([0.0, 1.0])
    zf = np.array([0.0, 1.0])
    owner = np.array([[[-1]], [[0]]])
    g = SimpleNamespace(xf=xf, yf=yf, zf=zf, owner=owner)
    u = np.array([[[1.0]], [[3.0]], [[5.0]]])
    v = np.zeros((2, 2, 1))
    w = np.full((2, 1, 2), 0.5)
    air = SimpleNamespace(grid=g, result=SimpleNamespace(u=u, v=v, w=w), nested=None,
                          outer_result=None)
    vel = AirSolution.velocity_at(air, np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5],
                                                 [9.0, 0.5, 0.5]]))
    assert vel[0] == pytest.approx([2.0, 0.0, 0.5])
    assert np.isnan(vel[1]).all() and np.isnan(vel[2]).all()


def test_node_weights_match_scipys_interpolation():
    """NodeWeights (found once per run) gives what a fresh linear
    interpolation of the nodes gives, and the nearest node outside them."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    from fyta.cfd.coupling import NodeWeights
    rng = np.random.default_rng(3)
    xy = rng.uniform(0.0, 50.0, (300, 2))
    px, py = rng.uniform(-10.0, 60.0, (2, 500))
    nw = NodeWeights(xy, px, py)
    for _ in range(3):                                   # new values each exchange
        vals = rng.uniform(20.0, 90.0, 300)
        want = LinearNDInterpolator(xy, vals)(px, py)
        out = ~np.isfinite(want)
        want[out] = NearestNDInterpolator(xy, vals)(px[out], py[out])
        assert out.any() and nw(vals) == pytest.approx(want, abs=1e-9)
    assert len(NodeWeights(xy, np.zeros(0), np.zeros(0))(vals)) == 0
