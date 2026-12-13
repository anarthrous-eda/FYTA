"""Sandbox boards (fyta.importers.sandbox): a board made in FYTA from a size
and a stackup, its .fyta being the design. The stackups offered, the design
file and how the rest of FYTA tells it from a Gerber design or a project
file, the board record, a solve, the command line and the Checklist."""
from __future__ import annotations

import json
import zipfile

import pytest

from fyta.board import load_board
from fyta.copper import load_or_build_copper
from fyta.importers import sandbox as sb
from fyta.importers.altium.extract import STACK_PLY_COPPER
from fyta.importers.design_source import (
    SANDBOX,
    design_source_files,
    is_design_path,
    is_gerber_design_path,
    is_sandbox_design_path,
    kind_of_path,
)
from fyta.project_file import ProjectFile, is_project_design, is_setup_file, save_copy


@pytest.fixture
def board_path(tmp_path):
    return sb.create_sandbox_design(tmp_path / "pre", preset="4-layer", width_mm=80,
                                    height_mm=60)


# --- the stackups -----------------------------------------------------------------

def test_presets_are_standard_1_6_mm_boards():
    presets = sb.presets()
    assert list(presets) == ["2-layer", "4-layer", "6-layer", "8-layer"]
    for name, p in presets.items():
        assert len(p.layers) == int(name[0])
        assert p.thickness_mm == pytest.approx(1.6, abs=1e-9), name
        board = sb.board_from_preset(name)
        assert board.problems() == [], name
        assert p.layers[0].name == "Top" and p.layers[-1].name == "Bottom"
        # Planes solid; every board but the 2-layer has bare outer layers.
        assert any(L.solid for L in p.layers)
        assert sb.matching_preset(board) == name


def test_a_changed_stackup_no_longer_matches_its_preset():
    b = sb.board_from_preset("4-layer")
    b.layers[0].fill = sb.FILL_SOLID
    assert sb.matching_preset(b) is None
    b = sb.board_from_preset("4-layer", width_mm=33, height_mm=44)
    assert sb.matching_preset(b) == "4-layer"      # the size is not the stackup


def test_problems_name_what_stops_a_board():
    b = sb.board_from_preset("2-layer", width_mm=0.5)
    assert any("width" in p for p in b.problems())
    b = sb.board_from_preset("4-layer")
    b.layers[1].name = "Top"
    assert any("differ" in p for p in b.problems())
    b = sb.board_from_preset("4-layer")
    b.layers[1].gap_below_mm = 0.0
    assert any("dielectric" in p for p in b.problems())
    b = sb.SandboxBoard(layers=[sb.SandboxLayer("Top")])
    assert any("copper layers" in p for p in b.problems())
    with pytest.raises(ValueError):
        sb.save_sandbox_design("never.fyta", sb.board_from_preset("2-layer", height_mm=5000))


# --- the design file --------------------------------------------------------------

def test_the_file_is_a_sandbox_design_and_round_trips(board_path):
    assert board_path.suffix == ".fyta"
    assert kind_of_path(board_path) == SANDBOX
    assert is_sandbox_design_path(board_path) and is_design_path(board_path)
    assert not is_gerber_design_path(board_path)
    assert not is_setup_file(board_path)          # it is its own design
    assert is_project_design(board_path)
    assert design_source_files(board_path) == []  # no files but itself (never watched)
    back = sb.read_sandbox(board_path)
    assert back.to_dict() == sb.board_from_preset("4-layer", 80, 60).to_dict()
    doc = json.loads(board_path.read_text(encoding="utf-8"))
    assert doc["source_kind"] == "sandbox" and doc["sandbox"]["preset"] == "4-layer"


def test_saving_again_keeps_the_setup_and_folds_the_stackup_changes(board_path):
    pf = ProjectFile.load(board_path)
    pf.parts = {"U1": {"power_w": 1.5}}
    pf.placed_parts = [{"designator": "U1", "x_mm": 40, "y_mm": 30}]
    pf.stackup_overrides = {"Dielectric 2": {"thickness_mm": 0.9}, "Elsewhere": {"thickness_mm": 1}}
    pf.save(board_path)
    board = sb.read_sandbox(board_path).with_overrides(pf.stackup_overrides)
    assert board.layers[1].gap_below_mm == pytest.approx(0.9)
    sb.save_sandbox_design(board_path, board)
    pf = ProjectFile.load(board_path)
    assert pf.parts == {"U1": {"power_w": 1.5}} and len(pf.placed_parts) == 1
    assert pf.stackup_overrides == {"Elsewhere": {"thickness_mm": 1}}
    assert sb.read_sandbox(board_path).layers[1].gap_below_mm == pytest.approx(0.9)


def test_a_new_board_in_place_of_an_old_one_starts_empty(board_path):
    pf = ProjectFile.load(board_path)
    pf.placed_parts = [{"designator": "U1", "x_mm": 40, "y_mm": 30}]
    pf.save(board_path)
    sb.create_sandbox_design(board_path, preset="2-layer")
    pf = ProjectFile.load(board_path)
    assert pf.placed_parts == [] and pf.sandbox["preset"] == "2-layer"


def test_another_designs_file_is_not_written_over(tmp_path):
    from fyta.importers.gerber.design import save_gerber_design
    other = tmp_path / "board.fyta"
    ProjectFile(design_path=str(tmp_path / "board.kicad_pcb"), source_kind="kicad").save(other)
    with pytest.raises(ValueError, match="another design"):
        sb.save_sandbox_design(other, sb.board_from_preset())
    made = sb.create_sandbox_design(tmp_path / "mine")
    with pytest.raises(ValueError):
        save_gerber_design(made, {"files": []})
    with pytest.raises(ValueError, match="sandbox board of its own"):
        save_copy(ProjectFile(source_kind="kicad"), tmp_path / "x.kicad_pcb", made)


def test_save_a_copy_is_a_board_of_its_own(board_path, tmp_path):
    pf = ProjectFile.load(board_path)
    out = save_copy(pf, board_path, tmp_path / "copy.fyta")
    assert kind_of_path(out) == SANDBOX
    assert ProjectFile.load(out).design_path == str(out.resolve())


def test_a_package_holds_the_board_file_only(board_path, tmp_path):
    from fyta.package import plan_package, write_package
    pf = ProjectFile.load(board_path)
    plan = plan_package(pf, board_path)
    assert plan.files == [] and plan.project_arcname == board_path.name
    z = write_package(plan, pf, tmp_path / "p.zip")
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        assert any(n.endswith(board_path.name) for n in names)
        doc = json.loads(zf.read(next(n for n in names if n.endswith(".fyta"))))
    assert doc["source_kind"] == "sandbox" and doc["sandbox"]["width_mm"] == 80


# --- the board record -------------------------------------------------------------

def test_the_board_record(board_path):
    board = load_board(board_path, use_cache=False)
    assert board.kind == SANDBOX
    x = board.extract
    assert sorted((p.x, p.y) for p in x.board_outline) == [(0, 0), (0, 60), (80, 0), (80, 60)]
    st = board.stackup
    assert [c.name for c in st.copper] == ["Top", "Inner 1", "Inner 2", "Bottom"]
    assert [c.layer_id for c in st.copper] == [1, 2, 3, 32]
    copper = sum(p.thickness_mm for p in st.plies if p.kind == STACK_PLY_COPPER)
    assert copper + sum(c.below.thickness_mm for c in st.copper if c.below) == \
        pytest.approx(1.6)
    assert st.total_thickness_mm == pytest.approx(1.64)    # the soldermask on both faces
    assert not any("assumed" in n for n in st.notes)
    # A rectangle of copper on each solid layer, on its net.
    assert {(r.layer_id, x.nets[r.net_index].name) for r in x.regions} == \
        {(2, "GND"), (3, "PWR")}
    assert board.components == ()
    assert any("bare" in n for n in x.load_notes)


def test_the_copper_cache_follows_the_board_not_every_save(board_path, tmp_path):
    from fyta.board import project_cache_dir
    cache = project_cache_dir(board_path)
    board = load_board(board_path)
    stamp = cache / sb.INPUTS_STAMP_NAME
    assert board.extract.pcbdoc_path == stamp
    first = stamp.stat().st_mtime_ns
    pf = ProjectFile.load(board_path)
    pf.parts = {"U1": {"power_w": 1.0}}
    pf.save(board_path)
    load_board(board_path)
    assert stamp.stat().st_mtime_ns == first          # the setup changed, the board did not
    b = sb.read_sandbox(board_path)
    b.width_mm = 90
    sb.save_sandbox_design(board_path, b)
    board = load_board(board_path)
    assert json.loads(stamp.read_text(encoding="utf-8"))["board"]["width_mm"] == 90
    copper = load_or_build_copper(board, cache)
    assert copper.bounds == (0.0, 0.0, 90.0, 60.0)
    # A placed part moved moves the copper it stands on: the stamp follows.
    before = stamp.read_text(encoding="utf-8")
    pf = ProjectFile.load(board_path)
    pf.placed_parts = [{"designator": "U1", "x_mm": 40, "y_mm": 30}]
    pf.save(board_path)
    load_board(board_path)
    assert stamp.read_text(encoding="utf-8") != before


def _hottest(path, preset: str, change=None, name: str = "") -> float:
    """The hottest point of a 1 W, 8 x 8 mm part in the middle of a 60 x 50
    mm board with stackup *preset*, *change* (board -> None) made first."""
    from fyta.analysis import run_analysis
    from fyta.placed import placed_parts, with_placed_parts
    from fyta.settings import ThermalSettings
    out = sb.create_sandbox_design(path / (name or preset), preset=preset, width_mm=60,
                                   height_mm=50)
    if change is not None:
        b = sb.read_sandbox(out)
        change(b)
        sb.save_sandbox_design(out, b)
    pf = ProjectFile.load(out)
    pf.placed_parts = [{"designator": "U1", "x_mm": 30, "y_mm": 25, "w_mm": 8, "h_mm": 8}]
    pf.parts = {"U1": {"power_w": 1.0}}
    pf.save(out)
    board = load_board(out, use_cache=False)
    copper = load_or_build_copper(board, None)
    board = with_placed_parts(board, placed_parts(pf.placed_parts))
    settings = ThermalSettings(mesh_quality="draft")
    a = run_analysis(board, copper.shapes, pf, settings=settings)
    assert [r.designator for r in a.part_rows] == ["U1"]
    return a.result.t_max_c


def test_more_planes_run_cooler(tmp_path):
    t2, t4, t8 = (_hottest(tmp_path, p) for p in ("2-layer", "4-layer", "8-layer"))
    assert 25.0 < t8 < t4 < t2


def _top(fill: str, coverage: float = 0.3):
    def change(b):
        b.layers[0].fill = fill
        b.layers[0].coverage = coverage
    return change


def test_copper_under_the_parts_and_partial_layers_cool_them(tmp_path):
    def no_part_copper(b):
        b.part_copper_mm = None
    with_pads = _hottest(tmp_path, "4-layer", name="pads")
    without = _hottest(tmp_path, "4-layer", no_part_copper, "nopads")
    partial = _hottest(tmp_path, "4-layer", _top(sb.FILL_PARTIAL, 0.3), "partial")
    solid = _hottest(tmp_path, "4-layer", _top(sb.FILL_SOLID), "solid")
    assert solid < partial < with_pads < without
    # More coverage, cooler.
    assert _hottest(tmp_path, "4-layer", _top(sb.FILL_PARTIAL, 0.6), "p60") < partial


# --- copper, pours, holes and outlines -----------------------------------------------

def test_the_copper_a_placed_part_stands_on(board_path):
    pf = ProjectFile.load(board_path)
    pf.placed_parts = [{"designator": "U1", "x_mm": 40, "y_mm": 30, "w_mm": 10, "h_mm": 6},
                       {"designator": "U2", "x_mm": 20, "y_mm": 20, "w_mm": 4, "h_mm": 4,
                        "side": "BOTTOM"},
                       {"designator": "U3", "x_mm": 1, "y_mm": 1, "w_mm": 4, "h_mm": 4}]
    pf.save(board_path)
    x = load_board(board_path, use_cache=False).extract
    pads = {x.nets[r.net_index].name: r for r in x.regions
            if x.nets[r.net_index].name.endswith(sb.PART_COPPER_SUFFIX)}
    assert set(pads) == {"U1_PAD", "U2_PAD", "U3_PAD"}
    xs = [p.x for p in pads["U1_PAD"].outline]
    ys = [p.y for p in pads["U1_PAD"].outline]
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((34, 46, 26, 34))
    assert pads["U1_PAD"].layer_id == 1 and pads["U2_PAD"].layer_id == 32
    # Clipped to the board where a part stands at its edge.
    assert min(p.x for p in pads["U3_PAD"].outline) == pytest.approx(0.0)
    b = sb.read_sandbox(board_path)
    b.part_copper_mm = None
    sb.save_sandbox_design(board_path, b)
    x = load_board(board_path, use_cache=False).extract
    assert not any(x.nets[r.net_index].name.endswith("_PAD") for r in x.regions)


def test_partial_layers_conduct_at_their_coverage(board_path):
    from fyta.settings import ThermalSettings
    from fyta.thermal.build import BuildInfo, _stack
    b = sb.read_sandbox(board_path)
    b.layers[0].fill = sb.FILL_PARTIAL
    b.layers[0].coverage = 0.25
    sb.save_sandbox_design(board_path, b)
    board = load_board(board_path, use_cache=False)
    assert board.extract.copper_coverage == ((1, 0.25),)
    assert any(r.layer_id == 1 for r in board.extract.regions)
    st = _stack(board, ThermalSettings(), {}, BuildInfo())
    assert st.layers[0].k_copper == pytest.approx(0.25 * st.layers[1].k_copper)
    assert sb.SandboxBoard.from_dict(b.to_dict()).layers[0].coverage == 0.25
    from fyta.checklist import find_gaps
    gap = next(g for g in find_gaps(board, ProjectFile.load(board_path))
               if g.id == "sandbox-copper-idealised")
    assert gap.items == ("Top 25%", "Bottom bare")
    b.layers[0].coverage = 1.5
    assert any("coverage" in p for p in b.problems())


def test_pours(board_path):
    b = sb.read_sandbox(board_path)
    b.pours = [sb.SandboxPour("Top", 70, 50, 20, 20, "VIN")]      # runs off the edge
    sb.save_sandbox_design(board_path, b)
    x = load_board(board_path, use_cache=False).extract
    (r,) = [r for r in x.regions if x.nets[r.net_index].name == "VIN"]
    assert r.layer_id == 1
    assert max(p.x for p in r.outline) == pytest.approx(80) and \
        max(p.y for p in r.outline) == pytest.approx(60)
    b.pours = [sb.SandboxPour("Nowhere", 1, 1, 5, 5)]
    assert any("not got" in p for p in b.problems())
    b.pours = [sb.SandboxPour("Top", 200, 200, 5, 5)]
    assert any("off the board" in p for p in b.problems())
    assert b.with_pour(sb.SandboxPour("Top", 1, 1, 2, 2)).pours[-1].x_mm == 1


def test_holes_and_outlines(board_path):
    from fyta.thermal.build import board_outline
    b = sb.read_sandbox(board_path)
    b.holes = [sb.SandboxHole(5, 5, 3.2), sb.SandboxHole(75, 55, 3.2)]
    b.outline = sb.OUTLINE_ROUNDED
    b.corner_mm = 4.0
    sb.save_sandbox_design(board_path, b)
    board = load_board(board_path, use_cache=False)
    area = board_outline(board).area
    corners = 4 * (4.0 ** 2) * (1 - 3.14159265 / 4)
    holes = 2 * 3.14159265 * 1.6 ** 2
    assert area == pytest.approx(80 * 60 - corners - holes, rel=2e-3)
    # The solid planes have the holes in them too.
    (gnd,) = [r for r in board.extract.regions if r.layer_id == 2]
    assert len(gnd.holes) == 2
    b.holes = [sb.SandboxHole(1, 1, 3.2)]
    assert any("not wholly inside" in p for p in b.problems())
    b.holes = []
    b.corner_mm = 40
    assert any("corner radius" in p for p in b.problems())
    # A polygon: its size is its extent.
    b.outline = sb.OUTLINE_POLYGON
    b.points = [(0, 0), (100, 0), (100, 50), (40, 80), (0, 80)]
    assert b.size() == (100, 80) and b.problems() == []
    d = b.to_dict()
    assert d["width_mm"] == 100 and sb.SandboxBoard.from_dict(d).points == b.points
    b.points = [(0, 0), (10, 10), (10, 0), (0, 10)]                 # crosses itself
    assert any("crosses" in p for p in b.problems())
    assert sb.parse_points("0, 0\n10;0\n 10 10 \n") == [(0, 0), (10, 0), (10, 10)]
    with pytest.raises(ValueError, match="Line 2"):
        sb.parse_points("0, 0\nten, 0")
    assert sb.parts_off_board(sb.SandboxBoard(holes=[sb.SandboxHole(50, 40, 10)],
                                              layers=b.layers),
                              [{"designator": "U9", "x_mm": 50, "y_mm": 40}]) == ["U9"]


# --- the Checklist ----------------------------------------------------------------

def test_the_checklist_asks_for_parts_and_says_the_copper_is_idealised(board_path):
    from fyta.checklist import find_gaps
    from fyta.placed import placed_parts, with_placed_parts
    board = load_board(board_path, use_cache=False)
    pf = ProjectFile.load(board_path)
    ids = {g.id: g for g in find_gaps(board, pf)}
    assert "no-parts" in ids and "no-power" not in ids
    assert ids["no-parts"].tab == "Board"
    assert ids["sandbox-copper-idealised"].items == ("Top bare", "Bottom bare")
    pf.placed_parts = [{"designator": "U1", "x_mm": 40, "y_mm": 30}]
    board = with_placed_parts(board, placed_parts(pf.placed_parts))
    ids = {g.id: g for g in find_gaps(board, pf)}
    assert "no-parts" not in ids and "FYTA_POWER" not in ids["no-power"].detail


def test_parts_off_a_smaller_board():
    b = sb.board_from_preset(width_mm=50, height_mm=40)
    placed = [{"designator": "U1", "x_mm": 10, "y_mm": 10},
              {"designator": "U2", "x_mm": 70, "y_mm": 10}]
    assert sb.parts_off_board(b, placed) == ["U2"]


# --- the command line -------------------------------------------------------------

def test_new_sandbox_on_the_command_line(tmp_path, capsys):
    from fyta.cli import main
    assert main(["new-sandbox", "--list-presets"]) == 0
    assert "8-layer" in capsys.readouterr().out
    out = tmp_path / "cli.fyta"
    assert main(["new-sandbox", "-o", str(out), "--size", "4inx3in", "--preset", "2-layer"]) == 0
    b = sb.read_sandbox(out)
    assert (b.width_mm, b.height_mm) == pytest.approx((101.6, 76.2))
    assert main(["new-sandbox", "-o", str(tmp_path / "i.fyta"), "--size", "4x3",
                 "--units", "imperial"]) == 0
    assert sb.read_sandbox(tmp_path / "i.fyta").width_mm == pytest.approx(101.6)
    assert main(["new-sandbox", "-o", str(tmp_path / "x.fyta"), "--size", "100"]) == 2
    assert main(["new-sandbox", "-o", str(tmp_path / "x.fyta"), "--preset", "3-layer"]) == 2
    assert main(["new-sandbox"]) == 2
    assert main(["summary", str(out)]) == 0
    assert "Kind: sandbox" in capsys.readouterr().out
