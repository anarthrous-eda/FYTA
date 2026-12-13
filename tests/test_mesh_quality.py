"""The mesh's quality setting: Draft, Standard and Fine size the automatic
largest triangle and the triangles near the hot parts."""
from __future__ import annotations

import json

import pytest
import shapely

from fyta.settings import MESH_QUALITIES, MESH_QUALITY_LABELS, ThermalSettings
from fyta.thermal import build as B
from fyta.thermal import mesh as M

PACKAGE = "TO-263 (D2PAK)"


def test_the_names_agree():
    assert MESH_QUALITIES == M.MESH_QUALITIES == tuple(MESH_QUALITY_LABELS)
    assert set(M.QUALITY_AREA) == set(MESH_QUALITIES)
    assert M.quality_area("standard") == (1.0, 1.0)
    assert M.quality_area("no such") == (1.0, 1.0)
    for i in (0, 1):                            # Draft coarser, Fine finer, in both
        assert M.quality_area("draft")[i] > 1.0 > M.quality_area("fine")[i]


def test_setting_is_kept_and_an_unknown_one_is_standard():
    assert ThermalSettings().mesh_quality == "standard"
    for q in MESH_QUALITIES:
        s = ThermalSettings.from_dict({"mesh_quality": q})
        assert s.mesh_quality == q
        assert ThermalSettings.from_dict(s.to_dict()).mesh_quality == q
    assert ThermalSettings.from_dict({"mesh_quality": "coarse"}).mesh_quality == "standard"
    (line,) = [t for t in ThermalSettings(mesh_quality="draft").assumptions()
               if t.startswith("Mesh:")]
    assert "Draft" in line
    (line,) = [t for t in ThermalSettings().assumptions() if t.startswith("Mesh:")]
    assert "Draft" not in line and "Fine" not in line


def test_automatic_largest_triangle_follows_the_quality():
    outline = shapely.box(0, 0, 60, 40)
    copper = [shapely.box(5, 5, 55, 35)]
    plain = M.build_mesh(outline, copper, [1])
    for q in ("draft", "fine"):
        scale = M.quality_area(q)[0]
        m = M.build_mesh(outline, copper, [1], area_scale=scale)
        assert m.info["max_area_mm2"] == pytest.approx(scale * plain.info["max_area_mm2"])
        assert (len(m.tris) < len(plain.tris)) == (scale > 1)
    # A largest triangle that is given is used as it is.
    given = M.build_mesh(outline, copper, [1], max_area_mm2=2.0, area_scale=4.0)
    assert given.info["max_area_mm2"] == 2.0


def _board():
    from fyta.copper import build_copper
    from fyta.parts import resolve_parts
    from tests.jedec_board import jedec_board
    board = jedec_board(PACKAGE)
    parts = resolve_parts(board, {"U1": {"power_w": 2.0, "package": PACKAGE}})
    return board, build_copper(board).shapes, parts


def test_near_the_heat_follows_the_quality_and_the_mesh_is_not_reused():
    board, shapes, parts = _board()
    nodes = {}
    meshes = {}
    for q in MESH_QUALITIES:
        # The largest triangle given: only the zone near the heat differs.
        m, _ = B.build_model(board, shapes, parts,
                             ThermalSettings(mesh_max_area_mm2=4.0, mesh_quality=q))
        nodes[q] = len(m.mesh.xy)
        meshes[q] = m.mesh
    assert nodes["draft"] < nodes["standard"] < nodes["fine"]
    assert meshes["draft"] is not meshes["standard"] is not meshes["fine"]
    again, _ = B.build_model(board, shapes, parts,
                             ThermalSettings(mesh_max_area_mm2=4.0, mesh_quality="fine"))
    assert again.mesh is meshes["fine"]         # the same quality: the last run's mesh


def test_draft_and_fine_agree_with_standard():
    """What the setting is for: the same answer to a small share of the
    rise, sooner (Draft) or checked (Fine)."""
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    from tests.jedec_board import jedec_board
    small = "SOT-23-5"                  # the package the mesh matters most to
    board = jedec_board(small)
    shapes = build_copper(board).shapes
    rise = {}
    for q in MESH_QUALITIES:
        a = run_analysis(board, shapes, None,
                         settings=ThermalSettings(ambient_c=25.0, mesh_max_area_mm2=4.0,
                                                  mesh_quality=q),
                         part_setups={"U1": {"power_w": 0.2, "package": small}})
        (row,) = a.part_rows
        rise[q] = row.t_junction_c - 25.0
    assert rise["draft"] == pytest.approx(rise["standard"], rel=DRAFT_REL)
    assert rise["fine"] == pytest.approx(rise["standard"], rel=FINE_REL)


#: Draft's and Fine's junction rise against Standard's on the JEDEC board
#: (docs/validation.md, Mesh quality, has the measured figures: these leave
#: room).
DRAFT_REL = 0.01
FINE_REL = 0.005


def test_checklist_notes_a_draft_mesh():
    from fyta.checklist import LOW, find_gaps
    from fyta.project_file import ProjectFile
    board, _, _ = _board()
    pf = ProjectFile()
    pf.parts = {"U1": {"power_w": 2.0, "package": PACKAGE}}
    for q in MESH_QUALITIES:
        pf.thermal_settings = {"ambient_c": 25.0, "mesh_quality": q}
        found = [g for g in find_gaps(board, pf) if g.id == "mesh-draft"]
        assert bool(found) == (q == "draft")
        if found:
            assert found[0].priority == LOW and found[0].page == "mesh"


def test_cli_takes_the_quality(capsys):
    from fyta.cli import main
    from tests.conftest import KICAD_INTERNAL_TEST_DESIGN
    nodes = {}
    for q in ("draft", "standard"):
        code = main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--json", "--power", "U1=500mW",
                     "--mesh-area", "4", "--mesh-quality", q])
        assert code == 0
        doc = json.loads(capsys.readouterr().out)
        nodes[q] = doc["solver"]["nodes"]
    assert nodes["draft"] < nodes["standard"]
    with pytest.raises(SystemExit):
        main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--mesh-quality", "coarse"])
