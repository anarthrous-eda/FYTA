"""A part's entered body size, and a body's convection in its board face's
boundary layer (docs/eveloy-board-check.md)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fyta.parts import PartSetup, resolve_part
from fyta.thermal.convection import FACE_UP, FACE_VERTICAL, forced_h_local, natural_h
from fyta.thermal.fem import H_FORCED, H_NATURAL, Face, PartBody, ThermalModel


def test_body_size_is_kept_and_wins_over_the_package():
    s = PartSetup.from_dict({"body_size_mm": [28, 28], "package": "SOIC-8"})
    assert s.body_size_mm == [28.0, 28.0]
    assert PartSetup.from_dict(s.to_dict()).body_size_mm == [28.0, 28.0]
    assert PartSetup.from_dict({"body_size_mm": [28, -1]}).body_size_mm == []   # refused
    r = resolve_part("U1", "SOIC-8", "Top", True, {}, s)
    assert r.body_mm == (28.0, 28.0)
    plain = resolve_part("U1", "SOIC-8", "Top", True, {}, PartSetup(package="SOIC-8"))
    assert plain.body_mm is not None and plain.body_mm != (28.0, 28.0)   # the package's


def test_an_entered_size_shapes_the_body_not_the_pads():
    from fyta.copper import build_copper  # noqa: F401 - the board's copper for its pads
    from fyta.thermal.build import part_shapes
    from studies.eveloy_semi import case as c
    b = c.board()
    _pads, by_pads, _ep = part_shapes(b, 0, 1, None)
    _pads, sized, _ep = part_shapes(b, 0, 1, (28.0, 28.0))
    assert by_pads.area == pytest.approx(32.2 ** 2, rel=0.01)       # the lands' outline
    assert sized.area == pytest.approx(28.0 ** 2)
    assert sized.centroid.distance(by_pads.centroid) < 1e-6


def _air(face: Face, body: PartBody, t_body: float = 70.0) -> tuple[float, float]:
    model = SimpleNamespace(top=face, bottom=face)
    return ThermalModel._body_air(model, body, t_body, 20.0)        # type: ignore[arg-type]


def test_in_natural_air_a_body_takes_its_faces_coefficient():
    """A 28 mm body 3.4 mm tall on a vertical board 116 mm tall: its top and
    sides at the board face's coefficient (Churchill-Chu over 116 mm), not
    at a 3.4 mm plate's (several times higher)."""
    face = Face(kind=FACE_VERTICAL, h_mode=H_NATURAL, length_m=0.116, radiation=False)
    body = PartBody("U1", 0, top_area_mm2=784.0, side_area_mm2=4 * 28 * 3.4, height_mm=3.4)
    conv, _rad = _air(face, body)
    h_face = natural_h(FACE_VERTICAL, 70.0, 20.0, 0.116).h
    assert conv == pytest.approx(h_face * (784.0 + 4 * 28 * 3.4) * 1e-6)
    h_strip = natural_h(FACE_VERTICAL, 70.0, 20.0, 0.0034).h
    assert h_strip > 1.8 * h_face                         # what the sides had before
    flat = Face(kind=FACE_UP, h_mode=H_NATURAL, length_m=0.02, radiation=False)
    conv_up, _ = _air(flat, body)
    assert conv_up == pytest.approx(natural_h(FACE_UP, 70.0, 20.0, 0.02).h
                                    * (784.0 + 4 * 28 * 3.4) * 1e-6)


def test_in_forced_air_a_body_takes_the_boards_layer_where_it_stands():
    """The board's local flat-plate coefficient averaged over the body's run
    from the leading edge: lower for a body farther back."""
    face = Face(kind=FACE_VERTICAL, h_mode=H_FORCED, air_speed=2.0, length_m=0.078,
                radiation=False)
    near = PartBody("U1", 0, top_area_mm2=784.0, side_area_mm2=0.0, height_mm=0.0,
                    flow_s_mm=(11.0, 39.0))
    far = PartBody("U2", 0, top_area_mm2=784.0, side_area_mm2=0.0, height_mm=0.0,
                   flow_s_mm=(50.0, 78.0))
    xs = np.linspace(11.0, 39.0, 17)
    want = float(np.mean(forced_h_local(2.0, xs, 70.0, 20.0))) * 784e-6
    assert _air(face, near)[0] == pytest.approx(want)
    assert _air(face, far)[0] < _air(face, near)[0]
    # with no run known, as before: the body's own length
    alone = PartBody("U3", 0, top_area_mm2=784.0, side_area_mm2=0.0, height_mm=0.0)
    assert _air(face, alone)[0] > _air(face, near)[0]


def test_the_checklist_asks_for_a_finer_air_grid_in_moving_air():
    from fyta.checklist import _air_grid_gaps, air_cell_for_flow
    from fyta.settings import ThermalSettings
    assert air_cell_for_flow(4.0, 28.0) == 0.5          # Eveloy's board at 4 m/s
    assert air_cell_for_flow(2.0, 28.0) == 0.75
    assert air_cell_for_flow(1.0, 28.0) == 1.0
    part = SimpleNamespace(body_mm=(28.0, 28.0))
    st = ThermalSettings.from_dict({"air_model": "solved", "h_mode": "forced",
                                    "air_speed_m_s": 4.0, "air_fine_mm": 2.0})
    (gap,) = _air_grid_gaps(st, [part])                  # type: ignore[list-item]
    assert gap.id == "air-grid-coarse" and "0.5 mm" in gap.action
    fine = ThermalSettings.from_dict({"air_model": "solved", "h_mode": "forced",
                                      "air_speed_m_s": 4.0, "air_fine_mm": 0.5})
    assert _air_grid_gaps(fine, [part]) == []            # type: ignore[list-item]
    still = ThermalSettings.from_dict({"air_model": "solved", "air_fine_mm": 2.0})
    assert _air_grid_gaps(still, [part]) == []           # type: ignore[list-item]
