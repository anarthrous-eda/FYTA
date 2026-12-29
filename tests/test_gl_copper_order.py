"""The copper: solid unless a transparency is set, in 2D and 3D, and in 3D
see-through alike from above and from below when one is."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from fyta.viewer.fypa_copies.gl_mesh_viewer import (  # noqa: E402
    CopperDraw,
    GLMeshViewer,
    _install_default_surface_format,
)

ALPHA = 0.65          # a layer given some transparency
TOP_RGB = (1.0, 0.0, 0.0)
BOTTOM_RGB = (0.0, 0.0, 1.0)


@pytest.fixture(scope="module")
def viewer():
    _install_default_surface_format()
    QApplication.instance() or QApplication([])
    gl = GLMeshViewer()
    gl.resize(320, 240)
    gl.show()
    x = np.array([0, 40, 40, 0], float)
    y = np.array([0, 0, 30, 30], float)
    gl.set_mesh(x, y, np.array([[0, 1, 2], [2, 3, 0]]))
    gl.set_mesh_draw_ranges(np.zeros(0, np.int64), np.zeros(0, np.int64))
    square = np.array([[0, 0], [40, 0], [40, 30], [40, 30], [0, 30], [0, 0]], float)
    gl.set_copper_geometry("top", square)
    gl.set_copper_geometry("bottom", square)
    # As the board view hands them over: the bottom of the stackup first.
    gl.set_copper_draws([
        CopperDraw(key="bottom", z=-1.0, under=False, passes=[((*BOTTOM_RGB, ALPHA), None, None)]),
        CopperDraw(key="top", z=0.0, under=False, passes=[((*TOP_RGB, ALPHA), None, None)]),
    ])
    gl.set_view_mode("3d")
    gl.set_projection("orthographic")
    return gl


def test_far_side_drawn_first(viewer):
    viewer._cam_pitch_deg = 60.0
    assert [d.key for d in viewer._far_first_3d(viewer._copper_draws)] == ["bottom", "top"]
    viewer._cam_pitch_deg = -60.0
    assert [d.key for d in viewer._far_first_3d(viewer._copper_draws)] == ["top", "bottom"]


def _centre(gl, pitch):
    gl.set_view_angles(0, pitch, animate=False)
    img = gl.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
    if img.isNull():
        pytest.skip("OpenGL unavailable on this Qt platform")
    px = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)
    return px[img.height() // 2, img.width() // 2, :3].astype(float)


def test_below_mirrors_above(viewer):
    """From below the top layer shows through the bottom one as much as the
    bottom one shows through the top from above (the layers swapped)."""
    above = _centre(viewer, 60)
    below = _centre(viewer, -60)
    assert above[0] > above[2]
    assert below[2] > below[0]
    assert abs(below[0] - above[2]) <= 3
    assert abs(below[2] - above[0]) <= 3


@pytest.mark.parametrize("three_d", [False, True])
@pytest.mark.parametrize("active", [0, 1, None])
def test_copper_solid_unless_faded(viewer, three_d, active):
    """A layer's copper is as opaque as its own transparency setting: solid
    when none is set, whichever layer is active."""
    from shapely import box

    from fyta.viewer.board_view import BoardView

    view = BoardView()
    try:
        view.layers = [(1, "Top"), (32, "Bottom")]
        view.active_layer = active
        view.outline = box(0, 0, 40, 30)
        view._copper_keys = {0, 1}
        view.three_d = three_d

        def alphas():
            view._push_copper_draws()
            return {d.key: d.passes[0][0][3] for d in view.viewer._copper_draws}

        assert alphas() == {0: 1.0, 1: 1.0}
        view.layer_alpha = [1.0, 0.5]
        assert alphas() == {0: 1.0, 1: 0.5}
    finally:
        view.deleteLater()
