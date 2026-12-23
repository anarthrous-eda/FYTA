"""The heatsink generator: design a sink by its size and fins, watch it in 3D
as you go, and export it as STEP.

Opened from the heatsink dialog's *Create…* (and its *Edit…* on a computed
sink, and the library's *Edit…* on one the user made). The properties sit on
the left: the size (Length along the part's X, Width along its Y, the overall
height and the base), the material and finish, and the fins -- plate fins,
round pins, elliptical pins or cross-cut fins, the fins (or an elliptical
pin's long axis) running along the Length or the Width, set by two of count,
thickness and gap (pins: by their counts, or by their size and the gap
between them). *Import Shape from STEP…* starts from a maker's model. On the
right a preview whose mouse works as the board's 3D view does (right-drag
moves, Shift + right-drag turns, the wheel and middle-drag zoom, a
double-click fits), and under it the gaps and pitch the entries make, the
surface in the air and the θSA FYTA will compute. *Create* fills
the dialog and, with *Keep in the heatsink library* ticked, files the sink in
the user's library under its manufacturer ("Custom" for the user's own, or
the maker of one found and modelled here: :func:`fyta.heatsinks.save_user`).
*Export STEP…* writes it as one solid, as the preview shows it
(:mod:`fyta.heatsink_shape`).

The dialog keeps a sink in its own frame (x along the fins) turned on the
part; the generator works in the part's frame, so fins along the Width are
the sink turned 90°. :func:`design_from` and :meth:`Design.heatsink` convert.
"""
from __future__ import annotations

import ctypes
import html
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta import heatsink_shape as hshape
from fyta import heatsinks as hsm
from fyta.heatsinks import Heatsink
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from fyta.viewer.offscreen_gl import OffscreenGLWidget
from fyta.viewer.plain_text import plain

#: The styles offered, as shown.
STYLES = (("Plate fins", hsm.KIND_PLATE), ("Round pins", hsm.KIND_PIN),
          ("Elliptical pins", hsm.KIND_ELLIPTIC), ("Cross-cut fins", hsm.KIND_CROSSCUT))
ALONG_LENGTH = "length"
ALONG_WIDTH = "width"
#: How plate (and cross-cut) fins are set: the two entries given, the third follows.
FINS_COUNT_THICK = "count, thickness"
FINS_THICK_GAP = "thickness, gap"
FINS_COUNT_GAP = "count, gap"
FIN_MODES = (("Count and thickness", FINS_COUNT_THICK), ("Thickness and gap", FINS_THICK_GAP),
             ("Count and gap", FINS_COUNT_GAP))
#: How pins are set: their counts, or their size and the gap between them.
PINS_COUNT = "counts"
PINS_GAP = "gap"
PIN_MODES = (("Counts", PINS_COUNT), ("Gap between pins", PINS_GAP))
#: The materials offered: the library's metals, less the board's own foil.
_NOT_FOR_SINKS = ("Copper (PCB foil)",)


# --- the design, without Qt ----------------------------------------------------------

@dataclass
class Design:
    """The generator's entries, in the part's frame (mm): ``length`` along
    the part's X, ``width`` along its Y. ``along`` is the way the fins (or an
    elliptical pin's long axis) run. Pins are counted along X and along Y.
    ``turn_deg`` is any further turn the sink had on the part (kept)."""
    # The defaults: a small sink, the size of a typical package's top or a
    # little more, with fins far enough apart to read in the preview.
    kind: str = hsm.KIND_PLATE
    length: float = 30.0
    width: float = 30.0
    height: float = 30.0
    base: float = 5.0
    along: str = ALONG_LENGTH
    fin_mode: str = FINS_COUNT_THICK
    fin_count: int = 5
    fin_thickness: float = 1.5
    fin_gap: float = 5.0
    pin_mode: str = PINS_COUNT
    pins_x: int = 5
    pins_y: int = 5
    pin_d: float = 3.0
    pin_long: float = 4.0
    pin_short: float = 2.0
    pin_gap: float = 3.0
    cuts: int = 2
    cut: float = 2.0
    material: str = hsm.DEFAULT_MATERIAL
    finish: str = hsm.DEFAULT_FINISH
    turn_deg: float = 0.0

    # --- what the entries make ---------------------------------------------------------

    @property
    def finned(self) -> bool:
        return self.kind in (hsm.KIND_PLATE, hsm.KIND_CROSSCUT)

    @property
    def across(self) -> float:
        """The side the fins are spread across."""
        return self.width if self.along == ALONG_LENGTH else self.length

    def fins(self) -> tuple[int, float, float]:
        """``(count, thickness, gap)`` as the fin mode makes them: the gap
        actually left (the entered one rounded to a whole number of fins)."""
        across = self.across
        if self.fin_mode == FINS_THICK_GAP:
            t, g = self.fin_thickness, max(self.fin_gap, 0.0)
            n = max(2, math.floor((across + g) / max(t + g, 1e-9) + 1e-9))
        elif self.fin_mode == FINS_COUNT_GAP:
            n, g = max(self.fin_count, 2), max(self.fin_gap, 0.0)
            t = (across - (n - 1) * g) / n
        else:
            n, t = max(self.fin_count, 2), self.fin_thickness
        gap = (across - n * t) / (n - 1)
        return n, t, gap

    def pin_size(self) -> tuple[float, float]:
        """A pin's extent along X and along Y."""
        if self.kind == hsm.KIND_PIN:
            return self.pin_d, self.pin_d
        return ((self.pin_long, self.pin_short) if self.along == ALONG_LENGTH
                else (self.pin_short, self.pin_long))

    def pins(self) -> tuple[int, int, float, float]:
        """``(along X, along Y, gap along X, gap along Y)``: the gaps between
        neighbouring pins (half a gap at the edges)."""
        ex, ey = self.pin_size()
        if self.pin_mode == PINS_GAP:
            g = max(self.pin_gap, 0.0)
            nx = max(1, math.floor(self.length / max(ex + g, 1e-9) + 1e-9))
            ny = max(1, math.floor(self.width / max(ey + g, 1e-9) + 1e-9))
        else:
            nx, ny = max(self.pins_x, 1), max(self.pins_y, 1)
        return nx, ny, self.length / nx - ex, self.width / ny - ey

    def heatsink(self, start: Heatsink | None = None) -> Heatsink:
        """The sink in its own frame (x along the fins), turned on the part,
        on *start*'s mounting, interface and air settings."""
        hs = replace(start) if start is not None else Heatsink()
        turned = self.along == ALONG_WIDTH
        hs.kind = self.kind
        hs.length_mm, hs.width_mm = ((self.width, self.length) if turned
                                     else (self.length, self.width))
        hs.height_mm, hs.base_mm = self.height, self.base
        hs.material, hs.finish = self.material, self.finish
        hs.rotation_deg = _wrap_deg(self.turn_deg + (90.0 if turned else 0.0))
        hs.theta_sa, hs.curve = None, []
        hs.step_model, hs.step_rotate, hs.step_offset = None, [], []
        if self.finned:
            n, t, _gap = self.fins()
            hs.fin_count, hs.fin_thickness_mm = n, round(t, 6)
            hs.cuts, hs.cut_mm = self.cuts, self.cut
        else:
            nx, ny, _gx, _gy = self.pins()
            hs.pins_x, hs.pins_y = (ny, nx) if turned else (nx, ny)
            if self.kind == hsm.KIND_PIN:
                hs.pin_diameter_mm = self.pin_d
            else:
                hs.pin_diameter_mm, hs.pin_minor_mm = self.pin_long, self.pin_short
        return hs

    def shape(self) -> hshape.SinkShape:
        """The solid as the part sees it (X along the Length)."""
        s = hshape.shape_of(self.heatsink())
        return s.turned() if self.along == ALONG_WIDTH else s


def _mm(v: float) -> str:
    """A size for the readout, to 3 figures."""
    return du.fmt(v, du.LENGTH_BIG, ".3g")


def _wrap_deg(a: float) -> float:
    a = math.fmod(a, 360.0)
    return a + 360.0 if a < 0 else a


def design_from(hs: Heatsink | None) -> Design:
    """The generator's entries for *hs* (a rated sink keeps its size and
    starts as plate fins). A sink turned a quarter turn on the part has its
    fins along the Width."""
    d = Design()
    if hs is None:
        return d
    rot = _wrap_deg(hs.rotation_deg)
    turned = abs(math.fmod(rot, 180.0) - 90.0) < 1e-6
    d.along = ALONG_WIDTH if turned else ALONG_LENGTH
    d.turn_deg = _wrap_deg(rot - (90.0 if turned else 0.0))
    d.length, d.width = (hs.width_mm, hs.length_mm) if turned else (hs.length_mm, hs.width_mm)
    d.height, d.base = hs.height_mm, hs.base_mm
    if hs.material in mt.conductors():
        d.material = hs.material
    if hs.finish in mt.emissivities():
        d.finish = hs.finish
    d.kind = hs.kind if hs.kind in hsm.COMPUTED_KINDS else hsm.KIND_PLATE
    if hs.fin_count >= 2:
        d.fin_count, d.fin_thickness = hs.fin_count, hs.fin_thickness_mm
        d.fin_gap = max(round(hsm.fin_gap_mm(hs), 3), 0.1)
    if hs.kind == hsm.KIND_CROSSCUT:
        d.cuts, d.cut = max(hs.cuts, 1), hs.cut_mm
    if hs.kind in (hsm.KIND_PIN, hsm.KIND_ELLIPTIC):
        d.pins_x, d.pins_y = (hs.pins_y, hs.pins_x) if turned else (hs.pins_x, hs.pins_y)
        if hs.kind == hsm.KIND_PIN:
            d.pin_d = hs.pin_diameter_mm
        else:
            d.pin_long, d.pin_short = hs.pin_diameter_mm, hs.pin_minor_mm
    return d


def default_name(d: Design) -> str:
    """A part number for a new sink: its style and size."""
    style = {k: label for label, k in STYLES}.get(d.kind, "Heatsink")
    return f"{style} {du.fmt_dims((d.length, d.width, d.height))}"


def surface_mm2(shape: hshape.SinkShape) -> float:
    """The surface in the air (all but the base's underside)."""
    return hshape.area_mm2(shape) - shape.length * shape.width


def colour_of(material: str, finish: str) -> tuple[float, float, float]:
    """The preview's colour for a material and finish (0 - 1)."""
    f = finish.casefold()
    if "black" in f:
        return (0.20, 0.21, 0.23)
    if f.startswith("copper") or ("copper" in material.casefold() and "anodis" not in f):
        return (0.80, 0.50, 0.33) if "oxid" not in f else (0.52, 0.32, 0.24)
    if "anodis" in f:
        return (0.62, 0.66, 0.72)
    return (0.76, 0.77, 0.79)


# --- the preview ---------------------------------------------------------------------

_VERTEX_SRC = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
uniform mat4 u_mvp;
uniform mat3 u_rot;
out vec3 v_n;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_n = u_rot * a_nrm;
}
"""

_FRAGMENT_SRC = """#version 330 core
in vec3 v_n;
uniform vec3 u_colour;
out vec4 frag;
void main() {
    vec3 n = normalize(v_n);
    if (!gl_FrontFacing) n = -n;
    vec3 key = normalize(vec3(-0.35, 0.55, 0.76));
    vec3 fill = normalize(vec3(0.6, -0.3, 0.5));
    float d = 0.30 + 0.60 * max(dot(n, key), 0.0) + 0.22 * max(dot(n, fill), 0.0);
    vec3 h = normalize(key + vec3(0.0, 0.0, 1.0));
    float s = 0.28 * pow(max(dot(n, h), 0.0), 48.0);
    frag = vec4(u_colour * d + vec3(s), 1.0);
}
"""

#: Preset views: (yaw, pitch) in degrees; yaw from +X, pitch up from the base.
VIEWS = {"Iso": (-55.0, 28.0), "Top": (-90.0, 89.9), "Front": (-90.0, 4.0),
         "Side": (0.0, 4.0)}
_FOV_DEG = 30.0
#: As the board's 3D view (GLMeshViewer): pixels of Shift + right-drag per
#: degree turned, and of middle-drag per doubling of the distance.
ROTATE_PX_PER_DEG = 4.0
MIDDLE_ZOOM_PX = 150.0
CONTROLS = ("Right-drag to move · Shift + right-drag to turn · wheel or middle-drag to "
            "zoom · double-click to fit")
#: The same, short, for the line above the preview.
CONTROLS_SHORT = "Shift + right-drag: turn · right-drag: move · wheel: zoom"
#: GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT.
_GL_CLEAR_BITS = 0x4000 | 0x0100


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(np.linalg.norm(f), 1e-12)
    s = np.cross(f, [0.0, 0.0, 1.0])
    if np.linalg.norm(s) < 1e-9:
        s = np.array([1.0, 0.0, 0.0])
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    t = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = t / max(aspect, 1e-6), t
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


class SinkView(OffscreenGLWidget):
    """A sink's triangles in 3D, turned with the mouse. Without OpenGL it
    shows a still sketch from above one corner instead."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 260)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(plain(CONTROLS))
        self._frame_dirty = True
        self._tris = np.zeros((0, 3), dtype=np.float32)
        self._version = 0
        self._uploaded = -1
        self._n = 0
        self._colour = (0.62, 0.66, 0.72)
        self.yaw, self.pitch = VIEWS["Iso"]
        self.target = np.zeros(3)
        self.distance = 100.0
        self._radius = 10.0
        #: A drag in progress: (button, press point, yaw, pitch, target,
        #: distance at the press, Shift held at the press).
        self._drag: tuple | None = None
        self._program = None
        self._vao = None
        self._vbo = None
        self._broken = False
        self._sketch: tuple[tuple, QImage] | None = None

    def sizeHint(self) -> QSize:
        return QSize(560, 460)

    # --- what is shown -------------------------------------------------------------

    def set_triangles(self, tris: np.ndarray, colour=None, fit: bool = False) -> None:
        """Show *tris* (``(3k, 3)`` corners); *fit* frames them."""
        first = not len(self._tris)
        self._tris = np.ascontiguousarray(tris, dtype=np.float32).reshape(-1, 3)
        self._version += 1
        if colour is not None:
            self._colour = tuple(float(c) for c in colour)
        if fit or first:
            self.fit()
        self._changed()

    def triangle_count(self) -> int:
        return len(self._tris) // 3

    def fit(self) -> None:
        if not len(self._tris):
            return
        lo, hi = self._tris.min(axis=0), self._tris.max(axis=0)
        self.target = 0.5 * (lo + hi).astype(np.float64)
        self._radius = max(0.5 * float(np.linalg.norm(hi - lo)), 1e-3)
        self.distance = self._radius / math.sin(math.radians(_FOV_DEG) / 2.0) * 1.08
        self._changed()

    def set_view(self, name: str) -> None:
        self.yaw, self.pitch = VIEWS[name]
        self.fit()

    def _changed(self) -> None:
        self._frame_dirty = True
        self.update()

    # --- the camera ----------------------------------------------------------------

    def _eye(self) -> np.ndarray:
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        d = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
        return self.target + self.distance * d

    def view_matrix(self) -> np.ndarray:
        return _look_at(self._eye(), self.target)

    def mvp(self) -> np.ndarray:
        r = self._radius
        near = max(self.distance - 3.0 * r, self.distance * 0.01)
        far = self.distance + 3.0 * r
        aspect = self.width() / max(self.height(), 1)
        return _perspective(_FOV_DEG, aspect, near, far) @ self.view_matrix()

    # The mouse works as on the board's 3D view (GLMeshViewer): right-drag
    # moves, Shift + right-drag turns, middle-drag and the wheel zoom.

    def mousePressEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        if ev.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._drag = (ev.button(), QPointF(ev.position()), self.yaw, self.pitch,
                          self.target.copy(), self.distance, shift)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        self._drag = None
        ev.accept()

    def mouseDoubleClickEvent(self, _ev) -> None:  # noqa: N802 (Qt override)
        self.fit()

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        if self._drag is None:
            return
        button, origin, yaw, pitch, target, distance, shift = self._drag
        d = ev.position() - origin
        if button == Qt.MouseButton.MiddleButton:
            # Drag up to zoom in, down to zoom out (doubling every
            # MIDDLE_ZOOM_PX), from the distance at the press.
            self.distance = distance
            self.zoom(2.0 ** (d.y() / MIDDLE_ZOOM_PX))
        elif shift:
            # The model follows the drag: right brings its right side round,
            # down tilts the view to look more from above.
            self.yaw, self.pitch = yaw, pitch
            self.orbit(-d.x() / ROTATE_PX_PER_DEG, d.y() / ROTATE_PX_PER_DEG)
        else:
            self.target = target.copy()
            self.pan(d.x(), d.y())

    def contextMenuEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        ev.accept()                  # right-drag moves the view; no menu

    def wheelEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        delta = ev.angleDelta().y()
        if delta:
            self.zoom((1.0 / 1.2) ** (delta / 120.0))
        ev.accept()

    def orbit(self, d_yaw: float, d_pitch: float) -> None:
        self.yaw = (self.yaw + d_yaw) % 360.0
        self.pitch = min(max(self.pitch + d_pitch, -89.9), 89.9)
        self._changed()

    def pan(self, dx_px: float, dy_px: float) -> None:
        v = self.view_matrix()
        per_px = 2.0 * self.distance * math.tan(math.radians(_FOV_DEG) / 2.0) / max(
            self.height(), 1)
        self.target = self.target - v[0, :3] * dx_px * per_px + v[1, :3] * dy_px * per_px
        self._changed()

    def zoom(self, factor: float) -> None:
        self.distance = min(max(self.distance * factor, self._radius * 0.2),
                            self._radius * 50.0)
        self._changed()

    # --- OpenGL --------------------------------------------------------------------

    def initializeGL(self) -> None:  # noqa: N802 (Qt naming)
        from PySide6.QtOpenGL import (
            QOpenGLBuffer,
            QOpenGLShader,
            QOpenGLShaderProgram,
            QOpenGLVertexArrayObject,
        )
        prog = QOpenGLShaderProgram(self)
        ok = (prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SRC)
              and prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment,
                                               _FRAGMENT_SRC)
              and prog.link())
        if not ok:
            self._broken = True
            return
        self._program = prog
        self._vao = QOpenGLVertexArrayObject(self)
        self._vao.create()
        self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._vbo.create()

    def _upload(self) -> None:
        from OpenGL import GL
        tri = self._tris.reshape(-1, 3, 3).astype(np.float64)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        normals = np.repeat(n, 3, axis=0)
        data = np.ascontiguousarray(
            np.hstack([self._tris.astype(np.float32), normals.astype(np.float32)]))
        assert self._vao is not None and self._vbo is not None
        self._vao.bind()
        self._vbo.bind()
        self._vbo.allocate(data.tobytes(), data.nbytes)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(12))
        self._vbo.release()
        self._vao.release()
        self._n = len(self._tris)
        self._uploaded = self._version

    def paintGL(self) -> None:  # noqa: N802 (Qt naming)
        from OpenGL import GL
        bg = self._background()
        GL.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        GL.glClear(_GL_CLEAR_BITS)
        self._frame_dirty = False
        if self._broken or self._program is None or not len(self._tris):
            return
        try:
            if self._uploaded != self._version:
                self._upload()
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDisable(GL.GL_CULL_FACE)
            prog = self._program
            prog.bind()
            GL.glUniformMatrix4fv(prog.uniformLocation("u_mvp"), 1, GL.GL_TRUE,
                                  self.mvp().astype(np.float32))
            GL.glUniformMatrix3fv(prog.uniformLocation("u_rot"), 1, GL.GL_TRUE,
                                  self.view_matrix()[:3, :3].astype(np.float32))
            GL.glUniform3f(prog.uniformLocation("u_colour"), *self._colour)
            assert self._vao is not None
            self._vao.bind()
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._n)
            self._vao.release()
            prog.release()
            GL.glDisable(GL.GL_DEPTH_TEST)
        except Exception:  # noqa: BLE001 - a driver without core GL: the sketch instead
            self._broken = True

    def _background(self) -> QColor:
        base = self.palette().base().color()
        return base.darker(108) if base.lightness() > 128 else base.lighter(130)

    @property
    def uses_gl(self) -> bool:
        return bool(self._gl_ok) and not self._broken

    def paintEvent(self, e) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.uses_gl:
            self._paint_sketch(p)
        else:
            self._paint_axes(p)
        p.end()

    def _paint_sketch(self, p: QPainter) -> None:
        """The still sketch (no OpenGL): drawn once per shape and size."""
        from fyta.viewer.heatsink_library import render
        p.fillRect(self.rect(), self._background())
        if not len(self._tris) or self.width() < 8 or self.height() < 8:
            return
        key = (self._version, self.width(), self.height())
        if self._sketch is None or self._sketch[0] != key:
            w, h = self.width(), self.height()
            rgb = tuple(int(255 * c) for c in self._colour)
            data = render(self._tris.reshape(-1, 3, 3), w, h, rgb)
            self._sketch = (key, QImage(data.data, w, h, 4 * w,
                                        QImage.Format.Format_RGBA8888).copy())
        p.drawImage(0, 0, self._sketch[1])

    def _paint_axes(self, p: QPainter) -> None:
        """X, Y and Z in the corner, turning with the view."""
        v = self.view_matrix()
        o = QPointF(34.0, self.height() - 34.0)
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        for axis, name, colour in ((0, "X", "#e0524d"), (1, "Y", "#58b05a"),
                                   (2, "Z", "#4d8fe0")):
            d = np.zeros(3)
            d[axis] = 1.0
            sx, sy = float(v[0, :3] @ d), float(v[1, :3] @ d)
            end = o + QPointF(22.0 * sx, -22.0 * sy)
            p.setPen(QPen(QColor(colour), 2.0))
            p.drawLine(o, end)
            p.drawText(o + QPointF(30.0 * sx - 4.0, -30.0 * sy + 5.0), name)


# --- the dialog ----------------------------------------------------------------------

class HeatsinkGeneratorDialog(QDialog):
    """Design a sink: *start*'s shape (or, *fresh*, the defaults) on its
    mounting and interface. *name* is the library entry being changed, kept
    under *manufacturer* (default :data:`fyta.heatsinks.CUSTOM_MAKER`) when
    *keep*. After ``exec()`` accepted: :meth:`heatsink` is it,
    ``part_number`` its name and ``library_name`` its library entry ("" when
    not kept)."""

    def __init__(self, start: Heatsink | None = None,
                 settings: ThermalSettings | None = None, parent=None, *,
                 part_size: tuple[float, float] | None = None, part_name: str = "",
                 start_dir: str = "", part_number: str = "", manufacturer: str = "",
                 name: str = "", keep: bool = True, fresh: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Heatsink Generator" + (f" for {part_name}" if part_name else ""))
        self.setSizeGripEnabled(True)
        self.settings = settings or ThermalSettings()
        self.start = start
        self.part_size = part_size
        self.part_name = part_name
        self.start_dir = start_dir
        self.part_number = ""
        self.library_name = ""
        #: The library entry being changed (replaced when kept under a new name).
        self.name_in = name
        meta = hsm.library_meta(name) if name else {}
        part_number = part_number or meta.get("part_number", "")
        # *fresh*: a new sink from the defaults, turned as the part's was.
        d = (Design(turn_deg=_wrap_deg(start.rotation_deg) if start is not None else 0.0)
             if fresh else design_from(start))
        self._auto_name = not part_number
        lay = QVBoxLayout(self)

        from fyta.viewer.heatsink_dialog import _FitScroll, _spin

        # --- the properties ---------------------------------------------------------
        form_w = QWidget()
        col = QVBoxLayout(form_w)
        col.setContentsMargins(0, 0, 6, 0)

        g = QGroupBox("Heatsink")
        f = QFormLayout(g)
        self.name = QLineEdit(part_number)
        self.name.setPlaceholderText("its part number or name")
        self.name.textEdited.connect(self._on_name_edited)
        f.addRow("Part number", self.name)
        self.keep = QCheckBox("Keep in the heatsink library")
        self.keep.setChecked(keep)
        self.keep.setToolTip(plain("List it in Browse Library…, under its manufacturer, to use on "
                             f"other parts and projects (kept in {hsm.user_library_path()})"))
        f.addRow(self.keep)
        from fyta.viewer.heatsink_rated import maker_combo
        self.maker = maker_combo(manufacturer or meta.get("manufacturer", ""))
        self.maker.setToolTip(plain(f"“{hsm.CUSTOM_MAKER}” for a sink of your own; or the maker of "
                              "one you found and modelled here (its θSA is still computed "
                              "from its shape). Pick one the library knows, or type a new one"))
        f.addRow("Manufacturer", self.maker)
        self.link = QLineEdit(meta.get("product_url", ""))
        self.link.setPlaceholderText("where you found it (optional), https://…")
        f.addRow("Link", self.link)
        self.library_form = f
        self.keep.toggled.connect(self._show_keep)
        self._show_keep(keep)
        col.addWidget(g)

        g = QGroupBox("Size")
        f = QFormLayout(g)
        self.length_box = _spin(1, 1000, 1, 2, du.LENGTH_BIG, "Along the part's X")
        self.width_box = _spin(1, 1000, 1, 2, du.LENGTH_BIG, "Along the part's Y")
        self.height_box = _spin(0.2, 300, 1, 2, du.LENGTH_BIG, "Overall, base included")
        self.base_box = _spin(0.1, 100, 0.5, 2, du.LENGTH_BIG, "The base plate's thickness")
        f.addRow("Length (X)", self.length_box)
        f.addRow("Width (Y)", self.width_box)
        f.addRow("Height", self.height_box)
        f.addRow("Base thickness", self.base_box)
        self.match_btn = QPushButton("Match the Part's Size")
        if part_size:
            a, b = part_size
            self.match_btn.setText(f"Match {part_name or 'the Part'} "
                                   f"({du.fmt_dims((a, b))})")
            self.match_btn.clicked.connect(self.match_part)
        else:
            self.match_btn.setEnabled(False)
            self.match_btn.setToolTip("The part's size is not known here")
        f.addRow("", self.match_btn)
        col.addWidget(g)

        g = QGroupBox("Material")
        f = QFormLayout(g)
        self.material = QComboBox()
        for name, c in mt.conductors().items():
            if name not in _NOT_FOR_SINKS:
                self.material.addItem(f"{name} ({c.k:g} W/m·K)", name)
        self.finish = QComboBox()
        for name, e in mt.emissivities().items():
            if name.startswith(("Aluminium", "Copper")):
                self.finish.addItem(f"{name} ({e.value:g})", name)
        f.addRow("Material", self.material)
        f.addRow("Finish (emissivity)", self.finish)
        col.addWidget(g)

        self.fins_box = QGroupBox("Fins")
        f = QFormLayout(self.fins_box)
        self.style_box = QComboBox()
        for label, k in STYLES:
            self.style_box.addItem(label, k)
        f.addRow("Style", self.style_box)
        self.along = QComboBox()
        self.along.addItem("Length (X)", ALONG_LENGTH)
        self.along.addItem("Width (Y)", ALONG_WIDTH)
        self.along_label = QLabel("Fins run along")
        f.addRow(self.along_label, self.along)
        self.fin_mode = QComboBox()
        for label, k in FIN_MODES:
            self.fin_mode.addItem(label, k)
        self.fin_mode.setToolTip("The two you give; the third follows (a gap is rounded to "
                                 "a whole number of fins, the outer fins flush with the "
                                 "base's sides)")
        f.addRow("Set by", self.fin_mode)
        self.fin_count = QSpinBox()
        self.fin_count.setRange(2, 400)
        self.fin_t = _spin(0.1, 50, 0.1, 2, du.LENGTH_BIG)
        self.fin_gap = _spin(0.1, 200, 0.1, 2, du.LENGTH_BIG, "Between neighbouring fins")
        f.addRow("Fins", self.fin_count)
        f.addRow("Fin thickness", self.fin_t)
        f.addRow("Gap", self.fin_gap)
        self.cuts = QSpinBox()
        self.cuts.setRange(1, 100)
        self.cuts.setToolTip("Cuts across the fins, evenly spaced, the end pieces flush with "
                             "the base's ends")
        self.cut = _spin(0.1, 100, 0.1, 2, du.LENGTH_BIG, "Each cut's width")
        f.addRow("Cuts", self.cuts)
        f.addRow("Cut width", self.cut)
        self.pin_mode = QComboBox()
        for label, k in PIN_MODES:
            self.pin_mode.addItem(label, k)
        self.pin_mode.setToolTip("Pins sit at the centres of an even grid, half a gap in "
                                 "from the base's edges")
        f.addRow("Set by", self.pin_mode)
        self.pins_x = QSpinBox()
        self.pins_x.setRange(1, 200)
        self.pins_y = QSpinBox()
        self.pins_y.setRange(1, 200)
        self.pin_d = _spin(0.1, 50, 0.1, 2, du.LENGTH_BIG)
        self.pin_long = _spin(0.1, 50, 0.1, 2, du.LENGTH_BIG, "Along the way the air goes")
        self.pin_short = _spin(0.1, 50, 0.1, 2, du.LENGTH_BIG, "Across it")
        self.pin_gap = _spin(0.05, 200, 0.1, 2, du.LENGTH_BIG,
                             "Between neighbouring pins, both ways")
        f.addRow("Pins along X", self.pins_x)
        f.addRow("Pins along Y", self.pins_y)
        f.addRow("Pin diameter", self.pin_d)
        f.addRow("Long axis", self.pin_long)
        f.addRow("Short axis", self.pin_short)
        f.addRow("Gap", self.pin_gap)
        col.addWidget(self.fins_box)
        col.addStretch(1)

        self.form_scroll = _FitScroll()
        self.form_scroll.setWidget(form_w)
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # --- the preview ------------------------------------------------------------
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        row = QHBoxLayout()
        self.view_btns: dict[str, QPushButton] = {}
        for name in VIEWS:
            b = QPushButton(name)
            b.setToolTip(plain(f"{name} view"))
            b.clicked.connect(lambda _c=False, n=name: self.view.set_view(n))
            self.view_btns[name] = b
            row.addWidget(b)
        row.addStretch(1)
        hint = QLabel(CONTROLS_SHORT)
        hint.setToolTip(plain(CONTROLS))
        hint.setEnabled(False)
        row.addWidget(hint)
        rl.addLayout(row)
        self.view = SinkView()
        rl.addWidget(self.view, 1)
        self.readout = QLabel("")
        self.readout.setWordWrap(True)
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.readout)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.form_scroll)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        self.form_scroll.setMinimumWidth(self.form_scroll.sizeHint().width())
        split.setSizes([self.form_scroll.sizeHint().width(), 760])
        lay.addWidget(split, 1)

        bottom = QHBoxLayout()
        self.export_btn = QPushButton("Export STEP…")
        self.export_btn.setToolTip("Write the sink as one solid (STEP AP214, mm), as the "
                                   "preview shows it: X along the Length, z up from the "
                                   "base's underside, the base centred on the origin")
        self.export_btn.clicked.connect(self._export)
        bottom.addWidget(self.export_btn)
        self.import_btn = QPushButton("Import Shape from STEP…")
        self.import_btn.setToolTip("Start from a maker's STEP model: its size, base and plate "
                                   "fins or round pins, read from the model (z up from its "
                                   "base)")
        self.import_btn.clicked.connect(self._import)
        bottom.addWidget(self.import_btn)
        self.status = QLabel("")
        bottom.addWidget(self.status, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.use_btn = buttons.addButton("Create",
                                         QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        lay.addLayout(bottom)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.refresh)
        self.set_design(d)
        for w in (self.style_box, self.along, self.fin_mode, self.pin_mode, self.material,
                  self.finish):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.length_box, self.width_box, self.height_box, self.base_box, self.fin_t, self.fin_gap,
                  self.cut, self.pin_d, self.pin_long, self.pin_short, self.pin_gap):
            w.valueChanged.connect(self._changed)
        for w in (self.fin_count, self.cuts, self.pins_x, self.pins_y):
            w.valueChanged.connect(self._changed)
        self._size_to_screen()
        self.refresh(fit=True)

    # --- the entries -----------------------------------------------------------------

    def set_design(self, d: Design) -> None:
        """Fill the form from *d* (no refresh until the next change)."""
        self._turn = d.turn_deg
        widgets = (self.style_box, self.along, self.fin_mode, self.pin_mode, self.material,
                   self.finish, self.length_box, self.width_box, self.height_box, self.base_box,
                   self.fin_count, self.fin_t, self.fin_gap, self.cuts, self.cut,
                   self.pins_x, self.pins_y, self.pin_d, self.pin_long, self.pin_short,
                   self.pin_gap)
        for w in widgets:
            w.blockSignals(True)
        for combo, v in ((self.style_box, d.kind), (self.along, d.along),
                         (self.fin_mode, d.fin_mode), (self.pin_mode, d.pin_mode),
                         (self.material, d.material), (self.finish, d.finish)):
            combo.setCurrentIndex(max(combo.findData(v), 0))
        for w, v in ((self.length_box, d.length), (self.width_box, d.width),
                     (self.height_box, d.height), (self.base_box, d.base),
                     (self.fin_t, d.fin_thickness), (self.fin_gap, d.fin_gap),
                     (self.cut, d.cut), (self.pin_d, d.pin_d), (self.pin_long, d.pin_long),
                     (self.pin_short, d.pin_short), (self.pin_gap, d.pin_gap)):
            w.setValue(v)
        for w, n in ((self.fin_count, d.fin_count), (self.cuts, d.cuts),
                     (self.pins_x, d.pins_x), (self.pins_y, d.pins_y)):
            w.setValue(n)
        for w in widgets:
            w.blockSignals(False)
        self._show_rows()

    def design(self) -> Design:
        """The form's entries."""
        return Design(
            kind=str(self.style_box.currentData()), length=self.length_box.value(),
            width=self.width_box.value(), height=self.height_box.value(), base=self.base_box.value(),
            along=str(self.along.currentData()), fin_mode=str(self.fin_mode.currentData()),
            fin_count=self.fin_count.value(), fin_thickness=self.fin_t.value(),
            fin_gap=self.fin_gap.value(), pin_mode=str(self.pin_mode.currentData()),
            pins_x=self.pins_x.value(), pins_y=self.pins_y.value(), pin_d=self.pin_d.value(),
            pin_long=self.pin_long.value(), pin_short=self.pin_short.value(),
            pin_gap=self.pin_gap.value(), cuts=self.cuts.value(), cut=self.cut.value(),
            material=str(self.material.currentData()), finish=str(self.finish.currentData()),
            turn_deg=self._turn)

    def heatsink(self) -> Heatsink:
        """The sink designed, on the starting sink's mounting and interface."""
        hs = self.design().heatsink(self.start)
        hs.label = self.name_text()
        hs.library = self.library_name
        return hs

    def name_text(self) -> str:
        return self.name.text().strip() or default_name(self.design())

    def _on_name_edited(self, text: str) -> None:
        self._auto_name = not text.strip()

    def match_part(self) -> None:
        """The base the part's size (its longer side along X as it lies)."""
        if not self.part_size:
            return
        a, b = self.part_size
        self.length_box.setValue(a)
        self.width_box.setValue(b)

    def _show_rows(self) -> None:
        d = self.design()
        form = self.fins_box.layout()
        assert isinstance(form, QFormLayout)
        finned, pins = d.finned, not d.finned
        for w in (self.fin_mode, self.fin_count, self.fin_t, self.fin_gap):
            form.setRowVisible(w, finned)
        for w in (self.cuts, self.cut):
            form.setRowVisible(w, d.kind == hsm.KIND_CROSSCUT)
        for w in (self.pin_mode, self.pins_x, self.pins_y, self.pin_gap):
            form.setRowVisible(w, pins)
        form.setRowVisible(self.pin_d, d.kind == hsm.KIND_PIN)
        for w in (self.pin_long, self.pin_short):
            form.setRowVisible(w, d.kind == hsm.KIND_ELLIPTIC)
        form.setRowVisible(self.along, d.kind != hsm.KIND_PIN)
        self.along_label.setText("Long axis along" if d.kind == hsm.KIND_ELLIPTIC
                                 else "Fins run along")
        # The entry that follows from the other two is shown, not typed.
        self.fin_count.setEnabled(d.fin_mode != FINS_THICK_GAP)
        self.fin_t.setEnabled(d.fin_mode != FINS_COUNT_GAP)
        self.fin_gap.setEnabled(d.fin_mode != FINS_COUNT_THICK)
        self.pins_x.setEnabled(d.pin_mode == PINS_COUNT)
        self.pins_y.setEnabled(d.pin_mode == PINS_COUNT)
        self.pin_gap.setEnabled(d.pin_mode == PINS_GAP)

    def _show_derived(self, d: Design) -> None:
        """Put what follows from the entries in the fields that are shown, not typed."""
        pairs: list[tuple[Any, Any]] = []
        if d.finned:
            n, t, gap = d.fins()
            if d.fin_mode == FINS_THICK_GAP:
                pairs.append((self.fin_count, n))
            elif d.fin_mode == FINS_COUNT_GAP:
                pairs.append((self.fin_t, max(t, self.fin_t.minimum())))
            else:
                pairs.append((self.fin_gap, max(gap, self.fin_gap.minimum())))
        else:
            nx, ny, gx, gy = d.pins()
            if d.pin_mode == PINS_GAP:
                pairs += [(self.pins_x, nx), (self.pins_y, ny)]
            else:
                pairs.append((self.pin_gap, max(min(gx, gy), self.pin_gap.minimum())))
        for w, v in pairs:
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    def _changed(self, *_a) -> None:
        self._show_rows()
        self._timer.start()

    # --- what it makes ---------------------------------------------------------------

    def refresh(self, fit: bool = False) -> None:
        """Redraw the preview and the readout from the entries."""
        self._timer.stop()
        d = self.design()
        self._show_derived(d)
        if self._auto_name:
            self.name.setPlaceholderText(default_name(d))
        shape = d.shape()
        self.view.set_triangles(hshape.triangles(shape, 24), colour_of(d.material, d.finish),
                                fit=fit)
        hs = self.heatsink()
        self.readout.setText(self.readout_html(d, hs, shape))
        self.use_btn.setEnabled(not hs.problems())
        self.export_btn.setEnabled(not hs.problems())

    def readout_html(self, d: Design, hs: Heatsink, shape: hshape.SinkShape) -> str:
        """The gaps, pitch, surface and θSA, and what is wrong."""
        parts: list[str] = []
        if d.finned:
            n, t, gap = d.fins()
            parts.append(f"<b>{n}</b> fins {_mm(t)} thick, gap <b>{_mm(gap)}</b>"
                         f", pitch {_mm(t + gap)}")
            if d.fin_mode == FINS_THICK_GAP and abs(gap - d.fin_gap) > 1e-6:
                parts[-1] += f" (the {_mm(d.fin_gap)} asked for, rounded to whole fins)"
            if d.kind == hsm.KIND_CROSSCUT and d.cuts >= 1:
                run = d.length if d.along == ALONG_LENGTH else d.width
                seg = (run - d.cuts * d.cut) / (d.cuts + 1)
                parts.append(f"{d.cuts + 1} pieces {_mm(seg)} long per fin")
        else:
            nx, ny, gx, gy = d.pins()
            parts.append(f"<b>{nx} x {ny}</b> = {nx * ny} pins, gaps <b>{_mm(gx)}</b> "
                         f"along X, <b>{_mm(gy)}</b> along Y")
        area = surface_mm2(shape)
        metric = du.unit(du.LENGTH_BIG) == "mm"
        parts.append("surface in the air "
                     + (f"{area / 100.0:.4g} cm²" if metric else f"{area / 645.16:.4g} in²"))
        out = " · ".join(parts) + "."
        probs = hs.problems()
        if probs:
            return out + "<br><b style='color:#d9534f'>Not complete</b>: " + "; ".join(
                html.escape(p) for p in probs) + "."
        st = self.settings
        from fyta.thermal.convection import pressure_ratio
        vertical, p_ratio = st.orientation == "vertical", pressure_ratio(st.altitude_m)
        still = hsm.theta_sa(hs, dt_k=40.0, ambient_c=st.ambient_c,
                             air=hsm.AirState(base_vertical=vertical, p_ratio=p_ratio,
                                              radiation=st.radiation))
        rise = du.fmt(40.0, du.DTEMP, ".0f")
        out += (f"<br>θSA <b>{du.fmt(still, du.TRES, '.3g')}</b> in still air at a {rise} "
                "rise")
        speed = st.top_speed_m_s if st.h_mode == "forced" else 2.0
        moving = hsm.theta_sa(hs, dt_k=40.0, ambient_c=st.ambient_c,
                              air=hsm.AirState(speed_m_s=speed, forced=True,
                                               base_vertical=vertical, p_ratio=p_ratio,
                                               radiation=st.radiation))
        out += (f", <b>{du.fmt(moving, du.TRES, '.3g')}</b> at "
                f"{du.fmt(speed, du.SPEED, '.3g')} along the fins"
                + (" (the Conditions tab's air)" if st.h_mode == "forced" else "")
                + (", ducted" if hs.ducted else ", open") + ".")
        if hs.approximated:
            out += f"<br><i>Approximation: {html.escape(hs.approximated)}.</i>"
        return out

    # --- STEP -------------------------------------------------------------------------

    def export_step(self, path) -> None:
        """Write the sink to *path* as the preview shows it."""
        hshape.write_step(self.design().shape(), path, self.name_text())

    def _export(self) -> None:
        from pathlib import Path
        safe = "".join(c if c.isalnum() or c in " -_.,()" else "_" for c in self.name_text())
        start = str(Path(self.start_dir or ".") / f"{safe.strip() or 'heatsink'}.step")
        path, _ = QFileDialog.getSaveFileName(self, "Export Heatsink STEP", start,
                                              "STEP models (*.step *.stp)")
        if not path:
            return
        try:
            self.export_step(path)
        except OSError as e:
            self.status.setText(f"<b>Not written</b>: {html.escape(str(e))}")
            return
        self.status.setText(f"Written to {html.escape(Path(path).name)}")
        self.status.setToolTip(plain(path))

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Heatsink STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if path:
            self.import_step(path)

    def import_step(self, path) -> bool:
        """Start from the plate- or pin-fin sink in a STEP model
        (:func:`fyta.heatsinks.from_step`); False when it cannot be read or
        holds no fins."""
        from pathlib import Path
        try:
            got = hsm.from_step(path)
        except Exception as e:  # noqa: BLE001 - reported, the form is unchanged
            self.status.setText(f"<b>Could not read it</b>: {html.escape(str(e))}")
            return False
        hs = got.heatsink
        if hs.kind not in (hsm.KIND_PLATE, hsm.KIND_PIN):
            self.status.setText("<b>No fins or pins found</b> in "
                                f"{html.escape(Path(path).name)}.")
            return False
        d = design_from(replace(hs, material=self.design().material,
                                finish=self.design().finish))
        d.along = ALONG_LENGTH
        d.turn_deg = self._turn
        self.set_design(d)
        self.refresh(fit=True)
        note = " " + " ".join(got.notes) if got.notes else ""
        self.status.setText(f"Read from {html.escape(Path(path).name)}.{html.escape(note)}")
        return True

    # --- closing ---------------------------------------------------------------------

    def _show_keep(self, on: bool) -> None:
        for w in (self.maker, self.link):
            self.library_form.setRowVisible(w, on)

    def accept(self) -> None:
        hs = self.heatsink()
        if hs.problems():
            return
        self.part_number = self.name_text()
        if self.keep.isChecked():
            maker = self.maker.currentText().strip() or hsm.CUSTOM_MAKER
            name = hsm.library_name(maker, self.part_number)
            have = hsm.user_library()
            if name in have and name != self.name_in:
                ask = QMessageBox.question(
                    self, "Replace Heatsink",
                    plain(f"The library already has {name}. Replace it with this one?"))
                if ask != QMessageBox.StandardButton.Yes:
                    return
            try:
                self.library_name = hsm.save_user(
                    hs, maker, self.part_number, meta={"product_url": self.link.text()},
                    replaces=self.name_in if self.name_in in have else "")
            except ValueError as e:
                QMessageBox.warning(self, "Heatsink Generator", plain(str(e)))
                return
        super().accept()

    def _size_to_screen(self) -> None:
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(1100, 720)
            return
        avail = screen.availableGeometry()
        self.resize(min(1180, avail.width() - 40), min(760, avail.height() - 60))


__all__ = ["ALONG_LENGTH", "ALONG_WIDTH", "Design", "HeatsinkGeneratorDialog", "SinkView",
           "colour_of", "default_name", "design_from", "surface_mm2"]
