"""The view cube: a labelled cube in the board view's bottom-right corner,
above the readout box, that turns with the 3D camera.

Clicking a face turns the camera to look at that face (the standard views:
Top, Bottom, Front, Back, Left, Right). Clicking near an edge looks along
the edge's diagonal, and near a corner from that corner (Top Front Right is
the isometric view). The house at its top right is the default view (as 0). Shown
in 3D only.

The cube is drawn with the camera's own rotation, orthographic, so its
faces line up with the board's: +Z is Top, -Y Front, +X Right.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QWidget

from fyta.viewer.fypa_copies.theme import _T

#: The widget's size, px, and the gap above the readout box.
SIZE = 120
_GAP = 6
_MARGIN = 8
#: The cube's half-size on screen, px: its corner-to-corner span is at
#: most 2 * sqrt(3) * this.
_HALF = 30.0
#: Share of a face, from each side, that belongs to its edges and corners.
_BAND = 0.24
#: The house (default view) button's rect, top right, clear of the cube.
_HOME = QRectF(SIZE - 26, 2, 24, 24)

_FACE_FILL = QColor(226, 230, 237)
_FACE_TEXT = QColor(43, 47, 54)
_EDGE = QColor(125, 133, 148)
_HOVER = QColor(143, 184, 248)
_HOVER_EDGE = QColor(61, 123, 224)
_HOVER_TEXT = QColor(13, 42, 92)

# (name, label, normal, a, c): a face's local u runs along a, v along c, so
# its label reads upright when the face is seen in its own standard view.
_FACES = (
    ("top", "TOP", (0, 0, 1), (1, 0, 0), (0, -1, 0)),
    ("bottom", "BOTTOM", (0, 0, -1), (-1, 0, 0), (0, -1, 0)),
    ("front", "FRONT", (0, -1, 0), (1, 0, 0), (0, 0, -1)),
    ("back", "BACK", (0, 1, 0), (-1, 0, 0), (0, 0, -1)),
    ("right", "RIGHT", (1, 0, 0), (0, 1, 0), (0, 0, -1)),
    ("left", "LEFT", (-1, 0, 0), (0, -1, 0), (0, 0, -1)),
)
_FACE_BY_NORMAL = {f[2]: f for f in _FACES}


def _dot(p, q) -> float:
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


def camera_basis(yaw_deg: float, pitch_deg: float):
    """The camera's right, up and back (towards the camera) unit vectors,
    as the board view builds them (GLMeshViewer._orbit_up_vector)."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    right = (math.cos(yaw), math.sin(yaw), 0.0)
    up = (-math.sin(pitch) * math.sin(yaw), math.sin(pitch) * math.cos(yaw),
          math.cos(pitch))
    back = (math.cos(pitch) * math.sin(yaw), -math.cos(pitch) * math.cos(yaw),
            math.sin(pitch))
    return right, up, back


def direction_angles(d) -> tuple[float, float]:
    """(yaw, pitch) of a camera looking at the board from direction *d*
    (a target: a face, edge or corner, as a vector of -1 / 0 / 1)."""
    x, y, z = (float(v) for v in d)
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return (0.0, 90.0) if z > 0 else (180.0, -90.0)   # as Top / Bottom
    return math.degrees(math.atan2(x, -y)), pitch


def _cell(t: float) -> int:
    return 0 if t < _BAND else 2 if t > 1.0 - _BAND else 1


class ViewCube(QWidget):
    """The view cube over the board view of *window* (a :class:`FytaWindow`)."""

    def __init__(self, window) -> None:
        super().__init__(window.view.viewer)
        self.win = window
        self.viewer = window.view.viewer
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)
        self.setFixedSize(SIZE, SIZE)
        self._hover = None            # a target (tuple) or "home"
        self._pressed = None
        self.viewer.viewChanged.connect(self.update)
        window.view3d_act.toggled.connect(lambda _on: self.sync())
        self.sync()

    # --- geometry -------------------------------------------------------------

    def _centre(self) -> QPointF:
        return QPointF(SIZE * 0.5 - 4, SIZE * 0.5 + 6)

    def _project(self, p, right, up) -> QPointF:
        c = self._centre()
        return QPointF(c.x() + _HALF * _dot(p, right), c.y() - _HALF * _dot(p, up))

    def visible_faces(self):
        """(face, facing, transform) for each face towards the camera, where
        *transform* maps the face's local square (0..100, 0..100) to widget
        px and *facing* is how squarely it faces the camera (0..1)."""
        right, up, back = camera_basis(*self.viewer.view_angles())
        unit = QPolygonF([QPointF(0, 0), QPointF(100, 0), QPointF(100, 100),
                          QPointF(0, 100)])
        out = []
        for face in _FACES:
            _name, _label, n, a, c = face
            facing = _dot(n, back)
            if facing < 0.02:
                continue
            corners = [tuple(n[i] + su * a[i] + sv * c[i] for i in range(3))
                       for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            quad = QPolygonF([self._project(p, right, up) for p in corners])
            t = QTransform()
            if QTransform.quadToQuad(unit, quad, t):
                out.append((face, facing, t))
        return out

    def target_at(self, pos: QPointF):
        """The target under *pos* (widget px): "home", a direction tuple
        for a face, edge or corner, or None."""
        if _HOME.contains(pos):
            return "home"
        best = None
        for face, facing, t in self.visible_faces():
            inv, ok = t.inverted()
            if not ok:
                continue
            local = inv.map(pos)
            u, v = local.x() / 100.0, local.y() / 100.0
            if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                continue
            if best is None or facing > best[0]:
                best = (facing, face, u, v)
        if best is None:
            return None
        _f, (_name, _label, n, a, c), u, v = best
        du, dv = _cell(u) - 1, _cell(v) - 1
        return tuple(n[i] + du * a[i] + dv * c[i] for i in range(3))

    # --- actions --------------------------------------------------------------

    def activate(self, target) -> None:
        """Turn the camera to *target* (as target_at gives it)."""
        if target == "home":
            self.viewer.reset_3d_view()
            return
        face = _FACE_BY_NORMAL.get(tuple(target))
        if face is not None:
            self.viewer.set_standard_view(face[0])
        else:
            self.viewer.set_view_angles(*direction_angles(target))

    def sync(self) -> None:
        """Shown in 3D only."""
        self.setVisible(self.win.view3d_act.isChecked())
        self.position()

    def position(self) -> None:
        """Bottom right of the board view, right-aligned with the readout
        box and just above it."""
        v = self.viewer
        chip = v.bottom_right_chip_rect()
        if chip is not None:
            right, bottom = chip.right(), chip.top() - _GAP
        else:
            right = v.width() - _MARGIN - v._legend_right_inset
            bottom = v.height() - _MARGIN
        self.move(int(round(right - SIZE)), max(0, int(round(bottom - SIZE))))
        self.raise_()

    # --- events ---------------------------------------------------------------

    def _set_hover(self, target) -> None:
        if target == self._hover:
            return
        self._hover = target
        self.setCursor(Qt.CursorShape.PointingHandCursor if target is not None
                       else Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        target = self.target_at(event.position())
        self._set_hover(target)
        if target is None:
            event.ignore()                # the board's readout keeps working

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._set_hover(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        target = self.target_at(event.position())
        if target is None or event.button() != Qt.MouseButton.LeftButton:
            event.ignore()                # empty corners: the board gets it
            return
        self._pressed = target

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt override)
        pressed, self._pressed = self._pressed, None
        if pressed is not None and self.target_at(event.position()) == pressed:
            self.activate(pressed)

    # --- painting -------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_home(p)
        font = QFont("Segoe UI")
        font.setPixelSize(22)
        font.setBold(True)
        hover = self._hover if self._hover != "home" else None
        faces = sorted(self.visible_faces(), key=lambda f: f[1])
        for face, facing, t in faces:
            _name, label, n, _a, _c = face
            hovered = hover == n
            p.save()
            p.setTransform(t, True)
            if hovered:
                fill, text = _HOVER, _HOVER_TEXT
            else:
                # Grazing faces a little darker, so the cube reads as solid.
                shade = 0.82 + 0.18 * facing
                fill = QColor.fromRgbF(_FACE_FILL.redF() * shade,
                                       _FACE_FILL.greenF() * shade,
                                       _FACE_FILL.blueF() * shade)
                text = _FACE_TEXT
            pen = QPen(_HOVER_EDGE if hovered else _EDGE, 1.6 if hovered else 1.2)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(fill)
            p.drawRect(QRectF(0, 0, 100, 100))
            if facing > 0.25:
                # As a path: text drawn through a skewing transform gets
                # ClearType colour fringes.
                path = QPainterPath()
                path.addText(0, 0, font, label)
                box = path.boundingRect()
                path.translate(50 - box.center().x(), 50 - box.center().y())
                p.fillPath(path, text)
            p.restore()
        self._paint_edges_and_vertices(p, faces, hover)
        p.end()

    def _paint_edges_and_vertices(self, p: QPainter, faces, hover) -> None:
        """A dot on every corner in sight, and the hovered edge or corner
        in the hover colour."""
        right, up, _back = camera_basis(*self.viewer.view_angles())
        corners = set()
        for (_name, _label, n, a, c), _facing, _t in faces:
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                corners.add(tuple(n[i] + su * a[i] + sv * c[i] for i in range(3)))
        if hover is not None and sum(1 for v in hover if v) == 2:
            # An edge: its two ends are the hover vector with the free axis
            # at -1 and +1.
            free = next(i for i, v in enumerate(hover) if v == 0)
            ends = []
            for s in (-1, 1):
                q = list(hover)
                q[free] = s
                ends.append(self._project(tuple(q), right, up))
            pen = QPen(_HOVER_EDGE, 3.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(ends[0], ends[1])
        p.setPen(Qt.PenStyle.NoPen)
        for q in corners:
            at = self._project(q, right, up)
            if q == hover:
                p.setBrush(_HOVER_EDGE)
                p.drawEllipse(at, 4.5, 4.5)
            else:
                p.setBrush(_EDGE)
                p.drawEllipse(at, 2.5, 2.5)

    def _paint_home(self, p: QPainter) -> None:
        r = _HOME
        if self._hover == "home":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(_HOVER.red(), _HOVER.green(), _HOVER.blue(), 90))
            p.drawRoundedRect(r, 5, 5)
        pen = QPen(QColor(_T()["fg"]), 1.7)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        x, y = r.x(), r.y()
        p.drawPolyline(QPolygonF([QPointF(x + 5, y + 12), QPointF(x + 12, y + 5),
                                  QPointF(x + 19, y + 12)]))
        p.drawPolyline(QPolygonF([QPointF(x + 7.5, y + 10.5), QPointF(x + 7.5, y + 19),
                                  QPointF(x + 16.5, y + 19), QPointF(x + 16.5, y + 10.5)]))
