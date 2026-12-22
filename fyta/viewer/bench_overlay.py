"""Isotherms on the solved surface and plan-view callouts for Bench."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from OpenGL import GL
from PySide6.QtGui import QColor, QFont, QPen, QVector4D
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram

from fyta.viewer.fypa_copies import theme
from fyta.viewer.fypa_copies.gl_mesh_viewer import _SS_BLIT_VERTEX_SHADER_SRC

from fyta.viewer.board_view import LEGEND_POWER, MODE_CHANGE, MODE_SWIPE, MODE_TEMPERATURE


class Annotations:
    """Trace the field in the mesh shader and draw text in the native painter pass."""

    def __init__(self, view, iso, tags):
        self.view = view
        self.iso = iso
        self.tags = tags
        self.floating = False
        view.viewer.draw_callouts = self.draw
        # Layer spacing can change without changing the field or the selected layer.
        view.redrawn.connect(self.refresh)
        iso.toggled.connect(self.refresh)
        tags.toggled.connect(self.refresh)

    def active(self):
        v = self.view
        return (
            v.analysis is not None
            and not v.editing
            and v.mode in (MODE_TEMPERATURE, MODE_SWIPE, MODE_CHANGE)
            and v._layer_filled(v.layer_index)
        )

    def refresh(self):
        v = self.view
        available = self.active()
        # Keep Fit and the view switch stationary when the field changes.
        reserve = self.floating and v.analysis is not None
        self.tags.setVisible((available or reserve) and not v.three_d)
        self.tags.setEnabled(available)
        self.iso.setVisible(available or (reserve and not v.realistic_available()))
        if v.editing:
            self.tags.setToolTip("Leave Edit to show callouts")
        elif v.mode not in (MODE_TEMPERATURE, MODE_SWIPE, MODE_CHANGE):
            self.tags.setToolTip("Callouts are available in Temperature, Swipe and Change from design")
        else:
            self.tags.setToolTip("Label up to twelve visible heat loads")
        limits = None
        values = v._shown_values
        if available and not v.copper_only and values is not None and values.size:
            lo, hi = (v.data_range() if v.mode == MODE_SWIPE else
                      (float(np.min(values)), float(np.max(values))))
            if np.isfinite(lo) and np.isfinite(hi) and hi - lo >= 0.01:
                limits = lo, hi
        self.iso.setEnabled(limits is not None)
        tip = "Ten equally spaced contours on the active layer"
        if v.editing:
            tip = "Leave Edit to show isotherms"
        elif v.mode not in (MODE_TEMPERATURE, MODE_SWIPE, MODE_CHANGE):
            tip = "Isotherms are available in Temperature, Swipe and Change from design"
        elif v.copper_only:
            tip = "Turn off Copper only to show isotherms"
        elif limits is None:
            tip = "This layer has no temperature variation to trace"
        self.iso.setToolTip(tip)
        if self.iso.isChecked() and limits is not None:
            v.viewer.set_isotherms(v._wire_z(v.layer_index), limits)
        else:
            v.viewer.set_isotherms()
        v.viewer.update()

    def draw(self, painter):
        v = self.view
        if v.three_d or not self.active():
            return
        if self.tags.isChecked() and LEGEND_POWER not in v.hidden_legend:
            painter.save()
            self.callouts(painter)
            painter.restore()

    def callouts(self, p):
        v = self.view
        gl = v.viewer
        p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        bounds = QRectF(gl.rect()).adjusted(7, 8, -7, -8)
        used = []
        layer = v.parts_layer()
        # Give the selected component first choice of space and avoid walls of labels.
        from itertools import chain

        for des in chain([v.highlight], v.part_power):
            if not des or des not in v.part_power or des not in v.part_bodies:
                continue
            if des == v.highlight and used:
                continue
            li, body, _ = v.part_bodies[des]
            if li != layer:
                continue
            c = body.centroid
            x, y = gl.world_to_screen(c.x, c.y)
            if not bounds.contains(QPointF(x, y)):
                continue
            width = max(39, p.fontMetrics().horizontalAdvance(des) + 16)
            dx = 1 if x < 0.76 * gl.width() else -1
            dy = -1 if y > 110 else 1
            for sx, sy in ((dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)):
                end = QPointF(x + 52 * sx, y + 48 * sy)
                rect = QRectF(end.x() - (width if sx < 0 else 0), end.y() - 12, width, 24)
                if bounds.contains(rect) and not any(r.intersects(rect) for r in used):
                    break
            else:
                continue
            used.append(rect.adjusted(-5, -4, 5, 4))
            start = QPointF(x + 10 * sx, y + 10 * sy)
            mid = QPointF(x + 36 * sx, end.y())
            ink = QColor("#101b30")
            paper = QColor("#e5f1ff")
            for colour, size in ((ink, 3), (paper, 1.3)):
                p.setPen(QPen(colour, size))
                p.drawLine(start, mid)
                p.drawLine(mid, end)
            selected = des == v.highlight
            p.setPen(QPen(ink if selected else paper, 1))
            p.setBrush(paper if selected else ink)
            p.drawRoundedRect(rect, 5, 5)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, des)
            if len(used) >= 12:
                break


# Logical pixels keep the dots still as the board rotates, zooms or switches supersampling.
_BACKGROUND = """
#version 330 core
in vec2 v_uv;
uniform vec2 viewport;
uniform bool light;
uniform bool editing;
uniform mat4 screen_to_board;
uniform float step_mm;
out vec4 frag_color;

// Distances in logical pixels keep both axes thin on a tilted plane, including
// when the scene is supersampled. Fade lines before they merge at the horizon.
float grid_lines(vec2 cell, vec2 unitsPerPixel) {
    vec2 gap = 1. / max(unitsPerPixel, vec2(1e-7));
    vec2 pixels = abs(fract(cell + .5) - .5) * gap;
    vec2 weight = (1. - smoothstep(.05, 1.05, pixels)) * smoothstep(4., 12., gap);
    return max(weight.x, weight.y);
}

float grid_opacity() {
    vec4 plane = screen_to_board * vec4(v_uv * 2. - 1., 0., 1.);
    vec2 cell = plane.xy / (max(plane.w, 1e-7) * step_mm);
    vec2 dx = dFdx(cell) / (dFdx(v_uv.x) * viewport.x);
    vec2 dy = dFdy(cell) / (dFdy(v_uv.y) * viewport.y);
    vec2 unitsPerPixel = sqrt(dx * dx + dy * dy);
    float minor = grid_lines(cell, unitsPerPixel);
    float major = grid_lines(cell / 5., unitsPerPixel / 5.);
    return plane.w > 0. ? max(.095 * minor, .19 * major) : 0.;
}

void main() {
    vec2 uv = vec2(v_uv.x, 1. - v_uv.y);
    float d = length((uv - vec2(.45, .42)) / vec2(.55, .58)) * .70710678;
    vec3 a = editing ? vec3(34,51,69) : vec3(57,59,62);
    vec3 b = editing ? vec3(20,34,49) : vec3(37,39,41);
    vec3 c = editing ? vec3(11,19,30) : vec3(21,22,24);
    vec3 ink = editing ? vec3(165,193,225) : vec3(190);
    if (light) {
        a = vec3(253);
        b = editing ? vec3(233,241,249) : vec3(239,240,241);
        c = editing ? vec3(208,222,237) : vec3(220,222,225);
        ink = vec3(50,79,129);
    }
    vec3 colour = mix(mix(a,b,min(d/.44, 1.)),c,clamp((d-.44)/.4,0.,1.));
    if (editing) {
        if (step_mm > 0.) colour = mix(colour, ink, grid_opacity());
    } else {
        float r = length(mod(uv * viewport, 22.) - 11.);
        float dotAlpha = (light ? .125 : .0784) * (1. - smoothstep(.65,1.45,r));
        colour = mix(colour, ink, dotAlpha);
    }
    // Break up eight-bit bands in the long, shallow gradient.
    float noise = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711,.00584))));
    frag_color = vec4((colour + noise - .5) / 255., 1.);
}
"""


def board_plane_inverse(viewer):
    """Map screen coordinates to the editor's XY plane in either projection."""
    matrix = viewer._current_mvp()
    # The board is at z = 0. Drop depth but keep clip w so the inverse
    # accounts for perspective. A board exactly edge-on has no visible plane.
    depth = QVector4D(0, 0, 1, 0)
    matrix.setColumn(2, depth)
    matrix.setRow(2, depth)
    return matrix.inverted()


class Backdrop:
    def __init__(self, viewer):
        self.viewer = viewer
        self.vao = None
        self.viewer.draw_backdrop = self.draw

    def draw(self):
        v = self.viewer
        # A new blit VAO means the widget has recreated its GL context.
        if self.vao is not v._ss_blit_vao:
            program = QOpenGLShaderProgram()
            program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _SS_BLIT_VERTEX_SHADER_SRC)
            program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _BACKGROUND)
            if not program.link():
                raise RuntimeError(program.log())
            self.program = program
            self.vao = v._ss_blit_vao
        p = self.program
        p.bind()
        GL.glUniform2f(p.uniformLocation("viewport"), v.width(), v.height())
        GL.glUniform1i(p.uniformLocation("light"), int(theme.current_theme_mode() == "light"))
        GL.glUniform1i(p.uniformLocation("editing"), int(v._editor_mode))
        if v._editor_mode:
            inverse, visible = board_plane_inverse(v)
            p.setUniformValue(p.uniformLocation("screen_to_board"), inverse)
            GL.glUniform1f(p.uniformLocation("step_mm"), v.editor_grid_step() if visible else 0)
        self.vao.bind()
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        self.vao.release()
        p.release()
