# Adapted from FYPA fypa/viewer/flow_shader.py on feature/current-flow, based on commit
# b06a78f (working tree blob a10ded8). No via markers for air.
# AGPL-3.0-or-later. See NOTICE.
"""Screen-space glyphs for air velocity. The source positions stay in mm."""

VERTEX = """
#version 330 core
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_colour;
layout(location = 2) in vec2 a_marker;
uniform mat4 u_mvp;
out vec3 colour;
out vec2 marker;
void main() {
    gl_Position = u_mvp * vec4(a_position, 1.);
    colour = a_colour;
    marker = a_marker;
}
"""

GEOMETRY = """
#version 330 core
layout(lines) in;
layout(triangle_strip, max_vertices = 4) out;
uniform mat4 u_mvp;
uniform vec2 u_viewport;
uniform float u_phase;
in vec3 colour[];
in vec2 marker[];
out vec3 ink;
noperspective out vec2 local;
flat out vec3 shape;

void main() {
    vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position;
    if (min(a.w, b.w) <= 0.) return;
    vec2 delta = (b.xy / b.w - a.xy / a.w) * (0.5 * u_viewport);
    float pixels = length(delta);
    if (pixels < 0.0001) return;
    vec2 dir = delta / pixels;
    vec2 normal = vec2(-dir.y, dir.x);
    float start = marker[0].x;
    bool path = start >= 0.;
    float t = 0.5, len = pixels;
    if (path) {
        // Half-open intervals assign each moving head to just one edge.
        float at = ceil(start - u_phase) + u_phase;
        if (at >= marker[1].x) return;
        float span = marker[1].x - start;
        t = (at - start) / span;
        len = min(26., 0.4 * pixels / span * mix(marker[0].y, marker[1].y, t));
    }
    if (len < 1.1) return;
    vec4 centre = mix(a, b, t);
    float head = path ? len : min(18., len * 0.43);
    float width = clamp(head * 0.41, 1.25, 9.);
    for (int i = 0; i < 4; ++i) {
        float x = i < 2 ? -0.5 * len : 0.5 * len;
        float y = (i % 2 == 0 ? -1. : 1.) * (width + 1.);
        vec4 pos = centre;
        pos.xy += (dir * x + normal * y) * 2. * centre.w / u_viewport;
        if (!path) pos.z = (i < 2 ? a.z / a.w : b.z / b.w) * pos.w;
        gl_Position = pos;
        ink = mix(colour[0], colour[1], t);
        local = vec2(x + len * 0.5, y);
        shape = vec3(len, head, width);
        EmitVertex();
    }
    EndPrimitive();
}
"""

FRAGMENT = """
#version 330 core
in vec3 ink;
noperspective in vec2 local;
flat in vec3 shape;
out vec4 frag_color;
void main() {
    float len = shape.x, head = shape.y, width = shape.z;
    float back = len - local.x, y = abs(local.y);
    // Slightly notched arrowhead and a fine tapered shaft. Keep the
    // contrasting rim in screen pixels across zoom and supersampling.
    float edge = min(back * width / head - y, head - back - 0.45 * y);
    if (head < len) {
        float shaft = clamp(0.13 * width + 0.45, 0.8, 1.6);
        edge = max(edge, min(back - head * 0.45, shaft * (0.65 + local.x / len) - y));
    }
    if (edge < -0.5) discard;
    vec3 rim = dot(ink, vec3(0.21, 0.72, 0.07)) > 0.46 ? vec3(0.05) : vec3(0.96);
    frag_color = vec4(mix(rim, ink, smoothstep(-0.25, 0.46, edge)), 1.);
}
"""
