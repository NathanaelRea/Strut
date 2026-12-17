#version 300 es
// Indexed mesh pass: lines, face outlines and shaded faces.
// u_comp picks the coloured quantity: 0 |u|, 1..3 a signed component, 4 the a_scalar attribute.
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_disp;
layout(location = 2) in float a_scalar;
uniform mat4 u_mvp;
uniform mat3 u_view;
uniform float u_scale;
uniform int u_comp;
uniform vec2 u_range;
uniform vec2 u_px;
uniform vec2 u_vp;
out float v_t;
out vec3 v_view;
out vec3 v_world;
void main() {
  vec3 p = a_pos + u_scale * a_disp;
  float v = u_comp == 0   ? length(a_disp)
            : u_comp == 1 ? a_disp.x
            : u_comp == 2 ? a_disp.y
            : u_comp == 3 ? a_disp.z
                          : a_scalar;
  v_t = (v - u_range.x) / max(1e-30, u_range.y - u_range.x);
  v_view = u_view * p;
  v_world = p;
  gl_Position = u_mvp * vec4(p, 1.0);
  gl_Position.xy += u_px * 2.0 / u_vp * gl_Position.w;
}
