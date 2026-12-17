// GLSL ES 3.00 sources for the WebGL2 renderer.
// Every pass discards fragments on the far side of the section plane u_clip
// (normal xyz, offset w; a zero normal disables it) in model-local coordinates.

export const RAMP_N = 64;

const CLIP = `
uniform vec4 u_clip;
in vec3 v_world;
void clipTest() { if (dot(u_clip.xyz, v_world) > u_clip.w) discard; }`;

// Surface look shared by the mesh and solid passes. u_shade picks the mode:
// 0 flat, 1 plain Lambert (highlights), 2 the theme's studio shading, 3 flat lines that
// recede with depth in the light theme. Result ramps are never relit, so their colours read true.
// Expects v_view, u_color and u_useRamp to be declared first.
const LOOK = `
uniform float u_shade;
uniform float u_dark;
uniform vec3 u_light;
uniform vec2 u_focus;
// 0 near, 1 far, about the orbit target; u_focus = (target view depth, zoom / height).
float depth01() { return clamp(0.5 + (u_focus.x - v_view.z) * u_focus.y, 0.0, 1.0); }
// Dark theme: wrapped key, opposite fill, hemisphere ambient, cool shadows and a satin sheen.
// Screen derivatives already orient the normal toward the eye. In perspective,
// flipping by view-space Z makes grazing faces alternate between light and shadow.
vec3 satin(vec3 c, vec3 N) {
  vec3 L = normalize(u_light);
  vec3 F = normalize(vec3(-L.x, -0.25 * L.y, 0.8));
  float nl = dot(N, L);
  float key = smoothstep(-0.35, 1.0, nl);
  float fill = max(dot(N, F), 0.0);
  float sky = 0.5 + 0.5 * N.y;
  float face = clamp(N.z, 0.0, 1.0);
  float diff = mix(0.26, 0.36, sky) * (0.8 + 0.2 * face) + 0.5 * key + 0.16 * fill;
  vec3 base = c * mix(vec3(0.86, 0.92, 1.04), vec3(1.0), key);
  base = mix(base, base * base * 1.6, 0.18 * (1.0 - key));
  float nh = max(dot(N, normalize(L + vec3(0.0, 0.0, 1.0))), 0.0);
  float sheen = (0.09 * pow(nh, 24.0) + 0.06 * pow(nh, 5.0)) * smoothstep(-0.05, 0.25, nl);
  float rim = pow(1.0 - face, 3.0) * 0.05 * sky;
  vec3 col = base * diff + mix(vec3(1.0), c, 0.45) * (sheen + rim);
  float d = smoothstep(0.0, 1.0, depth01());
  col = mix(col, vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), 0.22 * d) * (1.04 - 0.2 * d);
  float m = max(max(col.r, col.g), col.b);
  if (m > 0.8) col *= (0.8 + 0.2 * (1.0 - exp((0.8 - m) * 5.0))) / m;
  return col;
}
// Light theme: three clear face tones, lifted toward white, far faces fade to paper.
vec3 drafting(vec3 c, vec3 n) {
  float kd = max(0.0, dot(n, normalize(u_light + vec3(-0.04, 0.23, -0.30))));
  float sh = 0.57 + 0.39 * kd + 0.04 * abs(n.z);
  c = mix(c, vec3(1.0), 0.16) * sh;
  return mix(c, vec3(0.965, 0.97, 0.975), 0.4 * smoothstep(0.3, 1.0, depth01()));
}
vec4 look(vec3 c, float lambert) {
  float a = u_color.a;
  if (u_shade > 2.5) {
    if (u_dark < 0.5 && a < 0.99 && u_useRamp < 0.5) a *= 1.0 - 0.7 * smoothstep(0.28, 1.0, depth01());
  } else if (u_shade > 0.5) {
    vec3 n = normalize(cross(dFdx(v_view), dFdy(v_view)));
    if (u_shade < 1.5) c *= lambert + (1.0 - lambert) * abs(dot(n, u_light));
    else if (u_useRamp < 0.5) c = u_dark > 0.5 ? satin(c, n) : drafting(c, n);
  }
  return vec4(c, a);
}`;

// Indexed mesh pass: lines, face outlines and shaded faces.
// u_comp picks the coloured quantity: 0 |u|, 1..3 a signed component, 4 the a_scalar attribute.
export const MESH_VS = `#version 300 es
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
  float v = u_comp == 0 ? length(a_disp) : u_comp == 1 ? a_disp.x : u_comp == 2 ? a_disp.y : u_comp == 3 ? a_disp.z : a_scalar;
  v_t = (v - u_range.x) / max(1e-30, u_range.y - u_range.x);
  v_view = u_view * p;
  v_world = p;
  gl_Position = u_mvp * vec4(p, 1.0);
  gl_Position.xy += u_px * 2.0 / u_vp * gl_Position.w;
}`;

export const MESH_FS = `#version 300 es
precision highp float;
in float v_t;
in vec3 v_view;
uniform sampler2D u_ramp;
uniform vec4 u_color;
uniform float u_useRamp;
uniform float u_rampMix;
uniform float u_dim;
out vec4 o;
${CLIP}
${LOOK}
void main() {
  clipTest();
  vec3 c = u_color.rgb;
  if (u_useRamp > 0.5) {
    float t = clamp(v_t, 0.0, 1.0) * ${(RAMP_N - 1) / RAMP_N} + ${0.5 / RAMP_N};
    c = mix(texture(u_ramp, vec2(t, 0.5)).rgb, u_color.rgb, u_rampMix);
  }
  vec4 l = look(c, 0.45);
  o = vec4(l.rgb * u_dim, l.a);
}`;

// Point sprites. Shapes: 0 square, 1 fixed, 2 pinned, 3 roller, 4 rotation-only,
// 5 ring, 6 diamond, 7 disc. Support glyphs put their apex on the node.
export const POINT_VS = `#version 300 es
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_disp;
uniform mat4 u_mvp;
uniform float u_scale;
uniform float u_size;
out vec3 v_world;
void main() {
  vec3 p = a_pos + u_scale * a_disp;
  v_world = p;
  gl_Position = u_mvp * vec4(p, 1.0);
  gl_PointSize = u_size;
}`;

export const POINT_FS = `#version 300 es
precision highp float;
uniform vec4 u_color;
uniform vec4 u_fill;
uniform int u_shape;
uniform float u_size;
uniform float u_ring;
out vec4 o;
${CLIP}
float tri(vec2 p, float top, float bottom, float slope) {
  // signed inside distance (in sprite units) to an apex-up triangle with apex at (0.5, top)
  float y = p.y - top, hw = slope * y, dx = abs(p.x - 0.5);
  return min(min(hw - dx, bottom - p.y), y);
}
void main() {
  clipTest();
  vec2 p = gl_PointCoord;
  float px = 1.0 / u_size;
  float line = 1.2 * px;
  if (u_shape == 0) { o = u_color; return; }
  if (u_shape == 7) { if (length(p - 0.5) > 0.5) discard; o = u_color; return; }
  if (u_shape == 5) {
    float r = length(p - 0.5);
    if (r > 0.5 || r < 0.5 - u_ring * px) discard;
    o = u_color;
    return;
  }
  if (u_shape == 6) {
    float d = abs(p.x - 0.5) + abs(p.y - 0.5);
    if (d > 0.5) discard;
    o = d > 0.5 - 1.5 * px ? u_color : u_fill;
    return;
  }
  if (u_shape == 4) {
    vec2 q = abs(p - vec2(0.5, 0.72));
    float m = max(q.x, q.y);
    if (m > 0.16 || m < 0.16 - line) discard;
    o = u_color;
    return;
  }
  // supports: triangle from the node (sprite centre) down to 0.78
  float d = tri(p, 0.5, 0.78, 0.62);
  if (u_shape == 1) {
    // fixed: solid triangle over a base bar with hatching
    bool bar = p.y > 0.8 && p.y < 0.84 + px && abs(p.x - 0.5) < 0.3;
    bool hatch = p.y >= 0.84 && p.y < 0.95 && abs(p.x - 0.5) < 0.3 && mod((p.x + p.y) * u_size, 4.0) < 1.4;
    if (d >= 0.0) { o = d < line ? u_color : vec4(u_color.rgb, 0.85); return; }
    if (bar || hatch) { o = u_color; return; }
    discard;
  }
  if (u_shape == 2) {
    // pinned: open triangle on a base line
    bool bar = p.y > 0.8 && p.y < 0.82 + px && abs(p.x - 0.5) < 0.3;
    if (d >= 0.0) { o = d < line ? u_color : u_fill; return; }
    if (bar) { o = u_color; return; }
    discard;
  }
  // roller: open triangle on two wheels
  if (d >= 0.0) { o = d < line ? u_color : u_fill; return; }
  float w1 = length(p - vec2(0.38, 0.87)), w2 = length(p - vec2(0.62, 0.87));
  float wr = 0.065;
  if (abs(w1 - wr) < 0.7 * line || abs(w2 - wr) < 0.7 * line) { o = u_color; return; }
  discard;
}`;

// ID pass: de-indexed vertices carry a node index (positions come from textures)
// and a packed id: kind << 24 | (index + 1). Kind 1 is an element, 2 a node.
export const ID_VS = `#version 300 es
layout(location = 0) in uint a_node;
layout(location = 1) in uint a_id;
uniform highp sampler2D u_posTex;
uniform highp sampler2D u_dispTex;
uniform mat4 u_mvp;
uniform float u_scale;
uniform float u_size;
uniform int u_texW;
flat out uint v_id;
out vec3 v_world;
void main() {
  ivec2 c = ivec2(int(a_node) % u_texW, int(a_node) / u_texW);
  vec3 p = texelFetch(u_posTex, c, 0).xyz + u_scale * texelFetch(u_dispTex, c, 0).xyz;
  v_id = a_id;
  v_world = p;
  gl_Position = u_mvp * vec4(p, 1.0);
  gl_PointSize = u_size;
}`;

export const ID_FS = `#version 300 es
precision highp float;
flat in uint v_id;
out vec4 o;
${CLIP}
void main() {
  clipTest();
  o = vec4(float(v_id & 255u), float((v_id >> 8) & 255u), float((v_id >> 16) & 255u), float(v_id >> 24)) / 255.0;
}`;

// Solid members, drawn instanced: a shared template mesh per profile (or the
// shell slab) placed on each element's deformed nodes. See solids.ts.
export const SOLID_VS = `#version 300 es
layout(location = 0) in vec4 a_tpl;
layout(location = 1) in vec4 a_tcol;
layout(location = 2) in uvec4 a_nodes;
layout(location = 3) in vec4 a_extra;
layout(location = 4) in uint a_id;
layout(location = 5) in vec4 a_icol;
uniform highp sampler2D u_posTex;
uniform highp sampler2D u_dispTex;
uniform highp sampler2D u_scalarTex;
uniform int u_texW;
uniform mat4 u_mvp;
uniform mat3 u_view;
uniform float u_scale;
uniform int u_comp;
uniform vec2 u_range;
uniform float u_size;
out float v_t;
out vec3 v_view;
out vec3 v_world;
out vec3 v_col;
flat out uint v_id;
ivec2 tc(uint i) { return ivec2(int(i) % u_texW, int(i) / u_texW); }
vec3 node(uint i) {
  ivec2 c = tc(i);
  return texelFetch(u_posTex, c, 0).xyz + u_scale * texelFetch(u_dispTex, c, 0).xyz;
}
float value(uint i) {
  ivec2 c = tc(i);
  if (u_comp == 4) return texelFetch(u_scalarTex, c, 0).r;
  vec3 d = texelFetch(u_dispTex, c, 0).xyz;
  return u_comp == 0 ? length(d) : u_comp == 1 ? d.x : u_comp == 2 ? d.y : d.z;
}
void main() {
  vec3 p;
  float v;
  if (a_tpl.w < 0.5) {
    vec3 a = node(a_nodes.x), b = node(a_nodes.y);
    vec3 x = b - a;
    float L = length(x);
    x = L > 0.0 ? x / L : vec3(1.0, 0.0, 0.0);
    vec3 y = cross(a_extra.xyz, x);
    if (dot(y, y) < 1e-12) y = cross(abs(x.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), x);
    y = normalize(y);
    vec3 z = cross(x, y);
    p = mix(a, b, a_tpl.z) + a_tpl.x * y + a_tpl.y * z;
    v = mix(value(a_nodes.x), value(a_nodes.y), a_tpl.z);
  } else {
    vec3 q0 = node(a_nodes.x), q1 = node(a_nodes.y), q2 = node(a_nodes.z), q3 = node(a_nodes.w);
    vec3 n = a_nodes.w == a_nodes.z ? cross(q1 - q0, q2 - q0) : cross(q2 - q0, q3 - q1);
    n = dot(n, n) > 0.0 ? normalize(n) : vec3(0.0, 0.0, 1.0);
    int k = int(a_tpl.x + 0.5);
    vec3 q = k == 0 ? q0 : k == 1 ? q1 : k == 2 ? q2 : q3;
    uint i = k == 0 ? a_nodes.x : k == 1 ? a_nodes.y : k == 2 ? a_nodes.z : a_nodes.w;
    p = q + a_tpl.y * 0.5 * a_extra.w * n;
    v = value(i);
  }
  v_t = (v - u_range.x) / max(1e-30, u_range.y - u_range.x);
  v_col = a_icol.a > 0.75 ? a_icol.rgb : a_tcol.a > 0.5 ? a_tcol.rgb : a_icol.rgb;
  v_id = a_id;
  v_view = u_view * p;
  v_world = p;
  gl_Position = u_mvp * vec4(p, 1.0);
  gl_PointSize = u_size;
}`;

export const SOLID_FS = `#version 300 es
precision highp float;
in float v_t;
in vec3 v_view;
in vec3 v_col;
uniform sampler2D u_ramp;
uniform vec4 u_color;
uniform float u_override;
uniform float u_useRamp;
uniform float u_dim;
out vec4 o;
${CLIP}
${LOOK}
void main() {
  clipTest();
  vec3 c = u_override > 0.5 ? u_color.rgb : v_col;
  if (u_useRamp > 0.5) {
    float t = clamp(v_t, 0.0, 1.0) * ${(RAMP_N - 1) / RAMP_N} + ${0.5 / RAMP_N};
    c = texture(u_ramp, vec2(t, 0.5)).rgb;
  }
  vec4 l = look(c, 0.4);
  o = vec4(l.rgb * u_dim, l.a);
}`;
