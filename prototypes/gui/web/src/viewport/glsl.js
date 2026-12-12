// GLSL ES 3.00 sources for the WebGL2 renderer.
// Every pass discards fragments on the far side of the section plane u_clip
// (normal xyz, offset w; a zero normal disables it) in model-local coordinates.

export const RAMP_N = 64;

const CLIP = `
uniform vec4 u_clip;
in vec3 v_world;
void clipTest() { if (dot(u_clip.xyz, v_world) > u_clip.w) discard; }`;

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
uniform float u_shade;
uniform vec3 u_light;
out vec4 o;
${CLIP}
void main() {
  clipTest();
  vec3 c = u_color.rgb;
  if (u_useRamp > 0.5) {
    float t = clamp(v_t, 0.0, 1.0) * ${(RAMP_N - 1) / RAMP_N} + ${0.5 / RAMP_N};
    c = mix(texture(u_ramp, vec2(t, 0.5)).rgb, u_color.rgb, u_rampMix);
  }
  if (u_shade > 0.5) {
    vec3 n = normalize(cross(dFdx(v_view), dFdy(v_view)));
    c *= 0.45 + 0.55 * abs(dot(n, u_light));
  }
  o = vec4(c * u_dim, u_color.a);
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
