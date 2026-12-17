#version 300 es
precision highp float;
uniform vec4 u_color;
uniform vec4 u_fill;
uniform int u_shape;
uniform float u_size;
uniform float u_ring;
out vec4 o;
#include "clip.glsl"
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
  if (u_shape == 0) {
    o = u_color;
    return;
  }
  if (u_shape == 7) {
    if (length(p - 0.5) > 0.5)
      discard;
    o = u_color;
    return;
  }
  if (u_shape == 5) {
    float r = length(p - 0.5);
    if (r > 0.5 || r < 0.5 - u_ring * px)
      discard;
    o = u_color;
    return;
  }
  if (u_shape == 6) {
    float d = abs(p.x - 0.5) + abs(p.y - 0.5);
    if (d > 0.5)
      discard;
    o = d > 0.5 - 1.5 * px ? u_color : u_fill;
    return;
  }
  if (u_shape == 4) {
    vec2 q = abs(p - vec2(0.5, 0.72));
    float m = max(q.x, q.y);
    if (m > 0.16 || m < 0.16 - line)
      discard;
    o = u_color;
    return;
  }
  // supports: triangle from the node (sprite centre) down to 0.78
  float d = tri(p, 0.5, 0.78, 0.62);
  if (u_shape == 1) {
    // fixed: solid triangle over a base bar with hatching
    bool bar = p.y > 0.8 && p.y < 0.84 + px && abs(p.x - 0.5) < 0.3;
    bool hatch =
        p.y >= 0.84 && p.y < 0.95 && abs(p.x - 0.5) < 0.3 && mod((p.x + p.y) * u_size, 4.0) < 1.4;
    if (d >= 0.0) {
      o = d < line ? u_color : vec4(u_color.rgb, 0.85);
      return;
    }
    if (bar || hatch) {
      o = u_color;
      return;
    }
    discard;
  }
  if (u_shape == 2) {
    // pinned: open triangle on a base line
    bool bar = p.y > 0.8 && p.y < 0.82 + px && abs(p.x - 0.5) < 0.3;
    if (d >= 0.0) {
      o = d < line ? u_color : u_fill;
      return;
    }
    if (bar) {
      o = u_color;
      return;
    }
    discard;
  }
  // roller: open triangle on two wheels
  if (d >= 0.0) {
    o = d < line ? u_color : u_fill;
    return;
  }
  float w1 = length(p - vec2(0.38, 0.87)), w2 = length(p - vec2(0.62, 0.87));
  float wr = 0.065;
  if (abs(w1 - wr) < 0.7 * line || abs(w2 - wr) < 0.7 * line) {
    o = u_color;
    return;
  }
  discard;
}
