#version 300 es
// Solid members, drawn instanced: a shared template mesh per profile (or the
// shell slab) placed on each element's deformed nodes. See solids.ts.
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
  if (u_comp == 4)
    return texelFetch(u_scalarTex, c, 0).r;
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
    if (dot(y, y) < 1e-12)
      y = cross(abs(x.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), x);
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
}
