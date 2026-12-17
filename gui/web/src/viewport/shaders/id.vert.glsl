#version 300 es
// ID pass: de-indexed vertices carry a node index (positions come from textures)
// and a packed id: kind << 24 | (index + 1). Kind 1 is an element, 2 a node.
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
}
