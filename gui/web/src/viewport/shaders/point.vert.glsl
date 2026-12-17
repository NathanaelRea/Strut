#version 300 es
// Point sprites. Shapes: 0 square, 1 fixed, 2 pinned, 3 roller, 4 rotation-only,
// 5 ring, 6 diamond, 7 disc. Support glyphs put their apex on the node.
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
}
