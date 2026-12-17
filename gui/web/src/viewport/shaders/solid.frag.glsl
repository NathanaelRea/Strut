#version 300 es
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
#include "clip.glsl"
#include "surface.glsl"
void main() {
  clipTest();
  vec3 c = u_override > 0.5 ? u_color.rgb : v_col;
  if (u_useRamp > 0.5) {
    float t = rampCoordinate(v_t);
    c = texture(u_ramp, vec2(t, 0.5)).rgb;
  }
  vec4 l = shadeSurface(c, 0.4);
  o = vec4(l.rgb * u_dim, l.a);
}
