#version 300 es
precision highp float;
flat in uint v_id;
out vec4 o;
#include "clip.glsl"
void main() {
  clipTest();
  o = vec4(float(v_id & 255u), float((v_id >> 8) & 255u), float((v_id >> 16) & 255u),
           float(v_id >> 24)) /
      255.0;
}
