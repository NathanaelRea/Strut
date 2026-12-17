#version 300 es
precision highp float;

in float value;
flat in float amplitude;
in vec3 position;

uniform vec4 clipPlane;
uniform bool outline;

out vec4 color;

void main() {
  if (amplitude == 0. || dot(position, clipPlane.xyz) > clipPlane.w)
    discard;
  color = vec4(value < 0. ? vec3(.90, .38, .15) : vec3(.07, .57, .74), outline ? .96 : .45);
}
