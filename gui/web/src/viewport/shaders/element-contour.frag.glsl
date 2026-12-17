#version 300 es
precision highp float;

#ifdef SMOOTH_CONTOUR
in float value;
#else
flat in float value;
#endif
flat in float missing;
flat in int isEdge;
in vec3 position;

uniform vec4 clip;
uniform vec2 range;
uniform highp sampler2D ramp;

out vec4 color;

void main() {
  if (dot(position, clip.xyz) > clip.w)
    discard;
  color = missing > .5
              ? vec4(.53, .54, .56, 1.)
              : texture(ramp,
                        vec2(clamp((value - range.x) / max(1e-16, range.y - range.x), 0., 1.), .5));
  if (isEdge == 1)
    color.rgb = mix(color.rgb, vec3(.045, .07, .1), .72);
}
