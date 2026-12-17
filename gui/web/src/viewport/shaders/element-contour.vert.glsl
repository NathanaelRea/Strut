#version 300 es
// Expand connectivity once per visible set. Each vertex addresses a node in
// the displacement texture and one component in the unmodified recorder row.
// Averaged shell contours (SMOOTH_CONTOUR) carry one value per element node
// and interpolate across the face.
precision highp float;

layout(location = 0) in vec3 pos;
layout(location = 1) in vec2 indices;

uniform mat4 mvp;
uniform highp sampler2D lowRow, highRow, displacements;
uniform int rowWidth, dispWidth;
uniform ivec2 edgeRange;
flat out int isEdge;
uniform float deform;
uniform bool absoluteValue;

out vec3 position;
#ifdef SMOOTH_CONTOUR
out float value;
#else
flat out float value;
#endif
flat out float missing;

void main() {
  isEdge = gl_VertexID >= edgeRange.x && gl_VertexID < edgeRange.y ? 1 : 0;
  int n = int(indices.x), k = max(0, int(indices.y));
  ivec2 texel = ivec2(k % rowWidth, k / rowWidth);
  float low = texelFetch(lowRow, texel, 0).r, high = texelFetch(highRow, texel, 0).r;
  value = abs(low) > abs(high) ? low : high;
  if (absoluteValue)
    value = abs(value);
  missing = indices.y < 0. ? 1. : 0.;
  position = pos + deform * texelFetch(displacements, ivec2(n % dispWidth, n / dispWidth), 0).xyz;
  gl_Position = mvp * vec4(position, 1.);
  gl_Position.z -= .00001 * gl_Position.w;
}
