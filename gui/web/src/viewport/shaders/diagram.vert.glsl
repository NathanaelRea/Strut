#version 300 es
// One instance per visible recorded member. The static attributes carry the two
// layout offsets so mixed element formulations can share a single force texture.
precision highp float;
precision highp int;

layout(location = 0) in vec3 a;
layout(location = 1) in vec3 b;
layout(location = 2) in vec3 axis;
layout(location = 3) in vec2 offsets;

uniform mat4 mvp;
uniform highp sampler2D lowRow, highRow;
uniform int width, samples;
uniform bool envelope, outline;
uniform float scale;

out float value;
flat out float amplitude;
out vec3 position;

float atOffset(highp sampler2D row, float offset) {
  int k = int(offset);
  return texelFetch(row, ivec2(k % width, k / width), 0).r;
}

void main() {
  if (samples > 1) {
    int station = outline ? gl_VertexID : gl_VertexID / 2;
    float offset = offsets.x + float(station);
    float high = atOffset(highRow, offset), low = envelope ? atOffset(lowRow, offset) : 0.;
    value = outline || gl_VertexID % 2 == 1 ? high : low;
    amplitude = 1.;
    position = mix(a, b, float(station) / float(samples - 1)) + axis * value * scale;
    gl_Position = mvp * vec4(position, 1.);
    gl_Position.z -= 0.00002 * gl_Position.w;
    return;
  }
  vec2 low = vec2(-atOffset(highRow, offsets.x), atOffset(lowRow, offsets.y));
  vec2 high = vec2(-atOffset(lowRow, offsets.x), atOffset(highRow, offsets.y));
  amplitude = max(max(abs(high.x), abs(high.y)), max(abs(low.x), abs(low.y)));
  if (!envelope)
    low = vec2(0.);
  int k = gl_VertexID;
  // A middle station at the zero crossing keeps opposite-sign lobes separate.
  float mid = !envelope && high.x * high.y < 0. ? high.x / (high.x - high.y) : .5;
  float t = outline ? float(int(k == 1 || k == 2 || k == 6 || k == 7))
            : k < 2 ? 0.
            : k < 4 ? mid
                    : 1.;
  if (outline && !envelope && (k == 2 || k == 3))
    t = 0.;
  bool top = outline ? k < 2 || k == 4 || k == 6 : (k % 2 == 1);
  value = mix(top ? high.x : low.x, top ? high.y : low.y, t);
  position = mix(a, b, t) + axis * value * scale;
  gl_Position = mvp * vec4(position, 1.);
  gl_Position.z -= 0.00002 * gl_Position.w;
}
