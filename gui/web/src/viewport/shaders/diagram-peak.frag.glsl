#version 300 es
// RGBA32UI is colour-renderable in core WebGL2. Each pass keeps the largest
// absolute float (the unsigned bits are ordered for nonnegative IEEE floats)
// and its member/end/bound index. Only the final four integers cross to JS.
precision highp float;
precision highp int;

uniform highp usampler2D source;
uniform highp sampler2D lo, hi;
uniform int first, metric, n, sourceWidth, rowWidth, targetWidth;

layout(location = 0) out uvec4 result;

void main() {
  int index = int(gl_FragCoord.x) + int(gl_FragCoord.y) * targetWidth;
  uvec4 best = uvec4(0);
  for (int i = 0; i < 16; i++) {
    int k = index * 16 + i;
    if (k >= n)
      break;
    uvec4 v = texelFetch(source, ivec2(k % sourceWidth, k / sourceWidth), 0);
    if (first != 0) {
      uint off = v.x;
      ivec2 at = ivec2(int(off) % rowWidth, int(off) / rowWidth);
      float a = texelFetch(lo, at, 0).r, b = texelFetch(hi, at, 0).r;
      bool low = abs(a) > abs(b);
      float f = low ? a : b;
      uint bits = floatBitsToUint(f);
      uint ordered = (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
      uint score = metric == 2   ? ~ordered
                   : metric == 3 ? ordered
                   : metric == 4 ? ~floatBitsToUint(abs(f))
                                 : floatBitsToUint(abs(f));
      v = uvec4(score, uint(k), low ? 1u : 0u, bits);
    }
    if (i == 0 || v.x > best.x)
      best = v;
  }
  result = best;
}
