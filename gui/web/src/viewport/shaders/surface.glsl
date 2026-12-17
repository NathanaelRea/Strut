uniform int u_shade;
uniform float u_dark;
uniform vec3 u_light;
uniform vec2 u_focus;
// 0 near, 1 far, about the orbit target; u_focus = (target view depth, zoom / height).
float depth01() { return clamp(0.5 + (u_focus.x - v_view.z) * u_focus.y, 0.0, 1.0); }
// Dark theme: wrapped key, opposite fill, hemisphere ambient, cool shadows and a satin sheen.
// Screen derivatives already orient the normal toward the eye. In perspective,
// flipping by view-space Z makes grazing faces alternate between light and shadow.
vec3 satin(vec3 c, vec3 N) {
  vec3 L = normalize(u_light);
  vec3 F = normalize(vec3(-L.x, -0.25 * L.y, 0.8));
  float nl = dot(N, L);
  float key = smoothstep(-0.35, 1.0, nl);
  float fill = max(dot(N, F), 0.0);
  float sky = 0.5 + 0.5 * N.y;
  float face = clamp(N.z, 0.0, 1.0);
  float diff = mix(0.26, 0.36, sky) * (0.8 + 0.2 * face) + 0.5 * key + 0.16 * fill;
  vec3 base = c * mix(vec3(0.86, 0.92, 1.04), vec3(1.0), key);
  base = mix(base, base * base * 1.6, 0.18 * (1.0 - key));
  float nh = max(dot(N, normalize(L + vec3(0.0, 0.0, 1.0))), 0.0);
  float sheen = (0.09 * pow(nh, 24.0) + 0.06 * pow(nh, 5.0)) * smoothstep(-0.05, 0.25, nl);
  float rim = pow(1.0 - face, 3.0) * 0.05 * sky;
  vec3 col = base * diff + mix(vec3(1.0), c, 0.45) * (sheen + rim);
  float d = smoothstep(0.0, 1.0, depth01());
  col = mix(col, vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), 0.22 * d) * (1.04 - 0.2 * d);
  float m = max(max(col.r, col.g), col.b);
  if (m > 0.8)
    col *= (0.8 + 0.2 * (1.0 - exp((0.8 - m) * 5.0))) / m;
  return col;
}
// Light theme: three clear face tones, lifted toward white, far faces fade to paper.
vec3 drafting(vec3 c, vec3 n) {
  float kd = max(0.0, dot(n, normalize(u_light + vec3(-0.04, 0.23, -0.30))));
  float sh = 0.57 + 0.39 * kd + 0.04 * abs(n.z);
  c = mix(c, vec3(1.0), 0.16) * sh;
  return mix(c, vec3(0.965, 0.97, 0.975), 0.4 * smoothstep(0.3, 1.0, depth01()));
}
vec4 shadeSurface(vec3 c, float lambert) {
  float a = u_color.a;
  if (u_shade == RECEDE) {
    if (u_dark < 0.5 && a < 0.99 && u_useRamp < 0.5)
      a *= 1.0 - 0.7 * smoothstep(0.28, 1.0, depth01());
  } else if (u_shade != FLAT) {
    vec3 n = normalize(cross(dFdx(v_view), dFdy(v_view)));
    if (u_shade == LIT)
      c *= lambert + (1.0 - lambert) * abs(dot(n, u_light));
    else if (u_shade == STUDIO && u_useRamp < 0.5)
      c = u_dark > 0.5 ? satin(c, n) : drafting(c, n);
  }
  return vec4(c, a);
}

// Sample at texel centres, including both ends of the ramp.
float rampCoordinate(float value) {
  float size = float(textureSize(u_ramp, 0).x);
  return (clamp(value, 0.0, 1.0) * (size - 1.0) + 0.5) / size;
}
