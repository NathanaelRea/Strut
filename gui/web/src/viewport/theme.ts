// Viewport colours from the CSS tokens (read with getComputedStyle, so theme
// subtrees work). Also the two colour ramps: sequential from --ramp-0..4, and a
// diverging one for signed components from --div-neg, --div-mid and --div-pos.

/** "#rrggbb" or "rgb[a](r, g, b[, a])" to [r, g, b, a] in 0..1. */
export function parseColor(s) {
  let m = /^#([0-9a-f]{6})$/i.exec(s);
  if (m) {
    const n = parseInt(m[1], 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, 1];
  }
  m = /^#([0-9a-f]{3})$/i.exec(s);
  if (m) return [...m[1]].map((h) => parseInt(h + h, 16) / 255).concat(1);
  m = /^rgba?\(([^)]+)\)$/i.exec(s);
  if (m) {
    const p = m[1]
      .split(/[\s,/]+/)
      .filter(Boolean)
      .map(Number);
    return [p[0] / 255, p[1] / 255, p[2] / 255, p.length > 3 ? p[3] : 1];
  }
  return [0.5, 0.5, 0.5, 1];
}

export const css = (c) =>
  `rgb(${c
    .slice(0, 3)
    .map((x) => Math.round(x * 255))
    .join(",")})`;
const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);

/** Sample stops (0..1 rgb) at t in [0, 1]. */
export function sample(stops, t) {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  return mix(stops[i], stops[i + 1], x - i);
}

export function readTheme(el) {
  const cs = getComputedStyle(el);
  const v = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  const col = (name, fb) => parseColor(v(name, fb));
  const seq = [0, 1, 2, 3, 4].map((k) => col(`--ramp-${k}`, "#888888").slice(0, 3));
  // Diverging ramp from the --div-* tokens; the centre is a neutral that still reads as a line on the background.
  const neg = col("--div-neg", "#2a78d6").slice(0, 3),
    pos = col("--div-pos", "#e34948").slice(0, 3);
  const mid = cs.getPropertyValue("--div-mid").trim()
    ? col("--div-mid", "#888888").slice(0, 3)
    : mix(col("--vp-model", "#39434e").slice(0, 3), col("--vp-bg", "#ffffff").slice(0, 3), 0.45);
  const div = [neg, mix(neg, mid, 0.55), mid, mix(pos, mid, 0.55), pos];
  return {
    dark: v("--is-dark", "0") === "1",
    bg: col("--vp-bg", "#ffffff"),
    model: col("--vp-model", "#333333"),
    face: col("--vp-face", "#c8d0d8"),
    faceEdge: col("--vp-face-edge", "#8a96a3"),
    undeformed: col("--vp-undeformed", "rgba(0,0,0,.15)"),
    node: col("--vp-node", "#333333"),
    marker: col("--vp-marker", "#aa5500"),
    support: col("--vp-support", "#22aa77"),
    select: col("--vp-select", "#ee0000"),
    hover: col("--vp-hover", "#ee9900"),
    text: v("--vp-text", "#333"),
    textRgb: col("--vp-text", "#333333"),
    bgCss: v("--vp-bg", "#ffffff"),
    selectCss: v("--vp-select", "#ee0000"),
    hoverCss: v("--vp-hover", "#ee9900"),
    axes: [v("--axis-x", "#d33"), v("--axis-y", "#3a3"), v("--axis-z", "#36d")],
    line: v("--line", "#ccc"),
    cubeFill: v("--panel-2", "#f5f6f8"),
    cubeLine: v("--line-strong", "#c3c8cf"),
    cubeText: v("--fg-2", "#444c56"),
    hoverFill: v("--accent-soft", "#e5eefc"),
    hoverText: v("--accent-text", "#1d58bf"),
    font: v("--font", "system-ui, sans-serif"),
    mono: v("--mono", "monospace"),
    seq,
    div,
  };
}

/** RGBA8 ramp texture data with n samples. */
export function rampBytes(stops, n) {
  const data = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const c = sample(stops, i / (n - 1));
    data.set([c[0] * 255, c[1] * 255, c[2] * 255, 255], 4 * i);
  }
  return data;
}

/** CSS linear-gradient stops for a ramp, bottom (low) to top (high). */
export const gradientCss = (stops) =>
  `linear-gradient(to top, ${stops.map((s, i) => `${css(s)} ${(i / (stops.length - 1)) * 100}%`).join(", ")})`;
