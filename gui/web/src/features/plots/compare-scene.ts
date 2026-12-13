// Small Canvas 2D wireframe used by the comparison viewports. All three viewports share one
// camera and one deformation scale, so the baseline, current and difference views stay in step.

export type Camera = { yaw: number; pitch: number; zoom: number; panX: number; panY: number };
export const defaultCamera = (ndm: number): Camera =>
  ndm === 3
    ? { yaw: -0.6, pitch: 0.35, zoom: 1, panX: 0, panY: 0 }
    : { yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0 };

export type SceneGeometry = {
  ndm: number;
  nodeIds: ArrayLike<number>;
  coords: ArrayLike<number>;
  elements: { nodes: ArrayLike<number> }[];
};

export type Frame = { cx: number; cy: number; cz: number; radius: number };

/** Centre and bounding radius of a geometry. */
export function frameOf(g: SceneGeometry): Frame {
  const w = Math.max(1, Math.round(g.coords.length / Math.max(1, g.nodeIds.length)));
  const lo = [Infinity, Infinity, Infinity],
    hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < g.nodeIds.length; i++)
    for (let k = 0; k < 3; k++) {
      const v = k < w ? g.coords[i * w + k] : 0;
      if (v < lo[k]) lo[k] = v;
      if (v > hi[k]) hi[k] = v;
    }
  if (!Number.isFinite(lo[0])) return { cx: 0, cy: 0, cz: 0, radius: 1 };
  const radius = Math.max(1e-9, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
  return { cx: (lo[0] + hi[0]) / 2, cy: (lo[1] + hi[1]) / 2, cz: (lo[2] + hi[2]) / 2, radius };
}

// Sequential colour ramp (perceptually ordered, readable on light and dark panels).
const RAMP = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];
export function rampColor(t: number) {
  if (!Number.isFinite(t)) return "rgb(140,140,140)";
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x)),
    f = x - i;
  const c = RAMP[i].map((v, k) => Math.round(v + f * (RAMP[i + 1][k] - v)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
export const rampCSS = () =>
  `linear-gradient(to right, ${RAMP.map((c, i) => `rgb(${c.join(",")}) ${(i / (RAMP.length - 1)) * 100}%`).join(", ")})`;

export type Layer = {
  geometry: SceneGeometry;
  /** Displacements with the geometry's coordinate width per node, or null for the undeformed shape. */
  disp: ArrayLike<number> | null;
  /** Value per node for the colour ramp (NaN draws grey), or null for a flat colour. */
  values?: ArrayLike<number> | null;
  max?: number;
  color?: string;
  alpha?: number;
  lineWidth?: number;
};

/**
 * Draw layers into a canvas sized to its CSS box. scale multiplies displacements; frame fixes
 * the world box so every viewport frames the model the same way.
 */
export function drawScene(
  canvas: HTMLCanvasElement,
  layers: Layer[],
  { camera, frame, scale, background }: { camera: Camera; frame: Frame; scale: number; background: string },
) {
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(1, canvas.clientWidth),
    H = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, W, H);
  const cy = Math.cos(camera.yaw),
    sy = Math.sin(camera.yaw),
    cp = Math.cos(camera.pitch),
    sp = Math.sin(camera.pitch);
  const px = (camera.zoom * Math.min(W, H)) / (2.3 * frame.radius);
  const ox = W / 2 + camera.panX,
    oy = H / 2 + camera.panY;
  for (const layer of layers) {
    const g = layer.geometry;
    const n = g.nodeIds.length;
    const w = Math.max(1, Math.round(g.coords.length / Math.max(1, n)));
    const dw = w;
    const sx = new Float32Array(n),
      syy = new Float32Array(n);
    const three = g.ndm === 3;
    for (let i = 0; i < n; i++) {
      const at = (k: number) =>
        (k < w ? g.coords[i * w + k] : 0) +
        (layer.disp && k < dw ? (layer.disp[i * dw + k] || 0) * scale : 0);
      const x = at(0) - frame.cx,
        y = at(1) - frame.cy,
        z = at(2) - frame.cz;
      if (three) {
        const x1 = x * cy + y * sy;
        const depth = -x * sy + y * cy;
        sx[i] = ox + x1 * px;
        syy[i] = oy - (z * cp - depth * sp) * px;
      } else {
        sx[i] = ox + (x * Math.cos(camera.yaw) - y * Math.sin(camera.yaw)) * px;
        syy[i] = oy - (x * Math.sin(camera.yaw) + y * Math.cos(camera.yaw)) * px;
      }
    }
    const index = new Map<number, number>();
    for (let i = 0; i < n; i++) index.set(g.nodeIds[i], i);
    ctx.globalAlpha = layer.alpha ?? 1;
    ctx.lineWidth = layer.lineWidth ?? 1.5;
    ctx.lineCap = "round";
    const values = layer.values,
      max = layer.max && layer.max > 0 ? layer.max : 1;
    // Batch flat-coloured layers into one path; ramp-coloured segments are bucketed by colour.
    const buckets = new Map<string, Path2D>();
    const path = (color: string) => {
      let p = buckets.get(color);
      if (!p) buckets.set(color, (p = new Path2D()));
      return p;
    };
    const flat = layer.color ?? "#888";
    const segment = (a: number, b: number) => {
      // 25 colour steps keep the number of strokes small on large models.
      const color = values ? rampColor(Math.round(((values[a] + values[b]) / 2 / max) * 24) / 24) : flat;
      const p = path(color);
      p.moveTo(sx[a], syy[a]);
      p.lineTo(sx[b], syy[b]);
    };
    for (const e of g.elements) {
      const nodes = e.nodes;
      if (nodes.length < 2) continue;
      const idx: number[] = [];
      for (let k = 0; k < nodes.length; k++) {
        const i = index.get(nodes[k]);
        if (i != null) idx.push(i);
      }
      if (idx.length === 2) segment(idx[0], idx[1]);
      else if (idx.length > 2)
        for (let k = 0; k < idx.length; k++) segment(idx[k], idx[(k + 1) % idx.length]);
    }
    for (const [color, p] of buckets) {
      ctx.strokeStyle = color;
      ctx.stroke(p);
    }
    if (g.elements.length === 0 || n < 400) {
      for (let i = 0; i < n; i++) {
        ctx.fillStyle = values ? rampColor(values[i] / max) : flat;
        ctx.fillRect(sx[i] - 1.5, syy[i] - 1.5, 3, 3);
      }
    }
    ctx.globalAlpha = 1;
  }
}

/** Automatic deformation scale: the peak displacement draws as a tenth of the model size. */
export const autoScale = (frame: Frame, peak: number) =>
  peak > 0 && Number.isFinite(peak) ? (0.1 * 2 * frame.radius) / peak : 1;
