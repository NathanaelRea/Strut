import type { Geometry } from "../../contract.js";
// Floor levels of a building-like model, for the height profile. Pure; cached per geometry.
//
// Rule (shown in the UI): nodes whose elevations differ by at most 0.1 % of the model height
// share a level. A level is a floor when at least MIN_FLOOR nodes on it are joined by
// horizontal two-node members (beams), so shell-only half storeys, mid-height column nodes and
// soil layers do not count. The base is the level holding the lowest supports. The model is
// building-like when there are at least two floors above the base.

const cache = new WeakMap();
const SAMPLE = 16;

export const LEVEL_RULE =
  "A level is an elevation (within 0.1 % of the height) where at least 3 nodes " +
  "(2 in 2D) are joined by horizontal beams, plus the support level. Building-like means 2 or more floors above it.";

export function detectLevels(g: Geometry) {
  if (!g) return { ok: false, reason: "No model is open." };
  if (!cache.has(g)) cache.set(g, compute(g));
  return cache.get(g);
}

function compute(g: Geometry) {
  const n = g.nodeIds.length,
    c = g.coords;
  if (n < 3) return { ok: false, reason: "The model has too few nodes for a height profile." };
  const min = [Infinity, Infinity, Infinity],
    max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++)
    for (let k = 0; k < 3; k++) {
      const v = c[3 * i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  const index = new Map(g.nodeIds.map((t, i) => [t, i] as const));
  const fixedIdx = g.fixed.map((f) => index.get(f.node)).filter((i) => i != null);
  let up = g.ndm === 2 ? 1 : 2;
  if (g.ndm === 3 && fixedIdx.length > 1) {
    // A Y-up 3D model has all its supports on one y plane but spread in z.
    const spread = (k) => {
      let a = Infinity,
        b = -Infinity;
      for (const i of fixedIdx) {
        a = Math.min(a, c[3 * i + k]);
        b = Math.max(b, c[3 * i + k]);
      }
      return b - a;
    };
    if (spread(1) <= 1e-9 * (max[1] - min[1] + 1) && spread(2) > 0 && max[1] - min[1] > 0) up = 1;
  }
  const horiz = g.ndm === 2 ? [0] : up === 2 ? [0, 1] : [0, 2];
  const height = max[up] - min[up];
  if (!(height > 0))
    return { ok: false, up, horiz, reason: "The model is flat: every node is at the same elevation." };
  const tol = 1e-3 * height;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => c[3 * a + up] - c[3 * b + up]);
  const levelOf = new Int32Array(n);
  const clusters = [];
  for (const i of order) {
    const z = c[3 * i + up];
    let last = clusters[clusters.length - 1];
    if (!last || z - last.top > tol) clusters.push((last = { z: 0, top: z, nodes: [] }));
    last.top = z;
    last.nodes.push(i);
    levelOf[i] = clusters.length - 1;
  }
  for (const cl of clusters) cl.z = cl.nodes.reduce((s, i) => s + c[3 * i + up], 0) / cl.nodes.length;
  // Nodes joined by horizontal two-node members, per cluster.
  const beamNodes = clusters.map(() => new Set<number>());
  for (const e of g.elements) {
    if (e.nodes.length !== 2) continue;
    const a = index.get(e.nodes[0]),
      b = index.get(e.nodes[1]);
    if (a == null || b == null || a === b || levelOf[a] !== levelOf[b]) continue;
    const dx = c[3 * a] - c[3 * b],
      dy = c[3 * a + 1] - c[3 * b + 1],
      dz = c[3 * a + 2] - c[3 * b + 2];
    if (Math.hypot(dx, dy, dz) <= tol) continue;
    beamNodes[levelOf[a]].add(a).add(b);
  }
  const need = g.ndm === 2 ? 2 : 3;
  let base = -1;
  for (const i of fixedIdx) if (base < 0 || levelOf[i] < base) base = levelOf[i];
  if (base < 0)
    return { ok: false, up, horiz, reason: "The model has no supports, so there is no base level." };
  const picked = [];
  clusters.forEach((cl, k) => {
    if (k === base || (k > base && beamNodes[k].size >= need)) picked.push(k);
  });
  const floors = picked.length - 1;
  if (floors < 2) {
    return {
      ok: false,
      up,
      horiz,
      reason:
        floors === 1
          ? "Only one floor found above the supports: a height profile needs two or more storeys."
          : "No floors found: no elevation above the supports has 3 or more nodes joined by horizontal beams.",
    };
  }
  const levels = picked.map((k, j) => {
    const cl = clusters[k];
    const nodes = Int32Array.from(cl.nodes);
    // Representative node: nearest the plan centroid. Samples: spread evenly over the level.
    const cen = horiz.map((h) => cl.nodes.reduce((s, i) => s + c[3 * i + h], 0) / cl.nodes.length);
    let rep = nodes[0],
      best = Infinity;
    for (const i of nodes) {
      const d = horiz.reduce((s, h, q) => s + (c[3 * i + h] - cen[q]) ** 2, 0);
      if (d < best) {
        best = d;
        rep = i;
      }
    }
    const step = Math.max(1, Math.floor(nodes.length / SAMPLE));
    const sample = [];
    for (let i = 0; i < nodes.length && sample.length < SAMPLE; i += step) sample.push(nodes[i]);
    return { index: j, z: cl.z, nodes, rep, sample: Int32Array.from(sample) };
  });
  return { ok: true, up, horiz, levels, height, base: levels[0].z };
}

/** Per-level peak displacement in each horizontal direction from the 4N envelope. */
export function envelopeProfile(info, env) {
  return info.levels.map((lv) =>
    info.horiz.map((h) => {
      let m = 0;
      for (const i of lv.nodes) {
        const v = env[4 * i + h];
        if (v > m) m = v;
      }
      return m;
    }),
  );
}

/** Drift ratio per storey (level k over k - 1) from per-level displacements u[k][dir]. */
export function driftsFrom(info, u) {
  const out = [];
  for (let k = 1; k < info.levels.length; k++) {
    const h = info.levels[k].z - info.levels[k - 1].z;
    out.push(u[k].map((v, d) => (v - u[k - 1][d]) / h));
  }
  return out;
}

/** Per-level mean horizontal displacement of the sample nodes in a 3N frame. O(levels). */
export function frameProfile(info, disp) {
  return info.levels.map((lv) =>
    info.horiz.map((h) => {
      let s = 0;
      for (const i of lv.sample) s += disp[3 * i + h];
      return s / lv.sample.length;
    }),
  );
}
