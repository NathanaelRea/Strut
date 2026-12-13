import type { Geometry, Script } from "../contract.js";

interface GeometryCache {
  profile: { axis: number; factor: number };
  bounds: { min: number[]; max: number[]; diag: number };
  types: [string, number][];
  index: Map<number, number>;
  elementIndex: Map<number, number>;
  adjacency: Map<number, number[]>;
}

const memo = new WeakMap<Geometry, Partial<GeometryCache>>();
function cached<K extends keyof GeometryCache>(
  obj: Geometry,
  key: K,
  fn: () => GeometryCache[K],
): GeometryCache[K] {
  let m = memo.get(obj);
  if (!m) memo.set(obj, (m = {}));
  const previous = m[key];
  if (previous !== undefined) return previous as GeometryCache[K];
  const value = fn();
  m[key] = value;
  return value;
}

/** Bounding box and diagonal of a geometry. */
export function bounds(g: Geometry) {
  return cached(g, "bounds", () => {
    const min = [Infinity, Infinity, Infinity],
      max = [-Infinity, -Infinity, -Infinity];
    const c = g.coords;
    for (let i = 0; i < c.length; i += 3)
      for (let k = 0; k < 3; k++) {
        if (c[i + k] < min[k]) min[k] = c[i + k];
        if (c[i + k] > max[k]) max[k] = c[i + k];
      }
    if (!c.length) return { min: [0, 0, 0], max: [1, 1, 1], diag: 1 };
    const diag = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 1;
    return { min, max, diag };
  });
}

export function typeCounts(g: Geometry) {
  return cached(g, "types", () => {
    const m = new Map<string, number>();
    for (const e of g.elements) m.set(e.type, (m.get(e.type) || 0) + 1);
    return [...m].sort((a, b) => b[1] - a[1]);
  });
}

export function nodeIndex(g: Geometry) {
  return cached(g, "index", () => new Map(g.nodeIds.map((t, i) => [t, i])));
}

/** Catalog rows for a query: groups with their matching scripts. */
export function filterScripts(list: readonly Script[], query: string) {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const out = new Map<string, Script[]>();
  for (const s of list) {
    if (terms.length) {
      const p = s.path.toLowerCase();
      if (!terms.every((t) => p.includes(t))) continue;
    }
    if (!out.has(s.group)) out.set(s.group, []);
    out.get(s.group).push(s);
  }
  return out;
}

/** Element tag to index in geometry.elements, cached by geometry identity. */
export const elementIndex = (g: Geometry) =>
  cached(g, "elementIndex", () => new Map(g.elements.map((e, i) => [e.id, i])));

/** Node tag to adjacent element tags. Builds the map on first access. */
export const nodeElements = (g: Geometry) =>
  cached(g, "adjacency", () => {
    const byNode = new Map<number, number[]>();
    for (const { id, nodes } of g.elements)
      for (const tag of new Set(nodes)) {
        if (!byNode.has(tag)) byNode.set(tag, []);
        byNode.get(tag).push(id);
      }
    return byNode;
  });

// Keep long, narrow planar meshes readable. Only the view is scaled, with
// one fifth of the long dimension as the target width for slender columns.
export function meshProfile(g: Geometry) {
  return cached(g, "profile", () => {
    if (
      g.ndm === 2 &&
      g.elements.some((e) => e.nodes.length >= 3 && /quad|tri31|sixnodetri|plane/i.test(e.type))
    ) {
      const { min, max } = bounds(g);
      const w = max[0] - min[0],
        h = max[1] - min[1];
      const ratio = Math.max(w, h) / Math.min(w, h);
      if (Number.isFinite(ratio) && ratio >= 24)
        return { axis: w < h ? 0 : 1, factor: Math.min(1000, Math.floor(ratio / 5)) };
    }
    return { axis: 0, factor: 1 };
  });
}
