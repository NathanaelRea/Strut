const memo = new WeakMap();
function cached(obj, key, fn) {
  let m = memo.get(obj);
  if (!m) memo.set(obj, (m = {}));
  if (!(key in m)) m[key] = fn();
  return m[key];
}

/** Bounding box and diagonal of a geometry. */
export function bounds(g) {
  return cached(g, "bounds", () => {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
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

export function typeCounts(g) {
  return cached(g, "types", () => {
    const m = new Map();
    for (const e of g.elements) m.set(e.type, (m.get(e.type) || 0) + 1);
    return [...m].sort((a, b) => b[1] - a[1]);
  });
}

export function nodeIndex(g) {
  return cached(g, "index", () => new Map(g.nodeIds.map((t, i) => [t, i])));
}

/** Catalog rows for a query: groups with their matching scripts. */
export function filterScripts(list, query) {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const out = new Map();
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
export const elementIndex = (g) => cached(g, "elementIndex", () => new Map(g.elements.map((e, i) => [e.id, i])));

/** Node tag to adjacent element tags. Builds the map on first access. */
export const nodeElements = (g) => cached(g, "adjacency", () => {
  const byNode = new Map();
  for (const { id, nodes } of g.elements) for (const tag of new Set(nodes)) {
    if (!byNode.has(tag)) byNode.set(tag, []);
    byNode.get(tag).push(id);
  }
  return byNode;
});
