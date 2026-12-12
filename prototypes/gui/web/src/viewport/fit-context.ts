// Used only when framing a single item. For a free node, measure members at
// the closest connected joint. Median edge length avoids long-link outliers.
export function fitPadding(geometry, indexOf, tags, diagonal) {
  const { coords, elements } = geometry;
  const wanted = new Set(tags);
  const lengths = [];
  let nearest = null,
    distance = Infinity;
  const first = indexOf(wanted.values().next().value);
  function length(i, j) {
    const a = 3 * i,
      b = 3 * j;
    return Math.hypot(coords[a] - coords[b], coords[a + 1] - coords[b + 1], coords[a + 2] - coords[b + 2]);
  }
  function collect(nodes) {
    for (let k = 0; k < nodes.length; k++) {
      const a = nodes[k],
        b = nodes[(k + 1) % nodes.length];
      if (!wanted.has(a) && !wanted.has(b)) continue;
      const d = length(indexOf(a), indexOf(b));
      if (d > 0) lengths.push(d);
    }
  }
  for (const { nodes } of elements) {
    collect(nodes);
    for (const tag of nodes) {
      const d = length(first, indexOf(tag));
      if (d < distance) {
        distance = d;
        nearest = tag;
      }
    }
  }
  if (!lengths.length && nearest != null) {
    wanted.add(nearest);
    for (const { nodes } of elements) collect(nodes);
  }
  lengths.sort((a, b) => a - b);
  const radius = lengths.length ? lengths[lengths.length >> 1] * 1.65 : diagonal * 0.13;
  return Math.max(diagonal * 0.008, Math.min(diagonal * 0.65, radius));
}
