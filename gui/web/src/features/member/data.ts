import { elementIndex, nodeIndex } from "../../state/derived.js";

export function orderedMembers(g, tags) {
  const items = [...tags].map((tag) => g.elements[elementIndex(g).get(tag)]);
  if (!items.length || items.some((e) => e?.nodes.length !== 2)) return [];
  const starts = new Map(items.map((e) => [e.nodes[0], e]));
  const ends = new Set(items.map((e) => e.nodes[1]));
  if (items.length > 1) {
    const nodes = nodeIndex(g);
    const direction = (item) => {
      const [a, b] = item.nodes.map((tag) => 3 * nodes.get(tag));
      const delta = [0, 1, 2].map((i) => g.coords[b + i] - g.coords[a + i]);
      const length = Math.hypot(...delta);
      return delta.map((v) => v / length);
    };
    const first = direction(items[0]);
    if (!items.every((item) => direction(item).every((v, i) => Math.abs(v - first[i]) < 1e-6))) return [];
  }
  let e = items.find((e) => !ends.has(e.nodes[0]));
  const chain = [];
  while (e && chain.length < items.length) {
    chain.push(e);
    e = starts.get(e.nodes[1]);
  }
  return !e && chain.length === items.length ? chain : [];
}
