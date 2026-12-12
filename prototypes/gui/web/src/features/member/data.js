import {elementIndex, nodeIndex} from "../../state/derived.js";

export function orderedMembers(g, tags) {
  const items = [...tags].map(tag => g.elements[elementIndex(g).get(tag)]);
  if (!items.length || items.some(e => e?.nodes.length !== 2)) return [];
  const starts = new Map(items.map(e => [e.nodes[0], e]));
  const ends = new Set(items.map(e => e.nodes[1]));
  if (items.length > 1) {
    const nodes = nodeIndex(g);
    const direction = item => {
      const [a, b] = item.nodes.map(tag => 3 * nodes.get(tag));
      const delta = [0, 1, 2].map(i => g.coords[b + i] - g.coords[a + i]);
      const length = Math.hypot(...delta);
      return delta.map(v => v / length);
    };
    const first = direction(items[0]);
    if (!items.every(item => direction(item).every((v, i) => Math.abs(v - first[i]) < 1e-6))) return [];
  }
  let e = items.find(e => !ends.has(e.nodes[0]));
  const chain = [];
  while (e && chain.length < items.length) {
    chain.push(e);
    e = starts.get(e.nodes[1]);
  }
  return !e && chain.length === items.length ? chain : [];
}

const envelopeCounts = new WeakMap();
export async function loadMember(app, element, frame, envelope) {
  const state = app.getState();
  const count = state.fields.manifest.data?.fields.find(field => field.id === "memberForce")?.count;
  const cached = envelope && state.engineering.diagrams.get(JSON.stringify([element.id, "envelope"]))?.data;
  const refresh = cached && envelopeCounts.get(cached) !== count;
  const resource = await app.loadMemberDiagram(element.id, frame, envelope, !!refresh);
  if (envelope && resource?.data) envelopeCounts.set(resource.data, count);
  if (resource?.data) return {...resource.data, tag: element.id};
  if (app.getState().selection.primary?.tag === element.id) {
    await app.prepareMemberForces(frame);
    const detail = app.memberDetail(frame);
    if (detail && !!detail.min === envelope) return {...detail, tag: element.id};
  }
  return null;
}
