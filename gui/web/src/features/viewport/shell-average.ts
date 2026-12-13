// Shell resultant contours with explicit averaging. The recorder reports each shell resultant
// (N11, M22, Q1, …) at the element's integration points, in the element's own local basis.
// "point" shows one integration point unaltered; "element" takes the mean of all integration
// points of each element (flat per element); "nodal" then averages element means at each shared
// node, but only across shells whose local bases agree, so components are never averaged
// across differently oriented elements. No extrapolation from integration points to nodes.

export type ShellAveraging = "point" | "element" | "nodal";
export const AVERAGING: Record<ShellAveraging, string> = {
  point: "Integration point 1",
  element: "Element mean",
  nodal: "Nodal average",
};
export const AVERAGING_NOTE: Record<ShellAveraging, string> = {
  point: "Unaveraged: the recorded value at integration point 1 of each element, in its local axes.",
  element:
    "Element mean: the mean of all integration points of each element, in its local axes. No extrapolation to nodes.",
  nodal:
    "Nodal average: element means averaged at shared nodes across shells whose local axes agree within 10°. " +
    "Jumps remain where axes differ; it smooths real discontinuities at changes of thickness, material or load.",
};
export const ENVELOPE_NOTE =
  "Envelope averages each point's own extremes, which may occur at different frames: a bound on the averaged field, not its envelope.";
export const SHELL_COMPONENTS = ["N11", "N22", "N12", "M11", "M22", "M12", "Q1", "Q2"];

type Entity = { id: number; offset: number; width?: number; components: string[] };
type Layout = { byId: ReadonlyMap<number, Entity> };
type Geometry = {
  nodeIds: ArrayLike<number>;
  coords: ArrayLike<number>;
  elements: { id: number; type: string; nodes: number[] }[];
};
type Rows = Float32Array | { min: Float32Array; max: Float32Array };
type SyntheticEntity = {
  offset: number;
  width: number;
  components: string[];
  /** Per-node offsets for nodal averaging: the contour interpolates between them. */
  nodeOffsets?: Map<number, number>;
};
export type AveragedScalar = {
  layout: { byId: Map<number, SyntheticEntity> };
  component: string;
  smooth: boolean;
  averaging: ShellAveraging;
  /** Entries that feed the value rows: element, offsets of its integration points, nodes. */
  plan: { tag: number; sources: number[]; slots: number[]; neighbours: number[][] }[];
  size: number;
};

const ANGLE = Math.cos((10 * Math.PI) / 180);
const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: number[], b: number[]) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: number[]) => {
  const n = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
};
/** Local e1 and normal: ShellMITC4's mid-side basis for quads, the first edge for triangles. */
function localBasis(points: number[][]) {
  if (points.length >= 4) {
    const [x1, x2, x3, x4] = points;
    const v1 = x1.map((_, i) => 0.5 * (x2[i] + x3[i] - x1[i] - x4[i]));
    const v2 = x1.map((_, i) => 0.5 * (x3[i] + x4[i] - x1[i] - x2[i]));
    return { e1: unit(v1), normal: unit(cross(v1, v2)) };
  }
  const e1 = unit(sub(points[1], points[0]));
  return { e1, normal: unit(cross(e1, sub(points[2], points[0]))) };
}
const compatible = (a, b) => Math.abs(dot(a.normal, b.normal)) >= ANGLE && dot(a.e1, b.e1) >= ANGLE;

/** Build the synthetic layout once per raw layout, geometry, component and averaging mode. */
export function planAveraging(
  g: Geometry,
  layout: Layout,
  component: string,
  averaging: Exclude<ShellAveraging, "point">,
): AveragedScalar | null {
  const index = new Map<number, number>();
  for (let i = 0; i < g.nodeIds.length; i++) index.set(g.nodeIds[i], i);
  const point = (tag: number) => {
    const i = index.get(tag);
    return [g.coords[3 * i], g.coords[3 * i + 1], g.coords[3 * i + 2]];
  };
  const shells: { tag: number; nodes: number[]; sources: number[]; basis: ReturnType<typeof localBasis> }[] =
    [];
  for (const e of g.elements) {
    const entity = layout.byId.get(e.id);
    if (!entity || e.nodes.length < 3) continue;
    const sources = entity.components
      .map((name, k) => (name.split(":")[1] === component ? entity.offset + k : -1))
      .filter((k) => k >= 0);
    if (!sources.length) continue;
    shells.push({ tag: e.id, nodes: e.nodes, sources, basis: localBasis(e.nodes.slice(0, 4).map(point)) });
  }
  if (!shells.length) return null;
  const byNode = new Map<number, number[]>();
  shells.forEach((s, i) => s.nodes.forEach((n) => byNode.set(n, [...(byNode.get(n) ?? []), i])));
  const byId = new Map<number, SyntheticEntity>(),
    plan = [];
  let size = 0;
  for (const [i, s] of shells.entries()) {
    if (averaging === "element") {
      byId.set(s.tag, { offset: size, width: 1, components: [component] });
      plan.push({ tag: s.tag, sources: s.sources, slots: [size], neighbours: [[i]] });
      size++;
      continue;
    }
    const nodeOffsets = new Map<number, number>(),
      slots = [],
      neighbours = [];
    for (const n of s.nodes) {
      nodeOffsets.set(n, size);
      slots.push(size++);
      neighbours.push(byNode.get(n).filter((j) => compatible(s.basis, shells[j].basis)));
    }
    byId.set(s.tag, { offset: slots[0], width: slots.length, components: [component], nodeOffsets });
    plan.push({ tag: s.tag, sources: s.sources, slots, neighbours });
  }
  // Element means are needed for every shell, in plan order (shell index i ↔ plan[i]).
  return { layout: { byId }, component, smooth: averaging === "nodal", averaging, plan, size };
}

function averageRow(plan: AveragedScalar, values: Float32Array) {
  const means = plan.plan.map(({ sources }) => {
    let total = 0;
    for (const k of sources) total += values[k];
    return total / sources.length;
  });
  const out = new Float32Array(plan.size);
  for (const { slots, neighbours } of plan.plan)
    slots.forEach((slot, j) => {
      const near = neighbours[j];
      let total = 0;
      for (const i of near) total += means[i];
      out[slot] = total / near.length;
    });
  return out;
}

const averaged = new WeakMap<object, Map<AveragedScalar, Rows>>();
/** Averaged rows for one recorder row or envelope, cached per source and plan. */
export function averageRows(plan: AveragedScalar, rows: Rows | null | undefined): Rows | null {
  if (!rows) return null;
  let cache = averaged.get(rows);
  if (!cache) averaged.set(rows, (cache = new Map()));
  let result = cache.get(plan);
  if (!result) {
    result =
      rows instanceof Float32Array
        ? averageRow(plan, rows)
        : { min: averageRow(plan, rows.min), max: averageRow(plan, rows.max) };
    cache.set(plan, result);
  }
  return result;
}

/** Element value for hover: the mean of its slots (its node values for nodal averaging). */
export function averagedValue(plan: AveragedScalar, rows: Rows | null, tag: number) {
  const entity = plan.layout.byId.get(tag);
  if (!entity || !rows) return null;
  const read = (data: Float32Array) => {
    let total = 0;
    for (let k = 0; k < entity.width; k++) total += data[entity.offset + k];
    return total / entity.width;
  };
  if (rows instanceof Float32Array) return read(rows);
  const lo = read(rows.min),
    hi = read(rows.max);
  return Math.abs(lo) > Math.abs(hi) ? lo : hi;
}
