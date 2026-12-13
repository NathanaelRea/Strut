// Pure geometry for section cuts, free-body resultants and wall resultants. No DOM, no app
// state: the storeys, inspector and viewport features share it through this module.

export type Vec3 = [number, number, number];
/** A cut plane. The cut keeps the side its normal points to (the positive side). */
export type CutPlane = { normal: number[]; point: number[]; continuum?: "mean"; elements?: number[] };
type Geometry = {
  nodeIds: ArrayLike<number>;
  coords: ArrayLike<number>;
  elements: { id: number; type: string; nodes: number[] }[];
};

export const sub = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [
  a[0] - b[0],
  a[1] - b[1],
  a[2] - b[2],
];
export const add = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [
  a[0] + b[0],
  a[1] + b[1],
  a[2] + b[2],
];
export const scale = (a: ArrayLike<number>, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
export function unit(a: ArrayLike<number>): Vec3 | null {
  const n = norm(a);
  return n > 1e-12 && Number.isFinite(n) ? [a[0] / n, a[1] / n, a[2] / n] : null;
}
const axisVector = (axis: number): Vec3 => [0, 1, 2].map((k) => (k === axis ? 1 : 0)) as Vec3;

/** The plane x[axis] = coordinate, keeping the side above it. */
export const axisPlane = (axis: number, coordinate: number): CutPlane => ({
  normal: axisVector(axis),
  point: axisVector(axis).map((v) => v * coordinate),
});

/**
 * The plane through a line drawn on screen: it holds both picked points and the view direction,
 * so it appears edge-on as the drawn line. Returns null when the line is (nearly) along the view.
 * The normal is (b − a) × view, so the kept side is to the right of the stroke as drawn.
 */
export function planeFromLine(a: ArrayLike<number>, b: ArrayLike<number>, view: ArrayLike<number>) {
  const line = sub(b, a);
  if (norm(line) < 1e-12) return null;
  const normal = unit(cross(line, view));
  return normal ? { normal: tidy(normal), point: [a[0], a[1], a[2]] } : null;
}
/** Snap components within 1e-9 of 0 or ±1 so an axis-aligned drawing gives an exact axis normal. */
function tidy(v: Vec3): Vec3 {
  return v.map((x) => (Math.abs(x) < 1e-9 ? 0 : Math.abs(Math.abs(x) - 1) < 1e-9 ? Math.sign(x) : x)) as Vec3;
}
export const flipPlane = (plane: CutPlane): CutPlane => ({
  ...plane,
  normal: plane.normal.map((v) => (v === 0 ? 0 : -v)),
  point: [...plane.point],
});
/** Unit normal and finite point, or null. */
export function validPlane(plane: CutPlane | null | undefined): CutPlane | null {
  if (!plane || plane.normal?.length !== 3 || plane.point?.length !== 3) return null;
  if (![...plane.normal, ...plane.point].every(Number.isFinite)) return null;
  const normal = unit(plane.normal);
  return normal ? { ...plane, normal, point: [...plane.point] } : null;
}
/** The axis whose unit vector the plane normal is, or -1. Axis planes keep their own request. */
export function planeAxis(plane: CutPlane) {
  const n = unit(plane.normal);
  if (!n) return -1;
  const axis = n.findIndex((v) => Math.abs(v - 1) < 1e-12);
  return axis >= 0 && n.every((v, i) => i === axis || Math.abs(v) < 1e-12) ? axis : -1;
}

const coordinateCache = new WeakMap<object, Map<number, Vec3>>();
export function nodeCoordinates(g: Geometry) {
  let map = coordinateCache.get(g);
  if (!map) {
    map = new Map();
    for (let i = 0; i < g.nodeIds.length; i++)
      map.set(g.nodeIds[i], [g.coords[3 * i], g.coords[3 * i + 1], g.coords[3 * i + 2]]);
    coordinateCache.set(g, map);
  }
  return map;
}

/** Two-node line members: the backend intersects these where the plane crosses their interior. */
export const isLineMember = (e: { nodes: number[] }) => e.nodes.length === 2;
export const isShell = (e: { type: string; nodes: number[] }) =>
  /shell|plate|mitc|dkg|asdshell/i.test(e.type) && e.nodes.length >= 3;

export type PlaneCrossing = {
  element: number;
  type: string;
  /** Interior intersection point; for line members the exact point, else the edge crossings' mean. */
  point: Vec3;
  /** Parameter from node i to node j for line members. */
  t?: number;
  member: boolean;
  segment?: Vec3[];
  recovered?: boolean;
};
export type PlaneClassification = {
  /** Elements on the positive side touching the plane at nodes: their end forces there count. */
  ends: number[];
  nodes: number[];
  /** Elements whose interior the plane crosses. */
  crossings: PlaneCrossing[];
  /** Crossed elements that are not two-node members. */
  unsupported: PlaneCrossing[];
  /** Points where the plane meets the cut: on-plane nodes and interior intersections. */
  points: Vec3[];
};

/**
 * Classify elements against a cut plane. Mirrors the level cut: elements wholly on the positive
 * side with nodes on the plane contribute their end forces at those nodes; elements crossing it
 * need an interior intersection, which the backend computes for supported members.
 */
export function classifyPlane(
  g: Geometry,
  plane: CutPlane,
  scope?: ReadonlySet<number> | null,
  tolerance = 1e-6,
): PlaneClassification {
  const p = validPlane(plane);
  const empty = { ends: [], nodes: [], crossings: [], unsupported: [], points: [] };
  if (!p || !g) return empty;
  const xyz = nodeCoordinates(g),
    distance = (tag: number) => {
      const c = xyz.get(tag);
      return c ? dot(sub(c, p.point), p.normal) : NaN;
    };
  const ends: number[] = [],
    nodes = new Set<number>(),
    crossings: PlaneCrossing[] = [];
  // Adjacent shells share one intersection on their common edge. Count
  // it once in the wall centroid, even when edge orientations are reversed.
  const edgeHits = new Map<string, Vec3>();
  const included = plane.elements && new Set(plane.elements);
  for (const e of g.elements) {
    if ((included && !included.has(e.id)) || (scope && !scope.has(e.id))) continue;
    const d = e.nodes.map(distance);
    if (d.some((v) => !Number.isFinite(v))) continue;
    const hi = Math.max(...d),
      lo = Math.min(...d);
    if (hi <= tolerance) continue; // wholly on the negative side or lying in the plane
    if (lo >= -tolerance) {
      const on = e.nodes.filter((_, i) => Math.abs(d[i]) <= tolerance);
      if (on.length) {
        ends.push(e.id);
        on.forEach((tag) => nodes.add(tag));
      }
      continue;
    }
    // The plane passes through the interior.
    const member = isLineMember(e);
    if (member) {
      const t = d[0] / (d[0] - d[1]);
      const a = xyz.get(e.nodes[0]),
        b = xyz.get(e.nodes[1]);
      crossings.push({ element: e.id, type: e.type, member, t, point: add(a, scale(sub(b, a), t)) });
    } else {
      const hits: Vec3[] = [];
      const n = e.nodes.length;
      const brick = n === 8 && /brick/i.test(e.type);
      const tetra = n === 4 && /tetra/i.test(e.type);
      const edges = Array.from({ length: n }, (_, i) => [
        i,
        brick ? 4 * Math.floor(i / 4) + ((i + 1) % 4) : (i + 1) % n,
      ]);
      if (brick) for (let i = 0; i < 4; i++) edges.push([i, i + 4]);
      if (tetra) edges.push([0, 2], [1, 3]);
      for (const [i, j] of edges) {
        if ((d[i] < -tolerance && d[j] > tolerance) || (d[i] > tolerance && d[j] < -tolerance)) {
          const a = xyz.get(e.nodes[i]),
            b = xyz.get(e.nodes[j]);
          const u = e.nodes[i],
            v = e.nodes[j];
          const key = Math.min(u, v) + "/" + Math.max(u, v);
          if (!edgeHits.has(key)) edgeHits.set(key, add(a, scale(sub(b, a), d[i] / (d[i] - d[j]))));
          hits.push(edgeHits.get(key));
        } else if (Math.abs(d[i]) <= tolerance && !hits.includes(xyz.get(e.nodes[i])))
          hits.push(xyz.get(e.nodes[i]));
      }
      const point = hits.length ? mean(hits) : mean(e.nodes.map((tag) => xyz.get(tag)));
      const recovered =
        plane.continuum === "mean" &&
        (brick || tetra || ((n === 3 || n === 4) && (isShell(e) || /quad/i.test(e.type))));
      crossings.push({
        element: e.id,
        type: e.type,
        member,
        point,
        recovered,
        segment: isShell(e) ? hits : undefined,
      });
    }
  }
  const points = [
    ...[...nodes].map((tag) => xyz.get(tag)),
    ...crossings.flatMap((c) => c.segment ?? [c.point]),
  ];
  return {
    ends,
    nodes: [...nodes],
    crossings,
    unsupported: crossings.filter((c) => !c.member && !c.recovered),
    points: [...new Set(points)],
  };
}
export function mean(points: ArrayLike<number>[]): Vec3 {
  const c: Vec3 = [0, 0, 0];
  for (const p of points) for (let k = 0; k < 3; k++) c[k] += p[k] / points.length;
  return c;
}

/**
 * The polygon where the plane meets a box, ordered around the normal. Empty when it misses.
 * Used to draw an arbitrary cut plane clipped to the model bounds.
 */
export function planeOutline(min: ArrayLike<number>, max: ArrayLike<number>, plane: CutPlane): Vec3[] {
  const p = validPlane(plane);
  if (!p) return [];
  const corner = (i: number): Vec3 => [0, 1, 2].map((k) => ((i >> k) & 1 ? max[k] : min[k])) as Vec3;
  const hits: Vec3[] = [];
  for (let i = 0; i < 8; i++)
    for (let k = 0; k < 3; k++) {
      if ((i >> k) & 1) continue;
      const a = corner(i),
        b = corner(i | (1 << k));
      const da = dot(sub(a, p.point), p.normal),
        db = dot(sub(b, p.point), p.normal);
      if (da === 0) hits.push(a);
      if ((da < 0 && db > 0) || (da > 0 && db < 0)) hits.push(add(a, scale(sub(b, a), da / (da - db))));
      if (db === 0) hits.push(b);
    }
  const unique: Vec3[] = [];
  const span = Math.max(1e-12, norm(sub(max, min)));
  for (const h of hits) if (!unique.some((u) => norm(sub(u, h)) < span * 1e-9)) unique.push(h);
  if (unique.length < 3) return unique;
  const c = mean(unique),
    u = unit(sub(unique[0], c)) ?? [1, 0, 0],
    v = cross(p.normal, u);
  return unique
    .map((q) => ({ q, a: Math.atan2(dot(sub(q, c), v), dot(sub(q, c), u)) }))
    .sort((x, y) => x.a - y.a)
    .map(({ q }) => q);
}

/** Move a moment from one reference point to another: M_to = M_from + (from − to) × F. */
export const transferMoment = (
  moment: ArrayLike<number>,
  force: ArrayLike<number>,
  from: ArrayLike<number>,
  to: ArrayLike<number>,
): Vec3 => add(moment, cross(sub(from, to), force));

type Entity = { id: number; offset: number; components: string[]; nodes?: number[] };
type Layout = { byId: ReadonlyMap<number, Entity> };
const FORCE = ["Fx", "Fy", "Fz"],
  MOMENT = ["Mx", "My", "Mz"];

/**
 * Nodes where the selected elements meet the rest of the model or a support: the free-body
 * boundary of the selection. Interior nodes cancel, since every element there is selected.
 */
export function selectionBoundary(
  g: Geometry,
  elements: ReadonlySet<number>,
  supported?: ReadonlySet<number>,
) {
  const inside = new Set<number>(),
    outside = new Set<number>();
  for (const e of g.elements) for (const n of e.nodes) (elements.has(e.id) ? inside : outside).add(n);
  return [...inside].filter((n) => outside.has(n) || supported?.has(n));
}

export type Resultant = {
  force: Vec3;
  moment: Vec3;
  reference: Vec3;
  terms: number;
  /** Selected element ends with no recorded global forces. */
  missing: number[];
};
/**
 * Sum recorded global element end forces (elementForce, components "<end>:Fx" …) at the chosen
 * nodes of the chosen elements, with moments about the reference point. Signs are those of the
 * recorded element end forces (OpenSees globalForce), the same terms the saved cuts sum.
 */
export function sumEndForces(
  g: Geometry,
  layout: Layout,
  row: ArrayLike<number>,
  elements: Iterable<number>,
  nodes: ReadonlySet<number>,
  reference: ArrayLike<number>,
): Resultant {
  const xyz = nodeCoordinates(g),
    byId = new Map(g.elements.map((e) => [e.id, e]));
  const force: Vec3 = [0, 0, 0],
    moment: Vec3 = [0, 0, 0],
    missing: number[] = [];
  let terms = 0;
  for (const tag of elements) {
    const e = byId.get(tag);
    if (!e) continue;
    const entity = layout.byId.get(tag);
    if (!entity) {
      if (e.nodes.some((n) => nodes.has(n))) missing.push(tag);
      continue;
    }
    const connectivity = entity.nodes ?? e.nodes;
    connectivity.forEach((node, end) => {
      if (!nodes.has(node)) return;
      const f: Vec3 = [0, 0, 0],
        m: Vec3 = [0, 0, 0];
      let any = false;
      for (let k = 0; k < 3; k++) {
        const fi = entity.components.indexOf(end + ":" + FORCE[k]),
          mi = entity.components.indexOf(end + ":" + MOMENT[k]);
        if (fi >= 0) ((f[k] = row[entity.offset + fi]), (any = true));
        if (mi >= 0) ((m[k] = row[entity.offset + mi]), (any = true));
      }
      if (!any) return;
      const arm = sub(xyz.get(node), reference),
        couple = cross(arm, f);
      for (let k = 0; k < 3; k++) {
        force[k] += f[k];
        moment[k] += m[k] + couple[k];
      }
      terms++;
    });
  }
  return { force, moment, reference: [reference[0], reference[1], reference[2]], terms, missing };
}

export type WallFrame = {
  centroid: Vec3;
  /** Cut normal: N acts along it. */
  normal: Vec3;
  /** Principal in-plane direction of the cut points: V acts along it. */
  length: Vec3;
  /** normal × length: in-plane bending M acts about it. */
  thickness: Vec3;
  /** Extent of the cut points along `length`. */
  extent: number;
  /** Ratio of the minor to the major spread: near 0 for a straight wall. */
  straightness: number;
};
/**
 * Wall axes for a cut through a wall: the cut normal, the principal direction of the cut points
 * in the cut plane, and their cross product. Null when the points do not define a direction.
 */
export function wallFrame(points: ArrayLike<number>[], cutNormal: ArrayLike<number>): WallFrame | null {
  const normal = unit(cutNormal);
  if (!normal || points.length < 2) return null;
  const centroid = mean(points);
  // An in-plane basis (a, b), then the principal axis of the 2×2 covariance.
  const seed: Vec3 = Math.abs(normal[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const a = unit(cross(normal, seed)),
    b = cross(normal, a);
  let saa = 0,
    sbb = 0,
    sab = 0;
  for (const p of points) {
    const r = sub(p, centroid),
      x = dot(r, a),
      y = dot(r, b);
    saa += x * x;
    sbb += y * y;
    sab += x * y;
  }
  if (saa + sbb < 1e-18) return null;
  const angle = 0.5 * Math.atan2(2 * sab, saa - sbb);
  let length = unit(add(scale(a, Math.cos(angle)), scale(b, Math.sin(angle))));
  // Point the wall direction along the global axis it is closest to, so the sign is repeatable.
  const major = [0, 1, 2].reduce((best, k) => (Math.abs(length[k]) > Math.abs(length[best]) ? k : best), 0);
  if (length[major] < 0) length = scale(length, -1);
  const thickness = cross(normal, length);
  let lo = Infinity,
    hi = -Infinity,
    minor = 0,
    majorSpread = 0;
  for (const p of points) {
    const r = sub(p, centroid),
      s = dot(r, length),
      t = dot(r, thickness);
    lo = Math.min(lo, s);
    hi = Math.max(hi, s);
    majorSpread += s * s;
    minor += t * t;
  }
  return {
    centroid,
    normal,
    length,
    thickness,
    extent: hi - lo,
    straightness: majorSpread > 0 ? Math.sqrt(minor / majorSpread) : 1,
  };
}

export type WallForces = { N: number; V: number; M: number; Vo: number; Mo: number; T: number };
export const WALL_COMPONENTS = [
  { key: "N", name: "Wall N", title: "Force along the cut normal", kind: "force" },
  { key: "V", name: "Wall V", title: "In-plane shear along the wall", kind: "force" },
  { key: "M", name: "Wall M", title: "In-plane moment about the wall's thickness axis", kind: "moment" },
  { key: "Vo", name: "Wall V⊥", title: "Out-of-plane shear through the thickness", kind: "force" },
  { key: "Mo", name: "Wall M⊥", title: "Out-of-plane moment about the wall's length axis", kind: "moment" },
  { key: "T", name: "Wall T", title: "Torsion about the cut normal", kind: "moment" },
] as const;
/** Project a global resultant about `reference` onto wall axes, with moments about the centroid. */
export function wallForces(
  force: ArrayLike<number>,
  moment: ArrayLike<number>,
  reference: ArrayLike<number>,
  frame: WallFrame,
): WallForces {
  const m = transferMoment(moment, force, reference, frame.centroid);
  return {
    N: dot(force, frame.normal),
    V: dot(force, frame.length),
    M: dot(m, frame.thickness),
    Vo: dot(force, frame.thickness),
    Mo: dot(m, frame.length),
    T: dot(m, frame.normal),
  };
}

/** Partition wall faces at a cut into connected coplanar panels. Sharing a
 * corner alone is insufficient; a common mesh edge provides continuity.
 * A faceted curved wall therefore has one local frame per straight panel. */
export function wallPanels(g: Geometry, tags: number[]) {
  const active = new Set(tags),
    xyz = nodeCoordinates(g);
  const parent = new Map<number, number>();
  const edges = new Map<string, { id: number; normal: Vec3 }[]>();
  function root(tag: number) {
    let id = tag;
    while (parent.get(id) !== id) id = parent.get(id);
    parent.set(tag, id);
    return id;
  }
  for (const e of g.elements) {
    if (!active.has(e.id) || !isShell(e)) continue;
    const [a, b, c] = e.nodes.map((t) => xyz.get(t));
    const normal = unit(cross(sub(b, a), sub(c, a)));
    if (!normal) continue;
    parent.set(e.id, e.id);
    e.nodes.forEach((n, i) => {
      const m = e.nodes[(i + 1) % e.nodes.length],
        key = Math.min(n, m) + "/" + Math.max(n, m);
      const neighbors = edges.get(key) ?? [];
      for (const neighbor of neighbors)
        if (Math.abs(dot(neighbor.normal, normal)) > 1 - 1e-10) parent.set(root(e.id), root(neighbor.id));
      neighbors.push({ id: e.id, normal });
      edges.set(key, neighbors);
    });
  }
  const groups = new Map<number, number[]>();
  for (const tag of parent.keys()) {
    const id = root(tag);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(tag);
  }
  return [...groups.values()];
}
