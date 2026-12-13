// Model health: preflight checks computed from the geometry, its properties, levels and, after a
// run, its support reactions. No DOM. Each finding names the nodes and elements it is about, so the
// panel can select and frame them. Cost is linear in the model, plus a sort of member lengths.
import type { Check, Geometry, Properties, Reactions } from "../../contract.js";
import { bounds, nodeIndex, nodeElements } from "../../state/derived.js";

export type HealthLevel = "error" | "warn" | "info" | "ok";
export type HealthCategory =
  | "connectivity"
  | "geometry"
  | "restraints"
  | "loadpath"
  | "constraints"
  | "mass"
  | "properties"
  | "equilibrium"
  | "engine";

export type HealthItem = {
  id: string;
  category: HealthCategory;
  level: HealthLevel;
  title: string;
  detail?: string;
  nodes?: number[];
  elements?: number[];
};

export type TributaryRow = {
  level: string;
  name: string;
  z: number;
  nodes: number;
  mass: number[];
  /** Share of the total horizontal mass, 0..1. */
  share: number;
};

export type Equilibrium = {
  frame: number;
  resultant: number[];
  /** Weight implied by the vertical nodal mass, when the length unit fixes g. */
  weight: number | null;
  ratio: number | null;
  gravity: number | null;
};

type TransientBalance =
  | { kind: "transient"; status: "unavailable"; reason: string }
  | {
      kind: "transient";
      status: "partial";
      frame: number;
      time: number;
      applied: number[];
      inertia: number[];
      reaction: number[];
      residual: number[];
      relative: number | null;
      reason: string;
    };

export type HealthLevelInput = { id: string; name?: string | null; z: number; nodes: number[] };

export type HealthInput = {
  ndf?: number | null;
  verticalAxis?: number | null;
  levels?: HealthLevelInput[];
  properties?: Properties | null;
  engineChecks?: Check[] | null;
  reactions?:
    | (Omit<Reactions, "nodalBalance"> & {
        nodalBalance?: Reactions["nodalBalance"] | TransientBalance;
      })
    | null;
  /** View length unit, used only to pick g for the equilibrium comparison. */
  lengthUnit?: string | null;
};

export type HealthReport = {
  items: HealthItem[];
  counts: Record<HealthLevel, number>;
  categories: { id: HealthCategory; label: string; level: HealthLevel; count: number }[];
  tributary: TributaryRow[] | null;
  unassignedMass: number;
  equilibrium: Equilibrium | null;
  stats: {
    nodes: number;
    elements: number;
    supports: number;
    components: number;
    totalMass: number[] | null;
    medianLength: number | null;
  };
};

export const CATEGORY_LABELS: Record<HealthCategory, string> = {
  connectivity: "Connectivity",
  geometry: "Geometry",
  restraints: "Restraints",
  loadpath: "Load paths",
  constraints: "Constraints",
  mass: "Mass",
  properties: "Properties",
  equilibrium: "Equilibrium",
  engine: "Engine checks",
};
const ORDER = Object.keys(CATEGORY_LABELS) as HealthCategory[];
const RANK: Record<HealthLevel, number> = { error: 3, warn: 2, info: 1, ok: 0 };
/** Element types whose two nodes may share a point by design. */
const POINT_TYPES = /zero|link|spring|bearing|isolat|contact|joint|gap|hook/i;
const AXES = ["X", "Y", "Z"];

/** g in the model's length unit per second squared, or null when the unit does not fix it. */
export function gravityFor(unit: string | null | undefined) {
  const u = (unit ?? "").trim().toLowerCase();
  return (
    {
      m: 9.80665,
      mm: 9806.65,
      cm: 980.665,
      km: 0.00980665,
      in: 386.0886,
      inch: 386.0886,
      ft: 32.174,
    }[u] ?? null
  );
}

const plural = (n: number, word: string, many = word + "s") => `${n} ${n === 1 ? word : many}`;
const list = (tags: number[]) => (tags.length <= 4 ? tags.join(", ") : tags.slice(0, 3).join(", ") + ", …");

class UnionFind {
  parent: Int32Array;
  constructor(n: number) {
    this.parent = new Int32Array(n);
    for (let i = 0; i < n; i++) this.parent[i] = i;
  }
  find(i: number) {
    const p = this.parent;
    while (p[i] !== i) {
      p[i] = p[p[i]];
      i = p[i];
    }
    return i;
  }
  join(a: number, b: number) {
    const ra = this.find(a),
      rb = this.find(b);
    if (ra !== rb) this.parent[ra] = rb;
  }
}

function median(values: number[]) {
  if (!values.length) return null;
  const sorted = Float64Array.from(values).sort();
  return sorted[sorted.length >> 1];
}

/** Every health finding for one geometry. Pure; cache the result per input identity. */
export function modelHealth(g: Geometry, input: HealthInput = {}): HealthReport {
  const items: HealthItem[] = [];
  const add = (item: HealthItem) => items.push(item);
  const index = nodeIndex(g),
    adjacency = nodeElements(g),
    c = g.coords,
    n = g.nodeIds.length;
  const ndm = g.ndm ?? 3,
    trans = Math.min(ndm, 3);
  const ndf = input.ndf ?? null;
  const vertical = input.verticalAxis ?? (ndm === 2 ? 1 : 2);
  const { diag } = bounds(g);
  const tol = Math.max(diag * 1e-7, 1e-12);

  // ---- Connectivity: dangling references, repeated nodes, free nodes and separate parts.
  const missing: number[] = [],
    repeated: number[] = [],
    zeroLength: number[] = [],
    lengths: number[] = [],
    lengthOf = new Map<number, number>();
  for (const e of g.elements) {
    if (e.nodes.some((t) => !index.has(t))) {
      missing.push(e.id);
      continue;
    }
    if (new Set(e.nodes).size < e.nodes.length) {
      repeated.push(e.id);
      continue;
    }
    if (e.nodes.length !== 2 || POINT_TYPES.test(e.type)) continue;
    const a = 3 * index.get(e.nodes[0]),
      b = 3 * index.get(e.nodes[1]);
    const L = Math.hypot(c[a] - c[b], c[a + 1] - c[b + 1], c[a + 2] - c[b + 2]);
    if (L <= tol) zeroLength.push(e.id);
    else {
      lengths.push(L);
      lengthOf.set(e.id, L);
    }
  }
  const constrained = new Set<number>();
  for (const k of g.constraints ?? []) {
    constrained.add(k.retained);
    for (const t of k.constrained) constrained.add(t);
  }
  const free = g.nodeIds.filter((t) => !adjacency.has(t) && !constrained.has(t));
  if (missing.length)
    add({
      id: "connectivity:missing-node",
      category: "connectivity",
      level: "error",
      title: `${plural(missing.length, "element")} name a node that does not exist`,
      detail: `Elements ${list(missing)}`,
      elements: missing,
    });
  if (free.length)
    add({
      id: "connectivity:free-node",
      category: "connectivity",
      level: "error",
      title:
        free.length === 1 ? `Node ${free[0]} is not connected` : `${free.length} nodes are not connected`,
      detail:
        "No element or constraint touches " +
        (free.length === 1 ? "it" : `them (${list(free)})`) +
        ". Its free DOFs make the stiffness matrix singular unless they are fixed.",
      nodes: free,
    });
  if (repeated.length)
    add({
      id: "connectivity:repeated-node",
      category: "connectivity",
      level: "warn",
      title: `${plural(repeated.length, "element")} repeat a node`,
      detail: `Elements ${list(repeated)}`,
      elements: repeated,
    });

  // Parts: nodes joined by elements or constraints. Free nodes are reported above.
  const uf = new UnionFind(n);
  for (const e of g.elements) {
    let first = -1;
    for (const t of e.nodes) {
      const i = index.get(t);
      if (i == null) continue;
      if (first < 0) first = i;
      else uf.join(first, i);
    }
  }
  for (const k of g.constraints ?? []) {
    const r = index.get(k.retained);
    if (r == null) continue;
    for (const t of k.constrained) {
      const i = index.get(t);
      if (i != null) uf.join(r, i);
    }
  }
  const freeSet = new Set(free);
  const supported = new Set(g.fixed.filter((f) => f.dofs.some((d) => d <= trans)).map((f) => f.node));
  const parts = new Map<number, { nodes: number[]; supported: boolean }>();
  for (let i = 0; i < n; i++) {
    const tag = g.nodeIds[i];
    if (freeSet.has(tag)) continue;
    const root = uf.find(i);
    let part = parts.get(root);
    if (!part) parts.set(root, (part = { nodes: [], supported: false }));
    part.nodes.push(tag);
    if (supported.has(tag)) part.supported = true;
  }
  const partList = [...parts.values()].sort((a, b) => b.nodes.length - a.nodes.length);
  const elementsOf = (nodes: number[]) => {
    const out = new Set<number>();
    for (const t of nodes) for (const e of adjacency.get(t) ?? []) out.add(e);
    return [...out];
  };
  if (partList.length > 1) {
    const rest = partList.slice(1).flatMap((p) => p.nodes);
    add({
      id: "connectivity:parts",
      category: "connectivity",
      level: partList.every((p) => p.supported) ? "info" : "warn",
      title: `The model has ${partList.length} disconnected parts`,
      detail:
        `The largest has ${plural(partList[0].nodes.length, "node")}; ` +
        `the others hold ${plural(rest.length, "node")}. Nothing transfers force between parts.`,
      nodes: rest,
      elements: elementsOf(rest),
    });
  }

  // ---- Geometry: coincident nodes, zero-length and very short members.
  const cell = Math.max(tol * 4, 1e-12);
  const buckets = new Map<string, number[]>();
  const coincidentPairs: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = Math.floor(c[3 * i] / cell),
      y = Math.floor(c[3 * i + 1] / cell),
      z = Math.floor(c[3 * i + 2] / cell);
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dz = -1; dz <= 1; dz++) {
          const near = buckets.get(`${x + dx},${y + dy},${z + dz}`);
          if (!near) continue;
          for (const j of near)
            if (
              Math.hypot(c[3 * i] - c[3 * j], c[3 * i + 1] - c[3 * j + 1], c[3 * i + 2] - c[3 * j + 2]) <= tol
            )
              coincidentPairs.push([j, i]);
        }
    const key = `${x},${y},${z}`;
    const own = buckets.get(key);
    if (own) own.push(i);
    else buckets.set(key, [i]);
  }
  if (coincidentPairs.length) {
    // Tied pairs share an element or a constraint; untied pairs are usually a modelling slip.
    const tied = new Set<string>();
    for (const e of g.elements)
      if (e.nodes.length === 2) tied.add(`${e.nodes[0]}|${e.nodes[1]}`).add(`${e.nodes[1]}|${e.nodes[0]}`);
    for (const k of g.constraints ?? [])
      for (const t of k.constrained) tied.add(`${k.retained}|${t}`).add(`${t}|${k.retained}`);
    const loose = new Set<number>(),
      joined = new Set<number>();
    for (const [i, j] of coincidentPairs) {
      const a = g.nodeIds[i],
        b = g.nodeIds[j];
      const target = tied.has(`${a}|${b}`) ? joined : loose;
      target.add(a).add(b);
    }
    if (loose.size)
      add({
        id: "geometry:coincident",
        category: "geometry",
        level: "warn",
        title: `${plural(loose.size, "node")} share a point with another node`,
        detail:
          "No element or constraint ties them, so members that meet there are not connected. " +
          `Nodes ${list([...loose])}`,
        nodes: [...loose],
      });
    if (joined.size)
      add({
        id: "geometry:coincident-tied",
        category: "geometry",
        level: "info",
        title: `${plural(joined.size, "node")} coincide and are tied`,
        detail: "Zero-length elements or constraints join each pair, as for springs and hinges.",
        nodes: [...joined],
      });
  }
  if (zeroLength.length)
    add({
      id: "geometry:zero-length",
      category: "geometry",
      level: "warn",
      title: `${plural(zeroLength.length, "zero-length member")}`,
      detail: `Line elements whose ends coincide: ${list(zeroLength)}. Use a zeroLength element for a point connection.`,
      elements: zeroLength,
    });
  const medianLength = median(lengths);
  if (medianLength != null) {
    const limit = medianLength * 0.01;
    const short = [...lengthOf].filter(([, L]) => L < limit).map(([id]) => id);
    if (short.length)
      add({
        id: "geometry:short",
        category: "geometry",
        level: "warn",
        title: `${plural(short.length, "very short member")}`,
        detail:
          `Shorter than 1% of the median member length (${fmt(medianLength)}). ` +
          `Short stiff members inflate the stiffness range and can stall convergence. Elements ${list(short)}`,
        elements: short,
      });
  }

  // ---- Restraints.
  if (!g.fixed.length)
    add({
      id: "restraints:none",
      category: "restraints",
      level: "error",
      title: "The model has no supports",
      detail: "Without fix commands every rigid-body motion is free and the solve fails as singular.",
    });
  else {
    const fixedDofs = new Set<number>();
    for (const f of g.fixed) for (const d of f.dofs) fixedDofs.add(d);
    const loose = [];
    for (let d = 1; d <= trans; d++) if (!fixedDofs.has(d)) loose.push(AXES[d - 1]);
    if (loose.length)
      add({
        id: "restraints:direction",
        category: "restraints",
        level: "error",
        title: `No support restrains translation in ${loose.join(" or ")}`,
        detail: "The structure can slide freely in that direction.",
        nodes: g.fixed.map((f) => f.node),
      });
    const translating = g.fixed.filter((f) => f.dofs.some((d) => d <= trans));
    const rotational = ndf != null && ndf > trans;
    if (rotational && translating.length === 1 && !loose.length) {
      const only = translating[0];
      const rot = ndf - trans;
      const held = only.dofs.filter((d) => d > trans).length;
      if (held < rot)
        add({
          id: "restraints:single-pin",
          category: "restraints",
          level: "warn",
          title: `Node ${only.node} is the only support and leaves rotation free`,
          detail: "A single pinned support lets the whole structure spin about it.",
          nodes: [only.node],
        });
    }
    const repeatedSupport = new Map<number, number>();
    for (const f of g.fixed) repeatedSupport.set(f.node, (repeatedSupport.get(f.node) ?? 0) + 1);
    const notInModel = g.fixed.filter((f) => !index.has(f.node)).map((f) => f.node);
    if (notInModel.length)
      add({
        id: "restraints:missing",
        category: "restraints",
        level: "error",
        title: `${plural(notInModel.length, "support")} name a node that does not exist`,
        detail: `Nodes ${list(notInModel)}`,
      });
    add({
      id: "restraints:summary",
      category: "restraints",
      level: "ok",
      title: `${plural(repeatedSupport.size, "supported node")}`,
      detail: `Fixed DOFs: ${[...fixedDofs].sort((a, b) => a - b).join(", ")}`,
      nodes: [...repeatedSupport.keys()],
    });
  }

  // ---- Load paths: every part must reach a support.
  const floating = partList.filter((p) => !p.supported);
  if (g.fixed.length && floating.length) {
    const nodes = floating.flatMap((p) => p.nodes);
    add({
      id: "loadpath:floating",
      category: "loadpath",
      level: "error",
      title:
        floating.length === 1
          ? `${plural(nodes.length, "node")} have no path to a support`
          : `${floating.length} parts (${plural(nodes.length, "node")}) have no path to a support`,
      detail:
        "Loads on these parts cannot reach the ground. Connect them with elements or constraints, or fix them.",
      nodes,
      elements: elementsOf(nodes),
    });
  } else if (g.fixed.length && partList.length)
    add({
      id: "loadpath:ok",
      category: "loadpath",
      level: "ok",
      title: partList.length === 1 ? "Every node reaches a support" : "Every part reaches a support",
    });
  // Supports with no element attached carry nothing.
  const idleSupports = g.fixed
    .map((f) => f.node)
    .filter((t) => index.has(t) && !adjacency.has(t) && !constrained.has(t));
  if (idleSupports.length)
    add({
      id: "loadpath:idle-support",
      category: "loadpath",
      level: "info",
      title: `${plural(idleSupports.length, "support")} carry no element`,
      detail: `Nodes ${list(idleSupports)} are fixed but nothing is attached.`,
      nodes: idleSupports,
    });

  // ---- Constraints.
  const cs = g.constraints ?? [];
  if (cs.length) {
    const dangling = new Set<number>(),
      self: number[] = [],
      chained = new Set<number>(),
      multiple = new Set<number>(),
      fixedSlaves = new Set<number>();
    const slaveCount = new Map<number, number>();
    const slaves = new Set<number>();
    for (const k of cs) for (const t of k.constrained) slaves.add(t);
    for (const k of cs) {
      if (!index.has(k.retained)) dangling.add(k.retained);
      if (k.constrained.includes(k.retained)) self.push(k.retained);
      if (slaves.has(k.retained)) chained.add(k.retained);
      for (const t of k.constrained) {
        if (!index.has(t)) dangling.add(t);
        slaveCount.set(t, (slaveCount.get(t) ?? 0) + 1);
        if (supported.has(t)) fixedSlaves.add(t);
      }
    }
    for (const [t, count] of slaveCount) if (count > 1) multiple.add(t);
    if (dangling.size)
      add({
        id: "constraints:missing",
        category: "constraints",
        level: "error",
        title: `Constraints name ${plural(dangling.size, "missing node")}`,
        detail: `Nodes ${list([...dangling])}`,
      });
    if (self.length)
      add({
        id: "constraints:self",
        category: "constraints",
        level: "error",
        title: `${plural(self.length, "constraint")} tie a node to itself`,
        nodes: self,
      });
    if (multiple.size)
      add({
        id: "constraints:multiple",
        category: "constraints",
        level: "warn",
        title: `${plural(multiple.size, "node")} are constrained more than once`,
        detail:
          "A DOF constrained by two multi-point constraints conflicts under the Plain and Transformation handlers.",
        nodes: [...multiple],
      });
    if (chained.size)
      add({
        id: "constraints:chained",
        category: "constraints",
        level: "warn",
        title: `${plural(chained.size, "retained node")} are themselves constrained`,
        detail: "Chained constraints need the Transformation handler to resolve in the right order.",
        nodes: [...chained],
      });
    if (fixedSlaves.size)
      add({
        id: "constraints:fixed",
        category: "constraints",
        level: "warn",
        title: `${plural(fixedSlaves.size, "constrained node")} are also supports`,
        detail: "A DOF that is both fixed and constrained can conflict; fix the retained node instead.",
        nodes: [...fixedSlaves],
      });
    if (!dangling.size && !self.length && !multiple.size && !chained.size && !fixedSlaves.size)
      add({
        id: "constraints:ok",
        category: "constraints",
        level: "ok",
        title: `${plural(cs.length, "constraint")} look consistent`,
      });
  }

  // ---- Mass and tributary mass by level.
  let totalMass: number[] | null = null,
    tributary: TributaryRow[] | null = null,
    unassignedMass = 0;
  if (g.masses) {
    const { nodes, values } = g.masses;
    const byNode = new Map<number, number[]>();
    const negative: number[] = [],
      onSupports: number[] = [];
    totalMass = [0, 0, 0];
    let supportMass = 0;
    for (let i = 0; i < nodes.length; i++) {
      const v = [values[3 * i] ?? 0, values[3 * i + 1] ?? 0, values[3 * i + 2] ?? 0];
      byNode.set(nodes[i], v);
      if (v.some((x) => x < 0 || !Number.isFinite(x))) negative.push(nodes[i]);
      for (let k = 0; k < 3; k++) totalMass[k] += v[k];
      if (supported.has(nodes[i]) && v.some((x) => x)) {
        onSupports.push(nodes[i]);
        supportMass += horizontal(v, vertical, trans);
      }
    }
    const horizontalTotal = horizontal(totalMass, vertical, trans);
    if (!nodes.length || totalMass.every((x) => !x))
      add({
        id: "mass:none",
        category: "mass",
        level: "warn",
        title: "No nodal mass",
        detail: "Transient and modal analyses need mass. Static analyses do not.",
      });
    else {
      if (negative.length)
        add({
          id: "mass:negative",
          category: "mass",
          level: "error",
          title: `${plural(negative.length, "node")} have negative or invalid mass`,
          detail: `Nodes ${list(negative)}`,
          nodes: negative,
        });
      const empty = [];
      for (let k = 0; k < trans; k++) if (k !== vertical && !totalMass[k]) empty.push(AXES[k]);
      if (empty.length)
        add({
          id: "mass:direction",
          category: "mass",
          level: "warn",
          title: `No mass in ${empty.join(" or ")}`,
          detail: "Ground motion in that direction excites nothing, and modal analysis finds no modes there.",
        });
      if (onSupports.length)
        add({
          id: "mass:supports",
          category: "mass",
          level: "info",
          title: `${plural(onSupports.length, "support")} carry mass`,
          detail:
            horizontalTotal > 0
              ? `${pct(supportMass / horizontalTotal)} of the horizontal mass sits on fixed DOFs and does not participate.`
              : "Mass on fixed DOFs does not participate.",
          nodes: onSupports,
        });
      add({
        id: "mass:total",
        category: "mass",
        level: "ok",
        title: `Total mass ${totalMass
          .slice(0, trans)
          .map((m, k) => `${AXES[k]} ${fmt(m)}`)
          .join(" · ")}`,
        detail: `${plural(nodes.length, "node")} carry mass`,
        nodes: nodes.filter((t) => byNode.get(t)?.some((x) => x)),
      });
    }
    // Tributary mass per level.
    const levels = input.levels ?? [];
    if (levels.length && horizontalTotal > 0) {
      const seen = new Set<number>();
      tributary = [...levels]
        .sort((a, b) => a.z - b.z)
        .map((level) => {
          const mass = [0, 0, 0];
          for (const t of level.nodes) {
            if (seen.has(t)) continue;
            seen.add(t);
            const v = byNode.get(t);
            if (v) for (let k = 0; k < 3; k++) mass[k] += v[k];
          }
          return {
            level: level.id,
            name: level.name ?? level.id,
            z: level.z,
            nodes: level.nodes.length,
            mass,
            share: horizontal(mass, vertical, trans) / horizontalTotal,
          };
        });
      unassignedMass = Math.max(0, 1 - tributary.reduce((a, r) => a + r.share, 0));
      const emptyLevels = tributary.slice(1).filter((r) => r.share === 0);
      if (emptyLevels.length)
        add({
          id: "mass:level-empty",
          category: "mass",
          level: "warn",
          title: `${plural(emptyLevels.length, "level")} carry no mass`,
          detail: `${emptyLevels.map((r) => r.name).join(", ")}. Seismic weight is usually lumped at every floor.`,
          nodes: emptyLevels.flatMap((r) => levels.find((l) => l.id === r.level)?.nodes ?? []),
        });
      const irregular: string[] = [];
      for (let i = 1; i < tributary.length; i++) {
        const r = tributary[i],
          neighbours = [tributary[i - 1], tributary[i + 1]].filter(
            (x) => x && x.share > 0 && x !== tributary[0],
          );
        if (r.share > 0 && neighbours.some((x) => r.share > 1.5 * x.share)) irregular.push(r.name);
      }
      if (irregular.length)
        add({
          id: "mass:irregular",
          category: "mass",
          level: "info",
          title: `Mass irregularity at ${irregular.join(", ")}`,
          detail: "These levels carry more than 150% of an adjacent level's mass.",
        });
      if (unassignedMass > 0.05)
        add({
          id: "mass:unassigned",
          category: "mass",
          level: "info",
          title: `${pct(unassignedMass)} of the mass is on no level`,
          detail: "Mass between levels is left out of storey shears and tributary sums.",
        });
    }
  }

  // ---- Properties: values that cannot be right in any unit system.
  if (input.properties) {
    const groups: [keyof Properties, string][] = [
      ["materials", "Material"],
      ["sections", "Section"],
      ["transforms", "Transformation"],
    ];
    let checked = 0;
    for (const [key, label] of groups)
      for (const p of input.properties[key] ?? []) {
        checked++;
        for (const problem of propertyProblems(p)) {
          add({
            id: `properties:${key}:${p.tag}:${problem.key}`,
            category: "properties",
            level: problem.level,
            title: `${label} ${p.tag} (${p.type}): ${problem.text}`,
            elements: g.elements
              .filter((e) => (key === "materials" ? e.material : e.section) === p.tag)
              .map((e) => e.id),
          });
        }
      }
    if (checked && !items.some((i) => i.category === "properties"))
      add({
        id: "properties:ok",
        category: "properties",
        level: "ok",
        title: `${plural(checked, "property", "properties")} have plausible values`,
      });
  }

  // ---- Equilibrium: support reactions against the weight of the vertical mass.
  let equilibrium: Equilibrium | null = null;
  const r = input.reactions;
  const balance = r?.nodalBalance;
  if (balance && "kind" in balance) {
    const formatVector = (values: number[]) =>
      values
        .slice(0, trans)
        .map((value, axis) => `${AXES[axis]} ${fmt(value)}`)
        .join(" · ");
    add({
      id: "equilibrium:transient",
      category: "equilibrium",
      level: "info",
      title:
        balance.status === "partial"
          ? `Partial force balance at frame ${balance.frame} (time ${fmt(balance.time)})`
          : "Transient force balance unavailable",
      detail:
        balance.status === "partial"
          ? `Applied (${formatVector(balance.applied)}). Reactions (${formatVector(balance.reaction)}). ` +
            `Nodal inertia (${formatVector(balance.inertia)}). Residual (${formatVector(balance.residual)}). ` +
            balance.reason
          : balance.reason + " Equilibrium is unverified.",
      nodes: r?.nodes,
    });
  } else if (r?.times?.length) {
    const frame = r.times.length - 1;
    const resultant = [r.fx[frame] ?? 0, r.fy[frame] ?? 0, r.fz[frame] ?? 0];
    const gravity = gravityFor(input.lengthUnit);
    const weight = gravity != null && totalMass ? totalMass[vertical] * gravity : null;
    const vertR = resultant[vertical];
    const ratio = weight ? Math.abs(vertR) / weight : null;
    equilibrium = { frame, resultant, weight, ratio, gravity };
    const text = resultant
      .slice(0, trans)
      .map((v, k) => `Σ${AXES[k]} ${fmt(v)}`)
      .join(" · ");
    if (balance && !("kind" in balance)) {
      add({
        id: "equilibrium:nodal",
        category: "equilibrium",
        level: balance.relative > 1e-5 ? "warn" : "ok",
        title: "Static force residual · " + fmt(balance.relative * 100) + "% of applied nodal load",
        detail:
          "Reactions plus known nodal forces at the final step. " +
          balance.residual
            .slice(0, trans)
            .map((v, i) => AXES[i] + " " + fmt(v))
            .join(" · ") +
          ". Check for unrecorded loads and restraints before interpreting the residual.",
        nodes: r.nodes,
      });
    }
    add({
      id: "equilibrium:resultant",
      category: "equilibrium",
      level: r.nodalBalance || ratio == null || ratio >= 0.95 ? "info" : "warn",
      title:
        ratio == null
          ? `Reactions at the last frame: ${text}`
          : `Vertical reactions carry ${pct(ratio)} of the nodal-mass weight`,
      detail:
        ratio == null
          ? weight == null && totalMass
            ? "Set a length unit (m, mm, in, ft) to compare reactions with the weight of the mass."
            : undefined
          : `${text}. Weight ${fmt(weight)} from mass ${fmt(totalMass[vertical])} × g. ` +
            "This comparison assumes consistent units, seconds and gravity-only loading. Dynamic forces and other applied loads can change the ratio.",
      nodes: r.nodes,
    });
  }

  // ---- Engine checks, kept as reported.
  for (const [i, k] of (input.engineChecks ?? []).entries())
    add({
      id: `engine:${k.code}:${i}`,
      category: "engine",
      level: k.level === "warn" ? "warn" : k.level === "error" ? "error" : k.code === "ok" ? "ok" : "info",
      title: k.message,
      nodes: k.nodes,
      elements: k.elements,
    });

  items.sort(
    (a, b) => ORDER.indexOf(a.category) - ORDER.indexOf(b.category) || RANK[b.level] - RANK[a.level],
  );
  const counts: Record<HealthLevel, number> = { error: 0, warn: 0, info: 0, ok: 0 };
  for (const i of items) counts[i.level]++;
  const categories = ORDER.filter((id) => items.some((i) => i.category === id)).map((id) => {
    const own = items.filter((i) => i.category === id);
    const level = own.reduce<HealthLevel>((a, i) => (RANK[i.level] > RANK[a] ? i.level : a), "ok");
    return { id, label: CATEGORY_LABELS[id], level, count: own.filter((i) => RANK[i.level] >= 2).length };
  });
  return {
    items,
    counts,
    categories,
    tributary,
    unassignedMass,
    equilibrium,
    stats: {
      nodes: n,
      elements: g.elements.length,
      supports: new Set(g.fixed.map((f) => f.node)).size,
      components: partList.length,
      totalMass,
      medianLength,
    },
  };
}

function horizontal(v: number[], vertical: number, trans: number) {
  let sum = 0,
    count = 0;
  for (let k = 0; k < trans; k++)
    if (k !== vertical) {
      sum += v[k];
      count++;
    }
  return count ? sum / count : v[0];
}

const fmt = (v: number) =>
  !Number.isFinite(v)
    ? String(v)
    : Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3)
      ? v.toExponential(3)
      : String(Number(v.toPrecision(4)));
const pct = (x: number) => `${Math.round(x * 1000) / 10}%`;

const STIFFNESS = /^(E|E0|Ec|Es|Ep|G|A|Iz|Iy|J|Avy|Avz|k|K|Fy|fy|Fu|area)$/;
/** Values no unit system makes valid: non-finite numbers, non-positive stiffness, impossible ratios. */
export function propertyProblems(p: Record<string, unknown>) {
  const out: { key: string; level: HealthLevel; text: string }[] = [];
  for (const [key, value] of Object.entries(p)) {
    if (key === "tag" || key === "fibers" || key === "cyclicTest" || typeof value !== "number") continue;
    if (!Number.isFinite(value)) out.push({ key, level: "error", text: `${key} is ${value}` });
    else if (STIFFNESS.test(key) && value <= 0)
      out.push({ key, level: "error", text: `${key} = ${fmt(value)} must be positive` });
    else if (key === "nu" && (value < -1 || value >= 0.5))
      out.push({ key, level: "warn", text: `Poisson's ratio ${fmt(value)} is outside −1 … 0.5` });
    else if (key === "b" && (value < 0 || value >= 1))
      out.push({ key, level: "warn", text: `hardening ratio b = ${fmt(value)} is outside 0 … 1` });
  }
  const E = num(p.E ?? p.E0 ?? p.Es),
    fy = num(p.Fy ?? p.fy);
  if (E > 0 && fy > 0 && fy / E > 0.05)
    out.push({
      key: "yield-strain",
      level: "warn",
      text: `yield strain Fy/E = ${fmt(fy / E)} is above 5%; check the units of Fy and E`,
    });
  const Ec = num(p.Ec ?? p.E),
    fc = Math.abs(num(p.fpc ?? p.fc));
  if (Ec > 0 && fc > 0 && fc / Ec > 0.02)
    out.push({
      key: "crush-strain",
      level: "warn",
      text: `fc/Ec = ${fmt(fc / Ec)} is implausibly large; check the units`,
    });
  return out;
}
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : NaN);
