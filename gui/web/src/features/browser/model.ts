// Model tree data for the browser: lazy groups, fixity patterns, basic checks and tag parsing.
// No DOM. Everything proportional to the model size is built once per geometry and cached.
import { nodeIndex, elementIndex, nodeElements, typeCounts } from "../../state/derived.js";

/** Children larger than this are split into buckets of BUCKET rows so expanding stays cheap. */
export const BUCKET = 1000;
const SPLIT = 2000;

/** Tree ids. One model item may appear under several groups, each with its own prefix. */
export const ID = {
  node: (tag) => "n:" + tag,
  element: (tag) => "e:" + tag,
  support: (tag) => "s:" + tag,
  mass: (tag) => "m:" + tag,
};

/**
 * An array-like that builds its items on first iteration. The kit tree reads `length` for
 * every row it flattens but only iterates the children of expanded rows.
 */
export class Lazy<T> {
  private items: T[] | null = null;
  constructor(
    readonly n: number,
    private readonly make: () => T[],
  ) {}
  get length() {
    return this.n;
  }
  [Symbol.iterator]() {
    if (!this.items) this.items = this.make();
    return this.items[Symbol.iterator]();
  }
  at(i: number) {
    if (!this.items) this.items = this.make();
    return this.items[i];
  }
}

const memo = new WeakMap();
function cached(obj, key, fn) {
  let m = memo.get(obj);
  if (!m) memo.set(obj, (m = {}));
  if (!(key in m)) m[key] = fn();
  return m[key];
}

/** DOF names by number for a model dimension. */
export function dofName(ndm, dof) {
  const names = ndm === 3 ? ["ux", "uy", "uz", "rx", "ry", "rz"] : ndm === 2 ? ["ux", "uy", "rz"] : ["ux"];
  return names[dof - 1] ?? "dof " + dof;
}

/** A readable name for a set of fixed DOFs. ndf may be null when the engine does not say. */
export function fixityName(ndm, dofs, ndf) {
  const d = [...dofs].sort((a, b) => a - b);
  const trans = ndm === 3 ? 3 : ndm === 2 ? 2 : 1;
  const all = ndf ?? (ndm === 3 ? 6 : ndm === 2 ? 3 : 1);
  const isPrefix = (n) => d.length === n && d.every((v, i) => v === i + 1);
  if (isPrefix(all) || (ndf != null && isPrefix(ndf))) return "Fixed";
  if (isPrefix(trans)) return ndf != null && ndf > trans ? "Pinned" : "Translations fixed";
  if (d.length === 1 && d[0] <= trans) return "Roller";
  return "Partial";
}

/** Fixed nodes grouped by DOF pattern, largest group first: [{key, dofs, tags}]. */
export function fixityGroups(g) {
  return cached(g, "fixity", () => {
    const groups = new Map();
    for (const { node, dofs } of g.fixed) {
      const sorted = [...dofs].sort((a, b) => a - b);
      const key = sorted.join(",");
      if (!groups.has(key)) groups.set(key, { key, dofs: sorted, tags: [] });
      groups.get(key).tags.push(node);
    }
    return [...groups.values()].sort((a, b) => b.tags.length - a.tags.length);
  });
}

/** Node tag to fixed DOF numbers. */
export const fixedByNode = (g) =>
  cached(g, "fixedByNode", () => new Map(g.fixed.map((f) => [f.node, f.dofs])));

/** Node tag to index in masses.nodes, and the summed translational mass. */
export function massInfo(g) {
  return cached(g, "mass", () => {
    if (!g.masses) return null;
    const { nodes, values } = g.masses;
    const byNode = new Map();
    const total = [0, 0, 0];
    let count = 0;
    for (let i = 0; i < nodes.length; i++) {
      const v = [values[3 * i] ?? 0, values[3 * i + 1] ?? 0, values[3 * i + 2] ?? 0];
      if (v[0] || v[1] || v[2]) count++;
      byNode.set(nodes[i], i);
      total[0] += v[0];
      total[1] += v[1];
      total[2] += v[2];
    }
    return { byNode, total, count };
  });
}

/** Nodes named by any constraint, retained or constrained. */
export const constrainedNodes = (g) =>
  cached(g, "constrained", () => {
    const set = new Set();
    for (const c of g.constraints ?? []) {
      set.add(c.retained);
      for (const t of c.constrained) set.add(t);
    }
    return set;
  });

/** Element tags of one type, in model order. */
export const elementsOfType = (g, type) =>
  cached(g, "type:" + type, () => {
    const out = [];
    for (const e of g.elements) if (e.type === type) out.push(e.id);
    return out;
  });

/** Position of every element within its type list, for bucket lookup. */
const positionInType = (g) =>
  cached(g, "typePos", () => {
    const pos = new Map(),
      seen = new Map();
    for (const e of g.elements) {
      const k = seen.get(e.type) ?? 0;
      pos.set(e.id, k);
      seen.set(e.type, k + 1);
    }
    return pos;
  });

/** Icon name for an element type. */
export function typeIcon(type) {
  if (/truss/i.test(type)) return "truss";
  if (/shell|quad|tri\d|plate|mitc|dkg|membrane|tri31/i.test(type)) return "shell";
  if (/brick|block|tet|20node|27node|ssp(?!.*quad)/i.test(type)) return "cube";
  if (/beam|column|frame/i.test(type)) return "beam";
  return "element";
}

/**
 * Basic checks computed from the geometry alone, when the engine has no checks route.
 * Linear in the model size; cached per geometry.
 */
export function basicChecks(g) {
  return cached(g, "checks", () => {
    const checks = [];
    const adjacency = nodeElements(g),
      index = nodeIndex(g),
      constrained = constrainedNodes(g);
    const free = g.nodeIds.filter((t) => !adjacency.has(t) && !constrained.has(t));
    const missing = [],
      repeated = [],
      coincident = [];
    const c = g.coords;
    for (const e of g.elements) {
      let bad = false;
      for (const t of e.nodes)
        if (!index.has(t)) {
          bad = true;
          break;
        }
      if (bad) {
        missing.push(e.id);
        continue;
      }
      if (new Set(e.nodes).size < e.nodes.length) {
        repeated.push(e.id);
        continue;
      }
      if (e.nodes.length === 2 && !/zero|link|spring|bearing|isolat|contact/i.test(e.type)) {
        const a = 3 * index.get(e.nodes[0]),
          b = 3 * index.get(e.nodes[1]);
        if (c[a] === c[b] && c[a + 1] === c[b + 1] && c[a + 2] === c[b + 2]) coincident.push(e.id);
      }
    }
    const list = (tags) => (tags.length <= 4 ? tags.join(", ") : tags.slice(0, 3).join(", ") + ", …");
    if (!g.fixed.length)
      checks.push({ level: "error", code: "no-supports", message: "The model has no supports" });
    if (missing.length)
      checks.push({
        level: "error",
        code: "missing-node",
        elements: missing,
        message: `${missing.length} element${missing.length > 1 ? "s" : ""} name a node that does not exist`,
      });
    if (free.length)
      checks.push({
        level: "error",
        code: "free-node",
        nodes: free,
        message:
          free.length === 1
            ? `Node ${free[0]} has no connected elements`
            : `${free.length} free nodes: ${list(free)}`,
      });
    if (repeated.length)
      checks.push({
        level: "warn",
        code: "repeated-node",
        elements: repeated,
        message: `${repeated.length} element${repeated.length > 1 ? "s" : ""} repeat a node: ${list(repeated)}`,
      });
    if (coincident.length)
      checks.push({
        level: "warn",
        code: "zero-length",
        elements: coincident,
        message: `${coincident.length} zero-length element${coincident.length > 1 ? "s" : ""}: ${list(coincident)}`,
      });
    if (g.masses && !g.masses.nodes.length)
      checks.push({
        level: "info",
        code: "no-mass",
        message: "No nodal mass: a transient or modal analysis needs mass",
      });
    return checks;
  });
}

/**
 * Parse a find-by-tag query: "1656", "n 1656", "node 1656", "e 4068", "element 12",
 * lists "n 1 2 3" and ranges "e 10-20". Returns { kind: "node"|"element"|null, tags } or null.
 */
export function parseFind(text) {
  const m = /^\s*(n|nd|node|nodes|e|el|ele|elem|element|elements)?\s*[:#]?\s*([\d\s,\-–]+)\s*$/i.exec(text);
  if (!m || !/\d/.test(m[2])) return null;
  const kind = m[1] ? (m[1][0].toLowerCase() === "n" ? "node" : "element") : null;
  const tags = [];
  // Spaces round a range dash belong to the range: "1 - 5" is "1-5".
  for (const part of m[2]
    .replace(/(\d)\s*([-–])\s*(?=\d)/g, "$1$2")
    .split(/[\s,]+/)
    .filter(Boolean)) {
    const r = /^(\d+)\s*[-–]\s*(\d+)$/.exec(part);
    if (r) {
      const a = Number(r[1]),
        b = Number(r[2]);
      for (let t = Math.min(a, b); t <= Math.max(a, b) && tags.length < 100000; t++) tags.push(t);
    } else if (/^\d+$/.test(part)) tags.push(Number(part));
    else return null;
  }
  return tags.length ? { kind, tags } : null;
}

/** Resolve a parsed query against a geometry. Returns { picks, kind, missing, ambiguous }. */
export function resolveFind(g, query) {
  const nodes = nodeIndex(g),
    elements = elementIndex(g);
  let kind = query.kind;
  if (!kind) {
    const n = query.tags.filter((t) => nodes.has(t)).length,
      e = query.tags.filter((t) => elements.has(t)).length;
    kind = n >= e ? (n ? "node" : e ? "element" : "node") : "element";
  }
  const has = kind === "node" ? nodes : elements;
  const found = query.tags.filter((t) => has.has(t));
  const other = kind === "node" ? elements : nodes;
  const ambiguous = !query.kind && found.length > 0 && query.tags.some((t) => other.has(t));
  return {
    kind,
    picks: found.map((tag) => ({ kind, tag })),
    missing: query.tags.length - found.length,
    ambiguous,
  };
}

/** Ancestors (outermost first) of the tree row for a node or element, matching the tree built below. */
export function ancestorsOf(g, pick) {
  if (pick.kind === "node") {
    const i = nodeIndex(g).get(pick.tag);
    if (i == null) return null;
    const out = ["g:nodes"];
    if (g.nodeIds.length > SPLIT) out.push("b:nodes:" + Math.floor(i / BUCKET));
    return out;
  }
  const i = elementIndex(g).get(pick.tag);
  if (i == null) return null;
  const type = g.elements[i].type;
  const out = ["g:elements", "g:type:" + type];
  const count = typeCounts(g).find(([t]) => t === type)?.[1] ?? 0;
  if (count > SPLIT) out.push(`b:type:${type}:${Math.floor(positionInType(g).get(pick.tag) / BUCKET)}`);
  return out;
}

/** Split a list of tags into lazy bucket rows when it is long, else a lazy list of rows. */
type Bucket<T> = {
  id: string;
  label: string;
  icon: string;
  count: number;
  bucket: boolean;
  children: Lazy<T>;
};

export function bucketed<T>(
  prefix: string,
  tags: number[] | (() => number[]),
  make: (tag: number) => T,
  label = "",
): Lazy<T | Bucket<T>> {
  const n = typeof tags === "function" ? tags().length : tags.length;
  const get = typeof tags === "function" ? tags : () => tags;
  if (n <= SPLIT) return new Lazy(n, () => get().map(make));
  const buckets = Math.ceil(n / BUCKET);
  return new Lazy(buckets, () => {
    const all = get();
    return Array.from({ length: buckets }, (_, b) => {
      const lo = b * BUCKET,
        hi = Math.min(n, lo + BUCKET);
      return {
        id: `b:${prefix}:${b}`,
        label: `${label}${all[lo]} – ${all[hi - 1]}`,
        icon: "list",
        count: hi - lo,
        bucket: true,
        children: new Lazy(hi - lo, () => all.slice(lo, hi).map(make)),
      };
    });
  });
}
