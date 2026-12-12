import type { Visibility } from "./types.js";
import { prepareSolids } from "./solids.js";
// Geometry preparation shared by the WebGL2 and Canvas 2D renderers. Pure JS, no DOM, no GL: the
// typed arrays here are what gets uploaded. Built once per geometry; the
// visibility and highlight subsets are rebuilt only when those sets change.

export const KIND_ELEMENT = 1,
  KIND_NODE = 2;
export const packId = (kind, index) => ((kind << 24) | (index + 1)) >>> 0;
export function unpackId(v) {
  if (!v) return null;
  return { kind: v >>> 24, index: (v & 0xffffff) - 1 };
}

// Local connectivity is independent of element tags. Keep triangulation edges
// separate from the physical mesh so shaded outlines never show face diagonals.
function surface(faces: number[][], mids: number[][] = [], centre?: number) {
  const triangles: number[] = [],
    outline: number[] = [];
  const seen = new Set<number>();
  function edge(a: number, b: number) {
    const key = Math.min(a, b) * 64 + Math.max(a, b);
    if (!seen.has(key)) outline.push(a, b);
    seen.add(key);
  }
  for (const face of faces) {
    const ring: number[] = [];
    for (let i = 0; i < face.length; i++) {
      const a = face[i],
        b = face[(i + 1) % face.length];
      const mid = mids.find(([u, v]) => (a === u && b === v) || (a === v && b === u))?.[2];
      ring.push(a);
      if (mid === undefined) edge(a, b);
      else {
        ring.push(mid);
        edge(a, mid);
        edge(mid, b);
      }
    }
    if (centre !== undefined) {
      for (let i = 0; i < ring.length; i++) triangles.push(ring[i], ring[(i + 1) % ring.length], centre);
    } else {
      // Clip the corners of a quadratic face, then fill its midside polygon.
      if (mids.length) {
        for (let i = 0; i < ring.length; i += 2)
          triangles.push(ring[(i + ring.length - 1) % ring.length], ring[i], ring[i + 1]);
      }
      const inner = mids.length ? ring.filter((_, i) => i % 2 === 1) : ring;
      for (let i = 2; i < inner.length; i++) triangles.push(inner[0], inner[i - 1], inner[i]);
    }
  }
  return { triangles, outline };
}
const tri = [[0, 1, 2]],
  quad = [[0, 1, 2, 3]];
const tet = [
  [0, 2, 1],
  [0, 1, 3],
  [1, 2, 3],
  [2, 0, 3],
];
const brick = [
  [0, 3, 2, 1],
  [4, 5, 6, 7],
  [0, 1, 5, 4],
  [1, 2, 6, 5],
  [2, 3, 7, 6],
  [3, 0, 4, 7],
];
const ringMids = (n: number, first: number, offset = 0) =>
  Array.from({ length: n }, (_, i) => [offset + i, offset + ((i + 1) % n), first + i]);
const triangle = surface(tri),
  panel = surface(quad),
  tetra = surface(tet),
  hexa = surface(brick);
const tri6 = surface(tri, ringMids(3, 3)),
  quad8 = surface(quad, ringMids(4, 4)),
  quad9 = surface(quad, ringMids(4, 4), 8);
// TenNodeTetrahedron numbers its last two midsides 3–4 then 2–4.
const tet10 = surface(tet, [...ringMids(3, 4), [0, 3, 7], [2, 3, 8], [1, 3, 9]]);
const brick20 = surface(brick, [
  ...ringMids(4, 8),
  ...ringMids(4, 12, 4),
  ...[0, 1, 2, 3].map((i) => [i, i + 4, i + 16]),
]);
const pfem = surface([[0, 2, 4]]),
  pml = surface(quad, [], 4),
  pmlSplit = surface([[0, 3, 1, 4]]);
const joint = surface([
  [0, 2, 4],
  [2, 1, 4],
  [1, 3, 4],
  [3, 0, 4],
  [2, 0, 5],
  [1, 2, 5],
  [3, 1, 5],
  [0, 3, 5],
]);
const masonry = surface([
  [11, 0, 1],
  [2, 3, 4],
  [5, 6, 7],
  [8, 9, 10],
  [1, 2, 4, 5, 7, 8, 10, 11],
]);
// Only the perimeter is a physical edge of a masonry infill.
masonry.outline = Array.from({ length: 12 }, (_, i) => [i, (i + 1) % 12]).flat();

function elementSurface(type: string, n: number) {
  if (n === 4) {
    if (/tetra/i.test(type)) return tetra;
    if (type === "N4BiaxialTruss" || type === "ASDEmbeddedNodeElement") return null;
    return panel;
  }
  if (n === 3 && !/contact/i.test(type)) return triangle;
  if (n === 8) return /quad|shell/i.test(type) ? quad8 : hexa;
  if (n === 9 && /quad|shell/i.test(type)) return quad9;
  if (n === 10 && /tetra/i.test(type)) return tet10;
  if (n === 20 && /brick/i.test(type)) return brick20;
  if (n === 6 && /tri/i.test(type)) return tri6;
  if ((n === 6 || n === 7) && type.startsWith("PFEMElement2D")) return pfem;
  if (n === 6 && type === "Joint3D") return joint;
  if (n === 6 && type === "QuadBeamEmbedContact") return panel;
  if (n === 5 && type.startsWith("PML2D")) return type === "PML2D_12" ? pml : pmlSplit;
  if (n === 5 && type === "Inno3DPnPJoint") return pml;
  if (n === 12 && /masonry|UnknownMovableObject/i.test(type)) return masonry;
  return null;
}
/**
 * @param {import("../contract.js").Geometry} g
 * @param {{ ndf?: number }} [info]
 */
export function prepareScene(g, info: { ndf?: number } = {}) {
  const n = g.nodeIds.length,
    ids = g.nodeIds,
    c = g.coords;
  let maxTag = 0;
  for (let i = 0; i < n; i++) if (ids[i] > maxTag) maxTag = ids[i];
  let look;
  if (maxTag < 4 * n + 1024) {
    const t = new Int32Array(maxTag + 1).fill(-1);
    for (let i = 0; i < n; i++) t[ids[i]] = i;
    look = (tag) => (tag >= 0 && tag <= maxTag ? t[tag] : -1);
  } else {
    const m = new Map();
    for (let i = 0; i < n; i++) m.set(ids[i], i);
    look = (tag) => m.get(tag) ?? -1;
  }
  const min = [Infinity, Infinity, Infinity],
    max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++)
    for (let k = 0; k < 3; k++) {
      const v = c[3 * i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  if (!n) (min.fill(0), max.fill(1));
  const centre = [0, 1, 2].map((k) => (min[k] + max[k]) / 2);
  const pos = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) pos[3 * i + k] = c[3 * i + k] - centre[k];
  const diag = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 1;

  // per-element primitives, in element order
  const ne = g.elements.length;
  const elemTag = new Int32Array(ne),
    elemType = new Uint16Array(ne),
    elemMark = new Int32Array(ne).fill(-1);
  const segStart = new Uint32Array(ne + 1),
    triStart = new Uint32Array(ne + 1),
    edgeStart = new Uint32Array(ne + 1);
  let halfDepth = 0;
  const segs = [],
    tris = [],
    edges = [];
  const typeId = new Map();
  const ix = new Int32Array(64);
  const same = (a, b) =>
    c[3 * a] === c[3 * b] && c[3 * a + 1] === c[3 * b + 1] && c[3 * a + 2] === c[3 * b + 2];
  for (let e = 0; e < ne; e++) {
    const el = g.elements[e];
    if (g.ndm === 2 && el.thickness > 0 && (el.nodes.length === 3 || el.nodes.length === 4))
      halfDepth = Math.max(halfDepth, el.thickness / 2);
    elemTag[e] = el.id;
    let t = typeId.get(el.type);
    if (t === undefined) typeId.set(el.type, (t = typeId.size));
    elemType[e] = t;
    segStart[e] = segs.length / 2;
    triStart[e] = tris.length / 3;
    edgeStart[e] = edges.length / 2;
    const nodes = el.nodes;
    let k = 0;
    for (let j = 0; j < nodes.length && k < 64; j++) {
      const i = look(nodes[j]);
      if (i >= 0) ix[k++] = i;
    }
    if (k === 0) continue;
    const full = k === nodes.length;
    if (k === 1 || (k === 2 && same(ix[0], ix[1]))) elemMark[e] = ix[0];
    else if (k === 2) segs.push(ix[0], ix[1]);
    else if (full) {
      const mesh = elementSurface(el.type, k);
      if (mesh) {
        for (const j of mesh.triangles) tris.push(ix[j]);
        for (const j of mesh.outline) edges.push(ix[j]);
        if (el.type === "QuadBeamEmbedContact" && k === 6) segs.push(ix[4], ix[5]);
      } else if (el.type === "N4BiaxialTruss" && k === 4) segs.push(ix[0], ix[1], ix[2], ix[3]);
      else if (el.type === "ASDEmbeddedNodeElement") {
        for (let j = 1; j < k; j++) segs.push(ix[0], ix[j]);
      } else for (let j = 0; j + 1 < k; j++) segs.push(ix[j], ix[j + 1]);
    }
  }
  segStart[ne] = segs.length / 2;
  triStart[ne] = tris.length / 3;
  edgeStart[ne] = edges.length / 2;

  // supports by fixity type
  const ndm = g.ndm || 3,
    nt = Math.min(ndm, 3);
  let rotations = info.ndf ? info.ndf > nt : false;
  if (!info.ndf) for (const f of g.fixed) if (f.dofs.some((d) => d > nt)) rotations = true;
  const nr = ndm === 2 ? 1 : 3;
  const supports = { fixed: [], pinned: [], roller: [], other: [] };
  const fixity = new Map();
  for (const f of g.fixed) {
    const i = look(f.node);
    if (i < 0) continue;
    let tr = 0,
      rot = 0;
    for (const d of f.dofs) {
      if (d >= 1 && d <= nt) tr++;
      else if (d > nt && d <= nt + nr) rot++;
    }
    const kind =
      tr === nt
        ? !rotations || rot >= nr
          ? "fixed"
          : "pinned"
        : tr > 0
          ? "roller"
          : rot > 0
            ? "other"
            : null;
    if (!kind) continue;
    supports[kind].push(i);
    fixity.set(i, kind);
  }
  // masses and constraints (optional in the contract)
  const massNodes = [],
    massValues = [];
  if (g.masses?.nodes) {
    g.masses.nodes.forEach((tag, j) => {
      const i = look(tag);
      if (i < 0) return;
      const v = g.masses.values.slice(3 * j, 3 * j + 3);
      if (v.some((x) => x)) (massNodes.push(i), massValues.push(Math.max(...v.map(Math.abs))));
    });
  }
  const links = [];
  const constraintTypes = new Set();
  for (const ct of g.constraints ?? []) {
    const r = look(ct.retained);
    if (r < 0) continue;
    constraintTypes.add(ct.type);
    for (const tag of ct.constrained) {
      const i = look(tag);
      if (i >= 0 && i !== r) links.push(r, i);
    }
  }

  // median member length, for the line-density fade
  const lens = [];
  const step = Math.max(1, Math.floor(segs.length / 2 / 4000));
  for (let s = 0; s < segs.length / 2; s += step) {
    const a = segs[2 * s],
      b = segs[2 * s + 1];
    lens.push(Math.hypot(c[3 * a] - c[3 * b], c[3 * a + 1] - c[3 * b + 1], c[3 * a + 2] - c[3 * b + 2]));
  }
  lens.sort((a, b) => a - b);
  const segLen = lens.length ? lens[lens.length >> 1] : diag / Math.sqrt(Math.max(1, n));

  return {
    src: g,
    n,
    ndm,
    look,
    coords: c,
    pos,
    centre,
    min,
    max,
    diag,
    halfDepth,
    radius: Math.hypot(diag / 2, halfDepth),
    nodeTags: ids,
    ne,
    elemTag,
    elemType,
    elemMark,
    types: [...typeId.keys()],
    segs: Uint32Array.from(segs),
    segStart,
    tris: Uint32Array.from(tris),
    triStart,
    edges: Uint32Array.from(edges),
    edgeStart,
    supports: mapValues(supports, (a) => Uint32Array.from(a)),
    fixity,
    massNodes: Uint32Array.from(massNodes),
    massValues: Float32Array.from(massValues),
    links: Uint32Array.from(links),
    constraintTypes: [...constraintTypes],
    supportGap: nearestGap(c, [...supports.fixed, ...supports.pinned, ...supports.roller, ...supports.other]),
    segLen,
    elemIndex: null,
    // solid members for the "solids" view (null when no element qualifies)
    solids: prepareSolids(g as Parameters<typeof prepareSolids>[0], look),
  };
}

const mapValues = (o, f) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, f(v)]));

/** Element tag to index, built on first use. */
export function elementLookup(s) {
  if (!s.elemIndex) {
    s.elemIndex = new Map();
    for (let e = 0; e < s.ne; e++) s.elemIndex.set(s.elemTag[e], e);
  }
  return s.elemIndex;
}

/**
 * Visible primitives for the current hide and isolate settings.
 * @param {ReturnType<typeof prepareScene>} s
 * @param {{ hiddenTypes?: Record<string, true>, hiddenElements?: Set<number>, isolatedElements?: Set<number> }} v
 */
export function buildVisibility(s, v: Visibility = {}) {
  const hiddenTypes = v.hiddenTypes ?? {},
    hidden = v.hiddenElements,
    iso = v.isolatedElements;
  const typeHidden = s.types.map((t) => !!hiddenTypes[t]);
  const filtering = typeHidden.some(Boolean) || hidden?.size > 0 || iso?.size > 0;
  const show = new Uint8Array(s.ne);
  let elementsShown = 0,
    nSeg = 0,
    nTri = 0,
    nEdge = 0,
    nMark = 0;
  for (let e = 0; e < s.ne; e++) {
    const tag = s.elemTag[e];
    const ok =
      !typeHidden[s.elemType[e]] && !(hidden && hidden.has(tag)) && !(iso && iso.size && !iso.has(tag));
    if (!ok) continue;
    elementsShown++;
    show[e] = 1;
    nSeg += s.segStart[e + 1] - s.segStart[e];
    nTri += s.triStart[e + 1] - s.triStart[e];
    nEdge += s.edgeStart[e + 1] - s.edgeStart[e];
    if (s.elemMark[e] >= 0) nMark++;
  }
  const lines = new Uint32Array(2 * nSeg),
    tris = new Uint32Array(3 * nTri),
    edges = new Uint32Array(2 * nEdge);
  const marks = new Uint32Array(nMark);
  // ID pass: interleaved [node, id] per vertex
  const idLines = new Uint32Array(4 * nSeg),
    idTris = new Uint32Array(6 * nTri),
    idMarks = new Uint32Array(2 * nMark);
  const idEdges = new Uint32Array(4 * nEdge);
  const nodeOn = new Uint8Array(s.n);
  let a = 0,
    b = 0,
    d = 0,
    m = 0;
  // faces and outlines of solid elements go last, so the solids view can skip them
  const solid = s.solids?.mask;
  const faces = (e, id) => {
    for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++) {
      for (let k = 0; k < 3; k++) {
        const i = s.tris[3 * q + k];
        tris[3 * b + k] = i;
        idTris[6 * b + 2 * k] = i;
        idTris[6 * b + 2 * k + 1] = id;
        nodeOn[i] = 1;
      }
      b++;
    }
    for (let q = s.edgeStart[e]; q < s.edgeStart[e + 1]; q++) {
      const i = s.edges[2 * q],
        j = s.edges[2 * q + 1];
      edges[2 * d] = i;
      edges[2 * d + 1] = j;
      idEdges[4 * d] = i;
      idEdges[4 * d + 1] = id;
      idEdges[4 * d + 2] = j;
      idEdges[4 * d + 3] = id;
      d++;
    }
  };
  for (let e = 0; e < s.ne; e++) {
    if (!show[e]) continue;
    const id = packId(KIND_ELEMENT, e);
    for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++) {
      const i = s.segs[2 * q],
        j = s.segs[2 * q + 1];
      lines[2 * a] = i;
      lines[2 * a + 1] = j;
      idLines[4 * a] = i;
      idLines[4 * a + 1] = id;
      idLines[4 * a + 2] = j;
      idLines[4 * a + 3] = id;
      nodeOn[i] = nodeOn[j] = 1;
      a++;
    }
    if (!solid?.[e]) faces(e, id);
    if (s.elemMark[e] >= 0) {
      const i = s.elemMark[e];
      marks[m] = i;
      idMarks[2 * m] = i;
      idMarks[2 * m + 1] = id;
      nodeOn[i] = 1;
      m++;
    }
  }
  const trisFlat = b,
    edgesFlat = d;
  if (solid) for (let e = 0; e < s.ne; e++) if (show[e] && solid[e]) faces(e, packId(KIND_ELEMENT, e));
  // with nothing filtered, free nodes stay visible (a model check wants to see them)
  if (!filtering) nodeOn.fill(1);
  let nn = 0;
  for (let i = 0; i < s.n; i++) nn += nodeOn[i];
  const nodes = new Uint32Array(nn),
    idNodes = new Uint32Array(2 * nn);
  for (let i = 0, k = 0; i < s.n; i++) {
    if (!nodeOn[i]) continue;
    nodes[k] = i;
    idNodes[2 * k] = i;
    idNodes[2 * k + 1] = packId(KIND_NODE, i);
    k++;
  }
  const keep = (arr) => Uint32Array.from(Array.prototype.filter.call(arr, (i) => nodeOn[i]));
  const links = [];
  for (let k = 0; k < s.links.length; k += 2)
    if (nodeOn[s.links[k]] && nodeOn[s.links[k + 1]]) links.push(s.links[k], s.links[k + 1]);
  const massKeep = [];
  for (let k = 0; k < s.massNodes.length; k++) if (nodeOn[s.massNodes[k]]) massKeep.push(s.massNodes[k]);
  return {
    show,
    elementsShown,
    nodeOn,
    lines,
    tris,
    edges,
    marks,
    nodes,
    /** Triangle and outline counts that exclude solid elements (they come last). */
    trisFlat,
    edgesFlat,
    idLines,
    idTris,
    idEdges,
    idMarks,
    idNodes,
    supports: mapValues(s.supports, keep),
    masses: Uint32Array.from(massKeep),
    links: Uint32Array.from(links),
  };
}

/**
 * Line, face and node primitives for a set of element and node indices
 * (selection or hover highlight).
 */
export function buildSubset(s, elems, nodes) {
  const lines = [],
    tris = [],
    points = [];
  for (const e of elems) {
    for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++) lines.push(s.segs[2 * q], s.segs[2 * q + 1]);
    for (let q = s.edgeStart[e]; q < s.edgeStart[e + 1]; q++) lines.push(s.edges[2 * q], s.edges[2 * q + 1]);
    for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++)
      tris.push(s.tris[3 * q], s.tris[3 * q + 1], s.tris[3 * q + 2]);
    if (s.elemMark[e] >= 0) points.push(s.elemMark[e]);
  }
  for (const i of nodes) points.push(i);
  return { lines: Uint32Array.from(lines), tris: Uint32Array.from(tris), points: Uint32Array.from(points) };
}

/** Node indices of an element (resolved, deduplicated). */
export function elementNodes(s, e) {
  const out = new Set<number>();
  for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++) out.add(s.segs[2 * q]).add(s.segs[2 * q + 1]);
  for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++)
    out
      .add(s.tris[3 * q])
      .add(s.tris[3 * q + 1])
      .add(s.tris[3 * q + 2]);
  if (s.elemMark[e] >= 0) out.add(s.elemMark[e]);
  return [...out];
}

/** Median distance from a support to its nearest other support (sampled). */
function nearestGap(c, list) {
  if (list.length < 2) return Infinity;
  const step = Math.max(1, Math.floor(list.length / 200));
  const gaps = [];
  for (let a = 0; a < list.length; a += step) {
    const i = list[a];
    let best = Infinity;
    for (const j of list) {
      if (j === i) continue;
      const d = Math.hypot(c[3 * i] - c[3 * j], c[3 * i + 1] - c[3 * j + 1], c[3 * i + 2] - c[3 * j + 2]);
      if (d > 0 && d < best) best = d;
    }
    if (best < Infinity) gaps.push(best);
  }
  gaps.sort((a, b) => a - b);
  return gaps.length ? gaps[gaps.length >> 1] : Infinity;
}
