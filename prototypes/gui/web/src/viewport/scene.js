// Geometry preparation for the WebGL2 renderer. Pure JS, no DOM, no GL: the
// typed arrays here are what gets uploaded. Built once per geometry; the
// visibility and highlight subsets are rebuilt only when those sets change.

export const KIND_ELEMENT = 1, KIND_NODE = 2;
export const packId = (kind, index) => ((kind << 24) | (index + 1)) >>> 0;
export function unpackId(v) {
  if (!v) return null;
  return { kind: v >>> 24, index: (v & 0xffffff) - 1 };
}

const BRICK = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
const BRICK_FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];

/**
 * @param {import("../contract.js").Geometry} g
 * @param {{ ndf?: number }} [info]
 */
export function prepareScene(g, info = {}) {
  const n = g.nodeIds.length, ids = g.nodeIds, c = g.coords;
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
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++)
    for (let k = 0; k < 3; k++) {
      const v = c[3 * i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  if (!n) min.fill(0), max.fill(1);
  const centre = [0, 1, 2].map((k) => (min[k] + max[k]) / 2);
  const pos = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) pos[3 * i + k] = c[3 * i + k] - centre[k];
  const diag = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 1;

  // per-element primitives, in element order
  const ne = g.elements.length;
  const elemTag = new Int32Array(ne), elemType = new Uint16Array(ne), elemMark = new Int32Array(ne).fill(-1);
  const segStart = new Uint32Array(ne + 1), triStart = new Uint32Array(ne + 1), edgeStart = new Uint32Array(ne + 1);
  const segs = [], tris = [], edges = [];
  const typeId = new Map();
  const ix = new Int32Array(64);
  const same = (a, b) => c[3 * a] === c[3 * b] && c[3 * a + 1] === c[3 * b + 1] && c[3 * a + 2] === c[3 * b + 2];
  for (let e = 0; e < ne; e++) {
    const el = g.elements[e];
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
    else if ((k === 3 || k === 4) && full) {
      tris.push(ix[0], ix[1], ix[2]);
      if (k === 4) tris.push(ix[0], ix[2], ix[3]);
      for (let j = 0; j < k; j++) edges.push(ix[j], ix[(j + 1) % k]);
    } else if (k === 8 && full) {
      for (let j = 0; j < 24; j += 2) segs.push(ix[BRICK[j]], ix[BRICK[j + 1]]);
      // six faces for the shaded style (the 12 edges above are its outline)
      for (const [a, b, c, d] of BRICK_FACES) tris.push(ix[a], ix[b], ix[c], ix[a], ix[c], ix[d]);
    } else for (let j = 0; j + 1 < k; j++) segs.push(ix[j], ix[j + 1]);
  }
  segStart[ne] = segs.length / 2;
  triStart[ne] = tris.length / 3;
  edgeStart[ne] = edges.length / 2;

  // supports by fixity type
  const ndm = g.ndm || 3, nt = Math.min(ndm, 3);
  let rotations = info.ndf ? info.ndf > nt : false;
  if (!info.ndf) for (const f of g.fixed) if (f.dofs.some((d) => d > nt)) rotations = true;
  const nr = ndm === 2 ? 1 : 3;
  const supports = { fixed: [], pinned: [], roller: [], other: [] };
  const fixity = new Map();
  for (const f of g.fixed) {
    const i = look(f.node);
    if (i < 0) continue;
    let tr = 0, rot = 0;
    for (const d of f.dofs) {
      if (d >= 1 && d <= nt) tr++;
      else if (d > nt && d <= nt + nr) rot++;
    }
    const kind = tr === nt ? (!rotations || rot >= nr ? "fixed" : "pinned") : tr > 0 ? "roller" : rot > 0 ? "other" : null;
    if (!kind) continue;
    supports[kind].push(i);
    fixity.set(i, kind);
  }
  // masses and constraints (optional in the contract)
  const massNodes = [], massValues = [];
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
    const a = segs[2 * s], b = segs[2 * s + 1];
    lens.push(Math.hypot(c[3 * a] - c[3 * b], c[3 * a + 1] - c[3 * b + 1], c[3 * a + 2] - c[3 * b + 2]));
  }
  lens.sort((a, b) => a - b);
  const segLen = lens.length ? lens[lens.length >> 1] : diag / Math.sqrt(Math.max(1, n));

  return {
    src: g, n, ndm, look, coords: c, pos, centre, min, max, diag, radius: diag / 2,
    nodeTags: ids, ne, elemTag, elemType, elemMark, types: [...typeId.keys()],
    segs: Uint32Array.from(segs), segStart, tris: Uint32Array.from(tris), triStart,
    edges: Uint32Array.from(edges), edgeStart,
    supports: mapValues(supports, (a) => Uint32Array.from(a)), fixity,
    massNodes: Uint32Array.from(massNodes), massValues: Float32Array.from(massValues),
    links: Uint32Array.from(links), constraintTypes: [...constraintTypes],
    supportGap: nearestGap(c, [...supports.fixed, ...supports.pinned, ...supports.roller, ...supports.other]),
    segLen, elemIndex: null,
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
export function buildVisibility(s, v = {}) {
  const hiddenTypes = v.hiddenTypes ?? {}, hidden = v.hiddenElements, iso = v.isolatedElements;
  const typeHidden = s.types.map((t) => !!hiddenTypes[t]);
  const filtering = typeHidden.some(Boolean) || hidden?.size > 0 || iso?.size > 0;
  const show = new Uint8Array(s.ne);
  let elementsShown = 0, nSeg = 0, nTri = 0, nEdge = 0, nMark = 0;
  for (let e = 0; e < s.ne; e++) {
    const tag = s.elemTag[e];
    const ok = !typeHidden[s.elemType[e]] && !(hidden && hidden.has(tag)) && !(iso && iso.size && !iso.has(tag));
    if (!ok) continue;
    elementsShown++;
    show[e] = 1;
    nSeg += s.segStart[e + 1] - s.segStart[e];
    nTri += s.triStart[e + 1] - s.triStart[e];
    nEdge += s.edgeStart[e + 1] - s.edgeStart[e];
    if (s.elemMark[e] >= 0) nMark++;
  }
  const lines = new Uint32Array(2 * nSeg), tris = new Uint32Array(3 * nTri), edges = new Uint32Array(2 * nEdge);
  const marks = new Uint32Array(nMark);
  // ID pass: interleaved [node, id] per vertex
  const idLines = new Uint32Array(4 * nSeg), idTris = new Uint32Array(6 * nTri), idMarks = new Uint32Array(2 * nMark);
  const idEdges = new Uint32Array(4 * nEdge);
  const nodeOn = new Uint8Array(s.n);
  let a = 0, b = 0, d = 0, m = 0;
  for (let e = 0; e < s.ne; e++) {
    if (!show[e]) continue;
    const id = packId(KIND_ELEMENT, e);
    for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++) {
      const i = s.segs[2 * q], j = s.segs[2 * q + 1];
      lines[2 * a] = i; lines[2 * a + 1] = j;
      idLines[4 * a] = i; idLines[4 * a + 1] = id; idLines[4 * a + 2] = j; idLines[4 * a + 3] = id;
      nodeOn[i] = nodeOn[j] = 1;
      a++;
    }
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
      const i = s.edges[2 * q], j = s.edges[2 * q + 1];
      edges[2 * d] = i; edges[2 * d + 1] = j;
      idEdges[4 * d] = i; idEdges[4 * d + 1] = id; idEdges[4 * d + 2] = j; idEdges[4 * d + 3] = id;
      d++;
    }
    if (s.elemMark[e] >= 0) {
      const i = s.elemMark[e];
      marks[m] = i;
      idMarks[2 * m] = i; idMarks[2 * m + 1] = id;
      nodeOn[i] = 1;
      m++;
    }
  }
  // with nothing filtered, free nodes stay visible (a model check wants to see them)
  if (!filtering) nodeOn.fill(1);
  let nn = 0;
  for (let i = 0; i < s.n; i++) nn += nodeOn[i];
  const nodes = new Uint32Array(nn), idNodes = new Uint32Array(2 * nn);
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
    show, elementsShown, nodeOn, lines, tris, edges, marks, nodes, idLines, idTris, idEdges, idMarks, idNodes,
    supports: mapValues(s.supports, keep), masses: Uint32Array.from(massKeep), links: Uint32Array.from(links),
  };
}

/**
 * Line, face and node primitives for a set of element and node indices
 * (selection or hover highlight).
 */
export function buildSubset(s, elems, nodes) {
  const lines = [], tris = [], points = [];
  for (const e of elems) {
    for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++) lines.push(s.segs[2 * q], s.segs[2 * q + 1]);
    for (let q = s.edgeStart[e]; q < s.edgeStart[e + 1]; q++) lines.push(s.edges[2 * q], s.edges[2 * q + 1]);
    for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++) tris.push(s.tris[3 * q], s.tris[3 * q + 1], s.tris[3 * q + 2]);
    if (s.elemMark[e] >= 0) points.push(s.elemMark[e]);
  }
  for (const i of nodes) points.push(i);
  return { lines: Uint32Array.from(lines), tris: Uint32Array.from(tris), points: Uint32Array.from(points) };
}

/** Node indices of an element (resolved, deduplicated). */
export function elementNodes(s, e) {
  const out = new Set();
  for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++) out.add(s.segs[2 * q]).add(s.segs[2 * q + 1]);
  for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++) out.add(s.tris[3 * q]).add(s.tris[3 * q + 1]).add(s.tris[3 * q + 2]);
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
