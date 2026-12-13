// Solid members for the "solids" view. Pure JS, no DOM, no GL.
//
// Every profile (a beam outline) and the shell slab is a small template mesh,
// triangulated once and shared by all elements that use it: the renderers draw
// each template instanced, so memory grows with the number of distinct
// profiles, not with element count. A template vertex is placed relative to the
// element's (deformed) nodes:
//   beam  a_tpl = (y, z, t, 0)  ->  lerp(a, b, t) + y * yAxis + z * zAxis
//   shell a_tpl = (corner, side, 0, 1)  ->  node[corner] + side * thickness/2 * normal
// where the beam frame follows OpenSees CrdTransf3d (y = vecxz x x, z = x x y),
// recomputed from the deformed chord so solids follow the deflected shape.

export type Profile = { loops: number[][][]; materials?: string[] };
type SolidSource = {
  id: number;
  type: string;
  nodes: number[];
  profile?: string | null;
  vecxz?: number[] | null;
  thickness?: number | null;
  material?: string | null;
  section?: string | null;
};

export const KIND_BEAM = 0,
  KIND_SHELL = 1;
/** Instance layout: uvec4 nodes, vec4 extra (beam vecxz | shell thickness in w), uint id, rgba8. */
export const INSTANCE_WORDS = 10,
  INSTANCE_STRIDE = INSTANCE_WORDS * 4;

export interface Template {
  key: string;
  /** 4 floats per vertex (see above). */
  verts: Float32Array;
  /** rgba8 per vertex: a loop's own material colour, alpha 0 when it has none. */
  colors: Uint8Array;
  tris: Uint32Array;
  edges: Uint32Array;
}

export interface Solids {
  count: number;
  /** 1 where the element is drawn as a solid. */
  mask: Uint8Array;
  /** Template index per element, -1 when not solid. */
  group: Int32Array;
  templates: Template[];
  /** Combined template arrays (indices already offset into verts). */
  verts: Float32Array;
  colors: Uint8Array;
  index: Uint32Array;
  ranges: { tri: [number, number]; edge: [number, number] }[];
  nodes: Uint32Array; // 4 per element
  extra: Float32Array; // 4 per element
  color: Uint8Array; // rgb per element (default material/section colour)
}

// ---- default colours --------------------------------------------------------

const PALETTE = [
  [122, 146, 170], // steel blue-grey
  [184, 164, 132], // sand
  [128, 160, 132], // sage
  [176, 128, 120], // brick
  [140, 132, 172], // lavender
  [110, 160, 168], // teal
  [190, 150, 96], // ochre
  [150, 150, 150], // grey
  [168, 120, 150], // plum
  [120, 140, 110], // olive
];

/** Predictable colour for a material, section or profile name. */
export function materialColor(key: string): number[] {
  const k = key.toLowerCase();
  if (/concrete|conc\b|grout|masonry/.test(k)) return [178, 174, 166];
  if (/rebar|reinf|steel|stl/.test(k)) return [118, 138, 160];
  if (/timber|wood|glulam|clt/.test(k)) return [190, 152, 104];
  if (/alum/.test(k)) return [160, 172, 182];
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619);
  return PALETTE[(h >>> 0) % PALETTE.length];
}

// ---- templates -----------------------------------------------------------------

const SHELL_KEY = "shell";

function shellTemplate(): Template {
  const verts = new Float32Array(32);
  for (let c = 0; c < 4; c++)
    for (let s = 0; s < 2; s++) verts.set([c, s ? 1 : -1, 0, KIND_SHELL], 4 * (2 * c + s));
  const tris = [1, 3, 5, 1, 5, 7, 0, 2, 4, 0, 4, 6];
  const edges = [];
  for (let c = 0; c < 4; c++) {
    const a = 2 * c,
      b = 2 * ((c + 1) % 4);
    tris.push(a, b, b + 1, a, b + 1, a + 1);
    edges.push(a, b, a + 1, b + 1, a, a + 1);
  }
  return {
    key: SHELL_KEY,
    verts,
    colors: new Uint8Array(32),
    tris: Uint32Array.from(tris),
    edges: Uint32Array.from(edges),
  };
}

const area = (p: number[][]) => {
  let s = 0;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) s += p[j][0] * p[i][1] - p[i][0] * p[j][1];
  return s / 2;
};
/** Clean loops: finite [y, z] pairs, closing duplicate and repeats dropped, at least 3 points. */
function cleanLoops(p: Profile) {
  const out: { pts: number[][]; mat: string | null }[] = [];
  (p?.loops ?? []).forEach((loop, li) => {
    if (!Array.isArray(loop)) return;
    const pts: number[][] = [];
    for (const q of loop) {
      if (!q || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) continue;
      const last = pts[pts.length - 1];
      if (last && last[0] === q[0] && last[1] === q[1]) continue;
      pts.push([+q[0], +q[1]]);
    }
    while (pts.length > 1 && pts[0][0] === pts[pts.length - 1][0] && pts[0][1] === pts[pts.length - 1][1])
      pts.pop();
    if (pts.length >= 3 && Math.abs(area(pts)) > 0) out.push({ pts, mat: p.materials?.[li] ?? null });
  });
  return out;
}

// Each traced patch is a filled polygon. Annuli arrive as adjacent sectors.
// Never infer a hole from a shared corner or from overlapping web and flange patches.
function triangulate(pts: number[][]): number[] {
  const out: number[] = [];
  const v = pts.map((_, i) => i);
  if (area(pts) < 0) v.reverse();
  const cross = (a: number, b: number, c: number) =>
    (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) - (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0]);
  const same = (a: number, b: number) => pts[a][0] === pts[b][0] && pts[a][1] === pts[b][1];
  let guard = 0;
  while (v.length > 3 && guard++ < 10000) {
    let clipped = false;
    for (let k = 0; k < v.length; k++) {
      const a = v[(k + v.length - 1) % v.length],
        b = v[k],
        c = v[(k + 1) % v.length];
      if (cross(a, b, c) <= 0) continue;
      let ear = true;
      for (const p of v) {
        if (p === a || p === b || p === c || same(p, a) || same(p, b) || same(p, c)) continue;
        if (cross(a, b, p) >= 0 && cross(b, c, p) >= 0 && cross(c, a, p) >= 0) {
          ear = false;
          break;
        }
      }
      if (!ear) continue;
      out.push(a, b, c);
      v.splice(k, 1);
      clipped = true;
      break;
    }
    if (!clipped) {
      for (let k = 1; k + 1 < v.length; k++) out.push(v[0], v[k], v[k + 1]);
      return out;
    }
  }
  if (v.length === 3) out.push(v[0], v[1], v[2]);
  return out;
}

/** Template for an extruded outline; null when no loop survives cleaning. */
export function profileTemplate(key: string, p: Profile): Template | null {
  const loops = cleanLoops(p);
  if (!loops.length) return null;
  const nv = loops.reduce((s, l) => s + l.pts.length, 0);
  const verts = new Float32Array(8 * nv),
    colors = new Uint8Array(8 * nv);
  const tris: number[] = [],
    edges: number[] = [];
  let at = 0;
  for (const l of loops) {
    const cap = triangulate(l.pts);
    for (const k of cap) tris.push(2 * (at + k));
    for (const k of cap) tris.push(2 * (at + k) + 1);
    const col = l.mat ? materialColor(l.mat) : null;
    const n = l.pts.length;
    for (let i = 0; i < n; i++) {
      const [y, z] = l.pts[i];
      for (let t = 0; t < 2; t++) {
        const vi = 2 * (at + i) + t;
        verts.set([y, z, t, KIND_BEAM], 4 * vi);
        if (col) colors.set([col[0], col[1], col[2], 255], 4 * vi);
      }
    }
    for (let i = 0; i < n; i++) {
      const a = 2 * (at + i),
        b = 2 * (at + ((i + 1) % n));
      tris.push(a, b, b + 1, a, b + 1, a + 1);
      edges.push(a, b, a + 1, b + 1);
      // longitudinal edge only at a real corner, so round tubes stay smooth
      const p0 = l.pts[(i + n - 1) % n],
        p1 = l.pts[i],
        p2 = l.pts[(i + 1) % n];
      const u = [p1[0] - p0[0], p1[1] - p0[1]],
        w = [p2[0] - p1[0], p2[1] - p1[1]];
      const cos = (u[0] * w[0] + u[1] * w[1]) / (Math.hypot(...u) * Math.hypot(...w) || 1);
      if (cos < 0.9) edges.push(a, a + 1);
    }
    at += n;
  }
  return { key, verts, colors, tris: Uint32Array.from(tris), edges: Uint32Array.from(edges) };
}

// ---- per-element preparation -------------------------------------------------

/**
 * Decide which elements become solids and with which template.
 * Beams need a known profile. Shells need a thickness. Everything else
 * keeps its lines and faces.
 */
export function prepareSolids(
  g: { ndm?: number; coords: ArrayLike<number>; elements: SolidSource[]; profiles?: Record<string, Profile> },
  look: (tag: number) => number,
): Solids | null {
  const ne = g.elements.length,
    c = g.coords;
  const mask = new Uint8Array(ne),
    group = new Int32Array(ne).fill(-1);
  const nodes = new Uint32Array(4 * ne),
    extra = new Float32Array(4 * ne),
    color = new Uint8Array(3 * ne);
  const templates: Template[] = [];
  const byKey = new Map<string, number>();
  const failed = new Set<string>();
  const templateFor = (key: string, make: () => Template | null) => {
    let t = byKey.get(key);
    if (t !== undefined) return t;
    if (failed.has(key)) return -1;
    const tpl = make();
    if (!tpl) return (failed.add(key), -1);
    byKey.set(key, (t = templates.length));
    templates.push(tpl);
    return t;
  };
  const profiles = g.profiles ?? {};
  const planar = (g.ndm ?? 3) < 3;
  let count = 0;
  const ix = [0, 0, 0, 0];
  for (let e = 0; e < ne; e++) {
    const el = g.elements[e];
    const k = el.nodes.length;
    if (k < 2 || k > 4) continue;
    let ok = true;
    for (let j = 0; j < k; j++) if ((ix[j] = look(el.nodes[j])) < 0) ok = false;
    if (!ok) continue;
    const th = Number(el.thickness),
      thick = th > 0 && Number.isFinite(th) ? th : 0;
    let t = -1;
    if (k === 2) {
      const a = ix[0],
        b = ix[1];
      const d = [c[3 * b] - c[3 * a], c[3 * b + 1] - c[3 * a + 1], c[3 * b + 2] - c[3 * a + 2]];
      const L = Math.hypot(d[0], d[1], d[2]);
      if (!(L > 0)) continue;
      const name = el.profile;
      if (name && profiles[name])
        t = templateFor("p:" + name, () => profileTemplate("p:" + name, profiles[name]));
      if (t < 0) continue;
      let v = el.vecxz;
      if (!(v && v.length >= 3 && v.every(Number.isFinite))) v = defaultVecxz(d, L, planar);
      nodes.set([a, b, b, b], 4 * e);
      extra.set([v[0], v[1], v[2], 0], 4 * e);
    } else {
      if (!thick) continue;
      t = templateFor(SHELL_KEY, shellTemplate);
      nodes.set([ix[0], ix[1], ix[2], k === 4 ? ix[3] : ix[2]], 4 * e);
      extra.set([0, 0, 0, thick], 4 * e);
    }
    mask[e] = 1;
    group[e] = t;
    count++;
    const key = el.material ?? el.section ?? el.profile ?? el.type;
    color.set(materialColor(String(key)), 3 * e);
  }
  if (!count) return null;
  // combine templates into one vertex/index buffer
  let nv = 0,
    ni = 0;
  for (const t of templates) ((nv += t.verts.length / 4), (ni += t.tris.length + t.edges.length));
  const verts = new Float32Array(4 * nv),
    colors = new Uint8Array(4 * nv),
    index = new Uint32Array(ni);
  const ranges = [];
  let vo = 0,
    io = 0;
  for (const t of templates) {
    verts.set(t.verts, 4 * vo);
    colors.set(t.colors, 4 * vo);
    const tri: [number, number] = [io, t.tris.length];
    for (let i = 0; i < t.tris.length; i++) index[io++] = t.tris[i] + vo;
    const edge: [number, number] = [io, t.edges.length];
    for (let i = 0; i < t.edges.length; i++) index[io++] = t.edges[i] + vo;
    ranges.push({ tri, edge });
    vo += t.verts.length / 4;
  }
  return { count, mask, group, templates, verts, colors, index, ranges, nodes, extra, color };
}

/**
 * Orientation when the model gives none: planar models use global Z (the
 * OpenSees 2D convention); in 3D, local z is horizontal so the section depth
 * (local y) stands vertical, and vertical members use global X.
 */
function defaultVecxz(d: number[], L: number, planar: boolean) {
  if (planar) return [0, 0, 1];
  const x = [d[0] / L, d[1] / L, d[2] / L];
  if (Math.abs(x[2]) > 0.95) return [1, 0, 0];
  const h = Math.hypot(x[0], x[1]);
  return [-x[1] / h, x[0] / h, 0];
}

/**
 * Pack instances of the given elements, grouped by template.
 * `override(e)` returns an rgb (0..1) colour that wins over everything (category colouring).
 */
export function buildInstances(
  s: Solids,
  elems: Iterable<number>,
  id: (e: number) => number,
  override?: ((e: number) => number[] | null) | null,
) {
  const per: number[][] = s.templates.map(() => []);
  for (const e of elems) if (s.mask[e]) per[s.group[e]].push(e);
  let total = 0;
  for (const list of per) total += list.length;
  const buf = new ArrayBuffer(Math.max(1, total) * INSTANCE_STRIDE);
  const u32 = new Uint32Array(buf),
    f32 = new Float32Array(buf),
    u8 = new Uint8Array(buf);
  const groups: { template: number; first: number; count: number }[] = [];
  let at = 0;
  per.forEach((list, template) => {
    if (!list.length) return;
    groups.push({ template, first: at, count: list.length });
    for (const e of list) {
      const w = at * INSTANCE_WORDS;
      u32.set(s.nodes.subarray(4 * e, 4 * e + 4), w);
      f32.set(s.extra.subarray(4 * e, 4 * e + 4), w + 4);
      u32[w + 8] = id(e);
      const o = override?.(e);
      const b = 4 * (w + 9);
      if (o) {
        u8[b] = Math.round(o[0] * 255);
        u8[b + 1] = Math.round(o[1] * 255);
        u8[b + 2] = Math.round(o[2] * 255);
        u8[b + 3] = 255;
      } else {
        u8[b] = s.color[3 * e];
        u8[b + 1] = s.color[3 * e + 1];
        u8[b + 2] = s.color[3 * e + 2];
        u8[b + 3] = 128;
      }
      at++;
    }
  });
  return { data: u8.subarray(0, total * INSTANCE_STRIDE), groups, total };
}

/**
 * CPU placement of one element's template vertices (the shader's math), for the
 * canvas fallback. `pos(i, out)` writes a node's (deformed) position. Returns the template.
 */
export function placeSolid(
  s: Solids,
  e: number,
  pos: (i: number, out: number[]) => void,
  out: Float64Array,
): Template {
  const tpl = s.templates[s.group[e]];
  const n = s.nodes.subarray(4 * e, 4 * e + 4),
    x4 = s.extra.subarray(4 * e, 4 * e + 4);
  const v = tpl.verts,
    nv = v.length / 4;
  const q = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  if (v[3] === KIND_BEAM) {
    pos(n[0], q[0]);
    pos(n[1], q[1]);
    const a = q[0],
      b = q[1];
    let x = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const L = Math.hypot(x[0], x[1], x[2]) || 1;
    x = x.map((t) => t / L);
    let y = crossV([x4[0], x4[1], x4[2]], x);
    if (Math.hypot(y[0], y[1], y[2]) < 1e-6) y = crossV(Math.abs(x[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], x);
    const ly = Math.hypot(y[0], y[1], y[2]);
    y = y.map((t) => t / ly);
    const z = crossV(x, y);
    for (let i = 0; i < nv; i++) {
      const sy = v[4 * i],
        sz = v[4 * i + 1],
        t = v[4 * i + 2];
      for (let k = 0; k < 3; k++) out[3 * i + k] = a[k] + t * (b[k] - a[k]) + sy * y[k] + sz * z[k];
    }
  } else {
    for (let k = 0; k < 4; k++) pos(n[k], q[k]);
    const tri = n[3] === n[2];
    const sub = (p: number[], r: number[]) => [p[0] - r[0], p[1] - r[1], p[2] - r[2]];
    let nn = tri ? crossV(sub(q[1], q[0]), sub(q[2], q[0])) : crossV(sub(q[2], q[0]), sub(q[3], q[1]));
    const l = Math.hypot(nn[0], nn[1], nn[2]);
    nn = l > 0 ? nn.map((t) => t / l) : [0, 0, 1];
    for (let i = 0; i < nv; i++) {
      const p = q[v[4 * i]],
        h = v[4 * i + 1] * 0.5 * x4[3];
      for (let k = 0; k < 3; k++) out[3 * i + k] = p[k] + h * nn[k];
    }
  }
  return tpl;
}

const crossV = (a: number[], b: number[]) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
