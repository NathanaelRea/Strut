import type { FrameInput, Pick, RendererCallbacks } from "./types.js";
import { fitPadding } from "./fit-context.js";
// Canvas 2D Renderer. Projects every node once per draw into a Float32Array, fills element
// faces back to front (painter's algorithm) and batches strokes by colour bucket. Topology comes
// from the shared prepareScene, so quads, shells, higher-order and brick elements match WebGL2.
// Draws only on change, through rAF.
import * as cam from "./camera.js";
import { placeSolid } from "./solids.js";
import { prepareScene } from "./scene.js";
import { parseColor } from "./theme.js";

const BUCKETS = 16;
const PICK_PX = 7;
// painter's-algorithm solids get too slow past this many triangles; lines are drawn instead
const SOLID_TRI_CAP = 60000;
// past this many faces, faces are filled translucent by colour bucket without depth sorting
const FACE_SORT_CAP = 120000;
const COMPONENTS = { magnitude: 0, mag: 0, x: 1, ux: 1, y: 2, uy: 2, z: 3, uz: 3, scalar: 4, envelope: 4 };

/** @returns {import("./renderer.js").Renderer} */
// The fallback: result colouring, node and element picking and the orthographic camera.
// Options it does not draw (labels, supports by type, section cut, ...) are accepted and ignored.
export function createCanvas2dRenderer(canvas: HTMLCanvasElement, callbacks: RendererCallbacks = {}) {
  const emitPick = (pick: Pick | null, e?: PointerEvent) =>
    callbacks.onPick?.(pick, e?.shiftKey ? "add" : e?.ctrlKey || e?.metaKey ? "toggle" : "replace");
  const ctx = canvas.getContext("2d");
  const camera = cam.createCamera();
  let W = 1,
    H = 1,
    dpr = 1;
  let theme = readTheme();

  let geom = null; // prepared model
  let frame: FrameInput = { disp: null, scale: 1, colorMax: 0 };
  let opts = {
    selection: null as {
      nodes?: Iterable<number>;
      elements?: Iterable<number>;
      primary?: Pick;
    } | null,
    hiddenTypes: {},
    hiddenElements: null as ReadonlySet<number> | null,
    isolatedElements: null as ReadonlySet<number> | null,
    selectedNode: null,
    showUndeformed: true,
    nodes: false,
    supports: true,
    solids: false,
    solidOpacity: 1,
    style: "both" as string,
  };
  let P = new Float32Array(0); // projected (deformed) nodes, 2N
  let P0 = new Float32Array(0); // projected undeformed nodes, 2N
  let pending = 0;
  let autoFit = true,
    fitBounds = null;

  // ---- model preparation ------------------------------------------------

  function prepare(g) {
    const s = prepareScene(g);
    const n = s.n;
    const index = new Map<number, number>();
    for (let i = 0; i < n; i++) index.set(g.nodeIds[i], i);
    const elemIndex = new Map<number, number>();
    for (let e = 0; e < s.ne; e++) elemIndex.set(s.elemTag[e], e);
    // Supports: every translational dof fixed, or only some of them.
    const nt = Math.min(g.ndm, 3);
    const full = [],
      part = [];
    for (const f of g.fixed) {
      const i = index.get(f.node);
      if (i === undefined) continue;
      let k = 0;
      for (let d = 1; d <= nt; d++) if (f.dofs.includes(d)) k++;
      (k === nt ? full : part).push(i);
    }
    return {
      s,
      typicalLength: s.segLen,
      src: g,
      n,
      ne: s.ne,
      ndm: g.ndm,
      index,
      elemIndex,
      coords: Float64Array.from(g.coords),
      solids: s.solids,
      fixed: Int32Array.from(full),
      fixedPart: Int32Array.from(part),
      min: s.min,
      max: s.max,
      diag: s.diag,
      show: new Uint8Array(s.ne).fill(1),
      nodeOn: new Uint8Array(n).fill(1),
      selected: new Uint8Array(s.ne),
      t: new Float32Array(n), // coloured quantity mapped to 0..1
      world: new Float32Array(3 * n), // deformed world positions
    };
  }

  let triangleCount = 0;
  function applyHidden() {
    if (!geom) return;
    const g = geom,
      s = g.s;
    const typeHidden = s.types.map((t) => !!opts.hiddenTypes?.[t]);
    const hidden = opts.hiddenElements,
      iso = opts.isolatedElements;
    const filtering = typeHidden.some(Boolean) || hidden?.size > 0 || iso?.size > 0;
    g.nodeOn.fill(filtering ? 0 : 1);
    for (let e = 0; e < s.ne; e++) {
      const tag = s.elemTag[e];
      const ok = !typeHidden[s.elemType[e]] && !hidden?.has(tag) && !(iso?.size && !iso.has(tag));
      g.show[e] = ok ? 1 : 0;
      if (!ok || !filtering) continue;
      for (let q = s.segStart[e]; q < s.segStart[e + 1]; q++)
        g.nodeOn[s.segs[2 * q]] = g.nodeOn[s.segs[2 * q + 1]] = 1;
      for (let q = 3 * s.triStart[e]; q < 3 * s.triStart[e + 1]; q++) g.nodeOn[s.tris[q]] = 1;
      if (s.elemMark[e] >= 0) g.nodeOn[s.elemMark[e]] = 1;
    }
    triangleCount = g.solids ? solidTriangles(g) : 0;
  }

  function applySelection() {
    if (!geom) return;
    geom.selected.fill(0);
    for (const tag of opts.selection?.elements ?? []) {
      const e = geom.elemIndex.get(tag);
      if (e !== undefined) geom.selected[e] = 1;
    }
  }

  // ---- results ----------------------------------------------------------

  type Field = { lo: number; hi: number; diverging: boolean; comp: number };
  let field: Field | null = null;
  /** Maps the coloured quantity to 0..1 per node; null when nothing is coloured. */
  function computeField(disp): Field | null {
    const g = geom;
    const comp = COMPONENTS[frame.component] ?? 0;
    const scalar = frame.scalar && frame.scalar.length === g.n ? frame.scalar : null;
    if (comp === 4 ? !scalar : !disp) return null;
    const v = g.t;
    let min = Infinity,
      max = -Infinity;
    for (let i = 0; i < g.n; i++) {
      let x;
      if (comp === 4) x = scalar[i];
      else if (comp === 0) x = Math.hypot(disp[3 * i], disp[3 * i + 1], disp[3 * i + 2]);
      else x = disp[3 * i + comp - 1];
      v[i] = x;
      if (!g.nodeOn[i]) continue;
      if (x < min) min = x;
      if (x > max) max = x;
    }
    if (!(max >= min)) return null;
    const diverging = !!frame.signedScalar || (frame.source !== "envelope" && comp >= 1 && comp <= 3);
    let lo, hi;
    if (frame.range) [lo, hi] = frame.range;
    else if (diverging) ((hi = Math.max(Math.abs(min), Math.abs(max)) || 1e-30), (lo = -hi));
    else ((lo = 0), (hi = comp === 0 && frame.colorMax > 0 ? frame.colorMax : max > 0 ? max : 1e-30));
    if (!(hi > lo)) hi = lo + 1e-30;
    const inv = 1 / (hi - lo);
    for (let i = 0; i < g.n; i++) v[i] = Math.min(1, Math.max(0, (v[i] - lo) * inv));
    return { lo, hi, diverging, comp };
  }
  const bucketOf = (t) => Math.min(BUCKETS - 1, (t * BUCKETS) | 0);

  // ---- drawing ----------------------------------------------------------

  function invalidate() {
    if (!pending) pending = requestAnimationFrame(draw);
  }

  let lastDrawMs = 0;
  function draw() {
    const t0 = performance.now();
    drawInner();
    lastDrawMs = performance.now() - t0;
  }

  function deformedWorld(disp) {
    const g = geom,
      c = g.coords,
      w = g.world,
      sc = frame.scale;
    for (let k = 0; k < 3 * g.n; k++) w[k] = c[k] + (disp ? sc * disp[k] : 0);
  }

  function drawInner() {
    pending = 0;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, W, H);
    if (!geom) return;
    const g = geom,
      s = g.s;
    const disp = frame.disp && frame.disp.length === 3 * g.n ? frame.disp : null;
    const style = opts.style ?? "both";

    if (P.length !== 2 * g.n) ((P = new Float32Array(2 * g.n)), (P0 = new Float32Array(2 * g.n)));
    solidsActive = !!(opts.solids && g.solids) && triangleCount <= SOLID_TRI_CAP;
    cam.project(camera, W, H, g.coords, disp, frame.scale, P);
    deformedWorld(disp);
    ctx.lineJoin = "round";

    if (disp && opts.showUndeformed && frame.source !== "envelope") {
      cam.project(camera, W, H, g.coords, null, 1, P0);
      ctx.strokeStyle = theme.undeformed;
      ctx.lineWidth = 1;
      ctx.beginPath();
      addLines(P0, s.segs, s.segStart, -1, false);
      addLines(P0, s.edges, s.edgeStart, -1, true);
      ctx.stroke();
    }

    field = computeField(disp);
    const ramp = field ? theme.ramp : null;

    if (style !== "wireframe") drawFaces(ramp);

    // face outlines (shells, quads, triangles)
    if (style !== "shaded") {
      const wire = style === "wireframe";
      ctx.lineWidth = 1;
      ctx.globalAlpha = ramp && !wire ? 0.62 : 1;
      strokeBuckets(s.edges, s.edgeStart, true, ramp, theme.faceEdge);
      ctx.globalAlpha = 1;
    }
    // members and brick outlines
    ctx.lineWidth = 1.5;
    strokeBuckets(s.segs, s.segStart, false, ramp, theme.model);

    solidHits = null;
    if (solidsActive) {
      drawSolids(ramp);
      if (g.ndm === 2 && style === "both" && camera.el === Math.PI / 2) {
        ctx.beginPath();
        ctx.lineWidth = 0.8;
        ctx.strokeStyle = theme.faceEdge;
        for (let e = 0; e < g.ne; e++)
          if (g.show[e] && g.solids.mask[e]) {
            for (let q = s.edgeStart[e]; q < s.edgeStart[e + 1]; q++) {
              const a = 2 * s.edges[2 * q],
                b = 2 * s.edges[2 * q + 1];
              ctx.moveTo(P[a], P[a + 1]);
              ctx.lineTo(P[b], P[b + 1]);
            }
          }
        ctx.stroke();
      }
    }

    drawSelectedElements();

    // 1-node and zero-length elements
    ctx.fillStyle = theme.marker;
    for (let e = 0; e < g.ne; e++) {
      const i = s.elemMark[e];
      if (i < 0 || !g.show[e]) continue;
      const x = P[2 * i],
        y = P[2 * i + 1],
        size = g.ne <= 8 && s.elemMark.every((i) => i >= 0) ? 14 : 5;
      ctx.beginPath();
      ctx.moveTo(x, y - size);
      ctx.lineTo(x + size, y);
      ctx.lineTo(x, y + size);
      ctx.lineTo(x - size, y);
      ctx.fill();
    }

    // node dots only when nodes are far enough apart to read
    const spacing = (camera.zoom * g.diag) / Math.sqrt(Math.max(1, g.n));
    if (opts.nodes && spacing > 18 && g.n < 20000) {
      ctx.fillStyle = theme.node;
      ctx.beginPath();
      for (let i = 0; i < g.n; i++) if (g.nodeOn[i]) ctx.rect(P[2 * i] - 1.5, P[2 * i + 1] - 1.5, 3, 3);
      ctx.fill();
    }

    if (opts.supports) drawSupports(g);
    drawSelectedNodes();
    drawTriad(g.ndm);
    if (field) drawLegend();
  }

  // Element faces. Sorted back to front and shaded when few enough; otherwise translucent
  // fills batched by colour bucket.
  function drawFaces(ramp) {
    const g = geom,
      s = g.s,
      w = g.world,
      t = g.t;
    const skip = (e) => !g.show[e] || (solidsActive && g.solids.mask[e]);
    let count = 0;
    for (let e = 0; e < g.ne; e++) if (!skip(e)) count += s.triStart[e + 1] - s.triStart[e];
    if (!count) return;
    if (count > FACE_SORT_CAP) {
      ctx.globalAlpha = theme.dark ? 0.3 : 0.25;
      const nb = ramp ? BUCKETS : 1;
      for (let b = 0; b < nb; b++) {
        ctx.beginPath();
        let any = false;
        for (let e = 0; e < g.ne; e++) {
          if (skip(e)) continue;
          for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++) {
            const a = s.tris[3 * q],
              c = s.tris[3 * q + 1],
              d = s.tris[3 * q + 2];
            if (ramp && bucketOf((t[a] + t[c] + t[d]) / 3) !== b) continue;
            ctx.moveTo(P[2 * a], P[2 * a + 1]);
            ctx.lineTo(P[2 * c], P[2 * c + 1]);
            ctx.lineTo(P[2 * d], P[2 * d + 1]);
            ctx.closePath();
            any = true;
          }
        }
        if (any) ((ctx.fillStyle = ramp ? ramp[b] : theme.face), ctx.fill());
      }
      ctx.globalAlpha = 1;
      return;
    }
    const { r, u, d } = cam.basis(camera);
    const light = [0, 1, 2].map((k) => 0.8 * d[k] + 0.5 * u[k] - 0.2 * r[k]);
    const ll = Math.hypot(...light);
    const faceRgb = parseColor(theme.face).map((v) => v * 255);
    const selRgb = parseColor(theme.select).map((v) => v * 255);
    const rampRgb = ramp ? ramp.map((c) => parseColor(c).map((v) => v * 255)) : null;
    const depth = new Float32Array(count),
      tri = new Uint32Array(count),
      col = new Array<string>(count);
    let n = 0;
    for (let e = 0; e < g.ne; e++) {
      if (skip(e)) continue;
      const sel = g.selected[e];
      for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++) {
        const a = s.tris[3 * q],
          b = s.tris[3 * q + 1],
          c = s.tris[3 * q + 2];
        let dz = 0;
        for (let k = 0; k < 3; k++) dz += (w[3 * a + k] + w[3 * b + k] + w[3 * c + k]) * d[k];
        depth[n] = dz;
        tri[n] = q;
        let base, shade;
        if (rampRgb) ((base = rampRgb[bucketOf((t[a] + t[b] + t[c]) / 3)]), (shade = 1));
        else {
          const e1x = w[3 * b] - w[3 * a],
            e1y = w[3 * b + 1] - w[3 * a + 1],
            e1z = w[3 * b + 2] - w[3 * a + 2];
          const e2x = w[3 * c] - w[3 * a],
            e2y = w[3 * c + 1] - w[3 * a + 1],
            e2z = w[3 * c + 2] - w[3 * a + 2];
          const nx = e1y * e2z - e1z * e2y,
            ny = e1z * e2x - e1x * e2z,
            nz = e1x * e2y - e1y * e2x;
          const nl = Math.hypot(nx, ny, nz) * ll || 1;
          base = faceRgb;
          shade = 0.55 + 0.45 * Math.abs((nx * light[0] + ny * light[1] + nz * light[2]) / nl);
        }
        const m = sel ? 0.45 : 0;
        const ch = (k) => Math.round((base[k] * (1 - m) + selRgb[k] * m) * shade);
        col[n] = `rgb(${ch(0)},${ch(1)},${ch(2)})`;
        n++;
      }
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((x, y) => depth[x] - depth[y]);
    // a hairline stroke in the face colour hides the seams between adjacent triangles
    ctx.lineWidth = 0.6;
    for (const i of order) {
      const q = tri[i];
      const a = s.tris[3 * q],
        b = s.tris[3 * q + 1],
        c = s.tris[3 * q + 2];
      ctx.fillStyle = ctx.strokeStyle = col[i];
      ctx.beginPath();
      ctx.moveTo(P[2 * a], P[2 * a + 1]);
      ctx.lineTo(P[2 * b], P[2 * b + 1]);
      ctx.lineTo(P[2 * c], P[2 * c + 1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  }

  // Stroke visible lines (segs or face edges), one path per colour bucket.
  function strokeBuckets(arr, start, faceEdges, ramp, color) {
    const nb = ramp ? BUCKETS : 1;
    for (let b = 0; b < nb; b++) {
      ctx.beginPath();
      if (addLines(P, arr, start, ramp ? b : -1, faceEdges)) {
        ctx.strokeStyle = ramp ? ramp[b] : color;
        ctx.stroke();
      }
    }
  }

  // Add visible lines in bucket b (or all when b < 0) to the current path.
  function addLines(Q, arr, start, b, faceEdges) {
    const g = geom,
      t = g.t;
    let any = false;
    for (let e = 0; e < g.ne; e++) {
      if (!g.show[e] || (faceEdges && solidsActive && g.solids.mask[e])) continue;
      for (let q = start[e]; q < start[e + 1]; q++) {
        const i = arr[2 * q],
          j = arr[2 * q + 1];
        if (b >= 0 && bucketOf(0.5 * (t[i] + t[j])) !== b) continue;
        ctx.moveTo(Q[2 * i], Q[2 * i + 1]);
        ctx.lineTo(Q[2 * j], Q[2 * j + 1]);
        any = true;
      }
    }
    return any;
  }

  function drawSelectedElements() {
    const g = geom,
      s = g.s;
    ctx.beginPath();
    let any = false;
    for (let e = 0; e < g.ne; e++) {
      if (!g.selected[e] || !g.show[e]) continue;
      for (const [arr, start] of [
        [s.segs, s.segStart],
        [s.edges, s.edgeStart],
      ]) {
        for (let q = start[e]; q < start[e + 1]; q++) {
          const i = arr[2 * q],
            j = arr[2 * q + 1];
          ctx.moveTo(P[2 * i], P[2 * i + 1]);
          ctx.lineTo(P[2 * j], P[2 * j + 1]);
          any = true;
        }
      }
      const i = s.elemMark[e];
      if (i >= 0) (ctx.rect(P[2 * i] - 5, P[2 * i + 1] - 5, 10, 10), (any = true));
    }
    if (!any) return;
    ctx.strokeStyle = theme.select;
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }

  function drawSelectedNodes() {
    const g = geom;
    const list = new Set<number>();
    if (opts.selectedNode != null) list.add(opts.selectedNode);
    for (const tag of opts.selection?.nodes ?? []) {
      if (list.size >= 2000) break;
      list.add(tag);
    }
    if (!list.size) return;
    ctx.strokeStyle = theme.select;
    ctx.fillStyle = theme.select;
    ctx.lineWidth = 2;
    for (const tag of list) {
      const i = g.index.get(tag);
      if (i === undefined) continue;
      const x = P[2 * i],
        y = P[2 * i + 1];
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.fillRect(x - 2, y - 2, 4, 4);
    }
  }

  let solidsActive = false;
  function solidTriangles(g) {
    const S = g.solids;
    let n = 0;
    for (let e = 0; e < S.mask.length; e++)
      if (S.mask[e] && g.show[e]) n += S.templates[S.group[e]].tris.length / 3;
    return n;
  }

  // Shaded solid members, sorted back to front. `ramp` colours by bucket when given.
  let solidHits: { screen: Float32Array; owners: Uint32Array; order: number[] } | null = null;
  function drawSolids(ramp) {
    const g = geom,
      S = g.solids;
    const { r, u, d } = cam.basis(camera);
    const light = [0, 1, 2].map((k) => 0.8 * d[k] + 0.5 * u[k] - 0.2 * r[k]);
    const ll = Math.hypot(...light);
    const w = g.world;
    const pos = (i, out) => {
      for (let k = 0; k < 3; k++) out[k] = w[3 * i + k];
    };
    const n = triangleCount;
    const owners = new Uint32Array(n);
    const depth = new Float32Array(n),
      screen = new Float32Array(6 * n),
      rgb = new Uint8Array(3 * n);
    let world = new Float64Array(3 * 64),
      proj = new Float32Array(2 * 64);
    const rampRgb = ramp ? ramp.map((s) => parseColor(s).map((v) => v * 255)) : null;
    const selRgb = parseColor(theme.select).map((v) => v * 255);
    let t = 0;
    for (let e = 0; e < S.mask.length; e++) {
      if (!S.mask[e] || !g.show[e]) continue;
      const tpl = S.templates[S.group[e]];
      const nv = tpl.verts.length / 4;
      if (world.length < 3 * nv) ((world = new Float64Array(3 * nv)), (proj = new Float32Array(2 * nv)));
      placeSolid(S, e, pos, world);
      cam.project(camera, W, H, world.subarray(0, 3 * nv), null, 1, proj);
      let base = [S.color[3 * e], S.color[3 * e + 1], S.color[3 * e + 2]];
      if (rampRgb) {
        const ns = S.nodes.subarray(4 * e, 4 * e + 4);
        const beam = tpl.verts[3] === 0;
        const m = beam
          ? (g.t[ns[0]] + g.t[ns[1]]) / 2
          : (g.t[ns[0]] + g.t[ns[1]] + g.t[ns[2]] + g.t[ns[3]]) / 4;
        base = rampRgb[bucketOf(m)];
      }
      const sel = g.selected[e];
      const tr = tpl.tris;
      for (let q = 0; q < tr.length; q += 3) {
        const a = tr[q],
          b = tr[q + 1],
          f = tr[q + 2];
        let dz = 0;
        for (let j = 0; j < 3; j++) {
          const v = tr[q + j];
          dz += world[3 * v] * d[0] + world[3 * v + 1] * d[1] + world[3 * v + 2] * d[2];
          screen[6 * t + 2 * j] = proj[2 * v];
          screen[6 * t + 2 * j + 1] = proj[2 * v + 1];
        }
        owners[t] = e;
        depth[t] = dz;
        const e1 = [0, 1, 2].map((k) => world[3 * b + k] - world[3 * a + k]),
          e2 = [0, 1, 2].map((k) => world[3 * f + k] - world[3 * a + k]);
        const nx = e1[1] * e2[2] - e1[2] * e2[1],
          ny = e1[2] * e2[0] - e1[0] * e2[2],
          nz = e1[0] * e2[1] - e1[1] * e2[0];
        const nl = Math.hypot(nx, ny, nz) * ll || 1;
        const shade = 0.4 + 0.6 * Math.abs((nx * light[0] + ny * light[1] + nz * light[2]) / nl);
        const own = !rampRgb && tpl.colors[4 * a + 3] ? tpl.colors.subarray(4 * a, 4 * a + 3) : base;
        for (let k = 0; k < 3; k++)
          rgb[3 * t + k] = (sel ? 0.55 * own[k] + 0.45 * selRgb[k] : own[k]) * shade;
        t++;
      }
    }
    const order = Array.from({ length: t }, (_, i) => i).sort((x, y) => depth[x] - depth[y]);
    solidHits = { screen, owners, order };
    ctx.lineWidth = 0.6;
    // Back-to-front order makes a single globalAlpha a reasonable see-through blend. Opacity 1
    // keeps the opaque path. Adjacent triangles share a hairline stroke, so faces drawn at a
    // low opacity can show faint seams; acceptable for the 2D fallback.
    const op = Math.min(1, Math.max(0, opts.solidOpacity ?? 1));
    if (op < 1) ctx.globalAlpha = op;
    for (const i of order) {
      const col = `rgb(${rgb[3 * i]},${rgb[3 * i + 1]},${rgb[3 * i + 2]})`;
      ctx.fillStyle = ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(screen[6 * i], screen[6 * i + 1]);
      ctx.lineTo(screen[6 * i + 2], screen[6 * i + 3]);
      ctx.lineTo(screen[6 * i + 4], screen[6 * i + 5]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    if (op < 1) ctx.globalAlpha = 1;
  }

  // ---- picking ----------------------------------------------------------

  /** Nearest visible node, then nearest member or face edge, then the frontmost face under (x, y). */
  function pickXY(x: number, y: number): Pick | null {
    const g = geom;
    if (!g || P.length !== 2 * g.n) return null;
    const s = g.s;
    let best = -1,
      bd = PICK_PX * PICK_PX;
    for (let i = 0; i < g.n; i++) {
      if (!g.nodeOn[i]) continue;
      const dx = P[2 * i] - x,
        dy = P[2 * i + 1] - y;
      const dd = dx * dx + dy * dy;
      if (dd <= bd) ((bd = dd), (best = i));
    }
    if (best >= 0) return { kind: "node", tag: g.src.nodeIds[best] };
    const element = (e) => ({ kind: "element" as const, tag: s.elemTag[e] });
    if (solidHits) {
      const { screen: p, owners, order } = solidHits;
      for (let i = order.length - 1; i >= 0; i--) {
        const j = 6 * order[i];
        if (inTriangle(x, y, p[j], p[j + 1], p[j + 2], p[j + 3], p[j + 4], p[j + 5]))
          return element(owners[order[i]]);
      }
    }
    let be = -1;
    bd = PICK_PX * PICK_PX;
    const near = (e, arr, start) => {
      for (let q = start[e]; q < start[e + 1]; q++) {
        const i = arr[2 * q],
          j = arr[2 * q + 1];
        const ax = P[2 * i],
          ay = P[2 * i + 1],
          vx = P[2 * j] - ax,
          vy = P[2 * j + 1] - ay;
        const l2 = vx * vx + vy * vy;
        const f = l2 > 0 ? Math.min(1, Math.max(0, ((x - ax) * vx + (y - ay) * vy) / l2)) : 0;
        const dx = ax + f * vx - x,
          dy = ay + f * vy - y;
        const dd = dx * dx + dy * dy;
        if (dd <= bd) ((bd = dd), (be = e));
      }
    };
    for (let e = 0; e < g.ne; e++) {
      if (!g.show[e]) continue;
      near(e, s.segs, s.segStart);
      near(e, s.edges, s.edgeStart);
    }
    if (be >= 0) return element(be);
    if ((opts.style ?? "both") === "wireframe" && !solidsActive) return null;
    const { d } = cam.basis(camera);
    const w = g.world;
    let front = -Infinity;
    for (let e = 0; e < g.ne; e++) {
      if (!g.show[e]) continue;
      for (let q = s.triStart[e]; q < s.triStart[e + 1]; q++) {
        const a = s.tris[3 * q],
          b = s.tris[3 * q + 1],
          c = s.tris[3 * q + 2];
        if (!inTriangle(x, y, P[2 * a], P[2 * a + 1], P[2 * b], P[2 * b + 1], P[2 * c], P[2 * c + 1]))
          continue;
        let dz = 0;
        for (let k = 0; k < 3; k++) dz += (w[3 * a + k] + w[3 * b + k] + w[3 * c + k]) * d[k];
        if (dz > front) ((front = dz), (be = e));
      }
    }
    return be >= 0 ? element(be) : null;
  }

  function drawSupports(g) {
    ctx.strokeStyle = theme.support;
    ctx.fillStyle = theme.support;
    ctx.lineWidth = 1;
    if (g.fixed.length) {
      const s = g.fixed.length > 2000 ? 3 : 5;
      ctx.beginPath();
      for (let k = 0; k < g.fixed.length; k++) {
        const i = g.fixed[k];
        if (!g.nodeOn[i]) continue;
        const x = P[2 * i],
          y = P[2 * i + 1];
        ctx.moveTo(x, y);
        ctx.lineTo(x - s, y + s * 1.6);
        ctx.lineTo(x + s, y + s * 1.6);
        ctx.closePath();
      }
      ctx.globalAlpha = 0.35;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.stroke();
    }
    if (g.fixedPart.length && g.fixedPart.length <= 300) {
      ctx.beginPath();
      for (let k = 0; k < g.fixedPart.length; k++) {
        const i = g.fixedPart[k];
        if (!g.nodeOn[i]) continue;
        ctx.moveTo(P[2 * i] + 3, P[2 * i + 1]);
        ctx.arc(P[2 * i], P[2 * i + 1], 3, 0, 2 * Math.PI);
      }
      ctx.stroke();
    }
  }

  function drawTriad(ndm) {
    const { r, u } = cam.basis(camera);
    const ox = 34,
      oy = H - 34,
      L = 22;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1.5;
    const axes = ndm === 3 ? 3 : 2;
    for (let k = 0; k < axes; k++) {
      const dx = r[k] * L,
        dy = -u[k] * L;
      ctx.strokeStyle = ctx.fillStyle = theme.axes[k];
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ox + dx, oy + dy);
      ctx.stroke();
      if (Math.hypot(dx, dy) > 3) ctx.fillText("XYZ"[k], ox + dx * 1.35, oy + dy * 1.35);
      else ctx.fillText("XYZ"[k] + "·", ox + 8, oy - 8);
    }
  }

  function drawLegend() {
    const w = 10,
      h = 120,
      x = W - 24,
      y = 44;
    for (let b = 0; b < BUCKETS; b++) {
      ctx.fillStyle = theme.ramp[BUCKETS - 1 - b];
      ctx.fillRect(x, y + (b * h) / BUCKETS, w, h / BUCKETS + 0.5);
    }
    ctx.strokeStyle = theme.text;
    ctx.globalAlpha = 0.4;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.globalAlpha = 1;
    ctx.fillStyle = theme.text;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(fmt(field.hi), x - 4, y + 2);
    ctx.fillText(fmt(field.lo), x - 4, y + h - 2);
    const name = field.comp === 4 ? (frame.component ?? "value") : ["|u|", "ux", "uy", "uz"][field.comp];
    ctx.fillText(frame.source === "mode" && field.comp === 0 ? "|φ|" : name, x + w, y - 10);
  }

  // ---- interaction ------------------------------------------------------

  let drag = null;
  function onDown(e) {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, button: e.button, moved: false };
  }
  function onMove(e) {
    if (!drag) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (!drag.moved && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 4) return;
    drag.moved = true;
    autoFit = false;
    if (drag.button === 2 || drag.button === 1 || e.shiftKey) cam.pan(camera, dx, dy);
    else cam.orbit(camera, dx, dy);
    invalidate();
  }
  function onUp(e) {
    if (drag && !drag.moved && drag.button === 0) pick(e);
    drag = null;
  }
  function pick(e) {
    if (!geom) return;
    const rect = canvas.getBoundingClientRect();
    emitPick(pickXY(e.clientX - rect.left, e.clientY - rect.top), e);
  }
  function onWheel(e) {
    autoFit = false;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const f = Math.exp(-Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 120) * 0.0016);
    cam.zoomAt(camera, f, e.clientX - rect.left, e.clientY - rect.top, W, H);
    invalidate();
  }
  const noMenu = (e) => e.preventDefault();

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", () => (drag = null));
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("contextmenu", noMenu);

  function resize() {
    const box = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(1, Math.round(box.width)),
      h = Math.max(1, Math.round(box.height));
    const d = window.devicePixelRatio || 1;
    if (w === W && h === H && d === dpr) return;
    W = w;
    H = h;
    dpr = d;
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    if (geom && autoFit) fitNow();
    invalidate();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(canvas.parentElement);
  window.addEventListener("resize", resize); // devicePixelRatio changes
  function fitNow() {
    if (!geom) return;
    const min = [...(fitBounds?.min ?? geom.min)],
      max = [...(fitBounds?.max ?? geom.max)];
    if (opts.solids) {
      min[2] -= geom.s.halfDepth;
      max[2] += geom.s.halfDepth;
    }
    cam.fit(camera, min, max, W - 70, H - 50, 0.88); // room for toolbar and legend
    autoFit = true;
  }

  function readTheme() {
    const cs = getComputedStyle(canvas);
    const v = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    const stops = [0, 1, 2, 3, 4].map((k) => hex(v(`--ramp-${k}`, "#888888")));
    return {
      bg: v("--vp-bg", "#fff"),
      model: v("--vp-model", "#333"),
      undeformed: v("--vp-undeformed", "rgba(0,0,0,.15)"),
      node: v("--vp-node", "#333"),
      marker: v("--vp-marker", "#a50"),
      face: v("--vp-face", "#c8d0d8"),
      faceEdge: v("--vp-face-edge", "#8a96a3"),
      support: v("--vp-support", "#2a7"),
      select: v("--vp-select", "#e00"),
      text: v("--vp-text", "#333"),
      axes: [v("--axis-x", "#d33"), v("--axis-y", "#3a3"), v("--axis-z", "#36d")],
      dark: v("--is-dark", "0") === "1",
      ramp: Array.from({ length: BUCKETS }, (_, b) => lerpStops(stops, b / (BUCKETS - 1))),
    };
  }

  return {
    kind: "canvas2d",
    solidLimitExceeded: () => !!geom?.solids && triangleCount > SOLID_TRI_CAP,
    stats: () => ({ kind: "canvas2d", prepareMs: 0, uploadMs: 0, firstDrawMs: 0, lastDrawMs, drawCalls: 0 }),
    async measure() {
      cancelAnimationFrame(pending);
      pending = 0;
      const t0 = performance.now();
      draw();
      const jsMs = performance.now() - t0;
      return { jsMs, syncMs: jsMs, gpuMs: null, drawCalls: 0 };
    },
    setGeometry(g) {
      if (!g) {
        geom = null;
        invalidate();
        return;
      }
      if (geom && geom.src === g) return;
      const keepCamera = geom && geom.n === g.nodeIds.length && geom.ndm === g.ndm;
      geom = prepare(g);
      applyHidden();
      applySelection();
      fitBounds = null;
      if (!keepCamera) {
        cam.setPreset(camera, g.ndm === 3 ? "iso" : "xy");
        fitNow();
      }
      invalidate();
    },
    setFrame(f: FrameInput) {
      frame = { ...frame, ...f };
      invalidate();
    },
    setOptions(o) {
      opts = { ...opts, ...o };
      if ("undeformed" in o) opts.showUndeformed = o.undeformed;
      if ("selection" in o && !("selectedNode" in o)) {
        const first = o.selection?.nodes?.values().next();
        opts.selectedNode = first && !first.done ? first.value : null;
      }
      if ("hiddenTypes" in o || "hiddenElements" in o || "isolatedElements" in o) applyHidden();
      if ("selection" in o) applySelection();
      invalidate();
    },
    setStretch(x: number, y: number) {
      if (camera.stretch[0] === x && camera.stretch[1] === y) return;
      camera.stretch = [x, y, 1];
      fitBounds = null;
      fitNow();
      invalidate();
    },
    fit(preset?: string) {
      fitBounds = null;
      const name =
        preset &&
        (geom?.ndm ?? 3) < 3 &&
        (["front", "top"].includes(preset) || (preset === "iso" && !geom?.solids))
          ? "xy"
          : preset;
      if (name && cam.PRESETS[name]) cam.setPreset(camera, name);
      fitNow();
      invalidate();
    },
    view(name) {
      this.fit(name);
    },
    fitTags(selection = opts.selection) {
      if (!geom || !selection) return this.fit();
      const tags = new Set(selection.nodes);
      const elements = new Set(selection.elements);
      for (const element of geom.src.elements)
        if (elements.has(element.id)) for (const tag of element.nodes) tags.add(tag);
      const min = [Infinity, Infinity, Infinity],
        max = [-Infinity, -Infinity, -Infinity];
      for (const tag of tags) {
        const i = geom.index.get(tag);
        if (i == null) continue;
        for (let axis = 0; axis < 3; axis++) {
          const v = geom.coords[3 * i + axis];
          min[axis] = Math.min(min[axis], v);
          max[axis] = Math.max(max[axis], v);
        }
      }
      if (!Number.isFinite(min[0])) return this.fit();
      const single = new Set(selection.nodes).size + elements.size === 1;
      const pad = single
        ? fitPadding(geom.src, (tag) => geom.index.get(tag), tags, geom.diag)
        : Math.max(geom.diag / 10, 5 * geom.typicalLength);
      fitBounds = { min: min.map((v) => v - pad), max: max.map((v) => v + pad) };
      fitNow();
      invalidate();
    },
    async pickAt(x: number, y: number) {
      return pickXY(x, y);
    },
    /** Value of the coloured quantity at a node, for tooltips. */
    valueAt(tag: number) {
      if (!geom || !field) return null;
      const i = geom.index.get(tag);
      if (i === undefined) return null;
      if (field.comp === 4) return frame.scalar?.[i] ?? null;
      const d = frame.disp;
      if (!d || d.length !== 3 * geom.n) return null;
      return field.comp === 0 ? Math.hypot(d[3 * i], d[3 * i + 1], d[3 * i + 2]) : d[3 * i + field.comp - 1];
    },
    describe: (pick) => pick,
    exportCanvas() {
      draw();
      const out = document.createElement("canvas");
      out.width = canvas.width;
      out.height = canvas.height;
      out.getContext("2d").drawImage(canvas, 0, 0);
      return out;
    },
    palette: () => ({ sequential: theme.ramp, diverging: theme.ramp }),
    camera: () => ({ ...camera, width: W, height: H, dpr }),
    async measurePick() {
      return null;
    },
    refreshTheme() {
      theme = readTheme();
      invalidate();
    },
    destroy() {
      ro.disconnect();
      window.removeEventListener("resize", resize);
      cancelAnimationFrame(pending);
    },
  };
}

function hex(s) {
  const m = /^#?([0-9a-f]{6})$/i.exec(s);
  const n = m ? parseInt(m[1], 16) : 0x888888;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function lerpStops(stops, t) {
  const x = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const c = [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function fmt(v) {
  if (!v) return "0";
  const a = Math.abs(v);
  return a >= 1e4 || a < 1e-3 ? v.toExponential(2) : v.toPrecision(3);
}

function inTriangle(px, py, ax, ay, bx, by, cx, cy) {
  if (Math.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < 1e-7) return false;
  const d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by),
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy),
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
  return !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0));
}
