import type { Pick, FrameInput, RendererCallbacks, OverlayOptions } from "./types.js";
import { fitPadding } from "./fit-context.js";
import { createElementContour } from "./element-contour.js";
import { createDiagram } from "./diagram.js";
import { drawReactions } from "./reactions.js";
// WebGL2 Renderer. Geometry and index buffers are uploaded once per model and
// rebuilt only when visibility changes; a frame is one bufferSubData of
// displacements; camera, scale, colour range, section plane and highlight
// colours are uniforms. Picking renders an ID buffer on demand and reads back a
// few pixels (asynchronously for hover), so its cost does not grow with the model.
import * as cam from "./camera.js";
import { MESH, POINT, ID, SOLID, SOLID_ID, SHADE } from "./glsl.js";
import { buildInstances, INSTANCE_STRIDE } from "./solids.js";
import {
  prepareScene,
  buildVisibility,
  buildSubset,
  elementLookup,
  elementNodes,
  unpackId,
  packId,
  KIND_NODE,
  KIND_ELEMENT,
} from "./scene.js";
import { parseColor, readTheme, rampBytes, css, sample } from "./theme.js";
import { createOverlay, placeLabels, drawChip } from "./overlay.js";
import { createViewCube } from "./viewcube.js";
import {
  GPU_TIMER_POLLS,
  GPU_TIMER_WAIT_MS,
  LABEL_AREA_PX,
  LABEL_CAP,
  LABEL_LIMIT_MAX,
  LABEL_LIMIT_MIN,
  LABEL_REFRESH_MS,
  LABEL_SETTLE_MS,
  MODE_PERIOD_MS,
  PICK_RADIUS_PX,
  PICK_READBACK_POLLS,
  PICK_READBACK_SPIN,
  PICK_READBACK_WAIT_MS,
  SELECTION_SIMPLIFY_LINES,
  VIEW_TRANSITION_MS,
  WHEEL_DELTA_CAP,
  WHEEL_ZOOM_RATE,
} from "../tuning.js";

const TEXW = 1024;
const LIGHT = normalize([-0.4, 0.55, 0.75]);
const RAMP_N = 64;
const { FLAT, LIT, STUDIO, RECEDE } = SHADE;
// dark outline over shaded and result-coloured surfaces
const OUTLINE = [0.045, 0.07, 0.1, 1];
const COMPONENTS = { magnitude: 0, mag: 0, x: 1, ux: 1, y: 2, uy: 2, z: 3, uz: 3, scalar: 4, envelope: 4 };

const DEFAULTS = {
  style: "both",
  nodes: false,
  nodeLabels: false,
  elementLabels: false,
  supports: true,
  masses: false,
  constraints: false,
  undeformed: true,
  cube: true,
  markers: true,
  projection: "perspective",
  clip: { enabled: false, axis: "z", position: 0, flip: false },
  hiddenTypes: {},
  hiddenElements: null,
  isolatedElements: null,
  selection: null,
  hover: null,
  boxTool: false,
  // draw members with a profile or thickness as extruded solids (see solids.ts)
  solids: false,
  // 0..1 opacity of solid faces; 1 keeps the opaque fast path
  solidOpacity: 1,
  format: (v) => fmt(v),
};

/**
 * @param {HTMLCanvasElement} canvas
 * @param {import("./renderer.js").RendererCallbacks} callbacks
 * @returns {import("./renderer.js").Renderer | null}  null when WebGL2 is unavailable
 */
export function createWebgl2Renderer(canvas, callbacks: RendererCallbacks = {}) {
  const gl = canvas.getContext("webgl2", {
    antialias: true,
    alpha: false,
    stencil: true,
    powerPreference: "high-performance",
  });
  if (!gl) return null;
  const cb = callbacks;
  const parent = canvas.parentElement;
  let theme = readTheme(canvas);
  let W = 1,
    H = 1,
    dpr = 1;
  const camera = cam.createCamera();
  camera.persp = true;
  let anim = null,
    animT0 = performance.now();
  let scene = null,
    vis = null,
    sel = null,
    hov = null;
  let frame: FrameInput = {
    disp: null,
    scale: 1,
    colorMax: 0,
    component: "magnitude",
    range: null,
    scalar: null,
    animate: false,
  };
  let opts: typeof DEFAULTS & OverlayOptions = { ...DEFAULTS };
  let field = null;
  let res = null,
    lost = false,
    pending = 0,
    fitted = false;
  let sceneRev = 0,
    idRev = -1,
    dispRev = 0,
    dispTexRev = -1,
    dispOnGpu = false,
    scalarOnGpu = null;
  let camRev = 0,
    lastChange = 0,
    settleTimer = 0;
  let autoLabels = null; // { rev, items }
  let labelTimer = 0;
  let hoverPick = null,
    hoverPos = null,
    hoverBusy = false,
    hoverWant = null;
  let selKey = null,
    hovKey = null;
  let firstPaint = false;
  let box = null; // { x0, y0, x1, y1 }
  const stats = {
    kind: "webgl2",
    prepareMs: 0,
    uploadMs: 0,
    firstDrawMs: 0,
    lastDrawMs: 0,
    drawCalls: 0,
    idPassMs: 0,
    lastPickMs: 0,
    visibilityMs: 0,
  };
  let timerExt = null;

  // ---- GL setup -----------------------------------------------------------

  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [
      [gl.VERTEX_SHADER, vs],
      [gl.FRAGMENT_SHADER, fs],
    ]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost())
        throw new Error("shader: " + gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost())
      throw new Error("link: " + gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < n; i++) {
      const name = gl.getActiveUniform(p, i).name;
      u[name] = gl.getUniformLocation(p, name);
    }
    return { p, u };
  }

  function texture() {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  function initGL() {
    timerExt = gl.getExtension("EXT_disjoint_timer_query_webgl2");
    res = {
      contour: createElementContour(gl, program, texture),
      diagram: createDiagram(gl, program, texture),
      categoryIdx: gl.createBuffer(),
      cutIdx: gl.createBuffer(),
      mesh: program(...MESH),
      point: program(...POINT),
      id: program(...ID),
      solid: program(...SOLID),
      solidId: program(...SOLID_ID),
      solidVao: gl.createVertexArray(),
      tplVerts: gl.createBuffer(),
      tplColors: gl.createBuffer(),
      tplIdx: gl.createBuffer(),
      solidBuf: gl.createBuffer(),
      solidInst: null,
      solidVis: null,
      solidCats: null,
      subInst: new Map(),
      scalarTex: texture(),
      scalarTexOf: null,
      vao: gl.createVertexArray(),
      idVao: gl.createVertexArray(),
      pos: gl.createBuffer(),
      disp: gl.createBuffer(),
      scalar: gl.createBuffer(),
      visIdx: gl.createBuffer(),
      selIdx: gl.createBuffer(),
      hovIdx: gl.createBuffer(),
      idBufs: {
        lines: gl.createBuffer(),
        tris: gl.createBuffer(),
        edges: gl.createBuffer(),
        marks: gl.createBuffer(),
        nodes: gl.createBuffer(),
      },
      posTex: texture(),
      dispTex: texture(),
      rampSeq: texture(),
      rampDiv: texture(),
      fbo: gl.createFramebuffer(),
      fboColor: gl.createTexture(),
      fboDepth: gl.createRenderbuffer(),
      fboSize: [0, 0],
      pbo: gl.createBuffer(),
      query: timerExt ? gl.createQuery() : null,
      vis: null,
      sel: null,
      hov: null,
      idCounts: {},
    };
    gl.bindVertexArray(res.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.pos);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.disp);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.scalar);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(2);
    gl.vertexAttrib1f(2, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.visIdx);
    gl.bindVertexArray(null);
    gl.bindVertexArray(res.idVao);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.bindVertexArray(null);
    uploadRamps();
    uploadLook();
    dispOnGpu = false;
    scalarOnGpu = null;
    idRev = -1;
    dispTexRev = -1;
    if (scene) {
      upload(scene);
      uploadVisibility();
      selKey = hovKey = null;
      syncHighlights();
    }
  }

  /** Per-theme shading uniforms; they persist in each program until the theme changes. */
  function uploadLook() {
    for (const P of [res.mesh, res.solid]) {
      gl.useProgram(P.p);
      gl.uniform3fv(P.u.u_light, LIGHT);
      gl.uniform1f(P.u.u_dark, theme.dark ? 1 : 0);
    }
  }

  function uploadRamps() {
    for (const [t, stops] of [
      [res.rampSeq, theme.seq],
      [res.rampDiv, theme.div],
    ]) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        RAMP_N,
        1,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        rampBytes(stops, RAMP_N),
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    }
  }

  function texData(arr, n) {
    const h = Math.max(1, Math.ceil(n / TEXW));
    const data = new Float32Array(TEXW * h * 3);
    data.set(arr.subarray ? arr.subarray(0, 3 * n) : arr.slice(0, 3 * n));
    return [data, h] as const;
  }

  function upload(s) {
    const t0 = performance.now();
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.pos);
    gl.bufferData(gl.ARRAY_BUFFER, s.pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.disp);
    gl.bufferData(gl.ARRAY_BUFFER, Math.max(12, s.n * 12), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.scalar);
    gl.bufferData(gl.ARRAY_BUFFER, Math.max(4, s.n * 4), gl.DYNAMIC_DRAW);
    const [pdata, h] = texData(s.pos, s.n);
    gl.bindTexture(gl.TEXTURE_2D, res.posTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB32F, TEXW, h, 0, gl.RGB, gl.FLOAT, pdata);
    gl.bindTexture(gl.TEXTURE_2D, res.dispTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB32F, TEXW, h, 0, gl.RGB, gl.FLOAT, new Float32Array(TEXW * h * 3));
    gl.bindTexture(gl.TEXTURE_2D, res.scalarTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, TEXW, h, 0, gl.RED, gl.FLOAT, new Float32Array(TEXW * h));
    res.scalarTexOf = null;
    uploadSolids(s);
    dispOnGpu = false;
    scalarOnGpu = null;
    dispTexRev = -1;
    res.dispUploaded = -1;
    stats.uploadMs = performance.now() - t0;
  }

  // ---- solids ----------------------------------------------------------------

  /** Template meshes (once per model); instance pointers are set per draw group. */
  function uploadSolids(s) {
    res.solidInst = res.solidVis = res.solidCats = null;
    if (!s.solids) return;
    const S = s.solids;
    gl.bindVertexArray(res.solidVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.tplVerts);
    gl.bufferData(gl.ARRAY_BUFFER, S.verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.tplColors);
    gl.bufferData(gl.ARRAY_BUFFER, S.colors, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    for (let a = 2; a <= 5; a++) (gl.enableVertexAttribArray(a), gl.vertexAttribDivisor(a, 1));
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.tplIdx);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, S.index, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }
  function instPointers(buffer, first) {
    const o = first * INSTANCE_STRIDE;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.vertexAttribIPointer(2, 4, gl.UNSIGNED_INT, INSTANCE_STRIDE, o);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, INSTANCE_STRIDE, o + 16);
    gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, INSTANCE_STRIDE, o + 32);
    gl.vertexAttribPointer(5, 4, gl.UNSIGNED_BYTE, true, INSTANCE_STRIDE, o + 36);
  }
  const solidId = (e) => packId(KIND_ELEMENT, e);
  const solidsOn = () => !!(opts.solids && scene?.solids && vis);
  /** Instances of the visible solid elements, rebuilt when visibility or category colours change. */
  function ensureSolidInstances() {
    if (res.solidVis === vis && res.solidCats === opts.categories && res.solidInst) return res.solidInst;
    const cats = opts.categories;
    const colorCache = new Map<string, number[]>();
    const override = cats
      ? (e) => {
          const c = cats.get(scene.elemTag[e]);
          if (!c) return null;
          if (!colorCache.has(c)) colorCache.set(c, parseColor(c));
          return colorCache.get(c);
        }
      : null;
    const shown = [];
    for (let e = 0; e < scene.ne; e++) if (vis.show[e] && scene.solids.mask[e]) shown.push(e);
    const inst = buildInstances(scene.solids, shown, solidId, override);
    gl.bindBuffer(gl.ARRAY_BUFFER, res.solidBuf);
    gl.bufferData(gl.ARRAY_BUFFER, inst.data, gl.STATIC_DRAW);
    res.solidInst = { groups: inst.groups, total: inst.total, buffer: res.solidBuf };
    res.solidVis = vis;
    res.solidCats = cats;
    return res.solidInst;
  }
  function uploadScalarTexture() {
    const sc = frame.scalar;
    if (!sc || sc.length !== scene.n || res.scalarTexOf === sc) return;
    const h = Math.max(1, Math.ceil(scene.n / TEXW));
    const data = new Float32Array(TEXW * h);
    data.set(sc);
    gl.bindTexture(gl.TEXTURE_2D, res.scalarTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXW, h, gl.RED, gl.FLOAT, data);
    res.scalarTexOf = sc;
  }
  /** Bind a solid program with camera, clip and node textures; leaves texture unit 0 active. */
  function solidSetup(P, scale, vp, plane) {
    uploadDispTexture();
    uploadScalarTexture();
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.u_mvp, false, vp.mvp);
    if (P.u.u_view) gl.uniformMatrix3fv(P.u.u_view, false, vp.view);
    gl.uniform4fv(P.u.u_clip, plane);
    gl.uniform1i(P.u.u_texW, TEXW);
    gl.uniform1f(P.u.u_scale, scale);
    gl.uniform1f(P.u.u_size, 1);
    gl.uniform1i(P.u.u_comp, field ? field.comp : 0);
    gl.uniform2f(P.u.u_range, field ? field.lo : 0, field ? field.hi : 1);
    const units: [string, WebGLTexture][] = [
      ["u_posTex", res.posTex],
      ["u_dispTex", res.dispTex],
      ["u_scalarTex", res.scalarTex],
    ];
    units.forEach(([name, tex], k) => {
      gl.activeTexture(gl.TEXTURE1 + k);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(P.u[name], 1 + k);
    });
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(res.solidVao);
  }
  /** Instanced draw of solid groups; `part` is "tri" (faces) or "edge" (outlines). Returns draw calls. */
  function drawSolidInst(inst, part: "tri" | "edge") {
    let calls = 0;
    for (const g of inst.groups) {
      const r = scene.solids.ranges[g.template][part];
      if (!r[1]) continue;
      instPointers(inst.buffer, g.first);
      gl.drawElementsInstanced(
        part === "tri" ? gl.TRIANGLES : gl.LINES,
        r[1],
        gl.UNSIGNED_INT,
        r[0] * 4,
        g.count,
      );
      calls++;
    }
    return calls;
  }

  /** Pack named Uint32Array sections into one element buffer; returns ranges. */
  function packIndices(buffer: WebGLBuffer, sections: Record<string, ArrayLike<number>>) {
    let total = 0;
    for (const a of Object.values(sections)) total += a.length;
    const data = new Uint32Array(total),
      ranges = {};
    let at = 0;
    for (const [k, a] of Object.entries(sections)) {
      data.set(a, at);
      ranges[k] = [at, a.length];
      at += a.length;
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return ranges;
  }

  function uploadVisibility() {
    if (!vis || !res) return;
    gl.bindVertexArray(res.vao);
    res.vis = packIndices(res.visIdx, {
      lines: vis.lines,
      edges: vis.edges,
      tris: vis.tris,
      marks: vis.marks,
      nodes: vis.nodes,
      fixed: vis.supports.fixed,
      pinned: vis.supports.pinned,
      roller: vis.supports.roller,
      other: vis.supports.other,
      masses: vis.masses,
      links: vis.links,
    });
    res.vis.trisFlat = [res.vis.tris[0], 3 * vis.trisFlat];
    res.vis.edgesFlat = [res.vis.edges[0], 2 * vis.edgesFlat];
    gl.bindVertexArray(null);
    for (const k of ["lines", "tris", "edges", "marks", "nodes"]) {
      const key = "id" + k[0].toUpperCase() + k.slice(1);
      gl.bindBuffer(gl.ARRAY_BUFFER, res.idBufs[k]);
      gl.bufferData(gl.ARRAY_BUFFER, vis[key], gl.STATIC_DRAW);
      res.idCounts[k] = vis[key].length / 2;
    }
  }

  function ensureFbo() {
    const w = canvas.width,
      h = canvas.height;
    if (res.fboSize[0] === w && res.fboSize[1] === h) return;
    gl.bindTexture(gl.TEXTURE_2D, res.fboColor);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.bindRenderbuffer(gl.RENDERBUFFER, res.fboDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, res.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.fboColor, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, res.fboDepth);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    res.fboSize = [w, h];
    idRev = -1;
  }

  // ---- frame and field -----------------------------------------------------

  const compOf = () => COMPONENTS[frame.component] ?? 0;
  const hasDisp = () => !!(scene && frame.disp && frame.disp.length === 3 * scene.n);

  /** Recompute the coloured quantity's range and extremes over visible nodes. O(N), on change only. */
  function computeField() {
    field = null;
    if (!scene || !vis) return emitField();
    const comp = compOf();
    const disp = hasDisp() ? frame.disp : null;
    const scalar = frame.scalar && frame.scalar.length === scene.n ? frame.scalar : null;
    if (comp === 4 ? !scalar : !disp) return emitField();
    let min = Infinity,
      max = -Infinity,
      mi = -1,
      ma = -1,
      dmax = 0;
    const nodes = vis.nodes;
    for (let k = 0; k < nodes.length; k++) {
      const i = nodes[k];
      let v;
      if (disp) {
        const x = disp[3 * i],
          y = disp[3 * i + 1],
          z = disp[3 * i + 2];
        const m = Math.sqrt(x * x + y * y + z * z);
        if (m > dmax) dmax = m;
        v = comp === 0 ? m : comp === 1 ? x : comp === 2 ? y : comp === 3 ? z : scalar[i];
      } else v = scalar[i];
      if (v < min) ((min = v), (mi = i));
      if (v > max) ((max = v), (ma = i));
    }
    if (mi < 0) return emitField();
    const diverging = frame.signedScalar || (frame.source !== "envelope" && comp >= 1 && comp <= 3);
    let lo, hi;
    if (frame.range) [lo, hi] = frame.range;
    else if (diverging) ((hi = Math.max(Math.abs(min), Math.abs(max)) || 1e-30), (lo = -hi));
    else ((lo = 0), (hi = max > 0 ? max : 1e-30));
    if (!(hi > lo)) hi = lo + 1e-30;
    field = { comp, diverging, lo, hi, min, max, minIndex: mi, maxIndex: ma, dmax };
    emitField();
  }

  function emitField() {
    cb.onFieldStats?.(
      field && scene
        ? {
            component: frame.component,
            diverging: field.diverging,
            lo: field.lo,
            hi: field.hi,
            min: field.min,
            max: field.max,
            minTag: scene.nodeTags[field.minIndex],
            maxTag: scene.nodeTags[field.maxIndex],
            ramp: (field.diverging ? theme.div : theme.seq).map(css),
          }
        : null,
    );
  }

  // ---- drawing -----------------------------------------------------------

  function invalidate() {
    if (!pending && !lost) pending = requestAnimationFrame(frameCb);
  }
  /** Something that changes the picture of the model (not just highlights). */
  function changed() {
    sceneRev++;
    camRev++;
    lastChange = performance.now();
    autoLabels = null;
    clearTimeout(settleTimer);
    if (opts.nodeLabels || opts.elementLabels) settleTimer = window.setTimeout(settled, LABEL_SETTLE_MS);
    invalidate();
  }
  function frameCb() {
    pending = 0;
    draw();
  }

  function worldCentre() {
    return scene ? scene.centre.slice() : [0, 0, 0];
  }
  function sceneRadius() {
    const d = field?.dmax && hasDisp() ? Math.abs(frame.scale) * field.dmax : 0;
    return (scene?.radius ?? 1) * 1.05 + d * 1.1;
  }
  function currentScale(now) {
    if (!hasDisp() || !dispOnGpu || frame.source === "envelope") return 0;
    if (!frame.animate) return frame.scale;
    return frame.scale * Math.sin((2 * Math.PI * (now - animT0)) / MODE_PERIOD_MS);
  }
  function clipPlane() {
    const c = opts.clip;
    if (!c?.enabled || !scene) return [0, 0, 0, 1];
    const k = { x: 0, y: 1, z: 2 }[c.axis] ?? 2;
    const s = c.flip ? -1 : 1;
    const n = [0, 0, 0];
    n[k] = s;
    return [n[0], n[1], n[2], s * (c.position - scene.centre[k])];
  }
  function passesClip(x, y, z, plane) {
    return plane[0] * x + plane[1] * y + plane[2] * z <= plane[3];
  }

  let vpCache = null;
  function viewProj() {
    camera.persp = opts.projection !== "orthographic" && (scene?.ndm ?? 3) === 3;
    return (vpCache = cam.viewProjection(camera, W, H, scene ? scene.centre : [0, 0, 0], sceneRadius()));
  }

  function stepAnimation(now) {
    if (!anim) return false;
    const t = Math.min(1, (now - anim.t0) / anim.dur);
    const s = cam.blend(anim.from, anim.to, t);
    camera.az = s.az;
    camera.el = s.el;
    camera.target = s.target;
    camera.zoom = s.zoom;
    if (t >= 1) anim = null;
    return true;
  }

  function draw() {
    if (lost || !res) return;
    const now = performance.now();
    const t0 = now;
    if (stepAnimation(now)) {
      sceneRev++;
      camRev++;
      lastChange = now;
      autoLabels = null;
      if (anim) invalidate();
      else if (opts.nodeLabels || opts.elementLabels)
        (clearTimeout(settleTimer), (settleTimer = window.setTimeout(settled, LABEL_SETTLE_MS)));
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    const bg = theme.bg;
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clearStencil(0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    let calls = 0;
    const ctxOverlay = overlay.begin();
    if (scene && scene.n && vis) {
      const s = scene,
        R = res.vis;
      if (hasDisp() && dispRev !== res.dispUploaded) {
        gl.bindBuffer(gl.ARRAY_BUFFER, res.disp);
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          0,
          frame.disp instanceof Float32Array ? frame.disp : Float32Array.from(frame.disp),
        );
        res.dispUploaded = dispRev;
        dispOnGpu = true;
      }
      if (frame.scalar && frame.scalar.length === s.n && scalarOnGpu !== frame.scalar) {
        gl.bindBuffer(gl.ARRAY_BUFFER, res.scalar);
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          0,
          frame.scalar instanceof Float32Array ? frame.scalar : Float32Array.from(frame.scalar),
        );
        scalarOnGpu = frame.scalar;
      }
      if (frame.animate && hasDisp()) (invalidate(), sceneRev++);
      const scale = currentScale(now);
      const coloured =
        !!field && !opts.categories && !opts.engineering?.diagram && !opts.engineering?.scalarKind;
      const vp = viewProj();
      const plane = clipPlane();
      gl.bindVertexArray(res.vao);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.visIdx);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);

      const m = res.mesh;
      gl.useProgram(m.p);
      gl.uniformMatrix4fv(m.u.u_mvp, false, vp.mvp);
      gl.uniformMatrix3fv(m.u.u_view, false, vp.view);
      // view depth of the orbit target in model-local space, and the depth scale for the look
      const focus = [
        camera.target.reduce((a, v, i) => a + (v - s.centre[i]) * vp.view[i * 3 + 2], 0),
        camera.zoom / H,
      ];
      gl.uniform2fv(m.u.u_focus, focus);
      gl.uniform4fv(m.u.u_clip, plane);
      gl.uniform2f(m.u.u_vp, canvas.width, canvas.height);
      gl.uniform2f(m.u.u_px, 0, 0);
      gl.uniform1i(m.u.u_ramp, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, field?.diverging ? res.rampDiv : res.rampSeq);
      gl.uniform1i(m.u.u_comp, field ? field.comp : 0);
      gl.uniform2f(m.u.u_range, field ? field.lo : 0, field ? field.hi : 1);
      gl.enableVertexAttribArray(2);
      if (!(frame.scalar && scalarOnGpu === frame.scalar))
        (gl.disableVertexAttribArray(2), gl.vertexAttrib1f(2, 0));
      const set = (color, useRamp, rampMix, dim, shade, alpha = 1) => {
        gl.uniform4f(m.u.u_color, color[0], color[1], color[2], (color[3] ?? 1) * alpha);
        gl.uniform1f(m.u.u_useRamp, useRamp ? 1 : 0);
        gl.uniform1f(m.u.u_rampMix, rampMix);
        gl.uniform1f(m.u.u_dim, dim);
        gl.uniform1i(m.u.u_shade, shade);
      };
      const draw = (mode, range) => {
        if (range && range[1]) (gl.drawElements(mode, range[1], gl.UNSIGNED_INT, range[0] * 4), calls++);
      };
      const deformed = scale !== 0 || (hasDisp() && frame.source !== "envelope" && dispOnGpu);
      const style = opts.style;
      // members fade as they crowd together on screen
      const segPx = s.segLen * camera.zoom;
      const alpha = Math.min(1, Math.max(style === "wireframe" ? 0.35 : 0.22, (segPx - 2) / 14));
      const thick =
        dpr >= 1.5
          ? [
              [0, 0],
              [1, 0],
              [0, 1],
            ]
          : [[0, 0]];
      const lines = (range) => {
        for (const [x, y] of thick) {
          gl.uniform2f(m.u.u_px, x, y);
          draw(gl.LINES, range);
        }
        gl.uniform2f(m.u.u_px, 0, 0);
      };

      // faint undeformed ghost: same buffers at scale 0; stencil tints each pixel once
      if (deformed && opts.undeformed && hasDisp() && frame.source !== "envelope") {
        gl.uniform1f(m.u.u_scale, 0);
        set(theme.undeformed, false, 0, 1, FLAT);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.enable(gl.STENCIL_TEST);
        gl.stencilFunc(gl.EQUAL, 0, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
        draw(gl.LINES, R.lines);
        draw(gl.LINES, R.edges);
        gl.disable(gl.STENCIL_TEST);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }
      gl.uniform1f(m.u.u_scale, scale);
      // with solids on, solid elements' own faces and outlines give way to their solids
      const solids = solidsOn() && ensureSolidInstances().total ? res.solidInst : null;
      // see-through solids when the user dials opacity below 1; 1 keeps the opaque fast path
      const solidOpacity = Math.min(1, Math.max(0, opts.solidOpacity ?? 1));
      const glass = !!solids && solidOpacity < 0.999;
      if (style !== "wireframe") {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1, 2);
        set(theme.face, coloured, 0, 1, coloured ? FLAT : STUDIO);
        draw(gl.TRIANGLES, solids ? R.trisFlat : R.tris);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }
      if (solids) {
        const S = res.solid;
        solidSetup(S, scale, vp, plane);
        gl.bindTexture(gl.TEXTURE_2D, field?.diverging ? res.rampDiv : res.rampSeq);
        gl.uniform1i(S.u.u_ramp, 0);
        gl.uniform2fv(S.u.u_focus, focus);
        const setS = (color, override, useRamp, dim, shade, a = 1) => {
          gl.uniform4f(S.u.u_color, color[0], color[1], color[2], (color[3] ?? 1) * a);
          gl.uniform1f(S.u.u_override, override ? 1 : 0);
          gl.uniform1f(S.u.u_useRamp, useRamp ? 1 : 0);
          gl.uniform1f(S.u.u_dim, dim);
          gl.uniform1i(S.u.u_shade, shade);
        };
        if (style !== "wireframe") {
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(1, 2);
          // Transparent faces blend at the chosen opacity and stop writing depth, so the model,
          // outlines and highlights behind the glass stay visible. Ordering within a translucent
          // member is index-order (no per-fragment sort), which is fine for thin extrusions.
          if (glass) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
            gl.depthMask(false);
          }
          setS(theme.face, false, coloured, 1, STUDIO, glass ? solidOpacity : 1);
          calls += drawSolidInst(solids, "tri");
          if (glass) {
            gl.depthMask(true);
            gl.disable(gl.BLEND);
          }
          gl.disable(gl.POLYGON_OFFSET_FILL);
        }
        // results keep strong outlines even in shaded so coloured members stay distinct
        if (style !== "shaded" || coloured) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          if (style === "wireframe") setS(theme.faceEdge, true, coloured, 1, FLAT);
          else if (coloured) setS(OUTLINE, true, false, 1, FLAT, 0.8);
          else setS(OUTLINE, true, false, 1, RECEDE, theme.dark ? 0.23 : 0.42);
          calls += drawSolidInst(solids, "edge");
          gl.disable(gl.BLEND);
        }
        gl.bindVertexArray(res.vao);
        gl.useProgram(m.p);
      }
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      set(theme.model, coloured, 0, 1, style === "wireframe" ? FLAT : RECEDE, alpha);
      lines(R.lines);
      if (opts.categories) {
        if (res.categoryVis !== vis || res.categoryData !== opts.categories) {
          const batches = new Map(),
            sections = {};
          for (let e = 0; e < s.ne; e++)
            if (vis.show[e]) {
              const color = opts.categories.get(s.elemTag[e]) ?? "#888888";
              if (!batches.has(color)) batches.set(color, []);
              batches.get(color).push(e);
            }
          for (const [color, indices] of batches) {
            const subset = buildSubset(s, indices, []);
            sections[color + "L"] = subset.lines;
            sections[color + "T"] = subset.tris;
          }
          res.categoryRanges = packIndices(res.categoryIdx, sections);
          res.categoryColors = Array.from(batches.keys(), (color) => [color, parseColor(color)]);
          res.categoryVis = vis;
          res.categoryData = opts.categories;
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.categoryIdx);
        if (style !== "wireframe") {
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(1, 2);
          for (const [key, color] of res.categoryColors) {
            set(color, false, 0, 1, STUDIO);
            draw(gl.TRIANGLES, res.categoryRanges[key + "T"]);
          }
          gl.disable(gl.POLYGON_OFFSET_FILL);
        }
        for (const [key, color] of res.categoryColors) {
          set(color, false, 0, 1, FLAT);
          draw(gl.LINES, res.categoryRanges[key + "L"]);
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.visIdx);
      }
      // face edges after the category fills so they stay on top; shaded keeps them only for results
      if (style === "wireframe") set(theme.faceEdge, coloured, 0, 1, FLAT, coloured ? alpha : 1);
      else if (coloured) set(OUTLINE, false, 0, 1, FLAT, 0.4 + 0.45 * alpha);
      else set(theme.faceEdge, false, 0, 1, RECEDE, alpha * (theme.dark ? 0.43 : 0.66));
      if (style !== "shaded" || coloured) draw(gl.LINES, solids ? R.edgesFlat : R.edges);
      if (opts.constraints && R.links[1]) {
        set(theme.marker, false, 0, 1, FLAT, 0.55);
        draw(gl.LINES, R.links);
      }

      // point sprites
      const p = res.point;
      gl.useProgram(p.p);
      gl.uniformMatrix4fv(p.u.u_mvp, false, vp.mvp);
      gl.uniform1f(p.u.u_scale, scale);
      gl.uniform4fv(p.u.u_clip, plane);
      const sprite = (shape, color, cssPx, fill = null, ring = 2) => {
        const sz = Math.max(1, cssPx * dpr);
        gl.uniform1i(p.u.u_shape, shape);
        gl.uniform4f(p.u.u_color, color[0], color[1], color[2], color[3] ?? 1);
        const f = fill ?? [color[0], color[1], color[2], 0.25];
        gl.uniform4f(p.u.u_fill, f[0], f[1], f[2], f[3]);
        gl.uniform1f(p.u.u_size, sz);
        gl.uniform1f(p.u.u_ring, ring * dpr);
      };
      if (solids) gl.disable(gl.DEPTH_TEST);
      if (R.marks[1])
        (sprite(6, theme.marker, s.ne <= 8 && s.elemMark.every((i) => i >= 0) ? 28 : 10, theme.marker),
          draw(gl.POINTS, R.marks));
      if (opts.nodes && R.nodes[1]) (sprite(7, theme.node, 4), draw(gl.POINTS, R.nodes));
      if (opts.masses && R.masses[1])
        (sprite(6, theme.marker, 9, [...theme.marker.slice(0, 3), 0.3]), draw(gl.POINTS, R.masses));
      if (opts.supports) {
        const gap = s.supportGap * camera.zoom;
        const size = Math.min(30, Math.max(15, gap * 1.8));
        const fill = [theme.bg[0], theme.bg[1], theme.bg[2], 0.9];
        if (R.fixed[1]) (sprite(1, theme.support, size), draw(gl.POINTS, R.fixed));
        if (R.pinned[1]) (sprite(2, theme.support, size, fill), draw(gl.POINTS, R.pinned));
        if (R.roller[1]) (sprite(3, theme.support, size, fill), draw(gl.POINTS, R.roller));
        if (R.other[1]) (sprite(4, theme.support, size), draw(gl.POINTS, R.other));
      }
      gl.enable(gl.DEPTH_TEST);

      if (opts.engineering?.scalar) {
        uploadDispTexture();
        const summary = res.contour.draw(
          s,
          vis,
          opts.engineering,
          vp.mvp,
          plane,
          hasDisp() ? res.dispTex : res.posTex,
          TEXW,
          scale,
          { seq: res.rampSeq, div: res.rampDiv },
          style,
          opts.format,
        );
        cb.onScalarStats?.(summary);
        calls += 2;
      }
      // highlights: hover, then selection on top; always visible (x-ray)
      const highlight = (sub, buffer, color, width, faceAlpha) => {
        if (!sub) return;
        if (solids && sub.solid?.total) {
          // tint the highlighted solids, then draw the x-ray centre lines over them
          const S = res.solid;
          solidSetup(S, scale, vp, plane);
          gl.uniform4f(S.u.u_color, color[0], color[1], color[2], Math.min(1, faceAlpha * 2));
          gl.uniform1f(S.u.u_override, 1);
          gl.uniform1f(S.u.u_useRamp, 0);
          gl.uniform1f(S.u.u_dim, 1);
          gl.uniform1i(S.u.u_shade, LIT);
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(-1, -2);
          calls += drawSolidInst(sub.solid, "tri");
          gl.disable(gl.POLYGON_OFFSET_FILL);
          gl.bindVertexArray(res.vao);
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
        gl.useProgram(m.p);
        if (sub.tris[1]) {
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(-1, -2);
          set(color, false, 0, 1, LIT, faceAlpha);
          draw(gl.TRIANGLES, sub.tris);
          gl.disable(gl.POLYGON_OFFSET_FILL);
        }
        gl.disable(gl.DEPTH_TEST);
        if (sub.lines[1]) {
          // a halo in the background colour keeps the highlight legible over any contour
          // big selections (thousands of members) get a lighter treatment to keep the frame cheap
          const big = sub.lines[1] > SELECTION_SIMPLIFY_LINES;
          const halo = [];
          const rH = width + 1.5;
          for (let a = 0; a < (big ? 4 : 8); a++)
            halo.push([
              Math.cos((a * Math.PI) / (big ? 2 : 4)) * rH,
              Math.sin((a * Math.PI) / (big ? 2 : 4)) * rH,
            ]);
          set(theme.bg, false, 0, 1, FLAT, 0.9);
          for (const [x, y] of halo)
            (gl.uniform2f(m.u.u_px, x * dpr * 0.6, y * dpr * 0.6), draw(gl.LINES, sub.lines));
          set(color, false, 0, 1, FLAT);
          const core =
            width <= 1.5 || big
              ? [
                  [0, 0],
                  [1, 0],
                  [0, 1],
                ]
              : [
                  [0, 0],
                  [1, 0],
                  [-1, 0],
                  [0, 1],
                  [0, -1],
                ];
          for (const [x, y] of core)
            (gl.uniform2f(m.u.u_px, x * dpr * 0.7, y * dpr * 0.7), draw(gl.LINES, sub.lines));
          gl.uniform2f(m.u.u_px, 0, 0);
        }
        if (sub.points[1]) {
          gl.useProgram(p.p);
          sprite(5, [...theme.bg.slice(0, 3), 0.95], 17, null, 5);
          draw(gl.POINTS, sub.points);
          sprite(5, color, 15, null, 2.4);
          draw(gl.POINTS, sub.points);
          sprite(7, color, 5);
          draw(gl.POINTS, sub.points);
        }
        gl.enable(gl.DEPTH_TEST);
      };
      gl.bindVertexArray(res.vao);
      if (res.cutData !== opts.cut || res.cutVis !== vis) {
        res.cutData = opts.cut;
        res.cutVis = vis;
        res.cut = opts.cut
          ? makeSubset({ elements: opts.cut.elements, nodes: opts.cut.nodes }, res.cutIdx)
          : null;
        gl.bindVertexArray(res.vao);
      }
      highlight(res.cut, res.cutIdx, theme.support, 1.2, 0.24);
      highlight(res.hov, res.hovIdx, theme.hover, 1.2, 0.25);
      highlight(res.sel, res.selIdx, theme.select, 2, 0.32);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.visIdx);
      gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
      const eng = opts.engineering;
      const diagram =
        eng?.diagram && res.diagram.draw(s, vis, eng.diagram, eng.settings, vp.mvp, plane, eng.diagramField);
      if (diagram) calls += diagram.calls;
      cb.onDiagramStats?.(diagram);
      paintOverlay(ctxOverlay, vp, scale, plane, diagram);
    }
    cube.update(camera, theme, scene?.ndm ?? 3);
    stats.drawCalls = calls;
    stats.lastDrawMs = performance.now() - t0;
    if (firstPaint) {
      firstPaint = false;
      stats.firstDrawMs = stats.lastDrawMs;
      performance.mark("gui:first-paint");
    }
  }

  // ---- overlay: labels, extremes, box --------------------------------------

  function nodePos(i, scale, out) {
    const d = hasDisp() && dispOnGpu ? frame.disp : null;
    out[0] = scene.pos[3 * i] + (d ? scale * d[3 * i] : 0);
    out[1] = scene.pos[3 * i + 1] + (d ? scale * d[3 * i + 1] : 0);
    out[2] = scene.pos[3 * i + 2] + (d ? scale * d[3 * i + 2] : 0);
    return out;
  }
  function elementCentre(e, scale, out) {
    const nodes = elementNodes(scene, e);
    out[0] = out[1] = out[2] = 0;
    const p = [0, 0, 0];
    for (const i of nodes) {
      nodePos(i, scale, p);
      out[0] += p[0] / nodes.length;
      out[1] += p[1] / nodes.length;
      out[2] += p[2] / nodes.length;
    }
    return out;
  }

  /** A general cut plane: its outline in the model box, a kept-side arrow and crossing marks. */
  function drawCutPlane(ctx, vp, cut, items) {
    const q = [0, 0, 0],
      local = (w) => [w[0] - scene.centre[0], w[1] - scene.centre[1], w[2] - scene.centre[2]];
    ctx.save();
    ctx.beginPath();
    const screen = cut.outline.map((w) => {
      vp.project(...local(w), q);
      return [q[0], q[1]];
    });
    screen.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = "rgba(54,160,127,.10)";
    ctx.strokeStyle = "rgba(54,160,127,.8)";
    ctx.fill();
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
    const c = [0, 0, 0];
    for (const w of cut.outline) for (let k = 0; k < 3; k++) c[k] += w[k] / cut.outline.length;
    if (cut.normal) {
      // Arrow from the outline centre toward the kept side, a fixed fraction of the model size.
      const a = [0, 0, 0],
        b = [0, 0, 0],
        reach = 0.12 * Math.max(...[0, 1, 2].map((k) => scene.max[k] - scene.min[k]), 1e-9);
      vp.project(...local(c), a);
      vp.project(...local(c.map((v, k) => v + reach * cut.normal[k])), b);
      const angle = Math.atan2(b[1] - a[1], b[0] - a[0]),
        size = Math.hypot(b[0] - a[0], b[1] - a[1]);
      ctx.strokeStyle = ctx.fillStyle = "rgba(54,160,127,.95)";
      ctx.lineWidth = 1.6;
      if (size < 6) {
        // The normal points along the view: a dot (toward the eye) or a cross (away).
        const toward = b[2] > a[2];
        ctx.beginPath();
        ctx.arc(a[0], a[1], 7, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.beginPath();
        if (toward) {
          ctx.arc(a[0], a[1], 2.2, 0, 2 * Math.PI);
          ctx.fill();
        } else {
          ctx.moveTo(a[0] - 4.5, a[1] - 4.5);
          ctx.lineTo(a[0] + 4.5, a[1] + 4.5);
          ctx.moveTo(a[0] + 4.5, a[1] - 4.5);
          ctx.lineTo(a[0] - 4.5, a[1] + 4.5);
          ctx.stroke();
        }
      } else {
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
        ctx.save();
        ctx.translate(b[0], b[1]);
        ctx.rotate(angle);
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(-7, -3.5);
        ctx.lineTo(-7, 3.5);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      items.push({ x: a[0], y: a[1], text: cut.name + " · kept side", prio: 2 });
    }
    ctx.restore();
    ctx.save();
    const mark = (points, color, cross) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      for (const w of points ?? []) {
        vp.project(...local(w), q);
        ctx.beginPath();
        if (cross) {
          ctx.moveTo(q[0] - 4, q[1] - 4);
          ctx.lineTo(q[0] + 4, q[1] + 4);
          ctx.moveTo(q[0] + 4, q[1] - 4);
          ctx.lineTo(q[0] - 4, q[1] + 4);
        } else ctx.arc(q[0], q[1], 4, 0, 2 * Math.PI);
        ctx.stroke();
      }
    };
    mark(cut.crossings, "rgba(54,160,127,.95)", false);
    mark(cut.rejected, "#bd5740", true);
    ctx.restore();
  }

  let markerHits = [];
  function paintOverlay(ctx, vp, scale, plane, diagram) {
    const font = `11px ${theme.mono}`;
    const chipBg = `rgba(${theme.bg
      .slice(0, 3)
      .map((x) => Math.round(x * 255))
      .join(",")},0.86)`;
    const p: [number, number, number] = [0, 0, 0],
      q = [0, 0, 0];
    const items = [];
    if (opts.cut?.outline?.length >= 3) drawCutPlane(ctx, vp, opts.cut, items);
    else if (opts.cut && Number.isFinite(opts.cut.coord)) {
      const { axis, coord, name } = opts.cut,
        planeAxes = [0, 1, 2].filter((i) => i !== axis);
      ctx.save();
      ctx.beginPath();
      for (const [i, corner] of [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ].entries()) {
        p[axis] = coord - scene.centre[axis];
        planeAxes.forEach((k, j) => (p[k] = (corner[j] ? scene.max : scene.min)[k] - scene.centre[k]));
        vp.project(...p, q);
        if (i === 0) {
          ctx.moveTo(q[0], q[1]);
          items.push({ x: q[0], y: q[1], text: name + " · +" + ["X", "Y", "Z"][axis] + " side", prio: 2 });
        } else ctx.lineTo(q[0], q[1]);
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(54,160,127,.10)";
      ctx.strokeStyle = "rgba(54,160,127,.8)";
      ctx.fill();
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }
    const focusedNode =
      opts.selection?.primary?.kind === "node"
        ? opts.selection.primary.tag
        : opts.hover?.kind === "node"
          ? opts.hover.tag
          : null;
    drawReactions(
      ctx,
      scene,
      vis,
      opts.engineering?.reactions,
      vp,
      plane,
      items,
      opts.format,
      W,
      H,
      opts.engineering?.units,
      opts.engineering?.firstFrame,
      focusedNode,
      opts.engineering?.allReactionLabels,
      opts.engineering?.momentUnit,
      !diagram?.peak,
    );
    if (diagram) {
      const { peak } = diagram,
        eng = opts.engineering,
        data = eng.diagram;
      const tags = new Set<number>();
      if (opts.hover?.kind === "element") tags.add(opts.hover.tag);
      if (opts.selection?.primary?.kind === "element") tags.add(opts.selection.primary.tag);
      if (eng.allReactionLabels)
        for (const tag of opts.selection?.elements ?? []) {
          if (tags.size >= 20) break;
          tags.add(tag);
        }
      if (peak) {
        const {
          nodes: [a, b],
          axis,
        } = peak.record;
        const delta = [0, 1, 2].map((d) => scene.pos[3 * b + d] - scene.pos[3 * a + d]);
        const t = peak.station / (Math.hypot(...delta) || 1);
        for (let d = 0; d < 3; d++)
          p[d] = scene.pos[3 * a + d] + t * delta[d] + axis[d] * diagram.scale * peak.value;
        if (passesClip(...p, plane)) {
          vp.project(...p, q);
          items.push({
            x: q[0],
            y: q[1],
            governing: true,
            text: `E${peak.member} · ${opts.format(peak.value)} @ ${opts.format(peak.station)} ${eng.units.length}`,
            prio: 5,
          });
        }
      }
      for (const tag of tags) {
        const entry = data.layout.byId.get(tag),
          e = elementLookup(scene).get(tag);
        if (!entry || !vis.show[e]) continue;
        const axes = data.axes(tag),
          comp = eng.settings.component;
        const axis = axes?.[["Vz", "My"].includes(comp) ? 2 : 1];
        if (!axis) continue;
        const extra = eng.selectedExtreme;
        if (
          extra &&
          tag === opts.selection?.primary?.tag &&
          (tag !== peak?.member || Math.abs(extra.station - peak.station) > 1e-8)
        ) {
          const [a, b] = scene.src.elements[e].nodes.map(scene.look);
          const delta = [0, 1, 2].map((d) => scene.pos[3 * b + d] - scene.pos[3 * a + d]);
          const t = extra.station / (Math.hypot(...delta) || 1);
          for (let d = 0; d < 3; d++)
            p[d] =
              scene.pos[3 * a + d] +
              delta[d] * t +
              axis[d] * diagram.scale * extra.value * (comp === "Mz" ? -1 : 1);
          if (passesClip(...p, plane)) {
            vp.project(...p, q);
            items.push({
              x: q[0],
              y: q[1],
              prio: 4,
              text: `E${tag} · ${opts.format(extra.value)} @ ${opts.format(extra.station)} ${eng.units.length}`,
            });
          }
        }
        for (const [j, end] of ["i", "j"].entries()) {
          const k = entry.components.indexOf(end + ":" + comp);
          if (k < 0) continue;
          const off = entry.offset + k,
            n = scene.look(scene.src.elements[e].nodes[j]);
          const sign = j ? 1 : -1;
          const low = sign * (data.values?.[off] ?? data.envelope[j ? "min" : "max"][off]);
          const high = sign * (data.values?.[off] ?? data.envelope[j ? "max" : "min"][off]);
          const val = Math.abs(low) > Math.abs(high) ? low : high;
          for (let d = 0; d < 3; d++)
            p[d] = scene.pos[3 * n + d] + axis[d] * diagram.scale * val * (comp === "Mz" ? -1 : 1);
          if (!passesClip(...p, plane)) continue;
          vp.project(...p, q);
          items.push({
            x: q[0],
            y: q[1],
            governing: false,
            text: `E${tag}·${end} ${opts.format(low)}${data.envelope ? " … " + opts.format(high) : ""}`,
            prio: 3,
          });
        }
      }
    }
    const selection = opts.selection;
    const large = selection && selection.nodes.size + selection.elements.size > 20;
    const primary = selection?.primary;
    const selSet = large
      ? {
          nodes: primary?.kind === "node" ? [primary.tag] : [],
          elements: primary?.kind === "element" ? [primary.tag] : [],
        }
      : selection;
    if (selSet) {
      let count = 0;
      for (const tag of selSet.nodes ?? []) {
        if (count++ >= 60) break;
        const i = scene.look(tag);
        if (i < 0 || !vis.nodeOn[i]) continue;
        nodePos(i, scale, p);
        if (!passesClip(p[0], p[1], p[2], plane)) continue;
        vp.project(p[0], p[1], p[2], q);
        items.push({ x: q[0], y: q[1], text: "N" + tag, tag, prio: 2 });
      }
      const lookup = elementLookup(scene);
      for (const tag of selSet.elements ?? []) {
        if (count++ >= 60) break;
        const e = lookup.get(tag);
        if (e == null || !vis.show[e]) continue;
        elementCentre(e, scale, p);
        if (!passesClip(p[0], p[1], p[2], plane)) continue;
        vp.project(p[0], p[1], p[2], q);
        items.push({ x: q[0], y: q[1], text: "E" + tag, prio: 6 });
      }
    }
    if (
      !opts.categories &&
      !opts.engineering?.diagram &&
      !opts.engineering?.scalarKind &&
      opts.markers &&
      field &&
      field.maxIndex >= 0
    ) {
      for (const [side, i, v] of [
        ["max", field.maxIndex, field.max],
        ["min", field.minIndex, field.min],
      ]) {
        nodePos(i, scale, p);
        if (!passesClip(...p, plane)) continue;
        vp.project(...p, q);
        const tag = scene.nodeTags[i];
        let item = items.find((x) => x.tag === tag);
        if (!item) items.push((item = { x: q[0], y: q[1], text: "N" + tag, tag }));
        item.text += ` · ${side} ${opts.format(v)}`;
        item.side ??= side;
        item.prio = 3;
      }
    }
    if (autoLabels?.rev === camRev) {
      for (const it of autoLabels.items) {
        if (it.kind === 2 && items.some((other) => other.tag === scene.nodeTags[it.i])) continue;
        items.push({ ...it, prio: 0 });
      }
    }
    markerHits = [];
    const anchors = new Map();
    for (const item of items) {
      const key = item.x + "," + item.y;
      const other = anchors.get(key);
      if (!other) anchors.set(key, item);
      else if (item.prio || other.prio) {
        if (item.prio && item.text !== other.text) other.text += " · " + item.text;
        if (item.side) Object.assign(other, { side: item.side, tag: item.tag });
        other.prio = Math.max(item.prio ?? 0, other.prio ?? 0);
      }
      if (item.side || item.governing) {
        ctx.beginPath();
        ctx.arc(item.x, item.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = item.side
          ? css(sample(field.diverging ? theme.div : theme.seq, item.side === "max" ? 1 : 0))
          : theme.selectCss;
        ctx.fill();
        ctx.strokeStyle = theme.text;
        ctx.stroke();
      }
    }
    cb.onAnchors?.(items.filter((item) => item.governing || item.side).map(({ x, y }) => ({ x, y })));
    const occupied = opts.occupied ?? [];
    for (const it of placeLabels(ctx, [...anchors.values()], { font, W, H, occupied, max: LABEL_CAP })) {
      const border = it.side
        ? css(sample(field.diverging ? theme.div : theme.seq, it.side === "max" ? 1 : 0))
        : theme.selectCss;
      if (it.prio) {
        ctx.strokeStyle = border;
        ctx.beginPath();
        ctx.moveTo(it.x, it.y);
        ctx.lineTo(Math.max(it.rect.x, Math.min(it.x, it.rect.x + it.rect.w)), it.rect.y + it.rect.h / 2);
        ctx.stroke();
      }
      drawChip(ctx, it.rect, it.text, {
        bg: chipBg,
        fg: theme.text,
        border: it.prio && !it.subdued ? border : null,
      });
      if (it.side) markerHits.push(it);
    }
    if (box) {
      const x = Math.min(box.x0, box.x1),
        y = Math.min(box.y0, box.y1);
      const w = Math.abs(box.x1 - box.x0),
        h = Math.abs(box.y1 - box.y0);
      const crossing = box.x1 < box.x0;
      ctx.fillStyle = theme.hoverFill;
      ctx.globalAlpha = 0.25;
      ctx.fillRect(x, y, w, h);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = theme.hoverText;
      ctx.setLineDash(crossing ? [4, 3] : []);
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, w, h);
      ctx.setLineDash([]);
    }
  }

  /** After the camera settles: label what is on screen and not hidden behind something. */
  async function settled(fromFrame = false) {
    if (!scene || !vis || anim || drag?.moved || !(opts.nodeLabels || opts.elementLabels)) return;
    if (performance.now() - lastChange < LABEL_SETTLE_MS - 5) {
      if (!fromFrame) settleTimer = window.setTimeout(settled, LABEL_SETTLE_MS);
      return;
    }
    const rev = camRev;
    const vp = vpCache ?? viewProj();
    const scale = currentScale(performance.now());
    const plane = clipPlane();
    const cand = [];
    const p: [number, number, number] = [0, 0, 0],
      q = [0, 0, 0];
    const limit = Math.min(LABEL_LIMIT_MAX, Math.max(LABEL_LIMIT_MIN, Math.floor((W * H) / LABEL_AREA_PX)));
    const count = (opts.nodeLabels ? vis.nodes.length : 0) + (opts.elementLabels ? vis.elementsShown : 0);
    const crowded = () => {
      autoLabels = { rev, items: [], tooMany: true };
      cb.onLabels?.({ count, shown: 0, tooMany: true });
      invalidate();
    };
    if (opts.nodeLabels) {
      for (let k = 0; k < vis.nodes.length; k++) {
        const i = vis.nodes[k];
        nodePos(i, scale, p);
        if (!passesClip(p[0], p[1], p[2], plane)) continue;
        vp.project(p[0], p[1], p[2], q);
        if (q[0] < 2 || q[1] < 2 || q[0] > W - 2 || q[1] > H - 2 || q[2] === -Infinity) continue;
        cand.push({ kind: 2, i, x: q[0], y: q[1], text: String(scene.nodeTags[i]), prio: q[2] });
        if (cand.length > limit) return crowded();
      }
    }
    if (opts.elementLabels) {
      for (let e = 0; e < scene.ne; e++) {
        if (!vis.show[e]) continue;
        elementCentre(e, scale, p);
        if (!passesClip(p[0], p[1], p[2], plane)) continue;
        vp.project(p[0], p[1], p[2], q);
        if (q[0] < 2 || q[1] < 2 || q[0] > W - 2 || q[1] > H - 2 || q[2] === -Infinity) continue;
        cand.push({ kind: 1, i: e, x: q[0], y: q[1], text: "E" + scene.elemTag[e], prio: q[2] - 1e-6 });
        if (cand.length > limit) return crowded();
      }
    }
    if (!cand.length) {
      autoLabels = { rev, items: [] };
      cb.onLabels?.(null);
      return;
    }
    // occlusion: the ID buffer must show the item itself (or nothing) near its anchor
    const buf = await readIdsAsync(0, 0, canvas.width, canvas.height);
    if (!buf || rev !== camRev) return;
    const cw = canvas.width,
      ch = canvas.height;
    const visible = cand.filter((c) => {
      const px = Math.round(c.x * dpr),
        py = ch - 1 - Math.round(c.y * dpr);
      for (let dy = -2; dy <= 2; dy++)
        for (let dx = -2; dx <= 2; dx++) {
          const x = px + dx,
            y = py + dy;
          if (x < 0 || y < 0 || x >= cw || y >= ch) continue;
          const o = 4 * (y * cw + x);
          const v = (buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)) >>> 0;
          const hit = unpackId(v);
          if (hit && hit.kind === c.kind && hit.index === c.i) return true;
        }
      return false;
    });
    const ctx = overlay.ctx;
    autoLabels = {
      rev,
      items: placeLabels(ctx, visible, { font: `11px ${theme.mono}`, W, H, max: LABEL_CAP }),
    };
    cb.onLabels?.({ shown: autoLabels.items.length, tooMany: false });
    invalidate();
  }

  // ---- picking -------------------------------------------------------------

  function uploadDispTexture() {
    if (hasDisp() && dispTexRev !== dispRev) {
      const [data, h] = texData(
        frame.disp instanceof Float32Array ? frame.disp : Float32Array.from(frame.disp),
        scene.n,
      );
      gl.bindTexture(gl.TEXTURE_2D, res.dispTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXW, h, gl.RGB, gl.FLOAT, data);
      dispTexRev = dispRev;
    }
  }
  function renderIds() {
    if (idRev === sceneRev && res.fboSize[0] === canvas.width) return;
    const t0 = performance.now();
    ensureFbo();
    uploadDispTexture();
    const vp = viewProj();
    gl.bindFramebuffer(gl.FRAMEBUFFER, res.fbo);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.BLEND);
    const solids = solidsOn() && ensureSolidInstances().total ? res.solidInst : null;
    if (solids) {
      solidSetup(res.solidId, currentScale(performance.now()), vp, clipPlane());
      if (opts.style !== "wireframe") {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1, 2);
        drawSolidInst(solids, "tri");
        gl.disable(gl.POLYGON_OFFSET_FILL);
      } else drawSolidInst(solids, "edge");
      gl.bindVertexArray(null);
    }
    const P = res.id;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.u_mvp, false, vp.mvp);
    gl.uniform1f(P.u.u_scale, currentScale(performance.now()));
    gl.uniform4fv(P.u.u_clip, clipPlane());
    gl.uniform1i(P.u.u_texW, TEXW);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, res.posTex);
    gl.uniform1i(P.u.u_posTex, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, hasDisp() ? res.dispTex : res.posTex);
    gl.uniform1i(P.u.u_dispTex, 2);
    gl.activeTexture(gl.TEXTURE0);
    if (!hasDisp()) gl.uniform1f(P.u.u_scale, 0);
    gl.bindVertexArray(res.idVao);
    const pass = (k, mode, size = 1, count = res.idCounts[k]) => {
      const n = count;
      if (!n) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, res.idBufs[k]);
      gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 8, 0);
      gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 8, 4);
      gl.uniform1f(P.u.u_size, size * dpr);
      gl.drawArrays(mode, 0, n);
    };
    if (opts.style !== "wireframe") {
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1, 2);
      pass("tris", gl.TRIANGLES, 1, solids ? 3 * vis.trisFlat : undefined);
      gl.disable(gl.POLYGON_OFFSET_FILL);
    } else pass("edges", gl.LINES, 1, solids ? 2 * vis.edgesFlat : undefined);
    pass("lines", gl.LINES);
    pass("marks", gl.POINTS, 12);
    // shown nodes stay pickable inside solid members
    if (solids && opts.nodes) gl.disable(gl.DEPTH_TEST);
    pass("nodes", gl.POINTS, opts.nodes ? 8 : 7);
    gl.enable(gl.DEPTH_TEST);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    idRev = sceneRev;
    stats.idPassMs = performance.now() - t0;
  }

  /** Decode the nearest hit in a (2r+1)^2 window of ID pixels. */
  function nearestHit(buf, w, h, cx, cy) {
    let best = null,
      bd = Infinity;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const o = 4 * (y * w + x);
        const v = (buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)) >>> 0;
        if (!v) continue;
        const d = (x - cx) ** 2 + (y - cy) ** 2;
        if (d < bd) ((bd = d), (best = v));
      }
    return best ? unpackId(best) : null;
  }

  function region(x, y) {
    const r = Math.round(PICK_RADIUS_PX * dpr);
    const px = Math.round(x * dpr),
      py = canvas.height - 1 - Math.round(y * dpr);
    const x0 = Math.max(0, px - r),
      y0 = Math.max(0, py - r);
    const x1 = Math.min(canvas.width - 1, px + r),
      y1 = Math.min(canvas.height - 1, py + r);
    return { x0, y0, w: x1 - x0 + 1, h: y1 - y0 + 1, cx: px - x0, cy: py - y0 };
  }

  function pickSync(x, y) {
    if (!scene || !vis || lost) return null;
    const t0 = performance.now();
    renderIds();
    const g = region(x, y);
    if (g.w <= 0 || g.h <= 0) return null;
    const buf = new Uint8Array(4 * g.w * g.h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, res.fbo);
    gl.readPixels(g.x0, g.y0, g.w, g.h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    stats.lastPickMs = performance.now() - t0;
    return nearestHit(buf, g.w, g.h, g.cx, g.cy);
  }

  let readBusy = false;
  /** Read a region of the ID buffer without stalling: PBO, fence, poll. */
  async function readIdsAsync(x0, y0, w, h) {
    if (readBusy || lost || !scene) return null;
    readBusy = true;
    try {
      renderIds();
      const bytes = 4 * w * h;
      gl.bindFramebuffer(gl.FRAMEBUFFER, res.fbo);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, res.pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, bytes, gl.STREAM_READ);
      gl.readPixels(x0, y0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      for (let i = 0; i < PICK_READBACK_POLLS; i++) {
        const st = gl.clientWaitSync(sync, 0, 0);
        if (st === gl.ALREADY_SIGNALED || st === gl.CONDITION_SATISFIED) break;
        if (st === gl.WAIT_FAILED || lost) return null;
        await new Promise((r) => setTimeout(r, i < PICK_READBACK_SPIN ? 0 : PICK_READBACK_WAIT_MS));
      }
      gl.deleteSync(sync);
      const out = new Uint8Array(bytes);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, res.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, out);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      return out;
    } finally {
      readBusy = false;
    }
  }

  async function pickAsync(x, y) {
    const t0 = performance.now();
    const g = region(x, y);
    const buf = await readIdsAsync(g.x0, g.y0, g.w, g.h);
    if (!buf) return undefined;
    stats.lastPickMs = performance.now() - t0;
    return nearestHit(buf, g.w, g.h, g.cx, g.cy);
  }

  const toPick = (hit): Pick | null =>
    !hit
      ? null
      : hit.kind === KIND_NODE
        ? { kind: "node", tag: scene.nodeTags[hit.index] }
        : { kind: "element", tag: scene.elemTag[hit.index] };

  /** World point on the hit item under (x, y), or null. */
  function hitPoint(hit, x, y) {
    if (!hit) return null;
    const vp = vpCache ?? viewProj();
    const scale = currentScale(performance.now());
    const local = [0, 0, 0];
    if (hit.kind === KIND_NODE) nodePos(hit.index, scale, local);
    else {
      const ray = vp.ray(x, y);
      const nodes = elementNodes(scene, hit.index).map((i) => nodePos(i, scale, [0, 0, 0]));
      const found =
        nodes.length >= 3
          ? rayPlane(ray, nodes[0], nodes[1], nodes[2])
          : nodes.length === 2
            ? raySegment(ray, nodes[0], nodes[1])
            : null;
      if (found) local.splice(0, 3, ...found);
      else elementCentre(hit.index, scale, local);
    }
    return local.map((v, k) => v + scene.centre[k]);
  }

  /** Point on the plane through the camera target facing the viewer, under (x, y). */
  function targetPlanePoint(x, y) {
    const { r, u } = cam.inverseBasis(camera);
    const a = (x - W / 2) / camera.zoom,
      b = (H / 2 - y) / camera.zoom;
    return [0, 1, 2].map((k) => camera.target[k] + a * r[k] + b * u[k]);
  }

  function selectionCentre() {
    const sset = opts.selection;
    if (!sset || !scene) return null;
    const pts = selectionNodes(sset);
    if (!pts.length) return null;
    const b = boundsOf(pts, currentScale(performance.now()));
    return [0, 1, 2].map((k) => (b.min[k] + b.max[k]) / 2);
  }
  function selectionNodes(sset) {
    const out = new Set<number>();
    for (const tag of sset.nodes ?? []) {
      const i = scene.look(tag);
      if (i >= 0) out.add(i);
    }
    const lookup = elementLookup(scene);
    for (const tag of sset.elements ?? []) {
      const e = lookup.get(tag);
      if (e != null) for (const i of elementNodes(scene, e)) out.add(i);
    }
    return [...out];
  }
  function boundsOf(indices, scale) {
    const min = [Infinity, Infinity, Infinity],
      max = [-Infinity, -Infinity, -Infinity],
      p = [0, 0, 0];
    for (const i of indices) {
      nodePos(i, scale, p);
      for (let k = 0; k < 3; k++) {
        const v = p[k] + scene.centre[k];
        if (v < min[k]) min[k] = v;
        if (v > max[k]) max[k] = v;
      }
    }
    return { min, max };
  }

  // ---- camera moves ----------------------------------------------------------

  function stopAnim() {
    anim = null;
  }
  function animateTo(to, dur = VIEW_TRANSITION_MS) {
    anim = { from: cam.copy(camera), to, t0: performance.now(), dur };
    invalidate();
  }
  function fitTarget(base, min, max, fill = 0.88) {
    const c = cam.copy(base);
    c.persp = opts.projection !== "orthographic" && (scene?.ndm ?? 3) === 3;
    cam.fit(c, min, max, Math.max(1, W - 40), Math.max(1, H - 30), fill);
    return c;
  }
  /** Model bounds grown by the drawn deformation, so a fit keeps the deformed shape on screen. */
  function modelBounds() {
    const d = field?.dmax && hasDisp() ? Math.abs(frame.scale) * field.dmax : 0;
    const pad = (k: number) => d + (opts.solids && k === 2 ? scene.halfDepth : 0);
    return { min: scene.min.map((v, k) => v - pad(k)), max: scene.max.map((v, k) => v + pad(k)) };
  }
  let resizeFit = null;
  function viewTo(az, el, animate = true) {
    if (!scene) return;
    const c = cam.copy(camera);
    c.az = az;
    c.el = el;
    resizeFit = modelBounds;
    const b = modelBounds();
    const to = fitTarget(c, b.min, b.max);
    if (animate) animateTo(to);
    else (Object.assign(camera, to), changed());
  }
  function fitAll(animate = true) {
    if (!scene) return;
    resizeFit = modelBounds;
    const b = modelBounds();
    const to = fitTarget(camera, b.min, b.max);
    if (animate) animateTo(to);
    else (Object.assign(camera, to), changed());
  }
  function presetAngles(name) {
    let key = name;
    if ((scene?.ndm ?? 3) < 3 && (name === "front" || (name === "iso" && !scene?.solids) || name === "top"))
      key = "xy";
    const a = cam.PRESETS[key] ?? cam.PRESETS.iso;
    return [a[0] * cam.RAD, a[1] * cam.RAD];
  }

  // ---- interaction -----------------------------------------------------------

  let drag = null,
    suppressMenu = false;
  function local(e) {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  }
  function onDown(e) {
    if (!scene) return;
    canvas.setPointerCapture(e.pointerId);
    stopAnim();
    const [x, y] = local(e);
    const boxMode = e.button === 0 && (opts.boxTool || e.ctrlKey || e.metaKey) && !e.shiftKey;
    const mode = boxMode ? "box" : e.button === 0 && !e.shiftKey ? "orbit" : "pan";
    drag = {
      mode,
      button: e.button,
      sx: x,
      sy: y,
      x,
      y,
      moved: false,
      pivot: null,
      factor: null,
      add: e.shiftKey || ((e.ctrlKey || e.metaKey) && boxMode && opts.boxTool),
    };
    suppressMenu = false;
  }
  function pivotAt(x, y) {
    let hit = null;
    if (
      hoverPick &&
      hoverPos &&
      Math.hypot(hoverPos[0] - x, hoverPos[1] - y) < 3 &&
      hoverPick.rev === sceneRev
    )
      hit = hoverPick.hit;
    else hit = pickSync(x, y);
    return hitPoint(hit, x, y) ?? selectionCentre() ?? worldCentre();
  }
  function onMove(e) {
    const [x, y] = local(e);
    if (!drag) return void scheduleHover(x, y);
    const dx = x - drag.x,
      dy = y - drag.y;
    drag.x = x;
    drag.y = y;
    if (!drag.moved && Math.hypot(x - drag.sx, y - drag.sy) < 4) return;
    if (!drag.moved) {
      drag.moved = true;
      if (drag.mode !== "box") resizeFit = null;
      clearHover();
      if (drag.mode === "orbit") drag.pivot = pivotAt(drag.sx, drag.sy);
      if (drag.mode === "pan") {
        const pt = pivotAt(drag.sx, drag.sy);
        // grabbed point depth relative to the target plane (perspective only)
        const D = cam.eyeDistance(camera, H);
        const { d } = cam.basis(camera);
        const depth =
          D -
          ((pt[0] - camera.target[0]) * d[0] +
            (pt[1] - camera.target[1]) * d[1] +
            (pt[2] - camera.target[2]) * d[2]);
        drag.factor = camera.persp ? Math.max(0.05, depth / D) : 1;
      }
      if (drag.mode === "box") box = { x0: drag.sx, y0: drag.sy, x1: x, y1: y };
    }
    if (drag.mode === "orbit") cam.orbit(camera, dx, dy, drag.pivot);
    else if (drag.mode === "pan") cam.pan(camera, dx, dy, drag.factor ?? 1);
    else if (drag.mode === "box") {
      box.x1 = x;
      box.y1 = y;
      return invalidate();
    }
    changed();
  }
  function onUp(e) {
    const d = drag;
    drag = null;
    if (!d) return;
    const [x, y] = local(e);
    if (d.moved) {
      suppressMenu = d.button === 2;
      if (d.mode === "box") finishBox(d, x, y, e);
      return;
    }
    if (d.button !== 0) return;
    const marker = markerHits.find(
      ({ rect }) => x >= rect.x && x <= rect.x + rect.w && y >= rect.y && y <= rect.y + rect.h,
    );
    if (marker) return cb.onExtreme?.(marker.tag, marker.side);
    const hit = pickSync(x, y);
    const mode = e.ctrlKey || e.metaKey ? "toggle" : e.shiftKey ? "add" : "replace";
    cb.onPick?.(toPick(hit), mode);
  }
  function finishBox(d, x, y, e) {
    const x0 = Math.min(d.sx, x),
      x1 = Math.max(d.sx, x),
      y0 = Math.min(d.sy, y),
      y1 = Math.max(d.sy, y);
    const crossing = x < d.sx;
    box = null;
    invalidate();
    if (x1 - x0 < 2 || y1 - y0 < 2) return;
    const vp = vpCache ?? viewProj();
    const scale = currentScale(performance.now());
    const plane = clipPlane();
    const inside = new Uint8Array(scene.n);
    const p: [number, number, number] = [0, 0, 0],
      q = [0, 0, 0];
    const picks = [];
    for (let k = 0; k < vis.nodes.length; k++) {
      const i = vis.nodes[k];
      nodePos(i, scale, p);
      if (!passesClip(p[0], p[1], p[2], plane)) continue;
      vp.project(p[0], p[1], p[2], q);
      if (q[0] >= x0 && q[0] <= x1 && q[1] >= y0 && q[1] <= y1 && q[2] !== -Infinity) {
        inside[i] = 1;
        picks.push({ kind: "node", tag: scene.nodeTags[i] });
      }
    }
    for (let el = 0; el < scene.ne; el++) {
      if (!vis.show[el]) continue;
      const nodes = elementNodes(scene, el);
      if (!nodes.length) continue;
      let all = true,
        any = false;
      for (const i of nodes) inside[i] ? (any = true) : (all = false);
      if (crossing ? any : all) picks.push({ kind: "element", tag: scene.elemTag[el] });
    }
    const mode = d.add || e.shiftKey ? "add" : e.altKey ? "toggle" : "replace";
    cb.onBoxSelect?.(picks, mode, { crossing });
  }
  function onWheel(e) {
    resizeFit = null;
    if (!scene) return;
    e.preventDefault();
    stopAnim();
    const [x, y] = local(e);
    const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    const f = Math.exp(-Math.sign(delta) * Math.min(Math.abs(delta), WHEEL_DELTA_CAP) * WHEEL_ZOOM_RATE);
    let point = null;
    if (
      hoverPick &&
      hoverPos &&
      Math.hypot(hoverPos[0] - x, hoverPos[1] - y) < 3 &&
      hoverPick.rev === sceneRev
    )
      point = hitPoint(hoverPick.hit, x, y);
    else if (
      !wheelCache ||
      wheelCache.x !== x ||
      wheelCache.y !== y ||
      performance.now() - wheelCache.t > 400
    ) {
      const hit = pickSync(x, y);
      wheelCache = { x, y, t: performance.now(), point: hitPoint(hit, x, y) };
      point = wheelCache.point;
    } else point = wheelCache.point;
    cam.zoomAbout(camera, f, point ?? targetPlanePoint(x, y));
    if (wheelCache) wheelCache.t = performance.now();
    changed();
  }
  let wheelCache = null;
  function onContext(e) {
    e.preventDefault();
    if (suppressMenu || !scene) return void (suppressMenu = false);
    const [x, y] = local(e);
    cb.onContextMenu?.(toPick(pickSync(x, y)), e);
  }
  function onDbl(e) {
    if (!scene) return;
    const [x, y] = local(e);
    const hit = pickSync(x, y);
    if (!hit) return fitAll(true);
    // centre the view on the double-clicked point
    const pt = hitPoint(hit, x, y);
    const to = cam.copy(camera);
    resizeFit = null;
    to.target = pt;
    animateTo(to);
  }

  function scheduleHover(x, y) {
    hoverWant = [x, y];
    if (hoverBusy) return;
    hoverBusy = true;
    requestAnimationFrame(runHover);
  }
  async function runHover() {
    while (hoverWant && !drag) {
      const [x, y] = hoverWant;
      hoverWant = null;
      const rev = sceneRev;
      const hit = await pickAsync(x, y);
      if (hit === undefined) break;
      hoverPick = { hit, rev };
      hoverPos = [x, y];
      reportPointer(hit, x, y);
      const pick = toPick(hit);
      if (!samePick(pick, lastHover)) {
        lastHover = pick;
        cb.onHover?.(pick);
      }
    }
    hoverBusy = false;
  }
  let lastHover = null,
    lastPointer = null;
  /** Model coordinates under the cursor: undeformed for a node, on the element for an element. */
  function reportPointer(hit, x, y) {
    if (!cb.onPointer || !scene) return;
    let p = null;
    if (hit?.kind === KIND_NODE) {
      const i = hit.index;
      p = [0, 1, 2].map((k) => scene.pos[3 * i + k] + scene.centre[k]);
    } else if (hit) p = hitPoint(hit, x, y);
    else if ((scene.ndm ?? 3) < 3) p = targetPlanePoint(x, y).map((v, k) => v + scene.centre[k]);
    const next = p ? { x: p[0], y: p[1], z: p[2] } : null;
    if (!next && !lastPointer) return;
    lastPointer = next;
    cb.onPointer(next);
  }
  function clearHover() {
    hoverWant = null;
    if (lastPointer) {
      lastPointer = null;
      cb.onPointer?.(null);
    }
    if (lastHover) {
      lastHover = null;
      cb.onHover?.(null);
    }
  }
  const onLeave = () => {
    if (!drag) clearHover();
  };
  const onLost = (e) => {
    e.preventDefault();
    lost = true;
    cancelAnimationFrame(pending);
    pending = 0;
  };
  const onRestored = () => {
    lost = false;
    initGL();
    changed();
  };

  // Compile and link before mounting viewport UI or attaching listeners.
  try {
    initGL();
  } catch (error) {
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    throw error;
  }

  const overlay = createOverlay(parent);
  const cube = createViewCube(parent, {
    onView: ({ az, el }) => viewTo(az, el),
    onOrbit: (dx, dy) => {
      stopAnim();
      cam.orbit(camera, dx, dy, worldCentre());
      changed();
    },
  });

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", () => ((drag = null), (box = null)));
  canvas.addEventListener("pointerleave", onLeave);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("contextmenu", onContext);
  canvas.addEventListener("dblclick", onDbl);
  canvas.addEventListener("webglcontextlost", onLost);
  canvas.addEventListener("webglcontextrestored", onRestored);

  function resize() {
    const rect = parent.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width)),
      h = Math.max(1, Math.round(rect.height));
    const d = window.devicePixelRatio || 1;
    if (w === W && h === H && d === dpr) return;
    W = w;
    H = h;
    dpr = d;
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    overlay.resize(w, h, d);
    cube.invalidate();
    if (scene && !fitted) fitInitial();
    else if (scene && resizeFit) {
      const b = resizeFit();
      const base = anim?.to ?? camera;
      anim = null;
      Object.assign(camera, fitTarget(base, b.min, b.max));
    }
    changed();
  }
  function fitInitial() {
    if (W < 8 || H < 8) return;
    const [az, el] = presetAngles(scene.ndm === 3 ? "iso" : "front");
    camera.az = az;
    camera.el = el;
    const b = modelBounds();
    Object.assign(camera, fitTarget(camera, b.min, b.max));
    fitted = true;
    resizeFit = modelBounds;
  }
  const ro = new ResizeObserver(resize);
  ro.observe(parent);
  window.addEventListener("resize", resize);

  // ---- highlights ------------------------------------------------------------

  function subsetKey(sset) {
    if (!sset) return "";
    const prefix = (tags) => {
      const first = [];
      for (const tag of tags ?? []) {
        first.push(tag);
        if (first.length === 64) break;
      }
      return first.join(",");
    };
    return `${sset.nodes?.size ?? 0}:${sset.elements?.size ?? 0}:${prefix(sset.nodes)}|${prefix(sset.elements)}`;
  }
  function makeSubset(sset, buffer) {
    if (!scene || !sset || !res) return null;
    const lookup = elementLookup(scene);
    const elems = [],
      nodes = [];
    for (const tag of sset.elements ?? []) {
      const e = lookup.get(tag);
      if (e != null && vis.show[e]) elems.push(e);
    }
    for (const tag of sset.nodes ?? []) {
      const i = scene.look(tag);
      if (i >= 0 && vis.nodeOn[i]) nodes.push(i);
    }
    if (!elems.length && !nodes.length) return null;
    const sub = buildSubset(scene, elems, nodes);
    gl.bindVertexArray(res.vao);
    const ranges: Record<string, any> = packIndices(buffer, sub);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, res.visIdx);
    gl.bindVertexArray(null);
    if (scene.solids && elems.length) {
      // the same elements as solid instances, in a buffer paired with this index buffer
      let instBuf = res.subInst.get(buffer);
      if (!instBuf) res.subInst.set(buffer, (instBuf = gl.createBuffer()));
      const inst = buildInstances(scene.solids, elems, solidId);
      gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
      gl.bufferData(gl.ARRAY_BUFFER, inst.data, gl.DYNAMIC_DRAW);
      ranges.solid = { groups: inst.groups, total: inst.total, buffer: instBuf };
    }
    return ranges;
  }
  function syncHighlights(force = false) {
    if (!res || !scene || !vis) return;
    const selection = opts.selection;
    const k1 = subsetKey(selection);
    if (force || k1 !== selKey || selection?.nodes !== res.selNodes || selection?.elements !== res.selElems) {
      selKey = k1;
      res.selNodes = selection?.nodes;
      res.selElems = selection?.elements;
      res.sel = makeSubset(selection, res.selIdx);
    }
    const hover = opts.hover;
    const hset = opts.groupHover
      ? { elements: opts.groupHover }
      : hover
        ? hover.kind === "node"
          ? { nodes: [hover.tag] }
          : { elements: [hover.tag] }
        : null;
    const k2 = opts.groupHover ?? (hover ? hover.kind + hover.tag : "");
    if (force || k2 !== hovKey) {
      hovKey = k2;
      res.hov = makeSubset(hset, res.hovIdx);
    }
  }

  // ---- public API --------------------------------------------------------------

  return {
    kind: "webgl2",
    setGeometry(g, info = {}) {
      if (!g) {
        scene = vis = null;
        field = null;
        emitField();
        changed();
        return;
      }
      if (scene && scene.src === g) return;
      const t0 = performance.now();
      const keepCamera = scene && scene.n === g.nodeIds.length && scene.ndm === g.ndm;
      scene = prepareScene(g, info);
      stats.prepareMs = performance.now() - t0;
      vis = buildVisibility(scene, opts);
      if (!lost) {
        upload(scene);
        uploadVisibility();
        selKey = hovKey = null;
        syncHighlights(true);
      }
      dispRev++;
      if (!keepCamera) {
        fitted = false;
        fitInitial();
      }
      computeField();
      firstPaint = true;
      changed();
    },
    setFrame(f: FrameInput) {
      const before = frame;
      frame = { ...frame, ...f };
      if (f.disp !== undefined && f.disp !== before.disp) dispRev++;
      if (frame.animate && !before.animate) animT0 = performance.now();
      if (
        f.disp !== before.disp ||
        (f.component !== undefined && f.component !== before.component) ||
        (f.scalar !== undefined && f.scalar !== before.scalar) ||
        f.range !== undefined
      )
        computeField();
      sceneRev++;
      if ((opts.nodeLabels || opts.elementLabels) && !labelTimer)
        labelTimer = window.setTimeout(() => ((labelTimer = 0), settled(true)), LABEL_REFRESH_MS);
      invalidate();
    },
    setOptions(o) {
      const prev = opts;
      opts = { ...opts, ...o };
      if ("showUndeformed" in o) opts.undeformed = o.showUndeformed;
      if ("selectedNode" in o && !("selection" in o))
        opts.selection =
          o.selectedNode == null ? null : { nodes: new Set([o.selectedNode]), elements: new Set() };
      if (
        scene &&
        (opts.hiddenTypes !== prev.hiddenTypes ||
          opts.hiddenElements !== prev.hiddenElements ||
          opts.isolatedElements !== prev.isolatedElements)
      ) {
        const t0 = performance.now();
        vis = buildVisibility(scene, opts);
        stats.visibilityMs = performance.now() - t0;
        if (!lost) uploadVisibility();
        computeField();
        syncHighlights(true);
      } else if ("selection" in o || "hover" in o || "groupHover" in o) syncHighlights();
      if (opts.cube !== prev.cube) cube.setVisible(opts.cube);
      if (!(opts.nodeLabels || opts.elementLabels) && (prev.nodeLabels || prev.elementLabels))
        cb.onLabels?.(null);
      if (opts.projection !== prev.projection && scene) {
        // keep the apparent size at the target; just switch the projection
        camera.persp = opts.projection !== "orthographic";
      }
      const visual = [
        "style",
        "nodes",
        "supports",
        "masses",
        "constraints",
        "undeformed",
        "clip",
        "projection",
        "hiddenTypes",
        "hiddenElements",
        "isolatedElements",
        "nodeLabels",
        "elementLabels",
        "solids",
      ].some((k) => opts[k] !== prev[k]);
      if (visual) changed();
      else invalidate();
    },
    setStretch(x: number, y: number) {
      if (camera.stretch[0] === x && camera.stretch[1] === y) return;
      camera.stretch = [x, y, 1];
      anim = null;
      if (scene) fitAll(false);
    },
    fit(preset?: string, { animate = true } = {}) {
      if (!scene) return;
      if (preset) {
        const [az, el] = presetAngles(preset);
        viewTo(az, el, animate);
      } else fitAll(animate);
    },
    /** Standard view by name: front, back, left, right, top, bottom, iso. */
    view(name: string, opt?: { animate?: boolean }) {
      this.fit(name, opt);
    },
    fitTags(sset = undefined, { animate = true } = {}) {
      if (!scene) return;
      const selected = sset ?? opts.selection ?? {};
      const nodes = selectionNodes(selected);
      if (!nodes.length) return fitAll(animate);
      const b = boundsOf(nodes, currentScale(performance.now()));
      const span = Math.max(...b.max.map((v, k) => v - b.min[k]));
      // Frame the selection with about one element of context around it.
      const single =
        (selected.nodes?.size ?? selected.nodes?.length ?? 0) +
          (selected.elements?.size ?? selected.elements?.length ?? 0) ===
        1;
      const pad = single
        ? fitPadding(
            scene.src,
            scene.look,
            nodes.map((i) => scene.nodeTags[i]),
            scene.diag,
          )
        : Math.max(span * 0.15, scene.segLen * 0.75);
      for (let k = 0; k < 3; k++) ((b.min[k] -= pad), (b.max[k] += pad));
      resizeFit = () => b;
      const to = fitTarget(camera, b.min, b.max, 0.8);
      if (animate) animateTo(to);
      else (Object.assign(camera, to), changed());
    },
    async pickAt(x, y) {
      return toPick(pickSync(x, y));
    },
    /** Value of the coloured quantity at a node, for tooltips. */
    valueAt(tag) {
      if (!scene || !field) return null;
      const i = scene.look(tag);
      if (i < 0) return null;
      const d = hasDisp() ? frame.disp : null;
      if (field.comp === 4) return frame.scalar?.[i] ?? null;
      if (!d) return null;
      const x = d[3 * i],
        y = d[3 * i + 1],
        z = d[3 * i + 2];
      return field.comp === 0 ? Math.hypot(x, y, z) : field.comp === 1 ? x : field.comp === 2 ? y : z;
    },
    /** Element type and node tags for a tooltip. */
    describe(pick) {
      if (!scene || !pick) return null;
      if (pick.kind === "node") {
        const i = scene.look(pick.tag);
        if (i < 0) return null;
        return {
          kind: "node",
          tag: pick.tag,
          coords: [0, 1, 2].map((k) => scene.coords[3 * i + k]),
          fixity: scene.fixity.get(i) ?? null,
        };
      }
      const e = elementLookup(scene).get(pick.tag);
      if (e == null) return null;
      const el = scene.src.elements[e];
      return { kind: "element", tag: pick.tag, type: el.type, nodes: el.nodes };
    },
    exportCanvas() {
      draw();
      const out = document.createElement("canvas");
      out.width = canvas.width;
      out.height = canvas.height;
      const c = out.getContext("2d");
      c.drawImage(canvas, 0, 0);
      c.drawImage(overlay.surface, 0, 0);
      if (opts.cube && !cube.el.hidden) {
        const pr = parent.getBoundingClientRect(),
          cr = cube.el.getBoundingClientRect();
        c.drawImage(
          cube.surface,
          (cr.left - pr.left) * dpr,
          (cr.top - pr.top) * dpr,
          cr.width * dpr,
          cr.height * dpr,
        );
      }
      return out;
    },
    palette() {
      return { sequential: theme.seq.map(css), diverging: theme.div.map(css) };
    },
    setCamera({ position, target = camera.target, zoom = camera.zoom, zoomFactor = 1 }) {
      stopAnim();
      resizeFit = null;
      if (position) {
        const [x, y, z] = position.map((v, i) => v - target[i]);
        camera.az = Math.atan2(x, -y);
        camera.el = Math.atan2(z, Math.hypot(x, y));
      }
      Object.assign(camera, { target: [...target], zoom: zoom * zoomFactor });
      changed();
    },
    camera() {
      return { ...cam.copy(camera), width: W, height: H, dpr };
    },
    refreshTheme() {
      theme = readTheme(canvas);
      if (!lost && res) (uploadRamps(), uploadLook());
      cube.invalidate();
      emitField();
      invalidate();
    },
    stats: () => ({
      ...stats,
      sceneRev,
      visible: vis
        ? {
            nodes: vis.nodes.length,
            segments: vis.lines.length / 2,
            triangles: vis.tris.length / 3,
            solids: opts.solids && res?.solidInst ? res.solidInst.total : 0,
          }
        : null,
    }),
    // Draw now and time it: JS time, time to a GPU sync point (1-pixel readPixels),
    // and GPU time from EXT_disjoint_timer_query_webgl2 when the driver has it.
    async measure() {
      if (lost || !res) return null;
      cancelAnimationFrame(pending);
      pending = 0;
      const q = res.query;
      const t0 = performance.now();
      if (q) gl.beginQuery(timerExt.TIME_ELAPSED_EXT, q);
      draw();
      if (q) gl.endQuery(timerExt.TIME_ELAPSED_EXT);
      const t1 = performance.now();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
      const t2 = performance.now();
      let gpuMs = null;
      if (q) {
        for (let i = 0; i < GPU_TIMER_POLLS && !gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE); i++)
          await new Promise((r) => setTimeout(r, GPU_TIMER_WAIT_MS));
        if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE) && !gl.getParameter(timerExt.GPU_DISJOINT_EXT))
          gpuMs = gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6;
      }
      return { jsMs: t1 - t0, syncMs: t2 - t0, gpuMs, drawCalls: stats.drawCalls };
    },
    /** Debug: time one hover pick (ID pass if stale plus an asynchronous readback). */
    async measurePick(x, y, { stale = true } = {}) {
      if (stale) sceneRev++;
      const t0 = performance.now();
      renderIds();
      const t1 = performance.now();
      const hit = await pickAsync(x, y);
      return {
        idPassMs: t1 - t0,
        totalMs: performance.now() - t0,
        pick: hit === undefined ? undefined : toPick(hit),
      };
    },
    destroy() {
      ro.disconnect();
      window.removeEventListener("resize", resize);
      cancelAnimationFrame(pending);
      clearTimeout(settleTimer);
      res?.contour.destroy();
      res?.diagram.destroy();
      if (res) {
        gl.deleteBuffer(res.categoryIdx);
        gl.deleteBuffer(res.cutIdx);
        for (const b of [res.tplVerts, res.tplColors, res.tplIdx, res.solidBuf, ...res.subInst.values()])
          gl.deleteBuffer(b);
      }
      overlay.destroy();
      cube.destroy();
    },
  };
}

// ---- helpers -------------------------------------------------------------------

function normalize(v) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return new Float32Array([v[0] / l, v[1] / l, v[2] / l]);
}

function fmt(v) {
  if (!Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  return a !== 0 && (a >= 1e5 || a < 1e-3) ? v.toExponential(3) : (+v.toPrecision(4)).toString();
}

const samePick = (a, b) => a === b || (!!a && !!b && a.kind === b.kind && a.tag === b.tag);

function rayPlane(ray, a, b, c) {
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
    v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const den = n[0] * ray.dir[0] + n[1] * ray.dir[1] + n[2] * ray.dir[2];
  if (Math.abs(den) < 1e-12) return null;
  const t = (n[0] * (a[0] - ray.o[0]) + n[1] * (a[1] - ray.o[1]) + n[2] * (a[2] - ray.o[2])) / den;
  return [0, 1, 2].map((k) => ray.o[k] + t * ray.dir[k]);
}

function raySegment(ray, a, b) {
  // closest point on segment ab to the ray
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
    d = ray.dir;
  const w = [a[0] - ray.o[0], a[1] - ray.o[1], a[2] - ray.o[2]];
  const A = u[0] * u[0] + u[1] * u[1] + u[2] * u[2],
    B = u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
  const C = 1,
    Dd = u[0] * w[0] + u[1] * w[1] + u[2] * w[2],
    E = d[0] * w[0] + d[1] * w[1] + d[2] * w[2];
  const den = A * C - B * B;
  let s = den > 1e-12 ? (B * E - C * Dd) / den : 0;
  s = Math.min(1, Math.max(0, s));
  return [0, 1, 2].map((k) => a[k] + s * u[k]);
}
