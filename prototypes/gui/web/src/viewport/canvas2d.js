import { fitPadding } from "./fit-context.js";
// Canvas 2D Renderer. Projects every node once per draw into a Float32Array and
// batches strokes by colour bucket. Draws only on change, through rAF.
import * as cam from "./camera.js";

const BUCKETS = 16;
const PICK_PX = 7;

/** @returns {import("./renderer.js").Renderer} */
// The fallback: magnitude colouring, node picking and the orthographic camera only.
// Options it does not draw (labels, supports by type, section cut, ...) are accepted and ignored.
export function createCanvas2dRenderer(canvas, callbacks = {}) {
  const onPick = (tag) => callbacks.onPick?.(tag == null ? null : { kind: "node", tag }, "replace");
  const ctx = canvas.getContext("2d");
  const camera = cam.createCamera();
  let W = 1, H = 1, dpr = 1;
  let theme = readTheme();

  let geom = null; // prepared model
  let frame = { disp: null, scale: 1, colorMax: 0 };
  let opts = { hiddenTypes: {}, selectedNode: null, showUndeformed: true };
  let P = new Float32Array(0); // projected (deformed) nodes, 2N
  let P0 = new Float32Array(0); // projected undeformed nodes, 2N
  let pending = 0;
  let autoFit = true, fitBounds = null;

  // ---- model preparation ------------------------------------------------

  function prepare(g) {
    const n = g.nodeIds.length;
    const index = new Map(g.nodeIds.map((t, i) => [t, i]));
    const typeId = new Map();
    const tid = (t) => (typeId.has(t) ? typeId.get(t) : (typeId.set(t, typeId.size), typeId.size - 1));
    const seg = [], segT = [], poly = [], polyStart = [0], polyT = [], mark = [], markT = [];
    const c = g.coords;
    const same = (a, b) => c[3 * a] === c[3 * b] && c[3 * a + 1] === c[3 * b + 1] && c[3 * a + 2] === c[3 * b + 2];
    const BRICK = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];

    for (const e of g.elements) {
      const t = tid(e.type);
      const ix = e.nodes.map((tag) => index.get(tag)).filter((i) => i !== undefined);
      const k = ix.length;
      if (k === 0) continue;
      if (k === 1 || ix.every((i) => same(i, ix[0]))) {
        mark.push(ix[0]);
        markT.push(t);
      } else if (k === 2) {
        seg.push(ix[0], ix[1]);
        segT.push(t);
      } else if ((k === 3 || k === 4) && e.nodes.length === k) {
        poly.push(...ix);
        polyStart.push(poly.length);
        polyT.push(t);
      } else if (k === 8 && e.nodes.length === 8) {
        for (let j = 0; j < 24; j += 2) {
          seg.push(ix[BRICK[j]], ix[BRICK[j + 1]]);
          segT.push(t);
        }
      } else {
        for (let j = 0; j + 1 < k; j++) {
          seg.push(ix[j], ix[j + 1]);
          segT.push(t);
        }
      }
    }
    // Supports: every translational dof fixed, or only some of them.
    const nt = Math.min(g.ndm, 3);
    const full = [], part = [];
    for (const f of g.fixed) {
      const i = index.get(f.node);
      if (i === undefined) continue;
      let k = 0;
      for (let d = 1; d <= nt; d++) if (f.dofs.includes(d)) k++;
      (k === nt ? full : part).push(i);
    }
    const fixed = Int32Array.from(full);
    const fixedPart = Int32Array.from(part);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < n; i++)
      for (let k = 0; k < 3; k++) {
        min[k] = Math.min(min[k], c[3 * i + k]);
        max[k] = Math.max(max[k], c[3 * i + k]);
      }
    if (!n) min.fill(0), max.fill(1);
    const lengths = [];
    for (const element of g.elements) {
      const a = index.get(element.nodes[0]), b = index.get(element.nodes[1]);
      if (a == null || b == null) continue;
      const length = Math.hypot(...[0, 1, 2].map((k) => c[3 * b + k] - c[3 * a + k]));
      if (length > 0) lengths.push(length);
      if (lengths.length === 512) break;
    }
    lengths.sort((a, b) => a - b);
    return {
      typicalLength: lengths[lengths.length >> 1] ?? 0,
      src: g,
      n,
      ndm: g.ndm,
      index,
      coords: Float64Array.from(c),
      types: [...typeId.keys()],
      hidden: new Uint8Array(typeId.size),
      seg: Int32Array.from(seg),
      segT: Uint16Array.from(segT),
      poly: Int32Array.from(poly),
      polyStart: Int32Array.from(polyStart),
      polyT: Uint16Array.from(polyT),
      mark: Int32Array.from(mark),
      markT: Uint16Array.from(markT),
      fixed,
      fixedPart,
      min,
      max,
      diag: Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 1,
      mag: new Float32Array(n),
      segB: new Uint8Array(segT.length),
      polyB: new Uint8Array(polyT.length),
    };
  }

  function applyHidden() {
    if (!geom) return;
    geom.types.forEach((t, i) => (geom.hidden[i] = opts.hiddenTypes[t] ? 1 : 0));
  }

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
  function drawInner() {
    pending = 0;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, W, H);
    if (!geom) return;
    const g = geom;
    const disp = frame.disp && frame.disp.length === 3 * g.n ? frame.disp : null;

    if (P.length !== 2 * g.n) (P = new Float32Array(2 * g.n)), (P0 = new Float32Array(2 * g.n));
    cam.project(camera, W, H, g.coords, disp, frame.scale, P);
    ctx.lineJoin = "round";

    if (disp && opts.showUndeformed) {
      cam.project(camera, W, H, g.coords, null, 1, P0);
      ctx.strokeStyle = theme.undeformed;
      ctx.lineWidth = 1;
      ctx.beginPath();
      addSegs(P0, -1);
      addPolys(P0, -1);
      ctx.stroke();
    }

    // colour buckets
    let nb = 1;
    let colors = [theme.model];
    if (disp) {
      nb = BUCKETS;
      colors = theme.ramp;
      const inv = frame.colorMax > 0 ? nb / frame.colorMax : 0;
      for (let i = 0; i < g.n; i++) {
        const x = disp[3 * i], y = disp[3 * i + 1], z = disp[3 * i + 2];
        g.mag[i] = Math.sqrt(x * x + y * y + z * z) * inv;
      }
      for (let s = 0; s < g.segB.length; s++) {
        const m = 0.5 * (g.mag[g.seg[2 * s]] + g.mag[g.seg[2 * s + 1]]);
        g.segB[s] = Math.min(nb - 1, m | 0);
      }
      for (let p = 0; p < g.polyB.length; p++) {
        let m = 0;
        const a = g.polyStart[p], b = g.polyStart[p + 1];
        for (let j = a; j < b; j++) m += g.mag[g.poly[j]];
        g.polyB[p] = Math.min(nb - 1, (m / (b - a)) | 0);
      }
    } else {
      g.segB.fill(0);
      g.polyB.fill(0);
    }

    for (let b = 0; b < nb; b++) {
      if (g.polyB.length) {
        ctx.beginPath();
        if (addPolys(P, b)) {
          ctx.globalAlpha = theme.dark ? 0.22 : 0.18;
          ctx.fillStyle = colors[b];
          ctx.fill();
          ctx.globalAlpha = 0.9;
          ctx.strokeStyle = colors[b];
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      }
      ctx.beginPath();
      if (addSegs(P, b)) {
        ctx.strokeStyle = colors[b];
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }

    // 1-node and zero-length elements
    ctx.fillStyle = theme.marker;
    for (let m = 0; m < g.mark.length; m++) {
      if (g.hidden[g.markT[m]]) continue;
      const i = g.mark[m];
      ctx.fillRect(P[2 * i] - 3, P[2 * i + 1] - 3, 6, 6);
    }

    // node dots only when nodes are far enough apart to read
    const spacing = (camera.zoom * g.diag) / Math.sqrt(Math.max(1, g.n));
    if (spacing > 18 && g.n < 20000) {
      ctx.fillStyle = theme.node;
      ctx.beginPath();
      for (let i = 0; i < g.n; i++) ctx.rect(P[2 * i] - 1.5, P[2 * i + 1] - 1.5, 3, 3);
      ctx.fill();
    }

    drawSupports(g);

    const sel = opts.selectedNode != null ? g.index.get(opts.selectedNode) : undefined;
    if (sel !== undefined) {
      const x = P[2 * sel], y = P[2 * sel + 1];
      ctx.strokeStyle = theme.select;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.fillStyle = theme.select;
      ctx.fillRect(x - 2, y - 2, 4, 4);
    }

    drawTriad(g.ndm);
    if (disp) drawLegend();
  }

  // Add visible segments in bucket b (or all when b < 0) to the current path.
  function addSegs(Q, b) {
    const g = geom;
    let any = false;
    for (let s = 0; s < g.segT.length; s++) {
      if (g.hidden[g.segT[s]] || (b >= 0 && g.segB[s] !== b)) continue;
      const i = g.seg[2 * s], j = g.seg[2 * s + 1];
      ctx.moveTo(Q[2 * i], Q[2 * i + 1]);
      ctx.lineTo(Q[2 * j], Q[2 * j + 1]);
      any = true;
    }
    return any;
  }

  function addPolys(Q, b) {
    const g = geom;
    let any = false;
    for (let p = 0; p < g.polyT.length; p++) {
      if (g.hidden[g.polyT[p]] || (b >= 0 && g.polyB[p] !== b)) continue;
      const a = g.polyStart[p], e = g.polyStart[p + 1];
      ctx.moveTo(Q[2 * g.poly[a]], Q[2 * g.poly[a] + 1]);
      for (let j = a + 1; j < e; j++) ctx.lineTo(Q[2 * g.poly[j]], Q[2 * g.poly[j] + 1]);
      ctx.closePath();
      any = true;
    }
    return any;
  }

  // Filled triangles for nodes with all translations fixed; small open circles
  // for partial fixity, unless there are so many that they bury the model.
  function drawSupports(g) {
    ctx.strokeStyle = theme.support;
    ctx.fillStyle = theme.support;
    ctx.lineWidth = 1;
    if (g.fixed.length) {
      const s = g.fixed.length > 2000 ? 3 : 5;
      ctx.beginPath();
      for (let k = 0; k < g.fixed.length; k++) {
        const i = g.fixed[k];
        const x = P[2 * i], y = P[2 * i + 1];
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
        ctx.moveTo(P[2 * i] + 3, P[2 * i + 1]);
        ctx.arc(P[2 * i], P[2 * i + 1], 3, 0, 2 * Math.PI);
      }
      ctx.stroke();
    }
  }

  function drawTriad(ndm) {
    const { r, u } = cam.basis(camera);
    const ox = 34, oy = H - 34, L = 22;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1.5;
    const axes = ndm === 3 ? 3 : 2;
    for (let k = 0; k < axes; k++) {
      const dx = r[k] * L, dy = -u[k] * L;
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
    const w = 10, h = 120, x = W - 24, y = 44;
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
    ctx.fillText(fmt(frame.colorMax), x - 4, y + 2);
    ctx.fillText("0", x - 4, y + h - 2);
    ctx.fillText(frame.source === "mode" ? "|φ|" : "|u|", x + w, y - 10);
  }

  // ---- interaction ------------------------------------------------------

  let drag = null;
  function onDown(e) {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, button: e.button, moved: false };
  }
  function onMove(e) {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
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
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    let best = -1, bd = PICK_PX * PICK_PX;
    for (let i = 0; i < geom.n; i++) {
      const dx = P[2 * i] - x, dy = P[2 * i + 1] - y;
      const d = dx * dx + dy * dy;
      if (d <= bd) (bd = d), (best = i);
    }
    onPick(best < 0 ? null : geom.src.nodeIds[best]);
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
    const w = Math.max(1, Math.round(box.width)), h = Math.max(1, Math.round(box.height));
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
    cam.fit(camera, fitBounds?.min ?? geom.min, fitBounds?.max ?? geom.max, W - 70, H - 50, 0.88); // room for toolbar and legend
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
      fitBounds = null;
      if (!keepCamera) {
        cam.setPreset(camera, g.ndm === 3 ? "iso" : "xy");
        fitNow();
      }
      invalidate();
    },
    setFrame(f) {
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
      applyHidden();
      invalidate();
    },
    fit(preset) {
      fitBounds = null;
      const name = preset && (geom?.ndm ?? 3) < 3 && ["front", "top", "iso"].includes(preset) ? "xy" : preset;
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
      for (const element of geom.src.elements) if (elements.has(element.id)) for (const tag of element.nodes) tags.add(tag);
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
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
      const pad = single ? fitPadding(geom.src, tag => geom.index.get(tag), tags, geom.diag) : Math.max(geom.diag / 10, 5 * geom.typicalLength);
      fitBounds = { min: min.map((v) => v - pad), max: max.map((v) => v + pad) };
      fitNow();
      invalidate();
    },
    async pickAt() {
      return null;
    },
    valueAt: () => null,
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
