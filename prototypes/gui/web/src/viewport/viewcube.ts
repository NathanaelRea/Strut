// Clickable view cube with an axis triad, drawn on a small 2D canvas.
// Click a face for a standard view, a corner for an isometric one; drag on it to orbit.
import { basis } from "./camera.js";

const SIZE = 112;
const FACES = [
  { n: [0, -1, 0], label: "FRONT", right: [1, 0, 0], down: [0, 0, -1] },
  { n: [0, 1, 0], label: "BACK", right: [-1, 0, 0], down: [0, 0, -1] },
  { n: [1, 0, 0], label: "RIGHT", right: [0, 1, 0], down: [0, 0, -1] },
  { n: [-1, 0, 0], label: "LEFT", right: [0, -1, 0], down: [0, 0, -1] },
  { n: [0, 0, 1], label: "TOP", right: [1, 0, 0], down: [0, -1, 0] },
  { n: [0, 0, -1], label: "BOTTOM", right: [1, 0, 0], down: [0, 1, 0] },
];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Azimuth and elevation (radians) that look along -dir, i.e. the eye sits at +dir. */
export function anglesFor(dir, currentAz = 0) {
  const l = Math.hypot(...dir);
  const d = dir.map((x) => x / l);
  const el = Math.asin(Math.max(-1, Math.min(1, d[2])));
  const flat = Math.hypot(d[0], d[1]);
  const az = flat < 1e-6 ? Math.round(currentAz / (Math.PI / 2)) * (Math.PI / 2) : Math.atan2(d[0], -d[1]);
  return { az, el };
}

/**
 * @param {HTMLElement} parent
 * @param {{ onView: (a: {az:number, el:number}) => void, onOrbit: (dx:number, dy:number) => void }} cb
 */
export function createViewCube(parent, cb) {
  const el = document.createElement("canvas");
  el.className = "vp-cube";
  el.style.cssText = `position:absolute;left:4px;bottom:4px;width:${SIZE}px;height:${SIZE}px;touch-action:none;cursor:pointer`;
  parent.append(el);
  const surface = el.transferControlToOffscreen?.() ?? el;
  const ctx = surface.getContext("2d");
  let cam = null,
    theme = null,
    ndm = 3,
    hot = null,
    key = "",
    visible = true;
  let hits = []; // [{ kind, poly | c, r, dir }]

  function paint() {
    if (!cam || !theme || !visible) return;
    const k = `${cam.az}|${cam.el}|${hot}|${window.devicePixelRatio}|${theme.bgCss}|${ndm}`;
    if (k === key) return;
    key = k;
    const dpr = window.devicePixelRatio || 1;
    if (surface.width !== Math.round(SIZE * dpr)) surface.width = surface.height = Math.round(SIZE * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, SIZE, SIZE);
    const { r, u, d } = basis(cam);
    const s = 25,
      cx = SIZE / 2 + 8,
      cy = SIZE / 2 - 8;
    const P = (p) => [cx + s * dot(p, r), cy - s * dot(p, u)];
    hits = [];
    // a 2D model has one meaningful view: draw the axes only
    const faces =
      ndm === 3
        ? FACES.map((f) => ({ ...f, depth: dot(f.n, d) }))
            .filter((f) => f.depth > 1e-3)
            .sort((a, b) => a.depth - b.depth)
        : [];
    for (const f of faces) {
      const a = f.right,
        b = f.down;
      const corner = (i, j) => P([0, 1, 2].map((k) => f.n[k] + i * a[k] + j * b[k]));
      const poly = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
      const isHot = hot === f.label;
      ctx.beginPath();
      poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.globalAlpha = 0.92;
      ctx.fillStyle = isHot ? theme.hoverFill : theme.cubeFill;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = theme.cubeLine;
      ctx.lineWidth = 1;
      ctx.stroke();
      // label drawn in the face plane via an affine map, only when the face is not too oblique
      if (f.depth > 0.35) {
        const o = P(f.n),
          ex = P(f.n.map((v, k) => v + a[k])),
          ey = P(f.n.map((v, k) => v + b[k]));
        ctx.save();
        ctx.setTransform(
          dpr * (ex[0] - o[0]),
          dpr * (ex[1] - o[1]),
          dpr * (ey[0] - o[0]),
          dpr * (ey[1] - o[1]),
          dpr * o[0],
          dpr * o[1],
        );
        ctx.font = `600 0.36px ${theme.font}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = isHot ? theme.hoverText : theme.cubeText;
        const w = ctx.measureText(f.label).width;
        const fit = Math.min(1, 1.7 / w);
        ctx.scale(fit, fit);
        ctx.fillText(f.label, 0, 0.02);
        ctx.restore();
      }
      hits.push({ kind: "face", poly, dir: f.n, label: f.label, depth: f.depth });
    }
    // corners: visible ones get a small hot spot for isometric views
    for (let c = 0; c < 8; c++) {
      const p = [c & 1 ? 1 : -1, c & 2 ? 1 : -1, c & 4 ? 1 : -1];
      if (dot(p, d) <= 0.2 || ndm !== 3) continue;
      const [x, y] = P(p);
      const id = "corner" + c;
      if (hot === id) {
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
        ctx.fillStyle = theme.hoverText;
        ctx.fill();
      }
      hits.unshift({ kind: "corner", c: [x, y], r: 6, dir: p, label: id });
    }
    // axis triad from the back-bottom-left corner
    const origin = [-1.4, -1.4, -1.4];
    const axes = ndm === 3 ? 3 : 2;
    ctx.lineWidth = 1.5;
    ctx.font = `600 10px ${theme.font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const [ox, oy] = P(origin);
    for (let k = 0; k < axes; k++) {
      const tip = origin.slice();
      tip[k] += 1.25;
      const [x, y] = P(tip);
      ctx.strokeStyle = ctx.fillStyle = theme.axes[k];
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(x, y);
      ctx.stroke();
      const lx = x + (x - ox) * 0.35,
        ly = y + (y - oy) * 0.35;
      if (Math.hypot(x - ox, y - oy) > 4) ctx.fillText("XYZ"[k], lx, ly);
    }
  }

  function hitAt(e) {
    const rect = el.getBoundingClientRect();
    const x = e.clientX - rect.left,
      y = e.clientY - rect.top;
    for (const h of hits) {
      if (h.kind === "corner" && Math.hypot(x - h.c[0], y - h.c[1]) <= h.r) return h;
    }
    for (let i = hits.length - 1; i >= 0; i--) {
      const h = hits[i];
      if (h.kind === "face" && inside(h.poly, x, y)) return h;
    }
    return null;
  }

  let drag = null;
  el.addEventListener("pointermove", (e) => {
    if (drag) {
      const dx = e.clientX - drag.x,
        dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 3) return;
      drag.moved = true;
      drag.x = e.clientX;
      drag.y = e.clientY;
      cb.onOrbit(dx, dy);
      return;
    }
    const h = hitAt(e);
    const next = h ? h.label : null;
    if (next !== hot) {
      hot = next;
      el.title = h
        ? h.kind === "corner"
          ? "Isometric view"
          : `${h.label[0]}${h.label.slice(1).toLowerCase()} view`
        : "";
      key = "";
      paint();
    }
  });
  el.addEventListener("pointerleave", () => {
    if (hot) ((hot = null), (key = ""), paint());
  });
  el.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    el.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, moved: false };
  });
  el.addEventListener("pointerup", (e) => {
    const was = drag;
    drag = null;
    if (!was || was.moved) return;
    const h = hitAt(e);
    if (h) cb.onView(anglesFor(h.dir, cam?.az ?? 0));
  });
  el.addEventListener("contextmenu", (e) => e.preventDefault());

  return {
    el,
    surface,
    update(camera, th, dims) {
      cam = camera;
      theme = th;
      ndm = dims;
      paint();
    },
    setVisible(on) {
      visible = on;
      el.hidden = !on;
      key = "";
      paint();
    },
    invalidate() {
      key = "";
      paint();
    },
    destroy: () => el.remove(),
  };
}

function inside(poly, x, y) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i],
      [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
