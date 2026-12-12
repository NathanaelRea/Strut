// Fibre section drawn to scale: fibres by position and area, coloured by material, with the
// overall dimensions, the area-weighted centroid and a legend. Canvas, redrawn on resize and theme.
import * as ui from "../../ui/index.js";

const PALETTE = ["--plot-1", "--plot-2", "--plot-3", "--plot-4", "--plot-5", "--plot-6", "--plot-7", "--plot-8"];

/** Area, centroid and second moments about the centroid. */
export function fibreStats(fibres) {
  let A = 0, Ay = 0, Az = 0;
  for (const f of fibres) { A += f.area; Ay += f.area * f.y; Az += f.area * f.z; }
  const yc = A ? Ay / A : 0, zc = A ? Az / A : 0;
  let Iz = 0, Iy = 0;
  for (const f of fibres) { Iz += f.area * (f.y - yc) ** 2; Iy += f.area * (f.z - zc) ** 2; }
  return { A, yc, zc, Iz, Iy };
}

/**
 * createFibreView({ section, materialName(tag) -> string, digits, lengthUnit })
 *   -> { el, update(props), destroy() }
 */
export function createFibreView(props) {
  const p = { ...props };
  const canvas = ui.h("canvas", { class: "insp-fibre-canvas", role: "img" });
  const legend = ui.h("div", { class: "insp-fibre-legend" });
  const el = ui.h("div", { class: "insp-fibre" }, canvas, legend);
  let width = 0;
  const ro = new ResizeObserver((entries) => {
    const w = Math.floor(entries[entries.length - 1].contentRect.width);
    if (w && w !== width) { width = w; draw(); }
  });
  ro.observe(el);
  const stopTheme = ui.onThemeChange(() => draw());

  function materials() {
    const order = [];
    const by = new Map();
    for (const f of p.section.fibers) {
      const key = String(f.material);
      if (!by.has(key)) { by.set(key, { key, count: 0, area: 0 }); order.push(key); }
      const m = by.get(key);
      m.count++;
      m.area += f.area;
    }
    order.forEach((k, i) => { by.get(k).color = ui.cssVar(PALETTE[i % PALETTE.length], el); });
    return { order, by };
  }

  function draw() {
    const fibres = p.section?.fibers ?? [];
    const fmt = (v) => ui.formatNumber(v, { digits: p.digits ?? 4 });
    const unit = p.lengthUnit ? " " + p.lengthUnit : "";
    const mats = materials();
    // Legend.
    ui.clear(legend, mats.order.map((k) => {
      const m = mats.by.get(k);
      return ui.h("div", { class: "insp-fibre-key" },
        ui.h("span", { class: "insp-fibre-swatch", style: { background: m.color } }),
        ui.h("span", { class: "insp-fibre-name" }, p.materialName?.(k) ?? "Material " + k),
        ui.h("span", { class: "insp-fibre-meta" }, `${ui.formatInt(m.count)} · A ${fmt(m.area)}`));
    }));
    if (!width || !fibres.length) return;
    let zmin = Infinity, zmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    // Each fibre is drawn as a square of its own area, which is how patches discretise.
    const half = (f) => Math.sqrt(Math.max(f.area, 0)) / 2;
    for (const f of fibres) {
      const r = half(f);
      zmin = Math.min(zmin, f.z - r); zmax = Math.max(zmax, f.z + r);
      ymin = Math.min(ymin, f.y - r); ymax = Math.max(ymax, f.y + r);
    }
    const zspan = zmax - zmin || 1, yspan = ymax - ymin || 1;
    const pad = { l: 34, r: 14, t: 12, b: 28 };
    const W = width;
    const H = Math.round(Math.min(280, Math.max(120, (W - pad.l - pad.r) * yspan / zspan + pad.t + pad.b)));
    const scale = Math.min((W - pad.l - pad.r) / zspan, (H - pad.t - pad.b) / yspan);
    const ox = pad.l + ((W - pad.l - pad.r) - zspan * scale) / 2, oy = pad.t + ((H - pad.t - pad.b) - yspan * scale) / 2;
    const X = (z) => ox + (z - zmin) * scale, Y = (y) => oy + (ymax - y) * scale;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = W + "px";
    canvas.style.height = H + "px";
    const c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const muted = ui.cssVar("--muted", el), line = ui.cssVar("--line-strong", el), text = ui.cssVar("--fg-2", el);
    const font = ui.cssVar("--font", el) || "sans-serif";
    // Centroid axes.
    const { yc, zc } = fibreStats(fibres);
    c.strokeStyle = line;
    c.lineWidth = 1;
    c.setLineDash([3, 3]);
    c.beginPath();
    c.moveTo(Math.round(X(zmin) - 6) + 0.5, Math.round(Y(yc)) + 0.5); c.lineTo(Math.round(X(zmax) + 6) + 0.5, Math.round(Y(yc)) + 0.5);
    c.moveTo(Math.round(X(zc)) + 0.5, Math.round(Y(ymax) - 6) + 0.5); c.lineTo(Math.round(X(zc)) + 0.5, Math.round(Y(ymin) + 6) + 0.5);
    c.stroke();
    c.setLineDash([]);
    // Fibres to scale with a hairline gap, at least two pixels so small bars stay visible.
    // Patch cells tile and are drawn as squares; isolated fibres (reinforcing bars) as circles.
    const round = barMask(fibres);
    fibres.forEach((f, i) => {
      c.fillStyle = mats.by.get(String(f.material)).color;
      if (round[i]) {
        const r = Math.max(1.5, Math.sqrt(Math.max(f.area, 0) / Math.PI) * scale);
        c.beginPath();
        c.arc(X(f.z), Y(f.y), r, 0, Math.PI * 2);
        c.fill();
        return;
      }
      const side = Math.max(2, 2 * half(f) * scale - (2 * half(f) * scale > 6 ? 1 : 0));
      c.fillRect(X(f.z) - side / 2, Y(f.y) - side / 2, side, side);
    });
    // Dimension lines: overall width (z) below, depth (y) on the left.
    c.strokeStyle = muted;
    c.fillStyle = text;
    c.font = `11px ${font}`;
    const by = Math.round(H - pad.b + 10) + 0.5, lx = Math.round(pad.l - 12) + 0.5;
    c.beginPath();
    c.moveTo(X(zmin), by); c.lineTo(X(zmax), by);
    c.moveTo(X(zmin), by - 3); c.lineTo(X(zmin), by + 3);
    c.moveTo(X(zmax), by - 3); c.lineTo(X(zmax), by + 3);
    c.moveTo(lx, Y(ymax)); c.lineTo(lx, Y(ymin));
    c.moveTo(lx - 3, Y(ymax)); c.lineTo(lx + 3, Y(ymax));
    c.moveTo(lx - 3, Y(ymin)); c.lineTo(lx + 3, Y(ymin));
    c.stroke();
    c.textAlign = "center";
    c.textBaseline = "top";
    c.fillText(`z ${fmt(zspan)}${unit}`, (X(zmin) + X(zmax)) / 2, by + 4);
    c.save();
    c.translate(lx - 4, (Y(ymax) + Y(ymin)) / 2);
    c.rotate(-Math.PI / 2);
    c.textBaseline = "bottom";
    c.fillText(`y ${fmt(yspan)}${unit}`, 0, 0);
    c.restore();
    canvas.setAttribute("aria-label", `Fibre section, ${fibres.length} fibres, ${fmt(zspan)} by ${fmt(yspan)}${unit}`);
  }

  draw();
  return {
    el,
    update(patch) { Object.assign(p, patch); draw(); },
    destroy() { ro.disconnect(); stopTheme(); el.remove(); },
  };
}

const bars = new WeakMap();
/**
 * Which fibres are bars: a fibre whose nearest neighbour of the same material is farther than
 * 1.5 of its own width does not tile a patch, so it is a point fibre (a layer or a single bar).
 * Computed once per fibre list; large lists (patch meshes) stay squares.
 */
function barMask(fibres) {
  if (bars.has(fibres)) return bars.get(fibres);
  const n = fibres.length, out = new Uint8Array(n);
  if (n <= 4000) {
    for (let i = 0; i < n; i++) {
      const f = fibres[i], w = Math.sqrt(Math.max(f.area, 0));
      if (!(w > 0)) continue;
      let near = Infinity;
      for (let j = 0; j < n && near > 1.5 * w; j++) {
        if (j === i || fibres[j].material !== f.material) continue;
        near = Math.min(near, Math.hypot(fibres[j].y - f.y, fibres[j].z - f.z));
      }
      out[i] = near > 1.5 * w ? 1 : 0;
    }
  }
  bars.set(fibres, out);
  return out;
}
