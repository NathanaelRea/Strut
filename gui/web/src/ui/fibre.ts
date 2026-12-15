// Section drawn to scale in its local y-z plane: the exact patch outlines from the model geometry
// (when known), the engine's fibres on top by position and area, coloured by material, with the
// local axes, the overall dimensions, the area-weighted centroid and a legend. Canvas, redrawn on
// resize and theme. "Enlarge" draws it taller for detail.
import * as ui from "./index.js";

const PALETTE = [
  "--plot-1",
  "--plot-2",
  "--plot-3",
  "--plot-4",
  "--plot-5",
  "--plot-6",
  "--plot-7",
  "--plot-8",
];

export type { Profile };
import type { SectionProfile as Profile } from "../contract.js";

/** Area, centroid and second moments about the centroid. */
export function fibreStats(fibres) {
  let A = 0,
    Ay = 0,
    Az = 0;
  for (const f of fibres) {
    A += f.area;
    Ay += f.area * f.y;
    Az += f.area * f.z;
  }
  const yc = A ? Ay / A : 0,
    zc = A ? Az / A : 0;
  let Iz = 0,
    Iy = 0;
  for (const f of fibres) {
    Iz += f.area * (f.y - yc) ** 2;
    Iy += f.area * (f.z - zc) ** 2;
  }
  return { A, yc, zc, Iz, Iy };
}

/** A profile's usable loops (at least three finite [y, z] points each), or null. */
export function cleanProfile(raw): Profile | null {
  if (!raw || !Array.isArray(raw.loops)) return null;
  const loops = [],
    materials = [];
  raw.loops.forEach((loop, i) => {
    if (!Array.isArray(loop)) return;
    const pts = loop.filter((p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]));
    if (pts.length < 3) return;
    loops.push(pts);
    const m = Array.isArray(raw.materials) ? raw.materials[i] : undefined;
    materials.push(m == null ? undefined : String(m));
  });
  if (!loops.length) return null;
  return { loops, materials: materials.some((m) => m != null) ? materials : undefined };
}

function loopArea(loop) {
  let a = 0;
  for (let i = 0, n = loop.length; i < n; i++) {
    const [y1, z1] = loop[i],
      [y2, z2] = loop[(i + 1) % n];
    a += z1 * y2 - z2 * y1;
  }
  return a / 2;
}

/** Each patch contributes independently, including overlapping flange and web fibres. */
export function profileArea(profile: Profile) {
  return profile.loops.reduce((a, loop) => a + Math.abs(loopArea(loop)), 0);
}

/**
 * createFibreView({ section, profile, materialName(tag) -> string, digits, lengthUnit })
 *   -> { el, update(props), destroy() }
 */
export function createFibreView(props) {
  const p = { ...props };
  let large = false;
  const canvas = ui.h("canvas", { class: "insp-fibre-canvas", role: "img" });
  const readout = ui.h("span", { class: "insp-fibre-readout", "aria-live": "off" });
  const enlarge = ui.h(
    "button",
    {
      type: "button",
      class: "insp-fibre-zoom",
      "aria-pressed": "false",
      onClick: () => {
        large = !large;
        enlarge.setAttribute("aria-pressed", String(large));
        enlarge.textContent = large ? "Fit" : "Enlarge";
        el.classList.toggle("is-large", large);
        draw();
      },
    },
    "Enlarge",
  );
  const bar = ui.h("div", { class: "insp-fibre-bar" }, readout, enlarge);
  const legend = ui.h("div", { class: "insp-fibre-legend" });
  const el = ui.h("div", { class: "insp-fibre" }, bar, canvas, legend);
  let width = 0;
  let inverse = null; // (px, py) -> [y, z] of the last draw
  const ro = new ResizeObserver((entries) => {
    const w = Math.floor(entries[entries.length - 1].contentRect.width);
    if (w && w !== width) {
      width = w;
      draw();
    }
  });
  // The bar tracks the available width without resizing when draw changes the canvas height.
  ro.observe(bar);
  const stopTheme = ui.onThemeChange(() => draw());
  const onMove = (e: PointerEvent) => {
    if (!inverse) return;
    const r = canvas.getBoundingClientRect();
    const [y, z] = inverse(e.clientX - r.left, e.clientY - r.top);
    const fmt = (v) => ui.formatNumber(v, { digits: Math.min(p.digits ?? 4, 4) });
    readout.textContent = `y ${fmt(y)} · z ${fmt(z)}`;
  };
  const onLeave = () => (readout.textContent = hint());
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerleave", onLeave);

  function hint() {
    const n = p.section?.fibers?.length ?? 0;
    const prof = p.profile as Profile | null;
    const bits = [];
    if (prof) bits.push("Outline");
    if (n) bits.push(ui.formatInt(n) + " fibres");
    return bits.join(" · ") || "";
  }

  function materials() {
    const order = [];
    const by = new Map();
    const add = (key) => {
      if (!by.has(key)) {
        by.set(key, { key, count: 0, area: 0 });
        order.push(key);
      }
      return by.get(key);
    };
    for (const f of p.section?.fibers ?? []) {
      const m = add(String(f.material));
      m.count++;
      m.area += f.area;
    }
    for (const m of (p.profile as Profile | null)?.materials ?? []) if (m != null) add(m);
    order.forEach((k, i) => {
      by.get(k).color = ui.cssVar(PALETTE[i % PALETTE.length], el);
    });
    return { order, by };
  }

  function draw() {
    const fibres = p.section?.fibers ?? [];
    const prof = (p.profile as Profile | null) ?? null;
    const fmt = (v) => ui.formatNumber(v, { digits: p.digits ?? 4 });
    const unit = p.lengthUnit ? " " + p.lengthUnit : "";
    const mats = materials();
    enlarge.hidden = !fibres.length && !prof;
    if (!canvas.matches(":hover")) readout.textContent = hint();
    // Legend.
    ui.clear(
      legend,
      mats.order.map((k) => {
        const m = mats.by.get(k);
        return ui.h(
          "div",
          { class: "insp-fibre-key" },
          ui.h("span", { class: "insp-fibre-swatch", style: { background: m.color } }),
          ui.h("span", { class: "insp-fibre-name" }, p.materialName?.(k) ?? "Material " + k),
          m.count
            ? ui.h("span", { class: "insp-fibre-meta" }, `${ui.formatInt(m.count)} · A ${fmt(m.area)}`)
            : ui.h("span", { class: "insp-fibre-meta" }, "outline"),
        );
      }),
    );
    if (!width || (!fibres.length && !prof)) {
      inverse = null;
      return;
    }
    let zmin = Infinity,
      zmax = -Infinity,
      ymin = Infinity,
      ymax = -Infinity;
    const grow = (y, z, r = 0) => {
      zmin = Math.min(zmin, z - r);
      zmax = Math.max(zmax, z + r);
      ymin = Math.min(ymin, y - r);
      ymax = Math.max(ymax, y + r);
    };
    // Without an outline each patch fibre is drawn as a square of its own area.
    const half = (f) => Math.sqrt(Math.max(f.area, 0)) / 2;
    if (prof) for (const loop of prof.loops) for (const [y, z] of loop) grow(y, z);
    const round = barMask(fibres);
    fibres.forEach((f, i) => {
      if (!Number.isFinite(f.y) || !Number.isFinite(f.z)) return;
      if (!prof) grow(f.y, f.z, round[i] ? Math.sqrt(Math.max(f.area, 0) / Math.PI) : half(f));
    });
    if (!Number.isFinite(zmin) || !Number.isFinite(ymin)) {
      inverse = null;
      return;
    }
    const zspan = zmax - zmin || 1,
      yspan = ymax - ymin || 1;
    const pad = { l: 38, r: 16, t: 14, b: 34 };
    const W = width;
    const cap = large
      ? Math.max(360, Math.min(720, Math.round(window.innerHeight * 0.7)))
      : (p.maxHeight ?? 240);
    const H = Math.round(Math.min(cap, Math.max(140, ((W - pad.l - pad.r) * yspan) / zspan + pad.t + pad.b)));
    const scale = Math.min((W - pad.l - pad.r) / zspan, (H - pad.t - pad.b) / yspan);
    const ox = pad.l + (W - pad.l - pad.r - zspan * scale) / 2,
      oy = pad.t + (H - pad.t - pad.b - yspan * scale) / 2;
    const X = (z) => ox + (z - zmin) * scale,
      Y = (y) => oy + (ymax - y) * scale;
    inverse = (px, py) => [ymax - (py - oy) / scale, zmin + (px - ox) / scale];
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = W + "px";
    canvas.style.height = H + "px";
    const c = canvas.getContext("2d");
    if (!c) return;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const muted = ui.cssVar("--muted", el),
      line = ui.cssVar("--line-strong", el),
      text = ui.cssVar("--fg-2", el),
      ink = ui.cssVar("--fg", el) || text;
    const font = ui.cssVar("--font", el) || "sans-serif";
    const neutral = ui.cssVar("--fg-2", el) || muted;

    // Outline fills: each loop is a filled patch. Annuli arrive split into sectors.
    if (prof) {
      const groups = new Map<string, number[][][]>();
      prof.loops.forEach((loop, i) => {
        const k = prof.materials?.[i] ?? "";
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(loop);
      });
      const path = (loops) => {
        c.beginPath();
        for (const loop of loops) {
          loop.forEach(([y, z], j) => (j ? c.lineTo(X(z), Y(y)) : c.moveTo(X(z), Y(y))));
          c.closePath();
        }
      };
      c.globalAlpha = fibres.length ? 0.22 : 0.5;
      for (const [k, loops] of groups) {
        c.fillStyle = (k && mats.by.get(k)?.color) || neutral;
        for (const loop of loops) {
          path([loop]);
          c.fill();
        }
      }
      c.globalAlpha = 1;
    }

    // Local axes through the section origin, when it is in view; else the centroid axes only.
    const { yc, zc } = fibres.length ? fibreStats(fibres) : { yc: (ymin + ymax) / 2, zc: (zmin + zmax) / 2 };
    c.strokeStyle = line;
    c.lineWidth = 1;
    c.setLineDash([3, 3]);
    c.beginPath();
    c.moveTo(Math.round(X(zmin) - 6) + 0.5, Math.round(Y(yc)) + 0.5);
    c.lineTo(Math.round(X(zmax) + 6) + 0.5, Math.round(Y(yc)) + 0.5);
    c.moveTo(Math.round(X(zc)) + 0.5, Math.round(Y(ymax) - 6) + 0.5);
    c.lineTo(Math.round(X(zc)) + 0.5, Math.round(Y(ymin) + 6) + 0.5);
    c.stroke();
    c.setLineDash([]);
    if (fibres.length) {
      c.strokeStyle = ink;
      c.beginPath();
      c.arc(X(zc), Y(yc), 3.5, 0, Math.PI * 2);
      c.moveTo(X(zc) - 5, Y(yc));
      c.lineTo(X(zc) + 5, Y(yc));
      c.moveTo(X(zc), Y(yc) - 5);
      c.lineTo(X(zc), Y(yc) + 5);
      c.stroke();
    }

    // Fibres: isolated fibres (reinforcing bars) as circles of their own area. Patch fibres as
    // squares of their own area, or, over a known outline, as dots at their integration points.
    fibres.forEach((f, i) => {
      if (!Number.isFinite(f.y) || !Number.isFinite(f.z)) return;
      c.fillStyle = mats.by.get(String(f.material)).color;
      const cell = 2 * half(f) * scale;
      if (round[i]) {
        const r = Math.max(1.5, Math.sqrt(Math.max(f.area, 0) / Math.PI) * scale);
        c.beginPath();
        c.arc(X(f.z), Y(f.y), r, 0, Math.PI * 2);
        c.fill();
        return;
      }
      if (prof) {
        const r = Math.max(1, Math.min(cell * 0.3, 3.5));
        c.beginPath();
        c.arc(X(f.z), Y(f.y), r, 0, Math.PI * 2);
        c.fill();
        return;
      }
      const side = Math.max(2, cell - (cell > 6 ? 1 : 0));
      c.fillRect(X(f.z) - side / 2, Y(f.y) - side / 2, side, side);
    });

    // Outline strokes last, so the true edge always reads over fibres.
    if (prof) {
      c.strokeStyle = ink;
      c.lineWidth = 1.25;
      c.lineJoin = "round";
      c.beginPath();
      for (const loop of prof.loops) {
        loop.forEach(([y, z], j) => (j ? c.lineTo(X(z), Y(y)) : c.moveTo(X(z), Y(y))));
        c.closePath();
      }
      c.stroke();
    }

    // Local axis triad, bottom left: y up, z right, as the section is drawn.
    c.font = `11px ${font}`;
    c.strokeStyle = text;
    c.fillStyle = text;
    c.lineWidth = 1.25;
    const tx = 10.5,
      ty = H - 10.5,
      len = 18;
    const arrow = (x1, y1, x2, y2) => {
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
      const a = Math.atan2(y2 - y1, x2 - x1);
      c.beginPath();
      c.moveTo(x2, y2);
      c.lineTo(x2 - 5 * Math.cos(a - 0.45), y2 - 5 * Math.sin(a - 0.45));
      c.lineTo(x2 - 5 * Math.cos(a + 0.45), y2 - 5 * Math.sin(a + 0.45));
      c.closePath();
      c.fill();
    };
    arrow(tx, ty, tx, ty - len);
    arrow(tx, ty, tx + len, ty);
    c.textAlign = "center";
    c.textBaseline = "bottom";
    c.fillText("y", tx, ty - len - 2);
    c.textAlign = "left";
    c.textBaseline = "middle";
    c.fillText("z", tx + len + 3, ty);

    // Dimension lines: overall width (z) below, depth (y) on the left.
    c.strokeStyle = muted;
    c.lineWidth = 1;
    const by = Math.round(H - pad.b + 12) + 0.5,
      lx = Math.round(pad.l - 12) + 0.5;
    c.beginPath();
    c.moveTo(X(zmin), by);
    c.lineTo(X(zmax), by);
    c.moveTo(X(zmin), by - 3);
    c.lineTo(X(zmin), by + 3);
    c.moveTo(X(zmax), by - 3);
    c.lineTo(X(zmax), by + 3);
    c.moveTo(lx, Y(ymax));
    c.lineTo(lx, Y(ymin));
    c.moveTo(lx - 3, Y(ymax));
    c.lineTo(lx + 3, Y(ymax));
    c.moveTo(lx - 3, Y(ymin));
    c.lineTo(lx + 3, Y(ymin));
    c.stroke();
    c.textAlign = "center";
    c.textBaseline = "top";
    c.fillText(`${fmt(zspan)}${unit}`, (X(zmin) + X(zmax)) / 2, by + 4);
    c.save();
    c.translate(lx - 4, (Y(ymax) + Y(ymin)) / 2);
    c.rotate(-Math.PI / 2);
    c.textBaseline = "bottom";
    c.fillText(`${fmt(yspan)}${unit}`, 0, 0);
    c.restore();
    canvas.setAttribute(
      "aria-label",
      `${prof ? "Section outline" : "Fibre section"}` +
        `${fibres.length ? `, ${fibres.length} fibres` : ""}, ${fmt(zspan)} wide (z) by ${fmt(yspan)} deep (y)${unit}`,
    );
  }

  draw();
  return {
    el,
    update(patch) {
      Object.assign(p, patch);
      draw();
    },
    destroy() {
      ro.disconnect();
      stopTheme();
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerleave", onLeave);
      el.remove();
    },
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
  const n = fibres.length,
    out = new Uint8Array(n);
  if (n <= 4000) {
    for (let i = 0; i < n; i++) {
      const f = fibres[i],
        w = Math.sqrt(Math.max(f.area, 0));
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
