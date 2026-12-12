import { nodeIndex } from "../../state/derived.js";
import * as ui from "../../ui/index.js";
import {
  diagramHead,
  onWidth,
  px,
  quantityPicker,
  signedRamp,
  stampText,
  svg,
  switcher,
} from "./diagram-common.js";
import type { LiveRow } from "./diagram-member.js";

type Vec = number[];
const A = 1 / Math.sqrt(3);
const GRID = 24;
// Bilinear corner order shared by FourNodeQuad and ShellMITC4: (−,−), (+,−), (+,+), (−,+).
const CORNERS = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
];
const shape = (r: number, s: number) => CORNERS.map(([a, b]) => ((1 + a * r) * (1 + b * s)) / 4);
const sub = (a: Vec, b: Vec) => a.map((v, i) => v - b[i]);
const dot = (a: Vec, b: Vec) => a.reduce((t, v, i) => t + v * b[i], 0);
const cross = (a: Vec, b: Vec) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: Vec) => {
  const n = Math.hypot(...a) || 1;
  return a.map((v) => v / n);
};

/** In-plane basis. Shells use the ShellMITC4 mid-side basis that its resultants are reported in. */
function basis(points: Vec[], local: boolean) {
  if (!local || points.length !== 4) {
    const normal =
      points.length >= 3 ? unit(cross(sub(points[1], points[0]), sub(points[2], points[0]))) : [0, 0, 1];
    // Planar global models read in global x–y.
    if (Math.abs(normal[2]) > 0.999) return { e1: [1, 0, 0], e2: [0, 1, 0], names: ["x", "y"], global: true };
    const e1 = unit(sub(points[1], points[0]));
    return { e1, e2: cross(normal, e1), names: ["1", "2"], global: false };
  }
  const [x1, x2, x3, x4] = points;
  const v1 = x2.map((_, i) => 0.5 * (x2[i] + x3[i] - x1[i] - x4[i]));
  const v2 = x2.map((_, i) => 0.5 * (x3[i] + x4[i] - x1[i] - x2[i]));
  const e1 = unit(v1);
  const e2 = unit(
    sub(
      v2,
      e1.map((v) => v * dot(v2, e1)),
    ),
  );
  return { e1, e2, names: ["1", "2"], global: false };
}

/** Signed heat map over the element face, projected into its own plane, with integration points marked. */
export function faceDiagram({ app, g, element, rows, field, envelope, held, picked }) {
  const quad = field === "quadStress";
  const names = [...new Set<string>(rows.map((r: LiveRow) => r.component.split(":")[1]))];
  const pointIds = [...new Set<string>(rows.map((r: LiveRow) => r.component.split(":")[0]))];
  const picker = quantityPicker(quad ? "Stress component" : "Shell resultant", names, picked.get(field));
  const exact = element.nodes.length === 4 && pointIds.length === 4;
  const fill = switcher(
    "Face shading",
    [
      {
        value: "smooth",
        label: "Smooth",
        title: "Bilinear fit through the integration points (approximate)",
      },
      { value: "cells", label: "Cells", title: "Each quarter shows its nearest recorded integration point" },
    ],
    (picked.get(field + ":fill") as "smooth" | "cells") ?? "smooth",
    (v) => {
      picked.set(field + ":fill", v);
      paint();
    },
  );
  type Bound = "max" | "min" | "peak";
  const bound = envelope
    ? switcher<Bound>(
        "Envelope bound",
        [
          { value: "min", label: "Min" },
          { value: "max", label: "Max" },
          { value: "peak", label: "Peak", title: "Signed value with the larger magnitude" },
        ],
        (picked.get(field + ":bound") as Bound) ?? "peak",
        (v) => {
          picked.set(field + ":bound", v);
          paint();
        },
      )
    : null;
  const stamp = ui.h(
    "small",
    null,
    envelope ? "Envelope · min–max over retained samples" : "Waiting for sample",
  );
  const host = ui.h("div", { class: "insp-diag-plot is-face" });
  const legendBar = ui.h("span", { class: "insp-diag-ramp" });
  const legendLo = ui.h("span", { class: "insp-num" }),
    legendHi = ui.h("span", { class: "insp-num" }),
    legendUnit = ui.h("span", { class: "insp-diag-legend-unit" });
  const legend = ui.h(
    "div",
    { class: "insp-diag-legend" },
    legendLo,
    ui.h("span", { class: "insp-diag-ramp-wrap" }, legendBar, ui.h("i", { class: "insp-diag-ramp-zero" })),
    legendHi,
    legendUnit,
  );
  const key = ui.h("div", { class: "insp-diag-key" });
  const readout = ui.h("div", { class: "insp-diag-readout", "aria-live": "polite" });
  const root = ui.h(
    "div",
    { class: "insp-comparison insp-diag is-face" },
    diagramHead(quad ? "Stress field" : "Resultant field", picker),
    exact || bound
      ? ui.h("div", { class: "insp-shading-options" }, exact ? fill.el : null, bound?.el ?? null)
      : null,
    host,
    legend,
    readout,
    key,
    stamp,
  );

  // Projected geometry in the element plane.
  const indices = nodeIndex(g);
  const xyz = element.nodes.map((tag: number) => {
    const i = 3 * indices.get(tag);
    return [g.coords[i], g.coords[i + 1], g.coords[i + 2]];
  });
  const centroid = [0, 1, 2].map((i) => xyz.reduce((t, p) => t + p[i], 0) / xyz.length);
  const frame = basis(xyz, !quad);
  const plane = xyz.map((p) => {
    const d = sub(p, centroid);
    return [dot(d, frame.e1), dot(d, frame.e2)];
  });
  const at = (r: number, s: number) => {
    const n = shape(r, s);
    return [0, 1].map((i) => n.reduce((t, w, k) => t + w * plane[k][i], 0));
  };
  // Integration point positions: exact 2×2 Gauss for four-node faces, otherwise approximate.
  const gauss: Vec[] = exact
    ? CORNERS.map(([a, b]) => at(a * A, b * A))
    : pointIds.map((_, k) => {
        const node = plane[k % plane.length];
        const c = plane.reduce((t, p) => [t[0] + p[0] / plane.length, t[1] + p[1] / plane.length], [0, 0]);
        return pointIds.length === 1 ? c : [c[0] + 0.5 * (node[0] - c[0]), c[1] + 0.5 * (node[1] - c[1])];
      });

  let values: number[] = pointIds.map(() => NaN),
    frames: (number | undefined)[] = pointIds.map(() => undefined),
    width = 0,
    hasData = false,
    dead = false,
    ramp: (t: number) => string = () => "transparent";
  let toScreen = (p: Vec) => p;
  let cells: { el: SVGElement; value: () => number; label: () => string }[] = [];
  let dots: { el: SVGElement; text: SVGElement; k: number }[] = [];

  const units = () => app.getState().view.units;
  const rowFor = (k: number) =>
    rows.find((r: LiveRow) => r.component === pointIds[k] + ":" + picker.value) as LiveRow | undefined;
  const fmt = (v: number) => rowFor(0)?.format(v) ?? ui.formatNumber(v);
  const bare = (v: number) => ui.formatNumber(v, { digits: Math.min(3, app.getState().view.digits) });
  const unitText = () => {
    const c = picker.value,
      u = units();
    return ui.formatUnit(quad ? "stress" : /^M/i.test(c) ? "force" : "forcePerLength", u);
  };
  const fitAt = (r: number, s: number) => {
    const n = shape(r / A, s / A);
    return n.reduce((t, w, k) => t + w * values[k], 0);
  };

  function build() {
    width = host.clientWidth || width || 260;
    const xs = plane.map((p) => p[0]),
      ys = plane.map((p) => p[1]);
    const bw = Math.max(...xs) - Math.min(...xs) || 1,
      bh = Math.max(...ys) - Math.min(...ys) || 1;
    const margin = 36;
    const H = Math.round(Math.max(130, Math.min(220, ((width - 2 * margin) * bh) / bw + 2 * margin)));
    const scale = Math.min((width - 2 * margin) / bw, (H - 2 * margin) / bh);
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2,
      cy = (Math.max(...ys) + Math.min(...ys)) / 2;
    toScreen = (p) => [width / 2 + (p[0] - cx) * scale, H / 2 - (p[1] - cy) * scale];
    const poly = (pts: Vec[]) => pts.map((p) => toScreen(p).map(px).join(",")).join(" ");

    const shading = svg("g", { class: "insp-face-shading" });
    cells = [];
    if (exact) {
      if (fill.get() === "smooth") {
        const N = GRID;
        for (let i = 0; i < N; i++)
          for (let j = 0; j < N; j++) {
            const r0 = -1 + (2 * i) / N,
              r1 = -1 + (2 * (i + 1)) / N,
              s0 = -1 + (2 * j) / N,
              s1 = -1 + (2 * (j + 1)) / N;
            const el = svg("polygon", {
              points: poly([at(r0, s0), at(r1, s0), at(r1, s1), at(r0, s1)]),
              class: "insp-face-cell is-fit",
            });
            const rc = (r0 + r1) / 2,
              sc = (s0 + s1) / 2;
            cells.push({
              el,
              value: () => fitAt(rc, sc),
              label: () => "≈ " + fmt(fitAt(rc, sc)) + " · bilinear fit, not recorded here",
            });
            shading.append(el);
          }
      } else {
        CORNERS.forEach(([a, b], k) => {
          const el = svg("polygon", {
            points: poly([at(a, b), at(0, b), at(0, 0), at(a, 0)]),
            class: "insp-face-cell is-quarter",
          });
          cells.push({
            el,
            value: () => values[k],
            label: () => "P" + pointIds[k] + " region · " + fmt(values[k]) + " · recorded at P" + pointIds[k],
          });
          shading.append(el);
        });
      }
    }
    const outline = svg("polygon", {
      points: poly(plane),
      class: "insp-face-outline" + (exact ? "" : " is-plain"),
    });

    // Nodes with tags placed outward from the centre.
    const nodesG = svg("g", { class: "insp-face-nodes" });
    const mid = toScreen([cx, cy]);
    plane.forEach((p, k) => {
      const [x, y] = toScreen(p);
      const d = unit([x - mid[0], y - mid[1], 0]);
      nodesG.append(
        svg("circle", { cx: px(x), cy: px(y), r: 3.2, class: "insp-diag-node" }),
        svg(
          "text",
          {
            x: px(x),
            y: px(y + (d[1] > 0 ? 15 : -9)),
            "text-anchor": d[0] > 0.3 ? "end" : d[0] < -0.3 ? "start" : "middle",
            class: "insp-face-node-label",
          },
          (k === 0 ? "1·" : "") + "N" + element.nodes[k],
        ),
      );
    });

    // Integration points: actual recorded samples.
    const pointsG = svg("g", { class: "insp-face-points" });
    dots = gauss.map((p, k) => {
      const [x, y] = toScreen(p);
      const el = svg("circle", {
        cx: px(x),
        cy: px(y),
        r: 5,
        tabindex: 0,
        class: "insp-face-point" + (exact ? "" : " is-approx"),
      });
      const text = svg("text", {
        x: px(x),
        y: px(y - 9),
        "text-anchor": "middle",
        class: "insp-face-point-value",
      });
      const describe = () =>
        `P${pointIds[k]} · ${picker.value} ${fmt(values[k])} · recorded integration point` +
        (exact ? "" : " (position approximate)") +
        (frames[k] != null ? " · click to seek" : "");
      el.addEventListener("pointerenter", () => (readout.textContent = describe()));
      el.addEventListener("focus", () => (readout.textContent = describe()));
      const seek = () => frames[k] != null && app.seekFrame(frames[k]);
      el.addEventListener("click", seek);
      el.addEventListener("keydown", (e: KeyboardEvent) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          seek();
        }
      });
      pointsG.append(el, text);
      return { el, text, k };
    });

    // Orientation triad, bottom left.
    const ox = 10,
      oy = H - 9;
    const triad = svg(
      "g",
      { class: "insp-face-triad" },
      svg("line", { x1: ox, y1: oy, x2: ox + 20, y2: oy, class: "is-a" }),
      svg("line", { x1: ox, y1: oy, x2: ox, y2: oy - 20, class: "is-b" }),
      svg("polygon", { points: `${ox + 23},${oy} ${ox + 18},${oy - 3} ${ox + 18},${oy + 3}`, class: "is-a" }),
      svg("polygon", { points: `${ox},${oy - 23} ${ox - 3},${oy - 18} ${ox + 3},${oy - 18}`, class: "is-b" }),
      svg("text", { x: ox + 26, y: oy + 3, class: "is-a" }, frame.names[0]),
      svg("text", { x: ox - 3, y: oy - 26, class: "is-b" }, frame.names[1]),
    );

    const plot = svg(
      "svg",
      {
        class: "insp-diag-svg",
        width,
        height: H,
        viewBox: `0 0 ${width} ${H}`,
        role: "img",
        "aria-label": `${picker.value} over element ${element.id}`,
      },
      shading,
      outline,
      nodesG,
      triad,
      pointsG,
    );
    shading.addEventListener("pointermove", (e) => {
      const hit = cells.find((c) => c.el === e.target);
      if (hit && hasData) readout.textContent = hit.label();
    });
    plot.addEventListener("pointerleave", () => (readout.textContent = summary()));
    host.replaceChildren(plot);
    key.replaceChildren(
      ui.h(
        "span",
        null,
        ui.h("i", { class: "insp-diag-key-dot" }),
        exact ? "Integration point (recorded)" : "Point, position approximate",
      ),
      exact
        ? ui.h(
            "span",
            null,
            ui.h("i", { class: "insp-diag-key-fill" + (fill.get() === "smooth" ? " is-fit" : "") }),
            fill.get() === "smooth" ? "Between points: bilinear fit (approx.)" : "Quarter = nearest point",
          )
        : null,
      ui.h(
        "span",
        { title: frame.global ? "Global axes" : "ShellMITC4 local basis from mid-side vectors" },
        frame.global ? "Global x–y" : "Local 1–2 · viewed from +3",
      ),
    );
    paint();
  }

  function summary() {
    if (!hasData) return "";
    let lo = values.findIndex(Number.isFinite),
      hi = lo;
    values.forEach((v, k) => {
      if (Number.isFinite(v) && v < values[lo]) lo = k;
      if (Number.isFinite(v) && v > values[hi]) hi = k;
    });
    return `${picker.value} max ${fmt(values[hi])} at P${pointIds[hi]} · min ${fmt(values[lo])} at P${pointIds[lo]}`;
  }

  /** Values for the chosen quantity from the live sample or the envelope bound. */
  function select(data?: Map<LiveRow, number> | null) {
    const result = pointIds.map((_, k) => {
      const r = rowFor(k);
      if (!r) return { v: NaN, f: undefined };
      if (envelope) {
        const lo = envelope.min[r.offset] * r.sign,
          hi = envelope.max[r.offset] * r.sign;
        const which = bound.get() === "peak" ? (Math.abs(lo) > Math.abs(hi) ? "min" : "max") : bound.get();
        return {
          v: which === "min" ? lo : hi,
          f: (which === "min" ? envelope.minFrames : envelope.maxFrames)?.[r.offset],
        };
      }
      const raw = data?.get(r);
      return { v: raw != null ? r.sign * raw : NaN, f: undefined };
    });
    values = result.map((x) => x.v);
    frames = result.map((x) => x.f);
    hasData = values.some(Number.isFinite);
  }

  let shownAt = -1;
  let lastData: Map<LiveRow, number> | null = null;
  function paint() {
    if (dead) return;
    if (!host.firstChild || (exact && cells.length !== (fill.get() === "smooth" ? GRID * GRID : 4)))
      return build();
    select(envelope ? null : lastData);
    ramp = signedRamp(root);
    let max = Math.max(0, ...values.filter(Number.isFinite).map(Math.abs));
    if (!envelope) {
      const k = "face:" + element.id + ":" + picker.value;
      max = Math.max(max, held.get(k)?.[1] ?? 0);
      held.set(k, [-max, max]);
    }
    const scale = max || 1;
    for (const c of cells) {
      const value = c.value();
      c.el.setAttribute("fill", Number.isFinite(value) ? ramp(value / scale) : "transparent");
    }
    for (const d of dots) {
      const v = values[d.k];
      d.el.setAttribute("fill", Number.isFinite(v) ? ramp(v / scale) : "transparent");
      d.el.setAttribute(
        "aria-label",
        `P${pointIds[d.k]} ${picker.value} ${Number.isFinite(v) ? fmt(v) : "unavailable"}`,
      );
      d.text.textContent = Number.isFinite(v) ? bare(v) : "–";
      d.el.classList.toggle("is-seek", frames[d.k] != null);
    }
    const stops = [-1, -0.5, 0, 0.5, 1].map((t, i) => `${ramp(t)} ${i * 25}%`).join(", ");
    legendBar.style.background = `linear-gradient(90deg, ${stops})`;
    legendLo.textContent = hasData ? bare(-max) : "–";
    legendHi.textContent = hasData ? bare(max) : "–";
    legendUnit.textContent = unitText();
    legend.title = envelope
      ? "Symmetric scale over the chosen bound"
      : "Symmetric scale, held while stepping";
    readout.textContent = summary();
  }

  picker.onchange = () => {
    picked.set(field, picker.value);
    host.querySelector("svg")?.setAttribute("aria-label", picker.value + " over element " + element.id);
    paint();
  };
  const stopWidth = onWidth(host, (w) => {
    if (w !== width) build();
  });
  if (envelope) queueMicrotask(() => !dead && build());

  return {
    el: root,
    update(data: ArrayLike<number> | null, at: number) {
      if (envelope || dead) return;
      if (!data) {
        if (lastData) {
          root.classList.add("is-held");
          stamp.textContent = stampText(app, shownAt, "Sample held") + " · no sample at this step";
        } else stamp.textContent = "No sample at this step";
        return;
      }
      // Keep only this element's values so a recycled cache buffer never repaints a stale frame.
      shownAt = at;
      lastData = new Map(rows.map((r: LiveRow) => [r, data[r.offset]]));
      root.classList.remove("is-held");
      stamp.textContent = stampText(app, at);
      paint();
    },
    destroy() {
      dead = true;
      stopWidth();
    },
  };
}
