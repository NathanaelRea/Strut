export interface ChartSeries {
  id?: string | number;
  name?: string;
  x: ArrayLike<number>;
  y: ArrayLike<number> & { indexOf(value: number): number };
  color?: string;
  visible?: boolean;
  dash?: number[];
  min?: ArrayLike<number>;
  max?: ArrayLike<number>;
}
interface ChartMarker {
  x: number;
  y: number;
  color?: string;
  dir?: string;
  label?: string;
}
interface ChartView {
  x0: number;
  x1: number;
  y0?: number;
  y1?: number;
}
interface ChartMargins {
  l: number;
  r: number;
  t: number;
  b: number;
  natural?: number;
}

export interface ChartProps {
  series?: ChartSeries[];
  digits?: number;
  legend?: boolean;
  yIncludeZero?: boolean;
  cursor?: number;
  markers?: ChartMarker[];
  xTickLabels?: boolean;
  minLeft?: number;
  mode?: string;
  xDomain?: readonly number[];
  baseline?: number;
  equalAxes?: boolean;
  xLabel?: string;
  yLabel?: string;
  xUnit?: string;
  yUnit?: string;
  label?: string;
  /**
   * Steady axes for growing data (live runs, scrubbing): while this key stays the same and the
   * user has not zoomed, the automatic y range snaps outward to nice ticks and only grows, and
   * the natural left margin only widens. A new key (or resetView) starts afresh.
   */
  holdKey?: string | number | null;
  onLayout?: (m: ChartMargins) => void;
  onVisibility?: (id: ChartSeries["id"], visible: boolean) => void;
  onCursor?: (x: number, phase: "drag" | "end" | "key") => void;
  onView?: (view: ChartView) => void;
  onHover?: (x: number) => void;
}

// Time-history chart on canvas. Series, grid and axes go to a base layer that redraws only
// when data, view, size or theme change; the cursor, hover line and markers go to an overlay
// layer, so moving the cursor at display rate costs one small clear-and-draw.
//
// Interaction: drag moves the cursor (reported via onCursor), Shift+drag zooms to a box,
// right- or middle-drag (or Alt+drag) pans, wheel zooms time at the pointer, Shift+wheel
// zooms the value axis, double-click resets. Keys when focused: Left/Right step the cursor
// one sample, + and - zoom, 0 resets.

import { h, cx, clear, clamp, disposer, onThemeChange } from "./dom.js";
import { niceTicks, tickFormatter, formatNumber, fixedFormatter } from "./format.js";
import { download } from "./text.js";

const SERIES_VARS = 8;

/**
 * createChart({ series: [{ id, name, x: ArrayLike<number>, y: ArrayLike<number>, color?, visible?, dash?: number[] }],
 *               xLabel, yLabel, xUnit, yUnit, cursor: number | null, digits = 4, legend = true,
 *               yIncludeZero = true, xDomain: [x0, x1] | null, label,
 *               markers: [{ x, y, color?, dir?: "up"|"down", label? }],   // peak marks and their values
 *               xTickLabels = true,    // false: no x tick labels and no space for them (stacked charts)
 *               minLeft = 0,           // left margin at least this wide, to line up stacked charts
 *               onCursor(x, phase: "drag"|"end"|"key"), onHover(x | null), onVisibility(id, visible), onView(view),
 *               onLayout({ l, r, t, b, natural }) })  // margins after a redraw; natural is the left margin unpadded
 *   -> { el, setSeries(series), setCursor(x), setView({ x0, x1, y0?, y1? }), resetView(), view(), margins(),
 *        toPNG({ scale }) -> Promise<Blob>, exportPNG(filename), redraw(), update, destroy }
 * Stacked charts: give every chart but the last xTickLabels: false, and set minLeft on all of
 * them to the widest natural left margin reported through onLayout.
 * x must be ascending per series. Series colours default to --plot-1..8 by position; pass color
 * to pin a colour to an entity so filtering never repaints the survivors.
 */
export function createChart(props: ChartProps = {}) {
  const p = {
    series: [],
    digits: 4,
    legend: true,
    yIncludeZero: true,
    cursor: null,
    markers: [],
    xTickLabels: true,
    minLeft: 0,
    ...props,
  };
  const base = h("canvas", { class: "ui-chart-base" });
  const over = h("canvas", { class: "ui-chart-over" });
  const plot = h("div", { class: "ui-chart-plot", tabindex: "0", role: "img" }, base, over);
  const legend = h("div", { class: "ui-chart-legend" });
  const el = h("div", { class: "ui-chart" }, legend, plot);
  const bctx = base.getContext("2d");
  const octx = over.getContext("2d");
  const d = disposer();

  let W = 0;
  let H = 0;
  let dpr = 1;
  let theme = null;
  let view = null; // { x0, x1, y0, y1 }
  let userX = false;
  let userY = false;
  let hoverX = null;
  let box = null; // zoom box in px { ax, ay, bx, by }
  let m: ChartMargins = { l: 48, r: 12, t: 8, b: 22 };
  let legendItems = [];
  let baseQueued = false;
  let overQueued = false;
  let valueFmt = (v) => formatNumber(v, { digits: p.digits });
  let held = null; // { key, y0, y1, natural }

  /* ------------------------------------------------ theme and data */

  function readTheme() {
    if (!el.isConnected && theme) return;
    const cs = getComputedStyle(el);
    const v = (n, fb) => cs.getPropertyValue(n).trim() || fb;
    theme = {
      bg: v("--plot-bg", "#fff"),
      grid: v("--plot-grid", "#eee"),
      gridStrong: v("--plot-grid-strong", "#ddd"),
      axis: v("--plot-axis", "#999"),
      text: v("--plot-text", "#666"),
      cursor: v("--plot-cursor", "#000"),
      hover: v("--plot-hover", "#888"),
      zoom: v("--plot-zoom", "rgba(0,0,255,.1)"),
      font: v("--font", "system-ui, sans-serif"),
      slots: Array.from({ length: SERIES_VARS }, (_, i) => v(`--plot-${i + 1}`, "#888")),
      stale: !el.isConnected,
    };
  }
  const colorOf = (s, i) => s.color ?? theme.slots[i % SERIES_VARS];
  const visible = () => p.series.filter((s) => s.visible !== false);

  const loop = () => p.mode === "xy";
  const profile = () => p.mode === "profile";
  function dataExtent() {
    let x0 = Infinity;
    let x1 = -Infinity;
    for (const s of p.series) {
      if (!s.x.length) continue;
      if (loop() || profile()) {
        for (const values of [s.x, s.min, s.max])
          for (let i = 0; i < (values?.length ?? 0); i++) {
            const v = values[i];
            if (Number.isFinite(v)) {
              x0 = Math.min(x0, v);
              x1 = Math.max(x1, v);
            }
          }
        continue;
      }
      x0 = Math.min(x0, s.x[0]);
      x1 = Math.max(x1, s.x[s.x.length - 1]);
    }
    if (p.xDomain) [x0, x1] = p.xDomain;
    else if (profile()) {
      x0 = Math.min(x0, 0);
      x1 = Math.max(x1, 0);
    }
    if (!(x1 > x0)) {
      x0 = Number.isFinite(x0) ? x0 : 0;
      return [x0, x0 + 1, 1];
    }
    return [x0, x1];
  }

  function yExtent(x0, x1) {
    let y0 = Infinity;
    let y1 = -Infinity;
    for (const s of visible()) {
      const n = s.x.length;
      if (!n) continue;
      const a = loop() || profile() ? 0 : Math.max(0, lowerBound(s.x, x0) - 1);
      const b = loop() || profile() ? n - 1 : Math.min(n - 1, lowerBound(s.x, x1));
      for (let i = a; i <= b; i++) {
        const y = s.y[i];
        if (p.mode === "diagram") {
          if (Number.isFinite(s.min?.[i])) y0 = Math.min(y0, s.min[i]);
          if (Number.isFinite(s.max?.[i])) y1 = Math.max(y1, s.max[i]);
          y0 = Math.min(y0, p.baseline ?? 0);
          y1 = Math.max(y1, p.baseline ?? 0);
        }
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
    if (!Number.isFinite(y0)) return [0, 1, 1];
    if (p.yIncludeZero) {
      y0 = Math.min(y0, 0);
      y1 = Math.max(y1, 0);
    }
    if (y1 === y0) {
      const d0 = Math.abs(y0) || 1;
      return [y0 - d0 * 0.5, y1 + d0 * 0.5, y0 === 0 ? 1 : 0];
    }
    const pad = (y1 - y0) * 0.06;
    return [y0 - pad, y1 + pad];
  }

  // Profiles put the value on x; hold that axis the same way.
  // Empty and all-zero frames need display bounds, but those artificial bounds
  // must never set the minimum scale for future displacement or drift samples.
  function holdX([x0, x1, placeholder]: number[]) {
    if (placeholder) return held?.key === p.holdKey && held?.x0 != null ? [held.x0, held.x1] : [x0, x1];
    if (p.holdKey == null || userX) {
      held = null;
      return [x0, x1];
    }
    const { step } = niceTicks(x0, x1, 4);
    if (step > 0 && Number.isFinite(step)) {
      x0 = Math.floor(x0 / step - 1e-9) * step;
      x1 = Math.ceil(x1 / step + 1e-9) * step;
    }
    if (held?.key === p.holdKey && held.x0 != null) {
      x0 = Math.min(x0, held.x0);
      x1 = Math.max(x1, held.x1);
    } else if (held?.key !== p.holdKey) held = { key: p.holdKey, natural: 0 };
    held.x0 = x0;
    held.x1 = x1;
    return [x0, x1];
  }
  function holdY([y0, y1, placeholder]: number[]) {
    if (profile()) return [y0, y1];
    if (p.holdKey == null || userX) {
      held = null;
      return [y0, y1];
    }
    if (placeholder) return held?.key === p.holdKey && held?.y0 != null ? [held.y0, held.y1] : [y0, y1];
    // Snap outward to a tick step so small growth does not rescale the axis every update.
    const { step } = niceTicks(y0, y1, 4);
    if (step > 0 && Number.isFinite(step)) {
      y0 = Math.floor(y0 / step - 1e-9) * step;
      y1 = Math.ceil(y1 / step + 1e-9) * step;
    }
    if (held?.key === p.holdKey && held.y0 != null) {
      y0 = Math.min(y0, held.y0);
      y1 = Math.max(y1, held.y1);
    } else if (held?.key !== p.holdKey) held = { key: p.holdKey, natural: 0 };
    held.y0 = y0;
    held.y1 = y1;
    return [y0, y1];
  }

  function ensureView() {
    const bounds = dataExtent();
    if (!view || !userX) {
      const [x0, x1] = profile() || (loop() && p.holdKey != null) ? holdX(bounds) : bounds;
      view = { ...(view ?? {}), x0, x1 };
    }
    if (!userY) [view.y0, view.y1] = holdY(yExtent(view.x0, view.x1));
    if (loop() && p.equalAxes && !userX && !userY && W > m.l + m.r && H > m.t + m.b) {
      const ratio = (W - m.l - m.r) / (H - m.t - m.b);
      const dx = view.x1 - view.x0,
        dy = view.y1 - view.y0;
      const padX = Math.max(0, dy * ratio - dx) / 2,
        padY = Math.max(0, dx / ratio - dy) / 2;
      view.x0 -= padX;
      view.x1 += padX;
      view.y0 -= padY;
      view.y1 += padY;
    }
    const maxAbs = Math.max(Math.abs(view.y0), Math.abs(view.y1));
    valueFmt = fixedFormatter({ digits: p.digits, ref: maxAbs || 1 });
  }

  /* ------------------------------------------------ geometry */

  const px = (x) => m.l + ((x - view.x0) / (view.x1 - view.x0)) * (W - m.l - m.r);
  const py = (y) => m.t + (1 - (y - view.y0) / (view.y1 - view.y0)) * (H - m.t - m.b);
  const xAt = (cx0) => view.x0 + ((cx0 - m.l) / (W - m.l - m.r)) * (view.x1 - view.x0);
  const yAt = (cy0) => view.y0 + (1 - (cy0 - m.t) / (H - m.t - m.b)) * (view.y1 - view.y0);
  const crisp = (v) => (Math.round(v * dpr) + 0.5) / dpr;

  function resize() {
    const r = plot.getBoundingClientRect();
    dpr = window.devicePixelRatio || 1;
    W = Math.max(1, Math.floor(r.width));
    H = Math.max(1, Math.floor(r.height));
    for (const c of [base, over]) {
      c.width = Math.round(W * dpr);
      c.height = Math.round(H * dpr);
      c.style.width = `${W}px`;
      c.style.height = `${H}px`;
    }
    drawBase();
    drawOver();
  }

  /* ------------------------------------------------ base layer */

  function drawBase() {
    baseQueued = false;
    if (!theme || theme.stale) readTheme();
    if (!W || !H) return;
    ensureView();
    const ctx = bctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, W, H);
    ctx.font = `10px ${theme.font}`;
    ctx.textBaseline = "middle";

    // Short charts still get three or more labelled y ticks (one every ~26 px).
    const bottom = (p.xTickLabels ? 20 : 6) + (p.xLabel ? 14 : 0);
    const yT = niceTicks(view.y0, view.y1, Math.max(3, Math.floor((H - 8 - bottom) / 26)));
    const yf = tickFormatter(yT.step, Math.max(Math.abs(view.y0), Math.abs(view.y1)));
    const yLabels = yT.ticks.filter((t) => t >= view.y0 && t <= view.y1).map((t) => [t, yf(t)]);
    let lw = 0;
    for (const [, s] of yLabels) lw = Math.max(lw, ctx.measureText(s).width);
    let natural = Math.ceil(lw) + 14 + (p.yLabel ? 14 : 0);
    if (held && !userY) natural = held.natural = Math.max(held.natural, natural);
    const prev = m;
    m = { l: Math.max(natural, p.minLeft || 0), r: 12, t: 8, b: bottom };
    if (p.onLayout && (prev.l !== m.l || prev.b !== m.b || prev.natural !== natural))
      queueMicrotask(() => p.onLayout({ ...m, natural }));
    m.natural = natural;
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    if (pw < 10 || ph < 10) return;
    const xT = niceTicks(view.x0, view.x1, Math.max(2, Math.floor(pw / 80)));
    const xf = tickFormatter(xT.step, Math.max(Math.abs(view.x0), Math.abs(view.x1)));

    // Grid.
    ctx.lineWidth = 1 / dpr;
    ctx.strokeStyle = theme.grid;
    ctx.beginPath();
    for (const [t] of yLabels) {
      const y = crisp(py(t));
      ctx.moveTo(m.l, y);
      ctx.lineTo(W - m.r, y);
    }
    for (const t of xT.ticks) {
      if (t < view.x0 || t > view.x1) continue;
      const x = crisp(px(t));
      ctx.moveTo(x, m.t);
      ctx.lineTo(x, H - m.b);
    }
    ctx.stroke();
    if (view.y0 < 0 && view.y1 > 0) {
      ctx.strokeStyle = theme.gridStrong;
      ctx.beginPath();
      const y = crisp(py(0));
      ctx.moveTo(m.l, y);
      ctx.lineTo(W - m.r, y);
      ctx.stroke();
    }
    // Axes.
    ctx.strokeStyle = theme.axis;
    ctx.beginPath();
    ctx.moveTo(crisp(m.l), m.t);
    ctx.lineTo(crisp(m.l), crisp(H - m.b));
    ctx.lineTo(W - m.r, crisp(H - m.b));
    ctx.stroke();
    // Tick labels.
    ctx.fillStyle = theme.text;
    ctx.textAlign = "right";
    for (const [t, s] of yLabels) ctx.fillText(s, m.l - 6, Math.round(py(t)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    let lastRight = -Infinity;
    for (const t of p.xTickLabels ? xT.ticks : []) {
      if (t < view.x0 || t > view.x1) continue;
      const s = xf(t);
      const x = px(t);
      const w = ctx.measureText(s).width;
      if (x - w / 2 < lastRight + 6) continue;
      ctx.fillText(s, clamp(x, m.l + w / 2, W - w / 2 - 1), H - m.b + 5);
      lastRight = x + w / 2;
    }
    // Axis titles.
    if (p.xLabel) {
      ctx.textAlign = "right";
      ctx.fillText(p.xLabel + (p.xUnit ? ` (${p.xUnit})` : ""), W - m.r, H - 13);
    }
    if (p.yLabel) {
      ctx.save();
      ctx.translate(10, m.t);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(p.yLabel + (p.yUnit ? ` (${p.yUnit})` : ""), 0, 0);
      ctx.restore();
    }
    // Series, clipped to the plot.
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t - 1, pw + 1, ph + 2);
    ctx.clip();
    ctx.lineWidth = 1.5;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    p.series.forEach((s, i) => {
      if (s.visible === false || !s.x.length) return;
      ctx.strokeStyle = colorOf(s, i);
      ctx.setLineDash(s.dash ?? []);
      drawSeries(ctx, s, pw);
    });
    ctx.restore();
    plot.setAttribute(
      "aria-label",
      p.label ?? `${p.yLabel ?? "Value"} against ${p.xLabel ?? "time"}, ${visible().length} series`,
    );
  }

  // Min/max decimation per device-pixel column once a series is denser than the plot.
  function drawSeries(ctx, s, pw) {
    const n = s.x.length;
    if (loop() || profile() || p.mode === "diagram") {
      const band = s.min && s.max;
      if ((band && profile()) || p.mode === "diagram") {
        ctx.save();
        ctx.fillStyle = ctx.strokeStyle;
        ctx.globalAlpha = 0.18;
        let start = 0;
        for (let i = 0; i <= n; i++) {
          const valid =
            i < n &&
            Number.isFinite(profile() ? s.y[i] : s.x[i]) &&
            (band ? Number.isFinite(s.min[i]) && Number.isFinite(s.max[i]) : Number.isFinite(s.y[i]));
          if (valid) {
            const x = px(profile() ? s.max[i] : s.x[i]);
            const y = py(profile() ? s.y[i] : band ? s.max[i] : s.y[i]);
            if (i === start) {
              ctx.beginPath();
              ctx.moveTo(x, y);
            } else ctx.lineTo(x, y);
          } else {
            for (let j = i - 1; j >= start; j--) {
              ctx.lineTo(
                px(profile() ? s.min[j] : s.x[j]),
                py(profile() ? s.y[j] : band ? s.min[j] : (p.baseline ?? 0)),
              );
            }
            if (i > start) {
              ctx.closePath();
              ctx.fill();
            }
            start = i + 1;
          }
        }
        ctx.restore();
      }
      ctx.beginPath();
      let connected = false,
        first = -1,
        last = -1;
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.y[i])) {
          connected = false;
          continue;
        }
        const x = px(s.x[i]),
          y = py(s.y[i]);
        if (connected) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        connected = true;
        if (first < 0) first = i;
        last = i;
      }
      ctx.stroke();
      if (loop() && first >= 0) {
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.arc(px(s.x[first]), py(s.y[first]), 4, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.fillRect(px(s.x[last]) - 2, py(s.y[last]) - 2, 4, 4);
      }
      return;
    }
    const a = Math.max(0, lowerBound(s.x, view.x0) - 1);
    const b = Math.min(n - 1, lowerBound(s.x, view.x1) + 1);
    const count = b - a + 1;
    ctx.beginPath();
    if (count <= pw * 2) {
      ctx.moveTo(px(s.x[a]), py(s.y[a]));
      for (let i = a + 1; i <= b; i++) ctx.lineTo(px(s.x[i]), py(s.y[i]));
    } else {
      const cols = Math.ceil(pw * Math.min(dpr, 2));
      const sx = cols / (view.x1 - view.x0);
      let col = -1;
      let lo = 0;
      let hi = 0;
      let first = 0;
      let last = 0;
      let started = false;
      let have = false;
      const flush = () => {
        const x = m.l + (col + 0.5) / (cols / pw);
        if (!started) {
          ctx.moveTo(x, py(first));
          started = true;
        } else ctx.lineTo(x, py(first));
        ctx.lineTo(x, py(lo));
        ctx.lineTo(x, py(hi));
        ctx.lineTo(x, py(last));
      };
      for (let i = a; i <= b; i++) {
        const c = Math.floor((s.x[i] - view.x0) * sx);
        const y = s.y[i];
        if (c !== col || !have) {
          if (have) flush();
          have = true;
          col = c;
          lo = hi = first = last = y;
        } else {
          if (y < lo) lo = y;
          if (y > hi) hi = y;
          last = y;
        }
      }
      flush();
    }
    ctx.stroke();
  }

  /* ------------------------------------------------ overlay layer */

  function drawOver() {
    overQueued = false;
    if (!theme || !view || !W) return;
    const ctx = octx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const inX = (x) => x != null && x >= view.x0 && x <= view.x1;
    ctx.lineWidth = 1 / dpr;
    if (!loop() && !profile() && inX(hoverX) && hoverX !== p.cursor) {
      ctx.strokeStyle = theme.hover;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      const x = crisp(px(hoverX));
      ctx.moveTo(x, m.t);
      ctx.lineTo(x, H - m.b);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (loop() && p.cursor != null) {
      for (const s of visible())
        if (Number.isFinite(s.x[p.cursor]) && Number.isFinite(s.y[p.cursor])) {
          ctx.beginPath();
          ctx.arc(px(s.x[p.cursor]), py(s.y[p.cursor]), 4, 0, Math.PI * 2);
          ctx.fillStyle = theme.cursor;
          ctx.fill();
        }
    } else if (profile() && p.cursor != null && p.cursor >= view.y0 && p.cursor <= view.y1) {
      ctx.beginPath();
      ctx.moveTo(m.l, py(p.cursor));
      ctx.lineTo(W - m.r, py(p.cursor));
      ctx.strokeStyle = theme.cursor;
      ctx.stroke();
    } else if (!loop() && !profile() && inX(p.cursor)) {
      const x = crisp(px(p.cursor));
      ctx.strokeStyle = theme.cursor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, m.t);
      ctx.lineTo(x, H - m.b);
      ctx.stroke();
      // Value marks on each visible series.
      p.series.forEach((s, i) => {
        if (s.visible === false) return;
        const y = valueAt(s, p.cursor);
        if (y == null || y < view.y0 || y > view.y1) return;
        ctx.beginPath();
        ctx.arc(px(p.cursor), py(y), 3, 0, Math.PI * 2);
        ctx.fillStyle = theme.bg;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = colorOf(s, i);
        ctx.stroke();
      });
    }
    drawMarkers(ctx);
    if (box) {
      ctx.fillStyle = theme.zoom;
      ctx.strokeStyle = theme.cursor;
      ctx.lineWidth = 1 / dpr;
      const x = Math.min(box.ax, box.bx);
      const y = Math.min(box.ay, box.by);
      ctx.fillRect(x, y, Math.abs(box.bx - box.ax), Math.abs(box.by - box.ay));
      ctx.strokeRect(
        crisp(x),
        crisp(y),
        Math.round(Math.abs(box.bx - box.ax)),
        Math.round(Math.abs(box.by - box.ay)),
      );
    }
    paintLegendValues();
  }

  // Markers: a small triangle at (x, y) pointing at the value, with an optional label beside it.
  function drawMarkers(ctx) {
    if (!p.markers?.length) return;
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l - 6, m.t - 6, pw + 12, ph + 12);
    ctx.clip();
    ctx.font = `10px ${theme.font}`;
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1;
    for (const mk of p.markers) {
      if (mk.x < view.x0 || mk.x > view.x1 || mk.y < view.y0 || mk.y > view.y1) continue;
      const x = px(mk.x);
      const y = py(mk.y);
      const up = mk.dir !== "down";
      ctx.beginPath();
      ctx.moveTo(x, up ? y - 2 : y + 2);
      ctx.lineTo(x - 4, up ? y - 8 : y + 8);
      ctx.lineTo(x + 4, up ? y - 8 : y + 8);
      ctx.closePath();
      ctx.fillStyle = mk.color ?? theme.text;
      ctx.strokeStyle = theme.bg;
      ctx.fill();
      ctx.stroke();
      if (!mk.label) continue;
      const tw = ctx.measureText(mk.label).width;
      const tx = Math.min(Math.max(x - tw / 2, m.l + 2), W - m.r - tw - 2);
      const ty = up ? Math.max(y - 14, m.t + 4) : Math.min(y + 14, H - m.b - 4);
      ctx.fillStyle = theme.bg;
      ctx.fillRect(tx - 2, ty - 6, tw + 4, 12);
      ctx.fillStyle = mk.color ?? theme.text;
      ctx.textAlign = "left";
      ctx.fillText(mk.label, tx, ty);
    }
    ctx.restore();
  }

  const queueBase = () => {
    if (!baseQueued) {
      baseQueued = true;
      requestAnimationFrame(() => {
        drawBase();
        drawOver();
      });
    }
  };
  const queueOver = () => {
    if (!overQueued) {
      overQueued = true;
      requestAnimationFrame(drawOver);
    }
  };

  /* ------------------------------------------------ legend */

  let legendKey: string | undefined;
  function renderLegend() {
    legend.hidden = !p.legend;
    if (legend.hidden) {
      legendKey = undefined;
      legendItems = [];
      if (legend.childElementCount) legend.replaceChildren();
      return;
    }
    const key = JSON.stringify(p.series.map((s) => [s.id, s.name, s.color, s.visible]));
    if (key === legendKey) {
      legendItems.forEach((entry, i) => {
        entry.s = p.series[i];
      });
      paintLegendValues();
      return;
    }
    legendKey = key;
    legendItems = p.series.map((s, i) => {
      const val = h("span", { class: "ui-chart-lval" });
      const item = h(
        "button",
        {
          type: "button",
          class: cx("ui-chart-litem", { "is-off": s.visible === false }),
          "aria-pressed": s.visible === false ? "false" : "true",
          title: s.visible === false ? `Show ${s.name}` : `Hide ${s.name}`,
          onClick: () => {
            const current = p.series[i];
            current.visible = current.visible === false;
            renderLegend();
            queueBase();
            p.onVisibility?.(current.id, current.visible);
          },
        },
        h("span", {
          class: "ui-chart-swatch",
          style: { background: s.color ?? `var(--plot-${(i % SERIES_VARS) + 1})` },
        }),
        h("span", { class: "ui-chart-lname" }, s.name),
        val,
      );
      return { item, val, s };
    });
    clear(
      legend,
      legendItems.map((x) => x.item),
      h("span", { class: "ui-chart-lx" }),
    );
    paintLegendValues();
  }

  function paintLegendValues() {
    const at = loop() || profile() ? p.cursor : (hoverX ?? p.cursor);
    for (const { val, s } of legendItems) {
      const y =
        at == null || s.visible === false ? null : loop() ? s.y[at] : profile() ? null : valueAt(s, at);
      val.textContent = y == null ? "" : valueFmt(y);
    }
    const lx = legend.lastChild;
    if (lx)
      lx.textContent =
        at == null
          ? ""
          : `${loop() ? "Sample" : profile() ? (p.yLabel ?? "Level") : (p.xLabel ?? "x")} ${formatNumber(at, { digits: 5 })}${loop() ? "" : ((profile() ? p.yUnit : p.xUnit) ?? "")}`;
  }

  /* ------------------------------------------------ interaction */

  const local = (e) => {
    const r = plot.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  const inPlot = (x, y) => x >= m.l - 4 && x <= W - m.r + 4 && y >= m.t - 4 && y <= H - m.b + 4;

  function setCursor(x: number, phase?: "drag" | "end" | "key") {
    p.cursor = x;
    queueOver();
    if (phase) p.onCursor?.(x, phase);
  }

  function snapX(x) {
    // Snap to the nearest sample of the first visible series so readouts are real values.
    const s = visible()[0];
    if (!s || !s.x.length) return x;
    const i = lowerBound(s.x, x);
    const a = s.x[Math.max(0, i - 1)];
    const b = s.x[Math.min(s.x.length - 1, i)];
    return Math.abs(x - a) <= Math.abs(b - x) ? a : b;
  }

  d.on(plot, "pointerdown", (e) => {
    const [x0, y0] = local(e);
    if (!inPlot(x0, y0) || !view) return;
    plot.focus({ preventScroll: true });
    e.preventDefault();
    const pan = e.button === 1 || e.button === 2 || (e.button === 0 && e.altKey);
    const zoomBox = e.button === 0 && e.shiftKey;
    plot.setPointerCapture(e.pointerId);
    const v0 = { ...view };
    const move = (ev) => {
      const [x, y] = local(ev);
      if (pan) {
        const dx = ((x - x0) / (W - m.l - m.r)) * (v0.x1 - v0.x0);
        const dy = ((y - y0) / (H - m.t - m.b)) * (v0.y1 - v0.y0);
        view = { x0: v0.x0 - dx, x1: v0.x1 - dx, y0: v0.y0 + dy, y1: v0.y1 + dy };
        userX = userY = true;
        queueBase();
      } else if (zoomBox) {
        box = {
          ax: clamp(x0, m.l, W - m.r),
          ay: clamp(y0, m.t, H - m.b),
          bx: clamp(x, m.l, W - m.r),
          by: clamp(y, m.t, H - m.b),
        };
        queueOver();
      } else {
        hoverX = null;
        if (loop() || profile()) {
          const s = visible()[0];
          if (!s) return;
          let nearest = 0,
            best = Infinity;
          for (let i = 0; i < s.x.length; i++) {
            const dist = profile() ? Math.abs(py(s.y[i]) - y) : Math.hypot(px(s.x[i]) - x, py(s.y[i]) - y);
            if (dist < best) {
              best = dist;
              nearest = i;
            }
          }
          setCursor(loop() ? nearest : s.y[nearest], "drag");
        } else setCursor(snapX(clamp(xAt(x), view.x0, view.x1)), "drag");
      }
    };
    const up = () => {
      plot.removeEventListener("pointermove", move);
      plot.removeEventListener("pointerup", up);
      plot.removeEventListener("pointercancel", up);
      if (zoomBox && box) {
        const w = Math.abs(box.bx - box.ax);
        const hh = Math.abs(box.by - box.ay);
        if (w > 4) {
          const xa = xAt(Math.min(box.ax, box.bx));
          const xb = xAt(Math.max(box.ax, box.bx));
          view = { ...view, x0: xa, x1: xb };
          userX = true;
          if (hh > 4) {
            view.y0 = yAt(Math.max(box.ay, box.by));
            view.y1 = yAt(Math.min(box.ay, box.by));
            userY = true;
          }
          p.onView?.({ ...view });
          queueBase();
        }
        box = null;
        queueOver();
      } else if (pan) p.onView?.({ ...view });
      else p.onCursor?.(p.cursor, "end");
    };
    if (!pan && !zoomBox) move(e);
    plot.addEventListener("pointermove", move);
    plot.addEventListener("pointerup", up);
    plot.addEventListener("pointercancel", up);
  });
  d.on(plot, "contextmenu", (e) => e.preventDefault());
  d.on(plot, "pointermove", (e) => {
    if (e.buttons || !view) return;
    const [x, y] = local(e);
    const nx = inPlot(x, y) ? clamp(xAt(x), view.x0, view.x1) : null;
    if (nx === hoverX) return;
    hoverX = nx;
    queueOver();
    p.onHover?.(hoverX);
  });
  d.on(plot, "pointerleave", () => {
    if (hoverX == null) return;
    hoverX = null;
    queueOver();
    p.onHover?.(null);
  });
  d.on(
    plot,
    "wheel",
    (e) => {
      if (!view) return;
      const [x, y] = local(e);
      if (!inPlot(x, y)) return;
      e.preventDefault();
      const k = Math.exp((e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 0.05 : 0.0015));
      if (e.shiftKey) {
        const cy = yAt(y);
        view = { ...view, y0: cy - (cy - view.y0) * k, y1: cy + (view.y1 - cy) * k };
        userY = true;
      } else {
        const cxv = xAt(x);
        view = { ...view, x0: cxv - (cxv - view.x0) * k, x1: cxv + (view.x1 - cxv) * k };
        userX = true;
      }
      queueBase();
      p.onView?.({ ...view });
    },
    { passive: false },
  );
  d.on(plot, "dblclick", () => resetView());
  d.on(plot, "keydown", (e) => {
    if (!view) return;
    const s = visible()[0];
    if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && s?.x.length) {
      if (loop() || profile()) {
        const index = loop() ? (p.cursor ?? 0) : s.y.indexOf(p.cursor);
        const next = clamp(
          index + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1),
          0,
          s.x.length - 1,
        );
        setCursor(loop() ? next : s.y[next], "key");
        e.preventDefault();
        return;
      }
      const cur = p.cursor ?? s.x[0];
      let i = lowerBound(s.x, cur);
      if (e.key === "ArrowRight") i = s.x[i] > cur ? i : i + 1;
      else i = i - 1;
      const step = e.shiftKey ? 10 : 1;
      i = clamp(e.key === "ArrowRight" ? i + step - 1 : i - step + 1, 0, s.x.length - 1);
      setCursor(s.x[i], "key");
    } else if (e.key === "+" || e.key === "=") zoomBy(0.8);
    else if (e.key === "-") zoomBy(1.25);
    else if (e.key === "0") resetView();
    else return;
    e.preventDefault();
  });

  function zoomBy(k) {
    const c =
      p.cursor != null && p.cursor >= view.x0 && p.cursor <= view.x1 ? p.cursor : (view.x0 + view.x1) / 2;
    view = { ...view, x0: c - (c - view.x0) * k, x1: c + (view.x1 - c) * k };
    userX = true;
    queueBase();
    p.onView?.({ ...view });
  }

  function resetView() {
    userX = userY = false;
    view = null;
    held = null;
    queueBase();
    p.onView?.(null);
  }

  /* ------------------------------------------------ export */

  async function toPNG({ scale = Math.max(2, dpr) } = {}) {
    const lh = 22;
    const c = document.createElement("canvas");
    c.width = Math.round(W * scale);
    c.height = Math.round((H + lh) * scale);
    const ctx = c.getContext("2d");
    ctx.scale(scale, scale);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, W, H + lh);
    ctx.font = `11px ${theme.font}`;
    ctx.textBaseline = "middle";
    let x = m.l;
    p.series.forEach((s, i) => {
      if (s.visible === false) return;
      ctx.fillStyle = colorOf(s, i);
      ctx.fillRect(x, lh / 2 - 1, 12, 2);
      ctx.fillStyle = theme.text;
      ctx.fillText(s.name, x + 16, lh / 2);
      x += 16 + ctx.measureText(s.name).width + 14;
    });
    ctx.drawImage(base, 0, lh, W, H);
    ctx.drawImage(over, 0, lh, W, H);
    return new Promise<Blob>((res) => c.toBlob(res, "image/png"));
  }

  /* ------------------------------------------------ lifecycle */

  const ro = new ResizeObserver(() => resize());
  ro.observe(plot);
  d.add(() => ro.disconnect());
  d.add(
    onThemeChange(() => {
      requestAnimationFrame(() => {
        readTheme();
        renderLegend();
        queueBase();
      });
    }),
  );
  readTheme();
  renderLegend();

  return {
    el,
    setSeries(series: ChartSeries[]) {
      p.series = series;
      renderLegend();
      queueBase();
    },
    setCursor: (x: number) => setCursor(x, null),
    setView(v: ChartView) {
      view = { ...(view ?? {}), ...v };
      userX = true;
      userY = v.y0 != null;
      queueBase();
    },
    resetView,
    view: () => (view ? { ...view } : null),
    margins: () => ({ l: m.l, r: m.r, t: m.t, b: m.b, natural: m.natural ?? m.l }),
    toPNG,
    async exportPNG(filename = "chart.png") {
      download(filename, await toPNG());
    },
    redraw() {
      readTheme();
      drawBase();
      drawOver();
    },
    /** Synchronous overlay draw, for benchmarks. */
    _drawOverlayNow: () => drawOver(),
    _drawBaseNow: () => drawBase(),
    update(patch: ChartProps) {
      Object.assign(p, patch);
      if ("series" in patch || "legend" in patch) renderLegend();
      const keys = Object.keys(patch);
      if (keys.every((k) => k === "cursor" || k === "markers")) queueOver();
      else queueBase();
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}

/** First index i with arr[i] >= v (arr ascending). */
function lowerBound(arr: ArrayLike<number>, v: number) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Linear interpolation of a series at x; null outside its range. */
export function valueAt(s: Pick<ChartSeries, "x" | "y">, x: number) {
  const n = s.x.length;
  if (!n || x < s.x[0] || x > s.x[n - 1]) return null;
  const i = lowerBound(s.x, x);
  if (s.x[i] === x || i === 0) return s.y[i];
  const x0 = s.x[i - 1];
  const x1 = s.x[i];
  return s.y[i - 1] + ((s.y[i] - s.y[i - 1]) * (x - x0)) / (x1 - x0);
}
