// Comparison workspace: a pinned baseline run against the displayed run. Four sections share
// one header (both runs' identity, units and provenance): synchronized viewports with a
// displacement difference contour, overlaid time histories, envelope changes (absolute,
// percentage and governing location) and a script diff. Playback is the app's single playhead,
// so every view follows the transport; the baseline frame is matched by time or by frame.
import * as ui from "../../ui/index.js";
import { displayGeometry } from "../../state/app.js";
import { project, trailingRun, type RawSamples } from "./axis.js";
import { GROUPS, groupOf, rawSamples, seriesName, slotStyle } from "./series.js";
import { baselineStore, baselineFrameAt, runInfo, runLabel, type Baseline } from "./baseline.js";
import {
  change,
  componentsOf,
  diffHunks,
  diffLines,
  diffStats,
  differenceSeries,
  displacementDifference,
  ENVELOPE_COMPONENTS,
  governingChanges,
  magnitudes,
  matchNodes,
  nearestIndex,
  nodeEnvelopeChanges,
  peakOf,
  rms,
  unitMismatch,
  unitsLabel,
  unitsOf,
  type Change,
} from "./compare-math.js";
import { autoScale, defaultCamera, drawScene, frameOf, rampCSS, type Camera } from "./compare-scene.js";

const { h } = ui;
type Tab = "viewports" | "histories" | "envelope" | "script";
type Sync = "time" | "frame";
const MAX_CHARTS = 8;

const fmtPct = (pct: number | null) =>
  pct == null || !Number.isFinite(pct)
    ? "–"
    : (pct > 0 ? "+" : "") + pct.toFixed(Math.abs(pct) < 10 ? 2 : 1) + "%";
const fmtSigned = (v: number) => (Number.isFinite(v) ? (v > 0 ? "+" : "") + ui.formatNumber(v) : "–");
const fmt = (v: number) => (Number.isFinite(v) ? ui.formatNumber(v) : "–");
const toneOf = (c: Change) =>
  c.pct == null ? "" : Math.abs(c.pct) >= 10 ? "cmp-big" : Math.abs(c.pct) >= 1 ? "cmp-mid" : "";

export function createCompare(app, { prefs, savePrefs }) {
  const d = ui.disposer();
  const store = baselineStore(app);
  const own = prefs.compare ?? {};
  let tab: Tab = ["viewports", "histories", "envelope", "script"].includes(own.tab) ? own.tab : "viewports";
  let sync: Sync = own.sync === "frame" ? "frame" : "time";
  let showDiff = own.diff !== false;
  let scaleFactor = Number.isFinite(own.scale) && own.scale > 0 ? own.scale : 1;
  let active = false;
  const save = () =>
    savePrefs({
      compare: { tab, sync, diff: showDiff, scale: scaleFactor, histDiff: own.histDiff !== false },
    });

  /* ------------------------------------------------------------------ tools */
  const pinButton = ui.createButton({
    label: "Pin baseline",
    icon: "pin",
    size: "sm",
    title: "Pin the displayed run as the comparison baseline",
    onClick: () => void pin(),
  });
  const compareMenu = ui.createMenuButton({
    label: "Compare with",
    icon: "history",
    size: "sm",
    variant: "quiet",
    title: "Display another retained run against the baseline",
    items: [],
    onSelect: (it) => app.displayRun(it.id),
  });
  const clearButton = ui.createIconButton({
    icon: "x",
    label: "Clear baseline",
    size: "sm",
    onClick: () => store.clear(),
  });
  const tabSeg = ui.createSegmented({
    size: "sm",
    label: "Comparison view",
    value: tab,
    options: [
      { value: "viewports", label: "Viewports" },
      { value: "histories", label: "Histories" },
      { value: "envelope", label: "Envelope" },
      { value: "script", label: "Script" },
    ],
    onChange: (v) => setTab(v as Tab),
  });
  const syncSeg = ui.createSegmented({
    size: "sm",
    label: "Match baseline frames",
    value: sync,
    options: [
      { value: "time", label: "By time", title: "Match the baseline frame nearest the current time" },
      { value: "frame", label: "By frame", title: "Match the baseline frame with the same step number" },
    ],
    onChange: (v) => {
      sync = v as Sync;
      save();
      invalidate();
    },
  });
  const tools = [pinButton, compareMenu, clearButton, tabSeg, syncSeg];

  /* ------------------------------------------------------------------ layout */
  const progressEl = h("div", { class: "cmp-progress", hidden: true });
  const head = h("div", { class: "cmp-head" });
  const warnings = h("div", { class: "cmp-warnings" });
  const empty = h("div", { class: "cmp-empty" });
  const sections: Record<Tab, HTMLElement> = {
    viewports: h("div", { class: "cmp-section cmp-viewports" }),
    histories: h("div", { class: "cmp-section cmp-histories" }),
    envelope: h("div", { class: "cmp-section cmp-envelope" }),
    script: h("div", { class: "cmp-section cmp-script" }),
  };
  const body = h("div", { class: "cmp-body" }, ...Object.values(sections));
  const el = h("div", { class: "plots-compare", hidden: true }, progressEl, head, warnings, empty, body);

  /* ------------------------------------------------------------------ viewports */
  const views = ["baseline", "current", "difference"].map((role) => {
    const canvas = h("canvas", { class: "cmp-canvas" });
    const label = h("div", { class: "cmp-vp-label" });
    const wrap = h("div", { class: "cmp-vp", dataset: { role } }, canvas, label);
    return { role, canvas, label, wrap };
  });
  const legendBar = h("span", { class: "cmp-legend-bar", style: { background: rampCSS() } });
  const legendMax = h("span", { class: "cmp-legend-max" });
  const legendLabel = h("span", { class: "cmp-legend-label" });
  const playButton = ui.createIconButton({
    icon: "play",
    label: "Play or pause both runs",
    size: "sm",
    onClick: () => app.togglePlay(),
  });
  const transport = h(
    "div",
    { class: "cmp-transport" },
    ui.createIconButton({
      icon: "step-back",
      label: "Previous frame",
      size: "sm",
      onClick: () => app.step(-1),
    }).el,
    playButton.el,
    ui.createIconButton({ icon: "step-forward", label: "Next frame", size: "sm", onClick: () => app.step(1) })
      .el,
    h("span", { class: "cmp-frame-readout" }),
    h("span", { class: "cmp-spacer" }),
    ui.createCheckbox({
      label: "Difference ghost",
      checked: showDiff,
      onChange: (on) => {
        showDiff = on;
        save();
        drawViewports();
      },
    }).el,
    ui.createNumberField({
      value: scaleFactor,
      min: 0.01,
      step: 0.5,
      prefix: "Scale ×",
      width: 110,
      size: "sm",
      label: "Deformation scale multiplier",
      onChange: (v) => {
        if (v > 0) scaleFactor = v;
        save();
        drawViewports();
      },
    }).el,
    ui.createIconButton({
      icon: "fit",
      label: "Reset the shared camera",
      size: "sm",
      onClick: () => {
        camera = defaultCamera(currentGeometry()?.ndm ?? 3);
        drawViewports();
      },
    }).el,
    h("span", { class: "cmp-legend" }, legendLabel, legendBar, legendMax),
  );
  const readout = transport.querySelector(".cmp-frame-readout") as HTMLElement;
  sections.viewports.append(h("div", { class: "cmp-vp-grid" }, ...views.map((v) => v.wrap)), transport);
  let camera: Camera = defaultCamera(3);
  let diffMax = 0;
  let diffKey = "";

  // One camera for all three viewports: drag orbits (pans in 2D), wheel zooms, double-click resets.
  for (const v of views) {
    d.on(v.canvas, "pointerdown", (e: PointerEvent) => {
      const g = currentGeometry();
      const sx = e.clientX,
        sy = e.clientY,
        start = { ...camera };
      const pan = e.button !== 0 || e.shiftKey || g?.ndm !== 3;
      v.canvas.setPointerCapture(e.pointerId);
      const move = (ev: PointerEvent) => {
        const dx = ev.clientX - sx,
          dy = ev.clientY - sy;
        camera = pan
          ? { ...start, panX: start.panX + dx, panY: start.panY + dy }
          : {
              ...start,
              yaw: start.yaw + dx * 0.01,
              pitch: Math.max(-1.5, Math.min(1.5, start.pitch + dy * 0.01)),
            };
        drawViewports();
      };
      const up = () => {
        v.canvas.removeEventListener("pointermove", move);
        v.canvas.removeEventListener("pointerup", up);
      };
      v.canvas.addEventListener("pointermove", move);
      v.canvas.addEventListener("pointerup", up);
    });
    d.on(
      v.canvas,
      "wheel",
      (e: WheelEvent) => {
        e.preventDefault();
        camera = { ...camera, zoom: Math.max(0.05, Math.min(50, camera.zoom * Math.exp(-e.deltaY * 0.001))) };
        drawViewports();
      },
      { passive: false },
    );
    d.on(v.canvas, "dblclick", () => {
      camera = defaultCamera(currentGeometry()?.ndm ?? 3);
      drawViewports();
    });
  }

  const currentGeometry = () => {
    const s = app.getState();
    return s.run.geometry ?? displayGeometry(s);
  };
  const headFrame = () => {
    const p = app.getPlayhead();
    return p.shownFrame >= 0 ? p.shownFrame : p.frame;
  };

  let mapCache: { b: Baseline; g: object; map: ReturnType<typeof matchNodes> } | null = null;
  function nodeMap(b: Baseline, g) {
    if (mapCache?.b !== b || mapCache.g !== g) mapCache = { b, g, map: matchNodes(b.geometry, g) };
    return mapCache.map;
  }

  /** Baseline frame offset matched to an absolute current frame. */
  function baselineOffset(b: Baseline, frame: number) {
    const s = app.getState();
    const rel = frame - s.run.firstFrame;
    const last = b.times.length - 1;
    if (last < 0) return -1;
    if (sync === "frame") return Math.max(0, Math.min(last, rel));
    const t = s.run.times[frame];
    const start = trailingRun(s.run.times, s.run.firstFrame, s.run.count);
    const bStart = trailingRun(b.times, 0, b.times.length);
    if (!Number.isFinite(t) || frame < start || bStart > last) return Math.max(0, Math.min(last, rel)); // static or restarted time: fall back to frames
    return bStart + nearestIndex(b.times.subarray(bStart), t);
  }

  function envelopePeak(env: ArrayLike<number> | null | undefined, n: number) {
    let m = 0;
    if (env) for (let i = 0; i < n; i++) m = Math.max(m, env[4 * i + 3] || 0);
    return m;
  }

  function drawViewports() {
    if (!active || tab !== "viewports") return;
    const b = store.get();
    const s = app.getState();
    const g = currentGeometry();
    const bg = ui.cssVar("--plot-bg", el) || ui.cssVar("--panel", el) || "#fff";
    const faint = ui.cssVar("--muted", el) || "#999";
    if (!b || !g) return;
    const frame = frameOf(g);
    const cw = componentsOf(g),
      n = g.nodeIds.length;
    const f = headFrame();
    const cur = f >= 0 ? app.frameCache.get(f) : null;
    if (f >= 0 && !cur) void app.frameCache.ensure(f).then((x) => x && queueDraw());
    const off = f >= 0 ? baselineOffset(b, f) : -1;
    const base = off >= 0 ? baselineFrameAt(b, off) : { data: null, offset: -1 };
    const bn = b.geometry.nodeIds.length;
    const peak = Math.max(envelopePeak(b.envelope, bn), envelopePeak(s.run.envelope?.data, n));
    const scale = autoScale(frame, peak) * scaleFactor;
    const opts = { camera, frame, scale, background: bg };
    const bMag = base.data ? magnitudes(base.data, bn, b.width) : null;
    const cMag = cur ? magnitudes(cur, n, cw) : null;
    drawScene(
      views[0].canvas,
      [
        { geometry: b.geometry, disp: null, color: faint, alpha: 0.35, lineWidth: 1 },
        { geometry: b.geometry, disp: base.data, values: bMag, max: peak },
      ],
      opts,
    );
    drawScene(
      views[1].canvas,
      [
        { geometry: g, disp: null, color: faint, alpha: 0.35, lineWidth: 1 },
        { geometry: g, disp: cur, values: cMag, max: peak },
      ],
      opts,
    );
    const map = nodeMap(b, g);
    const key = b.runId + "|" + s.run.id + "|" + sync;
    if (key !== diffKey) {
      diffKey = key;
      diffMax = 0;
    }
    const diff = cur && base.data ? displacementDifference(cur, base.data, map, cw, b.width) : null;
    if (diff) diffMax = Math.max(diffMax, diff.max);
    drawScene(
      views[2].canvas,
      [
        ...(showDiff && base.data
          ? [{ geometry: b.geometry, disp: base.data, color: faint, alpha: 0.5, lineWidth: 1 }]
          : []),
        { geometry: g, disp: cur, values: diff, max: diffMax || 1 },
      ],
      opts,
    );
    const units = runInfo(s).units ?? unitsOf(s.view.units);
    const lu = units?.length ?? "";
    const tCur = f >= 0 ? s.run.times[f] : NaN;
    const tBase = base.offset >= 0 ? b.times[base.offset] : NaN;
    views[0].label.textContent =
      `Baseline · ${b.label}` + (base.offset >= 0 ? ` · frame ${base.offset + 1}` : "");
    views[1].label.textContent =
      `Current · ${runLabel(s)}` + (f >= 0 ? ` · frame ${f - s.run.firstFrame + 1}` : "");
    views[2].label.textContent =
      map.matched < n
        ? `|Δu| · ${map.matched.toLocaleString("en-US")} of ${n.toLocaleString("en-US")} nodes matched`
        : "|Δu| current − baseline";
    legendLabel.textContent = "|Δu|";
    legendMax.textContent =
      `0 – ${fmt(diffMax)}${lu ? " " + lu : ""}` + (diff ? ` · frame max ${fmt(diff.max)}` : "");
    readout.textContent =
      (Number.isFinite(tCur) ? `t = ${fmt(tCur)}` : "") +
      (Number.isFinite(tBase) ? ` · baseline t = ${fmt(tBase)}` : "") +
      (base.offset >= 0 && b.stride > 1 ? ` (sampled every ${b.stride} frames)` : "") +
      ` · scale ×${ui.formatNumber(scale, { digits: 3 })}`;
  }
  let drawQueued = false;
  function queueDraw() {
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      drawViewports();
      paintCursor();
    });
  }

  /* ------------------------------------------------------------------ histories */
  type Overlay = {
    id: string;
    chart: ReturnType<typeof ui.createChart>;
    stats: HTMLElement;
    wrap: HTMLElement;
  };
  const overlays = new Map<string, Overlay>();
  const histNote = h("div", { class: "cmp-note" });
  const histList = h("div", { class: "cmp-hist-list" });
  sections.histories.append(
    h(
      "div",
      { class: "cmp-hist-tools" },
      ui.createCheckbox({
        label: "Show difference (current − baseline)",
        checked: own.histDiff !== false,
        onChange: (on) => {
          own.histDiff = on;
          save();
          rebuildHistories();
        },
      }).el,
      histNote,
    ),
    histList,
  );
  const axisOf = (): "time" | "frame" => (sync === "time" ? "time" : "frame");

  function baselineRaw(series: Baseline["series"][number]): RawSamples {
    const frames = series.frames;
    return {
      times: series.times,
      y: series.y,
      frames,
      frameX: frames ? Float64Array.from(frames, (f) => f + 1) : undefined,
    };
  }

  // A comparison may need histories the user hasn't added to their plot list.
  let extra = new Map();
  let owner = null,
    domain = null,
    baseline = null;
  function ensureSeries() {
    const b = store.get();
    const s = app.getState();
    if (!b || !s.run.geometry || s.run.id === b.runId) return;
    if (s.run.id !== owner || s.run.geometry !== domain || b !== baseline) {
      owner = s.run.id;
      domain = s.run.geometry;
      baseline = b;
      extra = new Map();
    }
    const cache = extra;
    for (const { spec } of b.series) {
      if (s.plots.data.has(spec.id) || cache.has(spec.id)) continue;
      cache.set(spec.id, { status: "loading" });
      void app.readSeries(spec).then((value) => {
        if (extra !== cache) return;
        cache.set(spec.id, value);
        if (!active) return;
        if (tab === "histories") queueHist();
        if (tab === "envelope") rebuildEnvelope();
      });
    }
  }
  function currentSeries(s, id) {
    return (
      s.plots.data.get(id) ??
      (s.run.id === owner && s.run.geometry === domain && store.get() === baseline
        ? extra.get(id)
        : undefined)
    );
  }

  function rebuildHistories() {
    if (!active || tab !== "histories") return;
    const b = store.get();
    const s = app.getState();
    if (!b) return;
    if (!b.series.length) {
      histNote.textContent =
        "The baseline has no plotted series. Plot histories before pinning, then pin the baseline again.";
      for (const o of overlays.values()) o.chart.destroy();
      overlays.clear();
      histList.replaceChildren();
      return;
    }
    const axis = axisOf();
    const units = runInfo(s).units ?? unitsOf(s.view.units) ?? {};
    const wanted = b.series.slice(0, MAX_CHARTS);
    histNote.textContent =
      (b.series.length > MAX_CHARTS ? `First ${MAX_CHARTS} of ${b.series.length} baseline series. ` : "") +
      (axis === "time" ? "Aligned by analysis time." : "Aligned by frame number.");
    for (const [id, o] of overlays)
      if (!wanted.some((x) => x.spec.id === id)) {
        o.chart.destroy();
        o.wrap.remove();
        overlays.delete(id);
      }
    wanted.forEach((item, slot) => {
      let o = overlays.get(item.spec.id);
      const group = GROUPS.find((x) => x.id === groupOf(item.spec)) ?? GROUPS[GROUPS.length - 1];
      if (!o) {
        const chart = ui.createChart({
          series: [],
          legend: true,
          xLabel: axis === "time" ? "Time" : "Frame",
          yLabel: group.title,
          label: item.name,
          onCursor: (x) => seekTo(x),
        });
        const stats = h("div", { class: "cmp-stats" });
        const wrap = h(
          "div",
          { class: "cmp-hist" },
          h("div", { class: "cmp-hist-title" }, item.name),
          stats,
          chart.el,
        );
        histList.append(wrap);
        o = { id: item.spec.id, chart, stats, wrap };
        overlays.set(item.spec.id, o);
      }
      const color = ui.cssVar(`--plot-${slotStyle(slot).color + 1}`, el) || "#888";
      const bp = project(baselineRaw(item), axis);
      const value = s.run.id === b.runId ? null : currentSeries(s, item.spec.id);
      let cp: ReturnType<typeof project> | null = null;
      let status = "";
      if (s.run.id === b.runId) status = "Display another run to compare against this baseline.";
      else if (!value || value.status === "loading" || value.status === "idle")
        status = "Loading current run…";
      else if (value.status === "error") status = value.error?.message ?? "Could not read this series.";
      else if (value.data) {
        try {
          cp = project(rawSamples(item.spec, value.data, s, null), axis);
        } catch (error) {
          status = String(error);
        }
      }
      const series = [];
      if (bp.x) series.push({ id: "b", name: "Baseline", x: bp.x, y: bp.y, color, dash: [6, 4] });
      if (cp?.x) series.push({ id: "c", name: "Current", x: cp.x, y: cp.y, color });
      let diff: Float64Array | null = null;
      if (cp?.x && bp.x) {
        diff = differenceSeries(cp.x, cp.y, bp.x, bp.y);
        if (own.histDiff !== false) {
          const keep = [];
          for (let i = 0; i < diff.length; i++) if (Number.isFinite(diff[i])) keep.push(i);
          series.push({
            id: "d",
            name: "Δ",
            x: Float64Array.from(keep, (i) => cp.x[i]),
            y: Float64Array.from(keep, (i) => diff[i]),
            color: ui.cssVar("--fg-muted", el) || "#777",
            dash: [2, 2],
          });
        }
      }
      o.chart.update({
        series,
        xLabel: axis === "time" ? "Time" : "Frame",
        xUnit: axis === "time" ? units.time || "" : "",
        yUnit: group.unit(units),
      });
      const bPeak = peakOf(bp.y ?? []),
        cPeak = cp?.y ? peakOf(cp.y) : null;
      const c = cPeak ? change(bPeak.absMax, cPeak.absMax) : null;
      o.stats.replaceChildren(
        ...(status ? [h("span", { class: "cmp-muted" }, status)] : []),
        stat("Baseline peak", fmt(bPeak.absMax), bp.x && bPeak.at >= 0 ? `at ${fmt(bp.x[bPeak.at])}` : ""),
        ...(c && cp?.x
          ? [
              stat("Current peak", fmt(c.current), cPeak.at >= 0 ? `at ${fmt(cp.x[cPeak.at])}` : ""),
              stat("Δ peak", fmtSigned(c.abs), fmtPct(c.pct), toneOf(c)),
              stat("RMS Δ", diff ? fmt(rms(diff)) : "–", ""),
            ]
          : []),
      );
    });
    paintCursor();
  }
  const stat = (label: string, value: string, detail: string, tone = "") =>
    h(
      "span",
      { class: "cmp-stat " + tone },
      h("span", { class: "cmp-stat-label" }, label),
      h("span", { class: "cmp-stat-value" }, value),
      detail ? h("span", { class: "cmp-stat-detail" }, detail) : null,
    );

  function seekTo(x: number) {
    const s = app.getState();
    if (axisOf() === "time") app.seekTime(x);
    else app.seekFrame(s.run.firstFrame + Math.round(x) - 1);
  }
  function paintCursor() {
    if (!active || tab !== "histories") return;
    const s = app.getState();
    const f = headFrame();
    if (f < 0) return;
    const x = axisOf() === "time" ? s.run.times[f] : f - s.run.firstFrame + 1;
    for (const o of overlays.values()) o.chart.setCursor(Number.isFinite(x) ? x : null);
  }

  /* ------------------------------------------------------------------ envelope */
  let envComponent = 3;
  const envGoverning = h("div", { class: "cmp-table-wrap" });
  const envNodes = h("div", { class: "cmp-table-wrap cmp-scroll" });
  const envSeries = h("div", { class: "cmp-table-wrap" });
  const envNote = h("div", { class: "cmp-note" });
  sections.envelope.append(
    h("h4", { class: "cmp-h" }, "Governing envelope"),
    envNote,
    envGoverning,
    h("h4", { class: "cmp-h" }, "Plotted series peaks"),
    envSeries,
    h(
      "div",
      { class: "cmp-h-row" },
      h("h4", { class: "cmp-h" }, "Largest node changes"),
      ui.createSelect({
        size: "sm",
        label: "Envelope component",
        value: 3,
        options: ENVELOPE_COMPONENTS.map((label, value) => ({ value, label })),
        onChange: (v) => {
          envComponent = Number(v);
          rebuildEnvelope();
        },
      }).el,
    ),
    envNodes,
  );
  let lastEnvelopeRows: {
    governing: ReturnType<typeof governingChanges>;
    nodes: ReturnType<typeof nodeEnvelopeChanges>;
  } | null = null;
  let lastSeriesRows: { name: string; change: Change }[] = [];

  function table(headers: string[], rows: (string | Node)[][], rowClass: (i: number) => string = () => "") {
    return h(
      "table",
      { class: "cmp-table" },
      h("thead", {}, h("tr", {}, ...headers.map((t) => h("th", {}, t)))),
      h("tbody", {}, ...rows.map((r, i) => h("tr", { class: rowClass(i) }, ...r.map((c) => h("td", {}, c))))),
    );
  }
  const pctCell = (c: Change) => h("span", { class: "cmp-pct " + toneOf(c) }, fmtPct(c.pct));
  const nodeLink = (tag: number | null) =>
    tag == null
      ? "–"
      : h(
          "button",
          {
            class: "cmp-link",
            title: "Select this node",
            onClick: () => app.setSelection({ kind: "node", tag }),
          },
          "N" + tag,
        );

  function rebuildEnvelope() {
    if (!active || tab !== "envelope") return;
    const b = store.get();
    const s = app.getState();
    const g = currentGeometry();
    if (!b) return;
    const env = s.run.id === b.runId ? b.envelope : s.run.envelope?.data;
    if (s.run.id !== b.runId && s.run.envelope?.status !== "ready" && s.run.envelope?.status !== "loading")
      void app.loadEnvelope();
    const units = runInfo(s).units ?? unitsOf(s.view.units) ?? {};
    const lu = units.length ? ` (${units.length})` : "";
    if (!b.envelope || !env || !g) {
      envNote.textContent = !b.envelope
        ? "The baseline has no displacement envelope."
        : "Waiting for the current run's displacement envelope…";
      envGoverning.replaceChildren();
      envNodes.replaceChildren();
    } else {
      envNote.textContent =
        (b.envelopeSource === "frames"
          ? `Baseline envelope from ${b.frames.length.toLocaleString("en-US")} sampled frames. `
          : "") + (s.run.id === b.runId ? "Showing the baseline against itself." : "");
      const governing = governingChanges(b.envelope, b.geometry.nodeIds, env, g.nodeIds);
      const map = nodeMap(b, g);
      const nodes = nodeEnvelopeChanges(b.envelope, env, g.nodeIds, map, envComponent, 200);
      lastEnvelopeRows = { governing, nodes };
      envGoverning.replaceChildren(
        table(
          ["Component", "Baseline" + lu, "at", "Current" + lu, "at", "Δ", "Δ %", ""],
          governing.map((r) => [
            r.component,
            fmt(r.change.base),
            nodeLink(r.baseNode),
            fmt(r.change.current),
            nodeLink(r.currentNode),
            fmtSigned(r.change.abs),
            pctCell(r.change),
            r.moved ? h("span", { class: "cmp-moved", title: "The governing node changed" }, "moved") : "",
          ]),
        ),
      );
      envNodes.replaceChildren(
        nodes.length
          ? table(
              ["Node", "Baseline" + lu, "Current" + lu, "Δ", "Δ %"],
              nodes.map((r) => [
                nodeLink(r.node),
                fmt(r.change.base),
                fmt(r.change.current),
                fmtSigned(r.change.abs),
                pctCell(r.change),
              ]),
            )
          : h("div", { class: "cmp-muted" }, "No nodes share tags between the two runs."),
      );
    }
    // Series peaks use the same projected data as the overlaid histories.
    const axis = axisOf();
    lastSeriesRows = [];
    for (const item of b.series) {
      const bp = project(baselineRaw(item), axis);
      const value = currentSeries(s, item.spec.id);
      let cur = NaN;
      if (s.run.id !== b.runId && value?.status === "ready" && value.data) {
        try {
          const cp = project(rawSamples(item.spec, value.data, s, null), axis);
          if (cp.y) cur = peakOf(cp.y).absMax;
        } catch {
          /* left as not available */
        }
      }
      lastSeriesRows.push({ name: item.name, change: change(bp.y ? peakOf(bp.y).absMax : NaN, cur) });
    }
    envSeries.replaceChildren(
      lastSeriesRows.length
        ? table(
            ["Series", "Baseline peak |y|", "Current peak |y|", "Δ", "Δ %"],
            lastSeriesRows.map((r) => [
              r.name,
              fmt(r.change.base),
              fmt(r.change.current),
              fmtSigned(r.change.abs),
              pctCell(r.change),
            ]),
          )
        : h("div", { class: "cmp-muted" }, "No plotted series in the baseline."),
    );
  }

  /* ------------------------------------------------------------------ script */
  const sources = new Map<string, Promise<{ text: string | null; error: string | null }>>();
  function sourceOf(id: string) {
    let p = sources.get(id);
    if (!p) {
      p = app
        .loadRunSource(id)
        .then((r) =>
          r?.data?.text != null
            ? { text: r.data.text, error: null }
            : { text: null, error: r?.error?.message ?? "Script revision not retained for this run." },
        )
        .catch((e) => ({ text: null, error: String(e?.message ?? e) }));
      sources.set(id, p);
    }
    return p;
  }
  let scriptToken = 0;
  let lastDiff: ReturnType<typeof diffLines> | null = null;
  async function rebuildScript() {
    if (!active || tab !== "script") return;
    const b = store.get();
    const s = app.getState();
    if (!b) return;
    const token = ++scriptToken;
    sections.script.replaceChildren(h("div", { class: "cmp-muted" }, "Reading scripts…"));
    const cur = s.run.id ? await sourceOf(s.run.id) : { text: null, error: "No run displayed." };
    if (token !== scriptToken) return;
    const parts: Node[] = [];
    parts.push(provenanceDiff(b, s));
    if (b.script == null || cur.text == null) {
      lastDiff = null;
      parts.push(
        h(
          "div",
          { class: "cmp-muted" },
          b.script == null ? `Baseline script: ${b.scriptError}` : `Current script: ${cur.error}`,
        ),
      );
    } else {
      const ops = diffLines(b.script, cur.text);
      lastDiff = ops;
      const { added, removed } = diffStats(ops);
      const hunks = diffHunks(ops, 3);
      parts.push(
        h(
          "div",
          { class: "cmp-diff-stats" },
          !added && !removed
            ? "Scripts are identical."
            : `${hunks.length} change${hunks.length === 1 ? "" : "s"} · `,
          added || removed ? h("span", { class: "cmp-add-text" }, `+${added}`) : null,
          added || removed ? " " : null,
          added || removed ? h("span", { class: "cmp-del-text" }, `−${removed}`) : null,
        ),
      );
      const lines = h("div", { class: "cmp-diff", role: "table", "aria-label": "Script diff" });
      for (const hunk of hunks) {
        if (hunk.skippedBefore)
          lines.append(h("div", { class: "cmp-diff-skip" }, `⋯ ${hunk.skippedBefore} unchanged lines`));
        for (const op of hunk.ops)
          lines.append(
            h(
              "div",
              { class: "cmp-diff-line cmp-" + op.kind, role: "row" },
              h("span", { class: "cmp-ln" }, op.a == null ? "" : String(op.a)),
              h("span", { class: "cmp-ln" }, op.b == null ? "" : String(op.b)),
              h("span", { class: "cmp-sign" }, op.kind === "add" ? "+" : op.kind === "del" ? "−" : " "),
              h("span", { class: "cmp-code" }, op.text),
            ),
          );
      }
      if (hunks.length) parts.push(lines);
    }
    sections.script.replaceChildren(...parts);
  }

  function provenanceDiff(b: Baseline, s) {
    const cur = runInfo(s).provenance;
    const base = b.provenance;
    if (!base && !cur) return h("div", { class: "cmp-muted" }, "Neither run reported provenance.");
    const rows: (string | Node)[][] = [];
    const show = (v) => (v == null ? "–" : typeof v === "object" ? JSON.stringify(v) : String(v));
    const add = (label: string, a, c) => {
      const same = show(a) === show(c);
      rows.push([label, show(a), show(c), same ? "same" : h("span", { class: "cmp-moved" }, "changed")]);
    };
    const short = (hash) => (typeof hash === "string" ? hash.slice(0, 12) : hash);
    add("Script hash", short(base?.scriptHash), short(cur?.scriptHash));
    const engine = (p) => (p?.engine ? [p.engine.name, p.engine.version].filter(Boolean).join(" ") : null);
    add("Engine", engine(base) ?? engineName(b.engine), engine(cur) ?? engineName(s.run.engine));
    const params = new Set([...Object.keys(base?.parameters ?? {}), ...Object.keys(cur?.parameters ?? {})]);
    for (const k of params) add(`Parameter ${k}`, base?.parameters?.[k], cur?.parameters?.[k]);
    const deps = new Map<string, [string?, string?]>();
    for (const x of (base?.dependencies as { path: string; sha256: string }[]) ?? [])
      deps.set(x.path, [x.sha256]);
    for (const x of (cur?.dependencies as { path: string; sha256: string }[]) ?? [])
      deps.set(x.path, [deps.get(x.path)?.[0], x.sha256]);
    for (const [path, [a, c]] of deps) add(path.split("/").pop() ?? path, short(a), short(c));
    if (base?.capture || cur?.capture) add("Capture", base?.capture, cur?.capture);
    return h(
      "div",
      { class: "cmp-table-wrap" },
      h("h4", { class: "cmp-h" }, "Provenance"),
      table(["", "Baseline", "Current", ""], rows, (i) => (rows[i][3] === "same" ? "cmp-same" : "")),
    );
  }
  const engineName = (e) => (e ? [e.name, e.version].filter(Boolean).join(" ") : null);

  /* ------------------------------------------------------------------ header */
  function card(role: string, title: string, s, id: string | null, b?: Baseline) {
    const info = id ? runInfo(s, id) : { units: null, provenance: null };
    const units = b ? b.units : (info.units ?? unitsOf(s.view.units));
    const prov = b ? b.provenance : info.provenance;
    const outcome = b ? b.outcome : s.run.outcome;
    const engine = b ? engineName(b.engine) : engineName(s.run.engine);
    return h(
      "div",
      { class: "cmp-card", dataset: { role } },
      h("span", { class: "cmp-card-role" }, title),
      h("span", { class: "cmp-card-name" }, b ? b.label : id ? runLabel(s) : "No run"),
      outcome
        ? ui.createTag({ status: outcome === "completed-with-failures" ? "warning" : outcome, text: outcome })
            .el
        : null,
      units ? h("span", { class: "cmp-card-meta", title: "Units" }, unitsLabel(units)) : null,
      engine ? h("span", { class: "cmp-card-meta" }, engine) : null,
      prov?.scriptHash
        ? h(
            "span",
            { class: "cmp-card-meta cmp-mono", title: "Script hash" },
            String(prov.scriptHash).slice(0, 10),
          )
        : null,
    );
  }

  function paintHead() {
    const b = store.get();
    const s = app.getState();
    const progress = store.progress();
    progressEl.hidden = !progress;
    if (progress)
      progressEl.replaceChildren(
        ui.createProgressBar({
          value: progress.total ? progress.done / progress.total : 0,
          label: "Pinning baseline · " + progress.label,
          detail: `${progress.done} / ${progress.total}`,
        }).el,
      );
    pinButton.update({ busy: !!progress, disabled: !s.run.id || !s.run.geometry || !!progress });
    clearButton.el.hidden = !b;
    const runs = (s.runHistory?.data ?? []).filter((r) => r.runId !== b?.runId && r.runId !== s.run.id);
    compareMenu.update({
      items: runs.slice(0, 20).map((r) => ({
        id: r.runId,
        label: runLabel(s, r.runId, null),
        detail: r.outcome ?? r.status,
      })),
    });
    compareMenu.el.hidden = !b || !runs.length;
    syncSeg.el.hidden = tabSeg.el.hidden = !b;
    if (!b) {
      head.replaceChildren();
      warnings.replaceChildren();
      empty.hidden = false;
      body.hidden = true;
      empty.replaceChildren(
        ui.createEmptyState({
          icon: "pin",
          title: "No baseline pinned",
          help: s.run.id
            ? "Pin the displayed run as the baseline, then display another run to compare displacements, histories, envelopes and scripts."
            : "Run or display an analysis, then pin it as the comparison baseline.",
          action:
            s.run.id && s.run.geometry
              ? { label: "Pin displayed run", onClick: () => void pin() }
              : undefined,
        }).el,
      );
      return;
    }
    empty.hidden = true;
    body.hidden = false;
    head.replaceChildren(
      card("baseline", "Baseline", s, b.runId, b),
      h("span", { class: "cmp-vs" }, "vs"),
      card("current", "Current", s, s.run.id),
    );
    const warns: string[] = [];
    if (s.run.id === b.runId)
      warns.push("The displayed run is the baseline. Display another run to compare.");
    const mismatch = unitMismatch(b.units, runInfo(s).units ?? unitsOf(s.view.units));
    if (mismatch.length)
      warns.push(
        `Units differ (${mismatch.join(", ")}): baseline ${unitsLabel(b.units)}, current ${unitsLabel(runInfo(s).units ?? unitsOf(s.view.units))}. Differences are not converted.`,
      );
    const g = currentGeometry();
    if (g) {
      const map = nodeMap(b, g);
      if (map.matched < g.nodeIds.length)
        warns.push(
          `${(g.nodeIds.length - map.matched).toLocaleString("en-US")} current nodes have no baseline node with the same tag.`,
        );
    }
    const bPath = b.path,
      cPath = s.run.path ?? s.run.script?.path;
    if (bPath && cPath && bPath !== cPath)
      warns.push(`Different scripts: ${bPath.split("/").pop()} and ${cPath.split("/").pop()}.`);
    warnings.replaceChildren(...warns.map((w) => h("div", { class: "cmp-warning" }, ui.icon("warning"), w)));
  }

  /* ------------------------------------------------------------------ wiring */
  function setTab(next: Tab) {
    tab = next;
    tabSeg.update({ value: next });
    for (const [k, node] of Object.entries(sections)) node.hidden = k !== next;
    save();
    invalidate();
  }

  function invalidate() {
    paintHead();
    if (!active || !store.get()) return;
    if (tab === "viewports") queueDraw();
    else if (tab === "histories") {
      ensureSeries();
      rebuildHistories();
    } else if (tab === "envelope") {
      ensureSeries();
      rebuildEnvelope();
    } else void rebuildScript();
  }

  async function pin() {
    try {
      const b = await store.pin();
      if (b)
        ui.showToast({
          tone: "info",
          title: "Baseline pinned",
          message: `${b.label}: ${b.frames.length.toLocaleString("en-US")} frames, ${b.series.length} series.`,
        });
    } catch (error) {
      ui.showToast({
        tone: "failed",
        title: "Could not pin baseline",
        message: String(error?.message ?? error),
      });
    }
  }

  d.add(
    store.subscribe(() => {
      if (!store.get()) {
        extra = new Map();
        domain = baseline = owner = null;
      }
      invalidate();
    }),
  );
  d.add(
    app.select(
      (s) => s.run.id,
      () => {
        mapCache = null;
        if (active) void app.loadRuns?.();
        invalidate();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.geometry,
      () => invalidate(),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.envelope,
      () => (tab === "envelope" ? rebuildEnvelope() : tab === "viewports" && queueDraw()),
    ),
  );
  d.add(
    app.select(
      (s) => s.plots.data,
      () => (tab === "histories" ? queueHist() : tab === "envelope" && rebuildEnvelope()),
    ),
  );
  d.add(
    app.select(
      (s) => s.runHistory.data,
      () => paintHead(),
    ),
  );
  d.add(
    app.select(
      (s) => s.view.units,
      () => invalidate(),
    ),
  );
  d.add(
    app.select(
      (s) => s.playback.mode,
      (mode) => playButton.update({ icon: mode === "playing" ? "pause" : "play" }),
    ),
  );
  d.add(app.subscribePlayhead(() => active && queueDraw()));
  d.add(app.subscribeFrameCache(() => active && tab === "viewports" && queueDraw()));
  d.add(ui.onThemeChange(() => active && invalidate()));
  const resize = new ResizeObserver(() => active && queueDraw());
  resize.observe(el);
  d.add(() => resize.disconnect());
  let histQueued = false;
  function queueHist() {
    if (histQueued) return;
    histQueued = true;
    setTimeout(() => {
      histQueued = false;
      rebuildHistories();
    }, 50);
  }

  setTab(tab);

  /* ------------------------------------------------------------------ export */
  function header(extra: Record<string, unknown> = {}) {
    const b = store.get();
    return app.exportHeader({
      context: "comparison",
      baseline: b ? `${b.label} (${b.runId})` : "none",
      "baseline units": b?.units ?? "",
      "frame matching": sync,
      ...extra,
    });
  }
  function exportCSV() {
    const b = store.get();
    if (!b) return;
    if (tab === "script") {
      const lines = (lastDiff ?? []).map(
        (op) => (op.kind === "add" ? "+" : op.kind === "del" ? "-" : " ") + op.text,
      );
      ui.download("script.diff", lines.join("\n"), "text/x-diff;charset=utf-8");
      return;
    }
    if (tab === "envelope" && lastEnvelopeRows) {
      const rows: unknown[][] = [
        ["section", "item", "baseline", "current", "delta", "delta_pct", "baseline_node", "current_node"],
      ];
      for (const r of lastEnvelopeRows.governing)
        rows.push([
          "governing",
          r.component,
          r.change.base,
          r.change.current,
          r.change.abs,
          r.change.pct ?? "",
          r.baseNode ?? "",
          r.currentNode ?? "",
        ]);
      for (const r of lastSeriesRows)
        rows.push([
          "series peak",
          r.name,
          r.change.base,
          r.change.current,
          r.change.abs,
          r.change.pct ?? "",
          "",
          "",
        ]);
      for (const r of lastEnvelopeRows.nodes)
        rows.push([
          "node " + ENVELOPE_COMPONENTS[envComponent],
          r.node,
          r.change.base,
          r.change.current,
          r.change.abs,
          r.change.pct ?? "",
          r.node,
          r.node,
        ]);
      ui.download("envelope-comparison.csv", [...header(), ui.toCSV(rows)].join("\n"));
      return;
    }
    // Histories (and viewports): every baseline series with the current run's value at each baseline x.
    const s = app.getState();
    const axis = axisOf();
    const rows: unknown[][] = [["series", axis, "baseline", "current", "delta"]];
    for (const item of b.series) {
      const bp = project(baselineRaw(item), axis);
      if (!bp.x) continue;
      const value = currentSeries(s, item.spec.id);
      let cp = null;
      if (s.run.id !== b.runId && value?.status === "ready" && value.data)
        try {
          cp = project(rawSamples(item.spec, value.data, s, null), axis);
        } catch {
          cp = null;
        }
      const back = cp?.x ? differenceSeries(bp.x, bp.y, cp.x, cp.y) : null;
      for (let i = 0; i < bp.x.length; i++) {
        const cur = back ? bp.y[i] - back[i] : NaN;
        rows.push([
          item.name,
          bp.x[i],
          bp.y[i],
          Number.isFinite(cur) ? cur : "",
          Number.isFinite(cur) ? cur - bp.y[i] : "",
        ]);
      }
    }
    ui.download("history-comparison.csv", [...header(), ui.toCSV(rows)].join("\n"));
  }
  async function exportPNG() {
    if (tab === "histories" && overlays.size) {
      const blobs = await Promise.all([...overlays.values()].map((o) => o.chart.toPNG({ scale: 2 })));
      const images = await Promise.all(blobs.map((blob) => createImageBitmap(blob)));
      const W = Math.max(...images.map((i) => i.width)),
        H = images.reduce((a, i) => a + i.height, 0);
      const canvas = h("canvas", { width: W, height: H });
      const ctx = canvas.getContext("2d");
      let y = 0;
      for (const image of images) {
        ctx.drawImage(image, 0, y);
        y += image.height;
      }
      canvas.toBlob((blob) => blob && ui.download("history-comparison.png", blob, "image/png"));
      return;
    }
    const W = views.reduce((a, v) => a + v.canvas.width, 0),
      H = Math.max(...views.map((v) => v.canvas.height));
    if (!W || !H) return;
    const canvas = h("canvas", { width: W, height: H });
    const ctx = canvas.getContext("2d");
    let x = 0;
    for (const v of views) {
      ctx.drawImage(v.canvas, x, 0);
      ctx.fillStyle = ui.cssVar("--fg", el) || "#000";
      ctx.font = `${12 * (window.devicePixelRatio || 1)}px sans-serif`;
      ctx.fillText(v.label.textContent ?? "", x + 8, 18 * (window.devicePixelRatio || 1));
      x += v.canvas.width;
    }
    canvas.toBlob((blob) => blob && ui.download("comparison.png", blob, "image/png"));
  }

  return {
    el,
    tools,
    store,
    pin,
    setTab,
    tab: () => tab,
    setActive(on: boolean) {
      active = on;
      if (on) {
        void app.loadRuns?.();
        invalidate();
      }
    },
    redraw: invalidate,
    exportCSV,
    exportPNG,
    destroy() {
      d.run();
      for (const o of overlays.values()) o.chart.destroy();
      overlays.clear();
    },
  };
}
