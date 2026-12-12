type HistoryEntry = {
  spec: Parameters<typeof rawSamples>[0];
  id: string;
  name: string;
  group: string;
  slot: number;
  color: string;
  dash: number[];
  cycle: number;
  status: string;
  error?: string;
  unsupported: boolean;
  x: Float64Array | null;
  y?: Float64Array;
  raw?: RawSamples;
  max?: number;
  min?: number;
  fmt?: (value: number) => string;
  note?: string;
  valEl?: HTMLElement | null;
  peakEls?: HTMLButtonElement[] | null;
  stale?: boolean;
};

import { storedPrecision, storedValue, datumSuffix, coverageLabel, frameValues } from "./capture.js";
// Time histories: any number of series in stacked charts by quantity (displacement, force,
// other) with a shared x axis, a series table with values at the cursor and peaks, and the
// global playhead as the cursor. Data comes from state (plots.series, plots.data); per playhead
// tick the only work is moving the chart cursors and repainting the readouts. Rows and charts
// update in place, a series keeps its last data while a refresh loads, and the y axes only grow
// during a run, so live runs and scrubbing do not flicker.
import * as ui from "../../ui/index.js";
import { isLive, displayGeometry } from "../../state/app.js";
import { nodeIndex } from "../../state/derived.js";
import { project, extremes, timeAxisInfo, frameAtTime, type RawSamples } from "./axis.js";
import {
  GROUPS,
  slotStyle,
  groupOf,
  seriesName,
  rawSamples,
  plotSelection,
  plotReactions,
  addSpecs,
  outputSpec,
  reactionComponents,
  horizontalComponents,
  shownFrame,
} from "./series.js";
import { openRecorderDialog } from "./recorder.js";

const { h } = ui;

export function createHistories(app, { prefs, savePrefs }) {
  const d = ui.disposer();
  const captured = new Map();
  const shownSeries = (s) => [...s.plots.series, ...Array.from(captured.values(), (item) => item.spec)];
  function remove(id) {
    if (!captured.delete(id)) return app.removeSeries(id);
    paintState(app.getState());
    queueRebuild();
  }
  function pin(sample) {
    const s = app.getState();
    const id = JSON.stringify([sample.field, sample.tag, sample.column]);
    const spec = {
      kind: "captured",
      id,
      name: sample.name,
      quantity: sample.quantity,
      tag: sample.tag,
      entity: sample.entity,
    };
    captured.set(id, {
      spec,
      field: sample.field,
      coverage: sample.coverage,
      dependencies: sample.dependencies,
      datum: sample.datum,
      column: sample.column,
      component: sample.component,
      raw: { times: sample.times, y: sample.y, frames: sample.frames, frameX: sample.x },
    });
    paintState(s);
    queueRebuild();
    return true;
  }
  let axis = "time",
    axisUser = false,
    axisDecided = false,
    runId = null;
  let info = { start: 0, length: 0, frames: 0, usable: false, skipped: 0, preferTime: false };
  let entries = [],
    charts = new Map(),
    slots = new Map(),
    hidden = new Set();
  let showPeaks = prefs.peaks !== false,
    hoverRow = null,
    hoverX = null,
    cursorX = null,
    lastHead = null;
  let rebuildQueued = false,
    markersQueued = false,
    liveTimer = null,
    syncing = false,
    sharedView = null;

  // ---- DOM
  const rowsEl = h("div", { class: "plots-rows", role: "table", "aria-label": "Plotted series" });
  const footEl = h("div", { class: "plots-foot" });
  const headEl = h(
    "div",
    { class: "plots-row plots-row--head", role: "row" },
    h("span", { class: "plots-c-sw" }),
    h("span", { class: "plots-c-name" }, "Series"),
    h("span", { class: "plots-c-num" }, "Cursor"),
    h("span", { class: "plots-c-num" }, "Max"),
    h("span", { class: "plots-c-num" }, "Min"),
    h("span", { class: "plots-c-x" }),
  );
  const side = h("div", { class: "plots-side" }, headEl, rowsEl, footEl);
  const chartsEl = h("div", { class: "plots-charts" });
  const noteEl = h("div", { class: "plots-axisnote", hidden: true });
  const body = h(
    "div",
    { class: "plots-hist-body" },
    side,
    h("div", { class: "plots-chartcol" }, noteEl, chartsEl),
  );
  const stateEl = h("div", { class: "plots-state", hidden: true });
  const el = h("div", { class: "plots-hist" }, body, stateEl);

  // ---- toolbar items (the panel places them)
  const addMenu = ui.createMenuButton({
    label: "Add",
    icon: "plus",
    size: "sm",
    items: [],
    onSelect: (it) => onAdd(it.id),
  });
  const axisSeg = ui.createSegmented({
    size: "sm",
    label: "X axis",
    value: axis,
    options: [
      { value: "time", label: "Time", title: "Time or static pseudo-time within the selected analyze call" },
      { value: "frame", label: "Frame", title: "Frame number: every recorded step of the current domain." },
    ],
    onChange: (v) => {
      axis = v;
      axisUser = true;
      queueRebuild();
    },
  });
  const peaksBtn = ui.createToggleButton({
    icon: "target",
    title: "Peak markers",
    size: "sm",
    pressed: showPeaks,
    onChange: (on) => {
      showPeaks = on;
      savePrefs({ peaks: on });
      queueMarkers();
    },
  });
  const resetBtn = ui.createIconButton({
    icon: "fit",
    label: "Reset zoom",
    size: "sm",
    onClick: () => resetZoom(),
  });
  const liveTag = h("span", { class: "plots-live" });
  let selectedCall = null,
    call = null;
  const callMenu = ui.createMenuButton({
    label: "Call",
    size: "sm",
    items: [],
    onSelect: (item) => {
      selectedCall = Number(item.id);
      sharedView = null;
      queueRebuild();
    },
  });
  const tools = [addMenu, axisSeg, callMenu, peaksBtn, resetBtn, liveTag];

  // ---- add actions
  function onAdd(id) {
    const g = displayGeometry(app.getState());
    if (id === "field") return app.runCommand("plots.field");
    if (id === "sel") plotSelection(app);
    else if (id.startsWith("sel:"))
      plotSelection(
        app,
        id === "sel:all" ? ["ux", "uy", "uz"].slice(0, g?.ndm === 3 ? 3 : 2) : [id.slice(4)],
      );
    else if (id === "react") plotReactions(app);
    else if (id.startsWith("react:"))
      plotReactions(app, id === "react:all" ? reactionComponents(g) : [id.slice(6)]);
    else if (id === "rec") openRecorder();
  }
  async function openRecorder(target = null) {
    const runId = app.getState().run.id;
    await app.loadFields();
    if (app.getState().run.id !== runId) return;
    openRecorderDialog(app, {
      target,
      onAdd: (picks) => {
        if (picks.some((p) => p.timeColumn === null)) axisUser = false;
        addSpecs(app, picks.map(outputSpec));
      },
    });
  }
  function menuItems(s) {
    const g = displayGeometry(s);
    const n = s.selection.nodes.size,
      comps = horizontalComponents(g);
    const all = g?.ndm === 3 ? ["ux", "uy", "uz"] : ["ux", "uy"];
    const reactions = s.run.reactions;
    const rDetail = reactions.unsupported ? "not available with this engine" : null;
    const hasRun = !s.metaError && !!s.run.id;
    return [
      {
        type: "heading",
        label: n ? `${ui.formatInt(n)} selected node${n === 1 ? "" : "s"}` : "No nodes selected",
      },
      { id: "sel", label: "Plot selection", icon: "node", detail: comps.join(", "), disabled: !n || !hasRun },
      {
        id: "sel-c",
        label: "Selection, one component",
        disabled: !n || !hasRun,
        items: [
          ...all.map((c) => ({ id: `sel:${c}`, label: c })),
          { type: "separator" },
          { id: "sel:all", label: all.join(", ") },
        ],
      },
      { type: "separator" },
      {
        id: "react",
        label: "Base reactions",
        icon: "support",
        detail: rDetail ?? (g?.ndm === 3 ? "Fx, Fy" : "Fx"),
        disabled: !hasRun || reactions.unsupported,
      },
      {
        id: "react-c",
        label: "Base reaction component",
        disabled: !hasRun || reactions.unsupported,
        items: [
          ...reactionComponents(g).map((c) => ({ id: `react:${c}`, label: `F${c.slice(1)}` })),
          { type: "separator" },
          { id: "react:all", label: "All" },
        ],
      },
      { type: "separator" },
      { id: "field", label: "Captured field or cut…", icon: "chart", disabled: !hasRun },
      { id: "rec", label: "Recorder columns…", icon: "file", disabled: !hasRun },
    ];
  }

  // ---- rebuild from state
  function queueRebuild() {
    if (rebuildQueued) return;
    rebuildQueued = true;
    requestAnimationFrame(() => {
      rebuildQueued = false;
      rebuild();
    });
  }
  function assignSlots(series) {
    const ids = new Set(series.map((x) => x.id));
    for (const id of slots.keys())
      if (!ids.has(id)) {
        slots.delete(id);
        hidden.delete(id);
      }
    const used = new Set(slots.values());
    let k = 0;
    for (const spec of series) {
      if (slots.has(spec.id)) continue;
      while (used.has(k)) k++;
      slots.set(spec.id, k++);
    }
  }
  const colorOf = (slot) => ui.cssVar(`--plot-${slotStyle(slot).color + 1}`, el) || "#888";
  // Last ready data per series, shown while a refresh of the same domain loads.
  const lastReady = new Map();
  let domainKey = null;

  const alignments = new WeakMap();
  function alignmentFor(spec, data) {
    if (spec.kind !== "output" || spec.timeColumn === null) return null;
    if (!alignments.has(data)) {
      alignments.set(data, null);
      app
        .alignOutput(spec.name, spec.timeColumn === undefined ? 0 : spec.timeColumn)
        .catch((err) => ({ reason: String(err) }))
        .then((result) => {
          alignments.set(data, result);
          queueRebuild();
        });
    }
    return alignments.get(data);
  }
  function rebuild() {
    const s = app.getState();
    if (s.run.id !== runId) {
      runId = s.run.id;
      axisUser = false;
      axisDecided = false;
      sharedView = null;
      selectedCall = null;
    }
    const nextDomain = s.run.id + ":" + s.run.firstFrame;
    if (nextDomain !== domainKey) {
      domainKey = nextDomain;
      lastReady.clear();
    }
    info = timeAxisInfo(s.run);
    if (
      !axisUser &&
      !s.plots.series.some((sp) => sp.timeColumn === null) &&
      !axisDecided &&
      info.frames >= 2
    ) {
      // Frame numbers stay monotonic when gravity ends and the transient clock resets.
      axis = !isLive(s) && info.preferTime ? "time" : "frame";
      axisDecided = true;
    }
    const noTime = s.plots.series.filter((sp) => sp.kind === "output" && sp.timeColumn === null);
    if (noTime.length && !axisUser) {
      const unaligned = noTime.some((sp) => {
        const data = s.plots.data.get(sp.id)?.data;
        return data?.xKind === "row";
      });
      axis = unaligned ? "row" : "frame";
    }
    const calls = s.run.calls.filter((c) => c.firstFrame >= s.run.firstFrame && c.firstFrame < s.run.count);
    call = calls.find((c) => c.call === selectedCall) ?? calls.at(-1);
    callMenu.update({
      label: call ? "#" + call.call + " " + call.kind : "Call",
      items: calls.map((c) => ({ id: String(c.call), label: "#" + c.call + " " + c.kind })),
    });
    callMenu.el.hidden = axis !== "time" || !calls.length;
    axisSeg.update({
      value: axis,
      options: [
        { value: "time", label: "By call" },
        { value: "frame", label: "Frame" },
        ...(s.plots.series.some((sp) => sp.kind === "output" && sp.timeColumn !== null)
          ? [{ value: "recorder", label: "Recorder time" }]
          : []),
        ...(noTime.length ? [{ value: "row", label: "Row" }] : []),
      ],
    });
    const series = shownSeries(s);
    assignSlots(series);
    const digits = s.view.digits;
    for (const id of lastReady.keys()) if (!slots.has(id)) lastReady.delete(id);
    entries = series.map((spec) => {
      const local = captured.get(spec.id);
      let value = local ? { status: "ready", data: local.raw } : s.plots.data.get(spec.id);
      if (!local) {
        if (value?.status === "ready" && value.data) lastReady.set(spec.id, value);
        else if (value?.status !== "error" && !value?.unsupported && lastReady.has(spec.id))
          value = lastReady.get(spec.id);
      }
      const slot = slots.get(spec.id);
      const style = slotStyle(slot);
      const e: HistoryEntry = {
        spec,
        id: spec.id,
        name: seriesName(spec),
        group: groupOf(spec),
        slot,
        color: colorOf(slot),
        dash: style.dash,
        cycle: style.cycle,
        status: value?.status ?? "loading",
        error: value?.error ?? null,
        unsupported: !!value?.unsupported,
        x: null,
        note: null,
      };
      if (value?.status === "ready" && value.data) {
        const raw = local?.raw ?? rawSamples(spec, value.data, s, alignmentFor(spec, value.data));
        e.raw = raw;
        const projected = axis === "time" && call && raw.frames ? sliceCall(raw, call, s.run.count) : raw;
        const coordinates =
          axis === "row"
            ? raw.rowIndices
              ? project({ ...raw, times: raw.rowIndices }, "recorder")
              : { x: null, note: "Row index applies to recorder files without time" }
            : axis === "recorder" && (spec.kind !== "output" || spec.timeColumn === null)
              ? { x: null, note: "Use By call or Frame for analysis histories" }
              : axis === "time" && call && spec.kind === "output" && !raw.frames
                ? { x: null, note: raw.reason + ". Use Recorder time." }
                : project(projected, axis === "time" && call?.kind === "static" ? "recorder" : axis);
        if (raw.rowIndices && coordinates.x)
          coordinates.note = raw.frames
            ? "Recorder rows align one to one with analysis frames"
            : "Row index · " + raw.reason;
        Object.assign(e, coordinates, { stride: raw.stride ?? 1 });
        if (e.x) {
          const { max, min } = extremes(e.y);
          e.max = max;
          e.min = min;
          const ref = Math.max(Math.abs(e.y[max]), Math.abs(e.y[min]));
          e.fmt = ui.fixedFormatter({ digits, ref: ref || 1 });
        }
      }
      return e;
    });
    syncCharts(s);
    renderRows(s);
    paintNote();
    paintCursor(true);
    queueMarkers();
  }

  function sliceCall(
    raw: RawSamples,
    selected: { firstFrame: number; endFrame?: number; kind: string },
    count: number,
  ): RawSamples {
    const start = raw.frames.findIndex((f) => f >= selected.firstFrame);
    if (start < 0) return { frames: [], times: [], y: [] };
    const end = raw.frames.findIndex((f) => f >= (selected.endFrame ?? count));
    const stop = end < 0 ? undefined : end;
    const part = {
      times: raw.times.slice(start, stop),
      y: raw.y.slice(start, stop),
      frames: raw.frames.slice(start, stop),
    };
    if (selected.kind === "static") {
      part.times = Float64Array.from(part.frames, (f) => app.getState().run.times[f]);
      if (part.times.length > 1 && part.times.every((v, i, a) => !i || v < a[i - 1]))
        for (const values of Object.values(part)) values.reverse();
    }
    return part;
  }
  function paintNote() {
    const notes = entries.filter((e) => !hidden.has(e.id) && e.note);
    noteEl.hidden = !notes.length;
    noteEl.title = noteEl.textContent = notes.map((e) => e.name + ": " + e.note).join(" · ");
  }

  function syncCharts(s) {
    const units = s.view.units;
    const groups = GROUPS.filter((g) => entries.some((e) => e.group === g.id));
    for (const [id, c] of charts)
      if (!groups.some((g) => g.id === id)) {
        c.destroy();
        charts.delete(id);
      }
    const xDomain = domain(s);
    groups.forEach((g, i) => {
      let c = charts.get(g.id);
      if (!c) {
        c = makeChart(g);
        charts.set(g.id, c);
      }
      // Reparenting a live canvas drops pointer capture while dragging.
      if (chartsEl.children[i] !== c.wrap) chartsEl.insertBefore(c.wrap, chartsEl.children[i] ?? null);
      const last = i === groups.length - 1;
      c.chart.update({
        series: entries
          .filter((e) => e.group === g.id && e.x)
          .flatMap((e) =>
            (e.segments ?? [e]).map((part, i) => ({
              id: i ? e.id + ":" + i : e.id,
              name: e.name,
              x: part.x,
              y: part.y,
              color: e.color,
              dash: e.dash.length ? e.dash : undefined,
              visible: !hidden.has(e.id),
            })),
          ),
        holdKey: holdKey(s, g.id),
        yLabel: g.title,
        yUnit: g.unit(units) || undefined,
        digits: s.view.digits,
        xDomain,
        xLabel: last
          ? axis === "row"
            ? "Row index"
            : axis === "recorder"
              ? "Recorder time"
              : axis === "time"
                ? call?.kind === "static"
                  ? "t* (static)"
                  : "Time"
                : "Frame"
          : undefined,
        xUnit:
          last && (axis === "recorder" || (axis === "time" && call?.kind !== "static"))
            ? units.time || undefined
            : undefined,
        xTickLabels: last,
        label: `${g.title} against ${axis}`,
      });
      c.wrap.dataset.last = last ? "1" : "0";
    });
    lastDomain = xDomain;
    chartsEl.hidden = !groups.length;
    if (sharedView)
      for (const c of charts.values()) c.chart.setView({ x0: sharedView.x0, x1: sharedView.x1 });
  }

  // Charts keep their y range while the data only grows: same run, domain, axis, call, units
  // and visible series. Any of those changing refits the axis.
  function holdKey(s, group) {
    const ids = entries
      .filter((e) => e.group === group && e.x && !hidden.has(e.id))
      .map((e) => e.id)
      .join(",");
    return [domainKey, axis, axis === "time" ? call?.call : null, JSON.stringify(s.view.units), ids].join(
      "|",
    );
  }
  // The x range covers the run so far (the live edge included) and every plotted sample.
  function domain(s) {
    let x0 = Infinity,
      x1 = -Infinity;
    for (const e of entries)
      if (e.x?.length && !hidden.has(e.id)) {
        x0 = Math.min(x0, e.x[0]);
        x1 = Math.max(x1, e.x[e.x.length - 1]);
      }
    if (!entries.some((e) => e.x?.length)) return null;
    if (axis === "frame" && s.run.count > s.run.firstFrame) {
      x0 = Math.min(x0, 1);
      x1 = Math.max(x1, s.run.count - s.run.firstFrame);
    }
    // While a run streams, round the live edge up to a tick step so the axis rescales in
    // occasional jumps instead of every frame.
    if (isLive(s) && x1 > x0) {
      const { step } = ui.niceTicks(x0, x1, 5);
      if (step > 0) x1 = Math.ceil(x1 / step - 1e-9) * step;
    }

    return x1 > x0 ? [x0, x1] : null;
  }
  let lastDomain = null;
  function syncDomain(s) {
    const xDomain = domain(s);
    if (xDomain?.[0] === lastDomain?.[0] && xDomain?.[1] === lastDomain?.[1]) return;
    lastDomain = xDomain;
    for (const c of charts.values()) c.chart.update({ xDomain });
    queueMarkers();
  }

  function makeChart(g) {
    const wrap = h("div", { class: "plots-chart" });
    const entry = {
      id: g.id,
      wrap,
      chart: null,
      natural: 0,
      minLeft: 0,
      destroy() {
        entry.chart.destroy();
        wrap.remove();
      },
    };
    entry.chart = ui.createChart({
      legend: false,
      yIncludeZero: true,
      series: [],
      onCursor: (x, phase) => seek(x, phase),
      onHover: (x) => {
        hoverX = x;
        paintReadout();
        paintFootText();
      },
      onView: (v) => shareView(entry.chart, v),
      onLayout: ({ natural }) => {
        if (natural !== entry.natural) {
          entry.natural = natural;
          alignCharts();
        }
      },
    });
    wrap.append(entry.chart.el);
    return entry;
  }
  function shareView(source, v) {
    if (syncing) return;
    syncing = true;
    try {
      sharedView = v ? { x0: v.x0, x1: v.x1 } : null;
      for (const c of charts.values()) {
        if (c.chart === source) continue;
        if (v) c.chart.setView({ x0: v.x0, x1: v.x1 });
        else c.chart.resetView();
      }
    } finally {
      syncing = false;
    }
    queueMarkers();
  }
  function resetZoom() {
    sharedView = null;
    syncing = true;
    try {
      for (const c of charts.values()) c.chart.resetView();
    } finally {
      syncing = false;
    }
    queueMarkers();
  }

  // ---- series table
  // Rows are keyed by series id and rebuilt only when what they show changes, so live refreshes
  // and new data leave unchanged rows (and their hover, focus and tooltips) alone.
  const rowCache = new Map();
  function rowSignature(e, s, off) {
    const head = [off, e.color, e.cycle, e.name, coverageLabel(captured.get(e.id)?.coverage), describe(e, s)];
    if (e.x) return JSON.stringify([...head, true]);
    return JSON.stringify([...head, rowMessage(e, s), e.status]);
  }
  function rowMessage(e, s) {
    const g = displayGeometry(s);
    const gone = e.spec.kind === "node" && g && !nodeIndex(g).has(e.spec.tag);
    return e.unsupported
      ? "Not available with this engine"
      : gone && e.status === "error"
        ? `Node ${e.spec.tag} is not in this domain`
        : e.status === "error"
          ? (e.error ?? "Could not load")
          : e.status === "ready"
            ? (e.note ?? "No data")
            : e.status === "idle"
              ? "Waiting for frames"
              : "Loading…";
  }
  function renderRows(s) {
    const keep = new Set();
    let at = rowsEl.firstChild;
    for (const e of entries) {
      const off = hidden.has(e.id);
      const sig = rowSignature(e, s, off);
      let cached = rowCache.get(e.id);
      if (!cached || cached.sig !== sig) {
        const row = buildRow(e, s, off);
        if (cached) {
          if (at === cached.row) at = row;
          cached.row.replaceWith(row);
        }
        cached = { sig, row, valEl: e.valEl, peaks: e.peakEls };
        rowCache.set(e.id, cached);
      }
      e.valEl = cached.valEl;
      e.stale = cached.stale;
      cached.entry = e;
      if (e.x && cached.peaks) {
        paintPeak(cached.peaks[0], e, "max");
        paintPeak(cached.peaks[1], e, "min");
      }
      keep.add(e.id);
      if (cached.row !== at) rowsEl.insertBefore(cached.row, at);
      else at = at.nextSibling;
    }
    for (const [id, cached] of rowCache)
      if (!keep.has(id)) {
        cached.row.remove();
        rowCache.delete(id);
      }
    const n = entries.length;
    const label = n ? `Series (${ui.formatInt(n)})` : "Series";
    const nameHead = headEl.querySelector(".plots-c-name");
    if (nameHead.textContent !== label) nameHead.textContent = label;
  }
  function buildRow(e, s, off) {
    const sw = h("button", {
      type: "button",
      class: ui.cx("plots-c-sw", "plots-swatch", { "is-off": off }),
      "aria-pressed": off ? "false" : "true",
      "aria-label": `${off ? "Show" : "Hide"} ${e.name}`,
      dataset: { dash: String(e.cycle) },
      onClick: () => {
        hidden.has(e.id) ? hidden.delete(e.id) : hidden.add(e.id);
        rebuild();
      },
    });
    sw.style.setProperty("--sw", e.color);
    ui.setTip(sw, off ? "Show" : "Hide");
    const name = h(
      "span",
      { class: "plots-c-name", title: describe(e, s) },
      [e.name, coverageLabel(captured.get(e.id)?.coverage)].filter(Boolean).join(" · "),
    );
    const removeButton = ui.createIconButton({
      icon: "x",
      label: `Remove ${e.name}`,
      size: "sm",
      onClick: () => remove(e.id),
    });
    const row = h(
      "div",
      {
        class: ui.cx("plots-row", {
          "is-off": off,
          "plots-cut-row": captured.get(e.id)?.field.startsWith("cut/"),
        }),
        role: "row",
        dataset: { id: e.id },
      },
      sw,
      name,
    );
    e.valEl = null;
    e.peakEls = null;
    e.stale = undefined;
    if (e.x) {
      e.valEl = h("span", { class: "plots-c-num plots-num" });
      e.peakEls = [peakCell(e.id, "max"), peakCell(e.id, "min")];
      row.append(e.valEl, ...e.peakEls);
    } else {
      const msg = rowMessage(e, s);
      const tone = e.unsupported ? "is-na" : e.status === "error" ? "is-error" : "is-muted";
      row.append(
        h(
          "span",
          { class: ui.cx("plots-c-msg", tone), title: msg },
          e.status === "loading" ? ui.createSpinner({ size: 10 }).el : null,
          msg,
        ),
      );
    }
    row.append(h("span", { class: "plots-c-x" }, removeButton.el));
    row.addEventListener("pointerenter", () => {
      hoverRow = e.id;
      queueMarkers();
    });
    row.addEventListener("pointerleave", () => {
      if (hoverRow === e.id) {
        hoverRow = null;
        queueMarkers();
      }
    });
    return row;
  }
  // Peak cells stay in place and repaint from the row's current entry.
  function peakCell(id, which) {
    const b = h("button", { type: "button", class: "plots-c-num plots-num plots-peak" });
    b.addEventListener("click", () => {
      const e = rowCache.get(id)?.entry;
      const frame = e?.x ? frameOf(e, e[which]) : -1;
      if (frame >= 0) {
        if (e.spec.kind === "captured" && e.spec.entity)
          app.setSelection({ kind: e.spec.entity, tag: e.spec.tag });
        app.seekFrame(frame);
      }
    });
    return b;
  }
  function paintPeak(b, e, which) {
    const i = e[which];
    const text = e.fmt(e.y[i]);
    if (b.textContent === text && b.dataset.at === String(i)) return;
    b.textContent = text;
    b.dataset.at = String(i);
    const frame = frameOf(e, i);
    const address = app.frameAddress(frame);
    ui.setTip(
      b,
      `${which === "max" ? "Maximum" : "Minimum"} ${ui.formatNumber(e.y[i], { digits: app.getState().view.digits })} at ` +
        (address
          ? address.label + ", frame " + address.frame
          : (e.spec.timeColumn === null ? "row " : "recorder time ") + ui.formatNumber(e.times[i])),
    );
    b.disabled = frame < 0;
  }
  function frameOf(e, i) {
    if (e.frames) return e.frames[i];
    return -1;
  }
  function describe(e, s) {
    const sp = e.spec;
    if (sp.kind === "captured") return sp.name;
    if (sp.kind === "node")
      return `Node ${sp.tag}, displacement ${sp.component}${s.view.units.length ? ` (${s.view.units.length})` : ""}`;
    if (sp.kind === "reaction") {
      const nodes = s.run.reactions.data?.nodes?.length;
      return `Sum of ${sp.component.toUpperCase()} reactions${nodes ? ` at ${ui.formatInt(nodes)} fixed nodes` : " at the fixed nodes"}`;
    }
    const strideNote = e.stride > 1 ? `, every ${e.stride}th row` : "";
    return sp.timeColumn === null
      ? sp.name +
          ", column " +
          sp.column +
          " · " +
          (e.raw?.frames ? "aligned to analysis frames" : "row index") +
          strideNote
      : `${sp.name}, column ${sp.column} against column ${sp.timeColumn ?? 0}${strideNote}`;
  }

  // ---- cursor and readout (per playhead tick: O(series))
  function cursorFor(head) {
    const s = app.getState();
    // Place the cursor on the frame actually on screen (head.shownFrame), falling back to the
    // buffering target, so the time-history cursor stays locked to the model during playback.
    const f = head && head.shownFrame >= s.run.firstFrame ? head.shownFrame : head?.frame;
    if (axis === "row" || axis === "recorder" || !head || f < s.run.firstFrame || f < 0) return null;
    if (axis === "frame") return shownFrame(f, s.run.firstFrame);
    return call && f >= call.firstFrame && (call.rc == null || f < (call.endFrame ?? s.run.count))
      ? s.run.times[f]
      : null;
  }
  function paintCursor(force) {
    const x = cursorFor(lastHead);
    if (!force && x === cursorX) return;
    cursorX = x;
    for (const c of charts.values()) c.chart.setCursor(x);
    paintReadout();
    paintFootText();
  }
  function paintReadout() {
    const at = hoverX ?? cursorX,
      live = isLive(app.getState());
    for (const e of entries) {
      if (!e.valEl) continue;
      let v = at == null ? null : ui.valueAt(e, at),
        stale = false;
      // While a run streams, histories refresh about once a second and the cursor can sit past
      // the last sample. Mark the missing value until the history catches up.
      if (at != null && e.x?.length && at > e.x[e.x.length - 1] && live) {
        v = e.y[e.x.length - 1];
        stale = true;
      }
      let ambiguous = false;
      if (at != null && e.segments) {
        const parts = e.segments.filter((part) => at >= part.x[0] && at <= part.x.at(-1));
        ambiguous = parts.length > 1;
        v = parts.length === 1 ? ui.valueAt(parts[0], at) : null;
      }
      const text = ambiguous ? "Multiple samples" : v == null ? "–" : e.fmt(v);
      if (e.valEl.textContent !== text) e.valEl.textContent = text;
      if (e.stale !== stale) {
        e.stale = stale;
        const cached = rowCache.get(e.id);
        if (cached) cached.stale = stale;
        e.valEl.classList.toggle("is-stale", stale);
        e.valEl.title = stale ? "Last loaded sample; the history is catching up to the cursor" : "";
      }
    }
  }
  function paintFootText() {
    const s = app.getState();
    const t = s.view.units.time;
    let text;
    if (hoverX != null) {
      text =
        axis === "row"
          ? "Hover · row " + ui.formatInt(Math.round(hoverX))
          : axis === "time" && call?.kind === "static"
            ? "Hover · t* (static) " + ui.formatNumber(hoverX, { digits: app.getState().view.digits })
            : axis === "frame"
              ? `Hover · frame ${ui.formatInt(Math.round(hoverX))}`
              : `Hover · t ${ui.formatNumber(hoverX, { digits: app.getState().view.digits })}${t ? ` ${t}` : ""}`;
    } else if (axis === "row") text = "Row index · hover to read a row";
    else if (lastHead && lastHead.frame >= 0) {
      const address = app.frameAddress(lastHead.frame);
      text = address ? "Cursor · frame " + address.frame + " · " + address.label : "Cursor · no frame";
    } else text = "Cursor · no frame";
    if (footEl.textContent !== text) footEl.textContent = text;
  }
  function seek(x, phase) {
    if (axis === "row" || axis === "recorder" || x == null || phase === "end") return;
    const s = app.getState();
    if (axis === "frame") app.seekFrame(Math.round(x) - 1 + s.run.firstFrame);
    else if (call?.kind === "static") {
      let nearest = call.firstFrame;
      for (let f = nearest + 1; f < (call.endFrame ?? s.run.count); f++)
        if (Math.abs(s.run.times[f] - x) < Math.abs(s.run.times[nearest] - x)) nearest = f;
      app.seekFrame(nearest);
    } else {
      const f = frameAtTime(s.run.times, call?.firstFrame ?? info.start, call?.endFrame ?? s.run.count, x);
      if (f >= 0) app.seekFrame(f);
    }
  }

  // ---- peak markers, drawn by the kit chart's marker layer
  function queueMarkers() {
    if (markersQueued) return;
    markersQueued = true;
    requestAnimationFrame(() => {
      markersQueued = false;
      drawMarkers();
    });
  }
  function drawMarkers() {
    for (const c of charts.values()) {
      const list = showPeaks ? entries.filter((e) => e.group === c.id && e.x && !hidden.has(e.id)) : [];
      const labels = list.length <= 2 || hoverRow != null;
      const markers = [];
      for (const e of list) {
        for (const which of ["max", "min"]) {
          const i = e[which];
          if (i == null || (which === "min" && i === e.max)) continue;
          markers.push({
            x: e.x[i],
            y: e.y[i],
            color: e.color,
            dir: which === "max" ? "up" : "down",
            label: labels && (hoverRow == null || hoverRow === e.id) ? e.fmt(e.y[i]).trim() : undefined,
          });
        }
      }
      c.chart.update({ markers });
    }
  }
  // Stacked charts share x pixels as well as x values: every plot area starts at the widest
  // natural left margin among them.
  function alignCharts() {
    let widest = 0;
    for (const c of charts.values()) widest = Math.max(widest, c.natural ?? 0);
    for (const c of charts.values())
      if (c.chart.margins().l !== widest || c.minLeft !== widest) {
        c.minLeft = widest;
        c.chart.update({ minLeft: widest });
      }
  }

  // ---- states
  function paintState(s) {
    const hasRun = !!s.run.id,
      frames = s.run.count > s.run.firstFrame;
    let state = null;
    if (!s.script && !hasRun)
      state = {
        icon: "chart",
        title: "No script open",
        help: "Open a script and run it to plot histories.",
        action: s.metaError
          ? undefined
          : { label: "Open script…", icon: "folder-open", onClick: () => app.runCommand("app.open") },
      };
    else if (!hasRun)
      state = {
        icon: "chart",
        title: "No run yet",
        help: "Run the script to plot node displacements, base reactions and recorder columns over time.",
        action: s.metaError
          ? undefined
          : {
              label: "Run",
              icon: "play",
              shortcut: "Mod+Enter",
              onClick: () => void app.runCommand("app.run"),
            },
      };
    else if (!frames && ["failed", "cancelled"].includes(s.run.status) && !shownSeries(s).length)
      state = {
        icon: "error",
        tone: "failed",
        title:
          s.run.status === "failed"
            ? "The run failed before any results"
            : "The run was cancelled before any results",
        help: s.run.error ?? "No frames were recorded.",
      };
    else if (!shownSeries(s).length) state = "empty";
    body.hidden = !!state;
    stateEl.hidden = !state;
    for (const t of [axisSeg, peaksBtn, resetBtn]) t.el.hidden = !!state;
    if (!state) return;
    if (state !== "empty") state.compact = true;
    if (state === "empty") {
      const n = s.selection.nodes.size;
      const empty = ui.createEmptyState({
        icon: "chart",
        title: "Nothing plotted",
        compact: true,
        help: "Plot node displacements, summed base reactions or recorder file columns.",
      });
      const actions = h(
        "div",
        { class: "plots-state-actions" },
        ui.createButton({
          label: n ? `Plot ${ui.formatInt(n)} selected node${n === 1 ? "" : "s"}` : "Plot selected nodes",
          icon: "node",
          disabled: !n || !!s.metaError,
          title: n ? null : "Select nodes in the viewport, the tree or the node table first",
          onClick: () => plotSelection(app),
        }).el,
        ui.createButton({
          label: s.run.reactions.unsupported ? "Base reactions: not available" : "Base reactions",
          icon: "support",
          disabled: !!s.metaError || s.run.reactions.unsupported,
          onClick: () => plotReactions(app),
        }).el,
        ui.createButton({
          label: "Recorder columns…",
          icon: "file",
          disabled: !!s.metaError,
          onClick: () => openRecorder(),
        }).el,
      );
      empty.el.append(actions);
      ui.clear(stateEl, empty.el);
    } else ui.clear(stateEl, ui.createEmptyState(state).el);
  }

  function paintLive(s) {
    const st = s.run.status;
    const map = {
      running: ["running", "Live"],
      starting: ["running", "Live"],
      cancelled: ["cancelled", "Partial"],
      failed: ["failed", "Failed · partial"],
    };
    const m = s.run.id && map[st];
    ui.clear(liveTag, m ? ui.createTag({ status: m[0], text: m[1] }).el : null);
  }

  // ---- live growth of recorder series (node histories and reactions refresh through state)
  async function refreshCaptured() {
    const state = app.getState();
    for (const [id, item] of captured) {
      if (item.pending) continue;
      const cut = item.field.startsWith("cut/");
      const expected = cut
        ? state.run.count - state.run.firstFrame
        : state.fields.manifest.data?.fields.find((f) => f.id === item.field)?.count;
      if (!expected || expected <= item.raw.frames.length) continue;
      item.pending = true;
      try {
        if (cut) {
          await app.loadCut(item.field.slice(4), true);
          continue;
        }
        const res = await app.loadFieldHistory(item.field, item.spec.tag, true);
        if (captured.get(id) !== item || !res?.data) continue;
        const data = res.data,
          k = item.column;
        const frames = data.frames;
        if (frames.length <= item.raw.frames.length) continue;
        const sign = item.field === "memberForce" && item.component.startsWith("i:") ? -1 : 1;
        item.raw = {
          frames,
          times: data.times,
          frameX: Array.from<number, number>(frames, (f) => f - state.run.firstFrame + 1),
          y: Array.from(frames, (_, i) => sign * data.values[i * data.width + k]),
        };
        queueRebuild();
      } finally {
        item.pending = false;
      }
    }
  }
  function syncLiveTimer(live) {
    if (live && !liveTimer)
      liveTimer = setInterval(() => {
        void refreshCaptured();
        for (const spec of app.getState().plots.series)
          if (spec.kind === "output") void app.loadSeries(spec.id, true);
      }, 2000);
    if (!live && liveTimer) {
      clearInterval(liveTimer);
      liveTimer = null;
    }
  }

  // ---- load missing data (after a new run or a new domain the specs stay but data is cleared)
  function ensureData(s) {
    if (!s.run.id || s.run.count <= s.run.firstFrame) return;
    for (const spec of s.plots.series) if (!s.plots.data.has(spec.id)) void app.loadSeries(spec.id);
  }

  function syncCuts(state) {
    for (const [id, item] of captured) {
      if (!item.field.startsWith("cut/")) continue;
      const cutId = item.field.slice(4),
        result = app.cutResultant(cutId);
      if (!result) {
        captured.delete(id);
        continue;
      }
      const rows = result.history ?? [],
        k = item.column;
      const cut = state.engineering.cuts.find((c) => c.id === cutId);
      item.dependencies = result.dependencies ?? item.dependencies;
      item.datum = result.datum;
      item.coverage = result.coverage;
      item.spec.name =
        cut.name +
        " · " +
        item.component +
        (result.datum ? " about (" + result.datum.point.join(", ") + ")" : "");
      item.raw = {
        frames: rows.map((r) => r.frame),
        frameX: rows.map((r) => r.frame - state.run.firstFrame + 1),
        times: rows.map((r) => r.time),
        y: rows.map((r) => (k < 3 ? r.force : r.moment)[k % 3]),
      };
    }
    queueRebuild();
  }
  d.add(
    app.select(
      (s) => s.engineering.cutHistories,
      (_, s) => syncCuts(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.engineering.cuts,
      (_, s) => syncCuts(s),
    ),
  );
  // ---- subscriptions
  d.add(
    app.select(
      (s) => s.plots.series,
      (_, s) => {
        ensureData(s);
        queueRebuild();
        paintState(s);
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.plots.data,
      (_, s) => {
        ensureData(s);
        queueRebuild();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.metaError,
      (_, s) => {
        addMenu.update({ items: menuItems(s) });
        paintState(s);
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.outputs.reads,
      () => queueRebuild(),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.count,
      () => {
        const s = app.getState();
        // Axis info changes only with the frame count; refresh the note and default without redrawing data.
        const next = timeAxisInfo(s.run);
        if (next.start !== info.start || next.usable !== info.usable || !axisDecided) queueRebuild();
        else {
          info = next;
          paintNote();
          syncDomain(s);
        }
        ensureData(s);
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.firstFrame,
      (_, s) => {
        captured.clear();
        paintState(s);
        queueRebuild();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.view.units,
      () => queueRebuild(),
    ),
  );
  d.add(
    app.select(
      (s) => s.fields.manifest,
      (_, s) => {
        if (!isLive(s)) void refreshCaptured();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.view.digits,
      () => queueRebuild(),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.id,
      (_, s) => {
        captured.clear();
        paintState(s);
        queueRebuild();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.status,
      (_, s) => {
        paintLive(s);
        paintState(s);
        syncLiveTimer(isLive(s));
        queueRebuild();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.script,
      (_, s) => paintState(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.count > s.run.firstFrame,
      (_, s) => paintState(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.reactions,
      (_, s) => {
        addMenu.update({ items: menuItems(s) });
        paintState(s);
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.selection.nodes,
      (_, s) => {
        addMenu.update({ items: menuItems(s) });
        paintState(s);
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.geometry,
      (_, s) => addMenu.update({ items: menuItems(s) }),
    ),
  );
  d.add(
    app.subscribePlayhead((head) => {
      lastHead = head;
      paintCursor(false);
    }),
  );
  d.add(ui.onThemeChange(() => requestAnimationFrame(() => rebuild())));
  d.add(() => syncLiveTimer(false));
  d.add(() => {
    for (const c of charts.values()) c.destroy();
  });

  // ---- export
  function csv() {
    const s = app.getState();
    const list = entries.filter((e) => e.raw && !hidden.has(e.id));
    if (!list.length) return null;
    const addresses = list.some((e) => !e.raw.rowIndices || e.raw.frames);
    const hasRows = list.some((e) => e.raw.rowIndices);
    const abscissa = list.some((e) => e.spec.kind === "output" && !e.raw.rowIndices) || !hasRows;
    const rows = [
      [
        "series",
        ...(addresses ? Object.keys(app.exportColumns(null)) : []),
        ...(hasRows ? ["row index"] : []),
        ...(abscissa ? ["recorder abscissa"] : []),
        "value",
        "unit",
      ],
    ];
    for (const e of list) {
      const raw = e.raw,
        recorder = e.spec.kind === "output";
      const unit = GROUPS.find((group) => group.id === e.group).unit(s.view.units);
      for (let i = 0; i < raw.y.length; i++) {
        rows.push([
          e.name,
          ...(addresses ? frameValues(app.exportColumns(raw.frames?.[i])) : []),
          ...(hasRows ? [raw.rowIndices?.[i]] : []),
          ...(abscissa ? [recorder && !raw.rowIndices ? raw.times[i] : null] : []),
          captured.has(e.id) ? storedValue(raw.y[i]) : raw.y[i],
          unit,
        ]);
      }
    }
    const cuts = list
      .map((e) => captured.get(e.id)?.field)
      .filter((f) => f?.startsWith("cut/"))
      .map((f) => s.engineering.cuts.find((c) => c.id === f.slice(4)))
      .filter(Boolean);
    const fields = new Set(
      list.flatMap((e) => {
        const f = captured.get(e.id)?.field;
        if (f) return captured.get(e.id).dependencies ?? [f];
        return e.spec.kind === "node"
          ? ["nodeDisplacement"]
          : e.spec.kind === "reaction"
            ? ["supportReaction"]
            : [];
      }),
    );
    return [
      ...app.exportHeader({
        fields: [...fields],
        ...(hasRows && {
          "recorder alignment": Object.fromEntries(
            list
              .filter((e) => e.raw.rowIndices)
              .map((e) => [e.spec.name, e.raw.frames ? "one row per analysis frame" : "row index"]),
          ),
        }),
        ...(list.some((e) => captured.has(e.id)) && { "stored precision": storedPrecision }),
        ...(cuts.length && {
          cuts: cuts.map((c) => ({
            name: c.name,
            definition: c.definition,
            datum: app.cutResultant(c.id)?.datum,
          })),
        }),
      }),
      ui.toCSV(rows),
    ].join("\n");
  }
  function fileBase() {
    const datums = new Set(
      entries.filter((e) => e.raw && !hidden.has(e.id)).map((e) => datumSuffix(captured.get(e.id)?.datum)),
    );
    const visible = entries.filter((e) => e.raw && !hidden.has(e.id));
    const range =
      visible.length && visible.every((e) => e.raw.rowIndices && !e.raw.frames)
        ? "rows1-" + Math.max(...visible.map((e) => e.raw.rowIndices.at(-1) ?? 0))
        : "frames1-" + (app.getState().run.count - app.getState().run.firstFrame);
    return app.exportStem("histories-" + range + [...datums].join(""));
  }
  async function png() {
    const list = [...charts.values()].filter((c) => c.wrap.isConnected);
    if (!list.length) return null;
    const scale = 2,
      blobs = [];
    for (const c of list) {
      const blob = await c.chart.toPNG({ scale });
      blobs.push({ img: await createImageBitmap(blob) });
    }
    const W = Math.max(...blobs.map((b) => b.img.width));
    const H = blobs.reduce((a, b) => a + b.img.height, 0);
    const cv = document.createElement("canvas");
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext("2d");
    ctx.fillStyle = ui.cssVar("--plot-bg", el) || "#fff";
    ctx.fillRect(0, 0, W, H);
    let y = 0;
    for (const { img } of blobs) {
      ctx.drawImage(img, 0, y);
      y += img.height;
    }
    return new Promise<Blob | null>((res) => cv.toBlob(res, "image/png"));
  }

  return {
    el,
    tools,
    pin,
    hasData: () => entries.some((e) => e.x),
    exportCSV() {
      const text = csv();
      if (!text) {
        ui.showToast({ tone: "info", title: "Nothing to export", message: "Plot a series first." });
        return;
      }
      ui.download(`${fileBase()}.csv`, text);
    },
    async exportPNG() {
      const name = fileBase();
      const blob = await png();
      if (!blob) {
        ui.showToast({ tone: "info", title: "Nothing to export", message: "Plot a series first." });
        return;
      }
      ui.download(`${name}.png`, blob);
    },
    resetZoom,
    clear: () => {
      for (const spec of shownSeries(app.getState())) remove(spec.id);
    },
    setAxis(v) {
      axis = v;
      axisUser = true;
      queueRebuild();
    },
    axis: () => axis,
    togglePeaks() {
      peaksBtn.update({ pressed: !showPeaks });
      showPeaks = !showPeaks;
      savePrefs({ peaks: showPeaks });
      queueMarkers();
    },
    openRecorder,
    redraw: () => {
      for (const c of charts.values()) c.chart.redraw();
      queueMarkers();
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}
