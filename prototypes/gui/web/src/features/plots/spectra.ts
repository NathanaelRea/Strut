import { motionAxisLabel } from "../../state/monitor.js";
// Frequency-domain view of a plotted history: the Fourier amplitude spectrum or elastic
// response spectra (Sd, PSv, PSa) of the series treated as a ground acceleration. A pinned
// baseline's copy of the same series is overlaid when there is one.
import * as ui from "../../ui/index.js";
import { project, type RawSamples } from "./axis.js";
import { GROUPS, groupOf, rawSamples, seriesName } from "./series.js";
import { baselineStore, runInfo } from "./baseline.js";
import { unitsOf } from "./compare-math.js";
import { amplitudeSpectrum, defaultPeriods, responseSpectrum } from "./spectral.js";

const { h } = ui;
type Mode = "fourier" | "response";
type Ordinate = "psa" | "psv" | "sd";

export function createSpectra(app, { prefs, savePrefs }) {
  const d = ui.disposer();
  const store = baselineStore(app);
  const own = prefs.spectra ?? {};
  let mode: Mode = own.mode === "response" ? "response" : "fourier";
  let ordinate: Ordinate = ["psa", "psv", "sd"].includes(own.ordinate) ? own.ordinate : "psa";
  let damping = Number.isFinite(own.damping) ? own.damping : 5;
  let tMax = Number.isFinite(own.tMax) && own.tMax > 0 ? own.tMax : 4;
  let windowKind: "none" | "hann" = own.window === "hann" ? "hann" : "none";
  let source: string | null = own.source ?? null;
  let overlay = own.overlay !== false;
  let active = false;
  const save = () =>
    savePrefs({ spectra: { mode, ordinate, damping, tMax, window: windowKind, source, overlay } });

  const sourceSelect = ui.createSelect({
    size: "sm",
    label: "Series",
    width: 200,
    options: [],
    placeholder: "Plot a history first",
    onChange: (v) => {
      source = v as string;
      save();
      recompute();
    },
  });
  const modeSeg = ui.createSegmented({
    size: "sm",
    label: "Spectrum",
    value: mode,
    options: [
      { value: "fourier", label: "Fourier", title: "Single-sided Fourier amplitude spectrum" },
      {
        value: "response",
        label: "Response",
        title: "Elastic SDOF response spectrum of the series as ground acceleration",
      },
    ],
    onChange: (v) => {
      mode = v as Mode;
      save();
      paintTools();
      recompute();
    },
  });
  const ordinateSelect = ui.createSelect({
    size: "sm",
    label: "Ordinate",
    value: ordinate,
    options: [
      { value: "psa", label: "PSa" },
      { value: "psv", label: "PSv" },
      { value: "sd", label: "Sd" },
    ],
    onChange: (v) => {
      ordinate = v as Ordinate;
      save();
      recompute();
    },
  });
  const dampingField = ui.createNumberField({
    value: damping,
    min: 0,
    max: 50,
    step: 0.5,
    prefix: "ζ",
    unit: "%",
    width: 84,
    size: "sm",
    label: "Damping ratio",
    onChange: (v) => {
      damping = Math.min(50, Math.max(0, v));
      save();
      recompute();
    },
  });
  const tMaxField = ui.createNumberField({
    value: tMax,
    min: 0.1,
    step: 0.5,
    prefix: "Tmax",
    width: 96,
    size: "sm",
    label: "Longest period",
    onChange: (v) => {
      if (v > 0) tMax = v;
      save();
      recompute();
    },
  });
  const windowSelect = ui.createSelect({
    size: "sm",
    label: "Window",
    value: windowKind,
    options: [
      { value: "none", label: "No window" },
      { value: "hann", label: "Hann" },
    ],
    onChange: (v) => {
      windowKind = v as "none" | "hann";
      save();
      recompute();
    },
  });
  const overlayBox = ui.createCheckbox({
    label: "Baseline",
    checked: overlay,
    onChange: (on) => {
      overlay = on;
      save();
      recompute();
    },
  });
  const tools = [sourceSelect, modeSeg, ordinateSelect, dampingField, tMaxField, windowSelect, overlayBox];
  function paintTools() {
    modeSeg.update({ value: mode });
    const response = mode === "response";
    ordinateSelect.el.hidden = dampingField.el.hidden = tMaxField.el.hidden = !response;
    windowSelect.el.hidden = response;
    overlayBox.el.hidden = !store.get();
  }

  const info = h("div", { class: "spec-info" });
  const chart = ui.createChart({ series: [], legend: true, yIncludeZero: true });
  const empty = h("div", { class: "spec-empty" });
  const el = h("div", { class: "plots-spectra", hidden: true }, info, chart.el, empty);

  type Result = { name: string; x: Float64Array; y: Float64Array; note: string };
  let results: Result[] = [];

  function timeRaw(spec, s): RawSamples | null {
    const value = s.plots.data.get(spec.id);
    if (value?.status !== "ready" || !value.data) return null;
    try {
      return rawSamples(spec, value.data, s, null);
    } catch {
      return null;
    }
  }

  function analyse(name: string, raw: RawSamples, color?: string, dash?: number[]) {
    const p = project(raw, spec?.kind === "output" ? "recorder" : "time");
    if (!p.x || p.x.length < 4) return { error: `${name}: ${p.note ?? "too few samples on the time axis"}` };
    if (mode === "fourier") {
      const sp = amplitudeSpectrum(p.x, p.y, { window: windowKind });
      if (!sp) return { error: `${name}: needs at least four increasing time samples` };
      return {
        series: { id: name, name, x: sp.freq, y: sp.amp, color, dash },
        result: { name, x: sp.freq, y: sp.amp, note: "" },
        text:
          `${name}: Δt ${ui.formatNumber(sp.dt)}, ${sp.samples.toLocaleString("en-US")} samples` +
          (sp.resampled ? " (resampled to uniform)" : "") +
          `, Nyquist ${ui.formatNumber(sp.nyquist)} ${freqUnit}` +
          (Number.isFinite(sp.dominant)
            ? `, dominant ${ui.formatNumber(sp.dominant)} ${freqUnit} (T ${ui.formatNumber(1 / sp.dominant)})`
            : ""),
      };
    }
    const rs = responseSpectrum(p.x, p.y, { damping: damping / 100, periods: defaultPeriods(tMax) });
    if (!rs) return { error: `${name}: needs at least four increasing time samples` };
    const y = rs[ordinate];
    let at = 0;
    for (let i = 1; i < y.length; i++) if (y[i] > y[at]) at = i;
    return {
      series: { id: name, name, x: rs.periods, y, color, dash },
      result: { name, x: rs.periods, y, note: "" },
      text:
        `${name}: peak ${ordinate.toUpperCase()} ${ui.formatNumber(y[at])} at T ${ui.formatNumber(rs.periods[at])}` +
        `, PGA ${ui.formatNumber(rs.peakInput)}` +
        (rs.resampled ? " (resampled to uniform Δt)" : ""),
    };
  }

  let spec = null;
  let freqUnit = "Hz";
  function recompute() {
    if (!active) return;
    const s = app.getState();
    const b = store.get();
    const motions = app.inputMotions();
    const inputs = motions
      .filter((motion) => motion.times.length >= 4)
      .map((motion) => ({
        id: "motion:" + motion.axis,
        kind: "captured",
        quantity: "acceleration",
        name: "Input acceleration · " + motionAxisLabel(motion.axis),
        motion,
      }));
    const candidates = [...inputs, ...s.plots.series];
    sourceSelect.update({
      options: candidates.map((x) => ({ value: x.id, label: seriesName(x) })),
      value: candidates.some((x) => x.id === source) ? source : (candidates[0]?.id ?? null),
    });
    paintTools();
    spec = candidates.find((x) => x.id === source) ?? candidates[0] ?? null;
    const input = inputs.find((candidate) => candidate === spec);
    const motion = input?.motion;
    const baselineItem =
      spec && b
        ? spec === input
          ? b.motions.find((channel) => channel.axis === motion.axis)
          : b.series.find((x) => x.spec.id === spec.id)
        : null;
    if (!spec && !baselineItem) {
      results = [];
      chart.update({ series: [] });
      chart.el.hidden = true;
      empty.hidden = false;
      empty.replaceChildren(
        ui.createEmptyState({
          icon: "chart",
          title: "No history to analyse",
          help: "Plot a node, reaction or recorder history in Time histories, then pick it here for its Fourier or response spectrum.",
          compact: true,
        }).el,
      );
      info.replaceChildren();
      return;
    }
    const units = runInfo(s).units ?? unitsOf(s.view.units) ?? {};
    const group = GROUPS.find((g) => g.id === groupOf(spec)) ?? GROUPS[GROUPS.length - 1];
    const yUnit = spec === input ? motion.units || group.unit(units) : group.unit(units);
    freqUnit = !units.time ? "cycles / time unit" : units.time === "s" ? "Hz" : `1/${units.time}`;
    const series = [],
      lines: Node[] = [],
      next: Result[] = [];
    const primary = getComputedStyle(el).getPropertyValue("--plot-1").trim() || "#36c";
    const raw =
      spec === input ? { times: motion.times, y: motion.acceleration, frames: null } : timeRaw(spec, s);
    const name = seriesName(spec);
    const add = (out) => {
      if (out.error) lines.push(h("div", { class: "spec-warn" }, out.error));
      else {
        series.push(out.series);
        next.push(out.result);
        lines.push(h("div", {}, out.text));
      }
    };
    if (raw) add(analyse(s.run.id === b?.runId ? `${name} (baseline)` : name, raw, primary));
    else lines.push(h("div", { class: "spec-muted" }, `${name}: waiting for data…`));
    if (overlay && baselineItem && s.run.id !== b.runId)
      add(
        analyse(
          `${name} (baseline)`,
          { times: baselineItem.times, y: baselineItem.y, frames: null },
          primary,
          [6, 4],
        ),
      );
    if (mode === "response" && group.id !== "acceleration")
      lines.push(
        h(
          "div",
          { class: "spec-muted" },
          `The response spectrum treats this ${group.title.toLowerCase()} series as a ground acceleration.`,
        ),
      );
    results = next;
    const timeUnit = units.time || "time unit";
    chart.el.hidden = !series.length;
    empty.hidden = !!series.length;
    if (!series.length)
      empty.replaceChildren(
        ui.createEmptyState({
          icon: "chart",
          title: "No spectrum",
          help: "This series has no usable time axis.",
          compact: true,
        }).el,
      );
    chart.update({
      series,
      xLabel: mode === "fourier" ? "Frequency" : "Period",
      xUnit: mode === "fourier" ? freqUnit : timeUnit,
      yLabel:
        mode === "fourier"
          ? "Fourier amplitude"
          : ordinate === "sd"
            ? "Sd"
            : ordinate === "psv"
              ? "PSv"
              : "PSa",
      yUnit:
        mode === "fourier"
          ? yUnit
          : ordinate === "psa"
            ? yUnit
            : ordinate === "psv"
              ? yUnit && `${yUnit}·${timeUnit}`
              : yUnit && `${yUnit}·${timeUnit}²`,
      label: (mode === "fourier" ? "Fourier amplitude of " : "Response spectrum of ") + name,
    });
    chart.resetView();
    info.replaceChildren(...lines);
  }

  let queued = false;
  const queue = () => {
    if (queued) return;
    queued = true;
    setTimeout(() => {
      queued = false;
      recompute();
    }, 80);
  };
  d.add(
    app.select(
      (s) => s.plots.data,
      () => active && queue(),
    ),
  );
  d.add(
    app.select(
      (s) => s.plots.series,
      () => active && queue(),
    ),
  );
  d.add(
    app.select(
      () => app.inputMotions(),
      () => active && queue(),
    ),
  );
  d.add(store.subscribe(() => active && queue()));
  d.add(
    app.select(
      (s) => s.view.units,
      () => active && queue(),
    ),
  );

  function exportCSV() {
    if (!results.length) return;
    const xName = mode === "fourier" ? "frequency" : "period";
    const rows: unknown[][] = [["series", xName, mode === "fourier" ? "amplitude" : ordinate]];
    for (const r of results) for (let i = 0; i < r.x.length; i++) rows.push([r.name, r.x[i], r.y[i]]);
    const extra =
      mode === "fourier"
        ? { spectrum: "Fourier amplitude (single-sided)", window: windowKind }
        : { spectrum: "Elastic response (Nigam-Jennings)", damping: `${damping}%`, ordinate };
    ui.download(`${mode}-spectrum.csv`, [...app.exportHeader(extra), ui.toCSV(rows)].join("\n"));
  }

  return {
    el,
    tools,
    setActive(on: boolean) {
      active = on;
      if (on) recompute();
    },
    redraw: () => recompute(),
    exportCSV,
    exportPNG: () => chart.exportPNG(`${mode}-spectrum.png`),
    setMode(next: Mode) {
      mode = next;
      save();
      paintTools();
      recompute();
    },
    destroy() {
      d.run();
      chart.destroy();
    },
  };
}
