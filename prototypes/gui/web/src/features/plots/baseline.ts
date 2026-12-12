// Baseline pinning. A baseline is a snapshot of the displayed run taken through the state API:
// run identity, units and provenance, its geometry, sampled displacement frames, the node
// envelope, the plotted series and the script revision. It lives in memory per app, so the
// comparison survives panel remounts and switching the displayed run.
import { rawSamples } from "./series.js";
import { seriesName } from "./series.js";
import { componentsOf, envelopeFromFrames, unitsOf } from "./compare-math.js";

/** Displacement frames kept for a baseline. Frames past this budget are sampled evenly. */
export const BASELINE_FRAME_BYTES = 48 * 1024 * 1024;

export type BaselineSeries = {
  spec: { id: string; kind: string; [key: string]: unknown };
  name: string;
  times: Float64Array;
  y: Float64Array;
  /** Frames relative to the baseline's first frame (0-based), or null. */
  frames: Int32Array | null;
};

export type Baseline = {
  runId: string;
  number: number | null;
  path: string | null;
  label: string;
  outcome: string;
  engine: { name?: string; version?: string } | null;
  units: Record<string, string> | null;
  provenance: Record<string, unknown> | null;
  pinnedAt: number;
  geometry: { ndm: number; nodeIds: number[]; coords: number[]; elements: { id: number; nodes: number[] }[] };
  width: number;
  firstFrame: number;
  /** Times of every frame of the domain, from firstFrame. */
  times: Float64Array;
  /** Sampled frame offsets (relative to firstFrame), ascending, and their displacement data. */
  sampled: Int32Array;
  frames: Float32Array[];
  stride: number;
  envelope: Float32Array | null;
  envelopeSource: "run" | "frames" | null;
  motion?: { axis: number; times: Float64Array; y: Float64Array };
  series: BaselineSeries[];
  script: string | null;
  scriptError: string | null;
};

type Listener = (baseline: Baseline | null, progress: Progress | null) => void;
export type Progress = { done: number; total: number; label: string };

const stores = new WeakMap<object, ReturnType<typeof createStore>>();

/** The baseline store for an app. */
export function baselineStore(app) {
  let store = stores.get(app);
  if (!store) stores.set(app, (store = createStore(app)));
  return store;
}

/** Units and provenance of a run, from the run state or its history row. */
export function runInfo(s, id = s.run.id) {
  const row = s.runHistory?.data?.find?.((r) => r.runId === id);
  const run = s.run.id === id ? s.run : null;
  return {
    units: unitsOf(run?.units ?? row?.units ?? null),
    provenance: (run?.provenance ?? row?.provenance ?? null) as Record<string, unknown> | null,
    row,
  };
}

export const runLabel = (s, id = s.run.id, number = s.run.id === id ? s.run.number : null) => {
  const row = s.runHistory?.data?.find?.((r) => r.runId === id);
  const name = (s.run.id === id ? s.run.path : row?.path)?.split("/").pop() ?? "";
  return [number != null ? `Run ${number}` : `Run ${String(id).slice(0, 8)}`, name]
    .filter(Boolean)
    .join(" · ");
};

function createStore(app) {
  let baseline: Baseline | null = null;
  let progress: Progress | null = null;
  let epoch = 0;
  const listeners = new Set<Listener>();
  const emit = () => listeners.forEach((fn) => fn(baseline, progress));

  async function pin(): Promise<Baseline | null> {
    const s = app.getState();
    const g = s.run.geometry;
    if (!s.run.id || !g) throw new Error("Open a run with results before pinning a baseline.");
    const mine = ++epoch;
    const runId = s.run.id;
    const stillHere = () => mine === epoch && app.getState().run.id === runId;
    const width = componentsOf(g);
    const n = g.nodeIds.length;
    const firstFrame = s.run.firstFrame,
      count = s.run.count;
    const total = Math.max(0, count - firstFrame);
    const frameBytes = Math.max(1, n * width * 4);
    const stride = Math.max(1, Math.ceil((total * frameBytes) / BASELINE_FRAME_BYTES));
    const offsets: number[] = [];
    for (let i = 0; i < total; i += stride) offsets.push(i);
    if (total && offsets[offsets.length - 1] !== total - 1) offsets.push(total - 1);
    progress = { done: 0, total: offsets.length, label: "Reading frames" };
    emit();

    const frames: Float32Array[] = new Array(offsets.length);
    let next = 0;
    const worker = async () => {
      while (next < offsets.length) {
        const k = next++;
        const at = firstFrame + offsets[k];
        const data = app.frameCache.get(at) ?? (await app.frameCache.ensure(at));
        if (!stillHere()) return;
        frames[k] = data ? Float32Array.from(data) : new Float32Array(n * width).fill(NaN);
        progress = { done: progress.done + 1, total: offsets.length, label: "Reading frames" };
        if (progress.done % 8 === 0) emit();
      }
    };
    await Promise.all([worker(), worker(), worker(), worker()]);
    if (!stillHere()) return cancelled();

    let envelope: Float32Array | null = null,
      envelopeSource: Baseline["envelopeSource"] = null;
    try {
      const res = await app.loadEnvelope();
      const env = res?.data ?? app.getState().run.envelope?.data;
      if (env && env.length >= 4 * n) {
        envelope = Float32Array.from(env.subarray ? env.subarray(0, 4 * n) : env.slice(0, 4 * n));
        envelopeSource = "run";
      }
    } catch {
      /* fall back to the sampled frames */
    }
    if (!stillHere()) return cancelled();
    if (!envelope && frames.length) {
      envelope = envelopeFromFrames(frames, n, width);
      envelopeSource = "frames";
    }

    const now = app.getState();
    const excitation = app.inputMotion?.();
    const motion =
      excitation?.times?.length >= 4
        ? {
            axis: excitation.axis,
            times: Float64Array.from(excitation.times),
            y: Float64Array.from(excitation.acceleration),
          }
        : undefined;
    const series: BaselineSeries[] = [];
    for (const spec of now.plots.series) {
      const value = now.plots.data.get(spec.id);
      if (value?.status !== "ready" || !value.data) continue;
      try {
        const raw = rawSamples(spec, value.data, now, null);
        const m = Math.min(raw.times.length, raw.y.length);
        series.push({
          spec: { ...spec },
          name: seriesName(spec),
          times: Float64Array.from({ length: m }, (_, i) => raw.times[i]),
          y: Float64Array.from({ length: m }, (_, i) => raw.y[i]),
          frames: raw.frames ? Int32Array.from({ length: m }, (_, i) => raw.frames[i] - firstFrame) : null,
        });
      } catch {
        /* a series that cannot be read is left out of the baseline */
      }
    }

    progress = { done: offsets.length, total: offsets.length, label: "Reading script" };
    emit();
    let script: string | null = null,
      scriptError: string | null = null;
    try {
      const res = await app.loadRunSource(runId);
      if (res?.data?.text != null) script = res.data.text;
      else scriptError = res?.error?.message ?? "Script revision not retained for this run.";
    } catch (error) {
      scriptError = String(error?.message ?? error);
    }
    if (!stillHere()) return cancelled();

    const { units, provenance } = runInfo(now, runId);
    baseline = {
      runId,
      number: now.run.number ?? null,
      path: now.run.path ?? now.run.script?.path ?? null,
      label: runLabel(now, runId),
      outcome: now.run.outcome,
      engine: now.run.engine ?? null,
      units: units ?? unitsOf(now.view.units),
      provenance,
      pinnedAt: Date.now(),
      geometry: {
        ndm: g.ndm,
        nodeIds: Array.from(g.nodeIds),
        coords: Array.from(g.coords),
        elements: g.elements.map((e) => ({ id: e.id, nodes: Array.from(e.nodes) })),
      },
      width,
      firstFrame,
      times: Float64Array.from(
        now.run.times.subarray?.(firstFrame, count) ?? now.run.times.slice(firstFrame, count),
      ),
      sampled: Int32Array.from(offsets),
      frames,
      stride,
      envelope,
      envelopeSource,
      motion,
      series,
      script,
      scriptError,
    };
    progress = null;
    emit();
    return baseline;
  }

  function cancelled() {
    progress = null;
    emit();
    return null;
  }

  return {
    get: () => baseline,
    progress: () => progress,
    pin,
    clear() {
      epoch++;
      baseline = null;
      progress = null;
      emit();
    },
    subscribe(fn: Listener) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}

/** Baseline displacement frame for a relative frame offset: the nearest sampled one. */
export function baselineFrameAt(b: Baseline, offset: number) {
  if (!b.sampled.length) return { data: null, offset: -1 };
  let lo = 0,
    hi = b.sampled.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (b.sampled[mid] < offset) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(b.sampled[lo - 1] - offset) <= Math.abs(b.sampled[lo] - offset)) lo--;
  return { data: b.frames[lo], offset: b.sampled[lo] };
}
