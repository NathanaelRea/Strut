// Pure helpers for the time and frame axes. Analysis time can restart between analyze calls
// (loadConst -time 0) and a static analysis may have no usable time, so a history is never
// drawn against raw time: on the time axis each series keeps only its trailing run of strictly
// increasing times, and the frame axis always works for frame-aligned data.

export type NumericSamples = number[] | Float32Array | Float64Array | Int32Array | Uint32Array;

export type RawSamples = {
  times: NumericSamples;
  y: NumericSamples;
  frames: NumericSamples | null;
  frameX?: NumericSamples;
  rowIndices?: NumericSamples;
  stride?: number;
  reason?: string;
};

/** Start of the trailing strictly increasing run of times[from..to). Returns to when empty. */
export function trailingRun(times: ArrayLike<number>, from: number, to: number) {
  if (to <= from) return to;
  let i = to - 1;
  if (!Number.isFinite(times[i])) return to;
  while (i > from && Number.isFinite(times[i - 1]) && times[i - 1] < times[i]) i--;
  return i;
}

/**
 * Describe the time axis of the current domain: where the plotted time segment starts, how
 * many earlier frames it leaves out, and whether time is the sensible default.
 */
export function timeAxisInfo(run) {
  const { firstFrame, count, times } = run;
  const frames = count - firstFrame;
  const start = trailingRun(times, firstFrame, count);
  const length = count - start;
  const usable = length >= 2;
  return {
    start,
    length,
    frames,
    usable,
    skipped: start - firstFrame,
    preferTime: usable && length >= 0.5 * frames,
  };
}

/** Nearest frame to a time inside the increasing segment [start, count). */
export function frameAtTime(times: ArrayLike<number>, start: number, count: number, t: number) {
  let lo = start,
    hi = count - 1;
  if (hi < lo) return -1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  if (lo > start && Math.abs(times[lo - 1] - t) <= Math.abs(times[lo] - t)) lo--;
  return lo;
}

/**
 * Turn a series' raw samples into chart arrays for one axis.
 * raw: { times: ArrayLike, y: ArrayLike, frames: Int32Array | null }
 * Returns { x, y, frames, times, note } with non-finite samples dropped. note explains why a
 * series is empty or shortened on this axis; x is null when it cannot be placed at all.
 */
export function project(raw: RawSamples, axis: string) {
  const n = raw.y.length;
  const keep = [];
  for (let i = 0; i < n; i++) {
    const y = raw.y[i],
      t = raw.times[i];
    if (!Number.isFinite(y)) continue;
    if (axis !== "frame" && !Number.isFinite(t)) continue;
    keep.push(i);
  }
  if (!keep.length) return { x: null, note: n ? "no numeric values" : "no samples yet" };
  if (axis === "frame") {
    if (!raw.frames) return { x: null, note: raw.reason || "Rows do not match frames; use recorder time" };
    return pack(raw, keep, raw.frameX ?? raw.frames, 0, null);
  }
  // A recorder can restart its clock. Draw each monotonic stretch separately so every
  // sample retains its abscissa and a line never joins two different calls.
  if (axis === "recorder") {
    const segments = [];
    let start = 0;
    for (let j = 1; j <= keep.length; j++) {
      if (j < keep.length && raw.times[keep[j]] > raw.times[keep[j - 1]]) continue;
      segments.push(pack(raw, keep.slice(start, j), raw.times, 0, null));
      start = j;
    }
    if (segments.length === 1) return segments[0];
    const all = pack(
      raw,
      keep.sort((a, b) => raw.times[a] - raw.times[b]),
      raw.times,
      0,
      "Recorder clock restarts; stretches shown separately",
    );
    return { ...all, segments };
  }
  // Per-call analysis time.
  let s = keep.length - 1;
  while (s > 0 && raw.times[keep[s - 1]] < raw.times[keep[s]]) s--;
  const dropped = s;
  return pack(
    raw,
    keep.slice(s),
    raw.times,
    dropped,
    dropped ? `time restarts: ${dropped.toLocaleString("en-US")} earlier samples left out` : null,
  );
}

function pack(raw: RawSamples, keep: number[], xs: ArrayLike<number>, dropped: number, note: string | null) {
  const m = keep.length;
  const x = new Float64Array(m),
    y = new Float64Array(m),
    times = new Float64Array(m);
  const frames = raw.frames ? new Int32Array(m) : null;
  for (let k = 0; k < m; k++) {
    const i = keep[k];
    x[k] = xs[i];
    y[k] = raw.y[i];
    times[k] = raw.times[i];
    if (frames) frames[k] = raw.frames[i];
  }
  return { x, y, times, frames, dropped, note };
}

/** Index of the max and min of y. */
export function extremes(y: ArrayLike<number>) {
  let hi = -1,
    lo = -1;
  for (let i = 0; i < y.length; i++) {
    if (hi < 0 || y[i] > y[hi]) hi = i;
    if (lo < 0 || y[i] < y[lo]) lo = i;
  }
  return { max: hi, min: lo };
}
