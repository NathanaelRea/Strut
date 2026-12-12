export interface NumberFormatProps {
  ref?: number;
  digits?: number;
  expBelow?: number;
  expAbove?: number;
  trim?: boolean;
  unit?: string;
  signed?: boolean;
}

export interface FixedFormatProps extends NumberFormatProps {
  pad?: boolean;
}

export interface UnitsProps {
  force?: string;
  length?: string;
  time?: string;
  mass?: string;
}

// Number formatting for engineering use. Output uses ASCII "-" and "e" so copied
// values paste into spreadsheets and Tcl unchanged. Render in tabular figures.

let defaultDigits = 4;
export function setFormatDigits(digits: number) {
  defaultDigits = Math.max(2, Math.min(10, Math.round(digits) || 4));
}

const FIGURE_SPACE = " "; // same width as a digit in tabular fonts

/**
 * formatNumber(v, opts) -> string
 * digits:    significant digits (view setting, initially 4)
 * expBelow:  use exponent form when 0 < |v| < expBelow (default 1e-3)
 * expAbove:  use exponent form when |v| >= expAbove (default 1e6)
 * trim:      drop trailing zeros (default false)
 * unit:      appended after a thin space
 * signed:    prefix "+" for positive values (default false)
 * Non-finite: NaN -> "NaN", Infinity -> "inf", null/undefined -> "-" (an en dash, meaning "no value").
 */
export function formatNumber(value: unknown, opts: NumberFormatProps = {}) {
  const {
    digits = defaultDigits,
    expBelow = 1e-3,
    expAbove = 1e6,
    trim = false,
    unit,
    signed = false,
  } = opts;
  if (value == null) return "–";
  let v = typeof value === "number" ? value : Number(value);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "inf" : "-inf";
  let s;
  v = displayValue(v, opts.ref);
  const a = Math.abs(v);
  if (a === 0) s = "0";
  else if (a < expBelow || a >= expAbove) s = expForm(v, digits, trim);
  else {
    const mag = Math.floor(Math.log10(a));
    const dec = Math.max(0, digits - 1 - mag);
    s = Number(v.toPrecision(digits)).toFixed(dec);
    if (trim && s.includes(".")) s = s.replace(/\.?0+$/, "");
    if (s === "-0") s = "0";
  }
  if (signed && v > 0) s = "+" + s;
  return unit ? `${s} ${unit}` : s;
}

function expForm(v: number, digits: number, trim: boolean) {
  let [m, e] = v.toExponential(Math.max(0, digits - 1)).split("e");
  if (trim && m.includes(".")) m = m.replace(/\.?0+$/, "");
  const n = Number(e);
  return `${m}e${n < 0 ? "-" : "+"}${String(Math.abs(n)).padStart(2, "0")}`;
}

/** Magnitudes below one part in a billion of the supplied series scale are numerical noise. */
export function displayValue(value: number, ref?: number) {
  return Number.isFinite(value) && Math.abs(value) <= Math.abs(ref || 0) * 1e-9 ? 0 : value;
}

export function fixedFormatter(options: FixedFormatProps = {}) {
  const { ref, pad = true, ...format } = options;
  const width = formatNumber(ref, format).length + 1;
  return (value: number) => {
    const text = formatNumber(displayValue(value, ref), format);
    return pad ? text.padStart(width, FIGURE_SPACE) : text;
  };
}

export function formatUnit(quantity: string, units: UnitsProps = {}) {
  const { force, length, time, mass } = units;
  const f = force || "force",
    l = length || "length",
    t = time || "time";
  const product = force && length ? "·" : " × ";
  const stress =
    force === "kip" && length === "in" ? "ksi" : force === "N" && length === "m" ? "Pa" : f + "/" + l + "²";
  return (
    {
      force: f,
      length: l,
      time: t,
      mass: mass || "mass",
      moment: f + product + l,
      stress,
      forcePerLength: f + "/" + l,
      curvature: "1/" + l,
      rotation: "rad",
      acceleration: l + "/" + t + "²",
      velocity: l + "/" + t,
      strain: "1",
    }[quantity] ?? ""
  );
}

/** Integers with thousands separators: 27220 -> "27,220". */
export function formatInt(n: number, { sep = "," } = {}) {
  if (n == null || !Number.isFinite(n)) return "–";
  const s = Math.round(Math.abs(n))
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, sep);
  return n < 0 ? "-" + s : s;
}

/** Wall-clock durations: 840 -> "840 ms", 7254 -> "7.25 s", 134000 -> "2 min 14 s", 7.4e6 -> "2 h 3 min". */
export function formatDuration(ms: number) {
  if (ms == null || !Number.isFinite(ms)) return "–";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s < 10 ? s.toFixed(2) : s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${Math.floor(s % 60)} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** Rates: 12.345 -> "12.3/s", 1234 -> "1,234/s". */
export function formatRate(perSec: number, unit = "/s") {
  if (perSec == null || !Number.isFinite(perSec)) return "–";
  if (perSec >= 1000) return formatInt(perSec) + unit;
  return formatNumber(perSec, { digits: 3, expBelow: 1e-4 }) + unit;
}

/** Bytes: 1536 -> "1.5 KB". */
export function formatBytes(b: number) {
  if (b == null || !Number.isFinite(b)) return "–";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) {
    b /= 1024;
    i++;
  }
  return `${i ? b.toFixed(b < 10 ? 1 : 0) : b} ${u[i]}`;
}

/** Nice tick values covering [lo, hi] with about `count` ticks. Returns { ticks, step }. */
export function niceTicks(lo: number, hi: number, count = 6) {
  if (!(hi > lo)) {
    const d = Math.abs(lo) || 1;
    lo -= d * 0.5;
    hi += d * 0.5;
  }
  const raw = (hi - lo) / Math.max(1, count);
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  const ticks = [];
  const start = Math.ceil(lo / step - 1e-9) * step;
  for (let v = start; v <= hi + step * 1e-9; v += step) ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { ticks, step };
}

/** Format tick labels so a whole axis shares one style: decimals from the step, or exponent form. */
export function tickFormatter(step: number, maxAbs: number) {
  if (maxAbs >= 1e6 || (maxAbs > 0 && maxAbs < 1e-3)) {
    return (v) => (v === 0 ? "0" : expForm(v, Math.max(1, Math.ceil(Math.log10(maxAbs / step)) + 1), true));
  }
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return (v) => (dec === 0 && Math.abs(v) >= 1e4 ? formatInt(v) : v.toFixed(dec));
}
