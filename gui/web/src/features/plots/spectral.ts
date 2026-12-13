// Frequency-domain helpers for plotted histories: uniform resampling, a radix-2 FFT, the
// single-sided Fourier amplitude spectrum and elastic SDOF response spectra. All pure, so the
// spectra view and the tests share them.

export type Uniform = { t0: number; dt: number; y: Float64Array; resampled: boolean };

/** Median positive step of ascending samples, or NaN. */
export function medianStep(t: ArrayLike<number>) {
  const steps: number[] = [];
  for (let i = 1; i < t.length; i++) {
    const d = t[i] - t[i - 1];
    if (d > 0 && Number.isFinite(d)) steps.push(d);
  }
  if (!steps.length) return NaN;
  steps.sort((a, b) => a - b);
  return steps[steps.length >> 1];
}

/**
 * Put ascending samples on a uniform grid by linear interpolation. dt defaults to the median
 * step. Returns null with fewer than four usable samples or no positive step.
 */
export function resampleUniform(t: ArrayLike<number>, y: ArrayLike<number>, dt?: number): Uniform | null {
  const n = Math.min(t.length, y.length);
  if (n < 4) return null;
  for (let i = 0; i < n; i++)
    if (!Number.isFinite(t[i]) || !Number.isFinite(y[i]) || (i && t[i] <= t[i - 1])) return null;
  const step = dt && dt > 0 ? dt : medianStep(t);
  if (!(step > 0)) return null;
  const t0 = t[0],
    span = t[n - 1] - t0;
  if (!(span > 0)) return null;
  const tolerance = step * 1e-6;
  let uniform = true;
  for (let i = 1; i < n && uniform; i++) uniform = Math.abs(t[i] - t0 - i * step) <= tolerance + 1e-12 * span;
  if (uniform) return { t0, dt: step, y: Float64Array.from({ length: n }, (_, i) => y[i]), resampled: false };
  const m = Math.floor(span / step + 1e-9) + 1;
  // An isolated large gap in an adaptive trace can imply billions of bins.
  if (m < 4 || m > Math.max(n * 16, 1_000_000)) return null;
  const out = new Float64Array(m);
  let j = 0;
  for (let k = 0; k < m; k++) {
    const x = t0 + k * step;
    while (j < n - 2 && t[j + 1] < x) j++;
    const a = t[j],
      b = t[j + 1];
    const w = b > a ? (x - a) / (b - a) : 0;
    out[k] = y[j] + Math.min(1, Math.max(0, w)) * (y[j + 1] - y[j]);
  }
  return { t0, dt: step, y: out, resampled: true };
}

export const nextPow2 = (n: number) => 2 ** Math.ceil(Math.log2(Math.max(1, n)));

/** In-place iterative radix-2 FFT. re and im must have the same power-of-two length. */
export function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  if (n & (n - 1)) throw new Error("FFT length must be a power of two");
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang),
      wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1,
        ci = 0;
      for (let k = 0; k < len >> 1; k++) {
        const a = i + k,
          b = a + (len >> 1);
        const xr = re[b] * cr - im[b] * ci,
          xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

export type SpectrumOptions = { detrend?: boolean; window?: "none" | "hann" };
export type Spectrum = {
  freq: Float64Array;
  amp: Float64Array;
  dt: number;
  df: number;
  nyquist: number;
  samples: number;
  padded: number;
  resampled: boolean;
  /** Frequency of the largest amplitude above 0 Hz, or NaN. */
  dominant: number;
};

/**
 * Single-sided Fourier amplitude spectrum, scaled so a sine of amplitude A on a bin reads A.
 * Zero-pads to a power of two; the Hann window is amplitude-corrected.
 */
export function amplitudeSpectrum(
  t: ArrayLike<number>,
  y: ArrayLike<number>,
  { detrend = true, window = "none" }: SpectrumOptions = {},
): Spectrum | null {
  const u = resampleUniform(t, y);
  if (!u) return null;
  const n = u.y.length,
    N = nextPow2(n);
  const re = new Float64Array(N),
    im = new Float64Array(N);
  let mean = 0;
  if (detrend) {
    for (let i = 0; i < n; i++) mean += u.y[i];
    mean /= n;
  }
  let gain = n;
  if (window === "hann") {
    gain = 0;
    for (let i = 0; i < n; i++) {
      const w = n > 1 ? 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)) : 1;
      re[i] = (u.y[i] - mean) * w;
      gain += w;
    }
  } else for (let i = 0; i < n; i++) re[i] = u.y[i] - mean;
  fft(re, im);
  const half = N >> 1;
  const freq = new Float64Array(half + 1),
    amp = new Float64Array(half + 1);
  const df = 1 / (N * u.dt);
  let dominant = NaN,
    best = -1;
  for (let k = 0; k <= half; k++) {
    freq[k] = k * df;
    const mag = Math.hypot(re[k], im[k]) / gain;
    amp[k] = k === 0 || k === half ? mag : 2 * mag;
    if (k > 0 && amp[k] > best) {
      best = amp[k];
      dominant = freq[k];
    }
  }
  return {
    freq,
    amp,
    dt: u.dt,
    df,
    nyquist: 0.5 / u.dt,
    samples: n,
    padded: N,
    resampled: u.resampled,
    dominant,
  };
}

/** Periods from tMin to tMax, geometric so short periods keep their detail. Starts with 0 (PGA). */
export function defaultPeriods(tMax = 4, count = 120, tMin = 0.02) {
  const out = new Float64Array(count + 1);
  const r = Math.log(tMax / tMin) / (count - 1);
  for (let i = 0; i < count; i++) out[i + 1] = tMin * Math.exp(r * i);
  return out;
}

export type ResponseSpectrum = {
  periods: Float64Array;
  sd: Float64Array;
  psv: Float64Array;
  psa: Float64Array;
  damping: number;
  dt: number;
  resampled: boolean;
  /** Peak absolute input value (the T = 0 ordinate). */
  peakInput: number;
};

/**
 * Elastic response spectra of a ground acceleration history with the exact piecewise-linear
 * recurrence (Nigam and Jennings 1969; Chopra, Dynamics of Structures, Table 5.2.1) for unit mass.
 * Sd is the peak relative displacement; PSv = ωSd and PSa = ω²Sd are in the input's units.
 */
export function responseSpectrum(
  t: ArrayLike<number>,
  acc: ArrayLike<number>,
  { damping = 0.05, periods = defaultPeriods() }: { damping?: number; periods?: Float64Array } = {},
): ResponseSpectrum | null {
  const u = resampleUniform(t, acc);
  if (!u) return null;
  const zeta = Math.min(0.99, Math.max(0, damping));
  const ag = u.y,
    dt = u.dt,
    n = ag.length;
  let peakInput = 0;
  for (let i = 0; i < n; i++) peakInput = Math.max(peakInput, Math.abs(ag[i]));
  const m = periods.length;
  const sd = new Float64Array(m),
    psv = new Float64Array(m),
    psa = new Float64Array(m);
  for (let p = 0; p < m; p++) {
    const T = periods[p];
    if (!(T > 0)) {
      sd[p] = 0;
      psv[p] = 0;
      psa[p] = peakInput;
      continue;
    }
    const w = (2 * Math.PI) / T,
      k = w * w;
    const root = Math.sqrt(1 - zeta * zeta),
      wd = w * root;
    const e = Math.exp(-zeta * w * dt),
      s = Math.sin(wd * dt),
      c = Math.cos(wd * dt);
    const A = e * ((zeta / root) * s + c);
    const B = (e * s) / wd;
    const C =
      (1 / k) *
      ((2 * zeta) / (w * dt) +
        e * (((1 - 2 * zeta * zeta) / (wd * dt) - zeta / root) * s - (1 + (2 * zeta) / (w * dt)) * c));
    const D =
      (1 / k) *
      (1 -
        (2 * zeta) / (w * dt) +
        e * (((2 * zeta * zeta - 1) / (wd * dt)) * s + ((2 * zeta) / (w * dt)) * c));
    const A1 = -e * (w / root) * s;
    const B1 = e * (c - (zeta / root) * s);
    const C1 = (1 / k) * (-1 / dt + e * ((w / root + zeta / (dt * root)) * s + c / dt));
    const D1 = (1 / (k * dt)) * (1 - e * ((zeta / root) * s + c));
    let x = 0,
      v = 0,
      peak = 0;
    for (let i = 0; i < n - 1; i++) {
      const p0 = -ag[i],
        p1 = -ag[i + 1];
      const xn = A * x + B * v + C * p0 + D * p1;
      v = A1 * x + B1 * v + C1 * p0 + D1 * p1;
      x = xn;
      const a = Math.abs(x);
      if (a > peak) peak = a;
    }
    sd[p] = peak;
    psv[p] = w * peak;
    psa[p] = k * peak;
  }
  return { periods, sd, psv, psa, damping: zeta, dt, resampled: u.resampled, peakInput };
}
