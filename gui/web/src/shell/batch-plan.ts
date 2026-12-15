// Batch planning: no DOM, no API. Turns a list of script paths, or a template script with
// {{name}} tokens and a value list per name, into the serial job list the batch queue runs.
//
// Value syntax, one name at a time:
//   "0.1, 0.2, 0.5"   explicit list (commas or whitespace)
//   "0:1:0.25"        inclusive range start:stop:step -> 0, 0.25, 0.5, 0.75, 1
//   "0:1 x5"          inclusive range split into 5 evenly spaced values -> 0, 0.25, 0.5, 0.75, 1
// Sweeps combine names either as a full grid (every combination) or zipped (row i takes the
// i-th value of each name, so every list must be the same length).

export const MAX_BATCH_JOBS = 500;
// Same token shape the server substitutes: no spaces inside the braces.
const TOKEN = /\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}/g;
const NUMBER = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;

export type Parameters = Record<string, number>;
export type SweepAxis = { name: string; values: number[] };
export type SweepMode = "grid" | "zip";
export type BatchJob = { key: string; path: string; parameters?: Parameters; label: string; study?: string };

/** Unique {{name}} tokens in first-appearance order. */
export function templateTokens(text: string): string[] {
  const names = new Set<string>();
  for (const m of text.matchAll(TOKEN)) names.add(m[1]);
  return [...names];
}

function toNumber(text: string, what: string): number {
  const t = text.trim();
  if (!NUMBER.test(t)) throw new Error(`${what}: "${t}" is not a number`);
  const v = Number(t);
  if (!Number.isFinite(v)) throw new Error(`${what}: "${t}" is out of range`);
  return v;
}

// Round away binary noise and catch overflow in the range arithmetic.
function tidy(value: number): number {
  const rounded = Number(value.toPrecision(12));
  if (!Number.isFinite(rounded)) throw new Error("A generated value is out of range");
  return rounded;
}

/** Parse one value specification; throws an Error whose message names the problem. */
export function parseValues(spec: string): number[] {
  const text = spec.trim();
  if (!text) throw new Error("Enter at least one value");
  const range = /^([^:]+):([^:]+?)(?::([^:]+)|\s*[x×]\s*(\d+))?$/.exec(text);
  if (range && text.includes(":")) {
    const start = toNumber(range[1], "Start"),
      stop = toNumber(range[2], "Stop");
    if (range[4] != null) {
      const count = Number(range[4]);
      if (count < 1) throw new Error("Count must be at least 1");
      if (count > MAX_BATCH_JOBS) throw new Error(`At most ${MAX_BATCH_JOBS} values`);
      if (count === 1) return [start];
      // Scale by the fraction, not by i first, so wide ranges such as 0:1e308 do not overflow.
      return Array.from({ length: count }, (_, i) => tidy(start + (stop - start) * (i / (count - 1))));
    }
    const step = range[3] == null ? 1 : toNumber(range[3], "Step");
    if (step === 0) throw new Error("Step cannot be 0");
    if ((stop - start) / step < 0) throw new Error("Step points away from Stop");
    const n = Math.floor((stop - start) / step + 1e-9) + 1;
    if (n > MAX_BATCH_JOBS) throw new Error(`At most ${MAX_BATCH_JOBS} values`);
    return Array.from({ length: n }, (_, i) => tidy(start + step * i));
  }
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) throw new Error("Enter at least one value");
  if (parts.length > MAX_BATCH_JOBS) throw new Error(`At most ${MAX_BATCH_JOBS} values`);
  return parts.map((p) => toNumber(p, "Value"));
}

/** Count the parameter sets a sweep would make, without building them. */
export function sweepSize(axes: SweepAxis[], mode: SweepMode): number {
  if (!axes.length) return 0;
  if (mode === "zip") return axes[0].values.length;
  return axes.reduce((n, a) => n * a.values.length, 1);
}

/** Expand axes into parameter sets; grid varies the last axis fastest. */
export function expandSweep(axes: SweepAxis[], mode: SweepMode = "grid"): Parameters[] {
  if (!axes.length) return [];
  if (axes.some((a) => !a.values.length)) throw new Error("Every parameter needs at least one value");
  if (mode === "zip") {
    const n = axes[0].values.length;
    const odd = axes.find((a) => a.values.length !== n);
    if (odd)
      throw new Error(
        `Zipped sweeps need equal lists: ${axes[0].name} has ${n}, ${odd.name} has ${odd.values.length}`,
      );
    return Array.from({ length: n }, (_, i) => Object.fromEntries(axes.map((a) => [a.name, a.values[i]])));
  }
  const size = sweepSize(axes, mode);
  if (size > MAX_BATCH_JOBS) throw new Error(`The grid makes ${size} runs; the limit is ${MAX_BATCH_JOBS}`);
  let sets: Parameters[] = [{}];
  for (const a of axes) sets = sets.flatMap((s) => a.values.map((v) => ({ ...s, [a.name]: v })));
  return sets;
}

export const fileName = (path: string) => path.split("/").pop() || path;

export function formatParameters(parameters?: Parameters | null): string {
  if (!parameters) return "";
  return Object.entries(parameters)
    .map(([k, v]) => `${k}=${v}`)
    .join(", ");
}

let serial = 0;
const key = () => `job-${++serial}`;

/** One job per explicit script path, in the order given; blank lines are dropped. */
export function scriptJobs(paths: string[]): BatchJob[] {
  return paths
    .map((p) => p.trim())
    .filter(Boolean)
    .map((path) => ({ key: key(), path, label: fileName(path) }));
}

/** One job per parameter set of a template script. */
export function sweepJobs(path: string, sets: Parameters[]): BatchJob[] {
  if (sets.length > MAX_BATCH_JOBS) throw new Error(`At most ${MAX_BATCH_JOBS} runs per batch`);
  return sets.map((parameters) => ({
    key: key(),
    path,
    parameters,
    label: `${fileName(path)} · ${formatParameters(parameters)}`,
  }));
}
