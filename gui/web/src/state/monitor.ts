// Analyze monitors: the convergence test state each analyze event reports, and diagnostics built
// from them. A monitor carries two views of a native analyze call:
//  - `steps`: the steps the call committed, each with its time, iteration count and norm history.
//    With the engine's analysis trace these are every committed step of a multi-step call; without
//    it the engine reports at most one entry, built from the call's final state. A step entry with a
//    nonzero rc is that legacy single-step failure, not a committed step.
//  - `iterations` and `norms`: the convergence test state when the call returned. For a failed call
//    this is the final failed attempt, which never committed and so has no step entry or frame.
// Failed trials inside a call and rolled-back retries are not reported. Script-level retries are
// separate calls that follow a failed one. Motion samples arrive per committed step with the trace,
// otherwise at call boundaries; the run keeps them as one time series.

export type MonitorStep = {
  step: number;
  time: number;
  iterations: number | null;
  norms: number[];
  rc: number;
};
export type MonitorMotion = { axis: number; times: number[]; values: number[] };
export type AnalyzeMonitor = {
  algorithm: string | null;
  test: string | null;
  tolerance: number | null;
  iterations: number | null;
  norms: number[];
  steps: MonitorStep[];
  /** Oldest steps dropped to stay within MAX_STEPS. `steps` keeps the newest; show the count. */
  omittedSteps: number;
  motion: MonitorMotion | null;
  motions: MonitorMotion[];
};

/** Steps kept per call. Large enough for long transient calls; anything beyond is counted, not lost silently. */
export const MAX_STEPS = 50000;
const MAX_NORMS = 1000;
const MAX_MOTION = 200000;

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const count = (v: unknown) => (finite(v) && v >= 0 ? Math.round(v) : null);
const text = (v: unknown) => (typeof v === "string" && v.trim() ? v.trim() : null);

/** Norm history without the engine's padding: cut to the iteration count, else drop trailing zeros. */
export function cleanNorms(raw: unknown, iterations: number | null): number[] {
  if (!Array.isArray(raw)) return [];
  let out = raw
    .slice(0, MAX_NORMS)
    .map((v) => (finite(v) ? v : v === "inf" || v === "Infinity" ? Infinity : NaN));
  if (iterations != null && iterations > 0 && out.length > iterations) out = out.slice(0, iterations);
  else while (out.length && out[out.length - 1] === 0) out.pop();
  return out;
}

/** A validated monitor, or null when the payload carries nothing usable. */
export function readMonitor(raw: unknown): AnalyzeMonitor | null {
  if (!raw || typeof raw !== "object") return null;
  const m = raw as Record<string, unknown>;
  const iterations = count(m.iterations);
  const steps: MonitorStep[] = [];
  let omittedSteps = count(m.omittedSteps) ?? 0;
  if (Array.isArray(m.steps)) {
    omittedSteps += Math.max(0, m.steps.length - MAX_STEPS);
    for (const s of m.steps.slice(-MAX_STEPS)) {
      if (!s || typeof s !== "object") continue;
      const r = s as Record<string, unknown>;
      const its = count(r.iterations);
      steps.push({
        step: count(r.step) ?? steps.length + 1,
        time: finite(r.time) ? r.time : NaN,
        iterations: its,
        norms: cleanNorms(r.norms, its),
        rc: finite(r.rc) ? r.rc : 0,
      });
    }
  }
  const legacy = readMotion(m.motion);
  let motions = mergeMotions(
    [],
    (Array.isArray(m.motions) ? m.motions : []).flatMap((channel) => {
      const motion = readMotion(channel);
      return motion ? [motion] : [];
    }),
  );
  if (legacy && !motions.some((channel) => channel.axis === legacy.axis))
    motions = mergeMotions(motions, [legacy]);
  const out: AnalyzeMonitor = {
    algorithm: text(m.algorithm),
    test: text(m.test),
    tolerance: finite(m.tolerance) ? m.tolerance : null,
    iterations,
    norms: cleanNorms(m.norms, iterations),
    steps,
    omittedSteps,
    motion: motions.find((channel) => channel.axis === legacy?.axis) ?? motions[0] ?? null,
    motions,
  };
  return out.algorithm ||
    out.test ||
    out.norms.length ||
    Array.isArray(m.steps) ||
    motions.length ||
    iterations != null
    ? out
    : null;
}

/** Replace the monitor field of each event with its validated form; drop it when unusable. */
export function normalizeMonitorEvents<T>(events: T[]): T[] {
  if (!Array.isArray(events)) return events;
  return events.map((event) => {
    if (!event || typeof event !== "object" || !("monitor" in event)) return event;
    const monitor = readMonitor((event as { monitor?: unknown }).monitor);
    const { monitor: _drop, ...rest } = event as T & { monitor?: unknown };
    void _drop;
    return (monitor ? { ...rest, monitor } : rest) as T;
  });
}

function readMotion(raw: unknown): MonitorMotion | null {
  if (!raw || typeof raw !== "object") return null;
  const mo = raw as Record<string, unknown>;
  if (!Array.isArray(mo.times) || !Array.isArray(mo.values)) return null;
  const times: number[] = [],
    values: number[] = [];
  const n = Math.min(mo.times.length, mo.values.length);
  for (let i = Math.max(0, n - MAX_MOTION); i < n; i++) {
    if (finite(mo.times[i]) && finite(mo.values[i])) {
      times.push(mo.times[i]);
      values.push(mo.values[i]);
    }
  }
  return times.length ? { axis: count(mo.axis) ?? 0, times, values } : null;
}

function sameStep(a: MonitorStep | undefined, b: MonitorStep) {
  return (
    a &&
    Object.is(a.time, b.time) &&
    a.rc === b.rc &&
    a.iterations === b.iterations &&
    a.norms.length === b.norms.length &&
    a.norms.every((norm, i) => Object.is(norm, b.norms[i]))
  );
}

/** Merge deltas by ordinal. A final report replaces the live step history. */
export function mergeMonitor(
  old: AnalyzeMonitor | null | undefined,
  next: AnalyzeMonitor | null | undefined,
  final = false,
) {
  if (!next) return old ?? null;
  const previous = !final && old ? old.steps : [];
  let steps = previous;
  if (next.steps.length) {
    const first = previous[0]?.step ?? 1;
    const last = previous.at(-1)?.step ?? 0;
    const added = next.steps.filter((step) => step.step >= first || !(old?.omittedSteps && !final));
    const ascending = added.every((step, i) => step.step > (added[i - 1]?.step ?? last));
    if (ascending) {
      if (added.length) steps = [...previous, ...added];
    } else {
      const byStep = new Map(previous.map((step) => [step.step, step]));
      let changed = false;
      for (const step of added) {
        if (sameStep(byStep.get(step.step), step)) continue;
        byStep.set(step.step, step);
        changed = true;
      }
      if (changed) steps = [...byStep.values()].sort((a, b) => a.step - b.step);
    }
  }
  const dropped = Math.max(0, steps.length - MAX_STEPS);
  const motions = mergeMotions(old?.motions ?? [], next.motions);
  return {
    ...next,
    algorithm: next.algorithm ?? old?.algorithm ?? null,
    test: next.test ?? old?.test ?? null,
    tolerance: next.tolerance ?? old?.tolerance ?? null,
    iterations: final
      ? next.iterations
      : (next.iterations ?? steps.at(-1)?.iterations ?? old?.iterations ?? null),
    norms: final || next.norms.length ? next.norms : (steps.at(-1)?.norms ?? old?.norms ?? []),
    steps: dropped ? steps.slice(dropped) : steps,
    omittedSteps: Math.max(final ? 0 : (old?.omittedSteps ?? 0), next.omittedSteps) + dropped,
    motions,
    motion:
      motions.find((channel) => channel.axis === (next.motion ?? old?.motion)?.axis) ?? motions[0] ?? null,
  };
}

/** Fold samples by axis and time. The last value reported for a time wins. */
export function mergeMotions(previous: MonitorMotion[], incoming: MonitorMotion[]): MonitorMotion[] {
  if (!incoming.length) return previous;
  const channels = new Map(previous.map((channel) => [channel.axis, channel]));
  let changed = false;
  for (const channel of incoming) {
    const old = channels.get(channel.axis);
    const next = mergeMotion(old, channel);
    if (next === old) continue;
    channels.set(channel.axis, next);
    changed = true;
  }
  return changed ? [...channels.values()].sort((a, b) => a.axis - b.axis) : previous;
}

export function mergeMotion(old: MonitorMotion | null | undefined, next: MonitorMotion): MonitorMotion {
  if (old?.axis !== next.axis) old = undefined;
  const last = old?.times.at(-1) ?? -Infinity;
  if (next.times.every((t, i) => t > (next.times[i - 1] ?? last))) {
    return old
      ? {
          axis: next.axis,
          times: [...old.times, ...next.times].slice(-MAX_MOTION),
          values: [...old.values, ...next.values].slice(-MAX_MOTION),
        }
      : next.times.length > MAX_MOTION
        ? { axis: next.axis, times: next.times.slice(-MAX_MOTION), values: next.values.slice(-MAX_MOTION) }
        : next;
  }
  const at = new Map<number, number>();
  old?.times.forEach((t, i) => at.set(t, old.values[i]));
  next.times.forEach((t, i) => at.set(t, next.values[i]));
  const times = [...at.keys()].sort((a, b) => a - b).slice(-MAX_MOTION);
  const values = times.map((t) => at.get(t)!);
  if (
    old &&
    times.length === old.times.length &&
    times.every((t, i) => t === old.times[i] && values[i] === old.values[i])
  )
    return old;
  return { axis: next.axis, times, values };
}

export const motionAxisLabel = (axis: number) => ["X", "Y", "Z"][axis] ?? `Axis ${axis}`;

/** The committed steps of a monitor, oldest first. Excludes a legacy failed-step entry. */
export function committedSteps(m: AnalyzeMonitor | null | undefined): MonitorStep[] {
  return m ? m.steps.filter((s) => s.rc === 0) : [];
}

/** The final failed attempt of a failed call: the test state it returned with. It never committed. */
export type FailedAttempt = {
  iterations: number | null;
  norms: number[];
  /** Ordinal of the last step the call committed before the attempt; 0 when it committed none,
   * null when the engine did not report committed steps. */
  afterStep: number | null;
};

/** The final failed attempt of a call, kept apart from its committed steps; null for other calls. */
export function failedAttempt(call: MonitoredCall): FailedAttempt | null {
  if (call.rc == null || call.rc === 0 || !call.monitor) return null;
  const m = call.monitor;
  const legacy = [...m.steps].reverse().find((s) => s.rc !== 0);
  const norms = m.norms.length ? m.norms : (legacy?.norms ?? []);
  const iterations = m.iterations ?? legacy?.iterations ?? (norms.length || null);
  const committed = committedSteps(m);
  const traced = committed.length > 0 || m.omittedSteps > 0 || !!legacy;
  return {
    iterations,
    norms,
    afterStep: committed.length ? committed.at(-1)!.step : traced ? 0 : null,
  };
}

type FrameRun = { firstFrame: number; count: number };
export type StepFrame = { frame: number } | { frame: null; reason: string };

/** The frame a committed step of a call wrote. Each committed step records one frame, so step k of a
 * call is frame firstFrame + k - 1, if that frame exists in the displayed model and belongs to it. */
export function stepFrame(run: FrameRun, call: MonitoredCall, step: MonitorStep): StepFrame {
  if (step.rc !== 0) return { frame: null, reason: "This attempt failed, so it committed no frame." };
  if (call.firstFrame < run.firstFrame)
    return { frame: null, reason: "The call ran in an earlier model; the script called wipe after it." };
  const frame = call.firstFrame + step.step - 1;
  const end = Math.min(call.endFrame ?? run.count, run.count);
  if (step.step < 1 || frame >= end)
    return { frame: null, reason: `Step ${step.step} has no recorded frame. Capture may have stopped.` };
  return { frame };
}

export type RateKind =
  "quadratic" | "superlinear" | "linear" | "stagnating" | "diverging" | "single" | "none";
export type Rate = {
  kind: RateKind;
  /** Estimated order of convergence from the last three norms. */
  order: number | null;
  /** Orders of magnitude the norm fell from the first to the last iteration. */
  reduction: number | null;
  first: number | null;
  last: number | null;
};

/** Classify a norm history. */
export function convergenceRate(norms: number[]): Rate {
  const n = norms.filter((v) => Number.isFinite(v) || v === Infinity);
  const blewUp = n.some((v) => v === Infinity);
  const pos = n.filter((v) => Number.isFinite(v) && v > 0);
  if (!pos.length)
    return { kind: blewUp ? "diverging" : "none", order: null, reduction: null, first: null, last: null };
  const first = pos[0],
    last = pos[pos.length - 1];
  const reduction = Math.log10(first / last);
  if (blewUp) return { kind: "diverging", order: null, reduction, first, last };
  if (pos.length < 2) return { kind: "single", order: null, reduction, first, last };
  const q = pos.slice(1).map((v, i) => v / pos[i]);
  const tail = q.slice(-3);
  let order: number | null = null;
  if (pos.length >= 3) {
    const [a, b, c] = pos.slice(-3);
    const p = Math.log(c / b) / Math.log(b / a);
    if (Number.isFinite(p) && b < a && c < b) order = p;
  }
  let kind: RateKind;
  if (tail.length >= 2 && tail.slice(-2).every((r) => r > 1)) kind = "diverging";
  else if (q.length >= 3 && tail.every((r) => r > 0.8)) kind = "stagnating";
  else if (order != null && order >= 1.7) kind = "quadratic";
  else if (order != null && order >= 1.2) kind = "superlinear";
  else kind = q[q.length - 1] < 1 ? "linear" : "stagnating";
  return { kind, order, reduction, first, last };
}

export const RATE_TEXT: Record<RateKind, string> = {
  quadratic: "quadratic, as Newton should be near the solution",
  superlinear: "superlinear",
  linear: "linear",
  stagnating: "stalled",
  diverging: "diverging",
  single: "one iteration",
  none: "no norms reported",
};

/** The fields diagnostics read from a run's analyze call. */
export type MonitoredCall = {
  call: number;
  command: string;
  rc: number | null;
  startTime: number | null;
  endTime: number | null;
  firstFrame: number;
  endFrame: number | null;
  monitor?: AnalyzeMonitor | null;
};

export type Attempt = {
  call: MonitoredCall;
  monitor: AnalyzeMonitor | null;
  failed: boolean;
  /** This call followed a failed call: the script is retrying. */
  retry: boolean;
  /** For a failed call: a later call succeeded before the next failure. */
  recovered: boolean;
  iterations: number | null;
  rate: Rate | null;
};

export type Finding = { level: "error" | "warn" | "info"; title: string; detail?: string; call?: number };

export type Diagnosis = {
  attempts: Attempt[];
  monitored: number;
  failed: Attempt[];
  retries: number;
  recovered: number;
  meanIterations: number | null;
  maxIterations: number | null;
  worst: Attempt | null;
  latest: Attempt | null;
  findings: Finding[];
};

/** Diagnostics across all calls of a run. */
export function diagnose(calls: readonly MonitoredCall[]): Diagnosis {
  const attempts: Attempt[] = calls.map((call, i) => {
    const monitor = call.monitor ?? null;
    const norms = monitor?.norms.length ? monitor.norms : (monitor?.steps.at(-1)?.norms ?? []);
    const iterations = monitor?.iterations ?? monitor?.steps.at(-1)?.iterations ?? (norms.length || null);
    return {
      call,
      monitor,
      failed: call.rc != null && call.rc !== 0,
      retry: i > 0 && calls[i - 1].rc != null && calls[i - 1].rc !== 0,
      recovered: false,
      iterations: monitor ? iterations : null,
      rate: monitor ? convergenceRate(norms) : null,
    };
  });
  for (let i = 0; i < attempts.length; i++) {
    if (!attempts[i].failed) continue;
    for (let j = i + 1; j < attempts.length; j++) {
      if (attempts[j].failed) continue;
      if (attempts[j].call.rc === 0) attempts[i].recovered = true;
      break;
    }
  }
  const monitored = attempts.filter((a) => a.monitor);
  const its = monitored.map((a) => a.iterations).filter((v): v is number => v != null);
  const failed = attempts.filter((a) => a.failed);
  const worst = monitored.reduce<Attempt | null>(
    (w, a) => ((a.iterations ?? -1) > (w?.iterations ?? -1) ? a : w),
    null,
  );
  const latest = monitored.at(-1) ?? null;
  const findings: Finding[] = [];
  const retries = attempts.filter((a) => a.retry).length;
  const recovered = failed.filter((a) => a.recovered).length;

  const unrecovered = failed.filter((a) => !a.recovered);
  if (unrecovered.length) {
    const a = unrecovered[0];
    const kind = a.rate?.kind;
    findings.push({
      level: "error",
      call: a.call.call,
      title: `analyze #${a.call.call} failed${a.iterations != null ? ` after ${a.iterations} iterations` : ""}${
        kind && kind !== "none" ? `; the norm was ${RATE_TEXT[kind]}` : ""
      }`,
      detail: advice(a),
    });
  }
  if (failed.length && recovered)
    findings.push({
      level: "warn",
      title: `${recovered} of ${failed.length} failed call${failed.length === 1 ? "" : "s"} recovered on retry`,
      detail:
        "The script retried after a failure and carried on. Check the retried steps: a looser test or a different algorithm can hide a real instability.",
      call: failed.find((a) => a.recovered)?.call.call,
    });
  // Failed calls that stop at the same iteration count reached the test's limit.
  const caps = new Map<number, number>();
  for (const a of failed) if (a.iterations != null) caps.set(a.iterations, (caps.get(a.iterations) ?? 0) + 1);
  const cap = [...caps].sort((x, y) => y[1] - x[1])[0];
  if (cap && cap[1] >= 2)
    findings.push({
      level: "warn",
      title: `${cap[1]} failed calls stopped at ${cap[0]} iterations`,
      detail:
        "That is likely the test's iteration limit. Raising it helps only where the norm was still falling.",
    });
  if (its.length >= 4) {
    const mean = its.reduce((x, y) => x + y, 0) / its.length;
    const hard = monitored.filter((a) => (a.iterations ?? 0) > Math.max(2 * mean, mean + 4));
    if (hard.length)
      findings.push({
        level: "info",
        call: hard[0].call.call,
        title: `${hard.length} call${hard.length === 1 ? "" : "s"} needed more than twice the mean ${mean.toFixed(1)} iterations`,
        detail:
          "Spikes in iteration count mark yielding, contact or softening events. Jump to them to see the state.",
      });
  }
  const slow = monitored.filter(
    (a) => !a.failed && (a.rate?.kind === "linear" || a.rate?.kind === "stagnating"),
  );
  if (slow.length && slow.length >= monitored.length / 2 && monitored.length >= 3)
    findings.push({
      level: "info",
      title: "Most calls converge linearly",
      detail:
        latest?.monitor?.algorithm && /modified|initial|broyden|krylov|bfgs/i.test(latest.monitor.algorithm)
          ? `Expected for ${latest.monitor.algorithm}. Newton converges faster when the tangent is accurate.`
          : "Newton should converge quadratically near the solution. A linear rate points to an inexact tangent: an element or material without a consistent tangent, or a modified algorithm.",
    });
  if (!findings.length && monitored.length)
    findings.push({
      level: "info",
      title: `${monitored.length} monitored call${monitored.length === 1 ? "" : "s"} converged`,
      detail: latest?.rate ? `The latest norm history is ${RATE_TEXT[latest.rate.kind]}.` : undefined,
    });
  return {
    attempts,
    monitored: monitored.length,
    failed,
    retries,
    recovered,
    meanIterations: its.length ? its.reduce((x, y) => x + y, 0) / its.length : null,
    maxIterations: its.length ? Math.max(...its) : null,
    worst,
    latest,
    findings,
  };
}

function advice(a: Attempt) {
  switch (a.rate?.kind) {
    case "diverging":
      return "The residual grew. Cut the step (smaller dt or load increment), add a line search (NewtonLineSearch), or check for a mechanism: a missing support or a released DOF.";
    case "stagnating":
      return "The norm stopped falling. The tolerance may be below the norm's numerical floor, or the tangent is poor: try KrylovNewton or ModifiedNewton -initial, or a looser tolerance.";
    case "linear":
    case "superlinear":
    case "quadratic":
      return "The norm was still falling when the call gave up. Raise the iteration limit or cut the step.";
    default:
      return "Check the log for the solver's message, and the model health panel for missing restraints or mass.";
  }
}
