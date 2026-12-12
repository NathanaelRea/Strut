// The transport's time axis. Pure functions: no DOM, no app state.
//
// The axis is a unit interval u in [0, 1] split into one group per `analyze` call.
// Analysis time restarts between calls (loadConst -time 0) and static analyses have
// only pseudo-time, so one global time axis would fold back on itself. Instead:
//   * a transient group is linear in its own analysis time, so its ticks read real time;
//   * a static group is linear in step, since its pseudo-time may
//     stall or reverse under displacement control;
//   * each group's width is its duration (static steps count at the 24 fps fallback),
//     but never less than a minimum, so a 10-step gravity call stays visible beside a
//     40 s earthquake;
//   * a call that is still running, failed or was cancelled spans its declared steps,
//     so the part not computed yet (or never reached) shows as its own region.
// Calls merge into groups only when there are more calls than the width can label.
// Every available frame gets a monotonic position uOf[k], so the per-tick work is a lookup.

import { niceTicks, tickFormatter, formatInt, formatNumber } from "../../ui/index.js";

export const FALLBACK_FPS = 24;
const MIN_PX = 72;
const MIN_PX_WIDE = 120;
const MIN_TICK_PX = 64;

/** Time step of a transient `analyze N dt` command, or NaN. */
export function commandDt(command) {
  const m = /^\s*analyze\s+\S+\s+(\S+)/.exec(command ?? "");
  const v = m ? Number(m[1]) : NaN;
  return v > 0 ? v : NaN;
}
/** "static" for `analyze N`, "transient" for `analyze N dt`, null when the command is unknown. */
export function commandKind(command) {
  if (!command || !/^\s*analyze\b/.test(command)) return null;
  return /^\s*analyze\s+\S+\s+\S+/.test(command) ? "transient" : "static";
}

function callStatus(c, last, runStatus, live) {
  if (c.rc != null) return c.rc === 0 ? "ok" : "failed";
  if (last && live) return "live";
  if (!last) return "ok";
  return runStatus === "cancelled" ? "cancelled" : runStatus === "failed" ? "stopped" : "ok";
}

/** Merge consecutive calls whose key matches. Earlier-domain calls always merge. */
function mergeBy(groups, key) {
  const out = [];
  for (const g of groups) {
    const prev = out.at(-1);
    if (prev && prev.earlier === g.earlier && (g.earlier || (key(prev) === key(g) && key(g) != null)))
      out[out.length - 1] = { ...prev, calls: [...prev.calls, ...g.calls], f1: g.f1 };
    else out.push(g);
  }
  return out;
}

/**
 * buildAxis(run, { live, width, timeUnit }) -> axis
 * run: the app's run slice (calls, firstFrame, count, times, status).
 * axis: { groups, uOf, firstFrame, count, liveU, empty }
 */
export function buildAxis(run, { live = false, width = 800, timeUnit = "" } = {}) {
  const { firstFrame, count, times } = run;
  const sorted = run.calls.slice().sort((a, b) => a.call - b.call);
  let calls = sorted.map((c, i) => {
    const f0 = c.firstFrame ?? firstFrame;
    let f1 = Math.max(f0, Math.min(count, c.endFrame ?? f0));
    const next = sorted[i + 1];
    if (!next) f1 = Math.max(f1, count);
    else if (next.firstFrame != null) f1 = Math.min(f1, Math.max(f0, next.firstFrame));
    const last = i === sorted.length - 1;
    return {
      ...c,
      f0,
      f1,
      kind: c.kind ?? commandKind(c.command),
      dt: commandDt(c.command),
      status: callStatus(c, last, run.status, live),
      earlier: f0 < firstFrame,
    };
  });
  if (!calls.length && count > firstFrame)
    calls = [
      {
        call: 0,
        command: "",
        steps: null,
        rc: null,
        f0: firstFrame,
        f1: count,
        kind: null,
        dt: NaN,
        status: live ? "live" : "ok",
        earlier: false,
        stepsDone: count - firstFrame,
      },
    ];
  if (!calls.length)
    return { groups: [], uOf: new Float64Array(0), firstFrame, count, liveU: null, empty: true };

  let groups = calls.map((c) => ({ calls: [c], earlier: c.earlier, f0: c.f0, f1: c.f1 }));
  const fit = Math.max(1, Math.floor(width / 44));
  groups = mergeBy(groups, () => null);
  if (groups.length > fit) groups = mergeBy(groups, (g) => g.calls[0].command);
  if (groups.length > fit) groups = mergeBy(groups, (g) => g.calls[0].kind ?? "static");
  if (groups.length > fit) groups = mergeBy(groups, () => "all");

  // Local coordinates: time for transient groups, step for static and mixed ones.
  const coord = new Float64Array(Math.max(0, count));
  for (const g of groups) {
    const kinds = new Set(g.calls.map((c) => c.kind ?? "static"));
    g.kind = g.earlier ? "earlier" : kinds.size === 1 ? [...kinds][0] : "mixed";
    g.f0 = Math.max(g.calls[0].f0, firstFrame);
    g.f1 = Math.max(g.f0, g.calls.at(-1).f1);
    if (g.earlier) {
      g.f0 = g.f1 = firstFrame;
      g.c0 = 0;
      g.c1 = g.cDone = 1;
      g.weight = 0;
      continue;
    }
    const first = g.calls[0],
      lastCall = g.calls.at(-1);
    const transient = g.kind === "transient";
    let c0 = 0;
    if (transient) {
      const t = times[first.f0];
      c0 =
        Number.isFinite(t) && Number.isFinite(first.dt) && first.f1 > first.f0
          ? t - first.dt
          : Number.isFinite(first.startTime)
            ? first.startTime
            : Number.isFinite(t)
              ? t
              : 0;
    }
    g.c0 = c0;
    let c = c0,
      real = true,
      sumAdv = 0,
      n = 0;
    for (const call of g.calls) {
      for (let k = Math.max(call.f0, firstFrame); k < call.f1; k++) {
        let adv = 1;
        if (transient) {
          const prev = k === g.f0 ? c0 : times[k - 1];
          const d = times[k] - prev;
          if (d > 0 && Number.isFinite(d) && (k !== call.f0 || call === first || Number.isFinite(call.dt)))
            adv = d;
          else {
            adv = call.dt > 0 ? call.dt : 1 / FALLBACK_FPS;
            real = false;
          }
        }
        c += adv;
        coord[k] = c;
        sumAdv += adv;
        n++;
      }
    }
    // A later call in a transient group that restarted time breaks the time labels.
    if (transient)
      for (let i = 1; i < g.calls.length && real; i++) {
        const k = g.calls[i].f0;
        if (k < g.calls[i].f1 && k > g.f0 && !(times[k] > times[k - 1])) real = false;
      }
    g.monotonic = transient && real;
    g.cDone = c;
    const done = lastCall.f1 - Math.max(lastCall.f0, firstFrame);
    const remaining =
      lastCall.status === "ok" || lastCall.steps == null ? 0 : Math.max(0, lastCall.steps - done);
    const step = transient ? (lastCall.dt > 0 ? lastCall.dt : n ? sumAdv / n : 1 / FALLBACK_FPS) : 1;
    g.c1 = c + remaining * step;
    if (!(g.c1 > g.c0)) g.c1 = g.c0 + (transient ? step : 1);
    g.weight = transient ? g.c1 - g.c0 : (g.c1 - g.c0) / FALLBACK_FPS;
  }

  // Widths: proportional to duration, with a floor so short calls stay readable.
  const minPx = width >= 900 ? MIN_PX_WIDE : MIN_PX;
  const m = Math.min(minPx / Math.max(1, width), 0.8 / groups.length);
  const fixed = new Set();
  for (let pass = 0; pass <= groups.length; pass++) {
    const rest = 1 - fixed.size * m;
    const total = groups.reduce((s, g, i) => s + (fixed.has(i) ? 0 : g.weight), 0);
    let grew = false;
    groups.forEach((g, i) => {
      if (fixed.has(i)) {
        g.frac = m;
        return;
      }
      g.frac = total > 0 ? (rest * g.weight) / total : rest / (groups.length - fixed.size);
      if (g.frac < m) {
        fixed.add(i);
        grew = true;
      }
    });
    if (!grew) break;
  }
  let u = 0;
  for (const g of groups) {
    g.u0 = u;
    u += g.frac;
    g.u1 = u;
  }
  groups.at(-1).u1 = 1;

  const uOf = new Float64Array(Math.max(0, count)).fill(NaN);
  for (const g of groups) {
    if (g.earlier) continue;
    const scale = (g.u1 - g.u0) / (g.c1 - g.c0);
    g.at = (c) => g.u0 + (c - g.c0) * scale;
    for (let k = g.f0; k < g.f1; k++) uOf[k] = g.at(coord[k]);
    g.uDone = g.at(g.cDone);
  }
  for (const g of groups) {
    describe(g, timeUnit, firstFrame);
    if ((g.u1 - g.u0) * width < 116) g.label = g.short;
  }
  ticks(groups, width, times);
  const lastG = groups.at(-1);
  const liveU =
    live && count > firstFrame && lastG.calls.at(-1).status === "live"
      ? uOf[count - 1]
      : live
        ? (lastG.uDone ?? null)
        : null;
  return { groups, uOf, coord, firstFrame, count, liveU, empty: false };
}

function describe(g, unit, firstFrame) {
  const c = g.calls[0],
    last = g.calls.at(-1);
  const u = unit ? ` ${unit}` : "";
  if (g.earlier) {
    g.label = g.calls.length === 1 ? `#${c.call} earlier model` : `#${c.call}–#${last.call} earlier model`;
    g.short = "earlier";
    g.title = "These analyze calls ran on a model that was later wiped. Their frames are not kept.";
    return;
  }
  const done = last.f1 - last.f0;
  const kind = g.kind === "transient" ? "transient" : g.kind === "static" ? "static" : "analyze";
  const steps = last.steps != null ? formatInt(last.steps) : "?";
  const name = g.calls.length === 1 ? (c.call ? `#${c.call}` : "run") : `#${c.call}–#${last.call}`;
  let label, tone, rest;
  if (last.status === "live") {
    tone = "running";
    label =
      g.calls.length === 1
        ? `${name} ${kind} · ${formatInt(done)} / ${steps}`
        : `${name} · ${formatInt(g.calls.length)} calls`;
    rest = `Not computed yet: steps ${formatInt(done + 1)} to ${steps}`;
  } else if (last.status === "failed") {
    tone = "failed";
    label = `${name} failed at step ${formatInt(done)} · rc ${last.rc}`;
    rest = `Not reached: analyze failed at step ${formatInt(done)} with result code ${last.rc}`;
  } else if (last.status === "cancelled") {
    tone = "cancelled";
    label = `${name} cancelled at step ${formatInt(done)}`;
    rest = `Not computed: the run was cancelled at step ${formatInt(done)} of ${steps}`;
  } else if (last.status === "stopped") {
    tone = "failed";
    label = `${name} stopped at step ${formatInt(done)}`;
    rest = `Not computed: the run ended at step ${formatInt(done)} of ${steps}`;
  } else {
    label =
      g.calls.length === 1
        ? `${name} ${kind} · ${formatInt(done)} step${done === 1 ? "" : "s"}`
        : `${name} · ${formatInt(g.calls.length)} calls`;
  }
  const st = last.status;
  g.short =
    g.calls.length > 1
      ? `${name} · ${formatInt(g.calls.length)}`
      : st === "live"
        ? `${name} · ${formatInt(done)}/${steps}`
        : st === "failed"
          ? `${name} failed`
          : st === "cancelled"
            ? `${name} cancelled`
            : st === "stopped"
              ? `${name} stopped`
              : `${name} ${kind}`;
  g.tone = tone;
  g.label = label;
  g.restTitle = rest;
  const lines = [
    g.calls.length === 1
      ? `analyze #${c.call || "?"}: ${c.command || "command not reported"}`
      : `analyze #${c.call} to #${last.call}: ${formatInt(g.calls.length)} calls, merged to fit`,
  ];
  if (g.kind === "transient") {
    lines.push(`Transient${g.calls.length === 1 && c.dt > 0 ? `, Δt ${formatNumber(c.dt)}${u}` : ""}`);
    if (g.f1 > g.f0)
      lines.push(
        g.monotonic
          ? `Time ${formatNumber(g.c0)}${u} to ${formatNumber(g.cDone)}${u}`
          : "Time restarts inside this group",
      );
  } else if (g.kind === "static") lines.push("Steps on the axis · t* (static) is domain pseudo-time");
  lines.push(`Steps ${formatInt(done)}${last.steps != null ? ` of ${steps}` : ""}`);
  if (g.f1 > g.f0)
    lines.push(`Frames ${formatInt(g.f0 - firstFrame + 1)} to ${formatInt(g.f1 - firstFrame)}`);
  if (g.calls.length === 1 && c.rc != null) lines.push(`Result code ${c.rc}`);
  g.title = lines.join("\n");
}

function ticks(groups, width, times) {
  let right = -Infinity;
  for (let i = 0; i < groups.length; i++) {
    const g = groups[i],
      px = (g.u1 - g.u0) * width;
    g.ticks = [];
    if (g.earlier || px < 24) continue;
    const pxPerC = px / (g.c1 - g.c0);
    const labels = g.kind === "transient" ? g.monotonic : true;
    const isLast = i === groups.length - 1;
    const n = Math.max(1, Math.floor(px / MIN_TICK_PX));
    let { ticks: values, step } = niceTicks(g.c0, g.c1, n + 1);
    if (g.kind !== "transient") {
      step = Math.max(1, Math.round(step));
      values = values.filter((v) => Number.isInteger(v));
    }
    const fmt = tickFormatter(step, Math.max(Math.abs(g.c0), Math.abs(g.c1)));
    const add = (u, v, major) => {
      let label = labels ? (g.kind === "transient" ? "t " : "step ") + fmt(v) : "";
      if (g.kind === "static") {
        const index = g.f0 + v - 1;
        if (index >= g.f0 && index < g.f1 && Number.isFinite(times[index]))
          label = "t* (static) " + formatNumber(times[index]);
      }
      const half = label.length * 3.8;
      if (u * width - half < right + 5) label = "";
      if (label) right = u * width + half;
      g.ticks.push({ u, label, major });
    };
    if (g.kind === "transient") add(g.u0, g.c0, i > 0);
    else if (g.f1 > g.f0) add(g.at(1), 1, i > 0);
    for (const v of values) {
      const x = (v - g.c0) * pxPerC;
      if ((g.kind !== "transient" && v <= 1) || x < 28 || (!isLast && px - x < 44) || x > px + 0.5) continue;
      add(g.at(v), v, false);
    }
  }
}

/** Index of the group holding absolute frame k (binary search on f0), or -1. */
export function groupOf(axis, k) {
  const gs = axis.groups;
  let lo = 0,
    hi = gs.length - 1,
    best = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1,
      g = gs[mid];
    if (g.earlier || g.f0 <= k) {
      if (!g.earlier) best = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return best;
}

/** Nearest available frame to axis position u. */
export function frameAt(axis, u) {
  const { uOf, firstFrame, count } = axis;
  if (count <= firstFrame) return -1;
  let lo = firstFrame,
    hi = count - 1;
  if (!(u > uOf[lo])) return lo;
  if (u >= uOf[hi]) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (uOf[mid] <= u) lo = mid;
    else hi = mid;
  }
  return u - uOf[lo] <= uOf[hi] - u ? lo : hi;
}

/**
 * Axis ranges covered by frames for which has(k) is true. Each frame covers the step that
 * ends at it. Ranges closer than minGap merge, so a sparse cache reads as a few bars.
 */
export function bufferedRanges(axis, has, minGap = 0) {
  const out = [];
  const { uOf } = axis;
  const push = (a, b) => {
    const prev = out.at(-1);
    if (prev && a - prev[1] <= minGap) prev[1] = b;
    else out.push([a, b]);
  };
  let start = null,
    end = null;
  for (const g of axis.groups) {
    if (g.earlier) continue;
    for (let k = g.f0; k < g.f1; k++) {
      if (!has(k)) {
        if (start != null) {
          push(start, end);
          start = null;
        }
        continue;
      }
      const a = k === g.f0 ? g.u0 : uOf[k - 1];
      if (start == null) start = a;
      end = uOf[k];
    }
    if (start != null) {
      push(start, end);
      start = null;
    }
  }
  return out;
}
