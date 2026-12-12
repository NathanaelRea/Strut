// Pure comparison helpers: absolute and percentage change, history alignment, node matching,
// displacement differences, envelope changes and a line diff for scripts.

export type Change = { base: number; current: number; abs: number; pct: number | null };

/** Change from base to current. pct is null when base is zero or either side is not finite. */
export function change(base: number, current: number): Change {
  const abs = current - base;
  const pct =
    Number.isFinite(base) && Number.isFinite(current) && base !== 0 ? (abs / Math.abs(base)) * 100 : null;
  return { base, current, abs, pct };
}

/** Peak absolute value of y with its index, and the signed max and min. */
export function peakOf(y: ArrayLike<number>) {
  let absMax = 0,
    at = -1,
    max = -Infinity,
    min = Infinity;
  for (let i = 0; i < y.length; i++) {
    const v = y[i];
    if (!Number.isFinite(v)) continue;
    if (v > max) max = v;
    if (v < min) min = v;
    if (Math.abs(v) > absMax || at < 0) {
      absMax = Math.abs(v);
      at = i;
    }
  }
  return { absMax, at, max, min };
}

/** Linear interpolation of ascending (xs, ys) at x; NaN outside the range. */
export function interpAt(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number) {
  const n = Math.min(xs.length, ys.length);
  if (!n || !(x >= xs[0]) || !(x <= xs[n - 1])) return NaN;
  let lo = 0,
    hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  if (xs[hi] === xs[lo]) return ys[lo];
  return ys[lo] + ((x - xs[lo]) / (xs[hi] - xs[lo])) * (ys[hi] - ys[lo]);
}

/** current - baseline at each current x, baseline interpolated; NaN where it does not overlap. */
export function differenceSeries(
  cx: ArrayLike<number>,
  cy: ArrayLike<number>,
  bx: ArrayLike<number>,
  by: ArrayLike<number>,
) {
  const out = new Float64Array(cx.length);
  for (let i = 0; i < cx.length; i++) out[i] = cy[i] - interpAt(bx, by, cx[i]);
  return out;
}

/** Root mean square of the finite values. */
export function rms(y: ArrayLike<number>) {
  let sum = 0,
    n = 0;
  for (let i = 0; i < y.length; i++)
    if (Number.isFinite(y[i])) {
      sum += y[i] * y[i];
      n++;
    }
  return n ? Math.sqrt(sum / n) : NaN;
}

/** Index of the nearest value in ascending xs. */
export function nearestIndex(xs: ArrayLike<number>, x: number) {
  const n = xs.length;
  if (!n) return -1;
  let lo = 0,
    hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(xs[lo - 1] - x) <= Math.abs(xs[lo] - x)) lo--;
  return lo;
}

type GeometryLike = { nodeIds: ArrayLike<number>; coords: ArrayLike<number> };

/** Values per node in frame data: coordinates and displacements share this width. */
export const componentsOf = (g: GeometryLike) =>
  g.nodeIds.length ? Math.max(1, Math.round(g.coords.length / g.nodeIds.length)) : 0;

/** For each current node, the baseline node index with the same tag, or -1. */
export function matchNodes(base: GeometryLike, current: GeometryLike) {
  const index = new Map<number, number>();
  for (let i = 0; i < base.nodeIds.length; i++) index.set(base.nodeIds[i], i);
  const out = new Int32Array(current.nodeIds.length);
  let matched = 0;
  for (let i = 0; i < out.length; i++) {
    out[i] = index.get(current.nodeIds[i]) ?? -1;
    if (out[i] >= 0) matched++;
  }
  return Object.assign(out, { matched });
}

/** |u_current - u_baseline| per current node; NaN for unmatched nodes. */
export function displacementDifference(
  current: ArrayLike<number>,
  base: ArrayLike<number>,
  map: Int32Array,
  cw: number,
  bw: number,
) {
  const out = new Float32Array(map.length);
  const w = Math.min(cw, bw);
  let max = 0;
  for (let i = 0; i < map.length; i++) {
    const j = map[i];
    if (j < 0) {
      out[i] = NaN;
      continue;
    }
    let sum = 0;
    for (let k = 0; k < w; k++) {
      const d = (current[i * cw + k] ?? 0) - (base[j * bw + k] ?? 0);
      sum += d * d;
    }
    out[i] = Math.sqrt(sum);
    if (out[i] > max) max = out[i];
  }
  return Object.assign(out, { max });
}

/** Magnitude of each node's displacement vector. */
export function magnitudes(frame: ArrayLike<number>, n: number, w: number) {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let k = 0; k < w; k++) sum += (frame[i * w + k] ?? 0) ** 2;
    out[i] = Math.sqrt(sum);
  }
  return out;
}

/** Envelope with four values per node (|ux|, |uy|, |uz|, |u|) from a set of frames. */
export function envelopeFromFrames(frames: Iterable<ArrayLike<number>>, n: number, w: number) {
  const out = new Float32Array(4 * n);
  for (const f of frames)
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let k = 0; k < Math.min(w, 3); k++) {
        const v = f[i * w + k] ?? 0;
        if (Math.abs(v) > out[4 * i + k]) out[4 * i + k] = Math.abs(v);
        sum += v * v;
      }
      const m = Math.sqrt(sum);
      if (m > out[4 * i + 3]) out[4 * i + 3] = m;
    }
  return out;
}

export const ENVELOPE_COMPONENTS = ["|ux|", "|uy|", "|uz|", "|u|"];

export type GoverningRow = {
  component: string;
  baseNode: number | null;
  currentNode: number | null;
  change: Change;
  /** The governing location moved to another node. */
  moved: boolean;
};

/** The governing (largest) envelope value per component in each run, with its change. */
export function governingChanges(
  baseEnv: ArrayLike<number>,
  baseIds: ArrayLike<number>,
  curEnv: ArrayLike<number>,
  curIds: ArrayLike<number>,
): GoverningRow[] {
  const peak = (env: ArrayLike<number>, ids: ArrayLike<number>, k: number) => {
    let value = 0,
      node: number | null = null;
    for (let i = 0; i < ids.length; i++) {
      const v = env[4 * i + k];
      if (Number.isFinite(v) && (node == null || v > value)) {
        value = v;
        node = ids[i];
      }
    }
    return { value, node };
  };
  return ENVELOPE_COMPONENTS.map((component, k) => {
    const b = peak(baseEnv, baseIds, k),
      c = peak(curEnv, curIds, k);
    return {
      component,
      baseNode: b.node,
      currentNode: c.node,
      change: change(b.value, c.value),
      moved: b.node != null && c.node != null && b.node !== c.node,
    };
  });
}

export type NodeChange = { node: number; change: Change };

/** Per node changes of one envelope component, largest absolute change first. */
export function nodeEnvelopeChanges(
  baseEnv: ArrayLike<number>,
  curEnv: ArrayLike<number>,
  curIds: ArrayLike<number>,
  map: Int32Array,
  component = 3,
  limit = 200,
): NodeChange[] {
  const rows: NodeChange[] = [];
  for (let i = 0; i < map.length; i++) {
    const j = map[i];
    if (j < 0) continue;
    rows.push({ node: curIds[i], change: change(baseEnv[4 * j + component], curEnv[4 * i + component]) });
  }
  rows.sort((a, b) => Math.abs(b.change.abs) - Math.abs(a.change.abs) || a.node - b.node);
  return rows.slice(0, limit);
}

/* ------------------------------------------------------------------ script diff */

export type DiffOp = { kind: "eq" | "add" | "del"; a: number | null; b: number | null; text: string };

/**
 * Line diff with Myers' O(ND) algorithm. a and b are line numbers (1-based) in each text.
 * Common prefix and suffix are trimmed first; past maxCost edits it falls back to replacing
 * the middle block, so huge rewrites stay fast.
 */
export function diffLines(before: string, after: string, maxCost = 4000): DiffOp[] {
  const A = before.split(/\r?\n/),
    B = after.split(/\r?\n/);
  let pre = 0;
  while (pre < A.length && pre < B.length && A[pre] === B[pre]) pre++;
  let post = 0;
  while (post < A.length - pre && post < B.length - pre && A[A.length - 1 - post] === B[B.length - 1 - post])
    post++;
  const ops: DiffOp[] = [];
  for (let i = 0; i < pre; i++) ops.push({ kind: "eq", a: i + 1, b: i + 1, text: A[i] });
  const a = A.slice(pre, A.length - post),
    b = B.slice(pre, B.length - post);
  const middle = myers(a, b, maxCost);
  for (const op of middle)
    ops.push({
      kind: op.kind,
      a: op.a == null ? null : op.a + pre + 1,
      b: op.b == null ? null : op.b + pre + 1,
      text: op.text,
    });
  for (let i = 0; i < post; i++) {
    const ai = A.length - post + i,
      bi = B.length - post + i;
    ops.push({ kind: "eq", a: ai + 1, b: bi + 1, text: A[ai] });
  }
  return ops;
}

function myers(a: string[], b: string[], maxCost: number): DiffOp[] {
  const n = a.length,
    m = b.length;
  const replace = (): DiffOp[] => [
    ...a.map((text, i) => ({ kind: "del" as const, a: i, b: null, text })),
    ...b.map((text, j) => ({ kind: "add" as const, a: null, b: j, text })),
  ];
  if (!n || !m) return replace();
  const max = Math.min(n + m, maxCost);
  const offset = max + 1;
  let v: Int32Array = new Int32Array(2 * max + 3);
  const trace: Int32Array[] = [];
  let found = -1;
  for (let d = 0; d <= max && found < 0; d++) {
    trace.push(v.slice());
    for (let k = -d; k <= d; k += 2) {
      let x =
        k === -d || (k !== d && v[offset + k - 1] < v[offset + k + 1])
          ? v[offset + k + 1]
          : v[offset + k - 1] + 1;
      let y = x - k;
      while (x < n && y < m && a[x] === b[y]) {
        x++;
        y++;
      }
      v[offset + k] = x;
      if (x >= n && y >= m) {
        found = d;
        break;
      }
    }
  }
  if (found < 0) return replace();
  trace.push(v);
  const ops: DiffOp[] = [];
  let x = n,
    y = m;
  for (let d = found; d > 0; d--) {
    v = trace[d];
    const k = x - y;
    const prevK = k === -d || (k !== d && v[offset + k - 1] < v[offset + k + 1]) ? k + 1 : k - 1;
    const prevX = v[offset + prevK],
      prevY = prevX - prevK;
    while (x > prevX && y > prevY) {
      x--;
      y--;
      ops.push({ kind: "eq", a: x, b: y, text: a[x] });
    }
    if (x === prevX) {
      y--;
      ops.push({ kind: "add", a: null, b: y, text: b[y] });
    } else {
      x--;
      ops.push({ kind: "del", a: x, b: null, text: a[x] });
    }
  }
  while (x > 0 && y > 0) {
    x--;
    y--;
    ops.push({ kind: "eq", a: x, b: y, text: a[x] });
  }
  return ops.reverse();
}

export type Hunk = { ops: DiffOp[]; aStart: number; bStart: number; skippedBefore: number };

/** Group a diff into hunks with `context` unchanged lines around each change. */
export function diffHunks(ops: DiffOp[], context = 3): Hunk[] {
  const changed = ops.map((op) => op.kind !== "eq");
  const keep = new Uint8Array(ops.length);
  for (let i = 0; i < ops.length; i++)
    if (changed[i])
      for (let j = Math.max(0, i - context); j <= Math.min(ops.length - 1, i + context); j++) keep[j] = 1;
  const hunks: Hunk[] = [];
  let i = 0,
    last = 0;
  while (i < ops.length) {
    if (!keep[i]) {
      i++;
      continue;
    }
    const start = i;
    while (i < ops.length && keep[i]) i++;
    const slice = ops.slice(start, i);
    hunks.push({
      ops: slice,
      aStart: slice.find((op) => op.a != null)?.a ?? 0,
      bStart: slice.find((op) => op.b != null)?.b ?? 0,
      skippedBefore: start - last,
    });
    last = i;
  }
  return hunks;
}

export const diffStats = (ops: DiffOp[]) => ({
  added: ops.filter((op) => op.kind === "add").length,
  removed: ops.filter((op) => op.kind === "del").length,
});

/* ------------------------------------------------------------------ units */

/** Normalised units record, or null when the run did not report any. */
export function unitsOf(units: unknown): Record<string, string> | null {
  if (!units || typeof units !== "object") return null;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(units as Record<string, unknown>))
    if (typeof v === "string" && v) out[k] = v;
  return Object.keys(out).length ? out : null;
}

/** Keys whose units differ between two runs. Missing units on either side never mismatch. */
export function unitMismatch(a: Record<string, string> | null, b: Record<string, string> | null) {
  if (!a || !b) return [];
  return [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((k) => a[k] && b[k] && a[k] !== b[k]);
}

export const unitsLabel = (u: Record<string, string> | null) =>
  u
    ? ["force", "length", "time", "mass"]
        .map((k) => u[k])
        .filter(Boolean)
        .join(", ")
    : "";
