type Stats = { ratio: number; ci_low?: number; ci_high?: number };
export interface HistoryRow {
  date: string;
  main_sha: string;
  anchor_sha: string;
  cpu_model?: string;
  cpu_simd?: string;
  geomean?: Stats;
  cases?: Record<string, Stats>;
}
export type Point = { v: number; lo: number | null; hi: number | null } | null;
type Simd = keyof typeof SIMD_LABEL;

export const SIMD_LABEL = { avx512: "AVX-512", avx2: "AVX2", other: "Other" };
const SIMD_ORDER: Simd[] = ["avx512", "avx2", "other"];

export function parseHistory(text: string): HistoryRow[] {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    rows.push(JSON.parse(line));
  }
  return rows;
}

// Widest SIMD the model supports. Used for rows recorded before cpu_simd existed.
export function inferSimd(model?: string): Simd {
  const m = String(model || "").toUpperCase();
  if (/EPYC\s+9\w{3}/.test(m) || /EPYC\s+[48]\w{2}4/.test(m)) return "avx512"; // Zen4/Zen5
  if (/EPYC\s+7\w{2}[1-3]/.test(m)) return "avx2"; // Zen1-Zen3
  if (/XEON.*PLATINUM\s+8\d{3}/.test(m)) return "avx512"; // Xeon Scalable
  if (/XEON(\(R\))?\s+6\d{3}E/.test(m)) return "avx2"; // Xeon 6 E-cores
  if (/XEON(\(R\))?\s+6\d{3}/.test(m)) return "avx512"; // Xeon 6 P-cores
  return "other";
}

const simdOf = (row: HistoryRow): Simd =>
  SIMD_ORDER.find((key) => key === row.cpu_simd) ?? inferSimd(row.cpu_model);

// Filter choices with run counts: all, each SIMD class, each exact model.
export function cpuOptions(rows: HistoryRow[]) {
  const bySimd = new Map<Simd, number>(),
    byModel = new Map<string, { count: number; simd: Simd }>();
  for (const r of rows) {
    const s = simdOf(r),
      mdl = r.cpu_model || "unknown";
    bySimd.set(s, (bySimd.get(s) || 0) + 1);
    if (!byModel.has(mdl)) byModel.set(mdl, { count: 0, simd: s });
    byModel.get(mdl)!.count++;
  }
  return {
    all: rows.length,
    simd: SIMD_ORDER.filter((s) => bySimd.has(s)).map((s) => ({
      key: `simd:${s}`,
      simd: s,
      label: SIMD_LABEL[s],
      count: bySimd.get(s),
    })),
    models: [...byModel]
      .sort((a, b) => b[1].count - a[1].count || a[0].localeCompare(b[0]))
      .map(([mdl, v]) => ({ key: `cpu:${mdl}`, simd: v.simd, label: mdl, count: v.count })),
  };
}

export function filterRows(rows: HistoryRow[], key: string) {
  if (!key || key === "all") return rows;
  if (key.startsWith("simd:")) return rows.filter((r) => simdOf(r) === key.slice(5));
  if (key.startsWith("cpu:")) return rows.filter((r) => (r.cpu_model || "unknown") === key.slice(4));
  return rows;
}

// "#cpu=simd%3Aavx2" -> "simd:avx2"; unknown keys fall back to "all".
export function filterFromHash(hash: string, rows: HistoryRow[]) {
  const key = new URLSearchParams(String(hash || "").replace(/^#/, "")).get("cpu");
  if (!key) return "all";
  const o = cpuOptions(rows);
  return [...o.simd, ...o.models].some((x) => x.key === key) ? key : "all";
}

const pct = (r?: number) => (typeof r === "number" && isFinite(r) ? (r - 1) * 100 : null);

export function toPoint(stats?: Stats): Point {
  if (!stats || pct(stats.ratio) === null) return null;
  const lo = pct(stats.ci_low),
    hi = pct(stats.ci_high);
  const ci = lo !== null && hi !== null;
  return { v: pct(stats.ratio)!, lo: ci ? Math.min(lo, hi) : null, hi: ci ? Math.max(lo, hi) : null };
}

// rows -> commits on x, one series per metric, anchor change positions.
export function shape(rows: HistoryRow[]) {
  const commits = rows.map((r, i) => ({
    i,
    sha: r.main_sha,
    date: r.date,
    anchor: r.anchor_sha,
    cpu: r.cpu_model,
    simd: simdOf(r),
  }));
  const names = [...new Set(rows.flatMap((r) => Object.keys(r.cases || {})))].sort();
  const cases = names.map((name) => ({ name, points: rows.map((r) => toPoint((r.cases || {})[name])) }));
  const anchorChanges = [];
  for (let i = 1; i < commits.length; i++) {
    if (commits[i].anchor !== commits[i - 1].anchor) anchorChanges.push(i);
  }
  return { commits, geomean: rows.map((r) => toPoint(r.geomean)), cases, anchorChanges };
}

// Runs of consecutive indices that share an anchor and pass `ok`.
// Lines and bands never cross an anchor change: values are not comparable.
export function segments(commits: { anchor: string }[], points: Point[], ok: (point: Point) => boolean) {
  const out = [];
  let cur: number[] = [];
  points.forEach((p, i) => {
    const breaks = i > 0 && commits[i].anchor !== commits[i - 1].anchor;
    if (breaks || !ok(p)) {
      if (cur.length) out.push(cur);
      cur = [];
    }
    if (ok(p)) cur.push(i);
  });
  if (cur.length) out.push(cur);
  return out;
}

// Fit the values and zero. CI bounds widen the scale only up to one more
// value-span (min 4 points) each way, so a single wild CI can't flatten the
// line; bands beyond that are clipped and the tooltip has the exact CI.
export function extent(pointLists: Point[][]) {
  let lo = 0,
    hi = 0;
  const all = pointLists.flat().filter((p) => p !== null);
  for (const p of all) {
    lo = Math.min(lo, p.v);
    hi = Math.max(hi, p.v);
  }
  const reach = Math.max(hi - lo, 4);
  let clo = lo,
    chi = hi;
  for (const p of all) {
    if (p.lo !== null) clo = Math.min(clo, Math.max(p.lo, lo - reach));
    if (p.hi !== null) chi = Math.max(chi, Math.min(p.hi, hi + reach));
  }
  const pad = Math.max((chi - clo) * 0.06, 0.5);
  return [clo - pad, chi + pad];
}

export function niceTicks(lo: number, hi: number, target: number) {
  const raw = (hi - lo) / Math.max(target, 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  // Nearest of 1, 2, 5 x 10^k in log space.
  const step = [1, 2, 5, 10]
    .map((m) => m * mag)
    .reduce((a, b) => (Math.abs(Math.log(b / raw)) < Math.abs(Math.log(a / raw)) ? b : a));
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step)
    ticks.push(Math.abs(t) < 1e-9 ? 0 : +t.toFixed(6));
  return ticks;
}

export function fmtPct(v: number | null, digits = 1) {
  if (v === null || v === undefined) return "—";
  const s = Math.abs(v).toFixed(digits);
  if (+s === 0) return (0).toFixed(digits) + "%";
  return (v < 0 ? "−" : "+") + s + "%";
}
