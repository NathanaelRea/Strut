// Fuzzy matching and CSV export. Pure functions plus one download helper.

/**
 * fuzzyMatch("dbc3", "DispBeamColumn3d") -> { score, indices } or null.
 * Characters must appear in order. Scores favour word starts, camel humps,
 * consecutive runs and early matches; an exact substring wins outright.
 */
export function fuzzyMatch(query, text) {
  if (!query) return { score: 0, indices: [] };
  const q = query.toLowerCase();
  const t = text.toLowerCase();
  const sub = t.indexOf(q);
  if (sub >= 0) {
    const indices = [];
    for (let i = 0; i < q.length; i++) indices.push(sub + i);
    const boundary = sub === 0 || isBoundary(text, sub);
    return { score: 1000 + (boundary ? 200 : 0) - sub - (t.length - q.length) * 0.5, indices };
  }
  return scan(q, t, text, true) || scan(q, t, text, false);
}

function scan(q, t, text, preferBoundary) {
  const indices = [];
  let score = 0;
  let ti = 0;
  let prev = -2;
  for (let qi = 0; qi < q.length; qi++) {
    const c = q[qi];
    if (c === " ") continue;
    let first = -1;
    let best = -1;
    for (let j = ti; j < t.length; j++) {
      if (t[j] !== c) continue;
      if (first < 0) first = j;
      if (!preferBoundary || j === prev + 1 || isBoundary(text, j)) {
        best = j;
        break;
      }
    }
    const found = best >= 0 ? best : first;
    if (found < 0) return null;
    score += found === prev + 1 ? 15 : 0;
    score += isBoundary(text, found) ? 20 : 0;
    score -= Math.min(found - ti, 10);
    indices.push(found);
    prev = found;
    ti = found + 1;
  }
  return { score: score - t.length * 0.2, indices };
}

function isBoundary(text, i) {
  if (i === 0) return true;
  const a = text[i - 1];
  const b = text[i];
  if (/[\s_\-./:#]/.test(a)) return true;
  if (/[a-z]/.test(a) && /[A-Z]/.test(b)) return true;
  if (/[a-zA-Z]/.test(a) && /[0-9]/.test(b)) return true;
  return false;
}

/** Filter and rank items. key(item) -> string. Returns [{ item, score, indices }]. */
export function fuzzyFilter(items, query, key = (x) => String(x)) {
  const out = [];
  for (const item of items) {
    const m = fuzzyMatch(query, key(item));
    if (m) out.push({ item, score: m.score, indices: m.indices });
  }
  if (query) out.sort((a, b) => b.score - a.score);
  return out;
}

/**
 * CSV text from rows. columns: [{ key | get(row), title }] or omitted for arrays of arrays.
 * Numbers are written with full precision (String(v)), never formatted for display.
 */
export function toCSV(rows, columns) {
  const esc = (v) => {
    if (v == null) return "";
    const s = typeof v === "number" ? (Number.isFinite(v) ? String(v) : "") : String(v);
    return /[",\n\r]/.test(s) || /^\s|\s$/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [];
  if (columns) {
    lines.push(columns.map((c) => esc(c.title ?? c.key)).join(","));
    for (const r of rows) lines.push(columns.map((c) => esc(c.get ? c.get(r) : r[c.key])).join(","));
  } else {
    for (const r of rows) lines.push(r.map(esc).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/** Save text or a Blob as a file. */
export function download(filename, data, type = "text/csv;charset=utf-8") {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
