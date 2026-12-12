// Console helpers: state watching, time formatting and engine error references.
import * as ui from "../../ui/index.js";

/** Subscribe to a tuple of stable values; paint(snapshot) runs when any of them changes. */
export function watch(app, select, paint) {
  let previous;
  return app.select(
    (s) => {
      const next = select(s);
      if (!previous || next.length !== previous.length || next.some((v, i) => !Object.is(v, previous[i])))
        previous = next;
      return previous;
    },
    (_, snapshot) => paint(snapshot),
  );
}

/** Elapsed run time for log rows: "4.21", "12.40", "1:02.4", "1:02:03". */
export function stamp(ms) {
  if (!Number.isFinite(ms)) return "";
  const s = Math.max(0, ms) / 1000;
  if (s < 60) return s.toFixed(2);
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}:${(s % 60).toFixed(1).padStart(4, "0")}`;
  return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

/** Whole-second countdowns: "8 s", "2 min 14 s", "1 h 3 min". */
export function remaining(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return null;
  const s = Math.max(0, Math.ceil(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${s % 60} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** Analysis time with the user's digits and time unit. */
export function analysisTime(v, view) {
  if (v == null || !Number.isFinite(v)) return "–";
  return ui.formatNumber(v, { digits: view.digits, unit: view.units.time || undefined });
}

export const scriptName = (path) => (path ? path.slice(path.lastIndexOf("/") + 1) : "");

const FILE_LINE = /\(file "([^"]+)" line (\d+)\)/;
const TRACE = /^\s|^while executing|^invoked from within|^"|^\(/;
/** True when two engine paths name the same file (one may be absolute). */
export const samePath = (a, b) => !!a && !!b && (a === b || a.endsWith("/" + b) || b.endsWith("/" + a));

/**
 * The first Tcl error location in the run log: { path, line, message, trace }.
 * message is the first line of the error block; trace is the block up to the location.
 * Prefers a location in `preferPath` when the trace names several files.
 */
export function errorRef(lines, preferPath) {
  const flat = [];
  for (const e of lines) {
    if (e.kind !== "log") continue;
    for (const text of e.text.split("\n")) flat.push({ text, error: e.level === "error" });
  }
  let hit = -1,
    fallback = -1;
  for (let i = 0; i < flat.length; i++) {
    const m = flat[i].error && FILE_LINE.exec(flat[i].text);
    if (!m) continue;
    if (fallback < 0) fallback = i;
    if (!preferPath || samePath(m[1], preferPath)) {
      hit = i;
      break;
    }
  }
  if (hit < 0) hit = fallback;
  if (hit < 0) return null;
  let start = hit;
  while (start > 0 && flat[start - 1].error) start--;
  const block = flat.slice(start, hit + 1).map((x) => x.text);
  const [, path, line] = FILE_LINE.exec(flat[hit].text);
  const message = block.find((t) => t.trim() && !TRACE.test(t)) ?? block[0];
  return { path, line: Number(line), message: message.trim(), trace: block.join("\n") };
}
