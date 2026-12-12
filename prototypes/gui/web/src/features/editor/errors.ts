// Engine error references and state watching for the editor (features do not share code).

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

const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/**
 * Estimate the line an engine error is about when the engine names none (strut 0.1.2 never does).
 * Returns { line, why } (1-based) or null. Handles unset variables, unknown commands and
 * "command: unsupported kind" messages by finding the first line that uses the name.
 */
export function guessLine(text, message) {
  if (!text || !message) return null;
  const lines = text.split("\n");
  const first = (re) => {
    for (let i = 0; i < lines.length; i++) {
      const code = lines[i].replace(/^\s*#.*$/, "");
      if (re.test(code)) return i + 1;
    }
    return 0;
  };
  let m = /can't (?:read|set) "([^"(]+)(?:\([^"]*\))?": no such (?:variable|element)/.exec(message);
  if (m) {
    const line = first(new RegExp(`\\$(?:\\{${reEsc(m[1])}\\}|${reEsc(m[1])}(?![\\w:]))`));
    return line ? { line, why: `first use of $${m[1]}` } : null;
  }
  m = /invalid command name "([^"]+)"/.exec(message);
  if (m) {
    const line = first(new RegExp(`(?:^\\s*|[;[{]\\s*)${reEsc(m[1])}(?![\\w:])`));
    return line ? { line, why: `first call of ${m[1]}` } : null;
  }
  m = /(?:^|: )(\w+): unsupported (?:\w+ )*?([A-Za-z][\w.-]*)$/.exec(message.trim());
  if (m) {
    const line =
      first(new RegExp(`^\\s*${reEsc(m[1])}\\s+(?:.*\\s)?${reEsc(m[2])}(?![\\w])`)) ||
      first(new RegExp(`^\\s*${reEsc(m[1])}(?![\\w])`));
    return line ? { line, why: `first ${m[1]} command that matches` } : null;
  }
  return null;
}

/** The first line of the first error-level engine message, or null. */
export function firstError(lines) {
  for (const e of lines)
    if (e.kind === "log" && e.level === "error")
      return (
        e.text
          .split("\n")
          .find((t) => t.trim())
          ?.trim() ?? null
      );
  return null;
}
