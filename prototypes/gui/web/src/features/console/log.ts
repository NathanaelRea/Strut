// The run log: engine text verbatim, one row per line, virtualised, with level filter, search,
// follow-the-tail that pauses when the user scrolls up, copy and download.
import * as ui from "../../ui/index.js";
import { stamp } from "./util.js";

const ROW = 18;
const LEVELS = { error: 3, warn: 2, info: 1, event: 1 };
const FILTER_MIN = { all: 0, warn: 2, error: 3 };

/** Synthesised rows for the structured events; engine text keeps its own lines. */
function rowsFor(e) {
  const int = ui.formatInt;
  switch (e.kind) {
    case "log":
      return e.text.split("\n").map((text) => ({
        text,
        level: e.level === "warn" ? "warn" : e.level === "error" ? "error" : "info",
        kind: "log",
      }));
    case "capture-stopped":
      return [
        {
          text: `Capture stopped · ${e.field} · ${e.reason}${e.historyOnly ? " (history only)" : ""}`,
          level: "warn",
          kind: "event",
        },
      ];
    case "model":
      return [
        {
          text: `Model: ${int(e.nodes)} nodes, ${int(e.elements)} elements${e.firstFrame ? ` (new domain from frame ${int(e.firstFrame)})` : ""}`,
          level: "event",
          kind: "event",
        },
      ];
    case "analyze-start":
      return [{ text: `analyze #${e.call} started: ${e.command}`, level: "event", kind: "event" }];
    case "analyze":
      return [
        {
          text:
            e.rc === 0
              ? `analyze #${e.call} returned 0 at t = ${ui.formatNumber(e.time)} (${int(e.frames)} frames)`
              : `analyze #${e.call} FAILED: ${e.command} returned ${e.rc} at t = ${ui.formatNumber(e.time)}`,
          level: e.rc === 0 ? "event" : "error",
          kind: "event",
        },
      ];
    case "pause":
      return [{ text: e.paused ? "Analysis paused" : "Analysis resumed", level: "event", kind: "event" }];
    case "status":
      if (e.status === "running") return [{ text: "Run started", level: "event", kind: "event" }];
      return [
        {
          text: `Run ${e.status}${e.exitCode != null ? `, exit code ${e.exitCode}` : ""}${e.wallMs != null ? `, wall ${ui.formatDuration(e.wallMs)}` : ""}`,
          level: e.status === "failed" ? "error" : e.status === "cancelled" ? "warn" : "event",
          kind: "event",
        },
      ];
    case "error":
      // The engine's structured Tcl error: one row naming the line; the trace is logged as text.
      return [
        {
          text: `Script error${e.line ? ` at line ${e.line}` : ""}${e.file ? ` of ${e.file.slice(e.file.lastIndexOf("/") + 1)}` : ""}: ${e.message}`,
          level: "error",
          kind: "event",
          ref: e.line ? { path: e.file ?? null, line: e.line } : null,
        },
      ];
    default:
      return [];
  }
}
const FILE_LINE = /\(file "([^"]+)" line (\d+)\)/;

/**
 * createLog({ onShowRef(row), onState() }) -> { el, ingest(run), setFilter, setQuery, next, prev,
 *   jumpToLatest, text(), counts, matchInfo(), following(), unseen(), destroy }
 */
export function createLog({ onContext, onState }) {
  let rows = [],
    offset = 0,
    lo = 0,
    next = 0; // rows[n - offset] is serial n; live serials are [lo, next)
  let runKey = null,
    seen = 0,
    maxChars = 0;
  let filter = "all",
    view = null,
    viewHead = 0; // view: serials passing the filter (null = all)
  let query = "",
    needle = "",
    matches = [],
    matchHead = 0,
    current = -1; // current: serial
  let follow = true,
    unseen = 0;
  const counts = { error: 0, warn: 0, info: 0 };

  const list = ui.createVirtualList({
    rowHeight: ROW,
    overscan: 10,
    className: "con-log",
    role: "log",
    label: "Run log",
    createRow: () =>
      ui.h(
        "div",
        { class: "con-row" },
        ui.h("span", { class: "con-t" }),
        ui.h("span", { class: "con-lv" }),
        ui.h("span", { class: "con-x" }),
      ),
    renderRow,
    onScroll: () => {
      const el = list.el;
      const atEnd = el.scrollTop + el.clientHeight >= el.scrollHeight - 2;
      // Only the user pauses following; a resize or trim that moves the view re-pins it.
      if (!atEnd && follow && performance.now() - userAt > 800) {
        el.scrollTop = el.scrollHeight;
        return;
      }
      if (atEnd !== follow) {
        follow = atEnd;
        if (follow) unseen = 0;
        onState?.();
      }
    },
  });
  let userAt = -Infinity;
  const touched = () => {
    userAt = performance.now();
  };
  for (const type of ["wheel", "pointerdown", "keydown", "touchstart"])
    list.el.addEventListener(type, touched, { passive: true });
  const ro = new ResizeObserver(() => {
    if (follow) list.el.scrollTop = list.el.scrollHeight;
  });
  ro.observe(list.el);
  const jump = ui.createButton({
    label: "Jump to latest",
    icon: "arrow-down",
    size: "sm",
    variant: "primary",
    onClick: () => jumpToLatest(),
  });
  const jumpBox = ui.h("div", { class: "con-jump" }, jump.el);
  const el = ui.h("div", { class: "con-logwrap" }, list.el, jumpBox);
  list.el.addEventListener("contextmenu", (ev) => {
    const rowEl = (ev.target as Element).closest?.(".con-row");
    const i = rowEl ? list.indexOf(rowEl) : -1;
    if (i < 0) return;
    ev.preventDefault();
    onContext?.(ev, row(serialAt(i)));
  });

  const row = (n) => rows[n - offset];
  const count = () => (view ? view.length - viewHead : next - lo);
  const serialAt = (i) => (view ? view[viewHead + i] : lo + i);
  const indexOf = (n) => {
    if (!view) return n - lo;
    let a = viewHead,
      b = view.length - 1;
    while (a <= b) {
      const m = (a + b) >> 1;
      if (view[m] === n) return m - viewHead;
      if (view[m] < n) a = m + 1;
      else b = m - 1;
    }
    return -1;
  };
  const passes = (r) => LEVELS[r.level] >= FILTER_MIN[filter];
  const matchesRow = (r) => needle && r.text.toLowerCase().includes(needle);

  function renderRow(el, i) {
    const n = serialAt(i),
      r = row(n);
    if (!r) return;
    const [t, lv, x] = el.children;
    el.className = ui.cx("con-row", `is-${r.level}`, { "is-current": n === current });
    t.textContent = stamp(r.ms);
    lv.replaceChildren();
    if (r.level === "error") lv.append(ui.icon("error"));
    else if (r.level === "warn") lv.append(ui.icon("warning"));
    else if (r.level === "event") lv.append(ui.icon("chevron-right"));
    if (needle && r.text.toLowerCase().includes(needle)) {
      x.replaceChildren();
      const lower = r.text.toLowerCase();
      let at = 0;
      for (let k = lower.indexOf(needle); k >= 0; k = lower.indexOf(needle, k + needle.length)) {
        x.append(r.text.slice(at, k), ui.h("mark", null, r.text.slice(k, k + needle.length)));
        at = k + needle.length;
      }
      x.append(r.text.slice(at));
    } else x.textContent = r.text;
    el.title = r.ref ? "Right-click to show this line in the editor" : "";
  }

  function rebuild() {
    view = filter === "all" ? null : [];
    viewHead = 0;
    matches = [];
    matchHead = 0;
    for (let n = lo; n < next; n++) {
      const r = row(n);
      if (!passes(r)) continue;
      if (view) view.push(n);
      if (matchesRow(r)) matches.push(n);
    }
    if (current >= 0 && !matches.includes(current)) current = -1;
    list.setCount(count());
    if (follow) list.el.scrollTop = list.el.scrollHeight;
  }

  function reset() {
    rows = [];
    offset = lo = next = seen = maxChars = 0;
    view = filter === "all" ? null : [];
    viewHead = matchHead = 0;
    matches = [];
    current = -1;
    follow = true;
    unseen = 0;
    counts.error = counts.warn = counts.info = 0;
    list.sizer.style.minWidth = "";
  }

  /** Bring in new events from run.lines; cheap when nothing changed. */
  function ingest(run) {
    const key = run.id ?? `start:${run.startedAt}`;
    const total = run.dropped + run.lines.length;
    if (key !== runKey || total < seen) {
      runKey = key;
      reset();
      list.setCount(0);
    }
    if (total === seen) return;
    const before = count();
    const firstNew = Math.max(0, run.lines.length - (total - seen));
    let added = 0,
      chars = maxChars;
    for (let k = firstNew; k < run.lines.length; k++) {
      const e = run.lines[k],
        abs = seen + (k - firstNew);
      if (e.kind === "progress") continue;
      for (const r of rowsFor(e)) {
        r.ms = e.ms;
        r.abs = abs;
        r.n = next;
        if (r.ref === undefined) {
          const m = FILE_LINE.exec(r.text);
          r.ref = m ? { path: m[1], line: Number(m[2]) } : null;
        }
        rows.push(r);
        counts[r.level === "event" ? "info" : r.level]++;
        if (r.text.length > chars) chars = r.text.length;
        if (passes(r)) {
          if (view) view.push(next);
          if (matchesRow(r)) matches.push(next);
          added++;
        }
        next++;
      }
    }
    seen = total;
    // Drop rows whose events the state has discarded (it keeps the newest 5,000 events).
    let trimmed = 0;
    while (lo < next && row(lo).abs < run.dropped) {
      const r = row(lo);
      counts[r.level === "event" ? "info" : r.level]--;
      lo++;
    }
    if (view)
      while (viewHead < view.length && view[viewHead] < lo) {
        viewHead++;
        trimmed++;
      }
    else trimmed = Math.max(0, before + added - count());
    while (matchHead < matches.length && matches[matchHead] < lo) matchHead++;
    if (current >= 0 && current < lo) current = -1;
    if (lo - offset > 4096) {
      rows = rows.slice(lo - offset);
      offset = lo;
      if (view && viewHead > 4096) {
        view = view.slice(viewHead);
        viewHead = 0;
      }
      if (matchHead > 1024) {
        matches = matches.slice(matchHead);
        matchHead = 0;
      }
    }
    if (chars !== maxChars) {
      maxChars = chars;
      list.sizer.style.minWidth = `calc(${maxChars}ch + 112px)`;
    }
    const keep = list.el.scrollTop;
    list.setCount(count());
    if (follow) list.el.scrollTop = list.el.scrollHeight;
    else {
      unseen += added;
      if (trimmed) list.el.scrollTop = Math.max(0, keep - trimmed * ROW);
    }
    onState?.();
  }

  function setFilter(f) {
    if (f === filter) return;
    filter = f;
    rebuild();
    onState?.();
  }
  function setQuery(q) {
    query = q;
    needle = q.toLowerCase();
    current = -1;
    rebuild();
    if (matches.length > matchHead) step(follow ? -1 : 1, true);
    onState?.();
  }
  function step(dir, fromHere = false) {
    const live = matches.length - matchHead;
    if (!live) return;
    let k = current >= 0 ? matches.indexOf(current, matchHead) : -1;
    if (k < 0) {
      // Start from the rows in view.
      const [first] = list.visibleRange();
      const anchor = serialAt(Math.max(0, first + 10));
      k = dir > 0 ? matches.findIndex((n, j) => j >= matchHead && n >= anchor) : -1;
      if (dir > 0 && k < 0) k = matchHead;
      if (dir < 0) {
        for (let j = matches.length - 1; j >= matchHead; j--)
          if (fromHere || matches[j] <= anchor) {
            k = j;
            break;
          }
        if (k < 0) k = matches.length - 1;
      }
    } else k = matchHead + ((k - matchHead + dir + live) % live);
    current = matches[k];
    follow = false;
    list.scrollToIndex(indexOf(current), "center");
    list.refresh();
    onState?.();
  }
  function jumpToLatest() {
    follow = true;
    unseen = 0;
    list.el.scrollTop = list.el.scrollHeight;
    onState?.();
  }
  /** Rows passing the filter as plain text: "elapsed  LEVEL  text". */
  function text() {
    const out = [];
    for (let i = 0, c = count(); i < c; i++) {
      const r = row(serialAt(i));
      out.push(
        `${stamp(r.ms).padStart(9)}  ${(r.level === "event" ? "" : r.level.toUpperCase()).padEnd(5)}  ${r.text}`,
      );
    }
    return out.join("\n") + "\n";
  }
  function paintJump() {
    jumpBox.hidden = follow || !count();
    jump.update({ label: unseen ? `Jump to latest · ${ui.formatInt(unseen)} new` : "Jump to latest" });
  }

  return {
    el,
    ingest,
    setFilter,
    setQuery,
    next: () => step(1),
    prev: () => step(-1),
    jumpToLatest,
    text,
    paintJump,
    counts,
    rowCount: count,
    total: () => next - lo,
    filter: () => filter,
    matchInfo: () => {
      const live = matches.length - matchHead;
      if (!needle) return null;
      if (!live) return "0 of 0";
      const k = current >= 0 ? matches.indexOf(current, matchHead) - matchHead + 1 : 0;
      return `${k ? ui.formatInt(k) : "–"} of ${ui.formatInt(live)}`;
    },
    following: () => follow,
    destroy: () => {
      ro.disconnect();
      list.destroy();
    },
  };
}
