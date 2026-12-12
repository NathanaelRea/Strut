// One row per analyze call: command, steps, result code, wall time, rate, analysis time range.
// A click seeks the playhead to the call's first frame; a failed call goes to the last state it
// committed, so the failure is always reachable.
import * as ui from "../../ui/index.js";
import { remaining } from "./util.js";
import { seekCall, nextFailed } from "./navigate.js";

/** createCalls(app) -> { el, paint(snapshot), destroy }. Wall time per call is the state's wallMs. */
export function createCalls(app) {
  let run = null,
    view = null,
    columnsKey = "";
  const result = (c) =>
    c.rc == null
      ? run && run.status === "running" && c === run.calls.at(-1)
        ? "Running"
        : "Stopped"
      : c.rc === 0
        ? "OK"
        : "Failed";
  // The running call's wall time keeps moving between events.
  const wall = (c) =>
    c.rc == null && run?.status === "running" && c === run.calls.at(-1) && c.startMs != null && run.startedAt
      ? Math.max(c.wallMs ?? 0, Date.now() - run.startedAt - c.startMs)
      : (c.wallMs ?? null);
  const frames = (c) =>
    c.endFrame != null
      ? c.endFrame - c.firstFrame
      : c === run?.calls.at(-1)
        ? run.count - c.firstFrame
        : null;
  const empty = ui.createEmptyState({
    icon: "list",
    title: "No analyze calls yet",
    help: "Each analyze call in the script gets a row here as it starts.",
    compact: true,
  });
  const grid = ui.createDataGrid({
    rows: [],
    rowKey: (c) => c.call,
    label: "Analyze calls",
    rowHeight: 22,
    empty: empty.el,
    rowClass: (c) =>
      ui.cx({
        "con-call-failed": c.rc != null && c.rc !== 0,
        "con-call-live": c.rc == null && run?.status === "running",
        "con-call-old": c.firstFrame < (run?.firstFrame ?? 0),
      }),
    columns: columns(),
    onSelect: (keys, row) => seek(row),
    onActivate: (row) => seek(row),
  });
  const el = ui.h("div", { class: "con-calls" }, grid.el);

  function columns() {
    const digits = view?.digits ?? 4,
      unit = view?.units.time || undefined;
    const t = (v) => ui.formatNumber(v, { digits });
    return [
      { key: "call", title: "#", width: 44, numeric: "int" },
      { key: "command", title: "Command", width: 170, mono: true },
      {
        key: "steps",
        title: "Steps",
        width: 104,
        numeric: true,
        get: (c) => c.stepsDone,
        format: (_, c) => `${ui.formatInt(c.stepsDone)} / ${c.steps != null ? ui.formatInt(c.steps) : "?"}`,
      },
      {
        key: "rc",
        title: "Result",
        width: 112,
        get: (c) => c.rc ?? -Infinity,
        format: (_, c) => (c.rc == null ? result(c) : c.rc === 0 ? "OK · 0" : `FAILED · rc ${c.rc}`),
        tip: "The value analyze returned; nonzero means the call failed",
      },
      ...["startTime", "endTime"].map((key) => ({
        key,
        title: key === "startTime" ? "Start" : "End",
        width: 96,
        format: (v, c) =>
          v == null ? "–" : c.kind === "static" ? "t* (static) " + t(v) : t(v) + (unit ? " " + unit : ""),
      })),
      {
        key: "wall",
        title: "Wall time",
        width: 84,
        numeric: true,
        get: wall,
        format: (v) => (v == null ? "–" : v < 60000 ? ui.formatDuration(v) : remaining(v / 1000)),
      },
      {
        key: "rate",
        title: "Steps/s",
        width: 76,
        numeric: true,
        format: (v) => (v > 0 ? ui.formatRate(v, "") : "–"),
      },
      {
        key: "frames",
        title: "Frames",
        width: 72,
        numeric: "int",
        get: frames,
        format: (v) => (v == null ? "–" : ui.formatInt(v)),
      },
      {
        key: "firstFrame",
        title: "From frame",
        width: 84,
        numeric: "int",
        format: (v) => app.frameAddress(v)?.frame ?? "–",
      },
    ];
  }

  let current = null;
  function seek(c) {
    if (!c || !run) return;
    current = c.call;
    seekCall(app, run, c);
  }
  /** Select, scroll to and seek a call by number. */
  function focus(call) {
    const c = run?.calls.find((x) => x.call === call);
    if (!c) return false;
    grid.select([c.call], { scroll: true, cursor: c.call });
    seek(c);
    return true;
  }

  return {
    el,
    paint(s) {
      run = s.run;
      const key = `${s.view.digits}|${s.view.units.time}`;
      if (view !== s.view && key !== columnsKey) {
        columnsKey = key;
        view = s.view;
        grid.update({ columns: columns() });
      }
      grid.update({ rows: run.calls });
    },
    /** Scroll to the first failed call, if any, and select it without moving the playhead. */
    revealFailed() {
      const bad = run?.calls.find((c) => c.rc != null && c.rc !== 0);
      if (!bad) return;
      grid.scrollToRow(bad.call, "center");
      grid.select([bad.call], { cursor: bad.call });
    },
    focus,
    /** Go to the next (or previous) failed call after the selected one. Returns the call or null. */
    stepFailed(step = 1) {
      if (!run) return null;
      const c = nextFailed(run.calls, current, step as 1 | -1);
      if (c) focus(c.call);
      return c;
    },
    failedCount: () => run?.calls.filter((c) => c.rc != null && c.rc !== 0).length ?? 0,
    destroy: () => grid.destroy?.(),
  };
}
