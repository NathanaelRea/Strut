// Recent runs from the backend's run list: switch which run is displayed, rerun one.
import * as ui from "../../ui/index.js";
import { scriptName } from "./util.js";

const WORD = {
  "completed-with-failures": "Completed with failed calls",
  running: "Running",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
  cancelling: "Cancelling…",
};
const clock = (ms) =>
  new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const day = (ms) => {
  const d = new Date(ms),
    now = new Date();
  return d.toDateString() === now.toDateString()
    ? clock(ms)
    : `${d.toLocaleDateString([], { month: "short", day: "numeric" })} ${clock(ms)}`;
};

export function pinLabel(row, durable = false) {
  if (durable || typeof row?.saved === "boolean") {
    if (row?.saved) return "Keep for session only";
    return row?.pinned ? "Cancel pending save" : "Save run";
  }
  return row?.pinned ? "Unpin run" : "Pin run";
}

/** createHistory(app, { onRerun(info) }) -> { el, paint(snapshot), selectedRun(), destroy } */
export function createHistory(app, { onRerun, onChange }) {
  let displayed = null,
    picked = null,
    rows = [];
  let pendingEviction = null,
    lastEvicted = null,
    clockTimer = 0;
  const change = async (action) => {
    try {
      await action();
    } catch (error) {
      ui.showToast({ tone: "failed", title: "Could not update run history", message: error.message });
    }
  };
  const pin = (row) => row && change(() => app.pinRun(row.runId, !(row?.saved ?? row.pinned)));
  function remove(row) {
    if (!row) return;
    const dialog = ui.createDialog({
      title: "Delete stored run?",
      body: scriptName(row.path) + " · " + row.runId,
      actions: [
        { label: "Cancel" },
        {
          label: "Delete run",
          variant: "danger",
          onClick: (close) => {
            close();
            void change(() => app.deleteRun(row.runId));
          },
        },
      ],
      onClose: () => dialog.destroy(),
    });
    dialog.open();
  }
  const empty = ui.createEmptyState({
    icon: "history",
    title: "No runs yet",
    help: "Runs started from this window are listed here, newest first.",
    compact: true,
  });
  const grid = ui.createDataGrid({
    rows: [],
    rowKey: (r) => r.runId,
    label: "Run history",
    rowHeight: 22,
    empty: empty.el,
    rowClass: (r) => ui.cx(`con-run-${r.outcome ?? r.status}`, { "con-run-shown": r.runId === displayed }),
    columns: [
      {
        key: "shown",
        title: "",
        width: 28,
        sortable: false,
        get: (r) => (r.runId === displayed ? "▸" : ""),
        tip: "The run shown in the viewport, plots and console",
      },
      {
        key: "status",
        title: "Status",
        width: 174,
        get: (r) => r.outcome ?? r.status,
        format: (v) => WORD[v] ?? v,
      },
      {
        key: "name",
        title: "Script",
        width: 220,
        get: (r) =>
          r.parentRunId || r.domainIndex
            ? scriptName(r.path) + " · Domain " + (r.domainIndex + 1)
            : scriptName(r.path),
      },
      {
        key: "bytes",
        title: "Size",
        width: 90,
        numeric: true,
        format: (v) => (v == null ? "–" : ui.formatBytes(v)),
      },
      {
        key: "saved",
        title: "Retention",
        width: 110,
        get: (r) =>
          r.parentRunId
            ? "With parent"
            : r.saved
              ? "Saved"
              : r.pinned
                ? typeof r.saved === "boolean"
                  ? "Save pending"
                  : "Session (pinned)"
                : "Session only",
      },
      { key: "startedAt", title: "Started", width: 132, numeric: true, format: (v) => (v ? day(v) : "–") },
      {
        key: "wallMs",
        title: "Wall time",
        width: 84,
        numeric: true,
        format: (v) => (v == null ? "–" : ui.formatDuration(v)),
      },
      {
        key: "frames",
        title: "Frames",
        width: 76,
        numeric: "int",
        // A run cancelled before its first frame is kept: say why the row has nothing to show.
        format: (v, r) => (!v && (r.outcome ?? r.status) === "cancelled" ? "No frames" : ui.formatInt(v)),
      },
      { key: "path", title: "Path", width: 360 },
      { key: "runId", title: "Run", width: 110 },
    ],
    onSelect: (keys, row) => {
      picked = row?.runId ?? null;
      onChange?.();
    },
    onActivate: (row) => show(row.runId),
    onContextMenu: (row, ev) => {
      ev.preventDefault();
      ui.showContextMenu(
        ev,
        [
          {
            id: "show",
            label: "Show this run",
            icon: "eye",
            disabled: !!app.getState().metaError || row.runId === displayed,
          },
          {
            id: "rerun",
            label: `Rerun ${scriptName(row.path)}`,
            icon: "rerun",
            disabled: !!app.getState().metaError,
          },
          { type: "separator" },
          {
            id: "pin",
            label: pinLabel(row),
            disabled: !!app.getState().metaError || !!row.parentRunId || !app.pinRun,
          },
          {
            id: "delete",
            label: "Delete run…",
            disabled:
              !!app.getState().metaError || row.status === "running" || !!row.parentRunId || !app.deleteRun,
          },
          {
            id: "origin",
            label: "Show provenance…",
            disabled: !app.getState().commands.has("run.provenance"),
          },
          { id: "copy", label: "Copy script path", icon: "copy" },
        ],
        (item) => {
          if (item.id === "show") show(row.runId);
          else if (item.id === "rerun") onRerun(row);
          else if (item.id === "pin") void pin(row);
          else if (item.id === "delete") remove(row);
          else if (item.id === "origin") app.runCommand("run.provenance", row.runId);
          else if (item.id === "copy") ui.copyText(row.path);
        },
      );
    },
  });
  const note = ui.h("div", { class: "con-hist-note" });
  // Keep the latest empty cancellation visible, with older attempts available on demand.
  let expanded = false;
  const attempts = ui.createButton({
    size: "sm",
    variant: "quiet",
    onClick: () => {
      expanded = !expanded;
      paintRows();
      onChange();
    },
  });
  const el = ui.h("div", { class: "con-history" }, grid.el, attempts.el, note);

  function paintRows() {
    const emptyRuns = rows.filter(
      (r) =>
        (r.outcome ?? r.status) === "cancelled" && r.frames === 0 && !r.saved && !r.pinned && !r.parentRunId,
    );
    const folded = new Set(emptyRuns.slice(1).filter((r) => r.runId !== displayed));
    attempts.el.hidden = !folded.size;
    if (folded.size) {
      attempts.update({
        label: `${expanded ? "Hide" : "Show"} ${folded.size} older cancelled ${folded.size === 1 ? "run" : "runs"} without frames`,
      });
      attempts.el.setAttribute("aria-expanded", String(expanded));
    }
    const visible = expanded || !folded.size ? rows : rows.filter((r) => !folded.has(r));
    if (!visible.some((r) => r.runId === picked)) picked = null;
    grid.update({ rows: visible, selected: picked ? [picked] : [] });
  }

  function show(id) {
    if (!app.getState().metaError && id && id !== displayed) app.displayRun(id);
  }

  const self = {
    el,
    show,
    pin,
    remove,
    selectedRun: () => rows.find((r) => r.runId === picked) ?? null,
    paint(s) {
      const res = s.runHistory;
      displayed = s.run.id;
      if (res.unsupported) {
        empty.update({
          icon: "unavailable",
          title: "Run history is not available with this engine",
          help: "Only the current run can be shown.",
          tone: "unavailable",
        });
      } else if (res.status === "error") {
        empty.update({ icon: "error", title: "Could not list runs", help: res.error, tone: "failed" });
      } else if (res.status === "loading" && !res.data) {
        empty.update({ icon: "history", title: "Loading runs…", help: null, tone: undefined });
      } else {
        empty.update({
          icon: "history",
          title: "No runs yet",
          help: "Runs started from this window are listed here, newest first.",
          tone: undefined,
        });
      }
      // The executing run updates live, also while an older run is displayed.
      const active = s.activeRun;
      rows = (res.data ?? []).map((r) => {
        const row = r.runId === displayed ? { ...r, outcome: s.run.outcome, frames: s.run.count } : r;
        if (r.runId !== active?.id) return row;
        return {
          ...row,
          outcome: active.cancelling ? "cancelling" : r.runId === displayed ? row.outcome : "running",
          frames: r.runId === displayed ? row.frames : Math.max(active.count, r.frames ?? 0),
          wallMs: Date.now() - (r.runId === displayed ? s.run.startedAt : active.startedAt),
        };
      });
      clearTimeout(clockTimer);
      if (active)
        clockTimer = window.setTimeout(() => {
          if (!el.hidden) self.paint(app.getState());
        }, 1000);
      paintRows();
      const policy = res.retention,
        candidate = policy?.wouldEvict ?? s.capture.plan.data?.retention?.wouldEvict;
      const victim = candidate && rows.some((row) => row.runId === candidate.runId) ? candidate : null;
      if (
        pendingEviction &&
        res.status === "ready" &&
        !rows.some((row) => row.runId === pendingEviction.victim.runId)
      ) {
        if (rows.some((row) => !pendingEviction.ids.has(row.runId))) lastEvicted = pendingEviction.victim;
        pendingEviction = null;
      }
      if (victim) pendingEviction = { victim, ids: new Set(rows.map((row) => row.runId)) };
      const evicted = policy?.lastEvicted?.run ?? policy?.evicted ?? res.evicted ?? lastEvicted;
      const identify = (r) =>
        typeof r === "string" ? r : [scriptName(r.path), r.runId].filter(Boolean).join(" · ");
      const retention = s.meta?.retention;
      const location = retention?.savedRunsDirectory ?? s.meta?.savedRunsDirectory;
      const refusal = s.capture.plan.data?.retention?.refusal ?? policy?.refusal;
      const durable = rows.some((row) => typeof row.saved === "boolean") || retention?.sessionOnly === false;
      note.textContent = [
        durable
          ? "Saved runs survive restart. Other runs are session only."
          : (s.meta?.retention?.sessionOnly ? "Runs are kept for this engine session. " : "") +
            "Runs stay until deleted or the disk budget is exceeded. The oldest unpinned run goes first.",
        location && "Saved runs in " + location + ".",
        refusal && refusal + " Delete a saved run or make it session only to free space.",
        policy &&
          (policy.budgetBytes == null
            ? ui.formatBytes(policy.usedBytes) + " used."
            : ui.formatBytes(policy.usedBytes) + " of " + ui.formatBytes(policy.budgetBytes) + " used."),
        victim && "Next run would evict " + identify(victim) + ".",
        evicted &&
          "Evicted " + (Array.isArray(evicted) ? evicted.map(identify).join(", ") : identify(evicted)) + ".",
      ]
        .filter(Boolean)
        .join(" ");
    },
    destroy: () => {
      clearTimeout(clockTimer);
      grid.destroy?.();
    },
  };
  return self;
}
