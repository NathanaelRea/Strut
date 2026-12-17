// Diagnostics: the backend's searchable history of opens, inspections and runs. Filter by kind and
// status (regressions and resolved included), search, page through it, inspect one event in full,
// open its model or copy it. The browser-local Failed opens list is separate.
import * as ui from "../../ui/index.js";
import type { DiagnosticEvent, DiagnosticsQuery, DiagnosticsPage } from "../../contract.js";
import { scriptName, samePath } from "./util.js";
import { DIAGNOSTICS_SEARCH_MS } from "../../tuning.js";

export const DIAGNOSTICS_PAGE = 50;

const KIND_WORD = { open: "Open", inspection: "Inspection", run: "Run" };
const STATUS_WORD = { success: "Succeeded", failed: "Failed", cancelled: "Cancelled", running: "Running" };
const STATUS_TONE = { success: "completed", failed: "failed", cancelled: "cancelled", running: "running" };

const iso = (ms: number) => (Number.isFinite(ms) ? new Date(ms).toISOString() : "unknown");
const when = (ms: number) => (Number.isFinite(ms) ? new Date(ms).toLocaleString() : "–");
const location = (e: DiagnosticEvent) =>
  e.file ? `${e.file}${e.line != null ? `:${e.line}` : ""}` : e.line != null ? `line ${e.line}` : null;
const statusText = (e: DiagnosticEvent) =>
  [STATUS_WORD[e.status] ?? e.status, e.regression && "regression", e.resolved && "resolved"]
    .filter(Boolean)
    .join(" · ");

/** Plain-text report of one diagnostics event for an issue or message. */
export function diagnosticReport(e: DiagnosticEvent) {
  return [
    `# Strut diagnostics event ${e.id}`,
    `kind: ${e.kind}`,
    `status: ${statusText(e)}`,
    `path: ${e.path}`,
    `started: ${iso(e.startedAt)}`,
    `duration: ${ui.formatDuration(e.durationMs)}`,
    ...(e.message ? [`message: ${e.message}`] : []),
    ...(location(e) ? [`location: ${location(e)}`] : []),
    ...(e.runId ? [`run: ${e.runId}`] : []),
    ...(e.frames != null ? [`frames: ${e.frames}`] : []),
    `script hash: ${e.scriptHash}`,
    "",
    "```json",
    JSON.stringify(
      {
        environment: e.environment,
        options: e.options,
        model: e.model,
        stages: e.stages,
        diagnostics: e.diagnostics,
      },
      null,
      2,
    ),
    "```",
    "",
  ].join("\n");
}

const compact = (v: unknown) =>
  v == null ? null : typeof v === "object" ? JSON.stringify(v) : typeof v === "string" ? v : String(v);

function objectRows(obj: Record<string, unknown> | null | undefined) {
  return Object.entries(obj ?? {}).map(([label, value]) => ({
    label,
    value: compact(value),
    kind: typeof value === "number" ? "number" : "mono",
    copy: compact(value) ?? false,
  }));
}

function stageRow(stage: Record<string, unknown>, i: number) {
  const { name, durationMs, status, ...rest } = stage;
  const detail = Object.keys(rest).length ? JSON.stringify(rest) : undefined;
  return {
    label: typeof name === "string" ? name : `Stage ${i + 1}`,
    value:
      [
        typeof status === "string" ? status : null,
        Number.isFinite(durationMs) ? ui.formatDuration(durationMs as number) : null,
      ]
        .filter(Boolean)
        .join(" · ") || "–",
    detail,
    copy: JSON.stringify(stage),
  };
}

function diagnosticRow(d: Record<string, unknown>, i: number) {
  const level = typeof d.level === "string" ? d.level : typeof d.severity === "string" ? d.severity : null;
  const at =
    typeof d.file === "string"
      ? `${d.file}${d.line != null ? `:${d.line}` : ""}`
      : d.line != null
        ? `line ${d.line}`
        : null;
  return {
    label: level ?? `#${i + 1}`,
    value: typeof d.message === "string" ? d.message : JSON.stringify(d),
    kind: "mono",
    tone: level === "error" ? "failed" : level === "warning" ? "warning" : undefined,
    detail: at ?? undefined,
    copy: JSON.stringify(d),
  };
}

type Query = Required<Pick<DiagnosticsQuery, "q" | "kind" | "status" | "offset">>;

/**
 * createDiagnostics(app, { onChange }) -> { el, tools, load(), show(patch), selected(), copySelected(),
 * openSelected(), total(), destroy }. load() fetches the current page; show(patch) changes filters.
 */
export function createDiagnostics(app, { onChange }: { onChange?: () => void } = {}) {
  const query: Query = { q: "", kind: "", status: "", offset: 0 };
  let page: DiagnosticsPage | null = null;
  let error: { message: string; unsupported?: boolean } | null = null;
  let loading = false,
    seq = 0,
    picked: number | null = null,
    searchTimer: ReturnType<typeof setTimeout> | null = null;

  // ---- Toolbar.
  const kindSelect = ui.createSelect({
    size: "sm",
    label: "Kind",
    value: "",
    width: 128,
    options: [
      { value: "", label: "All kinds" },
      { value: "open", label: "Opens" },
      { value: "inspection", label: "Inspections" },
      { value: "run", label: "Runs" },
    ],
    onChange: (kind) => show({ kind }),
  });
  const statusSelect = ui.createSelect({
    size: "sm",
    label: "Status",
    value: "",
    width: 136,
    options: [
      { value: "", label: "Any status" },
      { value: "failed", label: "Failed" },
      { value: "success", label: "Succeeded" },
      { value: "cancelled", label: "Cancelled" },
      { value: "running", label: "Running" },
      { type: "separator" },
      { value: "regression", label: "Regressions" },
      { value: "resolved", label: "Resolved" },
    ],
    onChange: (status) => show({ status }),
  });
  const search = ui.createSearchField({
    placeholder: "Search path, message or run",
    size: "sm",
    width: 220,
    label: "Search diagnostics",
    onInput: (v) => {
      if (searchTimer) clearTimeout(searchTimer);
      searchTimer = setTimeout(() => show({ q: v.trim() }), DIAGNOSTICS_SEARCH_MS);
    },
    onChange: (v) => {
      if (searchTimer) clearTimeout(searchTimer);
      show({ q: v.trim() });
    },
  });
  const range = ui.h("span", { class: "con-hint con-diag-range", "aria-live": "polite" });
  const prevBtn = ui.createIconButton({
    icon: "chevron-left",
    label: "Newer events",
    size: "sm",
    onClick: () => show({ offset: Math.max(0, query.offset - DIAGNOSTICS_PAGE) }, false),
  });
  const nextBtn = ui.createIconButton({
    icon: "chevron-right",
    label: "Older events",
    size: "sm",
    onClick: () => show({ offset: query.offset + DIAGNOSTICS_PAGE }, false),
  });
  const refreshBtn = ui.createIconButton({
    icon: "rerun",
    label: "Refresh diagnostics",
    size: "sm",
    onClick: () => void load(),
  });
  const tools = ui.h(
    "div",
    { class: "con-tools con-diag-tools" },
    kindSelect.el,
    statusSelect.el,
    search.el,
    ui.h("span", { class: "con-spacer" }),
    range,
    prevBtn.el,
    nextBtn.el,
    refreshBtn.el,
  );

  // ---- List.
  const empty = ui.createEmptyState({ compact: true, icon: "history", title: "Loading diagnostics…" });
  const grid = ui.createDataGrid<DiagnosticEvent>({
    rows: [],
    rowKey: (e) => e.id,
    label: "Diagnostics",
    rowHeight: 22,
    empty: empty.el,
    sortRows: false,
    rowClass: (e) => ui.cx({ "con-diag-regression": e.regression, "con-diag-resolved": e.resolved }),
    columns: [
      {
        key: "status",
        title: "Status",
        width: 150,
        sortable: false,
        get: (e) => statusText(e),
        tone: (_, e) => (e.regression ? "failed" : e.resolved ? "completed" : STATUS_TONE[e.status]),
      },
      { key: "kind", title: "Kind", width: 90, sortable: false, get: (e) => KIND_WORD[e.kind] ?? e.kind },
      { key: "name", title: "Script", width: 200, sortable: false, get: (e) => scriptName(e.path) },
      {
        key: "startedAt",
        title: "Started",
        width: 160,
        numeric: true,
        sortable: false,
        format: (v) => when(v),
      },
      {
        key: "durationMs",
        title: "Duration",
        width: 84,
        numeric: true,
        sortable: false,
        format: (v) => (Number.isFinite(v) ? ui.formatDuration(v) : "–"),
      },
      { key: "message", title: "Message", width: 360, sortable: false, mono: true },
      { key: "path", title: "Path", width: 320, sortable: false },
    ],
    onSelect: (_, row) => {
      picked = row?.id ?? null;
      paintDetail();
      onChange?.();
    },
    onActivate: (row) => void openEvent(row),
    onContextMenu: (row, ev) => {
      ev.preventDefault();
      ui.showContextMenu(
        ev,
        [
          { id: "open", label: `Open ${scriptName(row.path)}`, icon: "folder-open" },
          ...(available(row) ? [{ id: "run", label: "Show run", icon: "eye" }] : []),
          { type: "separator" },
          { id: "copy", label: "Copy event report", icon: "copy" },
          { id: "json", label: "Copy as JSON", icon: "copy" },
          { id: "path", label: "Copy script path", icon: "copy" },
        ],
        (item) => {
          if (item.id === "open") void openEvent(row);
          else if (item.id === "run") showRun(row);
          else if (item.id === "copy") copyEvent(row);
          else if (item.id === "json") copyEvent(row, true);
          else if (item.id === "path") ui.copyText(row.path);
        },
      );
    },
  });

  // ---- Detail.
  const detailTag = ui.createTag({ status: "info", text: "" });
  const detailName = ui.h("span", { class: "con-diag-name" });
  const detailPath = ui.h("span", { class: "con-diag-path" });
  const detailMessage = ui.h("div", { class: "con-diag-message" });
  const openBtn = ui.createButton({
    label: "Open model",
    icon: "folder-open",
    size: "sm",
    onClick: () => void openEvent(selected()),
  });
  const runBtn = ui.createButton({
    label: "Show run",
    icon: "eye",
    size: "sm",
    onClick: () => showRun(selected()),
  });
  const copyBtn = ui.createButton({
    label: "Copy",
    icon: "copy",
    size: "sm",
    onClick: () => copyEvent(selected()),
  });
  const props = ui.createPropertyGrid({ labelWidth: "38%" });
  const detailBody = ui.h(
    "div",
    { class: "con-diag-detail-body" },
    ui.h(
      "div",
      { class: "con-diag-head" },
      ui.h("div", { class: "con-diag-title" }, detailTag.el, detailName),
      detailPath,
      detailMessage,
      ui.h("div", { class: "con-diag-actions" }, openBtn.el, runBtn.el, copyBtn.el),
    ),
    props.el,
  );
  const detailEmpty = ui.createEmptyState({
    compact: true,
    icon: "inspector",
    title: "No event selected",
    help: "Select an event to see its environment, options, stages and diagnostics.",
  });
  const detail = ui.h(
    "aside",
    { class: "con-diag-detail", "aria-label": "Diagnostics event" },
    detailBody,
    detailEmpty.el,
  );
  const el = ui.h("div", { class: "con-diag" }, ui.h("div", { class: "con-diag-list" }, grid.el), detail);

  // ---- Actions.
  function selected() {
    return page?.items.find((e) => e.id === picked) ?? null;
  }
  async function openEvent(e: DiagnosticEvent | null) {
    if (!e) return;
    await app.openScript(e.path);
    const s = app.getState();
    if (!samePath(s.script?.path, e.path)) return;
    if (e.line != null && (!e.file || samePath(e.file, e.path))) {
      app.revealSource({ line: e.line });
      app.runCommand("focus.editor");
    }
  }
  function available(e: DiagnosticEvent) {
    return !!e.runId && !!app.getState().runHistory.data?.some((run) => run.runId === e.runId);
  }
  function showRun(e: DiagnosticEvent | null) {
    if (e && available(e)) app.displayRun(e.runId);
  }
  function copyEvent(e: DiagnosticEvent | null, json = false) {
    if (!e) return;
    ui.copyText(json ? JSON.stringify(e, null, 2) : diagnosticReport(e));
    ui.showToast({ tone: "info", title: `Copied diagnostics event ${e.id}`, timeout: 2500 });
  }

  function show(patch: Partial<Query>, resetOffset = true) {
    Object.assign(query, patch);
    if (resetOffset && !("offset" in patch)) query.offset = 0;
    kindSelect.update({ value: query.kind });
    statusSelect.update({ value: query.status });
    if (search.value() !== query.q) search.update({ value: query.q });
    return load();
  }

  async function load() {
    const request = ++seq;
    loading = true;
    paint();
    let next: DiagnosticsPage | null = null,
      failure: typeof error = null;
    try {
      if (typeof app.diagnostics !== "function")
        throw Object.assign(new Error("Diagnostics are not available"), { unsupported: true });
      const q: DiagnosticsQuery = { limit: DIAGNOSTICS_PAGE, offset: query.offset };
      if (query.q) q.q = query.q;
      if (query.kind) q.kind = query.kind;
      if (query.status) q.status = query.status;
      next = await app.diagnostics(q);
    } catch (err) {
      failure = { message: String(err?.message ?? err), unsupported: !!err?.unsupported };
    }
    if (request !== seq) return;
    loading = false;
    error = failure;
    page = failure ? null : { items: next?.items ?? [], total: next?.total ?? 0 };
    // A filter that leaves the offset past the end steps back to the last page.
    if (page && !page.items.length && page.total && query.offset >= page.total) {
      query.offset = Math.floor((page.total - 1) / DIAGNOSTICS_PAGE) * DIAGNOSTICS_PAGE;
      return load();
    }
    if (page && !page.items.some((e) => e.id === picked)) picked = page.items[0]?.id ?? null;
    paint();
    onChange?.();
  }

  // ---- Painting.
  function paint() {
    const items = page?.items ?? [];
    const filtered = !!(query.q || query.kind || query.status);
    if (error?.unsupported)
      empty.update({
        icon: "unavailable",
        tone: "unavailable",
        title: "Diagnostics history is not available with this backend",
        help: "The Failed opens list still records failed opens in this browser.",
      });
    else if (error)
      empty.update({
        icon: "error",
        tone: "failed",
        title: "Could not load diagnostics",
        help: error.message,
      });
    else if (loading && !page)
      empty.update({ icon: "history", tone: undefined, title: "Loading diagnostics…", help: null });
    else if (filtered)
      empty.update({
        icon: "search",
        tone: undefined,
        title: "No events match",
        help: "Change the kind, status or search to see more of the history.",
      });
    else
      empty.update({
        icon: "history",
        tone: undefined,
        title: "No diagnostics recorded yet",
        help: "Opens, inspections and runs are recorded here with their environment, options and timings.",
      });
    grid.update({ rows: items, selected: picked != null ? [picked] : [] });
    el.classList.toggle("is-loading", loading);
    const total = page?.total ?? 0;
    range.textContent = page
      ? total
        ? `${ui.formatInt(query.offset + 1)}–${ui.formatInt(query.offset + items.length)} of ${ui.formatInt(total)}`
        : "0 events"
      : "";
    prevBtn.update({ disabled: loading || query.offset <= 0 });
    nextBtn.update({ disabled: loading || !page || query.offset + items.length >= total });
    refreshBtn.update({ disabled: loading });
    const off = !!error?.unsupported;
    kindSelect.update({ disabled: off });
    statusSelect.update({ disabled: off });
    search.update({ disabled: off });
    paintDetail();
  }

  function paintDetail() {
    const e = selected();
    detailBody.hidden = !e;
    detailEmpty.el.hidden = !!e;
    if (!e) return;
    detailTag.update({
      status: e.regression ? "failed" : (STATUS_TONE[e.status] ?? "info"),
      text: statusText(e),
    });
    detailName.textContent = `${KIND_WORD[e.kind] ?? e.kind} · ${scriptName(e.path)}`;
    detailPath.textContent = e.path;
    detailPath.title = e.path;
    detailMessage.textContent = e.message;
    detailMessage.hidden = !e.message;
    runBtn.el.hidden = !available(e);
    runBtn.update({ disabled: !!app.getState().metaError || app.getState().run.id === e.runId });
    openBtn.update({ disabled: !!app.getState().metaError });
    const loc = location(e);
    const sections = [
      {
        id: "summary",
        title: "Event",
        rows: [
          { label: "Event", value: String(e.id), kind: "mono" },
          { label: "Kind", value: KIND_WORD[e.kind] ?? e.kind },
          { label: "Status", value: statusText(e), tone: STATUS_TONE[e.status] },
          { label: "Started", value: when(e.startedAt), copy: iso(e.startedAt) },
          {
            label: "Duration",
            value: Number.isFinite(e.durationMs) ? ui.formatDuration(e.durationMs) : null,
            copy: String(e.durationMs),
          },
          { label: "Path", value: e.path, kind: "mono" },
          ...(loc ? [{ label: "Location", value: loc, kind: "mono" }] : []),
          ...(e.runId ? [{ label: "Run", value: e.runId, kind: "mono" }] : []),
          ...(e.frames != null ? [{ label: "Frames", value: e.frames, kind: "int" }] : []),
          ...(e.artifacts
            ? [{ label: "Results", value: e.artifacts.state, detail: e.artifacts.directory ?? undefined }]
            : []),
          { label: "Script hash", value: e.scriptHash || null, kind: "mono" },
        ],
      },
      { id: "environment", title: "Environment", rows: objectRows(e.environment), collapsed: false },
      { id: "options", title: "Options", rows: objectRows(e.options) },
      { id: "model", title: "Model", rows: objectRows(e.model) },
      { id: "stages", title: `Stages ${e.stages?.length ?? 0}`, rows: (e.stages ?? []).map(stageRow) },
      {
        id: "diagnostics",
        title: `Diagnostics ${e.diagnostics?.length ?? 0}`,
        rows: (e.diagnostics ?? []).map(diagnosticRow),
      },
    ].map((section) =>
      section.rows.length
        ? section
        : { ...section, rows: [{ label: "None recorded", na: "–" as string | boolean }] },
    );
    props.update({ sections });
  }

  return {
    el,
    tools,
    load,
    show,
    selected,
    total: () => page?.total ?? null,
    query: () => ({ ...query }),
    copySelected: () => copyEvent(selected()),
    openSelected: () => openEvent(selected()),
    focusSearch: () => {
      search.focus();
      search.input.select();
    },
    destroy() {
      if (searchTimer) clearTimeout(searchTimer);
      seq++;
      kindSelect.destroy();
      statusSelect.destroy();
      grid.destroy?.();
      props.destroy?.();
    },
  };
}
