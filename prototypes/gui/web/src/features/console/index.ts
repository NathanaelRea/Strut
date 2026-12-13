import type { Feature } from "../registry.js";
// Console: what the solver is doing now (progress header), what it said (log), what each analyze
// call did (calls), and the runs so far (history). Failure and cancellation get a banner.
import * as ui from "../../ui/index.js";
import { isLive } from "../../state/app.js";
const TERMINAL = ["completed", "failed", "cancelled"];
import { createLog } from "./log.js";
import { createCalls } from "./calls.js";
import { createHistory, pinLabel } from "./history.js";
import { createFailures, failureReport } from "./failures.js";
import { createDiagnostics } from "./diagnostics.js";
import { createMonitor } from "./monitor.js";
import { watch, remaining, analysisTime, scriptName, errorRef, samePath } from "./util.js";

const STALL_MS = 5000;

function mount(root, app) {
  const cellTip = (event) => {
    const cell = event.target.closest("[role=gridcell], [role=columnheader]");
    if (cell) cell.title = cell.textContent.trim();
  };
  root.addEventListener("pointerover", cellTip);
  const cleanups = [];
  const local = { view: "log", dismissed: new Set(), dirtyAtStart: new Map() };
  let lastChange = Date.now(),
    lastProgressKey = "";

  root.classList.add("con");

  // ---- Progress header.
  const tag = ui.createTag({ status: "pending", text: "Not run" });
  const bar = ui.createProgressBar({ value: 0, label: "", detail: "" });
  const notes = ui.h("div", { class: "con-head-notes" });
  const head = ui.h(
    "div",
    { class: "con-head" },
    ui.h("div", { class: "con-head-tag" }, tag.el),
    ui.h("div", { class: "con-head-bar" }, bar.el),
    notes,
  );

  // ---- Banner slot (failure, cancellation, failed calls).
  const bannerSlot = ui.h("div", { class: "con-banner" });

  // ---- Toolbar.
  const viewSwitch = ui.createSegmented({
    size: "sm",
    label: "Console view",
    value: "log",
    options: [
      { value: "log", label: "Log" },
      { value: "calls", label: "Calls" },
      { value: "monitor", label: "Monitor" },
      { value: "history", label: "History" },
      { value: "failures", label: "Failed opens" },
      { value: "diagnostics", label: "Diagnostics" },
    ],
    onChange: (v) => setView(v),
  });
  const levelSwitch = ui.createSegmented({
    size: "sm",
    label: "Log level",
    value: "all",
    options: [
      { value: "all", label: "All" },
      { value: "warn", label: "Warnings" },
      { value: "error", label: "Errors" },
    ],
    onChange: (v) => {
      log.setFilter(v);
      paintToolbar();
    },
  });
  const search = ui.createSearchField({
    placeholder: "Find in log",
    size: "sm",
    width: 210,
    count: null,
    onInput: (v) => {
      log.setQuery(v);
    },
    onNext: () => log.next(),
    onPrev: () => log.prev(),
  });
  const prevBtn = ui.createIconButton({
    icon: "chevron-up",
    label: "Previous match",
    shortcut: "Shift+Enter",
    size: "sm",
    onClick: () => log.prev(),
  });
  const nextBtn = ui.createIconButton({
    icon: "chevron-down",
    label: "Next match",
    shortcut: "Enter",
    size: "sm",
    onClick: () => log.next(),
  });
  const copyBtn = ui.createIconButton({
    icon: "copy",
    label: "Copy the log as text",
    size: "sm",
    onClick: () => copyLog(),
  });
  const saveBtn = ui.createIconButton({
    icon: "download",
    label: "Save the log as a text file",
    size: "sm",
    onClick: () => downloadLog(),
  });
  const callsHint = ui.h(
    "span",
    { class: "con-hint" },
    "Click a call to move the playhead to its first frame",
  );
  const showRunBtn = ui.createButton({
    label: "Show run",
    icon: "eye",
    size: "sm",
    disabled: true,
    onClick: () => {
      const r = history.selectedRun();
      if (r) history.show(r.runId);
    },
  });
  const rerunRunBtn = ui.createButton({
    label: "Rerun",
    icon: "rerun",
    size: "sm",
    disabled: true,
    onClick: () => {
      const r = history.selectedRun();
      if (r) rerun(r);
    },
  });
  const pinBtn = ui.createButton({
    label: "Pin",
    size: "sm",
    onClick: () => history.pin(history.selectedRun()),
  });
  const deleteBtn = ui.createButton({
    label: "Delete…",
    size: "sm",
    onClick: () => history.remove(history.selectedRun()),
  });
  const refreshBtn = ui.createIconButton({
    icon: "rerun",
    label: "Refresh the run list",
    size: "sm",
    onClick: () => void app.loadRuns(),
  });
  const logTools = ui.h(
    "div",
    { class: "con-tools" },
    levelSwitch.el,
    search.el,
    prevBtn.el,
    nextBtn.el,
    ui.h("span", { class: "con-spacer" }),
    copyBtn.el,
    saveBtn.el,
  );
  const prevFailedBtn = ui.createIconButton({
    icon: "chevron-up",
    label: "Previous failed call",
    size: "sm",
    onClick: () => stepFailedCall(-1),
  });
  const nextFailedBtn = ui.createIconButton({
    icon: "chevron-down",
    label: "Next failed call",
    size: "sm",
    onClick: () => stepFailedCall(1),
  });
  const failedLabel = ui.h("span", { class: "con-hint" });
  const callTools = ui.h(
    "div",
    { class: "con-tools" },
    callsHint,
    ui.h("span", { class: "con-spacer" }),
    failedLabel,
    prevFailedBtn.el,
    nextFailedBtn.el,
  );
  const histTools = ui.h(
    "div",
    { class: "con-tools" },
    showRunBtn.el,
    rerunRunBtn.el,
    pinBtn.el,
    deleteBtn.el,
    ui.h("span", { class: "con-spacer" }),
    refreshBtn.el,
  );
  const copyFailuresBtn = ui.createButton({
    label: "Copy report",
    icon: "copy",
    size: "sm",
    onClick: () => copyFailures(),
  });
  const clearFailuresBtn = ui.createButton({
    label: "Clear",
    size: "sm",
    onClick: () => app.clearOpenFailures(),
  });
  const failTools = ui.h(
    "div",
    { class: "con-tools" },
    ui.h("span", { class: "con-hint" }, "Clearing this list keeps Diagnostics history"),
    ui.h("span", { class: "con-spacer" }),
    copyFailuresBtn.el,
    clearFailuresBtn.el,
  );
  const diagnostics = createDiagnostics(app, { onChange: () => paintToolbar() });
  const monitor = createMonitor(app);
  const toolbar = ui.h(
    "div",
    { class: "con-toolbar" },
    viewSwitch.el,
    ui.h("span", { class: "con-sep" }),
    logTools,
    callTools,
    histTools,
    failTools,
    diagnostics.tools,
    monitor.tools,
  );

  // ---- Bodies.
  const log = createLog({
    onState: () => {
      paintToolbar();
      log.paintJump();
    },
    onContext: logContext,
  });
  const calls = createCalls(app);
  const history = createHistory(app, { onRerun: (r) => rerun(r), onChange: () => paintToolbar() });
  const failures = createFailures(app);
  const emptySlot = ui.h("div", { class: "con-empty" });
  const body = ui.h(
    "div",
    { class: "con-body" },
    log.el,
    calls.el,
    monitor.el,
    history.el,
    failures.el,
    diagnostics.el,
    emptySlot,
  );
  root.append(head, bannerSlot, toolbar, body);

  // ---- Actions.
  const showConsole = () => app.runCommand("focus.console");
  const showEditor = () => app.runCommand("focus.editor");
  /** Show the editor at an engine error's line when it is in the open script. */
  const showLine = (ref) => {
    const s = app.getState();
    if (
      ref?.line &&
      s.run.errorLocation &&
      s.commands.has("editor.show-run-error") &&
      samePath(ref.path, s.run.errorLocation.file)
    )
      return app.runCommand("editor.show-run-error");
    if (ref?.line && (!ref.path || samePath(ref.path, s.script?.path))) app.revealSource({ line: ref.line });
    showEditor();
  };
  function runNow() {
    const s = app.getState();
    if (s.commands.has("app.run")) return app.runCommand("app.run");
    return app.run();
  }
  async function rerun(info) {
    const s = app.getState();
    if (info && s.script?.path !== info.path) {
      await app.openScript(info.path);
      if (app.getState().script?.path !== info.path) return;
      return runNow();
    }
    if (app.getState().commands.has("app.rerun")) return app.runCommand("app.rerun");
    if (isLive(app.getState())) return;
    return app.run();
  }
  function logName(ext) {
    const s = app.getState();
    const base = scriptName(s.run.path ?? s.script?.path ?? "strut").replace(/\.tcl$/i, "");
    return `${base}-${s.run.id ?? "run"}.${ext}`;
  }
  function logHeader() {
    const s = app.getState(),
      r = s.run;
    return [
      `# Strut run log`,
      `# script: ${r.path ?? s.script?.path ?? ""}`,
      `# run: ${r.id ?? "-"} · ${r.outcome ?? r.status}` +
        (r.exitCode != null ? ` · exit ${r.exitCode}` : "") +
        (r.wallMs != null ? ` · wall ${ui.formatDuration(r.wallMs)}` : ""),
      `# columns: elapsed seconds, level, engine text${r.dropped ? ` (the first ${ui.formatInt(r.dropped)} events were dropped)` : ""}`,
      "",
    ].join("\n");
  }
  function copyLog() {
    if (!log.rowCount()) return;
    ui.copyText(log.text());
    ui.showToast({ tone: "info", title: `Copied ${ui.formatInt(log.rowCount())} log lines`, timeout: 2500 });
  }
  function copyFailures() {
    const list = app.getState().openFailures;
    if (!list.length) return;
    ui.copyText(failureReport(list));
    ui.showToast({
      tone: "info",
      title: `Copied ${list.length} failed open${list.length === 1 ? "" : "s"}`,
      timeout: 2500,
    });
  }
  function downloadLog() {
    if (!log.rowCount()) return;
    ui.download(logName("log"), logHeader() + log.text(), "text/plain;charset=utf-8");
  }
  function logContext(ev, row) {
    ui.showContextMenu(
      ev,
      [
        { id: "copy", label: "Copy line", icon: "copy" },
        { id: "all", label: "Copy shown lines", icon: "copy" },
        ...(row.ref ? [{ type: "separator" }, { id: "editor", label: "Show in editor", icon: "code" }] : []),
      ],
      (item) => {
        if (item.id === "copy") ui.copyText(row.text);
        else if (item.id === "all") copyLog();
        else if (item.id === "editor") showLine(row.ref);
      },
    );
  }
  /** Open the Calls view on a failed call and move the playhead to the state it left. */
  function showFailedCall(call) {
    setView("calls");
    requestAnimationFrame(() => calls.focus(call));
  }
  function showMonitor(call = null) {
    setView("monitor");
    if (call != null) monitor.select(call);
  }
  function stepFailedCall(step) {
    if (local.view === "monitor") return monitor.jumpFailed(step);
    if (local.view !== "calls") setView("calls");
    if (!calls.stepFailed(step))
      ui.showToast({ tone: "completed", title: "No failed analyze calls", timeout: 2000 });
  }
  function setView(v) {
    local.view = v;
    if (v === "calls") calls.paint(app.getState());
    if (v === "monitor") {
      monitor.paint(app.getState());
      monitor.playhead(app.getPlayhead());
    }
    if (v === "history") history.paint(app.getState());
    if (v === "failures") failures.paint(app.getState());
    if (v === "diagnostics") void diagnostics.load();
    viewSwitch.update({ value: v });
    paintBody(app.getState());
    paintToolbar();
    if (v === "calls") calls.revealFailed();
  }

  // ---- Painting.
  const optionSigs = new WeakMap();
  function setOptions(control, options) {
    const sig = JSON.stringify(options);
    if (optionSigs.get(control) === sig) return;
    optionSigs.set(control, sig);
    control.update({ options });
  }
  function paintToolbar() {
    const v = local.view,
      c = log.counts;
    logTools.hidden = v !== "log";
    callTools.hidden = v !== "calls";
    histTools.hidden = v !== "history";
    failTools.hidden = v !== "failures";
    diagnostics.tools.hidden = v !== "diagnostics";
    monitor.tools.hidden = v !== "monitor";
    const s = app.getState();
    const failing = s.openFailures.filter((f) => !f.resolvedAt).length;
    const failedCalls = s.run.calls.filter((x) => x.rc != null && x.rc !== 0).length;
    setOptions(viewSwitch, [
      { value: "log", label: "Log", title: `${ui.formatInt(log.total())} lines` },
      {
        value: "calls",
        label: s.run.calls.length
          ? `Calls ${ui.formatInt(s.run.calls.length)}${failedCalls ? ` · ${failedCalls} failed` : ""}`
          : "Calls",
      },
      {
        value: "monitor",
        label: "Monitor",
        title: "Convergence of each analyze call, iterations and the input motion",
      },
      {
        value: "history",
        label: s.runHistory.data?.length ? `History ${ui.formatInt(s.runHistory.data.length)}` : "History",
      },
      {
        value: "failures",
        label: failing ? `Failed opens ${ui.formatInt(failing)}` : "Failed opens",
        title: `${ui.formatInt(s.openFailures.length)} recorded, ${ui.formatInt(failing)} still failing`,
      },
      {
        value: "diagnostics",
        label: "Diagnostics",
        title:
          diagnostics.total() == null
            ? "Opens, inspections and runs recorded by the backend"
            : `${ui.formatInt(diagnostics.total())} events match the filters`,
      },
    ]);
    prevFailedBtn.update({ disabled: !failedCalls });
    nextFailedBtn.update({ disabled: !failedCalls });
    failedLabel.textContent = failedCalls ? `${failedCalls} failed` : "";
    copyFailuresBtn.update({ disabled: !s.openFailures.length });
    clearFailuresBtn.update({ disabled: !s.openFailures.length });
    setOptions(levelSwitch, [
      { value: "all", label: "All" },
      { value: "warn", label: c.warn ? `Warnings ${ui.formatInt(c.warn)}` : "Warnings" },
      { value: "error", label: c.error ? `Errors ${ui.formatInt(c.error)}` : "Errors" },
    ]);
    search.update({ count: log.matchInfo() });
    const has = !!search.value();
    prevBtn.update({ disabled: !has });
    nextBtn.update({ disabled: !has });
    copyBtn.update({ disabled: !log.rowCount() });
    saveBtn.update({ disabled: !log.rowCount() });
    if (v !== "history") return;
    const picked = history.selectedRun();
    pinBtn.update({
      label: pinLabel(picked, s.meta?.retention?.sessionOnly === false),
      disabled: !!s.metaError || !picked || !!picked.parentRunId,
    });
    deleteBtn.update({
      disabled: !!s.metaError || !picked || !!picked.parentRunId || picked.status === "running",
    });
    refreshBtn.update({ disabled: !!s.metaError });
    showRunBtn.update({ disabled: !!s.metaError || !picked || picked.runId === s.run.id });
    rerunRunBtn.update({
      disabled: !!s.metaError || !picked,
      label: picked && picked.path !== s.script?.path ? `Open and rerun` : "Rerun",
    });
  }

  function paintBody(s) {
    const v = local.view;
    const r = s.run;
    let empty = null;
    if (v === "log" && !r.lines.length && r.status === "idle") {
      if (s.metaError && !s.script)
        empty = { icon: "error", tone: "failed", title: "Cannot reach the Strut backend", help: s.metaError };
      else if (!s.script)
        empty = {
          icon: "file-code",
          title: "No script open",
          help: "Open a Tcl or Python script to run it. Its progress, engine log and analyze calls appear here.",
          action: s.metaError
            ? undefined
            : {
                label: "Open script…",
                icon: "folder-open",
                shortcut: "Mod+O",
                onClick: () => app.runCommand("app.open"),
              },
        };
      else
        empty = {
          icon: "play",
          title: `${s.script.name} has not run yet`,
          help: "Press Ctrl+Enter to run it. Progress, the engine log and every analyze call appear here as it runs.",
          action: s.metaError
            ? undefined
            : { label: "Run script", icon: "play", shortcut: "Mod+Enter", onClick: () => runNow() },
        };
    } else if (v === "log" && !r.lines.length && r.status === "starting") {
      empty = {
        icon: "running",
        title: "Starting the engine…",
        help: "The log appears as soon as strut prints.",
      };
    }
    if (empty) {
      emptySlot.replaceChildren(ui.createEmptyState({ compact: true, ...empty }).el);
    }
    emptySlot.hidden = !empty;
    log.el.hidden = v !== "log" || !!empty;
    calls.el.hidden = v !== "calls";
    monitor.el.hidden = v !== "monitor";
    history.el.hidden = v !== "history";
    failures.el.hidden = v !== "failures";
    diagnostics.el.hidden = v !== "diagnostics";
  }

  function stepText(c) {
    return c.steps != null
      ? `step ${ui.formatInt(c.stepsDone)} / ${ui.formatInt(c.steps)}`
      : `step ${ui.formatInt(c.stepsDone)}`;
  }

  function paintHead(s) {
    const r = s.run,
      live = isLive(s),
      view = s.view;
    head.hidden = r.status === "idle";
    if (head.hidden) return;
    const elapsed = app.elapsed();
    const p = r.progress,
      last = r.calls.at(-1);
    const failedCalls = r.calls.filter((c) => c.rc != null && c.rc !== 0);
    const exit = r.exitCode != null ? ` · exit ${r.exitCode}` : "";
    const note = [];
    const fields = s.fields.manifest.data?.fields;
    if (fields?.length)
      note.push(
        (live ? "Capturing " : "Capture: ") +
          fields
            .map(
              (f) =>
                app.fieldLabel(f.id) +
                (f.historyStopped ? " (history stopped)" : !f.option.history ? " (envelope only)" : ""),
            )
            .join(", "),
      );
    if (r.path && s.script && !samePath(r.path, s.script.path))
      note.push(`Showing a run of ${scriptName(r.path)}`);
    if (local.dirtyAtStart.get(`start:${r.startedAt}`))
      note.push("Ran the saved file; the editor had unsaved edits");
    if (r.dropped) note.push(`Log keeps the latest 5,000 events; ${ui.formatInt(r.dropped)} older dropped`);
    let label,
      detail = [],
      value = null,
      tone = "running";
    head.classList.remove("is-cmd");
    if (r.status === "starting") {
      tag.update({ status: "running", text: "Starting" });
      label = `Starting ${scriptName(r.path)}`;
      detail.push(`${ui.formatDuration(elapsed)} elapsed`);
    } else if (live && r.paused) {
      tag.update({ status: "pending", text: "Paused" });
      label = p ? `#${p.call} · ${p.command}` : scriptName(r.path);
      if (p?.steps) value = p.stepsDone / p.steps;
      detail.push(`${ui.formatInt(r.count)} frames`, "Solver held in memory");
    } else if (live) {
      tag.update({ status: "running", text: "Running" });
      const stalled = Date.now() - lastChange;
      if (p) {
        label = `#${p.call} · ${p.command}`;
        head.classList.add("is-cmd");
        value = p.steps ? p.stepsDone / p.steps : null;
        detail.push(stepText(p));
        if (p.endTime != null)
          detail.push(
            r.calls.find((c) => c.call === p.call)?.kind === "static"
              ? "t* (static) " + ui.formatNumber(p.endTime, { digits: view.digits })
              : "t " + analysisTime(p.endTime, view),
          );
        if (p.rate > 0) detail.push(`${ui.formatRate(p.rate, "")} steps/s`);
        const left = remaining(r.etaSeconds);
        if (left && stalled < STALL_MS) detail.push(`${left} left`);
      } else if (!r.calls.length) {
        label = r.lines.some((e) => e.kind === "model")
          ? "Model built · waiting for the first analyze"
          : "Building the model";
      } else {
        label = `Between analyze calls · #${last.call} returned ${last.rc ?? "?"}`;
      }
      detail.push(`${ui.formatDuration(elapsed)} elapsed`);
      if (stalled >= STALL_MS) detail.unshift(`no progress for ${remaining(stalled / 1000)}`);
    } else if (r.status === "completed") {
      const failed = failedCalls.length > 0 || r.outcome === "completed-with-failures";
      tone = failed ? "cancelled" : "completed";
      value = 1;
      tag.update({
        status: failed ? "warning" : "completed",
        text: failed ? "Completed with failed calls" : `Completed${exit}`,
      });
      label =
        `${ui.formatInt(r.calls.length)} analyze call${r.calls.length === 1 ? "" : "s"}` +
        (failedCalls.length
          ? ` · ${failedCalls.length} returned nonzero`
          : failed
            ? " · failed call reported"
            : r.calls.length
              ? " · all returned 0"
              : "");
      const steps = r.calls.reduce((a, c) => a + (c.stepsDone || 0), 0);
      detail.push(
        `${ui.formatInt(steps)} steps`,
        `${ui.formatInt(r.count)} frames`,
        `wall ${ui.formatDuration(r.wallMs ?? elapsed)}`,
      );
    } else if (r.status === "failed" || r.status === "cancelled") {
      const failed = r.status === "failed";
      tone = r.status;
      tag.update({ status: r.status, text: `${failed ? "Failed" : "Cancelled"}${exit}` });
      const at = last
        ? `analyze #${last.call} · ${last.command} · ${stepText(last)}`
        : "before the first analyze";
      label = failed
        ? last && last.rc == null
          ? `Stopped during ${at}`
          : last
            ? `Failed after ${at}`
            : `Failed ${at}`
        : `Cancelled during ${at} · results are partial`;
      value = last?.steps ? last.stepsDone / last.steps : 1;
      detail.push(`${ui.formatInt(r.count)} frames kept`, `wall ${ui.formatDuration(r.wallMs ?? elapsed)}`);
    }
    bar.update({ value, tone, label, detail: detail.join(" · ") });
    if (notes.children.length !== note.length || note.some((t, i) => notes.children[i].textContent !== t))
      notes.replaceChildren(...note.map((t) => ui.h("span", null, t)));
    notes.hidden = !note.length;
  }

  function paintBanner(s) {
    const r = s.run,
      key = runKey(r);
    const failedCalls = r.calls.filter((c) => c.rc != null && c.rc !== 0);
    let props = null;
    if (local.dismissed.has(key) || !TERMINAL.includes(r.status)) props = null;
    else if (r.status === "failed") {
      // The engine's structured error event names the line; older engines only print it in the trace.
      const loc = r.errorLocation;
      if (refCache.lines !== r.lines)
        refCache = {
          lines: r.lines,
          ref: loc?.line
            ? {
                path: loc.file ?? s.script?.path ?? r.path,
                line: loc.line,
                message: loc.message,
                trace: loc.trace,
              }
            : errorRef(r.lines, s.script?.path ?? r.path),
        };
      const ref = refCache.ref;
      const own = ref && samePath(ref.path, s.script?.path);
      const message =
        ref?.message ??
        firstLine(r.error) ??
        (r.exitCode != null
          ? `strut exited with code ${r.exitCode}`
          : "The engine stopped without a message");
      const where = ref
        ? `${own ? "Line" : `${scriptName(ref.path)} line`} ${ref.line}`
        : failedCalls.length
          ? `analyze #${failedCalls[0].call} returned ${failedCalls[0].rc}`
          : "The run failed";
      props = {
        tone: "failed",
        title: `${where}: ${message}`,
        details: ref?.trace ?? r.error ?? undefined,
        actions: [
          ...(s.script
            ? [
                {
                  label: ref && own ? `Show line ${ref.line}` : "Show in editor",
                  icon: "code",
                  onClick: () => showLine(ref),
                },
              ]
            : []),
          ...(failedCalls.length
            ? [
                {
                  label: `Go to analyze #${failedCalls[0].call}`,
                  icon: "target",
                  onClick: () => showFailedCall(failedCalls[0].call),
                },
              ]
            : []),
          ...(s.script ? [{ label: "Rerun", icon: "rerun", onClick: () => rerun(null) }] : []),
        ],
      };
    } else if (r.status === "cancelled") {
      const last = r.calls.at(-1);
      props = {
        tone: "cancelled",
        title: `Cancelled · results are partial: ${ui.formatInt(r.count)} frames kept${last?.endTime != null ? `, ${app.frameAddress(r.count - 1)?.label ?? ""}` : ""}`,
        message: "Plots, tables and envelopes cover only the part of the run that finished.",
        actions: s.script ? [{ label: "Rerun", icon: "rerun", onClick: () => rerun(null) }] : [],
      };
    } else if (r.status === "completed" && failedCalls.length) {
      const c = failedCalls[0];
      props = {
        tone: "warning",
        title: `${failedCalls.length} analyze call${failedCalls.length === 1 ? "" : "s"} returned nonzero`,
        message: `analyze #${c.call} (${c.command}) returned ${c.rc} at step ${ui.formatInt(c.stepsDone)}. The script carried on, so later results may not be meaningful.`,
        actions: [
          { label: `Go to analyze #${c.call}`, icon: "target", onClick: () => showFailedCall(c.call) },
          { label: "Show calls", icon: "list", onClick: () => setView("calls") },
          { label: "Convergence", icon: "chart", onClick: () => showMonitor(c.call) },
        ],
      };
    }
    if (props)
      props.onDismiss = () => {
        local.dismissed.add(key);
        paintBanner(app.getState());
      };
    const sig = props
      ? JSON.stringify([key, props.title, props.message, props.details, props.actions.map((a) => a.label)])
      : "";
    if (sig === bannerSig) return;
    bannerSig = sig;
    bannerSlot.replaceChildren(props ? ui.createBanner(props).el : "");
    bannerSlot.hidden = !props;
  }
  let bannerSig = null,
    refCache = { lines: null, ref: null };

  // Remember whether the editor had unsaved edits when each run started: such a run used the saved file.
  cleanups.push(
    app.select(
      (s) => (s.run.status === "starting" ? s.run.startedAt : null),
      (startedAt, s) => {
        if (startedAt != null && s.edit.dirty && s.script?.path === s.run.path)
          local.dirtyAtStart.set(`start:${startedAt}`, true);
      },
    ),
  );
  const runKey = (r) => r.id ?? `start:${r.startedAt}`;

  cleanups.push(
    watch(
      app,
      (s) => [s.run.lines, s.run.id, s.run.status],
      (s) => {
        log.ingest(s.run);
        lastChange = Date.now();
        paintBody(s);
        paintToolbar();
        log.paintJump();
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.run.calls, s.run.status, s.run.count, s.run.firstFrame, s.view],
      (s) => {
        if (local.view === "calls") calls.paint(s);
        if (local.view === "calls") paintToolbar();
        if (local.view === "monitor") monitor.paint(s);
      },
    ),
  );
  // The motion sidecar arrives with the model metadata, after the calls.
  cleanups.push(
    watch(
      app,
      (s) => [s.organization?.metadata, s.run.monitorMotion, s.view.units],
      (s) => {
        if (local.view === "monitor") monitor.paint(s);
      },
    ),
  );
  cleanups.push(
    app.subscribePlayhead((head) => {
      if (local.view === "monitor") monitor.playhead(head);
    }),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.run, s.view, s.script, s.edit.dirty, s.fields.manifest],
      (s) => {
        const p = s.run.progress;
        const pk = p ? `${p.call}|${p.stepsDone}` : "";
        if (pk !== lastProgressKey) {
          lastProgressKey = pk;
          lastChange = Date.now();
        }
        paintHead(s);
        paintBanner(s);
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.capture.plan.data, s.runHistory, s.run.id, s.run.count, s.run.outcome, s.metaError],
      (s) => {
        if (local.view === "history") history.paint(s);
        if (local.view === "history") paintToolbar();
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.script, s.metaError, s.run.status === "idle"],
      (s) => paintBody(s),
    ),
  );

  cleanups.push(
    watch(
      app,
      (s) => [s.openFailures],
      (s) => {
        if (local.view === "failures") failures.paint(s);
        paintToolbar();
      },
    ),
  );

  // New opens, inspections and runs land in the diagnostics history; refresh the page on view.
  let diagTimer = null;
  cleanups.push(
    watch(
      app,
      (s) => [s.script, s.model.status, TERMINAL.includes(s.run.status) ? s.run.status : null],
      () => {
        if (local.view !== "diagnostics") return;
        clearTimeout(diagTimer);
        diagTimer = setTimeout(() => void diagnostics.load(), 300);
      },
    ),
    () => clearTimeout(diagTimer),
  );

  // Elapsed, stall and the running call's wall time keep moving between events.
  const tick = setInterval(() => {
    const s = app.getState();
    if (!isLive(s)) return;
    paintHead(s);
    if (local.view === "calls") calls.paint(s);
  }, 500);
  cleanups.push(() => clearInterval(tick));

  // Ctrl+F inside the console finds in the log.
  const onKey = (e) => {
    if (ui.matchShortcut(e, "Mod+F")) {
      e.preventDefault();
      e.stopPropagation();
      if (local.view !== "log") setView("log");
      search.focus();
      search.input.select();
    } else if (e.key === "End" && e.target === log.el.querySelector(".con-log")) {
      log.jumpToLatest();
    }
  };
  root.addEventListener("keydown", onKey);
  cleanups.push(() => root.removeEventListener("keydown", onKey));

  // Commands tied to this panel.
  const commands = [
    {
      id: "console.find",
      title: "Find in run log",
      group: "Console",
      run: () => {
        showConsole();
        setView("log");
        requestAnimationFrame(() => search.focus());
      },
    },
    {
      id: "console.errors",
      title: "Show only errors in the run log",
      group: "Console",
      run: () => {
        showConsole();
        setView("log");
        levelSwitch.update({ value: "error" });
        log.setFilter("error");
        paintToolbar();
      },
    },
    {
      id: "console.all-levels",
      title: "Show every level in the run log",
      group: "Console",
      run: () => {
        showConsole();
        setView("log");
        levelSwitch.update({ value: "all" });
        log.setFilter("all");
        paintToolbar();
      },
    },
    {
      id: "console.latest",
      title: "Jump to the latest log line",
      group: "Console",
      run: () => {
        showConsole();
        setView("log");
        log.jumpToLatest();
      },
    },
    {
      id: "console.copy",
      title: "Copy run log",
      group: "Console",
      enabled: (s) => s.run.lines.length > 0,
      run: () => copyLog(),
    },
    {
      id: "console.download",
      title: "Save run log as text…",
      group: "Console",
      enabled: (s) => s.run.lines.length > 0,
      run: () => downloadLog(),
    },
    {
      id: "console.calls",
      title: "Show analyze calls",
      group: "Console",
      run: () => {
        showConsole();
        setView("calls");
      },
    },
    {
      id: "console.monitor",
      title: "Show analysis monitor",
      group: "Console",
      keywords: "convergence norm iterations algorithm test tolerance input motion retries",
      run: () => showMonitor(),
    },
    {
      id: "console.next-failed-call",
      title: "Go to next failed analyze call",
      group: "Console",
      keywords: "failed analyze call rc nonzero retry",
      enabled: (s) => s.run.calls.some((c) => c.rc != null && c.rc !== 0),
      run: () => stepFailedCall(1),
    },
    {
      id: "console.previous-failed-call",
      title: "Go to previous failed analyze call",
      group: "Console",
      keywords: "failed analyze call rc nonzero retry",
      enabled: (s) => s.run.calls.some((c) => c.rc != null && c.rc !== 0),
      run: () => stepFailedCall(-1),
    },
    {
      id: "console.history",
      title: "Show run history",
      group: "Console",
      enabled: (s) => !s.metaError,
      run: () => {
        showConsole();
        setView("history");
        void app.loadRuns();
      },
    },
    {
      id: "console.failed-opens",
      title: "Show failed opens",
      group: "Console",
      run: () => setView("failures"),
    },
    {
      id: "console.retry-failed-open",
      title: "Retry the latest failed open",
      group: "Console",
      enabled: (s) => s.openFailures.some((f) => !f.resolvedAt),
      run: () => {
        setView("failures");
        const f = app.getState().openFailures.find((x) => !x.resolvedAt);
        if (f) return app.retryOpenFailure(f.path);
      },
    },
    {
      id: "console.diagnostics",
      title: "Show diagnostics history",
      group: "Console",
      keywords: "diagnostics history sqlite opens inspections runs failures search",
      run: () => setView("diagnostics"),
    },
    {
      id: "console.diagnostics-regressions",
      title: "Show diagnostics regressions",
      group: "Console",
      keywords: "diagnostics regression failed after success",
      run: () => {
        setView("diagnostics");
        return diagnostics.show({ status: "regression" });
      },
    },
    {
      id: "console.diagnostics-failures",
      title: "Show failed diagnostics events",
      group: "Console",
      keywords: "diagnostics failed errors",
      run: () => {
        setView("diagnostics");
        return diagnostics.show({ status: "failed" });
      },
    },
    {
      id: "console.copy-diagnostic",
      title: "Copy the selected diagnostics event",
      group: "Console",
      enabled: () => local.view === "diagnostics" && !!diagnostics.selected(),
      run: () => diagnostics.copySelected(),
    },
    {
      id: "console.copy-failed-opens",
      title: "Copy failed opens report",
      group: "Console",
      enabled: (s) => s.openFailures.length > 0,
      run: () => copyFailures(),
    },
    {
      id: "console.clear-failed-opens",
      title: "Clear failed opens",
      group: "Console",
      enabled: (s) => s.openFailures.length > 0,
      run: () => app.clearOpenFailures(),
    },
  ];
  for (const c of commands)
    cleanups.push(
      app.registerCommand({
        ...c,
        run: () => {
          showConsole();
          if (["console.copy", "console.download"].includes(c.id)) setView("log");
          const result = c.run();
          if (c.id !== "console.find")
            requestAnimationFrame(() =>
              [...root.querySelectorAll(".con-log, [role=grid]")]
                .find((el) => el.getClientRects().length)
                ?.focus(),
            );
          return result;
        },
      }),
    );

  paintToolbar();
  return () => {
    root.removeEventListener("pointerover", cellTip);
    cleanups.forEach((fn) => fn());
    log.destroy();
    calls.destroy();
    monitor.destroy();
    history.destroy();
    diagnostics.destroy();
    root.replaceChildren();
  };
}

function firstLine(text) {
  return text
    ? (text
        .split("\n")
        .find((l) => l.trim())
        ?.trim() ?? null)
    : null;
}

/** Console tab: a running dot while live, the error count (log rows at error level) once there are errors. */
const errorCounts = new WeakMap();
function badge(s) {
  let n = errorCounts.get(s.run.lines);
  if (n == null) {
    n = 0;
    // Count rows as the log shows them (and as its Errors filter counts): one per text line.
    for (const l of s.run.lines)
      if (l.level === "error") n += l.kind === "log" ? l.text.split("\n").length : 1;
    errorCounts.set(s.run.lines, n);
  }
  if (n) return { text: String(n), tone: "error" };
  if (isLive(s)) return { tone: "running" };
  return s.run.status === "failed" ? { tone: "error" } : null;
}

export default {
  id: "console",
  panels: [{ title: "Console", slot: "bottom", mount, badge }],
} satisfies Feature;
