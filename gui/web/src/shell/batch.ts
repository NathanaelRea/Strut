// Batch and parameter sweep UI. A toolbar chip shows the queue's progress and opens the Batch
// runs dialog, where the user queues explicit scripts or sweeps a template script's {{name}}
// tokens, then follows, cancels and steps through the results. The dialog can be closed while
// the queue runs; results navigation also works from commands.
//
// buildBatch(app, { api }) -> { el, open(tab?), queue, destroy }. Runs start through
// api.startRun with the current threads, capture, steps and unit labels plus each job's
// parameters; api.projectUrl(runId), when present, adds project archive downloads.
import type { App } from "../panels.js";
import type { Api } from "../contract.js";
import * as ui from "../ui/index.js";
import { isLive } from "../state/app.js";
import { chosenThreads } from "../state/capture.js";
import {
  expandSweep,
  fileName,
  formatParameters,
  MAX_BATCH_JOBS,
  parseValues,
  scriptJobs,
  sweepJobs,
  sweepSize,
  templateTokens,
  type SweepAxis,
  type SweepMode,
} from "./batch-plan.js";
import { createBatchQueue, isFinished, type JobState, type QueueSnapshot } from "./batch-queue.js";
import { buildStudyResults, type StudyApi } from "./batch-results.js";
import { downloadProject, openProvenance } from "./provenance.js";

export type BatchApi = Pick<Api, "startRun" | "cancelRun" | "watchRun" | "readSource" | "projectUrl"> &
  StudyApi;

const STATUS_TAG: Record<JobState["status"], { status: string; text: string }> = {
  pending: { status: "pending", text: "Queued" },
  starting: { status: "pending", text: "Starting" },
  running: { status: "running", text: "Running" },
  completed: { status: "completed", text: "Completed" },
  "completed-with-failures": { status: "warning", text: "Failed calls" },
  failed: { status: "failed", text: "Failed" },
  cancelled: { status: "cancelled", text: "Cancelled" },
  skipped: { status: "cancelled", text: "Skipped" },
};

export function buildBatch(app: App, { api }: { api: BatchApi }) {
  const cleanups: (() => void)[] = [];
  let snap: QueueSnapshot = { jobs: [], active: false, cancelling: false, done: 0, progress: 0 };
  let follow = true;
  let studyNumber = 0;
  let cursor: string | null = null; // runId of the result in view, for previous/next

  const threads = () => {
    const s = app.getState();
    return chosenThreads(s.meta, s.layout);
  };
  // Unit labels belong to a model, so only a job for the open script carries the ones in view.
  const units = (path: string) => {
    const s = app.getState();
    return s.script?.path === path ? s.view.units : undefined;
  };
  const queue = createBatchQueue(
    {
      startRun: (path, parameters) => {
        const s = app.getState();
        return api.startRun(
          path,
          threads(),
          s.capture.options ?? undefined,
          s.capture.steps ?? undefined,
          undefined,
          units(path),
          parameters,
        );
      },
      cancelRun: (id) => api.cancelRun(id),
      watchRun: (id, watcher) => api.watchRun(id, watcher),
    },
    {
      onChange(next) {
        snap = next;
        render();
      },
      onRunStarted(job) {
        void app.loadRuns();
        // Following shows each run live; only take over the view when nothing else is running.
        if (follow && job.runId && !(isLive(app.getState()) && app.getState().run.id !== job.runId)) {
          cursor = job.runId;
          app.displayRun(job.runId);
        }
      },
      onRunFinished() {
        void app.loadRuns();
      },
      onIdle(final) {
        if (!final.jobs.length || final.jobs.some((j) => !isFinished(j.status))) return;
        const failed = final.jobs.filter((j) => j.status === "failed").length;
        const ok = final.jobs.filter((j) => j.status === "completed").length;
        ui.showToast({
          tone: failed ? "warning" : "success",
          title: `Batch finished · ${ok} of ${final.jobs.length} completed`,
          message: failed ? `${failed} failed` : undefined,
          action: { label: "Show batch", onClick: () => open() },
        });
      },
    },
  );
  cleanups.push(() => queue.destroy());

  /* ---------------------------------------------------------------- toolbar chip */

  const chipLabel = ui.h("span", { class: "batch-chip-label" });
  const chipBar = ui.h("span", { class: "batch-chip-bar" }, ui.h("span", { class: "batch-chip-fill" }));
  const chip = ui.h(
    "button",
    { type: "button", class: "batch-chip", hidden: true, onClick: () => open() },
    ui.icon("list"),
    chipLabel,
    chipBar,
  );

  function renderChip() {
    const total = snap.jobs.length;
    chip.hidden = !total;
    chip.classList.toggle("is-active", snap.active);
    const failed = snap.jobs.filter((j) => j.status === "failed").length;
    chip.classList.toggle("has-failures", failed > 0);
    chipLabel.textContent = snap.active
      ? `Batch ${Math.min(snap.done + 1, total)}/${total}`
      : `Batch ${snap.done}/${total}`;
    (chipBar.firstChild as HTMLElement).style.width = `${Math.round(snap.progress * 100)}%`;
    chip.setAttribute("aria-label", `Batch runs: ${snap.done} of ${total} finished`);
    ui.setTip(
      chip,
      snap.active
        ? `Batch running · ${snap.done} of ${total} finished${failed ? ` · ${failed} failed` : ""}`
        : `Batch · ${snap.done} of ${total} finished`,
    );
  }

  /* ---------------------------------------------------------------- dialog */

  let dialog: ReturnType<typeof ui.createDialog> | null = null;
  let tab: "scripts" | "sweep" = "scripts";
  let workspace: "queue" | "study" = "queue";
  let paint: (() => void) | null = null;

  function render() {
    renderChip();
    paint?.();
  }

  const results = () => snap.jobs.filter((j) => j.runId && j.status !== "starting");
  function show(runId: string) {
    cursor = runId;
    app.displayRun(runId);
    paint?.();
  }
  function step(dir: 1 | -1) {
    const list = results();
    if (!list.length) return;
    const shown = cursor ?? app.getState().run.id;
    const i = list.findIndex((j) => j.runId === shown);
    const target = list[i < 0 ? (dir > 0 ? 0 : list.length - 1) : (i + dir + list.length) % list.length];
    show(target.runId);
  }
  async function provenance(runId: string) {
    let row = app.getState().runHistory.data?.find((r) => r.runId === runId);
    if (!row) {
      await app.loadRuns();
      row = app.getState().runHistory.data?.find((r) => r.runId === runId);
    }
    if (row) openProvenance(app, row, { projectUrl: api.projectUrl });
    else ui.showToast({ tone: "warning", title: "Run " + runId + " is no longer retained" });
  }

  function open(which?: "scripts" | "sweep" | "study") {
    if (which === "study") workspace = "study";
    else if (which) {
      workspace = "queue";
      tab = which;
    }
    if (dialog?.isOpen()) {
      paint?.();
      return;
    }
    const body = ui.h("div", { class: "batch-sheet" });
    let shownWorkspace = workspace;
    const switcher = ui.createSegmented<"queue" | "study">({
      label: "Batch workspace",
      value: workspace,
      options: [
        { value: "queue", label: "Queue" },
        { value: "study", label: "Study results" },
      ],
      onChange: (value) => {
        shownWorkspace = workspace = value;
        paint?.();
      },
    });
    const study = buildStudyResults(api, {
      show(id) {
        dialog?.close();
        show(id);
      },
      compare(id) {
        dialog?.close();
        show(id);
        void app.runCommand("plots.compare");
      },
    });
    dialog = ui.createDialog({
      title: "Batch runs",
      width: 760,
      body,
      onClose: () => {
        paint = null;
        study.destroy();
        dialog?.destroy();
        dialog = null;
      },
    });
    const composer = buildComposer();
    const list = buildQueueList();
    const queuePane = ui.h("div", { class: "batch-queue-pane" }, composer.el, list.el);
    body.append(switcher.el, queuePane, study.el);
    paint = () => {
      const studying = workspace === "study";
      if (shownWorkspace !== workspace) {
        shownWorkspace = workspace;
        switcher.update({ value: workspace });
      }
      if (dialog) dialog.el.style.width = studying ? "1160px" : "760px";
      queuePane.hidden = studying;
      if (!studying) {
        composer.paint();
        list.paint();
      }
      study.paint(snap.jobs, studying);
    };
    paint();
    dialog.open();
  }

  /* ---------------------------------------------------------------- composer */

  function buildComposer() {
    const tabs = ui.createSegmented<"scripts" | "sweep">({
      label: "Batch kind",
      size: "sm",
      value: tab,
      options: [
        { value: "scripts", label: "Scripts" },
        { value: "sweep", label: "Parameter sweep" },
      ],
      onChange: (v) => {
        tab = v;
        paintComposer();
      },
    });
    const opts = ui.h(
      "div",
      { class: "batch-options" },
      ui.createCheckbox({
        label: "Show each run as it starts",
        checked: follow,
        onChange: (v) => (follow = v),
      }).el,
      ui.createCheckbox({
        label: "Stop after a failed run",
        checked: false,
        onChange: (v) => queue.setStopOnFailure(v),
      }).el,
    );

    // Scripts: one path per line.
    const paths = ui.h("textarea", {
      class: "batch-paths",
      rows: 5,
      spellcheck: false,
      "aria-label": "Script paths, one per line",
      placeholder: "examples/frame.tcl\nexamples/frame_pushover.py",
      onInput: () => paintComposer(),
    }) as HTMLTextAreaElement;
    const scriptOptions = () =>
      (app.getState().scripts.data ?? [])
        .filter((s) => s.role !== "fragment")
        .map((s) => ({ value: s.path, label: s.path }));
    const pick = ui.createSelect<string>({
      label: "Add script",
      placeholder: "Add script from catalog…",
      size: "sm",
      width: 300,
      options: scriptOptions(),
      onChange: (path) => {
        addPath(path);
        pick.update({ value: undefined });
      },
    });
    const addOpen = ui.createButton({
      label: "Add open script",
      icon: "plus",
      size: "sm",
      onClick: () => addPath(app.getState().script?.path),
    });
    function addPath(path?: string) {
      if (!path) return;
      paths.value = (paths.value.trimEnd() ? paths.value.trimEnd() + "\n" : "") + path;
      paintComposer();
    }
    const scriptsPane = ui.h(
      "div",
      { class: "batch-pane" },
      ui.h("div", { class: "batch-row" }, pick.el, addOpen.el),
      paths,
    );

    // Sweep: template path, tokens, values per token.
    let template = app.getState().script?.path ?? "";
    let tokens: string[] = [];
    let tokenError = "";
    let loading = false;
    let mode: SweepMode = "grid";
    const specs = new Map<string, string>();
    const templateInput = ui.h("input", {
      class: "batch-input batch-template",
      value: template,
      spellcheck: false,
      "aria-label": "Template script path",
      placeholder: "path/to/template.tcl",
      onChange: (e: Event) => {
        template = (e.target as HTMLInputElement).value.trim();
        void scan();
      },
    }) as HTMLInputElement;
    const useOpen = ui.createButton({
      label: "Use open script",
      size: "sm",
      onClick: () => {
        template = app.getState().script?.path ?? "";
        templateInput.value = template;
        void scan();
      },
    });
    const modeCtl = ui.createSegmented<SweepMode>({
      label: "Combine",
      size: "sm",
      value: mode,
      options: [
        { value: "grid", label: "Every combination" },
        { value: "zip", label: "Pair by position" },
      ],
      onChange: (v) => {
        mode = v;
        paintComposer();
      },
    });
    const tokenRows = ui.h("div", { class: "batch-tokens" });
    const sweepPane = ui.h(
      "div",
      { class: "batch-pane" },
      ui.h("div", { class: "batch-row" }, templateInput, useOpen.el),
      tokenRows,
      ui.h("div", { class: "batch-row" }, ui.h("span", { class: "batch-muted" }, "Combine"), modeCtl.el),
    );
    async function scan() {
      tokens = [];
      tokenError = "";
      if (!template) return paintComposer();
      loading = true;
      paintComposer();
      const asked = template;
      try {
        const s = app.getState();
        const text =
          s.script?.path === asked && s.source.data?.text != null && !s.edit.dirty
            ? s.source.data.text
            : (await api.readSource(asked)).text;
        if (asked !== template) return;
        tokens = templateTokens(text);
        if (!tokens.length) tokenError = "No {{name}} tokens in this script.";
      } catch (error) {
        if (asked === template) tokenError = (error as Error).message;
      } finally {
        if (asked === template) loading = false;
        paintComposer();
      }
    }

    const summary = ui.h("div", { class: "batch-summary", role: "status" });
    const queueBtn = ui.createButton({
      label: "Queue runs",
      icon: "play",
      variant: "primary",
      onClick: () => submit(),
    });
    const content = ui.h("div", { class: "batch-compose-body" });
    const el = ui.h(
      "section",
      { class: "batch-compose", "aria-label": "Add runs" },
      ui.h("div", { class: "batch-row batch-head" }, tabs.el, opts),
      content,
      ui.h("div", { class: "batch-row batch-foot" }, summary, queueBtn.el),
    );

    // Build the would-be jobs; returns an error string instead of throwing.
    function plan(): { jobs?: ReturnType<typeof scriptJobs>; error?: string; count: number } {
      if (tab === "scripts") {
        const list = paths.value.split("\n").filter((l) => l.trim());
        if (!list.length) return { count: 0, error: "Add one or more scripts." };
        if (list.length > MAX_BATCH_JOBS)
          return { count: list.length, error: `At most ${MAX_BATCH_JOBS} runs` };
        return { count: list.length, jobs: scriptJobs(list) };
      }
      if (!template) return { count: 0, error: "Choose a template script." };
      if (loading) return { count: 0, error: "Reading template…" };
      if (tokenError) return { count: 0, error: tokenError };
      const axes: SweepAxis[] = [];
      for (const name of tokens) {
        try {
          axes.push({ name, values: parseValues(specs.get(name) ?? "") });
        } catch (error) {
          return { count: 0, error: `${name}: ${(error as Error).message}` };
        }
      }
      try {
        const sets = expandSweep(axes, mode);
        return { count: sets.length, jobs: sweepJobs(template, sets) };
      } catch (error) {
        return { count: sweepSize(axes, mode), error: (error as Error).message };
      }
    }

    function paintTokens() {
      const shown = [...tokenRows.querySelectorAll<HTMLElement>("[data-token]")].map((r) => r.dataset.token);
      if (shown.join() !== tokens.join() || !tokens.length) {
        tokenRows.replaceChildren(
          ...(loading
            ? [ui.h("span", { class: "batch-muted" }, "Reading template…")]
            : tokenError
              ? [ui.h("span", { class: "batch-muted" }, tokenError)]
              : tokens.map((name) =>
                  ui.h(
                    "label",
                    { class: "batch-token", "data-token": name },
                    ui.h("code", null, `{{${name}}}`),
                    ui.h("input", {
                      class: "batch-input",
                      value: specs.get(name) ?? "",
                      spellcheck: false,
                      "aria-label": `Values for ${name}`,
                      placeholder: "1, 2, 5  or  0:1:0.25  or  0:1 x5",
                      onInput: (e: Event) => {
                        specs.set(name, (e.target as HTMLInputElement).value);
                        paintComposer();
                      },
                    }),
                    ui.h("span", { class: "batch-token-preview" }),
                  ),
                )),
        );
      }
      for (const row of tokenRows.querySelectorAll<HTMLElement>("[data-token]")) {
        const preview = row.querySelector(".batch-token-preview");
        const spec = specs.get(row.dataset.token) ?? "";
        let text = "",
          bad = false;
        if (spec.trim())
          try {
            const v = parseValues(spec);
            text = v.length > 6 ? `${v.slice(0, 5).join(", ")} … ${v.at(-1)} (${v.length})` : v.join(", ");
          } catch (error) {
            text = (error as Error).message;
            bad = true;
          }
        preview.textContent = text;
        preview.classList.toggle("is-error", bad);
        row.querySelector("input").setAttribute("aria-invalid", String(bad));
      }
    }

    function paintComposer() {
      tabs.update({ value: tab });
      // Swap panes only on a tab change: re-inserting the same pane on every keystroke would
      // blur the field being typed in.
      const pane = tab === "scripts" ? scriptsPane : sweepPane;
      if (content.firstChild !== pane || content.childNodes.length !== 1) content.replaceChildren(pane);
      if (tab === "sweep") paintTokens();
      const p = plan();
      summary.textContent = p.error ?? `${p.count} run${p.count === 1 ? "" : "s"} will be queued`;
      summary.classList.toggle("is-error", !!p.error && p.count > 0);
      queueBtn.update({
        disabled: !p.jobs?.length,
        label: p.jobs?.length ? `Queue ${p.jobs.length} run${p.jobs.length === 1 ? "" : "s"}` : "Queue runs",
      });
    }

    function submit() {
      const p = plan();
      if (!p.jobs?.length) return;
      if (tab === "sweep" && app.getState().script?.path === template && app.getState().edit.dirty)
        ui.showToast({
          tone: "warning",
          title: "Sweeping the saved template",
          message: "Unsaved edits to " + fileName(template) + " are not part of this batch.",
        });
      if (tab === "sweep") {
        const study = String(++studyNumber);
        queue.enqueue(p.jobs.map((job) => ({ ...job, study })));
      } else queue.enqueue(p.jobs);
      if (tab === "scripts") paths.value = "";
      paintComposer();
    }

    if (tab === "sweep" || template) void scan();
    return {
      el,
      paint() {
        pick.update({ options: scriptOptions() });
        paintComposer();
      },
    };
  }

  /* ---------------------------------------------------------------- queue list */

  function buildQueueList() {
    const progress = ui.createProgressBar({ size: "sm", value: 0, label: "Queue" });
    const cancel = ui.createButton({
      label: "Cancel batch",
      icon: "stop",
      variant: "danger",
      size: "sm",
      onClick: () => void queue.cancel(),
    });
    const retry = ui.createButton({
      label: "Retry failed",
      icon: "rerun",
      size: "sm",
      onClick: () => queue.retry(),
    });
    const clearDone = ui.createButton({
      label: "Clear finished",
      size: "sm",
      onClick: () => queue.clearFinished(),
    });
    const prev = ui.createIconButton({
      icon: "chevron-left",
      label: "Previous result",
      onClick: () => step(-1),
    });
    const next = ui.createIconButton({ icon: "chevron-right", label: "Next result", onClick: () => step(1) });
    const rows = ui.h("ol", { class: "batch-jobs", "aria-label": "Batch queue" });
    const el = ui.h(
      "section",
      { class: "batch-queue", "aria-label": "Queue" },
      ui.h(
        "div",
        { class: "batch-row batch-queue-head" },
        progress.el,
        ui.h("span", { class: "batch-nav", role: "group", "aria-label": "Results" }, prev.el, next.el),
        retry.el,
        clearDone.el,
        cancel.el,
      ),
      rows,
    );

    function row(job: JobState) {
      const tag = STATUS_TAG[job.status];
      const shown = job.runId && job.runId === (cursor ?? app.getState().run.id);
      const actions = [];
      if (job.runId && job.status !== "starting")
        actions.push(
          ui.createButton({
            label: shown ? "Showing" : "Show",
            size: "sm",
            disabled: !!shown,
            onClick: () => show(job.runId),
          }).el,
          ui.createIconButton({
            icon: "info",
            label: "Provenance",
            onClick: () => void provenance(job.runId),
          }).el,
        );
      if (job.runId && isFinished(job.status) && api.projectUrl)
        actions.push(
          ui.createIconButton({
            icon: "download",
            label: "Download project",
            onClick: () => downloadProject(api.projectUrl, { runId: job.runId, path: job.path }),
          }).el,
        );
      if (job.status === "pending")
        actions.push(
          ui.createIconButton({ icon: "x", label: "Remove from queue", onClick: () => queue.remove(job.key) })
            .el,
        );
      const live = job.status === "running" || job.status === "starting";
      return ui.h(
        "li",
        {
          class: ui.cx("batch-job", { "is-shown": !!shown, "is-live": live }),
          "data-status": job.status,
          "data-key": job.key,
        },
        ui.createTag({ status: tag.status, text: tag.text }).el,
        ui.h(
          "span",
          { class: "batch-job-main" },
          ui.h("span", { class: "batch-job-name", title: job.path }, fileName(job.path)),
          job.parameters && ui.h("span", { class: "batch-job-params" }, formatParameters(job.parameters)),
          job.error && ui.h("span", { class: "batch-job-error", title: job.error }, job.error),
        ),
        ui.h("span", { class: "batch-job-meta" }, meta(job)),
        ui.h("span", { class: "batch-job-actions" }, actions),
      );
    }
    const meta = (job: JobState) =>
      [
        (job.status === "running" || job.status === "starting") && job.progress != null
          ? Math.round(job.progress * 100) + "%"
          : "",
        job.frames != null ? `${ui.formatInt(job.frames)} frames` : "",
        job.endedAt && job.startedAt ? ui.formatDuration(job.endedAt - job.startedAt) : "",
      ]
        .filter(Boolean)
        .join(" · ");
    // Rows are rebuilt only when what they show changes; progress ticks update the meta text in
    // place, so buttons stay put (and clickable) while a run streams.
    const built = new Map<string, { el: HTMLElement; sig: string }>();
    const signature = (job: JobState) =>
      JSON.stringify([
        job.status,
        job.runId,
        job.error,
        job.runId && job.runId === (cursor ?? app.getState().run.id),
      ]);

    return {
      el,
      paint() {
        const total = snap.jobs.length;
        const failed = snap.jobs.filter((j) => j.status === "failed").length;
        progress.update({
          value: total ? snap.progress : 0,
          tone: failed ? "failed" : snap.active ? "running" : "completed",
          label: total ? `${snap.done} of ${total} finished` : "Queue is empty",
          detail: snap.cancelling ? "Cancelling…" : failed ? `${failed} failed` : "",
        });
        cancel.el.hidden = !snap.active && !snap.jobs.some((j) => j.status === "pending");
        cancel.update({ disabled: snap.cancelling });
        retry.el.hidden = !snap.jobs.some((j) => ["failed", "cancelled", "skipped"].includes(j.status));
        clearDone.el.hidden = !snap.jobs.some((j) => isFinished(j.status));
        const any = results().length > 0;
        prev.update({ disabled: !any });
        next.update({ disabled: !any });
        if (!total) {
          built.clear();
          rows.replaceChildren(
            ui.h("li", { class: "batch-empty" }, "Queued runs appear here, one at a time."),
          );
          return;
        }
        const keep = new Set<string>();
        const els = snap.jobs.map((job) => {
          keep.add(job.key);
          const sig = signature(job);
          let entry = built.get(job.key);
          if (!entry || entry.sig !== sig) {
            entry = { el: row(job), sig };
            built.set(job.key, entry);
          } else entry.el.querySelector(".batch-job-meta").textContent = meta(job);
          return entry.el;
        });
        for (const k of built.keys()) if (!keep.has(k)) built.delete(k);
        // Move nodes only when order or membership changed, so focus inside a row survives.
        const current = [...rows.children];
        if (current.length !== els.length || current.some((el, i) => el !== els[i]))
          rows.replaceChildren(...els);
      },
    };
  }

  /* ---------------------------------------------------------------- commands */

  const register = (cmd) => (app.getState().commands.has(cmd.id) ? () => {} : app.registerCommand(cmd));
  cleanups.push(
    register({
      id: "batch.open",
      title: "Batch runs…",
      group: "Run",
      icon: "list",
      keywords: "batch queue sweep parameters many scripts",
      run: () => open(),
    }),
    register({
      id: "batch.sweep",
      title: "Parameter sweep…",
      group: "Run",
      keywords: "batch sweep parameters template tokens",
      run: () => open("sweep"),
    }),
    register({
      id: "batch.study",
      title: "Study results…",
      group: "Run",
      keywords: "batch sweep parameters sensitivity outcomes",
      run: () => open("study"),
    }),
    register({
      id: "batch.cancel",
      title: "Cancel batch",
      group: "Run",
      enabled: () => snap.active || snap.jobs.some((j) => j.status === "pending"),
      run: () => queue.cancel(),
    }),
    register({
      id: "batch.next",
      title: "Next batch result",
      group: "Run",
      enabled: () => results().length > 0,
      run: () => step(1),
    }),
    register({
      id: "batch.previous",
      title: "Previous batch result",
      group: "Run",
      enabled: () => results().length > 0,
      run: () => step(-1),
    }),
    register({
      id: "run.provenance",
      title: "Show run provenance",
      group: "Run",
      keywords: "provenance hash dependencies parameters lineage",
      enabled: (s) => !!s.run.id || !!s.runHistory.data?.length,
      run: (runId?: string) => {
        const s = app.getState();
        const id = runId ?? s.run.id ?? s.runHistory.data?.[0]?.runId;
        if (id) void provenance(id);
      },
    }),
  );
  if (api.projectUrl)
    cleanups.push(
      register({
        id: "run.downloadProject",
        title: "Download project archive",
        group: "Run",
        icon: "download",
        keywords: "portable project archive zip export",
        enabled: (s) => !!s.run.id && !isLive(s),
        run: () => {
          const s = app.getState();
          const row = s.runHistory.data?.find((entry) => entry.runId === s.run.id);
          if (s.run.id)
            downloadProject(api.projectUrl, { runId: row?.parentRunId ?? s.run.id, path: s.run.path });
        },
      }),
    );
  // Keep "Showing" in step when the user picks another run elsewhere.
  cleanups.push(
    app.select(
      (s) => s.run.id,
      (id) => {
        if (id !== cursor) cursor = null;
        paint?.();
      },
    ),
  );

  renderChip();
  return {
    el: chip,
    open,
    /** Exposed for the shell and tests. */
    queue,
    destroy() {
      dialog?.close();
      cleanups.forEach((fn) => fn());
    },
  };
}
