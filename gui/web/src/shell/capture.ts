import type { App } from "../panels.js";
import * as ui from "../ui/index.js";

const groups: [string, RegExp][] = [
  ["Nodes", /^(node|support)/],
  ["Members", /^(element|member)/],
  ["Sections", /^(section|integration)/],
  ["Fibres", /^fiber/],
  ["Springs and trusses", /^(spring|axial|material)/],
  ["Shells and continua", /./],
];
// Suggest only histories the resolved recorder layout can actually provide.
const historyViews = [
  ["Member diagrams", "memberForce"],
  ["Moment–curvature", "sectionForce", "sectionDeformation"],
  ["Fibre response", "fiberStressStrain"],
  ["Spring response", "springForce", "springDeformation"],
  ["Truss response", "axialForce", "axialDeformation"],
  ["Shell resultants", "shellStress"],
  ["Quad stresses", "quadStress"],
] as const;
const bytes = (n) => (n == null ? "Unknown" : ui.formatBytes(n));
const range = (a) => (a?.length === 2 ? a.map((v) => ui.formatDuration(v)).join(" – ") : "Unknown");
const source = {
  history: "from the last run of this script",
  literals: "from analyze commands",
  synthetic: "from the example model",
  user: "User estimate",
  unknown: "Enter an estimate",
};
const number = (label, value, change: (value: number) => void, max?: number, placeholder?: string) =>
  ui.h("input", {
    type: "number",
    min: 1,
    step: 1,
    max,
    placeholder,
    value: value ?? "",
    "aria-label": label,
    onChange: (e) => {
      if (!e.target.value) change(null);
      else if (e.target.validity.valid) change(e.target.valueAsNumber);
    },
  });

// Owner: "when we click on run, there's checkboxes for what we want to capture, and it estimates the total size required. maybe checks if we have enough space. and then also give estimate analysis time ... then we can update if adding more recorders will bump the analysis time up".
export function buildCaptureSheet(app: App, launch, getThreads) {
  const body = ui.h("div", { class: "capture-sheet" });
  const rows = ui.h("div", { class: "capture-rows" });
  const totals = ui.h("div", { class: "capture-summary", "aria-live": "polite" });
  const moreStats = ui.h("div", { class: "capture-more-stats" });
  const timingDetail = ui.h("div", { class: "capture-timing-detail" });
  const guidance = {
    quick: [
      "Where did nodes move, and what were the support reactions?",
      "Smallest files and least recorder overhead. Enough to check drift, deflection and base reactions.",
    ],
    standard: [
      "Which members govern, and how did their end forces evolve?",
      "Includes member end forces where available. Use this for routine design checks.",
    ],
    full: [
      "How did the available section, fibre, spring and material responses evolve?",
      "Records every available response. Expect the largest files and the slowest run.",
    ],
  };
  const question = ui.h("strong", { class: "capture-question" });
  const description = ui.h("p", { class: "capture-explain" });
  const suggestions = ui.h("div", { class: "capture-suggestions" });
  const preset = ui.createSegmented({
    label: "Capture preset",
    options: ["quick", "standard", "full"].map((value) => ({
      value,
      title: guidance[value][0],
      label: value[0].toUpperCase() + value.slice(1),
    })),
    onChange: (value) => {
      selectedGroups.clear();
      rows.replaceChildren();
      app.setCapture({ preset: value });
    },
  });
  const identity = ui.h("strong");
  const issue = ui.h("span", { class: "capture-issue", role: "status" });
  const run = ui.createButton({
    label: "Start run",
    icon: "play",
    variant: "primary",
    onClick: () => {
      const summary = app.captureSummary();
      if (run.el.disabled) return;
      discard = null;
      // null is auto: clear any saved override so later launches let the service calibrate.
      if (summary.threads !== undefined) app.setLayout({ threads: summary.threads ?? undefined });
      dialog.close();
      launch(summary.options ?? null, summary.steps);
    },
  });
  const disclosure = (cls: string, label: string, ...content) => {
    const note = ui.h("span", { class: "capture-disclosure-note" });
    const el = ui.h(
      "details",
      { class: "capture-disclosure " + cls },
      ui.h("summary", null, ui.h("span", null, label), note),
      ...content,
    ) as HTMLDetailsElement;
    return { el, note };
  };
  const recording = disclosure("capture-recording", "Quantities, scope and intervals", rows);
  const estimate = disclosure(
    "capture-estimate",
    "Estimate details and solver threads",
    moreStats,
    timingDetail,
  );
  body.append(
    ui.h("div", { class: "capture-heading" }, identity),
    ui.h(
      "section",
      { class: "capture-decision", "aria-label": "What to record" },
      ui.h("div", { class: "capture-decision-head" }, ui.h("span", null, "What to record"), preset.el),
      question,
      description,
      suggestions,
    ),
    totals,
    recording.el,
    estimate.el,
    ui.h(
      "div",
      { class: "capture-foot" },
      issue,
      ui.createButton({ label: "Cancel", onClick: () => dialog.close() }).el,
      run.el,
    ),
  );
  let discard: (() => void) | null = null;
  const dialog = ui.createDialog({
    title: "Run analysis",
    width: 820,
    body,
    onClose: () => {
      if (dialog.isOpen()) return;
      discard?.();
      discard = null;
    },
  });
  let expanded = null,
    path,
    focusKey,
    highlight,
    revealRequest = false,
    autoOpened = false;
  const focusSelector = "input,button";
  rows.addEventListener("focusin", (event) => {
    if (!(event.target instanceof HTMLElement)) return;
    const row = event.target.closest<HTMLElement>("[data-quantity]");
    if (row)
      focusKey = [
        row.dataset.quantity,
        row.className,
        [...row.querySelectorAll(focusSelector)].indexOf(event.target),
      ];
  });
  const selectedGroups = new Map();
  function render() {
    if (!dialog.isOpen()) return;
    const state = app.getState();
    if (state.script?.path !== path) return dialog.close();
    const { plan, time } = app.captureSummary(),
      data = plan.data;
    const pending = plan.status !== "ready" || state.capture.planStale;
    const [ask, why] = guidance[state.capture.options?.preset ?? data?.capture?.preset ?? "standard"] ?? [
      "Custom recording",
      "You have chosen specific quantities. Open the quantities below to review them.",
    ];
    question.textContent = ask;
    description.textContent = why;
    run.update({ disabled: false });
    suggestions.replaceChildren();
    if (pending) {
      timingDetail.replaceChildren();
      moreStats.replaceChildren();
      recording.note.textContent = estimate.note.textContent = "";
      rows.setAttribute("aria-busy", "true");
      issue.replaceChildren();
      preset.update({ value: state.capture.options?.preset ?? "" });
      rows.querySelectorAll("[data-estimate]").forEach((el) => (el.textContent = "…"));
      totals.dataset.state = plan.status === "error" ? "error" : "pending";
      totals.textContent = plan.status === "error" ? plan.error : "Estimating run time and capture size…";
      if (state.capture.planStale && plan.status === "ready") {
        totals.dataset.state = "error";
        totals.textContent = "The script changed. Refresh the estimate for this revision.";
      }
      if (plan.status === "error" || (state.capture.planStale && plan.status === "ready"))
        totals.append(ui.createButton({ label: "Refresh estimate", onClick: () => app.requestPlan() }).el);
      return;
    }
    rows.removeAttribute("aria-busy");
    delete totals.dataset.state;
    preset.update({ value: data.capture?.preset });
    const steps = data.stepCount,
      total = data.totalBytes,
      fits = data.fits;
    const restoreFocus = rows.contains(document.activeElement);
    const scroll = recording.el.scrollTop;
    const fragments = [
      ui.h(
        "div",
        { class: "capture-row capture-colhead" },
        ["Quantity", "Entities", "Per step", steps == null ? "Per 100 steps" : "Total", "Recording"].map(
          (x) => ui.h("span", null, x),
        ),
      ),
    ];
    for (const [name] of groups) {
      const subset = data.quantities.filter((q) => groups.find(([, r]) => r.test(q.id))?.[0] === name);
      if (!subset.length) continue;
      fragments.push(ui.h("h3", null, name));
      for (const q of subset) {
        const opt = q.option,
          draft = () => app.getState().capture.options?.quantities?.[q.id] ?? opt,
          set = (patch) => {
            const current = draft();
            if (current) app.setCaptureQuantity(q.id, { ...current, ...patch });
          };
        const check = ui.createCheckbox({
          label: q.label,
          checked: !!opt && q.available,
          disabled: !q.available,
          onChange: (on) =>
            app.setCaptureQuantity(q.id, on ? { history: true, envelope: true, interval: 1 } : false),
        });
        const nodal = /^(node|support)/.test(q.id);
        const selected = selectedGroups.get(q.id) ?? opt?.groups ?? [];
        const scope = selected.length
          ? selected.length + " group" + (selected.length === 1 ? "" : "s")
          : opt?.elements?.length
            ? "Element range"
            : "Whole model";
        const edit =
          opt &&
          q.available &&
          ui.createButton({
            label:
              scope +
              " · " +
              (opt.history
                ? (opt.interval > 1 ? "every " + opt.interval : "history") + (opt.envelope ? " + env." : "")
                : "envelope"),
            size: "sm",
            title: "Edit scope, interval, history and envelope",
            onClick: () => {
              expanded = expanded === q.id ? null : q.id;
              render();
            },
          }).el;
        fragments.push(
          ui.h(
            "div",
            {
              class: "capture-row",
              "data-quantity": q.id,
              "data-requested": highlight?.includes(q.id) ? "yes" : null,
              title: q.availabilityReason ?? q.label,
            },
            check.el,
            [
              ui.formatInt(opt ? q.entities : q.availableEntities),
              bytes(q.bytesPerStep),
              bytes(q.totalBytes ?? q.per100StepsBytes),
            ].map((t) => ui.h("span", { "data-estimate": true }, t)),
            edit || ui.h("span", null, q.available ? "Off" : "Unavailable"),
          ),
        );
        if (expanded === q.id && opt) {
          const groupList = app.groups().filter((g) => g.elements?.length);
          const applyGroups = (ids) => {
            selectedGroups.set(q.id, ids);
            const session = groupList.filter((g) => g.kind === "session" && ids.includes(g.id));
            set({
              groups: ids.filter((id) => !session.some((g) => g.id === id)),
              elements: session.flatMap((g) => g.elements),
            });
          };
          fragments.push(
            ui.h(
              "div",
              { class: "capture-options", "data-quantity": q.id },
              ui.createCheckbox({
                label: "History",
                checked: opt.history,
                onChange: (history) => set({ history, envelope: !history || draft()?.envelope }),
              }).el,
              ui.createCheckbox({
                label: "Envelope",
                checked: opt.envelope,
                onChange: (envelope) => set({ envelope, history: !envelope || draft()?.history }),
              }).el,
              ui.h(
                "label",
                null,
                "Every ",
                number("Step interval", opt.interval, (n) => set({ interval: n || 1 })),
                " steps",
              ),
              ui.createButton({ label: "Whole model", size: "sm", onClick: () => applyGroups([]) }).el,
              nodal
                ? ui.h("small", null, "Node recorders cover the whole model.")
                : groupList.map(
                    (g) =>
                      ui.createCheckbox({
                        label: g.name ?? g.id,
                        checked: selected.includes(g.id),
                        onChange: (on) => {
                          const ids = selectedGroups.get(q.id) ?? selected;
                          applyGroups(on ? [...ids, g.id] : ids.filter((id) => id !== g.id));
                        },
                      }).el,
                  ),
            ),
          );
        }
        const firstBeam =
          (q.warning || q.refusal) && !q.suggestedScope && q.id === "fiberStressStrain"
            ? state.model.geometry?.elements.find((e) => /forcebeamcolumn|dispbeamcolumn/i.test(e.type))
            : null;
        const suggestion =
          q.suggestedScope ?? (firstBeam ? { elements: [[firstBeam.id, firstBeam.id]] } : null);
        if (q.refusal || q.warning || (opt && q.available && q.availabilityReason))
          fragments.push(
            ui.h(
              "div",
              { class: "capture-warning" },
              q.refusal || q.warning || q.availabilityReason,
              q.warning &&
                q.id === "fiberStressStrain" &&
                ui.h(
                  "small",
                  null,
                  ui.formatInt(q.recorderValuesPerStep) +
                    " native values per step · " +
                    bytes(q.values * 4) +
                    " of stress and strain data per step",
                ),
              suggestion
                ? ui.createButton({
                    label: firstBeam ? "Limit to element " + firstBeam.id : "Apply suggested scope",
                    onClick: () => {
                      selectedGroups.delete(q.id);
                      set({ ...suggestion, groups: [] });
                    },
                  }).el
                : q.refusal &&
                    ui.createButton({
                      label: "Turn off " + q.label,
                      onClick: () => app.setCaptureQuantity(q.id, false),
                    }).el,
            ),
          );
      }
    }
    ui.clear(rows, fragments);
    recording.el.scrollTop = scroll;
    if (restoreFocus && focusKey) {
      const [id, cls, index] = focusKey;
      [...rows.querySelectorAll<HTMLElement>("[data-quantity]")]
        .find((el) => el.dataset.quantity === id && el.className === cls)
        ?.querySelectorAll<HTMLElement>(focusSelector)
        [index]?.focus({ preventScroll: true });
    }
    if (revealRequest) {
      const requested = rows.querySelector('[data-requested="yes"]');
      requested?.scrollIntoView({ block: "center" });
      requested?.querySelector("input")?.focus({ preventScroll: true });
      revealRequest = false;
    }
    const stat = (label, value, note, tone?: string) =>
      ui.h(
        "div",
        { "data-tone": tone ?? null },
        ui.h("small", null, label),
        ui.h("strong", null, value),
        ui.h("small", null, note),
      );
    const combined = time?.includesCapture
      ? time.rangeMs
      : time?.extraRangeMs && time?.baselineRangeMs
        ? time.baselineRangeMs.map((v, i) => v + time.extraRangeMs[i])
        : null;
    const enabled = data.quantities.filter((q) => q.option && q.available);
    const recorded = enabled.length;
    question.textContent = recorded
      ? enabled
          .slice(0, 3)
          .map((q) => q.label)
          .join(", ") + (recorded > 3 ? " + " + (recorded - 3) + " more" : "")
      : "No quantities selected";
    const available = data.quantities.filter((q) => q.available).length;
    recording.note.textContent = recorded + " of " + available + " recorded";
    const autoThreads = !!state.meta?.threads?.auto && state.capture.threads === null;
    estimate.note.textContent =
      (autoThreads
        ? "Auto threads · "
        : data.threads
          ? data.threads + (data.threads === 1 ? " thread" : " threads") + " · "
          : "") +
      bytes(data.freeBytes) +
      " free";
    ui.clear(
      totals,
      stat(
        (time?.source === "history" ? "Estimated run time" : "Estimated solver time") +
          (steps == null ? " / 100 steps" : ""),
        range(steps == null ? time?.per100StepsRangeMs : (combined ?? time?.baselineRangeMs)),
        (time?.source === "history"
          ? source.history
          : time?.source === "cost-model"
            ? "estimated from model size"
            : "source unknown") + (time?.label ? " · " + time.label : ""),
      ),
      stat(
        steps == null ? "Capture per 100 steps" : "Capture size",
        bytes(total ?? data.per100StepsBytes),
        data.refusal
          ? "Recorder limit reached"
          : fits === null
            ? "Total depends on steps"
            : fits
              ? bytes(data.freeBytes) + " free"
              : bytes(Math.max(0, data.freeBytes - data.reserveBytes)) + " available after reserve",
        fits === false ? "warning" : undefined,
      ),
      stat(
        "Expected steps",
        number("Expected steps", steps, (n) => {
          app.setCaptureSteps(n);
        }),
        source[data.stepSource] ?? data.stepSource,
        data.stepSource === "unknown" ? "warning" : undefined,
      ),
    );
    ui.clear(
      moreStats,
      stat("Results drive", bytes(data.freeBytes) + " free", bytes(data.reserveBytes) + " reserved"),
      stat(
        steps == null ? "Recorder overhead / 100 steps" : "Recorder overhead",
        range(steps == null ? time?.extraPer100StepsRangeMs : time?.extraRangeMs),
        time?.extraSource === "unknown" ? "Uncalibrated recorders" : (time?.extraSource ?? ""),
      ),
      stat(
        "Threads",
        number(
          "Solver threads",
          autoThreads ? null : data.threads,
          (n) => {
            if (n) app.requestPlan({ threads: n });
            // Clearing the field returns to auto when the service calibrates CPU workers.
            else if (state.meta?.threads?.auto) app.requestPlan({ threads: null });
          },
          state.meta?.threads?.max,
          state.meta?.threads?.auto ? "Auto" : undefined,
        ),
        autoThreads ? "Calibrated at launch" : state.meta?.threads?.auto ? "Clear for auto" : "Solver",
      ),
    );
    const previous = (state.runHistory.data ?? [])
      .filter((row) => row.path === path && row.wallMs != null)
      .sort((a, b) => b.startedAt - a.startedAt)[0];
    const basis =
      time?.source === "history"
        ? "Estimate based on measured run wall time."
        : "Solver estimate excludes start-up and model build. " +
          (time?.includesCapture
            ? "Includes estimated recorder overhead."
            : steps == null
              ? "Includes known recorder overhead only."
              : "Excludes recorder overhead.");
    const location = state.meta?.savedRunsDirectory;
    ui.clear(
      timingDetail,
      ui.h("div", null, basis),
      previous &&
        ui.h(
          "div",
          null,
          "Last run wall time · " +
            ui.formatDuration(previous.wallMs) +
            " · " +
            ui.formatInt(previous.steps ?? previous.frames) +
            " steps · " +
            (previous.threads == null
              ? "thread count unavailable"
              : previous.threads + (previous.threads === 1 ? " thread" : " threads")),
        ),
      location &&
        ui.h(
          "div",
          { title: location },
          "Saved runs stored in " +
            (state.meta?.savedRunsDisplay ?? location.replace(/^\/(?:home|Users)\/[^/]+(?=\/|$)/, "~")),
        ),
    );
    const warning = data.quantities.find((q) => q.warning);
    if (warning) description.textContent = warning.warning;
    const refused = data.quantities.find((q) => q.refusal);
    if (refused && !autoOpened) {
      autoOpened = true;
      recording.el.open = true;
    }
    const showRecording = (selector: string) => {
      recording.el.open = true;
      const target = rows.querySelector<HTMLElement>(selector);
      target?.scrollIntoView({ block: "center" });
      target?.querySelector<HTMLElement>("button,input")?.focus({ preventScroll: true });
    };
    for (const [view, ...ids] of historyViews) {
      const required = ids.map((id) => data.quantities.find((q) => q.id === id));
      if (!required.every((q) => q?.available)) continue;
      const missing = required.filter((q) => !q.option?.history || !q.entities);
      if (!missing.length) continue;
      const first = missing[0];
      if (!suggestions.childElementCount) suggestions.append(ui.h("span", null, "Review recording for"));
      suggestions.append(
        ui.createButton({
          label: view,
          title: "Check history and scope for " + missing.map((q) => q.label).join(", "),
          size: "sm",
          onClick: () => {
            if (first.option) {
              expanded = first.id;
              render();
            }
            showRecording('.capture-row[data-quantity="' + first.id + '"]');
          },
        }).el,
      );
    }
    ui.clear(
      issue,
      refused
        ? ui.createButton({
            label: refused.label + " refused",
            icon: "warning",
            size: "sm",
            onClick: () => showRecording(".capture-warning"),
          }).el
        : data.refusal ||
            (fits === false
              ? ui.createButton({
                  label: "Too large for the results drive · reduce recording",
                  icon: "warning",
                  size: "sm",
                  onClick: () => showRecording(".capture-row:not(.capture-colhead)"),
                }).el
              : ""),
    );

    run.update({ disabled: !!data.refusal || fits === false });
  }
  const stop = app.select((s) => s.capture, render);
  const stopHistory = app.select((s) => s.runHistory, render);
  function open(
    request?: { quantities: string[]; scope?: object },
    configured?: Parameters<App["setCapture"]>[0],
  ) {
    path = app.getState().script?.path;
    if (!path) return;
    discard = app.beginCaptureDraft();
    highlight = request?.quantities ?? [];
    expanded = highlight[0] ?? null;
    revealRequest = !!expanded;
    focusKey = null;
    autoOpened = false;
    recording.el.open = revealRequest;
    estimate.el.open = false;
    selectedGroups.clear();
    const { script, edit, capture } = app.getState();
    identity.textContent =
      script.name + (edit.dirty || edit.dirtyFiles?.length ? " · Saving edits before estimating" : "");
    let options = configured ?? capture.options ?? capture.plan.data?.capture;
    if (highlight.length && !configured) {
      const quantities = { ...options?.quantities };
      for (const id of highlight)
        quantities[id] = { history: true, envelope: true, interval: 1, ...request.scope };
      options = { ...(options ?? { preset: "standard" }), quantities };
    }
    rows.replaceChildren();
    dialog.open();
    const reuse =
      !configured &&
      !highlight.length &&
      !edit.dirty &&
      !edit.dirtyFiles.length &&
      !capture.planStale &&
      capture.threads === getThreads() &&
      (capture.plan.status === "loading" || capture.plan.status === "ready");
    if (!reuse)
      app.requestPlan({ options, threads: getThreads() }).then((result) => {
        if (result.status === "ready" && script.path === path)
          identity.textContent =
            script.name + (edit.dirty || edit.dirtyFiles?.length ? " · Edits saved" : "");
      });
    render();
  }
  const stopRequest = app.select(
    (s) => s.capture.request,
    (request) => {
      if (request) open(request);
    },
  );
  return {
    open,
    destroy() {
      stopRequest();
      stopHistory();
      stop();
      dialog.destroy();
    },
  };
}
