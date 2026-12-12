import * as ui from "../ui/index.js";

const groups = [
  ["Nodes", /^(node|support)/],
  ["Members", /^(element|member)/],
  ["Sections", /^(section|integration)/],
  ["Fibres", /^fiber/],
  ["Springs and trusses", /^(spring|axial|material)/],
  ["Shells and continua", /./],
];
const bytes = n => n == null ? "Unknown" : ui.formatBytes(n);
const range = a => a?.length === 2 ? a.map(v => ui.formatDuration(v)).join(" – ") : "Unknown";
const source = {
  history: "from the last run of this script",
  literals: "from analyze commands",
  synthetic: "from the example model",
  user: "User estimate", unknown: "Enter an estimate"
};
const number = (label, value, change, max) => ui.h("input", {
  type: "number",
  min: 1,
  step: 1,
  max,
  value: value ?? "",
  "aria-label": label,
  onChange: e => {
    if (!e.target.value)
      change(null);
    else if (e.target.validity.valid)
      change(e.target.valueAsNumber);
  }
});

// Owner: "when we click on run, there's checkboxes for what we want to capture, and it estimates the total size required. maybe checks if we have enough space. and then also give estimate analysis time ... then we can update if adding more recorders will bump the analysis time up".
export function buildCaptureSheet(app, launch, getThreads) {
  const body = ui.h("div", {class: "capture-sheet"});
  const rows = ui.h("div", {class: "capture-rows"});
  const totals = ui.h("div", {class: "capture-summary", "aria-live": "polite"});
  const timingDetail = ui.h("div", {class:"capture-timing-detail"});
  const guidance = {
    quick:"Quick · Where did nodes move, and what were the support reactions?",
    standard:"Standard · Which members govern, and how did their end forces evolve?",
    full:"Full · How did the available section, fibre, spring and material responses evolve?"
  };
  const description = ui.h("small");
  const preset = ui.createSegmented({
    label: "Capture preset",
    options:
        ["quick", "standard", "full"].map(value => ({value, title:guidance[value], label: value[0].toUpperCase() + value.slice(1)})),
    onChange: value => {
      selectedGroups.clear();
      app.setCapture({preset: value});
    }
  });
  const identity = ui.h("strong");
  const issue = ui.h("span", {class: "capture-issue", role: "status"});
  const run = ui.createButton({
    label: "Start run",
    icon: "play",
    variant: "primary",
    onClick: () => {
      const summary = app.captureSummary();
      if (summary.plan.status !== "ready" || app.getState().capture.planStale || run.el.disabled) return;
      dialog.close();
      launch(summary.capture);
    }
  });
  body.append(
      ui.h("div", {class: "capture-heading"}, identity, preset.el, description), rows, totals, timingDetail,
      ui.h(
          "div", {class: "capture-foot"}, issue,
          ui.createButton({label: "Cancel", onClick: () => dialog.close()}).el, run.el));
  const dialog = ui.createDialog({title: "Run analysis", width: 1010, body});
  let expanded = null, path, focusKey, highlight, revealRequest = false;
  const focusSelector = "input,button";
  rows.addEventListener("focusin", event => {
    const row = event.target.closest("[data-quantity]");
    if (row) focusKey = [row.dataset.quantity,row.className,[...row.querySelectorAll(focusSelector)].indexOf(event.target)];
  });
  const selectedGroups = new Map();
  function render() {
    if (!dialog.isOpen()) return;
    const state = app.getState();
    if (state.script?.path !== path) return dialog.close();
    const {plan, time} = app.captureSummary(), data = plan.data;
    const pending = plan.status !== "ready" || state.capture.planStale;
    description.textContent = guidance[state.capture.options?.preset ?? "standard"] ?? "";
    run.update({disabled: true});
    if (pending) {
      timingDetail.replaceChildren();
      rows.setAttribute("aria-busy","true");
      issue.replaceChildren();
      preset.update({value: state.capture.options?.preset ?? ""});
      rows.querySelectorAll("[data-estimate]").forEach(el => el.textContent = "…");
      totals.textContent = plan.status === "error" ? plan.error : "Estimating capture…";
      if (state.capture.planStale && plan.status === "ready") totals.textContent = "The script changed. Refresh the estimate for this revision.";
      if (plan.status === "error" || (state.capture.planStale && plan.status === "ready"))
        totals.append(ui.createButton({label: "Refresh estimate", onClick: () => app.requestPlan()}).el);
      return;
    }
    rows.removeAttribute("aria-busy");
    preset.update({value: data.capture?.preset});
    const steps = data.stepCount, total = data.totalBytes, fits = data.fits;
    const restoreFocus = rows.contains(document.activeElement);
    const scroll = rows.scrollTop;
    const fragments = [ui.h(
        "div", {class: "capture-row capture-colhead"},
        ["Quantity", "Entities", "Per step", steps == null ? "Per 100 steps" : "Total", "Recording"].map(x => ui.h("span", null, x)))];
    for (const [name] of groups) {
      const subset = data.quantities.filter(q => groups.find(([, r]) => r.test(q.id))?.[0] === name);
      if (!subset.length) continue;
      fragments.push(ui.h("h3", null, name));
      for (const q of subset) {
        const opt = q.option, set = patch => app.setCaptureQuantity(q.id, {...opt, ...patch});
        const check = ui.createCheckbox({
          label: q.label,
          checked: !!opt && q.available,
          disabled: !q.available,
          onChange: on =>
              app.setCaptureQuantity(q.id, on ? {history: true, envelope: true, interval: 1} : false)
        });
        const nodal = /^(node|support)/.test(q.id);
        const selected = selectedGroups.get(q.id) ?? opt?.groups ?? [];
        const scope = selected.length ? selected.length + " group" + (selected.length === 1 ? "" : "s") :
            opt?.elements?.length     ? "Element range" :
                                        "Whole model";
        const edit = opt && q.available &&
            ui.createButton({
                label: scope + " · " +
                    (opt.history ? (opt.interval > 1 ? "every " + opt.interval : "history") +
                             (opt.envelope ? " + env." : "") :
                                   "envelope"),
                size: "sm",
                title: "Edit scope, interval, history and envelope",
                onClick: () => {
                  expanded = expanded === q.id ? null : q.id;
                  render();
                }
              }).el;
        fragments.push(ui.h(
            "div", {class: "capture-row", "data-quantity":q.id, "data-requested":highlight?.includes(q.id) ? "yes" : null, title: q.availabilityReason ?? q.label}, check.el,
            [
              ui.formatInt(opt ? q.entities : q.availableEntities), bytes(q.bytesPerStep), bytes(q.totalBytes ?? q.per100StepsBytes)
            ].map(t => ui.h("span", {"data-estimate": true}, t)),
            edit || ui.h("span", null, q.available ? "Off" : "Unavailable")));
        if (expanded === q.id && opt) {
          const groupList = app.groups().filter(g => g.elements?.length);
          const applyGroups = ids => {
            selectedGroups.set(q.id, ids);
            const session = groupList.filter(g => g.kind === "session" && ids.includes(g.id));
            set({
              groups: ids.filter(id => !session.some(g => g.id === id)),
              elements: session.flatMap(g => g.elements)
            });
          };
          fragments.push(ui.h(
              "div", {class: "capture-options", "data-quantity":q.id},
              ui.createCheckbox({
                  label: "History",
                  checked: opt.history,
                  onChange: history => set({history, envelope: !history || opt.envelope})
                }).el,
              ui.createCheckbox({
                  label: "Envelope",
                  checked: opt.envelope,
                  onChange: envelope => set({envelope, history: !envelope || opt.history})
                }).el,
              ui.h(
                  "label", null, "Every ",
                  number("Step interval", opt.interval, n => set({interval: n || 1})), " steps"),
              ui.createButton({label: "Whole model", size: "sm", onClick: () => applyGroups([])}).el,
              nodal ?
                  ui.h("small", null, "Node recorders cover the whole model.") :
                  groupList.map(g => ui.createCheckbox({
                                         label: g.name ?? g.id,
                                         checked: selected.includes(g.id),
                                         onChange: on => applyGroups(
                                             on ? [...selected, g.id] : selected.filter(id => id !== g.id))
                                       }).el)));
        }
        const firstBeam = q.refusal && !q.suggestedScope && q.id === "fiberStressStrain" ?
            state.model.geometry?.elements.find(e => /forcebeamcolumn|dispbeamcolumn/i.test(e.type)) :
            null;
        const suggestion =
            q.suggestedScope ?? (firstBeam ? {elements: [[firstBeam.id, firstBeam.id]]} : null);
        if (q.refusal || q.warning || (opt && q.available && q.availabilityReason))
          fragments.push(ui.h(
              "div", {class: "capture-warning"}, q.refusal || q.warning || q.availabilityReason,
              suggestion ?
                  ui.createButton({
                      label: firstBeam ? "Limit to element " + firstBeam.id : "Apply suggested scope",
                      onClick: () => {
                        selectedGroups.delete(q.id);
                        set({...suggestion, groups: []});
                      }
                    }).el :
                  q.refusal && ui.createButton({
                                   label: "Turn off " + q.label,
                                   onClick: () => app.setCaptureQuantity(q.id, false)
                                 }).el));
      }
    }
    ui.clear(rows, fragments);
    rows.scrollTop = scroll;
    if (restoreFocus && focusKey) {
      const [id, cls, index] = focusKey;
      [...rows.querySelectorAll("[data-quantity]")].find(el => el.dataset.quantity === id && el.className === cls)
        ?.querySelectorAll(focusSelector)[index]?.focus({preventScroll:true});
    }
    if (revealRequest) {
      const requested = rows.querySelector('[data-requested="yes"]');
      requested?.scrollIntoView({block:"center"});
      requested?.querySelector("input")?.focus({preventScroll:true});
      revealRequest = false;
    }
    const stat = (label, value, note) =>
        ui.h("div", null, ui.h("small", null, label), ui.h("strong", null, value), ui.h("small", null, note));
    const combined = time?.includesCapture ? time.rangeMs :
        time?.extraRangeMs && time?.baselineRangeMs ?
                                             time.baselineRangeMs.map((v, i) => v + time.extraRangeMs[i]) :
                                             null;
    ui.clear(
        totals,
        stat(
            steps == null ? "Capture per 100 steps" : "Capture size", bytes(total ?? data.per100StepsBytes),
            fits === null ? "Fit unknown" :
                fits      ? "Fits on results drive" :
                            "Exceeds disk budget"),

        stat(
            "Expected steps",
            number(
                "Expected steps", steps,
                n => {
                  app.setCaptureSteps(n);
                }),
            source[data.stepSource] ?? data.stepSource),
        stat("Results drive", bytes(data.freeBytes) + " free", bytes(data.reserveBytes) + " reserved"),
        stat(
            (time?.source === "history" ? "Estimated elapsed time" : "Estimated solver time") + (steps == null ? " / 100 steps" : ""),
            range(steps == null ? time?.per100StepsRangeMs : combined ?? time?.baselineRangeMs),
            (time?.source === "history"        ? source.history :
                 time?.source === "cost-model" ? "estimated from model size" :
                                                 "source unknown") + (time?.label ? " · " + time.label : "")),
        stat(
            steps == null ? "Recorder overhead / 100 steps" : "Recorder overhead", range(steps == null ? time?.extraPer100StepsRangeMs : time?.extraRangeMs),
            time?.extraSource === "unknown" ? "Uncalibrated recorders" : time?.extraSource ?? ""),
        stat("Threads", number("Solver threads", data.threads, n => {
               if (n) {
                 app.setLayout({threads: n});
                 app.requestPlan({threads: n});
               }
             }, state.meta?.threads?.max), "Solver"));
    const previous = (state.runHistory.data ?? []).filter(row => row.path === path && row.wallMs != null)
      .sort((a,b) => b.startedAt - a.startedAt)[0];
    const basis = time?.source === "history" ? "Estimate based on measured run wall time." :
      "Solver estimate excludes start-up and model build. " +
      (time?.includesCapture ? "Includes estimated recorder overhead." : steps == null ? "Includes known recorder overhead only." : "Excludes recorder overhead.");
    const location = state.meta?.savedRunsDirectory;
    ui.clear(timingDetail, ui.h("div", null, basis),
      previous && ui.h("div", null, "Last run wall time · " + ui.formatDuration(previous.wallMs) +
        " · " + ui.formatInt(previous.steps ?? previous.frames) + " steps · " +
        (previous.threads == null ? "thread count unavailable" : previous.threads + (previous.threads === 1 ? " thread" : " threads"))),
      location && ui.h("div", {title: location}, "Saved runs stored in " +
        (state.meta?.savedRunsDisplay ?? location.replace(/^\/(?:home|Users)\/[^/]+(?=\/|$)/, "~"))));
    const refused = data.quantities.find(q => q.refusal);
    ui.clear(
        issue,
        refused ? ui.createButton({
                      label: refused.label + " refused",
                      icon: "warning",
                      size: "sm",
                      onClick: () => rows.querySelector(".capture-warning")?.scrollIntoView({block: "center"})
                    }).el :
                  data.refusal || "");

    run.update({disabled: !!data.refusal || fits === false});
  }
  const stop = app.select(s => s.capture, render);
  const stopHistory = app.select(s => s.runHistory, render);
  function open(request) {
      path = app.getState().script?.path;
      if (!path) return;
      highlight = request?.quantities ?? [];
      expanded = highlight[0] ?? null;
      revealRequest = !!expanded;
      focusKey = null;
      selectedGroups.clear();
      const {script,edit,capture} = app.getState();
      identity.textContent = script.name + (edit.dirty || edit.dirtyFiles?.length ? " · Saving edits before estimating" : "");
      let options = capture.options ?? capture.plan.data?.capture;
      if (highlight.length) {
        const quantities = {...options?.quantities};
        for (const id of highlight) quantities[id] = {history:true,envelope:true,interval:1,...request.scope};
        options = {...(options ?? {preset:"standard"}), quantities};
      }
      rows.replaceChildren();
      dialog.open();
      void app.loadRuns();
      app.requestPlan({options, threads:getThreads()}).then(result => {
        if (result.status === "ready" && script.path === path)
          identity.textContent = script.name + (edit.dirty || edit.dirtyFiles?.length ? " · Edits saved" : "");
      });
      render();
    }
  const stopRequest = app.select(s => s.capture.request, request => { if (request) open(request); });
  return {open, destroy() {
      stopRequest();
      stopHistory();
      stop();
      dialog.destroy();
    }
  };
}
