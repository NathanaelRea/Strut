// Analysis monitor: the convergence test state each analyze call reports, as a live norm curve,
// iterations per call, the input motion in step with the playhead, and diagnostics that name the
// calls to look at. Clicking a call (in the list, a chart or a finding) selects it and moves the
// playhead to it; failed calls go to the last state they committed. A step picker above the norm
// chart walks the committed steps of the selected call, each with its own norm history, time and
// iterations, and moves the playhead to the frame the step committed. A failed call's final attempt
// committed nothing, so the picker keeps it as a separate entry after the committed steps.
import * as ui from "../../ui/index.js";
import {
  diagnose,
  convergenceRate,
  committedSteps,
  failedAttempt,
  stepFrame,
  RATE_TEXT,
  motionAxisLabel,
  type Diagnosis,
  type Attempt,
  type MonitorStep,
  type FailedAttempt,
} from "../../state/monitor.js";
import { seekCall, callTarget, nextFailed } from "./navigate.js";

const LEVEL_ICON = { error: "error", warn: "warning", info: "info" };

/** createMonitor(app) -> { el, tools, paint(snapshot), playhead(head), select(call), diagnosis(), destroy }. */
export function createMonitor(app) {
  let run = null,
    diag: Diagnosis | null = null,
    diagFor = null,
    pinned: number | null = null,
    // The step shown for the call in stepCall: a committed step ordinal, the final failed attempt, or
    // null for the default (the failed attempt of a failed call, else the latest committed step).
    stepSel: number | "failed" | null = null,
    stepCall: number | null = null,
    problemsOnly = false,
    lastMotion = null,
    lastMotionKey = "",
    lastMotionOptions = "",
    motionAxis = "all",
    lastIterKey = "",
    lastNormKey = "";

  // ---- Toolbar.
  const followBtn = ui.createButton({
    label: "Follow latest",
    icon: "play",
    size: "sm",
    disabled: true,
    onClick: () => select(null),
  });
  const prevFailBtn = ui.createIconButton({
    icon: "chevron-up",
    label: "Previous failed call",
    size: "sm",
    onClick: () => jumpFailed(-1),
  });
  const nextFailBtn = ui.createIconButton({
    icon: "chevron-down",
    label: "Next failed call",
    size: "sm",
    onClick: () => jumpFailed(1),
  });
  const filter = ui.createSegmented({
    size: "sm",
    label: "Calls shown",
    value: "all",
    options: [
      { value: "all", label: "All calls" },
      { value: "problems", label: "Failed and retried" },
    ],
    onChange: (v) => {
      problemsOnly = v === "problems";
      paintGrid();
    },
  });
  const tools = ui.h(
    "div",
    { class: "con-tools" },
    filter.el,
    ui.h("span", { class: "con-hint" }, "Failed calls"),
    prevFailBtn.el,
    nextFailBtn.el,
    ui.h("span", { class: "con-spacer" }),
    followBtn.el,
  );

  // ---- Summary and findings.
  const summary = ui.h("div", { class: "con-mon-summary", "aria-live": "polite" });
  const findings = ui.h("div", { class: "con-mon-findings" });

  // ---- Attempts grid.
  const grid = ui.createDataGrid({
    rows: [],
    rowKey: (a: Attempt) => a.call.call,
    label: "Monitored analyze calls",
    rowHeight: 22,
    empty: ui.createEmptyState({
      icon: "list",
      title: "No calls to show",
      help: "Monitored calls appear here as the run reports them.",
      compact: true,
    }).el,
    rowClass: (a: Attempt) =>
      ui.cx({
        "con-call-failed": a.failed,
        "con-mon-retry": a.retry,
        "con-call-live": a.call.rc == null && run?.status === "running",
      }),
    columns: [
      { key: "call", title: "#", width: 44, numeric: "int", get: (a) => a.call.call },
      {
        key: "result",
        title: "Result",
        width: 96,
        get: (a) => a.call.rc ?? -Infinity,
        format: (_, a) =>
          a.call.rc == null
            ? "Running"
            : a.failed
              ? a.recovered
                ? `Failed · retried`
                : `Failed · rc ${a.call.rc}`
              : a.retry
                ? "OK · retry"
                : "OK",
      },
      {
        key: "iterations",
        title: "Iter.",
        width: 52,
        numeric: "int",
        get: (a) => a.iterations ?? -1,
        format: (_, a) => (a.iterations == null ? "–" : ui.formatInt(a.iterations)),
      },
      {
        key: "norm",
        title: "Final norm",
        width: 88,
        numeric: true,
        get: (a) => a.rate?.last ?? NaN,
        format: (v) => (Number.isFinite(v) ? v.toExponential(2) : "–"),
      },
      {
        key: "rate",
        title: "Convergence",
        width: 96,
        get: (a) => a.rate?.kind ?? "",
        format: (v, a) =>
          !a.rate || v === "none"
            ? "–"
            : v === "quadratic" || v === "superlinear" || v === "linear"
              ? `${v}${a.rate.order != null ? ` · p ${a.rate.order.toFixed(1)}` : ""}`
              : v,
      },
      {
        key: "algorithm",
        title: "Algorithm",
        width: 110,
        mono: true,
        get: (a) => a.monitor?.algorithm ?? "",
        format: (v) => v || "–",
      },
      {
        key: "time",
        title: "Time",
        width: 80,
        numeric: true,
        get: (a) => a.call.endTime ?? NaN,
        format: (v) => (Number.isFinite(v) ? ui.formatNumber(v, { digits: 4 }) : "–"),
      },
    ],
    onSelect: (_, a) => a && select(a.call.call, true),
    onActivate: (a) => a && select(a.call.call, true),
  });

  // ---- Charts.
  const normHead = ui.h("strong", null, "Convergence");
  const normNote = ui.h("small", { class: "con-mon-note" });
  // ---- Step picker for the selected call.
  const prevStepBtn = ui.createIconButton({
    icon: "chevron-left",
    label: "Previous step",
    size: "sm",
    onClick: () => moveStep(-1),
  });
  const nextStepBtn = ui.createIconButton({
    icon: "chevron-right",
    label: "Next step",
    size: "sm",
    onClick: () => moveStep(1),
  });
  const stepField = ui.createNumberField({
    label: "Committed step",
    size: "sm",
    width: 72,
    min: 1,
    max: 1,
    value: 1,
    step: 1,
    scrub: false,
    format: (v) => String(Math.round(v)),
    onInput: (v) => pickStep(v),
    onChange: (v) => pickStep(v),
  });
  const stepCount = ui.h("span", { class: "con-hint", "aria-live": "polite" });
  const failedBtn = ui.createToggleButton({
    label: "Failed attempt",
    size: "sm",
    title: "The call's final attempt, which did not converge and committed no frame",
    onChange: (on) =>
      chooseStep(on ? "failed" : (committedSteps(attemptOf(pinned)?.monitor).at(-1)?.step ?? null), true),
  });
  const frameBtn = ui.createButton({
    label: "Show frame",
    size: "sm",
    onClick: () => seekStep(),
  });
  const stepBar = ui.h(
    "div",
    {
      class: "con-mon-steps",
      role: "group",
      "aria-label": "Steps of the selected call",
      style:
        "display:flex;align-items:center;gap:var(--sp-1);padding:0 var(--sp-3) var(--sp-1);flex-wrap:wrap",
    },
    prevStepBtn.el,
    stepField.el,
    stepCount,
    nextStepBtn.el,
    failedBtn.el,
    frameBtn.el,
  );
  const normChart = ui.createChart({
    legend: true,
    yIncludeZero: false,
    xLabel: "Iteration",
    yLabel: "log₁₀ norm",
    label: "Norm history of the selected call",
  });
  const iterHead = ui.h("strong", null, "Iterations per call");
  const iterNote = ui.h("small", { class: "con-mon-note" });
  const iterChart = ui.createChart({
    legend: false,
    label: "Iterations per analyze call",
    yLabel: "Iterations",
    onCursor: (x, phase) => onIterCursor(x, phase),
  });
  const motionHead = ui.h("strong", null, "Input motion");
  const motionNote = ui.h("small", { class: "con-mon-note" });
  const motionChart = ui.createChart({
    legend: false,
    label: "Input motion",
    xLabel: "Time",
    onCursor: (t) => app.seekTime(t),
  });
  const motionEmpty = ui.h(
    "div",
    { class: "con-mon-missing" },
    "No input motion. It appears when the script applies a UniformExcitation pattern, or the model has a motion sidecar.",
  );
  const tile = (head, note, body, extra = null) =>
    ui.h("section", { class: "con-mon-tile" }, ui.h("header", null, head, note), body, extra);
  const motionTile = tile(motionHead, motionNote, motionChart.el, motionEmpty);
  let preferPeak = false;
  const responseToggle = ui.createToggleButton({
    label: "Response",
    title: "Show peak displacement instead of input motion",
    size: "sm",
    onChange: (on) => {
      preferPeak = on;
      paintMotion();
    },
  });
  const motionSelect = ui.createSelect({
    label: "Monitor motion channel",
    size: "sm",
    options: [],
    onChange: (axis) => {
      motionAxis = axis;
      paintMotion();
    },
  });
  motionTile.classList.add("con-mon-motion");
  motionTile.querySelector("header").append(motionSelect.el, responseToggle.el);
  const charts = ui.h(
    "div",
    { class: "con-mon-charts" },
    ui.h(
      "section",
      { class: "con-mon-tile" },
      ui.h("header", null, normHead, normNote),
      stepBar,
      normChart.el,
    ),
    tile(iterHead, iterNote, iterChart.el),
    motionTile,
  );
  const side = ui.h("div", { class: "con-mon-side" }, summary, findings, grid.el);
  const empty = ui.h("div", { class: "con-empty" });
  const content = ui.h("div", { class: "con-mon-content" }, side, charts);
  const el = ui.h("div", { class: "con-mon" }, content, empty);

  // ---- Actions.
  function attemptOf(call: number | null) {
    if (!diag) return null;
    if (call == null) return [...diag.attempts].reverse().find((a) => a.monitor) ?? null;
    return diag.attempts.find((a) => a.call.call === call) ?? null;
  }
  function pin(call: number | null) {
    pinned = call;
    followBtn.update({ disabled: call == null });
    if (call != null) grid.select([call], { scroll: true, cursor: call });
    else grid.select([]);
  }
  function select(call: number | null, seek = false) {
    pin(call);
    stepSel = null;
    stepCall = call;
    if (call != null) {
      if (seek && run) {
        const c = run.calls.find((x) => x.call === call);
        if (c) seekCall(app, run, c);
      }
    }
    paintNorms();
    paintIterations();
  }
  function jumpFailed(step: 1 | -1) {
    if (!run) return;
    const c = nextFailed(run.calls, pinned, step);
    if (!c) {
      ui.showToast({ tone: "completed", title: "No failed analyze calls", timeout: 2000 });
      return;
    }
    select(c.call, true);
  }

  // ---- Steps of the selected call.
  type StepChoice = MonitorStep | "failed" | null;
  type Steps = { a: Attempt | null; steps: MonitorStep[]; fail: FailedAttempt | null; shown: StepChoice };
  function stepsOf(a: Attempt | null): Steps {
    const steps = committedSteps(a?.monitor);
    const fail = a ? failedAttempt(a.call) : null;
    if (a && stepCall !== a.call.call) {
      stepCall = a.call.call;
      stepSel = null;
    }
    let shown: StepChoice = null;
    if (stepSel === "failed" && fail) shown = "failed";
    else if (typeof stepSel === "number" && steps.length) shown = nearestStep(steps, stepSel);
    else if (fail) shown = "failed";
    else shown = steps.at(-1) ?? null;
    return { a, steps, fail, shown };
  }
  function nearestStep(steps: MonitorStep[], ordinal: number) {
    let best = steps[0];
    for (const s of steps) if (Math.abs(s.step - ordinal) < Math.abs(best.step - ordinal)) best = s;
    return best;
  }
  /** Show a step of the selected call. Picking a step while following pins the latest call. */
  function chooseStep(choice: number | "failed" | null, seek: boolean) {
    const a = attemptOf(pinned);
    if (!a) return;
    const repin = pinned == null;
    if (repin) pin(a.call.call);
    stepCall = a.call.call;
    stepSel = choice;
    paintNorms();
    if (repin) paintIterations();
    if (seek) seekStep(true);
  }
  function pickStep(v: number) {
    const { steps } = stepsOf(attemptOf(pinned));
    if (Number.isFinite(v) && steps.length) chooseStep(nearestStep(steps, Math.round(v)).step, true);
  }
  function moveStep(delta: 1 | -1) {
    const { steps, fail, shown } = stepsOf(attemptOf(pinned));
    const order: (MonitorStep | "failed")[] = fail ? [...steps, "failed"] : steps;
    if (!order.length) return;
    const at = shown == null ? order.length - 1 : order.indexOf(shown);
    const next = order[Math.max(0, Math.min(order.length - 1, at + delta))];
    chooseStep(next === "failed" ? "failed" : next.step, true);
  }
  /** The frame the shown step committed, or why there is none. A failed attempt shows the state the
   * call last committed, as selecting the call does. */
  function shownFrame(v: Steps): { frame: number | null; reason: string } {
    if (!run || !v.a || v.shown == null) return { frame: null, reason: "No step selected." };
    if (v.shown === "failed") {
      const t = callTarget(run, v.a.call);
      return "title" in t
        ? { frame: null, reason: `${t.title}. ${t.message}` }
        : { frame: t.frame, reason: "" };
    }
    const t = stepFrame(run, v.a.call, v.shown);
    return "reason" in t ? t : { frame: t.frame, reason: "" };
  }
  /** Move the playhead to the shown step's frame. Quiet seeks (from stepping) skip the toast. */
  function seekStep(quiet = false) {
    const target = shownFrame(stepsOf(attemptOf(pinned)));
    if (target.frame != null) app.seekFrame(target.frame);
    else if (!quiet) ui.showToast({ tone: "info", title: "No frame for this step", message: target.reason });
  }
  function paintSteps(v: Steps) {
    const { a, steps, fail, shown } = v;
    stepBar.hidden = !a || (!steps.length && !fail);
    // The inline flex layout would override the hidden attribute.
    stepBar.style.display = stepBar.hidden ? "none" : "flex";
    if (stepBar.hidden) return;
    stepBar.setAttribute("aria-label", `Steps of analyze #${a.call.call}`);
    const omitted = a.monitor?.omittedSteps ?? 0;
    const current = shown && shown !== "failed" ? shown.step : (steps.at(-1)?.step ?? 1);
    stepField.update({
      min: steps[0]?.step ?? 1,
      max: steps.at(-1)?.step ?? 1,
      value: current,
      disabled: !steps.length,
    });
    const total = steps.length ? steps.at(-1).step : 0;
    stepCount.textContent = !steps.length
      ? fail?.afterStep === 0
        ? "No committed steps"
        : "Steps not reported"
      : `of ${ui.formatInt(total)} committed` +
        (omitted ? ` · oldest ${ui.formatInt(omitted)} not kept` : "") +
        (shown === "failed" ? " · showing failed attempt" : "");
    const order: StepChoice[] = fail ? [...steps, "failed"] : steps;
    const at = order.indexOf(shown);
    prevStepBtn.update({ disabled: at <= 0 });
    nextStepBtn.update({ disabled: at < 0 || at >= order.length - 1 });
    failedBtn.el.hidden = !fail;
    failedBtn.update({ pressed: shown === "failed" });
    const target = shownFrame(v);
    frameBtn.update({
      disabled: target.frame == null,
      title:
        target.frame == null
          ? target.reason
          : shown === "failed"
            ? "Show the last committed state"
            : "Show the frame this step committed",
    });
  }

  let iterX: { x: number; call: number }[] = [];
  function onIterCursor(x: number, phase: string) {
    if (!iterX.length) return;
    let best = iterX[0];
    for (const p of iterX) if (Math.abs(p.x - x) < Math.abs(best.x - x)) best = p;
    if (phase === "end" || phase === "key") select(best.call, true);
  }

  // ---- Painting.
  const css = (name, fallback) => getComputedStyle(el).getPropertyValue(name).trim() || fallback;
  function paintSummary() {
    const latest = diag?.latest;
    const m = latest?.monitor;
    const chip = (label, value, tone?) =>
      ui.h(
        "span",
        { class: ui.cx("con-mon-chip", tone && `is-${tone}`) },
        ui.h("span", null, label),
        ui.h("b", null, value),
      );
    const chips = [];
    if (m?.algorithm) chips.push(chip("Algorithm", m.algorithm));
    if (m?.test) chips.push(chip("Test", m.test));
    if (m?.tolerance != null) chips.push(chip("Tolerance", m.tolerance.toExponential(1)));
    if (latest?.iterations != null)
      chips.push(
        chip(
          "Last",
          `${latest.iterations} it${latest.rate && latest.rate.kind !== "none" ? " · " + latest.rate.kind : ""}`,
          latest.failed ? "failed" : undefined,
        ),
      );
    if (diag?.meanIterations != null)
      chips.push(chip("Mean / max", `${diag.meanIterations.toFixed(1)} / ${diag.maxIterations}`));
    if (diag)
      chips.push(
        chip(
          "Failed",
          diag.failed.length
            ? `${diag.failed.length}${diag.recovered ? ` · ${diag.recovered} recovered` : ""}`
            : "0",
          diag.failed.length ? (diag.failed.length === diag.recovered ? "warning" : "failed") : undefined,
        ),
      );
    if (diag?.retries) chips.push(chip("Retries", String(diag.retries), "warning"));
    summary.replaceChildren(...chips);
  }
  function paintFindings() {
    findings.replaceChildren(
      ...(diag?.findings ?? []).map((f) =>
        ui.h(
          "div",
          { class: "con-mon-finding", dataset: { level: f.level } },
          ui.icon(LEVEL_ICON[f.level] ?? "info"),
          ui.h("div", null, ui.h("b", null, f.title), f.detail ? ui.h("p", null, f.detail) : null),
          f.call != null
            ? ui.createButton({
                label: `Go to #${f.call}`,
                size: "sm",
                onClick: () => select(f.call, true),
              }).el
            : null,
        ),
      ),
    );
  }
  function paintGrid() {
    const rows = (diag?.attempts ?? []).filter((a) => a.monitor && (!problemsOnly || a.failed || a.retry));
    grid.update({ rows });
    if (pinned != null) grid.select([pinned]);
  }
  function paintNorms() {
    const a = attemptOf(pinned);
    const v = stepsOf(a);
    const { shown, fail } = v;
    const step = shown && shown !== "failed" ? shown : null;
    const norms = step
      ? step.norms
      : shown === "failed"
        ? fail.norms
        : a?.monitor?.norms?.length
          ? a.monitor.norms
          : (a?.monitor?.steps.at(-1)?.norms ?? []);
    const tol = a?.monitor?.tolerance ?? null;
    // The failed call this one retries, dashed, for comparison: its final failed attempt.
    const index = a ? diag.attempts.indexOf(a) : -1;
    const before = a?.retry ? diag.attempts[index - 1] : null;
    // While a committed step of a failed call is shown, its final failed attempt, dashed.
    const failNorms = step && fail ? fail.norms : [];
    paintSteps(v);
    const key = JSON.stringify([
      a?.call.call,
      step ? step.step : shown,
      norms,
      failNorms,
      before?.call.call,
      tol,
      run?.count,
      pinned == null && a?.call.rc == null && run?.status === "running",
    ]);
    if (key === lastNormKey) return;
    lastNormKey = key;
    const log = (list) => list.map((v) => (v > 0 && Number.isFinite(v) ? Math.log10(v) : NaN));
    const xs = (n) => Array.from({ length: n }, (_, i) => i + 1);
    const series = [];
    if (norms.length)
      series.push({
        id: "norm",
        name: step
          ? `#${a.call.call} step ${step.step}`
          : shown === "failed"
            ? `#${a.call.call} failed attempt`
            : `#${a.call.call} norm`,
        x: xs(norms.length),
        y: log(norms),
        color: css(shown === "failed" || (!step && a.failed) ? "--st-failed" : "--plot-1", "#438ad5"),
      });
    if (failNorms.length)
      series.push({
        id: "failed",
        name: "Failed attempt",
        x: xs(failNorms.length),
        y: log(failNorms),
        dash: [4, 3],
        color: css("--st-failed", "#c33"),
      });
    const prior = before ? (failedAttempt(before.call)?.norms ?? before.monitor?.norms ?? []) : [];
    if (prior.length)
      series.push({
        id: "prior",
        name: `#${before.call.call} (failed)`,
        x: xs(prior.length),
        y: log(prior),
        dash: [4, 3],
        color: css("--st-failed", "#c33"),
      });
    if (tol != null && tol > 0) {
      const n = Math.max(norms.length, prior.length, failNorms.length, 2);
      series.push({
        id: "tol",
        name: "Tolerance",
        x: [1, n],
        y: [Math.log10(tol), Math.log10(tol)],
        dash: [2, 3],
        color: css("--muted", "#888"),
      });
    }
    normChart.update({ series, holdKey: a?.call.call ?? null });
    normHead.textContent = a ? `Convergence · analyze #${a.call.call}` : "Convergence";
    const rate = a ? convergenceRate(norms) : null;
    const iterations = step ? step.iterations : shown === "failed" ? fail.iterations : null;
    const where = step
      ? `Step ${step.step}${Number.isFinite(step.time) ? ` · t ${ui.formatNumber(step.time, { digits: 4 })}` : ""}`
      : shown === "failed"
        ? `Failed attempt${fail.afterStep ? ` after step ${fail.afterStep}` : fail.afterStep === 0 ? " before any commit" : ""}`
        : null;
    const its = iterations ?? norms.length;
    normNote.textContent = !a
      ? "No monitored call yet"
      : [
          where,
          !norms.length && !its
            ? "the test reported no norms"
            : `${its} iteration${its === 1 ? "" : "s"}` +
              (norms.length ? ` · ${RATE_TEXT[rate.kind]}` : "") +
              (rate.reduction != null && norms.length > 1
                ? ` · fell ${rate.reduction.toFixed(1)} decades`
                : ""),
          pinned == null && a?.call.rc == null && run?.status === "running" ? "live" : null,
        ]
          .filter(Boolean)
          .join(" · ");
    normNote.title = normNote.textContent;
  }
  function paintIterations() {
    const list = (diag?.attempts ?? []).filter((a) => a.monitor && a.iterations != null);
    const byTime =
      list.length > 0 &&
      list.every((a) => Number.isFinite(a.call.endTime)) &&
      list.every((a, i) => i === 0 || a.call.endTime >= list[i - 1].call.endTime);
    iterX = list.map((a) => ({ x: byTime ? a.call.endTime : a.call.call, call: a.call.call }));
    const key = JSON.stringify([
      list.length,
      list.at(-1)?.call.call,
      list.at(-1)?.iterations,
      list.at(-1)?.call.endTime,
      list.at(-1)?.failed,
      byTime,
      pinned,
    ]);
    if (key !== lastIterKey) {
      lastIterKey = key;
      const failed = css("--st-failed", "#c33"),
        warning = css("--st-warning", "#c90");
      const markers = list
        .filter((a) => a.failed || a.retry || a.call.call === pinned)
        .slice(-60)
        .map((a) => ({
          x: byTime ? a.call.endTime : a.call.call,
          y: a.iterations,
          dir: a.failed ? "down" : "up",
          color: a.failed ? failed : a.retry ? warning : undefined,
          label: a.call.call === pinned ? `#${a.call.call}` : a.failed ? "✕" : undefined,
        }));
      iterChart.update({
        series: list.length
          ? [
              {
                id: "iterations",
                name: "Iterations",
                x: iterX.map((p) => p.x),
                y: list.map((a) => a.iterations),
              },
            ]
          : [],
        markers,
        xLabel: byTime ? "Analysis time" : "Analyze call",
        holdKey: run?.id ?? null,
      });
    }
    iterNote.textContent = list.length
      ? `${list.length} call${list.length === 1 ? "" : "s"}${byTime ? " · drag to move the playhead" : ""}`
      : "";
    iterTime = byTime;
  }
  let iterTime = false;
  function paintMotion() {
    const motions = app.inputMotions?.() ?? [app.inputMotion?.()].filter(Boolean);
    const hasMotion = motions.length > 0;
    const start = run?.firstFrame ?? 0;
    const end = run?.count ?? 0;
    const hasResponse = end > start && run.peaks?.length >= end && run.times?.length >= end;
    responseToggle.el.hidden = !hasMotion || !hasResponse;
    const response = hasResponse && (!hasMotion || preferPeak);
    motionSelect.el.hidden = response || motions.length < 2;
    if (motionAxis !== "all" && !motions.some((motion) => String(motion.axis) === motionAxis))
      motionAxis = "all";
    const optionsKey = JSON.stringify([motionAxis, motions.map((motion) => motion.axis)]);
    if (optionsKey !== lastMotionOptions) {
      lastMotionOptions = optionsKey;
      motionSelect.update({
        value: motionAxis,
        options: [
          { value: "all", label: "All axes" },
          ...motions.map((motion) => ({ value: String(motion.axis), label: motionAxisLabel(motion.axis) })),
        ],
      });
    }
    const data = response ? run.peaks : hasMotion ? motions : null;
    const key = JSON.stringify([run?.id, start, response ? end : null, motionAxis]);
    if (data === lastMotion && key === lastMotionKey) return;
    lastMotionKey = key;
    lastMotion = data;
    motionChart.el.hidden = !data;
    motionEmpty.hidden = !!data;
    if (response) {
      // Limit live redraws to the latest window. The full record stays on the timeline.
      const first = Math.max(start, end - 2048);
      motionHead.textContent = "Peak displacement";
      motionNote.textContent =
        first === start ? ui.formatInt(end - start) + " frames" : "Latest 2,048 frames";
      motionChart.update({
        series: [
          {
            id: "peak",
            name: "Peak displacement",
            x: run.times.slice(first, end),
            y: run.peaks.slice(first, end),
          },
        ],
        legend: false,
        yUnit: app.getState().view.units.length || undefined,
        holdKey: "response-" + run.id,
      });
    } else if (hasMotion) {
      const visible = motions.filter((motion) => motionAxis === "all" || String(motion.axis) === motionAxis);
      const single = visible.length === 1 ? visible[0] : null;
      motionChart.update({
        series: visible.map((motion, i) => ({
          id: `motion-${motion.axis}`,
          name: motionAxisLabel(motion.axis),
          x: motion.times,
          y: motion.acceleration,
          color: css(`--plot-${i + 1}`, undefined),
        })),
        legend: !single,
        yUnit: visible[0].units || undefined,
        holdKey: `${run?.id}:${start}:${motionAxis}`,
      });
      motionHead.textContent = single ? `Input motion · ${motionAxisLabel(single.axis)}` : "Input motion";
      motionNote.textContent = single
        ? ui.formatInt(single.times.length) + " samples"
        : visible
            .map((motion) => `${motionAxisLabel(motion.axis)} ${ui.formatInt(motion.times.length)}`)
            .join(" · ") + " samples";
    } else {
      motionHead.textContent = "Input motion";
      motionNote.textContent = "";
    }
  }
  function paintEmpty(s) {
    const none = !diag?.monitored && !lastMotion;
    content.hidden = none;
    empty.hidden = !none;
    if (!none) return;
    const r = s.run;
    empty.replaceChildren(
      ui.createEmptyState({
        compact: true,
        icon: r.status === "idle" ? "play" : r.calls.length ? "info" : "running",
        title:
          r.status === "idle"
            ? "Run the script to monitor its analysis"
            : r.calls.length
              ? "This engine does not report convergence"
              : "Waiting for the first analyze call",
        help:
          r.status === "idle"
            ? "Each analyze call reports its algorithm, test and norm history here, with the input motion in step with the playhead."
            : r.calls.length
              ? "Analyze events carry no monitor. The Calls view still lists each call and its result."
              : "The monitor fills in as steps commit.",
      }).el,
    );
  }

  return {
    el,
    tools,
    paint(s) {
      if (run?.id !== s.run.id || run?.firstFrame !== s.run.firstFrame) {
        pinned = null;
        stepSel = null;
        stepCall = null;
        motionAxis = "all";
      }
      const statusChanged = run?.status !== s.run.status;
      run = s.run;
      if (diagFor !== run.calls) {
        diagFor = run.calls;
        diag = diagnose(run.calls);
        if (pinned != null && !run.calls.some((c) => c.call === pinned)) {
          pinned = null;
          stepSel = null;
          stepCall = null;
        }
        followBtn.update({ disabled: pinned == null });
        const failed = diag.failed.length;
        prevFailBtn.update({ disabled: !failed });
        nextFailBtn.update({ disabled: !failed });
        paintSummary();
        paintFindings();
        paintGrid();
        paintNorms();
        paintIterations();
      } else if (statusChanged) paintNorms();
      paintMotion();
      paintEmpty(s);
    },
    /** Keep chart cursors on the playhead time. */
    playhead(head) {
      const t = head?.time;
      if (!Number.isFinite(t)) return;
      motionChart.setCursor(t);
      if (iterTime) iterChart.setCursor(t);
    },
    select,
    /** Show a committed step (ordinal) or the final failed attempt of the selected call. */
    selectStep: (choice: number | "failed") => chooseStep(choice, true),
    jumpFailed,
    diagnosis: () => diag,
    destroy() {
      grid.destroy?.();
      normChart.destroy();
      iterChart.destroy();
      motionChart.destroy();
      motionSelect.destroy();
    },
  };
}
