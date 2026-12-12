import type { Feature } from "../registry.js";
import type { Mode } from "../../contract.js";
// Modes: compute eigenmodes without editing the script, list periods and frequencies,
// and show a mode shape in the viewport (which animates it) instead of the run results.
import * as ui from "../../ui/index.js";

const DEFAULT_COUNT = 6;
let count = DEFAULT_COUNT; // feature-local: the last count asked for

function units(view) {
  const t = view.units.time || "model time";
  return { period: t, frequency: t === "s" ? "Hz" : t ? `1/${t}` : "", eigenvalue: t ? `1/${t}²` : "" };
}

function canCompute(s) {
  return (
    !s.metaError &&
    !!s.script &&
    s.model.status !== "error" &&
    s.modes.list.status !== "loading" &&
    !s.modes.list.unsupported
  );
}
function modeList(s): Mode[] {
  return s.modes.list.status === "ready" ? (s.modes.list.data ?? []) : [];
}
function stepMode(app, delta) {
  const s = app.getState(),
    list = modeList(s);
  if (!list.length) return;
  const i = list.findIndex((m) => m.index === s.modes.active);
  const next =
    list[Math.max(0, Math.min(list.length - 1, i < 0 ? (delta > 0 ? 0 : list.length - 1) : i + delta))];
  void app.setActiveMode(next.index);
}
function table(s) {
  const u = units(s.view),
    list = modeList(s);
  const head = (name, unit) => (unit ? `${name} (${unit})` : name);
  const columns: { key: string; title: string; width?: number }[] = [
    { key: "index", title: "Mode" },
    { key: "period", title: head("Period", u.period) },
    { key: "frequency", title: head("Frequency", u.frequency) },
    { key: "eigenvalue", title: head("Eigenvalue", u.eigenvalue) },
  ];
  const axes = [
    ...new Set(
      list.flatMap((m) => [
        ...Object.keys(m.participationMassRatios ?? {}),
        ...Object.keys(m.cumulativeParticipationMassRatios ?? {}),
      ]),
    ),
  ];
  if (!list.length) return { list, columns };
  const directions = axes.length ? axes : ["MX", "MY", "MZ"];
  columns.push({ key: "direction", title: "Direction", width: 104 });
  for (const key of directions)
    columns.push(
      { key, title: key + " (%)", width: 98 },
      { key: "sum" + key, title: "Σ " + key + " (%)", width: 104 },
    );
  const sums = new Map(directions.map((key) => [key, 0]));
  const rows: Record<string, unknown>[] = list.map((m) => {
    const row: Record<string, unknown> = { ...m },
      ratios = m.participationMassRatios ?? {};
    row.direction =
      Object.entries(ratios)
        .filter(([, v]) => Number.isFinite(v) && v > 0)
        .sort((a, b) => b[1] - a[1])[0]?.[0] ?? "Not available";
    for (const key of directions) {
      row[key] = ratios[key] ?? "Not available";
      const total =
        m.cumulativeParticipationMassRatios?.[key] ??
        (Number.isFinite(ratios[key]) && sums.get(key) != null ? sums.get(key) + ratios[key] : null);
      sums.set(key, total);
      row["sum" + key] = m.participationSuspect ? "Suspect" : (total ?? "Not available");
    }
    return row;
  });
  if (axes.length) {
    const total = { index: "Total", period: "", frequency: "", eigenvalue: "", direction: "" };
    for (const key of directions) {
      total[key] = "";
      total["sum" + key] = list.some((m) => m.participationSuspect)
        ? "Suspect"
        : (sums.get(key) ?? "Not available");
    }
    rows.push(total);
  }
  return { list: rows, columns };
}
function modeHeader(app) {
  return app.exportHeader({ context: "mode", fields: [], "result mode": "modal" });
}
function copyModes(app) {
  const { list, columns } = table(app.getState());
  if (!list.length) return;
  const text = [
    ...modeHeader(app),
    columns.map((c) => c.title).join("\t"),
    ...list.map((m) => columns.map((c) => String(m[c.key])).join("\t")),
  ].join("\n");
  void ui.copyText(text).then(
    (ok) =>
      ok &&
      ui.showToast({
        tone: "completed",
        title: `Copied ${modeList(app.getState()).length} modes`,
        timeout: 2000,
      }),
  );
}
function saveModes(app) {
  const s = app.getState(),
    { list, columns } = table(s);
  if (!list.length) return;
  ui.download(
    (s.script?.name ?? "model").replace(/\.[^.]+$/, "") + "-modes.csv",
    [...modeHeader(app), ui.toCSV(list, columns)].join("\n"),
  );
}

// Keep timings local to the same model, engine and requested mode count.
function timingKey(s, n: number) {
  return ["strut.modal.v1", s.meta?.engine?.version, s.model.modelId, n].join("/");
}
function estimate(s, n: number) {
  try {
    const last = Number(localStorage.getItem(timingKey(s, n)));
    if (s.model.modelId && last > 0 && Number.isFinite(last)) return "Last solve " + ui.formatDuration(last);
  } catch {
    /* storage is optional */
  }
  const nodes = s.model.geometry?.nodeIds.length;
  if (!nodes) return "Waiting for model size";
  const dofs = nodes * (s.model.summary?.ndf ?? 3);
  // Deliberately broad. Sparsity, constraints and conditioning dominate large solves.
  if (dofs > 50000 || n > 24) return "Large model · seconds to minutes";
  if (dofs > 5000 || n > 12) return "Allow several seconds to a minute";
  return "Usually a few seconds";
}

function mount(root, app) {
  const cellTip = (event) => {
    const cell = event.target.closest("[role=gridcell], [role=columnheader]");
    if (cell) cell.title = cell.textContent.trim();
  };
  root.addEventListener("pointerover", cellTip);
  const d = ui.disposer();
  root.classList.add("md");

  const countField = ui.createNumberField({
    value: count,
    min: 1,
    max: 50,
    step: 1,
    prefix: "Modes",
    width: 92,
    label: "Number of modes",
    format: (v) => String(Math.round(v)),
    parse: (t) => Math.round(Number(t)),
    onChange: (v) => {
      count = v;
      if (app.getState().modes.list.status === "idle") paint(app.getState());
    },
  });
  d.on(countField.input, "keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      compute();
    }
  });
  const computeBtn = ui.createButton({
    label: "Compute",
    icon: "modes",
    onClick: () => compute(),
    title: "Run a modal analysis of the model as built by the script, without editing it",
  });
  const copyBtn = ui.createIconButton({ icon: "copy", label: "Copy table", onClick: () => copyModes(app) });
  const csvBtn = ui.createIconButton({
    icon: "download",
    label: "Save as CSV",
    onClick: () => saveModes(app),
  });
  const bar = ui.createToolbar({
    label: "Modes",
    items: [countField, computeBtn, { type: "spacer" }, copyBtn, csvBtn],
  });
  bar.el.classList.add("md-bar");

  const statusText = ui.h("span", { class: "md-status-text" });
  const backBtn = ui.createButton({
    label: "Back to run",
    size: "sm",
    variant: "quiet",
    icon: "x",
    title: "Show run results in the viewport again",
    onClick: () => app.setActiveMode(null),
  });
  const status = ui.h("div", { class: "md-status", role: "status" }, statusText, backBtn.el);

  const grid = ui.createDataGrid({
    rows: [],
    rowKey: (m) => m.index,
    label: "Modes",
    columns: [],
    sortRows: false,
    onSelect: (keys, row) => {
      const index = row?.index ?? keys.at(-1) ?? null;
      if (app.getState().metaError || !Number.isInteger(index)) return;
      if (index !== app.getState().modes.active) void app.setActiveMode(index);
    },
  });
  grid.el.classList.add("md-grid");
  const body = ui.h("div", { class: "md-body" });
  root.append(bar.el, status, body);

  function compute() {
    const s = app.getState();
    if (!canCompute(s)) return;
    count = Math.round(countField.value()) || DEFAULT_COUNT;
    void app.requestModes(count).then((list) => {
      if (list.status === "ready" && list.data?.length && app.getState().modes.active == null)
        requestAnimationFrame(() => grid.focus());
    });
  }

  let shown = null;
  function show(node) {
    if (shown === node) return;
    shown = node;
    body.replaceChildren(node);
  }

  const clock = ui.h("span", { class: "md-elapsed" });
  let timer: number | undefined;
  d.add(() => window.clearInterval(timer));
  function paint(s) {
    window.clearInterval(timer);
    const requested = s.modes.requested ?? count;
    if (s.modes.list.status === "loading") {
      const tick = () => {
        clock.textContent = Math.floor((performance.now() - s.modes.started) / 1000) + " s elapsed";
      };
      tick();
      timer = window.setInterval(tick, 1000);
    } else if (s.modes.list.status === "ready" && s.modes.duration && s.model.modelId) {
      try {
        localStorage.setItem(timingKey(s, requested), String(s.modes.duration));
      } catch {
        /* optional */
      }
    }
    const { list, active, shapes } = s.modes;
    const ready = list.status === "ready";
    const rows = modeList(s);
    computeBtn.update({
      disabled: !canCompute(s),
      busy: list.status === "loading",
      label: ready && rows.length ? "Recompute" : "Compute",
    });
    countField.update({ disabled: !s.script || list.unsupported });
    copyBtn.update({ disabled: !rows.length });
    csvBtn.update({ disabled: !rows.length });

    // Body.
    if (!s.script)
      show(
        ui.createEmptyState({
          icon: "modes",
          title: "No script open",
          help: "Open a script to compute its mode shapes and periods.",
          action: s.metaError
            ? undefined
            : { label: "Open script…", icon: "folder-open", onClick: () => app.runCommand("app.open") },
        }).el,
      );
    else if (list.unsupported)
      show(
        ui.createEmptyState({
          icon: "unavailable",
          tone: "unavailable",
          title: "Not available with this engine",
          help: "This engine cannot compute modes yet. An eigen command in the script still runs as usual.",
        }).el,
      );
    else if (s.model.status === "error")
      show(
        ui.createEmptyState({
          icon: "modes",
          tone: "failed",
          title: "The model did not build",
          help: "Fix the script so the model builds, then compute its modes.",
        }).el,
      );
    else if (list.status === "loading")
      show(
        ui.h(
          "div",
          { class: "md-loading" },
          ui.h(
            "div",
            { class: "md-loading-line" },
            ui.createSpinner({ size: 12 }).el,
            `Computing ${requested} mode${requested === 1 ? "" : "s"}…`,
            clock,
          ),
          ui.h("p", { class: "md-estimate" }, estimate(s, requested) + ". You can keep working."),
        ),
      );
    else if (list.status === "error")
      show(
        ui.h(
          "div",
          { class: "md-error" },
          ui.createBanner({
            tone: "failed",
            title: "Mode analysis failed after " + ui.formatDuration(s.modes.duration),
            message: firstLine(list.error),
            details: list.error,
            detailsLabel: "Engine output",
            actions: s.metaError ? [] : [{ label: "Try again", onClick: () => compute() }],
          }).el,
        ),
      );
    else if (ready && !rows.length)
      show(
        ui.createEmptyState({
          icon: "modes",
          title: "No modes returned",
          help: "The engine found no modes. Check that the model has mass.",
          action: s.metaError ? undefined : { label: "Try again", onClick: () => compute() },
        }).el,
      );
    else if (ready) {
      if (rows.length !== count && document.activeElement !== countField.input) {
        count = rows.length;
        countField.update({ value: count });
      }
      const u = units(s.view),
        digits = s.view.digits ?? 4;
      const fmt = (key) =>
        ui.fixedFormatter({
          digits,
          ref: Math.max(...rows.map((m) => Math.abs(m[key]) || 0)) || 1,
          pad: false,
        });
      const fp = fmt("period"),
        ff = fmt("frequency"),
        fe = fmt("eigenvalue");
      const data = table(s);
      grid.update({
        rows: data.list,
        columns: [
          { key: "index", title: "Mode", width: 52, numeric: "int" },
          {
            key: "period",
            title: "Period",
            unit: u.period || undefined,
            width: 72,
            numeric: true,
            format: (v) => (v === "" ? "" : fp(v)),
            tip: "T = 2π / ω",
          },
          {
            key: "frequency",
            title: "Freq.",
            unit: u.frequency || undefined,
            width: 68,
            numeric: true,
            format: (v) => (v === "" ? "" : ff(v)),
            tip: "Frequency f = 1 / T",
          },
          {
            key: "eigenvalue",
            title: "ω²",
            unit: u.eigenvalue || undefined,
            width: 76,
            numeric: true,
            format: (v) => (v === "" ? "" : fe(v)),
            tip: "Eigenvalue λ = ω²",
          },
          ...data.columns.slice(4).map((c) => ({ ...c, digits })),
        ],
      });
      grid.select(active != null ? [active] : [], { scroll: active != null });
      show(grid.el);
    } else
      show(
        ui.createEmptyState({
          icon: "modes",
          title: "Modes not computed",
          help: estimate(s, count) + ". Uses the model before the first analysis step.",
          action: s.metaError
            ? undefined
            : { label: `Compute ${count} modes`, icon: "modes", onClick: () => compute() },
        }).el,
      );

    // Status strip: what the viewport shows.
    const mode = rows.find((m) => m.index === active);
    status.hidden = !(ready && rows.length);
    root.classList.toggle("is-showing", active != null);
    backBtn.el.hidden = active == null;
    if (active == null)
      ui.clear(statusText, ui.h("span", { class: "md-muted" }, "Select a mode to show its shape."));
    else {
      const shape = shapes.get(active);
      const u = units(s.view);
      const period = mode
        ? `T ${ui.formatNumber(mode.period, { digits: s.view.digits })}${u.period ? ` ${u.period}` : ""}`
        : "";
      if (shape?.unsupported)
        ui.clear(
          statusText,
          ui.h("span", { class: "md-warn" }, `Mode ${active} shape: not available with this engine`),
        );
      else if (shape?.status === "error")
        ui.clear(
          statusText,
          ui.h("span", { class: "md-fail" }, `Mode ${active} shape failed: ${firstLine(shape.error)}`),
        );
      else if (!shape || shape.status === "loading")
        ui.clear(statusText, ui.createSpinner({ size: 12 }).el, `Loading mode ${active} shape…`);
      else {
        ui.clear(statusText, ui.h("b", null, `Mode ${active}`), " shown, not run results");
        statusText.title = `The viewport animates mode ${active}${period ? ` (${period})` : ""} instead of the run results.`;
      }
    }
    if (active == null || shapes.get(active)?.status !== "ready") statusText.title = statusText.textContent;
  }
  d.add(
    app.select(
      (s) => s.modes,
      (_, s) => paint(s),
    ),
  );
  let prevKey;
  d.add(
    app.select(
      (s) => {
        const key = [s.script, s.metaError, s.model.status, s.view.units.time, s.view.digits];
        if (!prevKey || key.some((v, i) => v !== prevKey[i])) prevKey = key;
        return prevKey;
      },
      (_, s) => paint(s),
    ),
  );

  const unregister = app.registerCommand({
    id: "modes.focus-count",
    title: "Set the number of modes to compute…",
    group: "Modes",
    run: () => {
      app.setLayout({ tabs: { right: "modes" }, collapsed: { right: false } });
      requestAnimationFrame(() => {
        countField.focus();
        countField.el.querySelector("input")?.select();
      });
    },
  });
  return () => {
    root.removeEventListener("pointerover", cellTip);
    unregister();
    d.run();
    grid.destroy();
    root.replaceChildren();
    root.classList.remove("md", "is-showing");
  };
}

function firstLine(text) {
  const lines = String(text ?? "").split("\n");
  const diagnostic = lines.find((line) =>
    /ABORT:|error:|failed|singular|could not|out of memory/i.test(line),
  );
  if (diagnostic) return diagnostic.replace(/^.*?\.mojo:\d+:\d+:\s*/, "");
  return (
    String(text ?? "")
      .split("\n")
      .find((l) => l.trim()) ?? "Unknown error"
  );
}

export default {
  id: "modes",
  panels: [{ title: "Modes", slot: "right", mount }],
  commands: (app) =>
    [
      {
        id: "modes.compute",
        title: "Compute modes",
        group: "Modes",
        enabled: canCompute,
        run: () => {
          app.setLayout({ tabs: { right: "modes" }, collapsed: { right: false } });
          return app.requestModes(count);
        },
      },
      {
        id: "modes.next",
        title: "Show next mode shape",
        group: "Modes",
        enabled: (s) => !s.metaError && modeList(s).length > 0,
        run: () => stepMode(app, 1),
      },
      {
        id: "modes.previous",
        title: "Show previous mode shape",
        group: "Modes",
        enabled: (s) => !s.metaError && modeList(s).length > 0,
        run: () => stepMode(app, -1),
      },
      {
        id: "modes.clear",
        title: "Show run results instead of the mode shape",
        group: "Modes",
        enabled: (s) => s.modes.active != null,
        run: () => app.setActiveMode(null),
      },
      {
        id: "modes.copy",
        title: "Copy the modes table",
        group: "Modes",
        enabled: (s) => modeList(s).length > 0,
        run: () => copyModes(app),
      },
      {
        id: "modes.csv",
        title: "Save the modes table as CSV",
        group: "Modes",
        enabled: (s) => modeList(s).length > 0,
        run: () => saveModes(app),
      },
    ].map((command) => ({
      ...command,
      run: () => {
        void app.runCommand("modes.focus-count");
        return command.run();
      },
    })),
} satisfies Feature;
