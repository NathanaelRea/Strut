import type { Feature } from "../registry.js";
// Time histories and the captured-field picker share the Plots dock.
import * as ui from "../../ui/index.js";
import { createHistories } from "./histories.js";
import { createFieldPlot } from "./field.js";
import { createCompare } from "./compare.js";
import { createSpectra } from "./spectra.js";
import { baselineStore } from "./baseline.js";
import { plotSelection, plotReactions } from "./series.js";
import { suggestPlots } from "../../state/adaptive.js";

let instance = null;

function mount(root, app) {
  root.classList.add("plots-panel");
  const prefs = () => app.getState().layout.plots ?? {};
  const savePrefs = (patch) => app.setLayout({ plots: { ...prefs(), ...patch } });
  const opts = { prefs: prefs(), savePrefs };
  const histories = createHistories(app, opts);
  const fieldPlot = createFieldPlot(app, (sample) => {
    if (histories.pin(sample)) setView("histories");
  });
  const compare = createCompare(app, opts);
  const spectra = createSpectra(app, opts);
  const VIEWS = ["histories", "field", "compare", "spectra"];
  let view = VIEWS.includes(prefs().view) ? prefs().view : "histories";

  const viewSeg = ui.createSegmented({
    size: "sm",
    label: "Plot view",
    value: view,
    options: [
      { value: "histories", label: "Time histories", icon: "chart" },
      { value: "field", label: "Captured field", icon: "chart" },
      { value: "compare", label: "Compare", icon: "pin" },
      { value: "spectra", label: "Spectra", icon: "chart" },
    ],
    onChange: (v) => setView(v),
  });
  const histTools = ui.h("div", { class: "plots-tools" }, histories.tools.map(ui.nodeOf));
  const fieldTools = ui.h("div", { class: "plots-tools" }, fieldPlot.tools.map(ui.nodeOf));
  const compareTools = ui.h("div", { class: "plots-tools" }, compare.tools.map(ui.nodeOf));
  const spectraTools = ui.h("div", { class: "plots-tools" }, spectra.tools.map(ui.nodeOf));
  const exportMenu = ui.createMenuButton({
    label: "Export",
    icon: "download",
    size: "sm",
    items: [
      { id: "csv", label: "CSV of the plotted data", detail: "recorded samples" },
      { id: "png", label: "PNG image" },
    ],
    onSelect: (it) => {
      const v = current();
      if (it.id === "csv") v.exportCSV();
      else void v.exportPNG();
    },
  });
  // Plots suggested by the analyses that ran (modal, static, transient). Only registered commands.
  const suggestedItems = (s) =>
    suggestPlots(s)
      .filter((x) => {
        const cmd = s.commands.get(x.command);
        return cmd && (!cmd.enabled || cmd.enabled(s));
      })
      .map((x) => ({ id: x.command, label: x.label, detail: x.detail }));
  const suggested = ui.createMenuButton({
    label: "Suggested",
    icon: "chart",
    size: "sm",
    variant: "quiet",
    title: "Plots suited to the analyses in this run",
    items: [],
    onSelect: (it) => {
      if (it.detail === "static" || it.detail === "transient")
        histories.setAxis(it.detail === "static" ? "frame" : "time");
      app.runCommand(it.id);
    },
  });
  suggested.el.classList.add("plots-suggested");
  let suggestedKey: string | null = null;
  const paintSuggested = (s) => {
    const items = suggestedItems(s);
    const key = items.map((x) => x.id + x.label).join("|");
    if (key === suggestedKey) return;
    suggestedKey = key;
    suggested.update({ items });
    suggested.el.hidden = !items.length;
  };
  const offSuggested = app.select(
    (s) =>
      suggestedItems(s)
        .map((x) => x.id + x.label)
        .join("|"),
    (_, s) => paintSuggested(s),
  );
  const toolbar = ui.createToolbar({
    label: "Plots",
    items: [
      viewSeg,
      { type: "separator" },
      histTools,
      fieldTools,
      compareTools,
      spectraTools,
      ui.createButton({
        label: "Storeys ↗",
        size: "sm",
        variant: "quiet",
        title: "Open storey profiles",
        onClick: () => app.runCommand("focus.storeys"),
      }),
      { type: "spacer" },
      suggested,
      exportMenu,
    ],
  });
  const stage = ui.h("div", { class: "plots-stage" }, histories.el, fieldPlot.el, compare.el, spectra.el);
  root.append(toolbar.el, stage);

  const current = () =>
    view === "field" ? fieldPlot : view === "compare" ? compare : view === "spectra" ? spectra : histories;
  function setView(v) {
    view = v;
    viewSeg.update({ value: v });
    histories.el.hidden = histTools.hidden = v !== "histories";
    fieldPlot.el.hidden = fieldTools.hidden = v !== "field";
    compare.el.hidden = compareTools.hidden = v !== "compare";
    spectra.el.hidden = spectraTools.hidden = v !== "spectra";
    compare.setActive(v === "compare");
    spectra.setActive(v === "spectra");
    const ready = fieldPlot.setActive(v === "field");
    if (v === "histories") histories.redraw();
    savePrefs({ view: v });
    return ready;
  }
  setView(view);

  instance = {
    focus: () => viewSeg.el.querySelector("button")?.focus(),
    histories,
    fieldPlot,
    compare,
    spectra,
    setView,
    view: () => view,
    current,
  };
  return () => {
    if (instance?.histories === histories) instance = null;
    offSuggested();
    suggested.destroy();
    histories.destroy();
    fieldPlot.destroy();
    compare.destroy();
    spectra.destroy();
    toolbar.destroy();
    root.replaceChildren();
  };
}

function withPanel(app, fn) {
  app.runCommand("focus.plots");
  if (instance) {
    instance.focus();
    return fn(instance);
  }
  setTimeout(() => {
    if (instance) {
      instance.focus();
      fn(instance);
    }
  }, 0);
}

function commands(app) {
  const hasRun = (s) => !s.metaError && !!s.run.id;
  const hasSeries = (s) => s.plots.series.length > 0 || instance?.histories.hasData();
  return [
    {
      id: "plots.plot-selection",
      title: "Plot selected response",
      group: "Plots",
      enabled: (s) => hasRun(s) && !!s.selection.primary,
      run: () =>
        withPanel(app, async (p) => {
          const pick = app.getState().selection.primary;
          const support =
            app.getState().selection.nodes.size === 1 &&
            pick?.kind === "node" &&
            app.currentModel().geometry?.fixed.some((f) => f.node === pick.tag);
          if (pick?.kind === "element" || support) {
            p.fieldPlot.target({
              field: support ? "supportReaction" : "memberForce",
              tag: pick.tag,
              component: support ? "Fx" : "i:N",
            });
            await p.setView("field");
            p.fieldPlot.addCurrent();
          } else {
            p.setView("histories");
            plotSelection(app);
          }
        }),
    },
    {
      id: "plots.reactions",
      title: "Plot base reactions",
      group: "Plots",
      enabled: (s) => hasRun(s) && !s.run.reactions.unsupported,
      run: () =>
        withPanel(app, (p) => {
          p.setView("histories");
          plotReactions(app);
        }),
    },
    {
      id: "plots.recorder",
      title: "Plot recorder columns…",
      group: "Plots",
      enabled: hasRun,
      run: () =>
        withPanel(app, (p) => {
          const plots = app.getState().layout.plots ?? {};
          const target = plots.recorderTarget;
          if (target) app.setLayout({ plots: { ...plots, recorderTarget: null } });
          p.setView("histories");
          p.histories.openRecorder(target);
        }),
    },
    {
      id: "plots.clear",
      title: "Remove all plotted series",
      group: "Plots",
      enabled: hasSeries,
      run: () => withPanel(app, (p) => p.histories.clear()),
    },
    {
      id: "plots.axis",
      title: "Plots: switch x axis between time and frame",
      group: "Plots",
      run: () => withPanel(app, (p) => p.histories.setAxis(p.histories.axis() === "time" ? "frame" : "time")),
    },
    {
      id: "plots.reset-zoom",
      title: "Plots: reset zoom",
      group: "Plots",
      run: () => withPanel(app, (p) => p.histories.resetZoom()),
    },
    {
      id: "plots.peaks",
      title: "Plots: show or hide peak markers",
      group: "Plots",
      run: () => withPanel(app, (p) => p.histories.togglePeaks()),
    },
    {
      id: "plots.histories",
      title: "Show time histories",
      group: "Plots",
      run: () => withPanel(app, (p) => p.setView("histories")),
    },
    {
      id: "plots.field",
      title: "Plot a captured result or cut history",
      group: "Plots",
      run: () => withPanel(app, (p) => p.setView("field")),
    },
    {
      id: "plots.add-field",
      title: "Add a captured component to time histories",
      group: "Plots",
      enabled: (s) => !s.metaError && !!s.layout.plots?.fieldTarget && !!s.run.id,
      run: () =>
        withPanel(app, async (p) => {
          p.fieldPlot.target(app.getState().layout.plots?.fieldTarget);
          await p.setView("field");
          p.fieldPlot.addCurrent();
        }),
    },
    {
      id: "plots.export-csv",
      title: "Export plot data as CSV",
      group: "Plots",
      run: () => withPanel(app, (p) => p.current().exportCSV()),
    },
    {
      id: "plots.export-png",
      title: "Export plot as PNG",
      group: "Plots",
      run: () => withPanel(app, (p) => void p.current().exportPNG()),
    },
    {
      id: "plots.compare",
      title: "Compare runs against a pinned baseline",
      group: "Plots",
      run: () => withPanel(app, (p) => p.setView("compare")),
    },
    {
      id: "plots.pin-baseline",
      title: "Pin the displayed run as the comparison baseline",
      group: "Plots",
      enabled: (s) => hasRun(s) && !!s.run.geometry,
      run: () =>
        withPanel(app, (p) => {
          p.setView("compare");
          return p.compare.pin();
        }),
    },
    {
      id: "plots.clear-baseline",
      title: "Clear the comparison baseline",
      group: "Plots",
      enabled: () => !!baselineStore(app).get(),
      run: () => baselineStore(app).clear(),
    },
    ...(["viewports", "histories", "envelope", "script"] as const).map((tab) => ({
      id: `plots.compare.${tab}`,
      title: `Compare: ${{ viewports: "synchronized viewports", histories: "overlaid time histories", envelope: "envelope changes", script: "script diff" }[tab]}`,
      group: "Plots",
      enabled: () => !!baselineStore(app).get(),
      run: () =>
        withPanel(app, (p) => {
          p.setView("compare");
          p.compare.setTab(tab);
        }),
    })),
    {
      id: "plots.spectra",
      title: "Fourier spectrum of a plotted history",
      group: "Plots",
      run: () =>
        withPanel(app, (p) => {
          p.setView("spectra");
          p.spectra.setMode("fourier");
        }),
    },
    {
      id: "plots.response-spectrum",
      title: "Response spectrum of a plotted history",
      group: "Plots",
      run: () =>
        withPanel(app, (p) => {
          p.setView("spectra");
          p.spectra.setMode("response");
        }),
    },
  ];
}

export default {
  id: "plots",
  panels: [{ title: "Plots", slot: "bottom", mount }],
  commands,
} satisfies Feature;
