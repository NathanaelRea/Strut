import { resultDomainKey } from "../../state/app.js";
import type { Feature } from "../registry.js";
import * as ui from "../../ui/index.js";

import { button, empty, h, option } from "./common.js";
import { cuts } from "./cuts.js";
import { profiles } from "./profiles.js";

function hasStoreys(app, metadata) {
  if (app.levels().length < 2) return false;
  if (metadata.levelSource === "sidecar") return true;
  const { geometry, summary } = app.currentModel();
  if (geometry?.elements.length === 1) return false;
  const counts = Object.entries<number>(summary?.elementTypes ?? {});
  const solid = counts.filter(([type]) => /brick|tetra/i.test(type)).reduce((n, [, count]) => n + count, 0);
  return !solid || geometry.elements.length - solid > 2;
}

function mount(el, app) {
  let tab = "profiles",
    pane,
    pngButton,
    signature = [],
    raf = 0,
    disposed = false;
  const root = h("div", { class: "storeys-workspace" }),
    tools = h("div", { class: "storeys-tools" }),
    host = h("div", { class: "storeys-body" });
  const tabs = ui.createSegmented({
    options: [option("profiles", "Storey response"), option("cuts", "Section cuts")],
    value: tab,
    onChange: change,
  });
  root.append(h("header", {}, tabs.el, tools), host);
  el.append(root);
  function change(value) {
    tab = value;
    tabs.update({ value });
    refresh();
  }
  function refresh() {
    if (!disposed && !raf) raf = requestAnimationFrame(render);
  }
  function clearPane() {
    pane?.destroy();
    pane = null;
    pngButton = null;
    host.replaceChildren();
    tools.replaceChildren();
  }
  function render() {
    raf = 0;
    if (!root.offsetWidth || !root.offsetHeight) return;
    const s = app.getState(),
      meta = s.organization.metadata,
      manifest = s.fields.manifest;
    if (meta.status === "idle" && (s.run.geometry || s.model.modelId)) void app.loadModelMetadata();
    if (manifest.status === "idle" && s.run.id && s.run.count) void app.loadFields();
    const hasForces = manifest.data?.fields.some((f) => f.id === "elementForce" && f.option?.history);
    // Rebuild the pane only when what it is built from changes. Reloads of metadata or the
    // field manifest during a live run keep their outcome, so they must not tear the pane down.
    const metaKey = meta.unsupported
      ? "unsupported"
      : meta.data
        ? meta.data
        : meta.status === "error"
          ? "error:" + meta.error
          : "pending";
    const manifestKey = manifest.data
      ? "data"
      : manifest.unsupported
        ? "unsupported"
        : manifest.status === "error"
          ? "error"
          : "pending";
    const cutsTab = tab === "cuts";
    const key = [
      tab,
      app.resultSuspension(),
      s.run.id,
      s.run.firstFrame,
      !!s.run.count,
      metaKey,
      manifestKey,
      hasForces,
      cutsTab ? s.engineering.cuts : null,
      cutsTab ? null : s.engineering.storeyReference,
      cutsTab ? s.view.activeCutId : null,
      s.view.units,
      s.view.digits,
    ];
    if (key.some((v, i) => v !== signature[i])) {
      signature = key;
      clearPane();
      if (app.resultSuspension()) {
        host.append(
          empty("Storey and cut results suspended", "Return to the analysis run to inspect these results."),
        );
      } else if (tab === "cuts") {
        pane = cuts(app, host, tools, refresh);
      } else if (!s.run.id || !s.run.count)
        host.append(
          empty("No storey results", "Run the model to view level displacements and drift.", true, app),
        );
      else if (meta.unsupported) host.append(empty("Storey results unavailable with this engine", ""));
      else if (meta.status === "error") host.append(empty("Storey data unavailable", String(meta.error)));
      else if (!meta.data || (!manifest.data && !manifest.unsupported && manifest.status !== "error"))
        host.append(empty("Reading model levels and captured fields…", ""));
      else if (!hasStoreys(app, meta.data))
        host.append(empty("No storeys in this model", "Use a plane or a selection in Section cuts."));
      else pane = profiles(app, host, tools, refresh, hasForces);
      if (pane?.method) tools.append(button("Details", () => pane.method()));
      if (pane?.csv) {
        if (!pane.separateExports) tools.append(button("CSV", () => pane.csv(), { icon: "download" }));
        pngButton = button("PNG", () => pane.png());
        tools.append(pngButton);
      }
    }
    pane?.update();
    if (pngButton) {
      const reason = pane.pngUnavailable?.();
      pngButton.disabled = !!reason;
      pngButton.title = reason || "Export chart PNG";
    }
  }
  const ro = new ResizeObserver(refresh);
  ro.observe(root);
  const dispose = [
    app.subscribePlayhead(refresh),
    app.select(resultDomainKey, () => {
      clearPane();
      signature = [];
      refresh();
    }),
    ...[
      (s) => s.modes,
      (s) => s.run.status,
      (s) => s.run.paused,
      (s) => s.run.count,
      (s) => s.model.modelId,
      (s) => s.organization.metadata,
      (s) => s.fields.manifest,
      (s) => s.engineering,
      (s) => s.view.resultMode,
      (s) => s.view.activeCutId,
      (s) => s.view.digits,
      (s) => s.view.units,
    ].map((selector) => app.select(selector, refresh)),
  ];
  function command(id, title, target, action?: string) {
    dispose.push(
      app.registerCommand({
        id: "storeys." + id,
        title,
        group: "Storeys",
        run: () => {
          app.runCommand("focus.storeys");
          change(target ?? tab);
          requestAnimationFrame(() => pane?.[action]?.());
        },
      }),
    );
  }
  command("direction", "Cycle storey response direction", "profiles", "direction");
  command("level", "Select a storey level", "profiles", "level");
  command("export-step", "Export current storey step CSV", "profiles", "stepCSV");
  command("export-envelope", "Export storey envelope CSV", "profiles", "envelopeCSV");
  command("datum", "Set storey overturning moment datum", "profiles", "datum");
  command("profiles", "Show storey response", "profiles");
  command("cuts", "Show section cuts", "cuts");
  for (const [action, title] of [
    ["active", "Choose active section cut"],
    ["component", "Choose cut history components"],
    ["add", "Add section cut"],
    ["list", "List section cuts and resultants"],
    ["rename", "Rename active section cut"],
    ["remove", "Remove active section cut"],
    ["point", "Set cut moment reference point"],
  ])
    command(action, title, "cuts", action);
  for (const [action, title] of [
    ["method", "Show result definitions"],
    ["csv", "Export storeys or cut CSV"],
    ["png", "Export storeys or cut PNG"],
  ])
    command(action, title, null, action);
  return () => {
    disposed = true;
    cancelAnimationFrame(raf);
    ro.disconnect();
    dispose.forEach((f) => f());
    pane?.destroy();
    tabs.destroy();
    root.remove();
  };
}
export default { id: "storeys", panels: [{ title: "Storeys", slot: "bottom", mount }] } satisfies Feature;
