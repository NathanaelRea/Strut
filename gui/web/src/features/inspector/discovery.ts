import type { Field, FieldAvailability, Geometry } from "../../contract.js";
import { type createApp, type Pick } from "../../state/app.js";
import { elementIndex, nodeIndex } from "../../state/derived.js";
import * as ui from "../../ui/index.js";

type App = ReturnType<typeof createApp>;
type State = ReturnType<App["getState"]>;

function quantities(g: Geometry, pick: Pick): string[] {
  if (pick.kind === "node")
    return nodeIndex(g).has(pick.tag)
      ? ["nodeDisplacement", "nodeRotation", "nodeVelocity", "nodeAcceleration", "supportReaction"]
      : [];
  const element = g.elements[elementIndex(g).get(pick.tag)];
  if (!element) return [];
  const { type, nodes } = element;
  const common = ["elementForce"];
  if (/truss/i.test(type)) return [...common, "axialForce", "axialDeformation", "materialStressStrain"];
  if (/zeroLength|twoNodeLink/i.test(type)) return [...common, "springForce", "springDeformation"];
  if (/quad/i.test(type)) return [...common, "quadStress", "quadStrain"];
  if (/shell|plate|mitc|wall|mvlem|sfi/i.test(type)) return [...common, "shellStress", "shellStrain"];
  if (nodes.length === 2)
    return [...common, "memberForce", "sectionForce", "sectionDeformation", "fiberStressStrain"];
  return common;
}

export function plotResult(app: App, field: string, tag: number, component: string) {
  const { commands, layout } = app.getState();
  if (!commands.has("plots.add-field")) return;
  app.setLayout({ plots: { ...layout.plots, fieldTarget: { field, tag, component } } });
  void app.runCommand("plots.add-field");
}

function makeRow(app: App, field: string, tag: number) {
  const label = app.fieldLabel(field);
  const status = ui.h("span", { class: "insp-discovery-status" });
  const details = ui.h("div", { class: "insp-discovery-coverage" });
  const select = ui.h("select", { "aria-label": label + " component" });
  const plot = ui.createButton({
    label: "Plot",
    size: "sm",
    title: "Plot " + label.toLowerCase(),
    onClick: () => plotResult(app, field, tag, select.value),
  });
  plot.el.setAttribute("aria-label", "Plot " + label.toLowerCase());
  const plotControls = ui.h("div", { class: "insp-discovery-actions" }, select, plot.el);
  let fix: FieldAvailability["fix"] = null;
  const capture = ui.createButton({
    label: "Configure next run…",
    size: "sm",
    onClick: () => app.requestCapture(fix),
  });
  capture.el.setAttribute("aria-label", "Configure " + label.toLowerCase() + " for next run");
  const el = ui.h(
    "div",
    { class: "insp-discovery-row", dataset: { field } },
    ui.h("div", { class: "insp-discovery-label" }, ui.h("strong", null, label), status),
    details,
    plotControls,
    capture.el,
  );
  let componentsKey = "";
  return {
    el,
    update(
      name: string,
      coverage: string,
      components: string[],
      captureFix: FieldAvailability["fix"],
      writable: boolean,
      reason: string,
    ) {
      if (status.textContent !== name) status.textContent = name;
      if (details.textContent !== coverage) details.textContent = coverage;
      details.hidden = !coverage;
      el.title = reason;
      el.dataset.status = name;
      const key = components.join("\n");
      if (componentsKey !== key) {
        componentsKey = key;
        const previous = select.value;
        select.replaceChildren(...components.map((name) => ui.h("option", { value: name }, name)));
        if (components.includes(previous)) select.value = previous;
      }
      plotControls.hidden = !components.length;
      select.disabled = !writable;
      if (plot.el.disabled === writable) plot.update({ disabled: !writable });
      fix = captureFix;
      capture.el.hidden = !fix;
      if (capture.el.disabled === writable) capture.update({ disabled: !writable });
    },
  };
}

export function createResultDiscovery(app: App) {
  const total = ui.h("span", { class: "insp-discovery-total" });
  const list = ui.h("div", { class: "insp-discovery-list" });
  const el = ui.h(
    "details",
    { class: "insp-discovery", hidden: true },
    ui.h("summary", null, "Results", total),
    list,
  );
  const rows = new Map<string, ReturnType<typeof makeRow>>();
  let identity = "";
  let geometry: Geometry | null = null;

  function update(s: State, g: Geometry | null) {
    geometry = g;
    const p = s.selection.primary;
    el.hidden = !g || !p || s.modes.active != null;
    if (el.hidden || !g || !p) return;

    const key = [p.kind, p.tag, s.script?.path].join("/");
    if (key !== identity) {
      identity = key;
      list.replaceChildren();
      rows.clear();
    }
    const manifest = s.fields.manifest.data;
    const hasFrames = s.run.count > s.run.firstFrame;
    const waiting = hasFrames && !manifest && s.fields.manifest.status !== "error";

    const candidates = quantities(g, p);
    const byQuantity = new Map<string, string[]>();
    const fields = new Map<string, Field>();
    for (const info of manifest?.fields ?? []) fields.set(info.id, info);
    for (const info of fields.values()) {
      if (!candidates.includes(info.quantity)) continue;
      const ids = byQuantity.get(info.quantity) ?? [];
      ids.push(info.id);
      byQuantity.set(info.quantity, ids);
    }
    const ids = candidates.flatMap((id) => byQuantity.get(id) ?? [id]);
    for (const [id, row] of rows) {
      if (ids.includes(id)) continue;
      row.el.remove();
      rows.delete(id);
    }

    let recorded = 0;
    const layouts = [];
    for (const id of ids) {
      let row = rows.get(id);
      if (!row) {
        row = makeRow(app, id, p.tag);
        rows.set(id, row);
        list.append(row.el);
      }
      const info = fields.get(id);
      const layout = info && s.fields.layouts.get(id);
      if (el.open && info && (!layout || layout.status === "idle")) layouts.push(id);
      const entity = layout?.data?.byId.get(p.tag);
      const availability = app.fieldAvailability(id, p.kind === "element" ? p.tag : undefined);
      const freeNode =
        p.kind === "node" && id === "supportReaction" && !g.fixed.some((f) => f.node === p.tag);
      const nodeAbsent = p.kind === "node" && layout?.data && !entity;
      const unsupported = availability.status === "unsupported-type" || freeNode || nodeAbsent;
      const missing = ["not-captured", "over-budget"].includes(availability.status);
      const layoutError = layout?.status === "error";
      const manifestError = s.fields.manifest.status === "error" && !manifest;
      const included = info && !unsupported && !missing && !layoutError && (!layout?.data || entity);
      const history = included && info.option.history && app.fieldCoverage(id);
      const envelope = included && info.option.envelope && app.fieldCoverage(id, true);
      const hasSamples = (history && history.frames > 0) || (envelope && envelope.frames > 0);
      const partial = included && availability.status === "partial";
      const thinned = history && history.interval > 1;
      let state = "Missing";
      if (unsupported) state = "Unsupported";
      else if (layoutError || manifestError) state = "Unavailable";
      else if (partial) state = "Partial";
      else if (hasSamples) state = thinned ? "Recorded · thinned" : "Recorded";
      else if (waiting || (included && !s.run.outcome)) state = "Awaiting samples";

      const reason = freeNode
        ? "Support reaction capture requires a restrained node."
        : nodeAbsent
          ? "This node has no recorder layout for the quantity."
          : layoutError
            ? layout.error || "Could not load the result layout."
            : manifestError
              ? s.fields.manifest.error || "Could not load the result manifest."
              : availability.reason;
      if (hasSamples) recorded++;
      const coverage = [
        history &&
          `History: ${history.frames} of ${history.total} frames${thinned ? ` · every ${history.interval} frames` : ""}`,
        envelope && `Envelope: ${envelope.frames} of ${envelope.total} frames`,
        (["Partial", "Unsupported", "Unavailable"].includes(state) ||
          (state === "Missing" && (hasFrames || availability.status === "over-budget"))) &&
          reason,
      ]
        .filter(Boolean)
        .join(" · ");
      const captureNeeded = state === "Missing" || partial || (included && !info.option.history);
      const fix =
        captureNeeded && !unsupported
          ? (availability.fix ?? {
              quantities: id === "memberForce" ? [id, "memberAxes"] : [info?.quantity ?? id],
              scope: p.kind === "element" ? { elements: [[p.tag, p.tag]] } : {},
            })
          : null;
      row.update(
        state,
        coverage,
        history && history.frames > 0 && entity ? entity.components : [],
        fix,
        !s.metaError,
        reason,
      );
    }
    const text = `${recorded} of ${ids.length} recorded`;
    if (total.textContent !== text) total.textContent = text;
    if (waiting && s.fields.manifest.status === "idle") void app.loadFields();
    for (const id of layouts) void app.loadFieldLayout(id);
  }
  el.addEventListener("toggle", () => {
    if (el.open) update(app.getState(), geometry);
  });
  return { el, update };
}
