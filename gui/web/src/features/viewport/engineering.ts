import type { Element } from "../../contract.js";
import { createLegend } from "./readouts.js";
import * as ui from "../../ui/index.js";
import { displayGeometry } from "../../state/app.js";
import { classifyPlane, planeOutline, unit } from "../../state/resultants.js";
import {
  AVERAGING,
  AVERAGING_NOTE,
  averagedValue,
  averageRows,
  ENVELOPE_NOTE,
  planAveraging,
  SHELL_COMPONENTS,
  type ShellAveraging,
} from "./shell-average.js";

/** Shell contour settings live in view.shellContour; defaults keep the recorded point-1 N11. */
const shellSettings = (v): { component: string; averaging: ShellAveraging } => ({
  component: v.shellContour?.component ?? "N11",
  averaging: v.shellContour?.averaging ?? "point",
});

/** Model bounds, padded by 5% so a plane through the outer face still shows. */
function bounds(g) {
  if (!g?.coords?.length) return null;
  const min = [Infinity, Infinity, Infinity],
    max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < g.coords.length; i += 3)
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], g.coords[i + k]);
      max[k] = Math.max(max[k], g.coords[i + k]);
    }
  const pad = 0.05 * Math.max(1e-9, Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]));
  return { min: min.map((v) => v - pad), max: max.map((v) => v + pad) };
}

const components = {
  N: "Axial N",
  Vy: "Shear Vy",
  Vz: "Shear Vz",
  T: "Torsion T",
  My: "Moment My",
  Mz: "Moment Mz",
};
const colors = {
  result: "Displacement",
  axial: "Axial · i-end",
  moment: "|Mz| · i-end",
  shell: "Shell resultant",
  group: "Group",
  type: "Element type",
  section: "Section",
  material: "Material",
};
const scalarFields = {
  axial: ["memberForce", "i:N"],
  moment: ["memberForce", "i:Mz"],
  shell: ["shellStress", "1:N11"],
};
const options = (obj: Record<string, string>) =>
  Object.entries(obj).map(([value, label]) => ({ value, label }));
export function mountEngineering(root, stage, app, renderer) {
  const off = [],
    controls = [];
  const command = (id, title, run) => off.push(app.registerCommand({ id, title, group: "Viewport", run }));
  const set = (v) => app.setView(v);
  const diagram = ui.createSelect({
    label: "Member diagram",
    size: "sm",
    options: options({ off: "Diagrams off", ...components }),
    onChange: (c) => set({ diagram: { visible: c !== "off", ...(c !== "off" && { component: c }) } }),
  });
  const color = ui.createSelect({
    label: "Colour by",
    size: "sm",
    options: options(colors),
    onChange: chooseColor,
  });
  function chooseColor(c) {
    const spec = scalarFields[c];
    const component = c === "shell" ? "1:" + shellSettings(app.getState().view).component : spec?.[1];
    set({
      colorMode: spec ? "result" : c,
      viewportScalar: spec ? c : null,
      ...(spec && { elementScalar: { field: spec[0], component } }),
    });
  }
  const shellComponent = ui.createSelect({
    label: "Shell resultant component",
    size: "sm",
    options: SHELL_COMPONENTS.map((value) => ({ value, label: value })),
    onChange: (component) => {
      const v = app.getState().view;
      set({
        shellContour: { ...shellSettings(v), component },
        elementScalar: { field: "shellStress", component: "1:" + component },
      });
    },
  });
  const shellAveraging = ui.createSelect({
    label: "Shell averaging",
    size: "sm",
    options: options(AVERAGING),
    onChange: (averaging) => set({ shellContour: { ...shellSettings(app.getState().view), averaging } }),
  });
  for (const [mode, label] of Object.entries(AVERAGING))
    command("viewport.contour.shell." + mode, "Shell contour · " + label, () => {
      set({ shellContour: { ...shellSettings(app.getState().view), averaging: mode } });
      chooseColor("shell");
    });
  for (const c of Object.keys(scalarFields))
    command("viewport.contour." + c, "Colour by " + colors[c], () => chooseColor(c));
  const scale = ui.createSelect({
    label: "Diagram scale",
    size: "sm",
    options: options({ auto: "Auto scale", custom: "User scale" }),
    onChange: (mode) => set({ diagram: { scale: { mode } } }),
  });
  const number = ui.createNumberField({
    label: "Diagram scale factor",
    size: "sm",
    width: 76,
    min: 0,
    step: 0,
    onChange: (value) => set({ diagram: { scale: { mode: "custom", value } } }),
  });
  const reactions = ui.createToggleButton({
    icon: "support",
    title: "Support reaction arrows",
    onChange: (visible) => set({ reactions: { visible } }),
  });
  command("viewport.diagram.scale.auto", "Use automatic member diagram scale", () =>
    set({ diagram: { visible: true, scale: { mode: "auto" } } }),
  );
  command("viewport.diagram.scale.custom", "Enter a member diagram scale", () => {
    set({ diagram: { visible: true, scale: { mode: "custom" } } });
    number.input.focus();
    number.input.select();
  });
  const allLabels = ui.createToggleButton({
    title: "All reaction labels",
    label: "All labels",
    onChange: (allLabels) => set({ reactions: { allLabels } }),
  });
  command("viewport.reactions.allLabels", "Toggle all support reaction labels", () =>
    set({ reactions: { visible: true, allLabels: !app.getState().view.reactions.allLabels } }),
  );
  controls.push(color, shellComponent, shellAveraging, diagram, scale, number, reactions, allLabels);
  const strip = ui.h(
    "div",
    { class: "vp-results-toolbar", role: "toolbar", "aria-label": "Engineering results" },
    ...controls.map((c) => c.el),
  );
  root.insertBefore(strip, stage);
  // Before a run, model colours are available in Display. Show result controls once
  // results exist, or while one is switched on (from a command) so it can be turned off.
  function showControls() {
    const s = app.getState(),
      v = s.view,
      results = !!s.run.id;
    strip.hidden = !results && !v.diagram.visible && !v.reactions.visible && !v.viewportScalar;
    diagram.el.hidden = !results && !v.diagram.visible;
    scale.el.hidden = !v.diagram.visible;
    number.el.hidden = !v.diagram.visible || v.diagram.scale.mode !== "custom";
    reactions.el.hidden = !results && !v.reactions.visible;
    shellComponent.el.hidden = shellAveraging.el.hidden = !(
      v.colorMode === "result" && v.viewportScalar === "shell"
    );
    allLabels.el.hidden = !v.reactions.visible;
  }
  const legend = ui.h("div", { class: "vp-eng-legend" }),
    note = ui.h("div"),
    peakButton = ui.h("button", { type: "button", class: "vp-eng-peak", hidden: true });
  const categories = ui.h("div", { class: "vp-categories" }),
    capture = ui.h("button", { type: "button", class: "vp-eng-peak", hidden: true }, "Configure capture…");
  capture.onclick = () => app.runCommand("app.capture");
  const signs = ui.h(
    "div",
    { class: "vp-diagram-signs", hidden: true },
    ui.h("span", {}, "Positive"),
    ui.h("span", {}, "Negative"),
  );
  legend.append(note, signs, peakButton, capture, categories);
  stage.append(legend);
  let totalCache,
    cutCaption = "";
  let request = "",
    epoch = 0,
    loading = false,
    disposed = false,
    stats = null,
    field = null,
    lastCategoryKeys = [],
    lastNote = "",
    ready = null, // { base, at }: see sync()
    shownAt = null,
    holdKeys = [],
    lastWidthKey = "";
  peakButton.onclick = () => {
    const p = stats?.peak;
    if (!p) return;
    app.setSelection({ kind: "element", tag: p.record.tag });
    app.seekFrame(p.frame ?? app.getPlayhead().frame);
  };
  function report(draw) {
    if (stats?.peak === draw?.peak && stats?.scale === draw?.scale && stats?.methods === draw?.methods)
      return;
    stats = draw;
    paint();
  }
  function paint() {
    const s = app.getState(),
      v = s.view,
      unit = v.units;
    if (app.screenField().source === "mode") {
      legend.hidden = true;
      contourLegend.update(null);
      return;
    }
    signs.hidden = !v.diagram.visible || !field?.diagram || !stats;
    const messages = cutCaption ? [cutCaption] : [];
    let missing = false;
    const unavailable = (id) => {
      if (!s.run.id || !s.run.count) {
        missing = true;
        return "Run with capture to view results";
      }
      if (loading) return "Loading recorded results…";
      const info = s.fields.manifest.data?.fields.find((f) => f.id === id);
      if (!info) {
        const catalog = s.capture.plan.data?.quantities.find((q) => q.id === id);
        if (catalog && !catalog.available) return "Not available with this engine";
        missing = true;
        return "Not captured";
      }
      if (v.resultMode === "envelope" && !info.option.envelope) {
        missing = true;
        return "Envelope not captured";
      }
      if (v.resultMode === "step" && !info.option.history) {
        missing = true;
        return "History not captured";
      }
      return v.resultMode === "envelope" ? "No recorded envelope" : "No recorded sample at this frame";
    };
    if (v.diagram.visible) {
      const c = v.diagram.component,
        u = ui.formatUnit(/^[MT]/.test(c) ? "moment" : "force", unit);
      messages.push(
        [components[c], u, v.resultMode === "envelope" ? "Envelope" : "Step"].filter(Boolean).join(" · "),
      );
      if (field?.diagram && stats) {
        messages.push(`Scale ×${ui.formatNumber(stats.scale, { digits: v.digits })} · ${stats.methods}`);
        const coverage = field.diagramField.coverage;
        if (v.resultMode === "envelope" && coverage && coverage.frames < coverage.total)
          messages.push(`From ${ui.formatInt(coverage.frames)} of ${ui.formatInt(coverage.total)} frames`);
        messages.push(
          `Positive face · −i, +j · positive toward ${c === "Mz" ? "−y" : c === "My" || c === "Vz" ? "+z" : "+y"} local`,
        );
      } else {
        messages.push(field?.diagram ? "Recorded axes or component unavailable" : unavailable("memberForce"));
        if (field?.diagram && !s.fields.manifest.data?.fields.some((f) => f.id === "memberAxes.2"))
          missing = true;
      }
    }
    if (v.reactions.visible)
      messages.push(
        field?.reactions
          ? "Support reactions · global axes" + (v.resultMode === "envelope" ? " · min / max" : "")
          : "Support reactions · " + unavailable("supportReaction"),
      );
    if (v.reactions.visible && field?.reactions && s.run.reactions.data) {
      const totals = s.run.reactions.data,
        at = (shownAt ?? app.getPlayhead().frame) - s.run.firstFrame;
      const names = ["fx", "fy", "fz"]
        .slice(0, displayGeometry(s)?.ndm ?? 3)
        .filter((n) => totals[n]?.length);
      if (totalCache?.data !== totals) {
        const bounds = {};
        for (const n of names) {
          let min = Infinity,
            max = -Infinity;
          for (const value of totals[n]) {
            min = Math.min(min, value);
            max = Math.max(max, value);
          }
          bounds[n] = [min, max];
        }
        totalCache = { data: totals, bounds };
      }
      const fmt = (n) => ui.formatNumber(n, { digits: v.digits });
      const shown = names.map(
        (n) =>
          n.toUpperCase() +
          " " +
          (v.resultMode === "envelope" ? totalCache.bounds[n].map(fmt).join("…") : fmt(totals[n][at])),
      );
      if (shown.length) messages.push("Total · " + shown.join(" / ") + (unit.force ? " " + unit.force : ""));
    }
    if (v.viewportScalar && v.colorMode === "result") {
      messages.push(contourName(v));
      if (v.viewportScalar === "shell") {
        const { averaging } = shellSettings(v);
        messages.push(AVERAGING_NOTE[averaging]);
        if (averaging !== "point" && v.resultMode === "envelope") messages.push(ENVELOPE_NOTE);
      }
      if (!field?.scalar) messages.push(unavailable(v.elementScalar.field));
    }
    if (field?.scalar && scalarSummary && v.legend) {
      const m = v.viewportScalar,
        unitText = ui.formatUnit(
          m === "moment"
            ? "moment"
            : m === "shell"
              ? // Shell moments are per unit length: force·length/length.
                shellSettings(v).component.startsWith("M")
                ? "force"
                : "forcePerLength"
              : "force",
          unit,
        );
      const when = (side) =>
        app.frameAddress(scalarSummary[side + "Frame"] ?? app.getPlayhead().frame)?.frame;
      contourLegend.update({
        ...scalarSummary,
        name: contourName(v),
        unit: unitText,
        digits: v.digits,
        entity: "element",
        minWhen: "frame " + when("min"),
        maxWhen: "frame " + when("max"),
        ramp: renderer.palette()[m === "moment" ? "sequential" : "diverging"],
      });
    } else contourLegend.update(null);
    if (renderer.kind !== "webgl2" && (messages.length || v.colorMode !== "result"))
      messages.push("Engineering overlays require WebGL2");
    if (lastNote !== messages.join("\n")) note.textContent = lastNote = messages.join("\n");
    const p = stats?.peak;
    peakButton.hidden = !p || !v.diagram.visible;
    if (!peakButton.hidden) {
      const label = app.frameAddress(p.frame ?? app.getPlayhead().frame);
      const text = `Peak${stats.incomplete ? " (resolved members)" : ""} ${ui.formatNumber(p.value, { digits: v.digits })} · E${p.record.tag} · x = ${ui.formatNumber(p.station, { digits: v.digits })} ${unit.length} · ${label?.label ?? ""}`;
      if (peakButton.textContent !== text) peakButton.textContent = text;
    }
    capture.hidden = !missing || !s.commands.has("app.capture");
    legend.hidden = !v.legend || (!messages.length && v.colorMode === "result");
    // Totals and the peak change every frame. Let the text only widen until what is shown or the
    // viewport size changes, so the box (and the corner choice and label layout) does not shimmer.
    const widthKey = [
      s.run.id,
      s.run.firstFrame,
      v.colorMode,
      v.viewportScalar,
      v.resultMode,
      v.diagram.visible && v.diagram.component,
      v.reactions.visible,
      v.digits,
      stage.clientWidth,
      stage.clientHeight,
    ].join("|");
    if (widthKey !== lastWidthKey) {
      lastWidthKey = widthKey;
      note.style.minWidth = peakButton.style.minWidth = "";
    }
    if (!legend.hidden)
      for (const el of [note, peakButton]) {
        const w = el.offsetWidth;
        if (w > (parseFloat(el.style.minWidth) || 0)) el.style.minWidth = w + "px";
      }
  }
  const openCategoryGroups = new Set();
  function updateCategories() {
    const s = app.getState(),
      v = s.view,
      g = displayGeometry(s),
      desc = app.colorLegend();
    const keys = [desc, g, v.hiddenTypes, v.hiddenElements, v.isolatedElements];
    if (keys.every((k, i) => lastCategoryKeys[i] === k)) return;
    lastCategoryKeys = keys;
    categories.replaceChildren();
    if (app.screenField().source === "mode" || v.colorMode === "result" || !g) {
      renderer.setOptions({ categories: null });
      return;
    }
    if (v.colorMode === "group" && s.organization.metadata.status === "idle") void app.loadModelMetadata();
    const rows = new Map<
      string,
      { id: string; label: string; tags: number[]; visible: number; color?: string; parent?: string }
    >(desc.entries.map((entry) => [entry.id, { ...entry, tags: [], visible: 0 }]));
    if (!rows.has("Unassigned"))
      rows.set("Unassigned", { id: "Unassigned", label: "Unassigned", tags: [], visible: 0 });
    rows.get("Unassigned").color = "#858991";
    const grouped = v.colorMode === "group";
    const elements = new Map<number, Element>(g.elements.map((element) => [element.id, element]));
    const visible = (tag) =>
      elements.has(tag) &&
      !v.hiddenTypes[elements.get(tag).type] &&
      !v.hiddenElements.has(tag) &&
      (!v.isolatedElements.size || v.isolatedElements.has(tag));
    const map = new Map(desc.byElement);
    if (grouped) {
      for (const group of app.groups()) {
        const row = rows.get(group.id);
        row.tags = app.groupMembership(group).elements;
        row.parent = group.parent;
        for (const tag of row.tags) if (visible(tag)) row.visible++;
      }
    }
    for (const e of g.elements) {
      if (grouped && map.has(e.id)) continue;
      const m = v.colorMode,
        props = s.model.elements.get(e.id)?.data?.props;
      const id = grouped
        ? null
        : m === "type"
          ? e.type
          : (e[m] ??
            e.props?.[m] ??
            props?.[m] ??
            props?.[m + "Tag"] ??
            props?.[m === "section" ? "sections" : "materials"]);
      const row = rows.get(String(id ?? "Unassigned")) ?? rows.get("Unassigned");
      row.tags.push(e.id);
      map.set(e.id, row.color);
      if (visible(e.id)) row.visible++;
    }
    renderer.setOptions({ categories: map });
    const children = new Map();
    for (const row of rows.values())
      if (row.parent) {
        if (!children.has(row.parent)) children.set(row.parent, []);
        children.get(row.parent).push(row);
      }
    const openGroups = openCategoryGroups;
    function addRow(row, host) {
      if (!row.tags.length && !children.has(row.id)) return;
      const isGroup = grouped && row.id !== "Unassigned";
      const label = row.parent ? (rows.get(row.parent)?.label ?? row.parent) + " · " + row.label : row.label;
      const on = isGroup ? !s.organization.hidden.has(row.id) : !!row.visible;
      const count =
        row.visible === row.tags.length ? String(row.visible) : row.visible + " / " + row.tags.length;
      const swatch = ui.h("i");
      const button = ui.h(
        "button",
        {
          type: "button",
          "aria-pressed": String(on),
          title: "Toggle " + label,
          dataset: { category: row.id, count: row.tags.length },
        },
        swatch,
        label + " · " + count,
      );
      swatch.style.backgroundColor = row.color;
      if (isGroup) {
        button.onpointerenter = () => app.setHover({ kind: "group", tag: row.id });
        button.onpointerleave = () => app.setHover(null);
      }
      button.onclick = (event) => {
        event.preventDefault();
        if (isGroup) return app.setGroupVisible(row.id, !on);
        if (v.colorMode === "type") return app.toggleType(row.id);
        const hidden = new Set(app.getState().view.hiddenElements);
        for (const tag of row.tags)
          if (on) hidden.add(tag);
          else hidden.delete(tag);
        set({ hiddenElements: hidden });
      };
      if (children.has(row.id)) {
        const section = ui.h("details", { open: openGroups.has(row.id) }, ui.h("summary", {}, button));
        section.ontoggle = () => (section.open ? openGroups.add(row.id) : openGroups.delete(row.id));
        host.append(section);
        for (const child of children.get(row.id)) addRow(child, section);
      } else host.append(button);
    }
    for (const row of rows.values()) if (!row.parent || !rows.has(row.parent)) addRow(row, categories);
    if (grouped)
      categories.append(
        ui.h("small", {}, "Counts include overlaps. The last matching group sets the colour."),
      );
  }
  let cutKeys = [];
  function updateCut() {
    const s = app.getState(),
      g = displayGeometry(s);
    const cut =
      app.screenField().source !== "mode" &&
      s.engineering.cuts.find(
        (c) => c.id === s.view.activeCutId && c.path === (s.run.path ?? s.script?.path),
      );
    const keys = [cut, g, s.organization.metadata.data, app.groups()];
    if (keys.every((v, i) => v === cutKeys[i])) return;
    cutKeys = keys;
    if (!cut || !g) {
      cutCaption = "";
      renderer.setOptions({ cut: null });
      return;
    }
    const d = cut.definition;
    if (d.plane) {
      const scope = d.group ? app.groupMembership(d.group)?.elementSet : null;
      const c = classifyPlane(g, d.plane, scope, d.tolerance ?? 1e-6);
      const box = bounds(g);
      cutCaption =
        cut.name +
        " · positive side of n (" +
        d.plane.normal.map((v) => ui.formatNumber(v, { digits: 3 })).join(", ") +
        ")" +
        (c.crossings.length ? " · " + c.crossings.filter((x) => x.member).length + " members crossed" : "") +
        (c.crossings.some((x) => x.recovered) ? " · mean stress estimate" : "") +
        (c.unsupported.length ? " · " + c.unsupported.length + " shell/solid interiors (rejected)" : "");
      renderer.setOptions({
        cut: {
          axis: -1,
          elements: [...c.ends, ...c.crossings.map((x) => x.element)],
          nodes: c.nodes,
          name: cut.name,
          outline: box ? planeOutline(box.min, box.max, d.plane) : [],
          normal: unit(d.plane.normal),
          crossings: c.crossings.filter((x) => x.member || x.recovered).map((x) => x.point),
          rejected: c.unsupported.map((x) => x.point),
        },
      });
      return;
    }
    const axis = Number(d.axis ?? s.organization.metadata.data?.verticalAxis ?? 2);
    const coord = app.levels().find((l) => l.id === d.level)?.z ?? d.coordinate;
    const group = d.group ? app.groupMembership(d.group)?.elementSet : null;
    let elements = d.elements;
    if (!elements && Number.isFinite(coord)) {
      const z = new Map(Array.from(g.nodeIds, (tag, i) => [tag, g.coords[3 * i + axis]])),
        tolerance = d.tolerance ?? 1e-6;
      elements = g.elements
        .filter(
          (e) =>
            (!group || group.has(e.id)) &&
            e.nodes.some((n) => Math.abs(z.get(n) - coord) <= tolerance) &&
            e.nodes.some((n) => z.get(n) > coord + tolerance),
        )
        .map((e) => e.id);
    }
    cutCaption =
      cut.name + " · " + (d.elements ? "selected end forces" : "positive " + ["X", "Y", "Z"][axis] + " side");
    renderer.setOptions({
      cut: { axis, coord, elements: elements ?? [], nodes: d.nodes ?? [], name: cut.name },
    });
  }
  let planKeys = [],
    plan = null;
  /** The averaging plan for the shell contour, or null for unaveraged point values. */
  function averagingPlan() {
    const s = app.getState(),
      { component, averaging } = shellSettings(s.view),
      g = displayGeometry(s),
      layout = s.fields.layouts.get("shellStress")?.data;
    const keys = [g, layout, component, averaging];
    if (keys.some((k, i) => k !== planKeys[i])) {
      planKeys = keys;
      plan = averaging !== "point" && g && layout ? planAveraging(g, layout, component, averaging) : null;
    }
    return plan;
  }
  let scalarSummary = null;
  const contourLegend = createLegend((tag, side) => {
    app.setSelection({ kind: "element", tag });
    if (scalarSummary?.[side + "Frame"] != null) app.seekFrame(scalarSummary[side + "Frame"]);
  });
  contourLegend.update(null);
  stage.append(contourLegend.el);
  // Per-frame results (member forces, reactions, element scalars) load after the playhead moves.
  // Until the new frame's rows arrive, the overlay keeps the last complete frame rather than
  // dropping to nothing and back. `ready` is the finished frame nearest the playhead, so a live run
  // or playback that outpaces the loads still advances to it. `shownAt` is the frame on screen;
  // while it differs from the playhead the legend is marked held and its tooltip names the frame.
  function sync() {
    if (disposed) return;
    const s = app.getState(),
      v = s.view,
      head = app.getPlayhead(),
      at = head.buffering && head.shownFrame >= s.run.firstFrame ? head.shownFrame : head.frame;
    if (app.screenField().source === "mode") {
      if (field || request !== "mode") {
        epoch++;
        request = "mode";
        loading = false;
        field = stats = scalarSummary = null;
        shownAt = null;
        holdKeys = [];
        renderer.setOptions({ engineering: null, categories: null, cut: null });
      }
      paint();
      return;
    }
    const scalar = v.colorMode === "result" && v.viewportScalar;
    const step = v.resultMode === "step";
    const base = [
      s.run.id,
      s.fields.manifest.status,
      s.run.outcome,
      s.run.firstFrame,
      Math.min(1, s.run.count),
      step ? "step" : "env",
      v.diagram.visible,
      v.reactions.visible,
      scalar,
      v.elementScalar.field,
      scalar && v.legendRange.mode,
    ].join("|");
    const scalarLayer = (k, kind, stepMode) => {
      if (!kind) return { scalar: null, scalarKind: kind, rows: null, runEnvelope: null };
      const raw = app.elementScalar(k),
        rows = stepMode
          ? app.fieldCache.get(v.elementScalar.field, k)
          : s.fields.envelopes.get(v.elementScalar.field)?.data,
        runEnvelope = s.fields.envelopes.get(v.elementScalar.field)?.data;
      const plan = kind === "shell" ? averagingPlan() : null;
      if (!plan || !raw) return { scalar: raw, scalarKind: kind, rows, runEnvelope };
      const averagedRows = averageRows(plan, rows);
      return {
        scalar: {
          ...raw,
          layout: plan.layout,
          component: plan.component,
          smooth: plan.smooth,
          averaging: plan.averaging,
          value: (tag) => averagedValue(plan, averagedRows, tag),
        },
        scalarKind: kind,
        rows: averagedRows,
        runEnvelope: averageRows(plan, runEnvelope),
      };
    };
    const build = (k) => {
      const diagramField = v.diagram.visible ? app.memberDiagramField(v.diagram.component, k) : null;
      const detail = diagramField && s.selection.primary?.kind === "element" ? app.memberDetail(k) : null;
      return {
        selectedExtreme: selectedInteriorExtreme(detail, v.diagram.component),
        diagramField,
        diagram: diagramField?.ends,
        reactions: v.reactions.visible ? app.supportReactions(k) : null,
        ...scalarLayer(k, scalar, step),
        range: v.legendRange,
        settings: v.diagram,
        allReactionLabels: !!v.reactions.allLabels,
        momentUnit: ui.formatUnit("moment", v.units),
        units: v.units,
        firstFrame: s.run.firstFrame,
        playing:
          s.playback.mode === "playing" || (s.playback.mode === "follow-live" && s.run.status === "running"),
      };
    };
    const complete = (n) =>
      (!v.diagram.visible || n.diagramField) &&
      (!v.reactions.visible || n.reactions) &&
      (!scalar || n.scalar);
    // Retry a row once the recorder metadata catches up to the playhead.
    const coverage = s.fields.manifest.data?.fields
      .filter(
        (f) =>
          (v.diagram.visible && f.id === "memberForce") ||
          (v.reactions.visible && f.id === "supportReaction") ||
          (scalar && f.id === v.elementScalar.field),
      )
      .map((f) => f.count * f.option.interval > at - s.run.firstFrame)
      .join(",");
    const key = base + "|" + (step ? at : "env") + "|" + coverage;
    if (request !== key && !(loading && request.startsWith(base + "|"))) {
      request = key;
      const seq = ++epoch;
      loading = !!(s.run.id && s.run.count && (v.diagram.visible || v.reactions.visible || scalar));
      if (loading)
        void (async () => {
          await app.loadFields();
          if (seq !== epoch || disposed) return;
          const has = (id) =>
            app
              .getState()
              .fields.manifest.data?.fields.some(
                (f) => f.id === id && f.option[v.resultMode === "envelope" ? "envelope" : "history"],
              );
          await Promise.all([
            v.diagram.visible && has("memberForce") && app.prepareMemberForces(at),
            v.reactions.visible && has("supportReaction") && app.prepareField("supportReaction", at),
            v.reactions.visible && s.run.reactions.status === "idle" && app.loadReactions(),
            scalar && has(v.elementScalar.field) && app.prepareField(v.elementScalar.field, at),
            scalar &&
              v.legendRange.mode === "run" &&
              app.getState().fields.manifest.data?.fields.find((f) => f.id === v.elementScalar.field)?.option
                .envelope &&
              app.loadFieldEnvelope(v.elementScalar.field),
          ]);
          // A superseded load still counts: its frame may be the nearest one with results. Keep the
          // complete frame nearest the playhead, so out-of-order arrivals never step backwards.
          const head = app.getPlayhead().frame;
          if (
            step &&
            (ready?.base !== base || Math.abs(at - head) <= Math.abs(ready.at - head)) &&
            complete(build(at))
          )
            ready = { base, at };
          if (seq !== epoch && !disposed) sync();
        })()
          .catch(() => {})
          .finally(() => {
            if (seq === epoch && !disposed) {
              loading = false;
              sync();
            }
          });
    }
    let next = build(at),
      nextAt = step ? at : null;
    // Hold only for the same overlays and settings; any change of what is shown applies at once.
    const keys = [
      base,
      v.diagram.component,
      v.diagram,
      v.elementScalar,
      v.shellContour,
      v.units,
      v.reactions.allLabels,
    ];
    const sameView = keys.length === holdKeys.length && keys.every((k, i) => k === holdKeys[i]);
    const waiting = loading || next.playing;
    if (step && !complete(next) && waiting) {
      const canHold = sameView && field && shownAt != null && complete(field);
      // Not loaded yet, or (while playing or following) not sampled at this frame. Move to the
      // finished frame nearest the playhead if it is nearer than the one shown, else keep it.
      const k = ready?.base === base ? ready.at : null;
      const nearer = k != null && (!canHold || Math.abs(k - at) < Math.abs(shownAt - at));
      const fallback = nearer ? build(k) : null;
      if (fallback && complete(fallback)) ((next = fallback), (nextAt = k));
      else if (canHold) ((next = { ...field, playing: next.playing }), (nextAt = shownAt));
    }
    holdKeys = keys;
    shownAt = nextAt;
    const held = step && shownAt !== at;
    legend.classList.toggle("is-held", held);
    legend.title = held
      ? `Results from frame ${app.frameAddress(shownAt)?.frame ?? ""} while the next frame loads`
      : "";
    if (!field || Object.keys(next).some((k) => next[k] !== field[k])) {
      if (next.diagram !== field?.diagram) stats = null;
      if (next.scalar !== field?.scalar) scalarSummary = null;
      field = next;
      renderer.setOptions({ engineering: field });
    }
    paint();
  }
  off.push(
    app.select(
      (s) => s.view,
      (v) => {
        color.update({ value: v.colorMode === "result" ? (v.viewportScalar ?? "result") : v.colorMode });
        diagram.update({ value: v.diagram.visible ? v.diagram.component : "off" });
        scale.update({ value: v.diagram.scale.mode });
        number.update({ value: v.diagram.scale.value });
        reactions.update({ pressed: v.reactions.visible });
        shellComponent.update({ value: shellSettings(v).component });
        shellAveraging.update({ value: shellSettings(v).averaging });
        allLabels.update({ pressed: !!v.reactions.allLabels });
        showControls();
        updateCategories();
        updateCut();
        sync();
      },
    ),
    app.select(
      (s) => s.engineering.cuts,
      () => {
        updateCut();
        paint();
      },
    ),
    app.select(
      (s) => s.organization,
      () => {
        updateCategories();
        updateCut();
        paint();
      },
    ),
    app.select((s) => s.model.elements, updateCategories),
    app.select(displayGeometry, () => {
      updateCategories();
      updateCut();
    }),
    app.select(
      (s) => s.selection.hover,
      (h) =>
        renderer.setOptions({
          groupHover: h?.kind === "group" ? app.groupMembership(h.tag)?.elements : null,
        }),
    ),
    app.select(
      (s) => s.fields.manifest.data,
      (_, s) => {
        if (s.view.diagram.visible || s.view.reactions.visible || s.view.viewportScalar) sync();
      },
    ),
    app.select((s) => s.fields.envelopes, sync),
    app.select((s) => s.run.reactions, paint),
    app.select((s) => !!s.run.id, showControls),
    app.select(
      (s) => [s.modes.active, s.modes.shapes.get(s.modes.active)?.status].join("|"),
      () => {
        lastCategoryKeys = [];
        updateCategories();
        updateCut();
        sync();
      },
    ),
    app.select((s) => s.selection.primary, sync),
    app.select((s) => s.engineering.interiors, sync),
    app.subscribeFieldCache(() => {
      if (!disposed && !loading) sync();
    }),
    app.select((s) => s.run.status, sync),
    app.select((s) => s.playback.mode, sync),
    app.subscribePlayhead(sync),
  );
  return {
    report,
    /** The value the contour shows for an element, when it is not the recorded component. */
    hoverScalar(tag) {
      const scalar = field?.scalar;
      if (!scalar?.averaging) return null;
      const value = scalar.value(tag);
      return value == null ? null : { label: contourName(app.getState().view), value };
    },
    paintExport(ctx, dpr, theme) {
      const pos = stage.getBoundingClientRect();
      if (!contourLegend.el.hidden) {
        const r = contourLegend.el.getBoundingClientRect();
        contourLegend.paint(ctx, r.left - pos.left, r.top - pos.top, dpr, theme);
      }
      if (legend.hidden) return;
      const box = legend.getBoundingClientRect(),
        style = getComputedStyle(legend);
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.translate(-pos.left, -pos.top);
      ctx.beginPath();
      ctx.rect(box.left, box.top, box.width, box.height);
      ctx.clip();
      ctx.fillStyle = style.backgroundColor;
      ctx.fillRect(box.left, box.top, box.width, box.height);
      ctx.strokeStyle = style.borderColor;
      ctx.strokeRect(box.left + 0.5, box.top + 0.5, box.width - 1, box.height - 1);
      // Reuse the visible text's DOM layout, including wrapping, scroll and
      // expanded group branches. Menus and the capture action stay interactive-only.
      const walker = document.createTreeWalker(legend, NodeFilter.SHOW_TEXT),
        range = document.createRange();
      while (walker.nextNode()) {
        const node = walker.currentNode,
          parent = node.parentElement;
        if (parent === capture || !parent.getClientRects().length) continue;
        const css = getComputedStyle(parent);
        ctx.font = css.font || css.fontSize + " " + css.fontFamily;
        ctx.fillStyle = css.color;
        ctx.textBaseline = "middle";
        for (const match of node.textContent.matchAll(/\S+/g)) {
          range.setStart(node, match.index);
          range.setEnd(node, match.index + match[0].length);
          const r = range.getBoundingClientRect();
          if (r.width) ctx.fillText(match[0], r.left, r.top + r.height / 2);
        }
      }
      for (const swatch of categories.querySelectorAll("i")) {
        const r = swatch.getBoundingClientRect();
        ctx.fillStyle = getComputedStyle(swatch).backgroundColor;
        ctx.fillRect(r.left, r.top, r.width, r.height);
      }
      ctx.restore();
    },
    scalarReport(text) {
      if (scalarSummary !== text) {
        scalarSummary = text;
        paint();
      }
    },
    destroy() {
      disposed = true;
      off.reverse().forEach((f) => f());
      controls.forEach((c) => c.destroy?.());
      strip.remove();
      legend.remove();
      contourLegend.el.remove();
    },
  };
}

function contourName(v) {
  if (v.viewportScalar !== "shell") return colors[v.viewportScalar];
  const { component, averaging } = shellSettings(v);
  return "Shell " + component + " · " + AVERAGING[averaging].toLowerCase();
}

function selectedInteriorExtreme(detail, component) {
  const index = detail?.components.indexOf(component) ?? -1;
  if (index < 0 || detail.interior === "interpolated") return null;
  const length = detail.stations.at(-1);
  let best = null;
  for (const [bound, rows] of [
    ["min", detail.min ?? detail.values],
    ["max", detail.max ?? detail.values],
  ]) {
    if (!rows) continue;
    let value = bound === "min" ? Infinity : -Infinity,
      station = 0;
    for (let j = 0; j < rows.length; j++) {
      const sample = rows[j][index];
      if (bound === "min" ? sample < value : sample > value) {
        value = sample;
        station = detail.stations[j];
      }
    }
    const exact = detail.criticalExtrema?.[index]?.[bound === "min" ? 0 : 1];
    if (exact && (bound === "min" ? exact.value <= value : exact.value >= value))
      ({ value, station } = exact);
    if (station > 0 && station < length && (!best || Math.abs(value) > Math.abs(best.value)))
      best = { value, station };
  }
  return best;
}
