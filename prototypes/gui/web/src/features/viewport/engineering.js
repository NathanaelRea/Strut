import { createLegend } from "./readouts.js";
import * as ui from "../../ui/index.js";
import { displayGeometry } from "../../state/app.js";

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
  shell: "Shell N11 · point 1",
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
const options = (obj) => Object.entries(obj).map(([value, label]) => ({ value, label }));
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
    set({
      colorMode: spec ? "result" : c,
      viewportScalar: spec ? c : null,
      ...(spec && { elementScalar: { field: spec[0], component: spec[1] } }),
    });
  }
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
    title: "All reaction labels", label: "All labels",
    onChange: (allLabels) => set({ reactions: { allLabels } }),
  });
  command("viewport.reactions.allLabels", "Toggle all support reaction labels", () =>
    set({ reactions: { visible: true, allLabels: !app.getState().view.reactions.allLabels } }));
  controls.push(color, diagram, scale, number, reactions, allLabels);
  const strip = ui.h(
    "div",
    { class: "vp-results-toolbar", role: "toolbar", "aria-label": "Engineering results" },
    ...controls.map((c) => c.el),
  );
  root.insertBefore(strip, stage);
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
    lastNote = "";
  peakButton.onclick = () => {
    const p = stats?.peak;
    if (!p) return;
    app.setSelection({ kind: "element", tag: p.record.tag });
    app.seekFrame(p.frame ?? app.getPlayhead().frame);
  };
  function report(draw) {
    if (stats?.peak === draw?.peak && stats?.scale === draw?.scale && stats?.methods===draw?.methods) return;
    stats = draw;
    paint();
  }
  function paint() {
    const s = app.getState(),
      v = s.view,
      unit = v.units;
    if (app.screenField().source === "mode") { legend.hidden=true; contourLegend.update(null); return; }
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
        const coverage=field.diagramField.coverage;
        if(v.resultMode==="envelope" && coverage && coverage.frames<coverage.total)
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
        at = app.getPlayhead().frame - s.run.firstFrame;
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
      messages.push(colors[v.viewportScalar]);
      if (!field?.scalar) messages.push(unavailable(v.elementScalar.field));
    }
    if (field?.scalar && scalarSummary && v.legend) {
      const m = v.viewportScalar,
        unitText = ui.formatUnit(m === "moment" ? "moment" : m === "shell" ? "forcePerLength" : "force", unit);
      const when = (side) =>
        app.frameAddress(scalarSummary[side + "Frame"] ?? app.getPlayhead().frame)?.frame;
      contourLegend.update({
        ...scalarSummary,
        name: colors[m],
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
      const text = `Peak${stats.incomplete?" (resolved members)":""} ${ui.formatNumber(p.value, { digits: v.digits })} · E${p.record.tag} · x = ${ui.formatNumber(p.station, {digits:v.digits})} ${unit.length} · ${label?.label ?? ""}`;
      if (peakButton.textContent !== text) peakButton.textContent = text;
    }
    capture.hidden = !missing || !s.commands.has("app.capture");
    legend.hidden = !v.legend || (!messages.length && v.colorMode === "result");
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
    if (app.screenField().source==="mode" || v.colorMode === "result" || !g) {
      renderer.setOptions({ categories: null });
      return;
    }
    if (v.colorMode === "group" && s.organization.metadata.status === "idle") void app.loadModelMetadata();
    const rows = new Map(desc.entries.map((entry) => [entry.id, { ...entry, tags: [], visible: 0 }]));
    if (!rows.has("Unassigned"))
      rows.set("Unassigned", { id: "Unassigned", label: "Unassigned", tags: [], visible: 0 });
    rows.get("Unassigned").color = "#858991";
    const grouped = v.colorMode === "group";
    const elements = new Map(g.elements.map((element) => [element.id, element]));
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
      const button = ui.h(
        "button",
        {
          type: "button",
          "aria-pressed": String(on),
          title: "Toggle " + label,
          dataset: { category: row.id, count: row.tags.length },
        },
        ui.h("i"),
        label + " · " + count,
      );
      button.firstChild.style.backgroundColor = row.color;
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
    const cut = app.screenField().source !== "mode" && s.engineering.cuts.find(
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
    const d = cut.definition,
      axis = Number(d.axis ?? s.organization.metadata.data?.verticalAxis ?? 2);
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
  let scalarSummary = null;
  const contourLegend = createLegend((tag, side) => {
    app.setSelection({ kind: "element", tag });
    if (scalarSummary?.[side + "Frame"] != null) app.seekFrame(scalarSummary[side + "Frame"]);
  });
  contourLegend.update(null);
  stage.append(contourLegend.el);
  function sync() {
    if (disposed) return;
    const s = app.getState(),
      v = s.view,
      at = app.getPlayhead().frame;
    if(app.screenField().source==="mode"){
      if(field || request!=="mode"){epoch++; request="mode"; field=stats=scalarSummary=null;
        renderer.setOptions({engineering:null,categories:null,cut:null});}
      paint();return;
    }
    const scalar = v.colorMode === "result" && v.viewportScalar;
    const key = [
      s.run.id, s.fields.manifest.status, s.run.outcome,
      s.run.firstFrame,
      Math.min(1, s.run.count),
      v.resultMode === "step" ? at : "env",
      v.diagram.visible,
      v.reactions.visible,
      scalar,
      v.elementScalar.field,
      scalar && v.legendRange.mode,
    ].join("|");
    if (request !== key) {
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
        })()
          .catch(() => {})
          .finally(() => {
            if (seq === epoch && !disposed) {
              loading = false;
              sync();
            }
          });
    }
    const diagramField=v.diagram.visible?app.memberDiagramField(v.diagram.component):null;
    const detail=diagramField && s.selection.primary?.kind==="element"?app.memberDetail(at):null;
    const next = {
      selectedExtreme:selectedInteriorExtreme(detail,v.diagram.component),
      diagramField, diagram:diagramField?.ends,
      reactions: v.reactions.visible ? app.supportReactions(at) : null,
      scalar: scalar ? app.elementScalar(at) : null,
      scalarKind: scalar,
      rows: scalar
        ? v.resultMode === "step"
          ? app.fieldCache.get(v.elementScalar.field, at)
          : s.fields.envelopes.get(v.elementScalar.field)?.data
        : null,
      runEnvelope: scalar ? s.fields.envelopes.get(v.elementScalar.field)?.data : null,
      range: v.legendRange,
      settings: v.diagram,
      allReactionLabels: !!v.reactions.allLabels,
      momentUnit: ui.formatUnit("moment", v.units),
      units: v.units,
      firstFrame: s.run.firstFrame,
      playing:
        s.playback.mode === "playing" || (s.playback.mode === "follow-live" && s.run.status === "running"),
    };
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
        scale.el.hidden = !v.diagram.visible;
        number.el.hidden = !v.diagram.visible || v.diagram.scale.mode !== "custom";
        reactions.update({ pressed: v.reactions.visible });
        allLabels.el.hidden = !v.reactions.visible;
        allLabels.update({ pressed: !!v.reactions.allLabels });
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
    app.select((s) => s.run.reactions, paint),
    app.select((s)=>[s.modes.active,s.modes.shapes.get(s.modes.active)?.status].join("|"),()=>{lastCategoryKeys=[];updateCategories();updateCut();sync();}),
    app.select((s)=>s.selection.primary,sync),
    app.select((s)=>s.engineering.interiors,sync),
    app.subscribeFieldCache(()=>{if(!disposed && !loading)sync();}),
    app.select((s) => s.run.status, sync),
    app.select((s) => s.playback.mode, sync),
    app.subscribePlayhead(sync),
  );
  return {
    report,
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

function selectedInteriorExtreme(detail, component) {
  const index=detail?.components.indexOf(component)??-1;
  if(index<0 || detail.interior==="interpolated")return null;
  const length=detail.stations.at(-1);
  let best=null;
  for(const [bound,rows] of [["min",detail.min??detail.values],["max",detail.max??detail.values]]){
    if(!rows)continue;
    let value=bound==="min"?Infinity:-Infinity, station=0;
    for(let j=0;j<rows.length;j++){
      const sample=rows[j][index];
      if(bound==="min"?sample<value:sample>value){value=sample;station=detail.stations[j];}
    }
    const exact=detail.criticalExtrema?.[index]?.[bound==="min"?0:1];
    if(exact && (bound==="min"?exact.value<=value:exact.value>=value))({value,station}=exact);
    if(station>0 && station<length && (!best || Math.abs(value)>Math.abs(best.value)))best={value,station};
  }
  return best;
}
