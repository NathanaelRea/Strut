// Inspector: everything about the selection. A property grid for the primary node or element
// (geometry, fixity, mass, loads, response at the playhead, peaks, connectivity, the engine's own
// element properties), a fibre section drawn to scale, a summary of multi-selections, and actions
// (plot history, fit, hide, isolate, copy). Live values update in place on each playhead change.
import * as ui from "../../ui/index.js";
import { displayGeometry, isLive } from "../../state/app.js";
import { nodeIndex, elementIndex, nodeElements } from "../../state/derived.js";
import { capturedResults } from "./results.js";
import { createFibreView, fibreStats } from "./fibre.js";

const NA = "not available with this engine";
const DOFS3 = ["ux", "uy", "uz", "rx", "ry", "rz"], DOFS2 = ["ux", "uy", "rz"];
const FORCES3 = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"], FORCES2 = ["Fx", "Fy", "Mz"];
const MAX_LINKS = 6;

// Fit, hide and isolate are the viewport's commands; the inspector's buttons run them.
const FIT = "viewport.fit", HIDE = "viewport.hideSelection", ISOLATE = "viewport.isolateSelection";
const runIf = (app, id) => { if (app.getState().commands.has(id)) void app.runCommand(id); };

/** Subscribe to a tuple of values, calling back when any element changes identity. */
function watch(app, select, callback) {
  let previous;
  return app.select((s) => {
    const next = select(s);
    if (!previous || next.some((v, i) => !Object.is(v, previous[i]))) previous = next;
    return previous;
  }, (_, snapshot) => callback(snapshot));
}

const memo = new WeakMap();
function cached(g, key, fn) {
  let m = memo.get(g);
  if (!m) memo.set(g, (m = {}));
  if (!(key in m)) m[key] = fn();
  return m[key];
}
/** Node tag to sorted fixed DOFs, built once per geometry. */
const fixedIndex = (g) => cached(g, "fixed", () => new Map(g.fixed.map((f) => [f.node, [...f.dofs].sort((a, b) => a - b)])));
/** Node tag to its index in geometry.masses, built once per geometry. */
const massIndex = (g) => cached(g, "mass", () => new Map((g.masses?.nodes ?? []).map((t, i) => [t, i])));

const peaks = new WeakMap();
/** Signed peak per component, peak magnitude and its time, from a node history. Linear in frames. */
function historyPeak(h, count=h.times.length) {
  count=Math.min(h.times.length,count);
  if(count<=0)return null;
  if (peaks.get(h)?.frames===count) return peaks.get(h);
  const comps = ["ux", "uy", "uz"].map((k) => h[k] ?? []);
  const peak = [0, 0, 0];
  const indices = [0, 0, 0, 0];
  let mag = -1;
  for (let i = 0; i < count; i++) {
    let m = 0;
    for (let k = 0; k < 3; k++) {
      const v = comps[k][i] ?? 0;
      if (Math.abs(v) > Math.abs(peak[k])) { peak[k] = v; indices[k] = i; }
      m += v * v;
    }
    if (Math.sqrt(m) > mag) { mag = Math.sqrt(m); indices[3] = i; }
  }
  const out = { peak, mag, indices, frames: count };
  peaks.set(h, out);
  return out;
}

function mount(root, app) {
  function peakCoverage(s) {
    const frame=app.aggregateWatermark();
    const live=isLive(s);
    const count=live ? (Number.isInteger(frame) ? Math.max(0,frame-s.run.firstFrame+1) : 0) : s.run.count-s.run.firstFrame;
    const pending=live && (count<s.run.count-s.run.firstFrame);
    return {count, label:(count ? "through F"+count : "awaiting first aggregate")+(pending ? " · pending" : "")};
  }
  const cleanups = [];
  root.classList.add("inspector");

  // ---- Frame: action bar, scrolling body.
  const btn = (icon, label, onClick) => ui.createIconButton({ icon, label, size: "sm", onClick });
  const plotBtn = btn("chart", "Plot history", () => plotHistory());
  const fitBtn = btn("fit", "Fit selection in the viewport", () => runIf(app, FIT));
  const hideBtn = btn("eye-off", "Hide selected elements", () => runIf(app, HIDE));
  const isoBtn = btn("isolate", "Isolate selected elements", () => runIf(app, ISOLATE));
  const copyBtn = btn("copy", "Copy as text", () => copyAll());
  const header = ui.createPanelHeader({ title: "", actions: [plotBtn, fitBtn, hideBtn, isoBtn, copyBtn] });
  const bar = header.el;
  bar.classList.add("insp-bar");
  const grid = ui.createPropertyGrid({ sections: [], labelWidth: "34%" });
  const extra = ui.h("div", { class: "insp-extra" });
  const note = ui.h("div", { class: "insp-note", hidden: true });
  const captured = capturedResults(app);
  const body = ui.h("div", { class: "insp-body" }, grid.el, captured.el, extra, note);
  const empty = ui.h("div", { class: "insp-empty" });
  root.append(bar, body, empty);

  let model = null;          // last rendered sections, for copy
  let live = null;           // { index, cells, fmt } for the playhead
  let selectionResult = null;
  let governingTag = null;
  let fibre = null;          // fibre view
  let fibreKey = null;

  // ---- Small builders.
  /** A muted "not available" (or loading, failed) value for a property-grid row. */
  const na = (text = "not available", tip = "Not available with this engine") => ({ na: text, title: tip });
  const link = (pick, text) => {
    const many = Array.isArray(pick);
    const el = ui.h("button", { type: "button", class: "insp-link", onClick: (e) => {
      app.setSelection(pick, e.ctrlKey || e.metaKey ? "toggle" : e.shiftKey ? "add" : "replace");
    } }, text ?? String(pick.tag));
    if (!many) {
      el.addEventListener("pointerenter", () => app.setHover(pick));
      el.addEventListener("pointerleave", () => app.setHover(null));
    }
    ui.setTip(el, many ? `Select these ${pick.length}` : `Select ${pick.kind} ${pick.tag}${text ? " · " + text : ""}`);
    return el;
  };
  const links = (picks, more) => {
    const shown = picks.slice(0, MAX_LINKS).map((p) => link(p));
    const rest = picks.length - shown.length;
    return ui.h("span", { class: "insp-links" }, shown,
      rest > 0 ? ui.h("button", { type: "button", class: "insp-link is-more", onClick: () => app.setSelection(more ?? picks) }, `+${rest}`) : null);
  };
  const unitOf =(u) => u || undefined;

  // ---- Actions.
  function plotHistory() {
    // The plots feature owns "Plot selected nodes"; this is the fallback when it is not mounted.
    const s = app.getState(), g = displayGeometry(s), own = s.commands.get("plots.plot-selection");
    if (own && (!own.enabled || own.enabled(s))) return void app.runCommand("plots.plot-selection");
    if (!g) return;
    const p = s.selection.primary;
    const nodes = p?.kind === "node" ? [p.tag, ...[...s.selection.nodes].filter((t) => t !== p.tag)] : [...s.selection.nodes];
    const comps = g.ndm === 3 ? ["ux", "uy", "uz"] : g.ndm === 2 ? ["ux", "uy"] : ["ux"];
    for (const tag of nodes.slice(0, 4))
      for (const component of comps) void app.addSeries({ id: `node:${tag}:${component}`, kind: "node", tag, component });
    if (s.commands.has("focus.plots")) void app.runCommand("focus.plots");
    if (nodes.length > 4) ui.showToast({ tone: "info", title: "Plotted the first 4 nodes", message: `${nodes.length} nodes are selected.` });
  }
  function copyAll() {
    if (!model) return;
    const lines = [];
    for (const sec of model) {
      lines.push(sec.title + (sec.meta ? `\t${sec.meta}` : "") + (sec.columns ? `\t${sec.columns.join("\t")}` : ""));
      for (const r of sec.rows) {
        const v = r.nowEl ? r.nowEl.textContent.trim() : r.text ?? (Array.isArray(r.value) ? r.value.join("\t") : r.value == null ? "" : String(r.value));
        lines.push(`${r.label}\t${v}${r.unit ? "\t" + r.unit : ""}`);
      }
      lines.push("");
    }
    if(app.getState().modes.active == null && captured.el.textContent) lines.push(captured.el.innerText);
    void ui.copyText(lines.join("\n").trim());
    ui.showToast({ tone: "completed", title: "Copied", message: "The inspector's values are on the clipboard as tab-separated text.", timeout: 2500 });
  }

  // ---- Sections.
  function nodeSections(s, g, tag, primaryOfMany) {
    const i = nodeIndex(g).get(tag);
    const u = s.view.units, ndm = g.ndm || 3, dims = ndm === 3 ? 3 : ndm === 2 ? 2 : 1;
    if (i == null) return [{ id: "node", title: `Node ${tag}`, rows: [{ label: "Status", value: "not in the displayed model", tone: "warning" }] }];
    const coords = Array.from(g.coords.slice(3 * i, 3 * i + dims));
    const res = s.model.nodes.get(tag);
    const detail = res?.status === "ready" ? res.data : null;
    const state = !s.model.modelId && !res ? "na" : res?.unsupported ? "na" : res?.status === "error" ? "error" : detail ? "ready" : "loading";
    const fixedDofs = detail?.fixed ?? fixedIndex(g).get(tag) ?? [];
    const names = ndm === 3 ? DOFS3 : DOFS2, forces = ndm === 3 ? FORCES3 : FORCES2;
    const fixText = fixedDofs.length ? [...fixedDofs].sort((a, b) => a - b).map((d) => names[d - 1] ?? "dof " + d).join(" ") : "free";
    const rows = [
      { label: "Coordinates", shortLabel: "Coords", value: coords, unit: unitOf(u.length) },
      { label: "Fixity", value: fixText, 
        title: fixedDofs.length ? `Fixed DOFs ${fixedDofs.join(" ")}` : "No fixed DOFs", copy: fixText },
    ];
    // Mass: the engine's own, else the geometry's translational masses.
    const gm = g.masses ? (() => {
      const k = massIndex(g).get(tag);
      return k == null ? [0, 0, 0] : g.masses.values.slice(3 * k, 3 * k + 3);
    })() : null;
    if (detail?.mass) {
      rows.push({ label: "Mass", value: detail.mass.slice(0, dims), unit: unitOf(u.mass) });
      if (detail.mass.slice(dims).some((v) => v)) rows.push({ label: "Rotary mass", axes: ndm === 2 ? ["z"] : undefined, value: detail.mass.slice(dims, dims + (ndm === 3 ? 3 : 1)) });
    } else if (gm) rows.push({ label: "Mass", value: Array.from(gm.slice(0, dims)), unit: unitOf(u.mass) });
    else rows.push({ label: "Mass", ...(state === "loading" ? na("loading…", null) : na()), text: state === "loading" ? "loading" : NA });
    if (detail) {
      const loads = detail.loads ?? [];
      if (!loads.length) rows.push({ label: "Loads", value: "none" });
      for (const l of loads) {
        for (const [prefix, label, unit] of [["F", "Force", u.force], ["M", "Moment", ui.formatUnit("moment",u)]]) {
          const parts = l.values.filter((_, k) => forces[k]?.startsWith(prefix));
          if (!parts.length) continue;
          rows.push({ label: label + ", pattern " + l.pattern, shortLabel: (prefix === "M" && ndm === 2 ? "Mz" : label) + " · P" + l.pattern,
            value: Array.from(parts), axes: prefix === "M" && ndm === 2 ? ["z"] : undefined, digits: s.view.digits, unit: unitOf(unit) });
        }
      }
    } else rows.push({ label: "Loads", ...(state === "loading" ? na("loading…", null) : state === "error" ? na("failed", res.error) : na()),
      text: state === "error" ? res.error : NA });
    const sections = [{ id: "node", title: primaryOfMany ? `Node ${tag}` : "Node", meta: primaryOfMany ? "primary" : undefined,
      columns: dims === 3 ? ["x", "y", "z"] : dims === 2 ? ["x", "y"] : undefined, rows }];
    sections.push(responseSection(s, g, tag, i, dims));
    // Connected elements: tag and type, the type a link that selects the element.
    const adj = nodeElements(g).get(tag) ?? [];
    const eIndex = elementIndex(g);
    const crow = adj.slice(0, 16).map((e) => {
      const type = g.elements[eIndex.get(e)]?.type ?? "?";
      return { label: String(e), node: link({ kind: "element", tag: e }, type), text: type };
    });
    if (adj.length > 16) crow.push({ label: `${ui.formatInt(adj.length - 16)} more`,
      node: link(adj.map((e) => ({ kind: "element", tag: e })), "select all " + ui.formatInt(adj.length)), text: "" });
    if (!crow.length) crow.push({ label: "None", node: ui.h("span", { class: "insp-warn" }, "free node: no element uses it"), text: "none" });
    sections.push({ id: "connected", title: "Connected elements", meta: ui.formatInt(adj.length), rows: crow });
    return { sections, state };
  }

  function responseSection(s, g, tag, i, dims) {
    const u = s.view.units, run = s.run;
    const hasFrames = run.count > run.firstFrame;
    const field = app.screenField();
    if (s.modes.active == null && !hasFrames && field.source === "none") {
      live = null;
      return { id: "response", title: "Response", meta: "no results", rows: [{ label: "Displacement", ...na("run the script to see it", null), text: "no results" }] };
    }
    const fmt = (value) => ui.formatNumber(value, { digits: s.view.digits });
    const comps = ["ux", "uy", "uz"].slice(0, dims);
    if (s.modes.active != null) {
      const shape = field.source === "mode" ? field.disp : null;
      const largest = shape && cached(shape, "largest", () => shape.reduce((max, v) => Math.max(max, Math.abs(v)), 0));
      return { id: "mode", title: "Mode " + s.modes.active + " shape · engine normalisation", meta: "dimensionless", rows: [
        { label: "Normalisation", value: shape ? "Engine scale · max |φᵢ| " + ui.formatNumber(largest) : "Loading…" },
        ...comps.map((c, k) => ({ label: "φ" + c.slice(1), value: shape ? ui.formatNumber(shape[3 * i + k], { digits: s.view.digits }) : "Loading…" })),
      ] };
    }
    const envelope = s.view.resultMode === "envelope" || field.source === "envelope";
    const history = run.histories.get(tag)?.data;
    const coverage=peakCoverage(s);
    const pk = history?.times?.length ? historyPeak(history,coverage.count) : null;
    const env = app.nodeEnvelope(tag);
    const rows = [], cells = [];
    if (!envelope) {
      const address = ui.h("span");
      live = { index: i, dims, fmt, time: address, comps: cells, nodes: [] };
      rows.push({ label: "Step", node: address, nowEl: address, text: "" });
    }
    for (const [k, component] of [...comps.entries(), [3, "|u|"]]) {
      const value = env?.[k === 3 ? "magnitude" : component];
      const historyValue = !pk ? null : k === 3 ? pk.mag : pk.peak[k];
      const peakValue = isLive(s) ? (coverage.count ? value : null) : envelope ? value ?? (historyValue == null ? null : Math.abs(historyValue)) : historyValue;
      const peakLabel = (envelope || isLive(s)) && k !== 3 ? "Max |" + component + "|" : "Peak " + component;
      if (!envelope) {
        const cell = ui.h("span");
        if (k === 3) live.mag = cell; else cells.push(cell);
        live.nodes.push(cell);
        rows.push({ label: component, node: ui.h("span", { class: "insp-current" }, cell,
          u.length ? ui.h("span", { class: "ui-props-unit" }, u.length) : null), nowEl: cell, text: "", unit: u.length });
      }
      // Live envelope and history requests may complete at different steps.
      if (pk && Math.abs(Math.abs(historyValue) - Math.abs(peakValue)) <= Math.abs(peakValue) * 1e-6) {
        const frame = run.firstFrame + pk.indices[k];
        const label = app.frameAddress(frame)?.label ?? "frame " + (pk.indices[k] + 1);
        const text = fmt(peakValue) + (u.length ? " " + u.length : "") + " · " + label;
        rows.push({ label: peakLabel, text, value: fmt(peakValue) + (u.length ? " " + u.length : ""),
          detail: label, onActivate: () => app.seekFrame(frame) });
      } else if (envelope || isLive(s)) {
        rows.push({ label: peakLabel, value: peakValue == null ? "–" : fmt(peakValue), unit: u.length,
          title: "The governing frame is unavailable until the node history matches this peak." });
      }
    }
    return { id: "response", meta:coverage.label, title: envelope ? "Displacement envelope" : "Displacement", rows };
  }

  function propertyName(s, key, value) {
    const res = s.model.properties;
    if (res.status !== "ready" || value == null) return null;
    const group = /transf|geom/i.test(key) ? "transforms" : /section/i.test(key) ? "sections" : /^mat|material/i.test(key) ? "materials" : null;
    if (!group) return null;
    const p = res.data?.[group]?.find((x) => String(x.tag) === String(value));
    if (!p) return null;
    return `${p.tag} · ${p.type}` + (p.fiberCount != null ? ` · ${ui.formatInt(p.fiberCount)} fibres` : "");
  }

  function elementSections(s, g, tag, primaryOfMany) {
    const k = elementIndex(g).get(tag);
    const u = s.view.units;
    if (k == null) return { sections: [{ id: "element", title: `Element ${tag}`, rows: [{ label: "Status", value: "not in the displayed model", tone: "warning" }] }] };
    const e = g.elements[k];
    const res = s.model.elements.get(tag);
    const detail = res?.status === "ready" ? res.data : null;
    const state = !s.model.modelId && !res ? "na" : res?.unsupported ? "na" : res?.status === "error" ? "error" : detail ? "ready" : "loading";
    const index = nodeIndex(g), c = g.coords;
    let length = detail?.length ?? null;
    if (length == null && e.nodes.length === 2 && index.has(e.nodes[0]) && index.has(e.nodes[1])) {
      const a = 3 * index.get(e.nodes[0]), b = 3 * index.get(e.nodes[1]);
      length = Math.hypot(c[a] - c[b], c[a + 1] - c[b + 1], c[a + 2] - c[b + 2]);
    }
    const hidden = s.view.hiddenTypes[e.type] || s.view.hiddenElements.has(tag) || s.view.isolatedElements.size && !s.view.isolatedElements.has(tag);
    const rows = [
      { label: "Type", value: e.type },
      { label: "Nodes", node: links(e.nodes.map((t) => ({ kind: "node", tag: t })), e.nodes.map((t) => ({ kind: "node", tag: t }))), text: e.nodes.join(" ") },
    ];
    if (length != null) rows.push({ label: "Length", value: length, kind: "number", unit: unitOf(u.length) });
    if (hidden) rows.push({ label: "Visibility", value: "hidden", tone: "warning" });
    const groups = app.groups().filter(item=>app.groupMembership(item).elementSet.has(tag));
    const levels = app.levels().filter(level=>e.nodes.some(n=>app.groupMembership(level).nodeSet.has(n)));
    if (groups.length) rows.push({label:"Groups",value:groups.map(x=>x.name ?? x.id).join(", ")});
    if (levels.length) rows.push({label:"Levels",value:levels.map(x=>x.name ?? x.id).join(" – ")});
    const routes = (e.nodes.length===2 ? ["member","response"] : ["response"]).filter(id=>s.commands.has("focus."+id));
    if (routes.length) rows.push({label:"Results",node:ui.h("span",null,routes.map(id=>ui.createButton({label:id[0].toUpperCase()+id.slice(1),
      size:"sm",variant:"quiet",onClick:()=>app.runCommand("focus."+id)}).el))});
    const sections = [{ id: "element", title: primaryOfMany ? `Element ${tag}` : "Element", meta: primaryOfMany ? "primary" : undefined, rows }];
    // The engine's own fields.
    const prow = [];
    if (state === "ready") {
      for (const [key, value] of Object.entries(detail.props ?? {})) {
        const name = propertyName(s, key, value);
        const raw = Array.isArray(value) ? value.join("  ") : value != null && typeof value === "object" ? JSON.stringify(value) : value;
        const v = key === "integration" && typeof value?.type === "string" ? value.type : raw;
        prow.push({ label: key, shortLabel: /^transformation$/i.test(key) ? "Transf." : key, value: name ?? v, kind: name ? undefined : typeof v === "number" ? "number" : undefined, copy: String(raw), title: v !== raw ? raw : undefined });
      }
      if (!prow.length) prow.push({ label: "Fields", value: "none reported" });
    } else if (state === "loading") prow.push({ label: "Section", ...na("loading…", null), text: "loading" },
      { label: "Material", ...na("loading…", null), text: "loading" });
    else if (state === "error") prow.push({ label: "Error", value: res.error, tone: "failed", title: res.error });
    else for (const label of ["Section", "Material", "Transformation", "Integration"]) prow.push({ label, ...na(), text: NA });
    sections.push({ id: "props", title: "Properties", meta: state === "ready" ? "from the engine" : undefined, rows: prow });
    return { sections, state, detail };
  }

  let selectedScope;
  function scopeOf(s,g) {
    const sel=s.selection, groups=app.groups(), levels=app.levels();
    if (selectedScope?.nodes===sel.nodes && selectedScope.elements===sel.elements && selectedScope.groups===groups && selectedScope.levels===levels) return selectedScope;
    const scope={nodes:sel.nodes,elements:sel.elements,groups,levels,tags:sel.elements,item:null};
    const elements=sel.elements.size>0;
    const candidates=elements ? groups : levels, selected=elements ? sel.elements : sel.nodes;
    for(const item of candidates) {
      const members=app.groupMembership(item)[elements ? "elements" : "nodes"];
      if(members.length===selected.size && members.every(t=>selected.has(t))) {
        scope.item=item;
        if(!elements) scope.tags=new Set(g.elements.filter(e=>e.nodes.every(t=>selected.has(t))).map(e=>e.id));
        break;
      }
    }
    return selectedScope=scope;
  }
  function governingRows(s,scope) {
    const layout=s.fields.layouts.get("memberForce")?.data, env=s.fields.envelopes.get("memberForce")?.data;
    if(!layout || !env || !scope.tags.size) return [];
    if(scope.env!==env || scope.layout!==layout) {
      scope.env=env;scope.layout=layout;scope.extremes={};
      for(const tag of scope.tags) {
        const entity=layout.byId.get(tag);
        if(!entity)continue;
        entity.components.forEach((component,i)=>{
          const key=/:(M|T)/.test(component)?"moment":"force", offset=entity.offset+i;
          for(const end of ["min","max"]) {
            const value=env[end][offset]*(component.startsWith("i:")?-1:1);
            if(Number.isFinite(value) && (!scope.extremes[key] || Math.abs(value)>Math.abs(scope.extremes[key].value)))
              scope.extremes[key]={value,tag,component,frame:env[end+"Frames"][offset]};
          }
        });
      }
    }
    return Object.entries(scope.extremes).map(([kind,x])=>{
      const unit=kind==="force" ? s.view.units.force : (s.view.units.force && s.view.units.length ? s.view.units.force+"·"+s.view.units.length : "");
      const value = ui.formatNumber(x.value, { digits: s.view.digits, unit }) + " · E" + x.tag + " " + x.component;
      const detail = app.frameAddress(x.frame)?.label ?? "—";
      return { label: "Peak " + kind, value, detail, text: value + " · " + detail,
        onActivate: () => { app.setSelection({kind:"element",tag:x.tag}); app.seekFrame(x.frame); } };
    });
  }
  function multiSection(s, g) {
    const sel = s.selection, u = s.view.units;
    const index = nodeIndex(g), eIndex = elementIndex(g), c = g.coords;
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    const grow = (i) => { for (let k = 0; k < 3; k++) { const v = c[3 * i + k]; if (v < min[k]) min[k] = v; if (v > max[k]) max[k] = v; } };
    const common = [undefined, undefined, undefined];
    const fixity = fixedIndex(g);
    let fixCommon, first = true;
    for (const t of sel.nodes) {
      const i = index.get(t);
      if (i == null) continue;
      grow(i);
      for (let k = 0; k < 3; k++) common[k] = first ? c[3 * i + k] : common[k] === c[3 * i + k] ? common[k] : null;
      const f = fixity.get(t)?.join(" ") ?? "";
      fixCommon = first ? f : fixCommon === f ? f : null;
      first = false;
    }
    const types = new Map(), scope=scopeOf(s,g);
    let total = 0, lengths = 0, area = 0;
    for (const t of scope.tags) {
      const k = eIndex.get(t);
      if (k == null) continue;
      const e = g.elements[k];
      types.set(e.type, (types.get(e.type) ?? 0) + 1);
      if (/shell|quad|tri31|plate/i.test(e.type) && [3,4].includes(e.nodes.length)) {
        const offsets=e.nodes.map(tag=>3*index.get(tag));
        for(let k=2;k<offsets.length;k++) {
          const a=[0,1,2].map(j=>c[offsets[k-1]+j]-c[offsets[0]+j]), b=[0,1,2].map(j=>c[offsets[k]+j]-c[offsets[0]+j]);
          area+=0.5*Math.hypot(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]);
        }
      }
      let prev = -1;
      for (const n of e.nodes) {
        const i = index.get(n);
        if (i == null) continue;
        grow(i);
        if (e.nodes.length === 2 && prev >= 0) {
          total += Math.hypot(c[3 * i] - c[3 * prev], c[3 * i + 1] - c[3 * prev + 1], c[3 * i + 2] - c[3 * prev + 2]);
          lengths++;
        }
        prev = i;
      }
    }
    const dims = g.ndm === 3 ? 3 : g.ndm === 2 ? 2 : 1;
    const rows = [];
    if (scope.item) rows.push({label:sel.elements.size ? "Group":"Level",value:scope.item.name ?? scope.item.id});
    if (area) rows.push({label:"Face area",value:area,kind:"number",unit:u.length ? u.length+"²" : undefined});
    rows.push(...governingRows(s,scope));
    if (sel.nodes.size) rows.push({ label: "Nodes", value: sel.nodes.size, kind: "int" });
    if (sel.elements.size) rows.push({ label: "Elements", value: sel.elements.size, kind: "int" });
    const sorted = [...types].sort((a, b) => b[1] - a[1]);
    if (sorted.length > 1) {
      for (const [type, n] of sorted.slice(0, 6)) rows.push({ label: type, value: n, kind: "int" });
      if (sorted.length > 6) rows.push({ label: `${sorted.length - 6} more types`, value: sorted.slice(6).reduce((a, [, n]) => a + n, 0), kind: "int" });
    }
    if (Number.isFinite(min[0])) {
      rows.push({ label: "Box min", value: min.slice(0, dims), unit: unitOf(u.length) },
        { label: "Box max", value: max.slice(0, dims), unit: unitOf(u.length) },
        { label: "Box size", value: max.slice(0, dims).map((v, k) => v - min[k]), unit: unitOf(u.length) });
    }
    const tags = new Set(sel.nodes);
    for (const t of sel.elements) for (const n of g.elements[eIndex.get(t)]?.nodes ?? []) tags.add(n);
    if (tags.size) rows.push({ label: "Supported nodes", value: Array.from(tags).filter((tag) => fixity.has(tag)).length, kind: "int" });
    if (tags.size && tags.size <= 200 && s.modes.active == null && s.view.resultMode !== "envelope" && s.run.count > s.run.firstFrame) {
      const cell = ui.h("span");
      selectionResult = { cell, indices: Array.from(tags, (tag) => [tag, index.get(tag)]), unit: u.length, digits: s.view.digits };
      rows.push({ label: "Largest |u| now", node: cell, nowEl: cell, text: "" });
    }
    const coverage=peakCoverage(s);
    let maxPeak = -Infinity, governing;
    for (const tag of tags) {
      const magnitude = app.nodeEnvelope(tag)?.magnitude;
      if (magnitude > maxPeak) { maxPeak = magnitude; governing = tag; }
    }
    if (coverage.count && governing != null && s.modes.active == null) {
      governingTag = governing;
      const history = s.run.histories.get(governing);
      if (!history) void app.loadNodeHistory(governing);
      const pk = history?.data?.times.length ? historyPeak(history.data,coverage.count) : null;
      const frame = pk && s.run.firstFrame + pk.indices[3], address = app.frameAddress(frame);
      const text = ui.formatNumber(maxPeak, { digits: s.view.digits, unit: u.length }) + " · node " + governing+" · "+coverage.label;
      if (pk && address && Math.abs(pk.mag - maxPeak) <= Math.abs(maxPeak) * 1e-6) {
        const value = text + " · " + address.label;
        rows.push({ label: "Peak |u|", text: value, value: text, detail: address.label,
          onActivate: () => { app.setSelection({kind:"node",tag:governing}); app.seekFrame(frame); } });
      } else rows.push({ label: "Peak |u|", value: text });
    }
    else if(isLive(s) && tags.size && s.modes.active==null)rows.push({label:"Peak |u|",value:"Pending aggregate"});
    if (lengths) rows.push({ label: "Total length", value: total, kind: "number", unit: unitOf(u.length), title: `${ui.formatInt(lengths)} two-node elements` });
    if (sel.nodes.size > 1 && common.slice(0, dims).some((v) => v != null))
      rows.push({ label: "Shared coords", value: common.slice(0, dims), unit: unitOf(u.length), title: "Coordinates shared by every selected node" });
    if (sel.nodes.size > 1 && fixCommon != null) {
      const names = g.ndm === 3 ? DOFS3 : DOFS2;
      rows.push({ label: "Shared fixity", value: fixCommon ? fixCommon.split(" ").map((d) => names[d - 1] ?? "dof " + d).join(" ") : "free" });
    }
    if (sorted.length === 1) rows.push({ label: sorted[0][0], value: sorted[0][1],kind:"int" });
    return { id: "multi", title: "Summary", meta: `${ui.formatInt(sel.nodes.size + sel.elements.size)} items`,
      columns: dims === 3 ? ["x", "y", "z"] : dims === 2 ? ["x", "y"] : undefined, rows };
  }

  // ---- Fibre section for an element whose detail names one.
  function sectionBlock(s, g, detail) {
    const props = detail?.props ?? {};
    const key = Object.keys(props).find((k) => /section/i.test(k));
    const tag = key != null ? props[key] : null;
    if (tag == null || typeof tag === "object") { dropFibre(); return null; }
    const prop = s.model.properties.data?.sections?.find((p) => String(p.tag) === String(tag));
    if (prop && prop.fiberCount == null && !/fib/i.test(prop.type)) { dropFibre(); return null; }
    const res = s.model.sections.get(String(tag));
    if (!res) void app.loadSection(tag);
    const head = ui.createPanelHeader({ title: `Section ${tag}${prop ? " · " + prop.type : ""}`, level: "section",
      meta: res?.data?.fibers ? `${ui.formatInt(res.data.fibers.length)} fibres` : undefined });
    const wrap = ui.h("div", { class: "insp-section" }, head.el);
    if (!res || res.status === "loading" || res.status === "idle") { dropFibre(); wrap.append(ui.createSkeleton({ rows: 4 }).el); return wrap; }
    if (res.unsupported) { dropFibre(); wrap.append(ui.h("div", { class: "insp-note" }, "The section drawing is " + NA + ".")); return wrap; }
    if (res.status === "error") { dropFibre(); wrap.append(ui.createBanner({ tone: "failed", title: "Section failed to load", message: res.error }).el); return wrap; }
    const fibres = res.data?.fibers ?? [];
    if (!fibres.length) { dropFibre(); wrap.append(ui.h("div", { class: "insp-note" }, "This section has no fibres to draw.")); return wrap; }
    const materials = s.model.properties.data?.materials ?? [];
    const materialName = (m) => {
      const p = materials.find((x) => String(x.tag) === String(m));
      return p ? `${p.tag} · ${p.type}` : `Material ${m}`;
    };
    const fkey = [res.data, s.view.digits, s.view.units.length, materials];
    if (!fibre || fibreKey?.some((v, i) => v !== fkey[i])) {
      dropFibre();
      fibre = createFibreView({ section: res.data, materialName, digits: s.view.digits, lengthUnit: s.view.units.length });
      fibreKey = fkey;
    }
    const st = fibreStats(fibres);
    const tiny = 1e-9 * Math.max(Math.sqrt(st.A), 1e-30);
    const clean = (v) => Math.abs(v) < tiny ? 0 : v;
    const L = s.view.units.length;
    const stats = ui.createPropertyGrid({ labelWidth: "36%", digits: s.view.digits, sections: [{ id: "fstats", title: "Fibre totals", rows: [
      { label: "Area", value: st.A, kind: "number", unit: L ? L + "²" : undefined },
      { label: "Centroid y, z", value: [clean(st.yc), clean(st.zc)], unit: unitOf(L) },
      { label: "Iz", value: st.Iz, kind: "number", unit: L ? L + "⁴" : undefined, title: "Second moment of fibre area about the centroidal z axis" },
      { label: "Iy", value: st.Iy, kind: "number", unit: L ? L + "⁴" : undefined, title: "Second moment of fibre area about the centroidal y axis" },
    ] }] });
    wrap.append(fibre.el, stats.el);
    return wrap;
  }
  function dropFibre() { fibre?.destroy(); fibre = null; fibreKey = null; }

  // ---- Render.
  function setEmpty(node) {
    ui.clear(empty, node);
    empty.hidden = !node;
    body.hidden = bar.hidden = !!node;
  }
  function render(s) {
    const g = displayGeometry(s);
    const sel = s.selection;
    const count = sel.nodes.size + sel.elements.size;
    live = null;
    selectionResult = null;
    governingTag = null;
    updateButtons(s, g);
    if (!g) {
      model = null;
      dropFibre();
      setEmpty(ui.createEmptyState({ icon: "inspector", title: s.script ? "No model" : "No script open", help: s.script ? (s.model.status === "loading" ? "Building the model…" : s.model.status === "error" ? "The script did not build a model. Fix it and open it again." : "The script has no model to inspect yet.") : "Open a script, then pick a node or element to inspect it.",
        action: s.script || s.metaError ? undefined : { label: "Open script…", icon: "folder-open", onClick: () => app.runCommand("app.open") } }).el);
      return;
    }
    if (!count || !sel.primary) {
      model = null;
      dropFibre();
      setEmpty(ui.createEmptyState({ icon: "pointer", title: "Nothing selected",
        help: "Click a node or element in the viewport, pick one in the model tree, or find one by its tag.",
        action: s.commands.has("browser.find") ? { label: "Find by tag", icon: "search", shortcut: "Mod+F", onClick: () => app.runCommand("browser.find") } : undefined }).el);
      return;
    }
    setEmpty(null);
    const p = sel.primary;
    const many = count > 1;
    const sections = [];
    if (many) sections.push(multiSection(s, g));
    let state, detail = null;
    if (p.kind === "node") {
      const r = nodeSections(s, g, p.tag, many);
      sections.push(...r.sections);
      state = r.state;
    } else {
      const r = elementSections(s, g, p.tag, many);
      sections.push(...r.sections);
      state = r.state;
      detail = r.detail;
    }
    header.update({ title: many ? summaryTitle(sel) : `${p.kind === "node" ? "Node" : "Element"} ${p.tag}` });
    for (const section of sections) for (const row of section.rows) {
      if (Array.isArray(row.value) && !row.kind) row.kind = "number";
      if (!row.title && typeof row.value === "string") row.title = row.value;
    }
    model = sections;
    grid.update({ digits: s.view.digits, sections });
    ui.clear(extra, p.kind === "element" ? sectionBlock(s, g, detail) : (dropFibre(), null));
    note.hidden = state !== "na";
    note.textContent = state === "na" ? (p.kind === "node"
      ? "Mass and loads come from the engine's node details, which are not available with this engine. Coordinates, fixity, connectivity and the response come from the geometry and results."
      : "Section, material and integration come from the engine's element details, which are not available with this engine. Type, nodes and length come from the geometry.") : "";
    tick(app.getPlayhead());
  }
  function summaryTitle(sel) {
    const parts = [];
    if (sel.nodes.size) parts.push(`${ui.formatInt(sel.nodes.size)} node${sel.nodes.size === 1 ? "" : "s"}`);
    if (sel.elements.size) parts.push(`${ui.formatInt(sel.elements.size)} element${sel.elements.size === 1 ? "" : "s"}`);
    return parts.join(", ");
  }
  function updateButtons(s, g) {
    const sel = s.selection;
    const any = sel.nodes.size + sel.elements.size > 0 && !!g;
    plotBtn.update({ disabled: !!s.metaError || !sel.primary || !g });
    fitBtn.update({ disabled: !any || !s.commands.has(FIT) });
    hideBtn.update({ disabled: !any || !s.commands.has(HIDE) });
    isoBtn.update({ disabled: !any || !s.commands.has(ISOLATE) });
    copyBtn.update({ disabled: !any });
  }

  // ---- Playhead: constant work per tick, only the live cells change.
  function tick(head) {
    captured.tick(head);
    if (!live && !selectionResult) return;
    const field = app.screenField();
    if (selectionResult) {
      const { indices, cell, unit, digits } = selectionResult;
      let max = -1, governing;
      if (field.source === "frame") for (const [tag, index] of indices) {
        const d = field.disp, i = 3 * index, magnitude = Math.hypot(d[i], d[i + 1], d[i + 2]);
        if (magnitude > max) { max = magnitude; governing = tag; }
      }
      cell.textContent = governing == null ? "–" : ui.formatNumber(max, { digits, unit }) + " · node " + governing+" · "+coverage.label;
      cell.title = cell.textContent;
    }
    if (!live) return;
    const disp = field.disp;
    const { index, dims, fmt } = live;
    live.time.textContent = app.frameAddress(head.shownFrame)?.label ?? "–";
    const stale = head.buffering;
    for (const n of live.nodes) n.classList.toggle("is-stale", stale);
    if (!disp || disp.length < 3 * index + 3) {
      for (const sp of live.comps) sp.textContent = "–";
      live.mag.textContent = "–";
      return;
    }
    let m = 0;
    for (let k = 0; k < 3; k++) {
      const v = disp[3 * index + k];
      if (k < dims) live.comps[k].textContent = fmt(v);
      m += v * v;
    }
    live.mag.textContent = fmt(Math.sqrt(m));
  }
  cleanups.push(watch(app,s=>[s.metaError,s.modes.active,s.selection.primary,s.run.geometry,s.run.id,s.run.status,s.run.count > s.run.firstFrame,s.fields.manifest.data,s.view.resultMode,s.view.digits,s.view.units],s=>void captured.load(s,displayGeometry(s))));
  cleanups.push(()=>captured.destroy());
  cleanups.push(app.subscribePlayhead((head) => tick(head)));

  // ---- Subscriptions.
  const pickKey = (s) => s.selection.primary;
  cleanups.push(watch(app, (s) => {
    const p = pickKey(s);
    return [displayGeometry(s), s.selection.nodes, s.selection.elements, p, s.view.units, s.view.digits,
      s.fields.layouts.get("memberForce"),s.fields.envelopes.get("memberForce"),s.organization.metadata,s.organization.session,s.metaError, s.view.hiddenTypes, s.view.hiddenElements, s.view.isolatedElements, s.commands,
      p?.kind === "node" ? s.model.nodes.get(p.tag) : p ? s.model.elements.get(p.tag) : null,
      p?.kind === "node" ? s.run.histories.get(p.tag) : null, governingTag == null ? null : s.run.histories.get(governingTag),
      isLive(s) && app.aggregateWatermark() < s.run.count-1,
      s.run.count > s.run.firstFrame, s.run.status, s.run.envelope, s.model.properties, s.model.sections, s.model.modelId,
      s.modes.active, s.modes.shapes, s.view.resultMode, s.view.colorBy, s.script, s.model.status];
  }, (s) => render(s)));
  // Loads: details for the primary pick, its history once results exist. Ask again when the run
  // or its geometry changes, because a load issued just before a run starts stays "loading".
  cleanups.push(watch(app, (s) => [s.selection.primary, displayGeometry(s), s.run.id, s.run.geometry, s.run.firstFrame,
    s.run.count > s.run.firstFrame], (s) => {
    const p = s.selection.primary, g = displayGeometry(s);
    if (!p || !g) return;
    void app.loadProperties();
    if (p.kind === "node") {
      void app.loadNode(p.tag);
      if (s.run.count > s.run.firstFrame) {void app.loadNodeHistory(p.tag); if(isLive(s))void app.loadEnvelope();}
    } else void app.loadElement(p.tag);
  }));

  cleanups.push(watch(app, (s) => [s.selection.nodes.size + s.selection.elements.size > 1,
    s.run.id, s.run.count > s.run.firstFrame,s.fields.manifest], (s) => {
    if (s.selection.nodes.size + s.selection.elements.size > 1 && s.run.count > s.run.firstFrame) {
      void app.loadEnvelope();
      if (s.fields.manifest.data?.fields.some(f=>f.id==="memberForce" && f.option.envelope)) {
        const expected=s.fields.manifest.data.fields.find(f=>f.id==="memberForce").samples;
        const prior=s.fields.envelopes.get("memberForce")?.data;
        void app.loadFieldLayout("memberForce"); void app.loadFieldEnvelope("memberForce",prior && prior.count<expected);
      }
    }
  }));

  // ---- Commands.
  const reg = (c) => cleanups.push(app.registerCommand(c));
  const hasSel = (s) => s.selection.nodes.size + s.selection.elements.size > 0;
  reg({ id: "inspector.copy", title: "Copy the selection's properties as text", group: "Selection", icon: "copy", enabled: hasSel, run: () => { app.setLayout({ tabs: { right: "inspector" }, collapsed: { right: false } }); copyBtn.el.focus(); copyAll(); } });

  return () => {
    for (const fn of cleanups.reverse()) fn();
    dropFibre();
    grid.destroy();
    root.replaceChildren();
  };
}

export default { id: "inspector", panels: [{ title: "Inspector", slot: "right", mount }] };
