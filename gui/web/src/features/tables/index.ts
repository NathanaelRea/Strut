import type { Feature } from "../registry.js";
type TableColumn = {
  key: string;
  title: string;
  width?: number;
  numeric?: boolean | "int";
  get: (index: number) => number | string;
  unit?: string;
  format?: (value: number | string) => string;
  tip?: string;
  compare?: (a: string, b: string) => number;
  result?: boolean;
};

// Tables: nodes (coordinates, fixity, displacement at the playhead or from the envelope) and
// elements (type, nodes, length). Rows are geometry indices, so 50,000 rows cost one Int32 each;
// the kit grid renders only the visible rows. Per playhead tick the table repaints the visible
// rows and nothing else; sorting or filtering by a result happens once, at a stated frame.
import * as ui from "../../ui/index.js";
import { displayGeometry, isLive } from "../../state/app.js";
import { typeCounts, nodeElements } from "../../state/derived.js";
import { arrangementFor, readWorkspace } from "../../state/workspace.js";
import { detectDomains, capabilities } from "../../state/adaptive.js";
import { displacementProfile } from "./profile.js";
import { compile } from "./query.js";

const { h } = ui;
const DOF = ["ux", "uy", "uz", "rx", "ry", "rz"];
const RESULT_KEYS = new Set(["ux", "uy", "uz", "mag"]);
const float32 = (v) => (v == null || !Number.isFinite(v) ? v : Number(v.toPrecision(9)));
let instance = null;

function mount(root, app) {
  function fieldsReady() {
    const s = app.getState();
    if (!s.run.id || s.modes.active != null) return true;
    if (!app.runFieldsReady()) return false;
    if (s.fields.manifest.unsupported) return true;
    if (!s.fields.manifest.data) return false;
    const field = tab === "nodes" ? "nodeRotation" : tab === "elements" ? elementField(s) : "supportReaction";
    const info = s.fields.manifest.data.fields.find((item) => item.id === field);
    if (!info || !info.samples || !(source === "envelope" ? info.option.envelope : info.option.history))
      return true;
    return (
      !!s.fields.layouts.get(field)?.data && (source !== "envelope" || !!s.fields.envelopes.get(field)?.data)
    );
  }
  const cellTip = (event) => {
    const cell = (event.target as Element).closest<HTMLElement>("[role=gridcell], [role=columnheader]");
    if (cell)
      cell.title = cell.matches("[role=columnheader]")
        ? [...cell.children]
            .map((el) => el.textContent.trim())
            .filter(Boolean)
            .join(" ")
        : cell.textContent.trim();
  };
  root.addEventListener("pointerover", cellTip);
  root.classList.add("tables-panel");
  const d = ui.disposer();
  const prefs = () => app.getState().layout.tables ?? {};
  const savePrefs = (patch) => app.setLayout({ tables: { ...prefs(), ...patch } });
  let tab = ["elements", "supports"].includes(prefs().tab) ? prefs().tab : "nodes";
  let source = app.getState().view.resultMode === "envelope" ? "envelope" : "playhead";
  let g = null,
    derived = null,
    disp = null,
    dispFrame = -1,
    env = null,
    head = app.getPlayhead();
  let lastSearchCount = null;
  let filterText = "",
    filterTimer = null,
    hover = null,
    selfSelect = false;
  const views = { nodes: makeView("nodes"), elements: makeView("elements"), supports: makeView("supports") };

  // Number formats are closures over mutable formatters so a new peak or digit setting repaints
  // the visible rows without rebuilding columns or order.
  let fmtCoord = ui.fixedFormatter({ digits: 4, ref: 1 }),
    fmtDisp = fmtCoord,
    fmtLen = fmtCoord;
  const show = (f) => (v) => (v == null || Number.isNaN(v) ? "–" : f(v));

  // ---- toolbar
  const tabSeg = ui.createSegmented({
    size: "sm",
    label: "Table",
    value: tab,
    options: [
      { value: "nodes", label: "Nodes", icon: "node" },
      { value: "elements", label: "Elements", icon: "element" },
      { value: "supports", label: "Supports", icon: "support" },
    ],
    onChange: (v) => setTab(v),
  });
  const sourceSeg = ui.createSegmented({
    size: "sm",
    label: "Results",
    value: source,
    options: [
      {
        value: "playhead",
        label: "At playhead",
        title: "Displacements at the current frame; they update as the playhead moves",
      },
      {
        value: "envelope",
        label: "Envelope",
        title: "Peak absolute displacement per node over the run so far",
      },
    ],
    onChange: (v) => setSource(v),
  });
  let selectedOnly = false;
  const selectedFilter = ui.createToggleButton({
    label: "Selected only",
    size: "sm",
    pressed: false,
    onChange: (on) => {
      selectedOnly = on;
      applyFilter();
    },
  });
  const filters = new Map();
  const search = ui.createSearchField({
    placeholder: "Filter: 1656, 10-20, |u| > 0.01, fixed",
    width: 280,
    onInput: (v) => {
      filterText = v;
      clearTimeout(filterTimer);
      filterTimer = setTimeout(() => applyFilter(), 120);
    },
  });
  ui.setTip(
    search.el,
    "Tags (1656), ranges (100-200), conditions on any numeric column (|u| > 0.01, z >= 30, length < 2), " +
      "words: fixed, free, or an element type (beam). node=1656 lists the elements on a node. Combine terms with AND. Use group=id, level=id, or type=beam. Quote names with spaces.",
  );
  let captureFix = null;
  const capture = ui.createButton({
    label: "Capture…",
    size: "sm",
    variant: "quiet",
    onClick: () => captureFix && app.requestCapture(captureFix),
  });
  capture.el.hidden = true;
  const scope = { group: null, level: null, type: null };
  function chooseScope(kind) {
    const choices =
      kind === "group"
        ? app.groups()
        : kind === "level"
          ? app.levels()
          : g
            ? typeCounts(g).map(([type]) => ({ id: type, name: type }))
            : [];
    const chooser = ui.createCommandPalette({
      placeholder: "Filter by " + kind + "…",
      commands: [
        { id: "", title: "All " + (kind === "type" ? "types" : kind + "s") },
        ...choices.map((item) => ({
          id: item.id,
          title: item.name ?? item.id,
          detail: item.parent ?? item.id,
        })),
      ],
      onRun: (item) => {
        scope[kind] = item.id || null;
        applyFilter();
      },
      onClose: () => chooser.destroy(),
    });
    chooser.open();
  }
  const scopeMenu = ui.createMenuButton({
    label: "Scope",
    icon: "filter",
    size: "sm",
    items: [
      { id: "group", label: "Filter by group…" },
      { id: "level", label: "Filter by level…" },
      { id: "type", label: "Filter by element type…" },
      { type: "separator" },
      { id: "clear", label: "Clear scope filters" },
    ],
    onSelect: ({ id }) => {
      if (id !== "clear") return chooseScope(id);
      scope.group = scope.level = scope.type = null;
      applyFilter();
    },
  });
  const countEl = h("span", { class: "tables-count" });
  const noteEl = h("span", { class: "tables-note" });
  const profile = ui.createIconButton({
    icon: "chart",
    label: "Displacement profile of filtered nodes",
    size: "sm",
    onClick: () => {
      const s = app.getState();
      if (!disp || !g || source !== "playhead" || s.modes.active != null || app.resultSuspension()) return;
      const vertical = Math.min(g.ndm - 1, s.organization.metadata.data?.verticalAxis ?? g.ndm - 1);
      const { preset } = arrangementFor(readWorkspace(s.layout), s.script?.path).arrangement;
      const soil =
        preset === "geotechnical" ||
        (preset === "automatic" && detectDomains(capabilities(s)).includes("geotechnical"));
      displacementProfile(
        g,
        views.nodes.rows,
        disp,
        frameLabel(s),
        s.view.units.length,
        s.view.digits,
        vertical,
        soil ? vertical : 0,
      );
    },
  });
  const copyBtn = ui.createIconButton({
    icon: "copy",
    label: "Copy selected rows (tab-separated)",
    shortcut: "Mod+C",
    size: "sm",
    onClick: () => copySelection(),
  });
  const exportMenu = ui.createMenuButton({
    label: "Export",
    icon: "download",
    size: "sm",
    items: [],
    onSelect: (it) => exportCSV(it.id),
  });
  const resortBtn = ui.createButton({
    label: "Re-sort here",
    icon: "rerun",
    size: "sm",
    variant: "quiet",
    title: "Sort and filter again with the results at the current frame",
    onClick: () => applyFilter(),
  });
  resortBtn.el.hidden = true;
  const reveal = ui.createButton({
    label: "Selection outside filter · Reveal",
    size: "sm",
    onClick: () => {
      filterText = "";
      Object.assign(scope, { group: null, level: null, type: null });
      search.update({ value: "" });
      applyFilter();
      views[tab].grid?.scrollToRow(app.getState().selection.primary?.tag, "center");
    },
  });
  reveal.el.hidden = true;
  const toolbar = ui.createToolbar({
    label: "Tables",
    items: [
      tabSeg,
      sourceSeg,
      { type: "separator" },
      search,
      scopeMenu,
      selectedFilter,
      countEl,
      noteEl,
      reveal,
      capture,
      resortBtn,
      { type: "spacer" },
      profile,
      copyBtn,
      exportMenu,
    ],
  });
  const stage = h("div", { class: "tables-stage" }, views.nodes.el, views.elements.el, views.supports.el);
  const stateEl = h("div", { class: "tables-state", hidden: true });
  root.append(toolbar.el, stage, stateEl);
  // Panel-scoped shortcut: Ctrl+F inside the panel focuses the row filter.
  d.on(root, "keydown", (e) => {
    if (!ui.matchShortcut(e, "Mod+F")) return;
    e.preventDefault();
    search.focus();
    search.input.select();
  });

  // ---- views: one grid each, kept alive so scroll and sort survive switching
  function makeView(kind) {
    const v = {
      kind,
      field: undefined as string | undefined,
      grid: null,
      el: h("div", { class: "tables-view" }),
      all: null,
      filtered: null,
      rows: [],
      sort: null,
      sortFrame: null,
      filterFrame: null,
      query: null,
      columns: [],
    };
    return v;
  }
  function nodeColumns(s) {
    const u = s.view.units.length || undefined;
    const env = source === "envelope";
    const cols: TableColumn[] = [
      { key: "tag", title: "Node", width: 76, numeric: "int", get: (i) => g.nodeIds[i] },
      {
        key: "x",
        title: "x",
        unit: u,
        width: 92,
        numeric: true,
        get: (i) => g.coords[3 * i],
        format: show((v) => fmtCoord(v)),
      },
      {
        key: "y",
        title: "y",
        unit: u,
        width: 92,
        numeric: true,
        get: (i) => g.coords[3 * i + 1],
        format: show((v) => fmtCoord(v)),
      },
    ];
    if (g.ndm === 3)
      cols.push({
        key: "z",
        title: "z",
        unit: u,
        width: 92,
        numeric: true,
        get: (i) => g.coords[3 * i + 2],
        format: show((v) => fmtCoord(v)),
      });
    cols.push({
      key: "fix",
      title: "Fixity",
      width: 104,
      get: (i) => derived.fixity[i] ?? "",
      tip: "Restrained DOFs, 1 = fixed, in DOF order",
      compare: (a, b) => (a < b ? -1 : a > b ? 1 : 0),
    });
    const comps = g.ndm === 3 ? [0, 1, 2] : [0, 1];
    for (const k of comps)
      cols.push({
        key: DOF[k],
        title: env ? `|${DOF[k]}| max` : DOF[k],
        unit: u,
        width: 104,
        numeric: true,
        get: (i) => result(i, k),
        format: show((v) => fmtDisp(v)),
        tip: env ? "Envelope: peak absolute value over the run" : "At the playhead frame",
      });
    cols.push({
      key: "mag",
      title: env ? "|u| max" : "|u|",
      unit: u,
      width: 104,
      numeric: true,
      get: (i) => result(i, 3),
      format: show((v) => fmtDisp(v)),
    });
    if (s.modes.active != null) {
      cols.splice(cols.findIndex((c) => c.key === "ux"));
      const field = app.screenField(),
        shape = field.source === "mode" ? field.disp : null;
      for (const k of comps)
        cols.push({
          key: "phi" + k,
          title: "φ" + "xyz"[k],
          numeric: true,
          width: 96,
          get: (i) => shape?.[3 * i + k],
          format: show((v) => ui.formatNumber(v, { digits: s.view.digits })),
        });
    } else if (s.fields.manifest.data?.fields.some((f) => f.id === "nodeRotation"))
      cols.push(...forceColumns(s, "nodeRotation"));
    return cols;
  }
  function elementField(s) {
    const p = s.selection.primary,
      element = p?.kind === "element" && g?.elements[derived.elementIndex.get(p.tag)];
    return /shell|plate|mitc/i.test(element?.type ?? g?.elements[0]?.type) ||
      (s.view.viewportScalar === "shell" && s.view.colorMode === "result")
      ? "shellStress"
      : "memberForce";
  }
  const layoutComponents = new WeakMap();
  function forceColumns(s, field) {
    const member = field === "memberForce",
      envelope = source === "envelope";
    const layout = s.fields.layouts.get(field)?.data;
    const shell = field === "shellStress",
      rotation = field === "nodeRotation";
    if ((shell || rotation) && layout && !layoutComponents.has(layout)) {
      const names = new Set();
      for (const entity of layout.byId.values()) for (const name of entity.components) names.add(name);
      layoutComponents.set(layout, [...names]);
    }
    const components =
      shell || rotation
        ? (layoutComponents.get(layout) ?? [])
        : member
          ? ["i", "j"].flatMap((end) =>
              (g.ndm === 3 ? ["N", "Vy", "Vz", "T", "My", "Mz"] : ["N", "Vy", "Mz"]).map(
                (c) => end + ":" + c,
              ),
            )
          : g.ndm === 3
            ? ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
            : ["Fx", "Fy", "Mz"];
    const scales = new WeakMap();
    function columnScale(component, extreme) {
      const fields = app.getState().fields;
      const data = extreme
        ? fields.envelopes.get(field)?.data?.[extreme]
        : app.fieldCache.get(field, rotation ? dispFrame : head.frame);
      if (!data) return 0;
      let scale = scales.get(data);
      if (!scale) {
        scale = new Map();
        scales.set(data, scale);
        for (const entity of fields.layouts.get(field)?.data?.byId.values() ?? [])
          entity.components.forEach((name, k) => {
            const value = Math.abs(data[entity.offset + k]);
            if (Number.isFinite(value)) scale.set(name, Math.max(scale.get(name) ?? 0, value));
          });
      }
      return scale.get(component) ?? 0;
    }
    return components.flatMap((component) => {
      const sign = component.startsWith("i:") ? -1 : 1;
      const moment = /(^|:)[mt]/i.test(component);
      const unit = ui.formatUnit(
        rotation ? "rotation" : shell ? (moment ? "force" : "forcePerLength") : moment ? "moment" : "force",
        s.view.units,
      );
      function read(i, extreme, when) {
        const st = app.getState().fields,
          entity = st.layouts.get(field)?.data?.byId.get(member || shell ? g.elements[i].id : g.nodeIds[i]);
        const k = entity?.components.findIndex((c) => c.toLowerCase() === component.toLowerCase());
        if (k == null || k < 0) return null;
        const offset = entity.offset + k;
        if (!extreme) {
          if (rotation) return app.nodeRotation(g.nodeIds[i], dispFrame)?.[component] ?? null;
          const value = app.fieldCache.get(field, head.frame)?.[offset];
          return value == null ? null : value * sign;
        }
        const env = st.envelopes.get(field)?.data;
        if (!env) return null;
        const key = sign < 0 ? (extreme === "min" ? "max" : "min") : extreme;
        if (!Number.isFinite(env[key][offset])) return null;
        if (when === "frame") return env[key + "Frames"][offset];
        return when ? app.frameAddress(env[key + "Frames"][offset])?.label : sign * env[key][offset];
      }
      return (envelope ? ["min", "max"] : [""]).flatMap((extreme) => {
        const title = [shell ? "IP " + component.replace(":", " · ") : component, extreme]
          .filter(Boolean)
          .join(" ");
        return [
          {
            key: title,
            title,
            unit,
            numeric: true,
            result: true,
            width: 96,
            get: (i) => read(i, extreme, false),
            format: show((v) =>
              ui.formatNumber(v, {
                digits: app.getState().view.digits,
                ref: columnScale(component, extreme),
              }),
            ),
            tip:
              title +
              " · " +
              (member
                ? "Positive-face local section forces"
                : rotation
                  ? "Nodal rotation"
                  : shell
                    ? "Shell resultant at the indicated integration point"
                    : "Global support reaction"),
          },
          ...(extreme
            ? [
                {
                  key: title + " frame",
                  title: title + " frame",
                  width: 180,
                  get: (i) => read(i, extreme, true),
                  frame: (i) => read(i, extreme, "frame"),
                  tip: "Select the entity and go to this extreme",
                },
              ]
            : []),
        ];
      });
    });
  }
  function prepareResults() {
    const s = app.getState();
    if (!g || !s.run.id || s.run.count <= s.run.firstFrame || !visible()) return;
    const field = tab === "elements" ? elementField(s) : tab === "nodes" ? "nodeRotation" : "supportReaction";
    const at = tab === "nodes" ? dispFrame : head.frame,
      current = tab;
    void app
      .loadFields()
      .then((res) => {
        const info = res?.data?.fields.find((f) => f.id === field);
        if (!info || !(source === "envelope" ? info.option.envelope : info.option.history)) return;
        const prior = app.getState().fields.envelopes.get(field)?.data;
        if (source === "envelope" && prior && prior.count < info.samples)
          return app.loadFieldEnvelope(field, true);
        return app.prepareField(field, at);
      })
      .then(() => {
        if (tab === current && (tab === "nodes" ? dispFrame : head.frame) === at) {
          views[current].grid?.refresh();
          paintMeta();
        }
      });
  }
  function elementColumns(s) {
    const u = s.view.units.length || undefined;
    const field = elementField(s);
    return [
      { key: "tag", title: "Element", width: 84, numeric: "int", get: (i) => g.elements[i].id },
      { key: "type", title: "Type", width: 180, get: (i) => g.elements[i].type },
      {
        key: "nodes",
        title: "Nodes",
        width: 220,
        get: (i) => g.elements[i].nodes.join(" "),
        sortable: false,
      },
      ...(field === "shellStress"
        ? []
        : [
            {
              key: "length",
              title: "Length",
              unit: u,
              width: 104,
              numeric: true,
              get: (i) => lengthOf(i),
              format: show((v) => fmtLen(v)),
              tip: "Distance between the two end nodes; blank for elements with more than two nodes",
            },
          ]),
      ...forceColumns(s, field),
    ];
  }
  function result(i, k) {
    if (source === "envelope") return env ? env[4 * i + k] : null;
    if (!disp) return null;
    if (k < 3) return disp[3 * i + k];
    return Math.hypot(disp[3 * i], disp[3 * i + 1], disp[3 * i + 2]);
  }
  function lengthOf(i) {
    const v = derived.lengths[i];
    return Number.isNaN(v) ? null : v;
  }

  // ---- geometry-derived data, computed once per geometry
  function derive(geom) {
    const index = new Map<number, number>(geom.nodeIds.map((t, i) => [t, i]));
    let ndf = 0;
    for (const f of geom.fixed) for (const dof of f.dofs) ndf = Math.max(ndf, dof);
    ndf = Math.max(ndf, geom.ndm === 3 ? 6 : 3);
    const fixity = new Array(geom.nodeIds.length);
    for (const f of geom.fixed) {
      const i = index.get(f.node);
      if (i == null) continue;
      const flags = new Array(ndf).fill("0");
      for (const dof of f.dofs) if (dof >= 1 && dof <= ndf) flags[dof - 1] = "1";
      fixity[i] = flags.join(" ");
    }
    const lengths = new Float64Array(geom.elements.length).fill(NaN);
    geom.elements.forEach((e, k) => {
      if (e.nodes.length !== 2) return;
      const a = index.get(e.nodes[0]),
        b = index.get(e.nodes[1]);
      if (a == null || b == null) return;
      const c = geom.coords;
      lengths[k] = Math.hypot(c[3 * a] - c[3 * b], c[3 * a + 1] - c[3 * b + 1], c[3 * a + 2] - c[3 * b + 2]);
    });
    let minCoord = Infinity,
      maxLen = 0;
    for (const v of geom.coords) if (v !== 0) minCoord = Math.min(minCoord, Math.abs(v));
    for (const v of lengths) if (v > maxLen) maxLen = v;
    const elementIndex = new Map(geom.elements.map((e, k) => [e.id, k]));
    return {
      index,
      fixity,
      lengths,
      minCoord: Number.isFinite(minCoord) ? minCoord : 1,
      maxLen,
      elementIndex,
    };
  }

  function onGeometry(s) {
    const next = displayGeometry(s);
    if (next === g) return;
    g = next;
    if (!g) scope.group = scope.level = scope.type = null;
    derived = g ? derive(g) : null;
    disp = null;
    dispFrame = -1;
    env = null;
    for (const v of Object.values(views)) {
      v.all = null;
      v.sort = null;
      v.sortFrame = null;
      v.filterFrame = null;
    }
    // Rows are geometry indices read through g: drop them with it.
    if (!g) {
      for (const v of Object.values(views)) {
        v.rows = [];
        v.grid?.update({ rows: [] });
      }
      paintState(s);
      return;
    }
    views.nodes.all = Int32Array.from({ length: g.nodeIds.length }, (_, i) => i);
    views.supports.all = Int32Array.from(new Set(g.fixed.map((f) => derived.index.get(f.node))));
    views.elements.all = Int32Array.from({ length: g.elements.length }, (_, i) => i);
    formats(s);
    for (const v of Object.values(views)) build(v, s);
    readFrame(true);
    applyFilter();
    paintState(s);
  }
  function formats(s) {
    const digits = s.view.digits;
    fmtCoord = ui.fixedFormatter({ digits, ref: derived.minCoord });
    fmtLen = ui.fixedFormatter({ digits, ref: derived?.maxLen || 1 });
    const envPeak = s.run.envelope.data ? peakOf(s.run.envelope.data) : 0;
    fmtDisp = ui.fixedFormatter({
      digits,
      ref: (source === "envelope" ? envPeak : s.run.peak) || envPeak || 1,
    });
  }
  const envPeaks = new WeakMap();
  function peakOf(data) {
    if (!envPeaks.has(data)) {
      let m = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > m) m = data[i];
      envPeaks.set(data, m);
    }
    return envPeaks.get(data);
  }

  function build(v, s) {
    if (v.kind === "elements") v.field = elementField(s);
    v.columns =
      v.kind === "supports"
        ? [nodeColumns(s)[0], ...forceColumns(s, "supportReaction")]
        : v.kind !== "elements"
          ? nodeColumns(s)
          : elementColumns(s);
    const kind = v.kind !== "elements" ? "node" : "element";
    const selection = v.kind !== "elements" ? s.selection.nodes : s.selection.elements;
    const empty = ui.createEmptyState({
      compact: true,
      icon: "filter",
      title: "No rows match the filter",
      help: "Edit or clear the filter.",
    });
    if (!v.grid) {
      const tagOf = (i) => (v.kind !== "elements" ? g.nodeIds[i] : g.elements[i].id);
      v.grid = ui.createDataGrid({
        columns: v.columns,
        rows: [],
        sortRows: false,
        linked: true,
        label: v.kind !== "elements" ? "Nodes" : "Elements",
        rowKey: tagOf,
        selected: selection,
        empty: empty.el,
        onSort: (sort) => {
          v.sort = sort;
          applyOrder(v);
        },
        onSelect: (keys) => {
          selfSelect = true;
          try {
            app.setSelection(
              keys.map((tag) => ({ kind, tag })),
              "replace",
            );
          } finally {
            selfSelect = false;
          }
        },
        onHover: (i) => app.setHover(i == null ? null : { kind, tag: tagOf(i) }),
        onActivate: (i) => app.setSelection({ kind, tag: tagOf(i) }),
      });
      v.el.append(v.grid.el);
      d.on(v.el, "click", (event) => {
        const cell = (event.target as Element).closest("[role=gridcell]"),
          row = cell?.parentElement;
        if (!row) return;
        const column = v.columns[Array.prototype.indexOf.call(row.children, cell)];
        if (!column?.frame) return;
        const i = v.rows[Number(row.getAttribute("aria-rowindex")) - 2],
          at = column.frame(i);
        if (Number.isInteger(at)) {
          app.setSelection({ kind, tag: tagOf(i) });
          app.seekFrame(at);
        }
      });
    } else v.grid.update({ columns: v.columns, rows: [], sort: null, selected: selection });
    v.sort = null;
  }

  // ---- filter and sort
  function fieldsFor(v) {
    const f: Record<string, (index: number) => unknown> = {};
    for (const c of v.columns) if (c.numeric) f[c.key.toLowerCase().replaceAll(" ", "_")] = (i) => c.get(i);
    f.tag = v.columns[0].get;
    if (v.kind !== "elements") {
      f.node = f.tag;
      f.u = f.mag;
    } else {
      f.element = f.tag;
      f.n = (i) => g.elements[i].nodes.length;
    }
    return f;
  }
  function wordsFor(v) {
    if (v.kind !== "elements")
      return (w) =>
        w === "fixed" || w === "supported"
          ? (i) => derived.fixity[i] != null
          : w === "free"
            ? (i) => derived.fixity[i] == null
            : null;
    return (w) => (i) => g.elements[i].type.toLowerCase().includes(w);
  }
  function applyFilter() {
    if (!g) return;
    const terms = Object.entries(scope)
      .filter(([, v]) => v != null)
      .map(([k, v]) => k + '="' + v + '"');
    scopeMenu.update({ label: terms.length ? "Scope (" + terms.length + ")" : "Scope" });
    const s = app.getState();
    for (const v of Object.values(views)) {
      if (!v.all) continue;
      const local = v.kind === tab ? { filterText, selectedOnly, scope } : (filters.get(v.kind) ?? {});
      const scopes = [];
      const remaining = [
        local.filterText ?? "",
        ...Object.entries(local.scope ?? {})
          .filter(([, value]) => value != null)
          .map(([key, value]) => key + '="' + value + '"'),
      ]
        .join(" ")
        .replace(/\b(group|level|type)=(?:"([^"]+)"|([^\s]+))/gi, (_, kind, quoted, bare) => {
          const value = (quoted ?? bare).toLowerCase(),
            element = v.kind === "elements";
          if (kind.toLowerCase() === "type") {
            if (element) scopes.push((i) => g.elements[i].type.toLowerCase().includes(value));
            else {
              const adjacency = nodeElements(g);
              scopes.push((i) =>
                (adjacency.get(g.nodeIds[i]) ?? []).some((tag) =>
                  g.elements[derived.elementIndex.get(tag)]?.type.toLowerCase().includes(value),
                ),
              );
            }
          } else {
            const level = kind.toLowerCase() === "level";
            const item = (level ? app.levels() : app.groups()).find((x) =>
              [x.id, x.name].some((n) => n?.toLowerCase() === value),
            );
            const m = item && app.groupMembership(item);
            scopes.push(
              (i) =>
                !!m &&
                (element
                  ? level
                    ? g.elements[i].nodes.some((tag) => m.nodeSet.has(tag))
                    : m.elementSet.has(g.elements[i].id)
                  : m.nodeSet.has(g.nodeIds[i])),
            );
          }
          return "";
        });
      const q = compile(remaining, {
        fields: fieldsFor(v),
        words: wordsFor(v),
        nodeOf: v.kind === "elements" ? (tag) => (i) => g.elements[i].nodes.includes(tag) : null,
      });
      v.query = q;
      v.filterFrame =
        q.test &&
        [...q.fields].some(
          (k) =>
            RESULT_KEYS.has(k) ||
            v.columns.some((c) => c.result && c.key.toLowerCase().replaceAll(" ", "_") === k),
        )
          ? frameLabel(s)
          : null;
      if (!q.test) v.filtered = v.all;
      else {
        const out = [];
        for (const i of v.all) if (q.test(i)) out.push(i);
        v.filtered = Int32Array.from(out);
      }
      if (scopes.length) v.filtered = v.filtered.filter((i) => scopes.every((test) => test(i)));
      if (local.selectedOnly) {
        const keys = new Set(selectionKeys(v, s));
        v.filtered = Array.from(v.filtered).filter((i) => keys.has(v.columns[0].get(i)));
      }
      applyOrder(v);
    }
    paintMeta();
  }
  function applyOrder(v) {
    const s = app.getState();
    const base = v.filtered ?? v.all;
    let rows = Array.from(base);
    const c = v.sort && v.columns.find((x) => x.key === v.sort.key);
    v.sortFrame = null;
    if (c) {
      const dir = v.sort.dir === "desc" ? -1 : 1;
      if (c.numeric) {
        const vals = new Float64Array(rows.length);
        rows.forEach((i, k) => {
          const x = c.get(i);
          vals[k] = x == null || Number.isNaN(x) ? NaN : x;
        });
        const idx = Int32Array.from({ length: rows.length }, (_, k) => k);
        idx.sort((a, b) => {
          const x = vals[a],
            y = vals[b];
          if (Number.isNaN(x)) return Number.isNaN(y) ? a - b : 1;
          if (Number.isNaN(y)) return -1;
          return (x - y) * dir || a - b;
        });
        rows = Array.from(idx, (k) => rows[k]);
        if (RESULT_KEYS.has(c.key) || c.result) v.sortFrame = frameLabel(s);
      } else {
        // Rank the distinct values once (few: types, fixity patterns), then sort integers.
        const vals = rows.map((i) => String(c.get(i) ?? ""));
        const distinct = [...new Set(vals)].sort(
          c.compare ?? ((a, b) => a.localeCompare(b, undefined, { numeric: true })),
        );
        const rankOf = new Map(distinct.map((x, r) => [x, r]));
        const ranks = Int32Array.from(vals, (x) => rankOf.get(x));
        const idx = Int32Array.from({ length: rows.length }, (_, k) => k);
        idx.sort((a, b) => (ranks[a] - ranks[b]) * dir || a - b);
        rows = Array.from(idx, (k) => rows[k]);
      }
    }
    v.rows = rows;
    v.grid.update({ rows });
    const sel = selectionKeys(v, s);
    if (sel.length) v.grid.select(sel);
    if (tab === v.kind) exportMenu.update({ items: exportItems() });
    paintMeta();
  }
  function frameLabel(s) {
    if (source === "envelope") return `envelope over ${ui.formatInt(s.run.count - s.run.firstFrame)} frames`;
    if (tab !== "nodes") return app.frameAddress(head.frame)?.label ?? "no frame";
    if (dispFrame < 0) return "no frame";
    const address = app.frameAddress(dispFrame);
    return address ? "frame " + address.frame + " · " + address.label : "no frame";
  }
  const selectionKeys = (v, s) => [...(v.kind !== "elements" ? s.selection.nodes : s.selection.elements)];

  // ---- results: per tick, only the visible rows repaint
  function visible() {
    return root.isConnected && root.clientHeight > 0 && g;
  }
  function readFrame(force) {
    if (!g) return;
    const s = app.getState();
    if (source === "envelope") {
      const data = s.run.envelope.data;
      const next = data && data.length === 4 * g.nodeIds.length ? data : null;
      if (next !== env || force) {
        env = next;
        formats(s);
        if (tab === "nodes") views.nodes.grid?.refresh();
      }
      return;
    }
    const frame = head?.shownFrame ?? -1;
    if (!force && frame === dispFrame) return;
    const data = frame >= 0 ? app.frameCache.get(frame) : null;
    dispFrame = data && data.length === g.coords.length ? frame : -1;
    disp = dispFrame >= 0 ? data : null;
    if (tab === "nodes" && dispFrame >= 0) prepareResults();
    if (tab === "nodes" && visible()) views.nodes.grid?.refresh();
    paintMeta();
  }

  // ---- meta line: counts, the frame results are shown at, and stale sort or filter
  function paintMeta() {
    profile.el.hidden =
      tab !== "nodes" ||
      source !== "playhead" ||
      !disp ||
      app.getState().modes.active != null ||
      !!app.resultSuspension();
    profile.update({ disabled: !views.nodes.rows.length });
    const v = views[tab];
    const s = app.getState();
    sourceSeg.el.hidden = tab === "nodes" && s.modes.active != null;
    capture.el.hidden = true;
    if (!v.all) {
      reveal.el.hidden = true;
      countEl.textContent = "";
      noteEl.textContent = "";
      return;
    }
    const n = v.all.length,
      k = v.rows.length;
    const count = k === n ? `${ui.formatInt(n)} rows` : `${ui.formatInt(k)} of ${ui.formatInt(n)}`;
    if (countEl.textContent !== count) countEl.textContent = count;
    const pick = s.selection.primary;
    reveal.el.hidden = !(
      k < n &&
      pick?.kind === (tab === "elements" ? "element" : "node") &&
      !v.rows.includes((tab === "elements" ? derived.elementIndex : derived.index).get(pick.tag))
    );
    const searchCount = k === n ? null : `${ui.formatInt(k)} of ${ui.formatInt(n)}`;
    if (searchCount !== lastSearchCount) {
      lastSearchCount = searchCount;
      search.update({ count: searchCount });
    }
    search.el.classList.toggle("is-invalid", !!v.query?.error);
    const parts = [];
    if (tab === "nodes" && s.run.id && s.modes.active == null) {
      const ids = ["nodeDisplacement", "nodeRotation"];
      for (const id of ids) {
        const coverage = app.fieldAvailability(id)?.coverage;
        if (
          s.fields.manifest.data?.fields.some((f) => f.id === id) &&
          coverage &&
          coverage.frames < coverage.total
        )
          parts.push(app.fieldLabel(id) + " from " + coverage.frames + " of " + coverage.total + " frames");
      }
    }
    if (tab !== "nodes" && s.fields.manifest.status === "ready") {
      const info = s.fields.manifest.data?.fields.find(
        (f) => f.id === (tab === "elements" ? elementField(s) : "supportReaction"),
      );
      const availability = app.fieldAvailability(
        tab === "elements" ? elementField(s) : "supportReaction",
        tab === "elements" ? s.selection.primary?.tag : undefined,
      );
      if (source !== "envelope" && info?.option.history && availability.status !== "thinned") {
        const coverage = app.fieldCoverage(info.id);
        if (coverage.frames < coverage.total)
          parts.push(
            app.fieldLabel(info.id) + " from " + coverage.frames + " of " + coverage.total + " frames",
          );
      }
      if (
        source === "envelope" &&
        info?.option.envelope &&
        ["captured", "thinned"].includes(availability.status)
      ) {
        const coverage = app.fieldCoverage(info.id, true);
        parts.push("Envelope from " + coverage.frames + " of " + coverage.total + " frames");
      } else if (
        !info ||
        !(source === "envelope" ? info.option.envelope : info.option.history) ||
        availability.status !== "captured"
      ) {
        parts.push(availability.reason);
        captureFix = availability.fix;
        capture.el.hidden = !captureFix || !!s.metaError || isLive(s);
      } else if (source !== "envelope") parts.push(frameLabel(s));
    }
    if (v.query?.error) parts.push(v.query.error);
    else {
      if (tab === "nodes") {
        if (s.modes.active != null)
          parts.push("Mode " + s.modes.active + " · engine normalisation · dimensionless");
        else if (!s.run.id) parts.push("No run: result columns are empty");
        else if (source === "envelope")
          parts.push(
            s.run.envelope.unsupported
              ? "Envelope not available with this engine"
              : s.run.envelope.status === "loading" && !env
                ? "Loading envelope…"
                : env
                  ? `Envelope over ${ui.formatInt(s.run.count - s.run.firstFrame)} frames${isLive(s) ? " so far" : ""}`
                  : "",
          );
        else
          parts.push(
            dispFrame >= 0
              ? `At ${frameLabel(s)}`
              : s.run.count > s.run.firstFrame
                ? "Loading frame…"
                : "No frames yet",
          );
      }
      if (tab !== "nodes")
        parts.push(
          tab === "elements"
            ? elementField(s) === "shellStress"
              ? "Shell resultants · local axes · integration points"
              : "Local positive-face forces · i end negated"
            : "Global reactions",
        );
      if (v.sortFrame && v.sortFrame !== frameLabel(s)) parts.push(`sorted at ${v.sortFrame}`);
      if (v.filterFrame && v.filterFrame !== frameLabel(s)) parts.push(`filtered at ${v.filterFrame}`);
    }
    const text = parts.filter(Boolean).join(" · ");
    if (noteEl.textContent !== text) noteEl.title = noteEl.textContent = text;
    noteEl.classList.toggle("is-error", !!v.query?.error);
    const stale =
      (v.sortFrame && v.sortFrame !== frameLabel(s)) || (v.filterFrame && v.filterFrame !== frameLabel(s));
    resortBtn.el.hidden = !stale;
  }

  // ---- tab and source
  function setTab(next) {
    if (next !== tab) {
      clearTimeout(filterTimer);
      filters.set(tab, { filterText, scope: { ...scope }, selectedOnly });
      const saved = filters.get(next);
      filterText = saved?.filterText ?? "";
      selectedOnly = saved?.selectedOnly ?? false;
      Object.assign(scope, { group: null, level: null, type: null }, saved?.scope);
      selectedFilter.update({ pressed: selectedOnly });
      search.update({ value: filterText });
    }
    const changed = tab !== next;
    tab = next;
    if (changed) applyFilter();
    tabSeg.update({ value: next });
    views.nodes.el.hidden = next !== "nodes";
    views.elements.el.hidden = next !== "elements";
    views.supports.el.hidden = next !== "supports";
    prepareResults();
    savePrefs({ tab: next });
    exportMenu.update({ items: exportItems() });
    if (next === "nodes") readFrame(true);
    paintState(app.getState());
    paintMeta();
    requestAnimationFrame(() => views[tab].grid?.refresh());
  }
  function setSource(next) {
    source = next;
    const mode = next === "envelope" ? "envelope" : "step";
    if (app.getState().view.resultMode !== mode) app.setResultMode(mode);
    sourceSeg.update({ value: next });
    savePrefs({ source: next });
    const s = app.getState();
    if (next === "envelope" && s.run.count > s.run.firstFrame) void app.loadEnvelope();
    if (g) {
      formats(s);
      for (const v of Object.values(views)) build(v, s);
      prepareResults();
    }
    readFrame(true);
    applyFilter();
    paintState(s);
  }

  // ---- export and copy
  function exportItems() {
    const v = views[tab],
      s = app.getState();
    const n = v.all?.length ?? 0,
      k = v.rows.length,
      sel = rowsFor(v, "selected").length;
    return [
      { id: "all", label: `All rows (${ui.formatInt(n)})`, disabled: !n },
      { id: "filtered", label: `Filtered rows (${ui.formatInt(k)})`, disabled: k === n || !k },
      { id: "selected", label: `Selected rows (${ui.formatInt(sel)})`, disabled: !sel },
    ];
  }
  function exportColumns(v) {
    const env = source === "envelope";
    return v.columns.map((c) => {
      const unit = c.unit ? ` (${c.unit})` : "";
      const results = RESULT_KEYS.has(c.key);
      return {
        title: `${c.title}${unit}`,
        get: (i) => (results ? float32(c.get(i)) : c.get(i)),
        results,
        env,
      };
    });
  }
  function rowsFor(v, which) {
    if (which === "all") {
      if (!v.sort) return Array.from(v.all);
      return v.rows.length === v.all.length ? v.rows : Array.from(v.all);
    }
    if (which === "filtered") return v.rows;
    const index = v.kind !== "elements" ? derived?.index : derived?.elementIndex;
    return selectionKeys(v, app.getState())
      .map((tag) => index?.get(tag))
      .filter((i) => i != null && (v.kind !== "supports" || derived.fixity[i] != null));
  }
  async function exportCSV(which = "filtered") {
    const v = views[tab];
    if (!v.all || !fieldsReady()) return;
    const rows = rowsFor(v, which);
    if (!rows.length) {
      ui.showToast({ tone: "info", title: "Nothing to export", message: "No rows in that set." });
      return;
    }
    const s = app.getState();
    const frame = tab === "nodes" ? dispFrame : head.frame;
    const at = !s.run.id
      ? ""
      : source === "envelope"
        ? "-envelope"
        : frame >= 0
          ? `-frame${frame - s.run.firstFrame + 1}`
          : "";
    const cols = exportColumns(v);
    const modal = tab === "nodes" && s.modes.active != null;
    const values = app.exportColumns(modal || source === "envelope" ? null : frame);
    const csvValue = (value) => (value && typeof value === "object" ? JSON.stringify(value) : value);
    for (const [title, value] of Object.entries(values)) cols.push({ title, get: () => csvValue(value) });
    if (tab === "nodes" && source === "envelope" && !modal && s.run.id) {
      const peaks = new Map();
      const geometry = g;
      await app.loadEnvelope();
      const current = () =>
        fieldsReady() &&
        app.getState().modes.active == null &&
        app.getState().run.id === s.run.id &&
        g === geometry &&
        source === "envelope" &&
        tab === "nodes";
      if (!current()) return;
      // Read a short selection by node. For a bulk export, scan each retained frame once.
      const maxima = new Float64Array(rows.length * 4).fill(-1),
        governing = new Int32Array(rows.length * 4).fill(-1);
      function observe(row, x, y, z, frame) {
        const values = [Math.abs(x), Math.abs(y), Math.abs(z), Math.hypot(x, y, z)];
        values.forEach((value, k) => {
          const j = 4 * row + k;
          if (value > maxima[j]) {
            maxima[j] = value;
            governing[j] = frame;
          }
        });
      }
      if (rows.length <= 8) {
        for (const [n, i] of rows.entries()) {
          const extrema = (await app.loadNodeExtremes(g.nodeIds[i], isLive(s)))?.data;
          if (!current()) return;
          if (!extrema) continue;
          const indices =
            extrema.peakAbsFrame ??
            extrema.minFrame.map((at, k) =>
              -extrema.min[k] > extrema.max[k]
                ? at
                : -extrema.min[k] < extrema.max[k]
                  ? extrema.maxFrame[k]
                  : Math.min(at, extrema.maxFrame[k]),
            );
          for (let k = 0; k < 4; k++) {
            maxima[4 * n + k] = k === 3 ? extrema.peakMagnitude : Math.max(-extrema.min[k], extrema.max[k]);
            governing[4 * n + k] = k === 3 ? extrema.peakMagnitudeFrame : indices[k];
          }
        }
      } else {
        for (let frame = s.run.firstFrame; frame < s.run.count; frame++) {
          const data = await app.frameCache.ensure(frame);
          if (!current()) return;
          if (data)
            for (const [n, i] of rows.entries())
              observe(n, data[3 * i], data[3 * i + 1], data[3 * i + 2], frame);
        }
      }
      for (const [n, i] of rows.entries()) {
        peaks.set(
          i,
          [0, 1, 2, 3].map((k) => {
            const j = 4 * n + k;
            return governing[j] >= 0 &&
              Math.abs(maxima[j] - result(i, k)) <= 1e-6 * Math.max(maxima[j], 1e-30)
              ? app.exportColumns(governing[j])
              : null;
          }),
        );
      }
      for (const [k, label] of ["ux", "uy", "uz", "|u|"].entries())
        for (const key of Object.keys(values))
          cols.push({ title: label + " governing " + key, get: (i) => csvValue(peaks.get(i)?.[k]?.[key]) });
    }
    if (source === "envelope" && !modal)
      for (const c of v.columns.filter((c) => c.frame)) {
        for (const key of Object.keys(values))
          cols.push({
            title: c.title.replace(/ frame$/, "") + " governing " + key,
            get: (i) => csvValue(app.exportColumns(c.frame(i))[key]),
          });
      }
    const fields = modal
      ? []
      : tab === "nodes"
        ? ["nodeDisplacement", ...(v.columns.some((c) => c.result) ? ["nodeRotation"] : [])]
        : [tab === "elements" ? elementField(s) : "supportReaction"];
    const suffix = tab + (modal ? "-mode" + s.modes.active : at) + (which === "all" ? "" : "-" + which);
    ui.download(
      app.exportStem(suffix) + ".csv",
      [
        ...app.exportHeader({
          fields,
          ...(source === "envelope" &&
            !modal && {
              "envelope coverage": Object.fromEntries(fields.map((id) => [id, app.fieldCoverage(id, true)])),
            }),
          "result mode": modal ? "mode " + s.modes.active : source,
        }),
        ui.toCSV(rows, cols),
      ].join("\n"),
    );
  }
  function copySelection() {
    const v = views[tab];
    if (!v.all || !fieldsReady()) return;
    const rows = rowsFor(v, "selected");
    if (!rows.length) {
      ui.showToast({
        tone: "info",
        title: "No rows selected",
        message: "Select rows (Shift or Ctrl for ranges) first.",
      });
      return;
    }
    const cols = exportColumns(v);
    const text = [
      cols.map((c) => c.title).join("\t"),
      ...rows.map((i) =>
        cols
          .map((c) => {
            const x = c.get(i);
            return x == null || Number.isNaN(x) ? "" : String(x);
          })
          .join("\t"),
      ),
    ].join("\n");
    ui.copyText(text);
    ui.showToast({
      tone: "completed",
      title: `Copied ${ui.formatInt(rows.length)} row${rows.length === 1 ? "" : "s"}`,
      message: "Tab-separated, with a header row.",
      timeout: 2500,
    });
  }

  // ---- states
  function paintState(s) {
    let state = null;
    if (!s.script && !s.run.id)
      state = {
        icon: "table",
        title: "No script open",
        help: "Open a script to list its nodes and elements.",
        action: s.metaError
          ? undefined
          : { label: "Open script…", icon: "folder-open", onClick: () => app.runCommand("app.open") },
      };
    else if (s.model.status === "loading" && !g) state = "loading";
    else if (s.model.status === "error" && !g)
      state = {
        icon: "error",
        tone: "failed",
        title: "The model could not be opened",
        help: s.model.error ?? "",
      };
    else if (!g)
      state = {
        icon: "table",
        title: "No model for this run yet",
        help: "The tables fill in once the run reports its geometry.",
      };
    if (s.run.id && !fieldsReady()) state = { icon: "table", title: "Loading recorded fields…" };
    exportMenu.update({ disabled: !fieldsReady() });
    copyBtn.update({ disabled: !fieldsReady() });
    stage.hidden = !!state;
    stateEl.hidden = !state;
    if (state === "loading")
      ui.clear(stateEl, ui.createSkeleton({ rows: 6, columns: [0.12, 0.18, 0.18, 0.18, 0.14] }).el);
    else if (state) ui.clear(stateEl, ui.createEmptyState(state).el);
  }

  // ---- selection and hover from elsewhere
  function onSelection(sel, s) {
    if (!g) return;
    if (views.elements.field !== elementField(s)) {
      build(views.elements, s);
      applyFilter();
    }
    if (selectedOnly) applyFilter();
    if (
      !selfSelect &&
      sel.primary &&
      !(
        tab === "supports" &&
        sel.primary.kind === "node" &&
        derived.fixity[derived.index.get(sel.primary.tag)]
      )
    )
      setTab(sel.primary.kind === "node" ? "nodes" : "elements");
    for (const v of Object.values(views)) {
      if (!v.grid) continue;
      const keys = selectionKeys(v, s);
      const p = sel.primary;
      const own = p?.kind === (v.kind !== "elements" ? "node" : "element");
      // A selection made elsewhere moves the keyboard cursor and the Shift-range anchor to its primary.
      v.grid.select(keys, { cursor: !selfSelect && own ? p.tag : undefined });
      if (!selfSelect && own) v.grid.scrollToRow(p.tag, "nearest");
    }
    exportMenu.update({ items: exportItems() });
  }
  function onHover(pick) {
    const before = hover;
    hover = pick;
    if (!g) return;
    if (before?.kind === pick?.kind && before?.tag === pick?.tag) return;
    for (const v of Object.values(views))
      v.grid?.update({
        hovered: pick?.kind === (v.kind !== "elements" ? "node" : "element") ? pick.tag : null,
      });
  }

  // ---- subscriptions
  d.add(
    app.select(fieldsReady, (ready, s) => {
      if (ready && g) {
        for (const v of Object.values(views)) build(v, s);
        applyFilter();
        prepareResults();
      }
      paintState(s);
    }),
  );
  d.add(
    app.select(
      (s) => s.view.resultMode,
      (mode) => {
        const next = mode === "envelope" ? "envelope" : "playhead";
        if (source !== next) setSource(next);
      },
    ),
  );
  d.add(
    app.select(
      (s) => displayGeometry(s),
      (_, s) => onGeometry(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.metaError,
      (_, s) => {
        paintState(s);
        paintMeta();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.model.status,
      (_, s) => paintState(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.script,
      (_, s) => paintState(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.selection.nodes,
      (_, s) => onSelection(s.selection, s),
    ),
  );
  d.add(
    app.select(
      (s) => s.selection.elements,
      (_, s) => onSelection(s.selection, s),
    ),
  );
  d.add(
    app.select(
      (s) => s.selection.hover,
      (pick) => onHover(pick),
    ),
  );
  d.add(
    app.select(
      (s) => s.view.digits,
      (_, s) => {
        if (g) {
          formats(s);
          views[tab].grid?.refresh();
        }
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.view.units,
      (_, s) => {
        if (g) {
          for (const v of Object.values(views)) build(v, s);
          applyFilter();
        }
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.peak,
      (_, s) => {
        if (g && source === "playhead") {
          formats(s);
          if (visible()) views.nodes.grid?.refresh();
        }
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.view.viewportScalar,
      (quantity, s) => {
        if (!g) return;
        build(views.elements, s);
        applyFilter();
        if (quantity === "shell") setTab("elements");
      },
    ),
  );
  for (const selector of [(s) => s.fields.layouts, (s) => s.modes.active, (s) => s.modes.shapes])
    d.add(
      app.select(selector, (_, s) => {
        if (!g) return;
        for (const v of Object.values(views)) build(v, s);
        applyFilter();
        prepareResults();
      }),
    );
  d.add(
    app.select(
      (s) => s.fields.manifest.data,
      () => prepareResults(),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.status,
      () => prepareResults(),
    ),
  );
  d.add(
    app.select(
      (s) => s.run.envelope,
      (_, s) => {
        if (source === "envelope") {
          readFrame(true);
          paintMeta();
        }
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.id,
      () => {
        disp = null;
        dispFrame = -1;
        readFrame(true);
        paintMeta();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.count > s.run.firstFrame,
      (has, s) => {
        if (has && source === "envelope") void app.loadEnvelope();
        paintMeta();
      },
    ),
  );
  d.add(
    app.subscribePlayhead((hd) => {
      const changed = hd.frame !== head.frame;
      head = hd;
      if (changed && source === "playhead") prepareResults();
      if (source === "playhead" && tab === "nodes") readFrame(false);
    }),
  );
  // A selection made while the tab was hidden is scrolled into view when the tab shows.
  let shown = false;
  const showObserver = new ResizeObserver(() => {
    const now = root.clientHeight > 0;
    if (now && !shown && g) {
      const p = app.getState().selection.primary,
        v = views[tab];
      if (p && p.kind === (tab === "nodes" ? "node" : "element"))
        requestAnimationFrame(() => v.grid?.scrollToRow(p.tag, "center"));
    }
    if (now && !shown) prepareResults();
    shown = now;
  });
  showObserver.observe(root);
  d.add(() => showObserver.disconnect());
  // Once requested, the state refreshes the envelope by itself while a run is live.
  d.add(() => clearTimeout(filterTimer));
  setTab(tab);
  paintState(app.getState());

  instance = {
    focus: () => views[tab].grid?.focus(),
    setTab,
    setSource,
    source: () => source,
    exportCSV,
    copySelection,
    chooseScope,
    focusFilter: () => search.el.querySelector("input")?.focus(),
  };
  return () => {
    root.removeEventListener("pointerover", cellTip);
    instance = null;
    d.run();
    for (const v of Object.values(views)) v.grid?.destroy();
    toolbar.destroy();
    root.replaceChildren();
  };
}

function withPanel(app, fn) {
  app.runCommand("focus.tables");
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
  const hasModel = (s) => !!displayGeometry(s);
  return [
    {
      id: "tables.nodes",
      title: "Show node table",
      group: "Tables",
      enabled: hasModel,
      run: () => withPanel(app, (t) => t.setTab("nodes")),
    },
    {
      id: "tables.elements",
      title: "Show element table",
      group: "Tables",
      enabled: hasModel,
      run: () => withPanel(app, (t) => t.setTab("elements")),
    },
    {
      id: "tables.supports",
      title: "Show support reactions table",
      group: "Tables",
      enabled: hasModel,
      run: () => withPanel(app, (t) => t.setTab("supports")),
    },
    ...["group", "level", "type"].map((kind) => ({
      id: "tables.filter-" + kind,
      title: "Filter table by " + kind + "…",
      group: "Tables",
      enabled: hasModel,
      run: () => withPanel(app, (t) => t.chooseScope(kind)),
    })),
    {
      id: "tables.filter",
      title: "Filter table rows",
      group: "Tables",
      enabled: hasModel,
      run: () => withPanel(app, (t) => t.focusFilter()),
    },
    {
      id: "tables.results-source",
      title: "Tables: switch results between playhead and envelope",
      group: "Tables",
      enabled: hasModel,
      run: () =>
        withPanel(app, (t) => {
          t.setSource(t.source() === "envelope" ? "playhead" : "envelope");
        }),
    },
    {
      id: "tables.export",
      title: "Export table rows as CSV",
      group: "Tables",
      enabled: hasModel,
      run: () => withPanel(app, (t) => t.exportCSV("filtered")),
    },
    {
      id: "tables.export-selected",
      title: "Export selected table rows as CSV",
      group: "Tables",
      enabled: (s) => hasModel(s) && s.selection.nodes.size + s.selection.elements.size > 0,
      run: () => withPanel(app, (t) => t.exportCSV("selected")),
    },
    {
      id: "tables.copy",
      title: "Copy selected table rows",
      group: "Tables",
      enabled: (s) => hasModel(s) && s.selection.nodes.size + s.selection.elements.size > 0,
      run: () => withPanel(app, (t) => t.copySelection()),
    },
  ];
}

export default {
  id: "tables",
  panels: [{ title: "Tables", slot: "bottom", mount }],
  commands,
} satisfies Feature;
