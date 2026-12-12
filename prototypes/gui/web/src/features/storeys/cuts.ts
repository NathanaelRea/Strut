import type { Cut } from "../../contract.js";
import * as ui from "../../ui/index.js";

import {
  coverageLabel,
  address,
  axes,
  button,
  datumLabel,
  editDatum,
  empty,
  h,
  modal,
  number,
  option,
  select,
  units,
} from "./common.js";

import { frameKeys, frameValues, stem, writeCSV, writePNG } from "./export.js";
const names = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
const coordinates = new WeakMap();
function coord(geometry) {
  if (!coordinates.has(geometry))
    coordinates.set(
      geometry,
      new Map(Array.from(geometry.nodeIds, (tag, i) => [tag, geometry.coords.slice(3 * i, 3 * i + 3)])),
    );
  return coordinates.get(geometry);
}

function validPlanePositions(app, axis, group) {
  const geometry = app.currentModel().geometry;
  if (!geometry) return [];
  const coords = coord(geometry),
    scope = app.groupMembership(group)?.elementSet;
  const spans = [];
  for (const e of geometry.elements) {
    if (scope && !scope.has(e.id)) continue;
    const heights = e.nodes.map((n) => coords.get(n)[axis]),
      lo = Math.min(...heights),
      hi = Math.max(...heights);
    if (hi > lo + 1e-6) spans.push([lo, hi]);
  }
  spans.sort((a, b) => a[0] - b[0]);
  const valid = new Set<number>();
  let earlier = 0,
    top = -Infinity;
  for (const [lo] of spans) {
    while (earlier < spans.length && spans[earlier][0] < lo - 1e-6) top = Math.max(top, spans[earlier++][1]);
    if (top <= lo + 1e-6) valid.add(lo);
  }
  return [...valid];
}

function membership(app, definition) {
  const g = app.currentModel().geometry;
  if (!g) return { elements: [], nodes: [], interior: [] };
  const level = app.levels().find((l) => l.id === definition.level);
  const axis = definition.axis ?? app.getState().organization.metadata.data?.verticalAxis ?? 2;
  const position = level?.z ?? definition.coordinate;
  const group = app.groupMembership(definition.group)?.elementSet;
  const explicit = definition.elements && new Set(definition.elements),
    ends = new Set(definition.nodes);
  const coords = coord(g),
    elements = [],
    nodes = new Set(),
    interior = [];
  for (const e of g.elements) {
    if ((group && !group.has(e.id)) || (explicit && !explicit.has(e.id))) continue;
    const z = e.nodes.map((n) => coords.get(n)[axis]);
    if (!explicit && (Math.max(...z) <= position + 1e-6 || Math.min(...z) > position + 1e-6)) continue;
    if (!explicit && Math.min(...z) < position - 1e-6) {
      interior.push(e.id);
      continue;
    }
    const taken = e.nodes.filter((n, i) => (explicit ? ends.has(n) : Math.abs(z[i] - position) <= 1e-6));
    if (taken.length) {
      elements.push(e.id);
      taken.forEach((n) => nodes.add(n));
    }
  }
  return { elements, nodes: [...nodes], interior };
}

function cutForm(app, activate) {
  const levels = app.levels(),
    groups = app.groups(),
    s = app.getState();
  let kind = levels.length ? "level" : "plane",
    group = "",
    level = levels[0]?.id,
    axis = s.organization.metadata.data?.verticalAxis ?? 2;
  const form = h("div", { class: "storeys-form" }),
    fields = h("div"),
    message = h("p", { role: "status" });
  const name = ui.createTextField({ placeholder: "Cut name" }),
    z = ui.createTextField({ value: "0" });
  const groupPick = select(
    [option("", "Whole model"), ...groups.map((g) => option(g.id, g.name || g.id))],
    group,
    (v) => {
      group = v;
      preflight();
    },
    "Group",
  );
  const row = (label, field) => h("p", {}, h("label", {}, label, " ", field.el));
  let submit;
  function preflight() {
    const valid = validate();
    if (submit) submit.disabled = !valid;
    return valid;
  }
  function validate() {
    if (kind === "selection") {
      if (
        s.selection.nodes.size &&
        s.selection.elements.size &&
        !app
          .currentModel()
          .geometry.elements.some(
            (e) => s.selection.elements.has(e.id) && e.nodes.some((tag) => s.selection.nodes.has(tag)),
          )
      ) {
        message.textContent = "Choose a node on one of the selected elements.";
        return false;
      }
      message.textContent = s.selection.elements.size ? "" : "Select at least one element.";
      return s.selection.elements.size > 0;
    }
    if (kind === "plane" && (!z.value().trim() || !Number.isFinite(Number(z.value())))) {
      message.textContent = "Enter a finite plane coordinate.";
      return false;
    }
    const def = kind === "level" ? { level, group } : { axis, coordinate: Number(z.value()), group };
    const m = membership(app, def);
    message.replaceChildren("Cut at nodes and element ends · " + m.elements.length + " elements");
    if (m.interior?.length) message.append(" · crosses " + m.interior.length + " element interiors");
    if (kind === "plane" && (!m.elements.length || m.interior?.length)) {
      const positions = validPlanePositions(app, axis, group).sort(
        (a, b) => Math.abs(a - def.coordinate) - Math.abs(b - def.coordinate),
      );
      for (const pos of positions.slice(0, 2)) {
        message.append(
          button("Use " + pos, () => {
            z.update({ value: String(pos) });
            preflight();
          }),
        );
      }
    }
    return m.elements.length > 0 && !m.interior?.length;
  }
  z.input.addEventListener("input", preflight);
  function render() {
    fields.replaceChildren();
    if (kind === "selection")
      fields.append(
        h(
          "p",
          {},
          s.selection.elements.size +
            " selected elements · " +
            (s.selection.nodes.size || "all connected") +
            " nodes",
        ),
      );
    else {
      if (groups.length) fields.append(row("Scope", groupPick));
      else fields.append(h("p", {}, "No groups defined. The cut spans the whole model."));
      if (!levels.length) fields.append(h("p", {}, "No levels defined. Choose a plane or a selection."));
      if (kind === "level")
        fields.append(
          row(
            "Level",
            select(
              levels.map((l) => option(l.id, l.name || l.id)),
              level,
              (v) => {
                level = v;
                preflight();
              },
              "Level",
            ),
          ),
        );
      else
        fields.append(
          row(
            "Normal",
            select(
              axes.map((a, i) => option(i, a)),
              axis,
              (v) => {
                axis = Number(v);
                preflight();
              },
              "Plane axis",
            ),
          ),
          row("Coordinate", z),
        );
    }
    preflight();
  }
  form.append(
    row(
      "Definition",
      ui.createSegmented({
        options: [
          ...(levels.length ? [option("level", "Level")] : []),
          option("plane", "Plane"),
          option("selection", "Selection"),
        ],
        value: kind,
        onChange: (v) => {
          kind = v;
          render();
        },
      }),
    ),
    fields,
    row("Name", name),
    message,
  );
  render();
  const dialog = modal("Add section cut", form, [
    { label: "Cancel" },
    {
      label: "Add cut",
      variant: "primary",
      onClick: (close) => {
        let cut;
        if (kind === "selection") cut = app.addCutFromSelection(name.value().trim() || undefined);
        else {
          const coordinate = Number(z.value());
          if (kind === "plane" && (!z.value().trim() || !Number.isFinite(coordinate))) {
            message.textContent = "Enter a finite plane coordinate.";
            return;
          }
          const def: Cut & { level?: string } = kind === "level" ? { level } : { axis, coordinate };
          if (group) def.group = group;
          if (!preflight()) return;
          cut = app.addCut(
            name.value().trim() ||
              (kind === "level"
                ? levels.find((l) => l.id === level)?.name || level
                : axes[axis] + " = " + coordinate),
            def,
          );
        }
        if (!cut) {
          message.textContent = "Select at least one element in the model.";
          return;
        }
        activate(cut);
        close();
      },
    },
  ]);
  submit = dialog.el.querySelector(".ui-dialog-actions button:last-child");
  preflight();
}

function describe(app, cut) {
  const d = cut.definition;
  if (d.elements) return d.elements.length + " selected elements";
  const level = app.levels().find((l) => l.id === d.level);
  const group = app.groups().find((g) => g.id === d.group);
  return (
    (group?.name || group?.id || "Whole model") +
    " · " +
    (level?.name || level?.id || axes[d.axis] + " = " + number(app, d.coordinate))
  );
}

function catalog(app, all, activate) {
  const hasForces = app
    .getState()
    .fields.manifest.data?.fields.some((f) => f.id === "elementForce" && f.option?.history);
  const grid = ui.createDataGrid({
    rows: [],
    rowKey: (c) => c.id,
    columns: [
      { key: "name", title: "Cut", width: 140 },
      { key: "definition", title: "Definition", width: 205 },
      { key: "datum", title: "Moment datum", width: 180 },
      { key: "force", title: "Fx, Fy, Fz " + units(app).force, width: 180 },
      { key: "moment", title: "Mx, My, Mz", unit: units(app).moment, width: 210 },
      { key: "coverage", title: "Coverage", caption: "Force history", width: 200 },
    ],
    onActivate: (row) => {
      activate(row);
      dialog.close();
    },
  });
  grid.el.style.height = "240px";
  const dialog = ui.createDialog({
    title: "Saved section cuts",
    width: 900,
    body: grid.el,
    onClose: () => {
      off();
      grid.destroy();
      dialog.destroy();
    },
  });
  const update = () => {
    grid.update({
      rows: all.map((c) => {
        const r = app.cutResultant(c.id);
        const row = r?.value;
        const display = (values) => values?.map((f) => number(app, f)).join(", ") ?? "—";
        return {
          ...c,
          definition: describe(app, c),
          datum: datumLabel(r?.reference),
          coverage: coverageLabel(app, "elementForce", r?.coverage),
          force: display(row?.force),
          moment: display(row?.moment),
        };
      }),
    });
  };
  const stop = app.subscribePlayhead(update),
    stopData = app.select((s) => s.engineering.cutHistories, update),
    off = () => {
      stop();
      stopData();
    };
  if (hasForces) for (const c of all) void app.loadCut(c.id);
  update();
  dialog.open();
}

export function cuts(app, host, controls, refresh) {
  const s = app.getState(),
    all = s.engineering.cuts.filter((c) => c.path === (s.run.path ?? s.script?.path));
  const cut = all.find((c) => c.id === s.view.activeCutId) ?? all[0];
  const activate = (c) => {
    app.setView({ activeCutId: c?.id ?? null });
    refresh();
  };
  const widgets = [],
    actions: Record<string, () => void> = { add: () => cutForm(app, activate) };
  controls.append(button("Add cut", actions.add, { icon: "plus" }));
  if (!cut) {
    host.append(empty("No section cuts", "Add a plane, a level cut, or a sum of selected element forces."));
    return { ...actions, update() {}, destroy() {} };
  }
  if (s.view.activeCutId !== cut.id) activate(cut);
  const pick = select(
    all.map((c) => option(c.id, c.name)),
    cut.id,
    (id) => activate(all.find((c) => c.id === id)),
    "Active section cut",
  );
  widgets.push(pick);
  actions.list = () => catalog(app, all, activate);
  controls.append(pick.el, button("List", actions.list));
  actions.rename = () => {
    const field = ui.createTextField({ value: cut.name });
    modal("Rename section cut", field.el, [
      { label: "Cancel" },
      {
        label: "Rename",
        onClick: (close) => {
          app.renameCut(cut.id, field.value());
          close();
        },
      },
    ]);
  };
  actions.remove = () => {
    app.removeCut(cut.id);
    activate(all.find((c) => c.id !== cut.id));
  };
  controls.append(button("Rename", actions.rename), button("Remove", actions.remove));
  if (
    s.fields.manifest.data &&
    !s.fields.manifest.data.fields.some((f) => f.id === "elementForce" && f.option?.history)
  ) {
    host.append(empty(cut.name, app.fieldAvailability("elementForce").reason, true, app));
    return {
      ...actions,
      active: () => pick.el.click(),
      update() {},
      destroy() {
        pick.destroy();
      },
    };
  }
  const def = cut.definition,
    members = membership(app, def),
    level = app.levels().find((l) => l.id === def.level);
  const geom = app.currentModel().geometry;
  const side = def.elements
    ? "Global end forces at selected nodes"
    : "Global end forces on the plane from elements on its positive side";
  const definition = describe(app, cut);
  const reference = () => app.cutResultant(cut.id)?.reference ?? def.reference;
  const datum = () => datumLabel(reference());
  function details() {
    const count = members.elements.length;
    const list = ui.createVirtualList({
      count: count + members.nodes.length,
      rowHeight: 22,
      renderRow: (el, i) => {
        const isElement = i < count,
          tag = isElement ? members.elements[i] : members.nodes[i - count];
        el.replaceChildren(
          button(
            (isElement ? "Element " : "Node ") + tag,
            () => app.setSelection({ kind: isElement ? "element" : "node", tag }),
            { variant: "ghost" },
          ),
        );
      },
    });
    list.el.style.height = "200px";
    const dialog = ui.createDialog({
      title: cut.name,
      body: h(
        "div",
        {},
        h("p", {}, definition),
        h("p", {}, side),
        h(
          "p",
          {},
          "Global moments are the sum of end moments and the moment of each nodal force about (" +
            reference().point.map(fmt).join(", ") +
            ").",
        ),
        h("strong", {}, count + " elements · " + members.nodes.length + " nodes"),
        list.el,
      ),
      onClose: () => {
        list.destroy();
        dialog.destroy();
      },
    });
    dialog.open();
  }
  const about = () => editDatum(reference(), (ref) => app.setCutReference(cut.id, ref));
  actions.method = details;
  actions.point = about;
  const bar = h("div", { class: "storeys-note" }),
    table = h("table", {}),
    plot = h("div", { class: "storeys-history" }),
    check = h("span"),
    stamp = h("span");
  const grid = h("div", { class: "storeys-cut-grid" }, table, plot);
  host.append(bar, grid);
  const comp = select(
    [...names.map((n, i) => option(i, n)), option(6, "All forces"), option(7, "All moments")],
    0,
    (v) => {
      component = Number(v);
      build();
    },
    "History component",
  );
  widgets.push(comp);
  const chart = ui.createChart({
    legend: false,
    onCursor: (x) => app.seekFrame(Math.round(x) + app.getState().run.firstFrame - 1),
  });
  widgets.push(chart);
  plot.append(chart.el);
  controls.append(comp.el);
  actions.component = () => comp.el.click();
  actions.active = () => pick.el.click();
  let history,
    component = 0,
    byFrame = new Map(),
    currentCells = [],
    values = [],
    times = [],
    statusText,
    prevMode;
  let reactionEpoch = 0,
    requestedSamples;
  const fmt = (v) => number(app, v),
    displayFrame = (i) => app.frameAddress(i)?.frame;
  const reactionInfo =
    level && !def.group && geom && s.fields.manifest.data?.fields.find((f) => f.id === "supportReaction");
  const supportOffsets = new Map();
  if (reactionInfo) {
    const vertical = s.organization.metadata.data.verticalAxis;
    geom.nodeIds.forEach((tag, i) => supportOffsets.set(tag, geom.coords[3 * i + vertical]));
  }
  let totals,
    reactionLabel = "",
    checkedHistory,
    reactionNotice = "";
  async function prepareEquilibrium() {
    if (!reactionInfo || !history?.rows.length || checkedHistory === history) return;
    const epoch = ++reactionEpoch;
    checkedHistory = history;
    totals = null;
    reactionNotice = "Reading support reactions…";
    if (reactionInfo.option?.groups?.length || reactionInfo.option?.elements?.length) {
      reactionNotice = "Reaction capture is scoped to a group.";
      return;
    }
    const layout = (await app.loadFieldLayout("supportReaction"))?.data;
    if (epoch !== reactionEpoch) return;
    if (!layout) {
      reactionNotice = "Support reactions unavailable.";
      return;
    }
    const isBase =
      layout.entities.length > 0 &&
      layout.entities.every((e) => Math.abs(supportOffsets.get(e.id) - level.z) <= 1e-6);
    const supports = layout.entities.filter((e) => isBase || supportOffsets.get(e.id) > level.z + 1e-6);
    if (!supports.length) {
      reactionNotice = "No support reactions above this level.";
      cursor();
      return;
    }
    reactionLabel = isBase ? "Base reactions" : "Reactions above";
    const sums = new Map<number, { values: number[]; count: number }>(
      history.rows.map((row) => [row.frame, { values: Array(6).fill(0), count: 0 }]),
    );
    const xyz = coord(geom),
      origin = reference().point;
    for (const e of supports) {
      const result = (await app.loadFieldHistory("supportReaction", e.id))?.data;
      if (epoch !== reactionEpoch) return;
      if (!result) {
        reactionNotice = app.fieldAvailability("supportReaction").reason;
        cursor();
        return;
      }
      const offsets = names.map((key) => e.components.indexOf(key));
      const arm = xyz.get(e.id).map((v, j) => v - origin[j]);
      result.frames.forEach((frame, i) => {
        const total = sums.get(frame);
        if (!total) return;
        const v = offsets.map((j) => (j < 0 ? 0 : result.values[i * result.width + j]));
        for (let j = 0; j < 3; j++) {
          total.values[j] += v[j];
          total.values[j + 3] +=
            v[j + 3] + arm[(j + 1) % 3] * v[(j + 2) % 3] - arm[(j + 2) % 3] * v[(j + 1) % 3];
        }
        total.count++;
      });
    }
    totals = new Map([...sums].filter(([, r]) => r.count === supports.length).map(([f, r]) => [f, r.values]));
    reactionNotice = "";
    cursor();
  }
  function build() {
    values = [];
    times = [];
    byFrame = new Map();
    const rows = history?.rows ?? [],
      u = units(app);
    grid.hidden = !rows.length;
    const extremes = history?.extremes ?? {};
    rows.forEach((r, i) => {
      values.push([...r.force, ...r.moment]);
      byFrame.set(r.frame, i);
    });
    times = rows.map((r) => displayFrame(r.frame));
    currentCells = [];
    table.replaceChildren(
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          ["Global", "Step", "Minimum", "Maximum"].map((n, i) =>
            h(
              "th",
              { title: i < 2 ? n : n + " value and governing frame" },
              n,
              i >= 2 && h("small", {}, "value · frame"),
            ),
          ),
        ),
      ),
    );
    const jump = (v, f, ref) =>
      Number.isFinite(v)
        ? button(
            number(app, v, ref) + " · " + displayFrame(f),
            () => {
              app.setSelection(members.elements.map((tag) => ({ kind: "element", tag })));
              app.seekFrame(f);
            },
            { variant: "ghost" },
          )
        : "—";
    const body = h("tbody", {});
    table.append(body);
    names.forEach((name, i) => {
      const cell = h("td", {}),
        e = extremes[name];
      const scale = Math.max(Math.abs(e?.min?.value || 0), Math.abs(e?.max?.value || 0));
      currentCells.push({ cell, scale });
      body.append(
        h(
          "tr",
          {},
          h("th", {}, name + " " + (i < 3 ? u.force : u.moment + " · " + datum())),
          cell,
          h("td", {}, jump(e?.min?.value, e?.min?.frame, scale)),
          h("td", {}, jump(e?.max?.value, e?.max?.frame, scale)),
        ),
      );
    });
    const indices = component === 6 ? [0, 1, 2] : component === 7 ? [3, 4, 5] : [component];
    chart.update({
      legend: indices.length > 1,
      xLabel: "Frame",
      yLabel:
        (names[component] ?? (component === 6 ? "Force" : "Moment")) +
        (indices[0] >= 3 ? " · " + datum() : ""),
      yUnit: indices[0] < 3 ? u.force : u.moment,
      holdKey: [component, datum(), JSON.stringify(app.getState().view.units)].join("|"),
      series: rows.length
        ? indices.map((j) => ({ id: names[j], name: names[j], x: times, y: values.map((v) => v[j]) }))
        : [],
    });
    bar.replaceChildren(
      button(definition + " · " + members.elements.length + " elements", details),
      button(datum(), about),
      check,
      stamp,
      h("span", {}, statusText || ""),
    );
    if (!history?.valueAt(app.getPlayhead().frame)) {
      const { fix } = app.fieldAvailability("elementForce");
      if (fix) bar.append(button("Configure recording…", () => app.requestCapture(fix)));
    }
    cursor();
  }
  function cursor() {
    // Follow the frame on screen (shownFrame), not the one still buffering, so the cut cursor
    // tracks the model during playback instead of running ahead of it.
    const head = app.getPlayhead(),
      first = app.getState().run.firstFrame,
      at = head.shownFrame >= first ? head.shownFrame : head.frame,
      i = byFrame.get(at);
    const coverage = history?.coverage ?? app.fieldCoverage("elementForce");
    const resultLabel = coverageLabel(app, "elementForce", coverage);
    const historyLabel = coverageLabel(app, "elementForce");
    const basis =
      coverage.interval > 1
        ? "Thinned extrema"
        : coverage.frames === coverage.total
          ? "All-step extrema"
          : "Extrema";
    stamp.textContent = history?.rows.length
      ? address(app, at) +
        " · " +
        basis +
        " · " +
        resultLabel +
        (historyLabel === resultLabel ? "" : " · History · " + historyLabel)
      : "";
    currentCells.forEach(({ cell, scale }, j) => (cell.textContent = number(app, values[i]?.[j], scale)));
    chart.setCursor(displayFrame(at));
    const sum = totals?.get(at),
      row = values[i];
    if (level && !def.group && !reactionInfo) {
      const availability = app.fieldAvailability("supportReaction");
      check.textContent = availability.reason;
      if (availability.fix)
        check.append(button("Configure recording…", () => app.requestCapture(availability.fix)));
      return;
    }
    const indices = component === 6 ? [0, 1, 2] : component === 7 ? [3, 4, 5] : [component];
    check.textContent =
      sum && row
        ? indices
            .map(
              (j) =>
                names[j] +
                " " +
                fmt(row[j]) +
                " · " +
                reactionLabel +
                " " +
                fmt(sum[j]) +
                " · Δ " +
                fmt(row[j] - sum[j]) +
                " " +
                (j < 3 ? units(app).force : units(app).moment + " " + datum()),
            )
            .join(" / ")
        : reactionNotice;
  }
  function update() {
    const state = app.getState(),
      resource = app.cutResultant(cut.id);
    // Keep the last history while a refresh of it loads, so live runs do not blank the table.
    const data = resource?.data ?? (resource?.status === "loading" ? history : undefined);
    const field = state.fields.manifest.data?.fields.find((f) => f.id === "elementForce");
    if (state.run.id && field?.count && requestedSamples !== field.count && resource?.status !== "loading") {
      requestedSamples = field.count;
      if (!resource?.data || resource.data?.rows.length !== field.count) void app.loadCut(cut.id, !!resource);
    }
    let text = "";
    const availability = app.fieldAvailability("elementForce");
    if (availability.status !== "captured" && !resource?.value) text = availability.reason;
    else if (resource?.unsupported) text = "Unavailable with this engine";
    else if (resource?.error) text = resource.error;
    else if (!state.run.id) text = "No run";
    else if (!data) text = field?.option.history ? "Reading cut history…" : "No global forces captured";
    else if (state.run.outcome !== "completed") text = state.run.outcome ?? state.run.status;
    if (history !== data || text !== statusText || prevMode !== state.view.resultMode) {
      history = data;
      statusText = text;
      prevMode = state.view.resultMode;
      void prepareEquilibrium();
      build();
      table.dataset.mode = prevMode;
    } else cursor();
  }
  const extra = () => ({
    fields: ["elementForce"],
    cut: cut.name,
    "resultant coverage": coverageLabel(app, "elementForce", history?.coverage),
    "force history": coverageLabel(app, "elementForce"),
    definition: cut.definition,
    scope: definition,
    datum: datum(),
    axes: "global",
    "sampled frames": [displayFrame(history?.rows?.[0]?.frame), displayFrame(history?.rows?.at(-1)?.frame)],
    samples: history?.rows?.length,
  });
  actions.csv = () =>
    history?.rows?.length &&
    writeCSV(app, stem(app, cut.name + "-" + reference().mode + "-" + reference().point.join("_")), extra(), [
      [
        ...frameKeys,
        ...names.map((n, i) => n + " " + (i < 3 ? units(app).force : units(app).moment)),
        "Datum",
        "About X",
        "About Y",
        "About Z",
      ],
      ...(history?.rows ?? []).map((r) => [
        ...frameValues(app, r.frame),
        ...[...r.force, ...r.moment].map((v) => Number(v.toPrecision(7))),
        reference().mode,
        ...reference().point,
      ]),
    ]);
  actions.png = async () => {
    if (!history?.rows?.length) return;
    const filename = stem(app, cut.name + "-" + reference().mode + "-" + reference().point.join("_")),
      header = app.exportHeader(extra());
    const image = await createImageBitmap(await chart.toPNG({ scale: 2 }));
    writePNG(image, filename, header);
    image.close();
  };
  return {
    ...actions,
    pngUnavailable: () => (history?.rows?.length ? undefined : "No retained cut history"),
    update,
    destroy() {
      reactionEpoch++;
      widgets.forEach((w) => w.destroy());
    },
  };
}
