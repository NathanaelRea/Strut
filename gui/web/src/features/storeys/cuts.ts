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

import { frameKeys, frameValues, stem, writePNG } from "./export.js";
import {
  classifyPlane,
  isShell,
  WALL_COMPONENTS,
  wallForces,
  wallFrame,
  wallPanels,
} from "../../state/resultants.js";
import { planeFields, planeLabel, WALL_NOTE, MEAN_NOTE } from "./plane-form.js";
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
  if (!g) return { elements: [], nodes: [], interior: [], crossings: [], points: [] };
  const group = app.groupMembership(definition.group)?.elementSet;
  if (definition.plane) {
    const c = classifyPlane(g, definition.plane, group, definition.tolerance ?? 1e-6);
    const members = c.crossings.filter((x) => x.member || x.recovered);
    return {
      elements: [...c.ends, ...members.map((x) => x.element)],
      nodes: c.nodes,
      interior: c.unsupported.map((x) => x.element),
      crossings: c.crossings,
      points: c.points,
    };
  }
  const level = app.levels().find((l) => l.id === definition.level);
  const axis = definition.axis ?? app.getState().organization.metadata.data?.verticalAxis ?? 2;
  const position = level?.z ?? definition.coordinate;
  const explicit = definition.elements && new Set(definition.elements),
    ends = new Set(definition.nodes);
  const coords = coord(g),
    elements = [],
    nodes = new Set<number>(),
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
  return {
    elements,
    nodes: [...nodes],
    interior,
    crossings: [],
    points: [...nodes].map((n) => coords.get(n)),
  };
}

/** The cut normal for wall axes: the plane normal, the level/plane axis, or the vertical. */
function cutNormal(app, definition) {
  if (definition.plane) return definition.plane.normal;
  const axis = definition.elements
    ? (app.getState().organization.metadata.data?.verticalAxis ?? 2)
    : (definition.axis ?? app.getState().organization.metadata.data?.verticalAxis ?? 2);
  return [0, 1, 2].map((k) => (k === axis ? 1 : 0));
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
  let submit, dialog;
  const g = app.currentModel().geometry;
  const centre = g?.coords?.length
    ? [0, 1, 2].map((k) => {
        let lo = Infinity,
          hi = -Infinity;
        for (let i = k; i < g.coords.length; i += 3)
          ((lo = Math.min(lo, g.coords[i])), (hi = Math.max(hi, g.coords[i])));
        return (lo + hi) / 2;
      })
    : [0, 0, 0];
  const drawCommand = s.commands.has("viewport.drawCut") ? "viewport.drawCut" : null;
  const general = planeFields(
    { normal: [0, 1, 2].map((k) => (k === axis ? 1 : 0)), point: centre },
    () => preflight(),
    drawCommand
      ? () => {
          dialog?.close();
          void app.runCommand(drawCommand);
        }
      : undefined,
  );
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
    if (kind === "general") {
      const plane = general.value();
      if (!plane) {
        message.textContent = "Enter a nonzero normal and a point, three finite numbers each.";
        return false;
      }
      const m = membership(app, { plane, group });
      const members = m.crossings.filter((c) => c.member).length;
      const estimated = m.crossings.filter((c) => c.recovered).length;
      message.replaceChildren(
        m.elements.length -
          members -
          estimated +
          " elements end on the plane · " +
          members +
          " members crossed" +
          (estimated ? " · " + estimated + " estimated intersections" : "") +
          (m.interior.length
            ? " · plane passes through the interior of " +
              m.interior.length +
              " shell or solid elements (first " +
              m.interior[0] +
              "). Enable estimates for planar shells, quads, affine bricks or tetrahedra."
            : ""),
      );
      return m.elements.length > 0 && !m.interior.length;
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
      if (kind === "general") fields.append(general.el);
      else if (kind === "level")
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
          option("general", "Any plane"),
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
  dialog = modal("Add section cut", form, [
    { label: "Cancel" },
    {
      label: "Add cut",
      variant: "primary",
      onClick: (close) => {
        let cut;
        if (kind === "selection") cut = app.addCutFromSelection(name.value().trim() || undefined);
        else if (kind === "general") {
          const plane = general.value();
          if (!plane || !preflight()) return;
          cut = app.addCut(name.value().trim() || planeLabel(plane), group ? { plane, group } : { plane });
        } else {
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
  if (d.plane) {
    const group = app.groups().find((g) => g.id === d.group);
    return (group?.name || group?.id || "Whole model") + " · " + planeLabel(d.plane, (v) => number(app, v));
  }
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
  const byTag = new Map<number, { type: string; nodes: number[] }>(
    (geom?.elements ?? []).map((e) => [e.id, e]),
  );
  const walls = [...members.elements, ...members.interior].some(
    (tag) => byTag.has(tag) && isShell(byTag.get(tag)),
  );
  if (def.plane && !def.plane.continuum && members.interior.length) {
    const plane = { ...def.plane, continuum: "mean" as const };
    if (
      !classifyPlane(geom, plane, app.groupMembership(def.group)?.elementSet, def.tolerance ?? 1e-6)
        .unsupported.length
    )
      controls.append(
        button(
          "Estimate interiors",
          () => activate(app.addCut(cut.name + " · mean stress", { ...def, plane })),
          { title: MEAN_NOTE },
        ),
      );
  }
  const estimated = members.crossings.some((c) => c.recovered);
  const onlyShells = walls && members.elements.every((tag) => byTag.has(tag) && isShell(byTag.get(tag)));
  const panels = walls ? wallPanels(geom, members.elements) : [];
  if (panels.length && (!onlyShells || panels.length > 1)) {
    const makePanel = (tags: number[], index: number) => {
      const name = cut.name + " · Wall " + (index + 1);
      const reference = { mode: "centroid" as const, point: [0, 0, 0] };
      if (def.plane) return app.addCut(name, { plane: { ...def.plane, elements: tags }, reference });
      if (!def.elements) {
        const normal = cutNormal(app, def);
        const point = normal.map((x) => x * (level?.z ?? def.coordinate));
        return app.addCut(name, { plane: { normal, point, elements: tags }, reference });
      }
      const nodes = new Set(tags.flatMap((t) => byTag.get(t).nodes));
      return app.addCut(name, {
        elements: tags,
        nodes: members.nodes.filter((n) => nodes.has(n)),
        reference,
      });
    };
    controls.append(
      button("Wall panels (" + panels.length + ")", () => {
        const body = h(
          "div",
          {},
          h(
            "p",
            {},
            "Create an independent cut for a connected planar wall. Each panel uses its own centroid and axes.",
          ),
        );
        const dialog = modal("Wall panels", body, [{ label: "Close" }]);
        panels.forEach((tags, i) =>
          body.append(
            h(
              "p",
              {},
              button("Wall " + (i + 1) + " · " + tags.length + " shells", () => {
                activate(makePanel(tags, i));
                dialog.close();
              }),
              "  E" + tags.slice(0, 4).join(", E") + (tags.length > 4 ? " …" : ""),
            ),
          ),
        );
      }),
    );
  }
  const candidate = onlyShells && panels.length === 1 ? wallFrame(members.points, cutNormal(app, def)) : null;
  const wall = candidate && candidate.straightness < 1e-5 ? candidate : null;
  // Columns: six global components, then wall components when the cut passes through a wall.
  const series = [
    ...names.map((name, i) => ({ name, kind: i < 3 ? "force" : "moment", title: "Global " + name })),
    ...(wall ? WALL_COMPONENTS.map((c) => ({ name: c.name, kind: c.kind, title: c.title })) : []),
  ];
  const indicesOf = (c) =>
    c === 6 ? [0, 1, 2] : c === 7 ? [3, 4, 5] : c === 14 ? [6, 7, 8] : c >= 8 ? [c - 2] : [c];
  const wallValues = (r) => {
    if (!wall) return [];
    const w = wallForces(r.force, r.moment, reference().point, wall);
    return WALL_COMPONENTS.map((c) => w[c.key]);
  };
  const side = def.elements
    ? "Global end forces at selected nodes"
    : def.plane
      ? "Global end forces on the plane from elements on its positive side, plus internal forces at members the plane crosses"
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
        members.crossings.length
          ? h(
              "p",
              {},
              members.crossings.filter((c) => c.member).length +
                " members crossed at interior points" +
                (members.interior.length
                  ? " · " +
                    members.interior.length +
                    " other crossed elements (" +
                    [...new Set(members.crossings.filter((c) => !c.member).map((c) => c.type))].join(", ") +
                    "), which cuts reject"
                  : ""),
            )
          : null,
        wall
          ? h(
              "p",
              {},
              "Wall axes · N along (" +
                wall.normal.map(fmt).join(", ") +
                ") · V along (" +
                wall.length.map(fmt).join(", ") +
                ") · M about (" +
                wall.thickness.map(fmt).join(", ") +
                ") · centroid (" +
                wall.centroid.map(fmt).join(", ") +
                ") · length " +
                fmt(wall.extent),
            )
          : null,
        wall ? h("p", { class: "storeys-disclaimer" }, WALL_NOTE) : null,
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
    [
      ...names.map((n, i) => option(i, n)),
      option(6, "All forces"),
      option(7, "All moments"),
      ...(wall ? [...WALL_COMPONENTS.map((c, i) => option(8 + i, c.name)), option(14, "Wall N, V, M")] : []),
    ],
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
      values.push([...r.force, ...r.moment, ...wallValues(r)]);
      byFrame.set(r.frame, i);
    });
    const extremeOf = (j) => {
      if (j < 6) return extremes[names[j]];
      let min = null,
        max = null;
      values.forEach((v, i) => {
        if (!min || v[j] < min.value) min = { value: v[j], frame: rows[i].frame };
        if (!max || v[j] > max.value) max = { value: v[j], frame: rows[i].frame };
      });
      return { min, max };
    };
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
    series.forEach(({ name, kind, title }, i) => {
      const cell = h("td", {}),
        e = extremeOf(i);
      const scale = Math.max(Math.abs(e?.min?.value || 0), Math.abs(e?.max?.value || 0));
      currentCells.push({ cell, scale });
      body.append(
        h(
          "tr",
          i === 6 ? { class: "storeys-wall-row" } : {},
          h(
            "th",
            { title: i < 6 ? title : title + ". " + WALL_NOTE },
            name +
              " " +
              (kind === "force" ? u.force : u.moment + " · " + (i < 6 ? datum() : "about wall centroid")),
          ),
          cell,
          h("td", {}, jump(e?.min?.value, e?.min?.frame, scale)),
          h("td", {}, jump(e?.max?.value, e?.max?.frame, scale)),
        ),
      );
    });
    const indices = indicesOf(component).filter((j) => j < series.length),
      mixed = new Set(indices.map((j) => series[j].kind)).size > 1,
      first = series[indices[0]] ?? series[0];
    chart.update({
      legend: indices.length > 1,
      xLabel: "Frame",
      yLabel:
        (indices.length > 1
          ? component === 14
            ? "Wall N, V, M"
            : component === 6
              ? "Force"
              : "Moment"
          : first.name) + (indices[0] >= 6 ? " · wall axes" : first.kind === "moment" ? " · " + datum() : ""),
      yUnit: mixed ? "" : first.kind === "force" ? u.force : u.moment,
      holdKey: [component, datum(), JSON.stringify(app.getState().view.units)].join("|"),
      series: rows.length
        ? indices.map((j) => ({
            id: series[j].name,
            name: series[j].name + (mixed ? " " + (series[j].kind === "force" ? u.force : u.moment) : ""),
            x: times,
            y: values.map((v) => v[j]),
          }))
        : [],
    });
    bar.replaceChildren(
      button(definition + " · " + members.elements.length + " elements", details),
      button(datum(), about),
      check,
      stamp,
      h("span", {}, statusText || ""),
    );
    if (wall)
      bar.append(
        h(
          "span",
          { class: "storeys-disclaimer", title: WALL_NOTE },
          "Wall N, V, M assume one straight planar wall" +
            (wall.straightness > 0.05 ? " · cut points are not collinear, check the wall axes" : ""),
        ),
      );
    if (panels.length > 1)
      bar.append(
        h(
          "span",
          { class: "storeys-disclaimer" },
          "Combined global resultant · open Wall panels for local forces",
        ),
      );
    if (estimated) bar.append(h("span", { class: "storeys-disclaimer" }, MEAN_NOTE));
    if (members.interior.length)
      bar.append(
        h(
          "span",
          { class: "storeys-disclaimer" },
          "Plane crosses " + members.interior.length + " shell or solid interiors, which cuts reject",
        ),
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
    const indices = indicesOf(component).filter((j) => j < 6);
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
    ...(estimated ? { "interior recovery": MEAN_NOTE } : {}),
    "resultant coverage": coverageLabel(app, "elementForce", history?.coverage),
    "force history": coverageLabel(app, "elementForce"),
    definition: cut.definition,
    scope: definition,
    datum: datum(),
    axes: "global",
    ...(wall
      ? {
          "wall axes": {
            N: wall.normal,
            V: wall.length,
            M: wall.thickness,
            centroid: wall.centroid,
          },
          "wall assumptions": WALL_NOTE,
        }
      : {}),
    "sampled frames": [displayFrame(history?.rows?.[0]?.frame), displayFrame(history?.rows?.at(-1)?.frame)],
    samples: history?.rows?.length,
  });
  actions.csv = () =>
    history?.rows?.length &&
    ui.download(
      stem(app, cut.name + "-" + reference().mode + "-" + reference().point.join("_")) + ".csv",
      ui.toCSV([
        [
          ...frameKeys,
          ...names.map((n, i) => n + " " + (i < 3 ? units(app).force : units(app).moment)),
          "Datum",
          "About X",
          "About Y",
          "About Z",
          ...(wall
            ? WALL_COMPONENTS.map(
                (c) => c.name + " " + (c.kind === "force" ? units(app).force : units(app).moment),
              )
            : []),
        ],
        ...(history?.rows ?? []).map((r) => [
          ...frameValues(app, r.frame),
          ...[...r.force, ...r.moment].map((v) => Number(v.toPrecision(7))),
          reference().mode,
          ...reference().point,
          ...wallValues(r).map((v) => Number(v.toPrecision(7))),
        ]),
      ]),
    );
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
