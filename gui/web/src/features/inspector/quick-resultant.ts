// Quick resultant of the selected elements at the playhead: recorded global end forces summed at
// the chosen nodes, with moments about their centroid, and wall N, V, M when shells are selected.
// Nothing is saved; "Track over time" turns the same terms into a saved section cut.
import * as ui from "../../ui/index.js";
import { displayGeometry } from "../../state/app.js";
import {
  isShell,
  mean,
  nodeCoordinates,
  selectionBoundary,
  sumEndForces,
  WALL_COMPONENTS,
  wallForces,
  wallFrame,
  type Vec3,
} from "../../state/resultants.js";

const FIELD = "elementForce";
const NAMES = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
const WALL_NOTE =
  "Wall axes come from the summed nodes: N along the vertical, V along their principal direction, " +
  "M about the horizontal normal to both, with moments about the nodes' unweighted centroid. " +
  "This assumes one straight planar wall cut along a row of nodes. Signs follow the recorded " +
  "element end forces, not a tension-positive design convention.";
const SIDES = {
  bottom: "Bottom nodes",
  top: "Top nodes",
  boundary: "Free-body boundary",
};
type Side = keyof typeof SIDES;

/** Nodes to sum at: selected nodes on the selected elements, else the chosen side. */
function terms(g, elements: ReadonlySet<number>, nodes: ReadonlySet<number>, side: Side, vertical: number) {
  const chosen = g.elements.filter((e) => elements.has(e.id));
  const connected = new Set<number>(chosen.flatMap((e) => e.nodes));
  const picked = [...nodes].filter((n) => connected.has(n));
  if (picked.length) return { nodes: new Set(picked), basis: picked.length + " selected nodes" };
  if (side === "boundary")
    return {
      nodes: new Set(selectionBoundary(g, elements)),
      basis: "nodes shared with unselected elements",
    };
  const xyz = nodeCoordinates(g);
  const heights = [...connected].map((n) => xyz.get(n)?.[vertical] ?? NaN).filter(Number.isFinite);
  if (!heights.length) return { nodes: new Set<number>(), basis: "" };
  const lo = Math.min(...heights),
    hi = Math.max(...heights),
    tolerance = Math.max(1e-9, (hi - lo) * 1e-6),
    level = side === "top" ? hi : lo;
  return {
    nodes: new Set([...connected].filter((n) => Math.abs(xyz.get(n)[vertical] - level) <= tolerance)),
    basis: (side === "top" ? "top" : "bottom") + " nodes of the selection",
  };
}

export function createQuickResultant(app) {
  const el = ui.h("div", { class: "insp-quick", hidden: true });
  let side: Side = "bottom",
    request = 0,
    context = null,
    lastKey = "";
  const sidePick = ui.createSelect({
    size: "sm",
    options: Object.entries(SIDES).map(([value, label]) => ({ value, label })),
    value: side,
    onChange: (v) => {
      side = v as Side;
      lastKey = "";
      refresh();
    },
  });
  sidePick.el.setAttribute("aria-label", "Sum at");
  const body = ui.h("div", { class: "insp-quick-body" }),
    status = ui.h("p", { class: "insp-note" }),
    note = ui.h("p", { class: "insp-note insp-quick-disclaimer", hidden: true }, WALL_NOTE);
  const track = ui.createButton({ label: "Track over time", size: "sm", onClick: () => saveCut() });
  el.append(
    ui.h(
      "div",
      { class: "insp-quick-head" },
      ui.h("strong", {}, "Selection resultant"),
      sidePick.el,
      track.el,
    ),
    status,
    body,
    note,
  );

  function saveCut() {
    if (!context) return;
    const cut = app.addCut("Selection · " + context.basis, {
      elements: [...context.elements],
      nodes: [...context.nodes],
      reference: { mode: "point", point: context.reference },
    });
    app.setView({ activeCutId: cut.id });
    if (app.getState().commands.has("storeys.cuts")) void app.runCommand("storeys.cuts");
  }

  function prepare(s) {
    const g = displayGeometry(s),
      elements = s.selection.elements;
    if (!g || !elements.size || s.modes.active != null) return null;
    const vertical = s.organization.metadata.data?.verticalAxis ?? (g.ndm === 2 ? 1 : 2);
    const t = terms(g, elements, s.selection.nodes, side, vertical);
    if (!t.nodes.size) return { g, elements, ...t, reference: [0, 0, 0] as Vec3, wall: null, vertical };
    const xyz = nodeCoordinates(g),
      points = [...t.nodes].map((n) => xyz.get(n)),
      reference = mean(points);
    const shells = g.elements.some((e) => elements.has(e.id) && isShell(e));
    const wall = shells
      ? wallFrame(
          points,
          [0, 1, 2].map((k) => (k === vertical ? 1 : 0)),
        )
      : null;
    return { g, elements, ...t, reference, wall, vertical };
  }

  function sampledFrame(s, at) {
    const info = s.fields.manifest.data?.fields.find((f) => f.id === FIELD);
    if (!info?.option?.history || !info.count || at < s.run.firstFrame) return null;
    const interval = info.option.interval ?? 1;
    const k = Math.min(info.count - 1, Math.floor((at - s.run.firstFrame) / interval));
    return s.run.firstFrame + interval * k;
  }

  function render(result, frame) {
    const s = app.getState(),
      u = s.view.units,
      digits = s.view.digits;
    const planar = context.g.ndm === 2;
    const shown = planar ? [0, 1, 5] : [0, 1, 2, 3, 4, 5];
    const values = [...result.force, ...result.moment];
    const unitOf = (i: number) => (i < 3 ? u.force : ui.formatUnit("moment", u));
    const row = (label, value, unit, title?) =>
      ui.h(
        "tr",
        {},
        ui.h("th", { title: title ?? "" }, label),
        ui.h("td", { class: "insp-num" }, ui.formatNumber(value, { digits })),
        ui.h("td", { class: "insp-quick-unit" }, unit || ""),
      );
    const table = ui.h(
      "table",
      { class: "insp-quick-table" },
      ui.h(
        "tbody",
        {},
        shown.map((i) => row(NAMES[i], values[i], unitOf(i), "Global " + NAMES[i])),
        context.wall
          ? WALL_COMPONENTS.filter((c) => !planar || ["N", "V", "M"].includes(c.key)).map((c) =>
              row(
                c.name,
                wallForces(result.force, result.moment, result.reference, context.wall)[c.key],
                c.kind === "force" ? u.force : ui.formatUnit("moment", u),
                c.title,
              ),
            )
          : null,
      ),
    );
    body.replaceChildren(table);
    const address = app.frameAddress(frame);
    status.textContent =
      result.terms +
      " end terms at " +
      context.basis +
      " · moments about (" +
      context.reference.map((v) => ui.formatNumber(v, { digits })).join(", ") +
      ") · " +
      (address?.label ?? "frame " + frame) +
      (result.missing.length ? " · " + result.missing.length + " selected elements lack global forces" : "");
    note.hidden = !context.wall;
  }

  async function refresh() {
    const s = app.getState();
    if (el.hidden || !context) return;
    const head = app.getPlayhead(),
      at = head.shownFrame >= s.run.firstFrame ? head.shownFrame : head.frame;
    if (s.view.resultMode === "envelope") {
      body.replaceChildren();
      status.textContent =
        "Envelopes of a sum need every frame. Track it over time to see its extremes as a saved cut.";
      return;
    }
    const availability = app.fieldAvailability(FIELD);
    const frame = sampledFrame(s, at);
    if (frame == null) {
      body.replaceChildren();
      status.textContent = s.run.id ? availability.reason : "Run the model to sum recorded end forces.";
      return;
    }
    if (!context.nodes.size) {
      body.replaceChildren();
      status.textContent = "No nodes to sum at. Select nodes on the selected elements.";
      return;
    }
    const key = [s.run.id, frame, side, context.elements, context.nodes].join("|");
    const token = ++request;
    let row = app.fieldCache.get(FIELD, frame);
    if (!row) {
      if (!body.childElementCount) status.textContent = "Reading end forces…";
      await app.prepareField(FIELD, frame).catch(() => null);
      if (token !== request) return;
      row = app.fieldCache.get(FIELD, frame);
    }
    const layout = app.getState().fields.layouts.get(FIELD)?.data;
    if (!row || !layout) {
      status.textContent = availability.reason;
      return;
    }
    if (key === lastKey) return;
    lastKey = key;
    render(sumEndForces(context.g, layout, row, context.elements, context.nodes, context.reference), frame);
  }

  return {
    el,
    /** Rebuild for the current selection. */
    update(s) {
      const many = s.selection.elements.size > 0 && s.selection.nodes.size + s.selection.elements.size > 1;
      if (s.run.id && s.run.count && s.fields.manifest.status === "idle") void app.loadFields();
      const hasForces = !!s.fields.manifest.data?.fields.some((f) => f.id === FIELD);
      el.hidden = !many || !s.run.id || !hasForces;
      context = el.hidden ? null : prepare(s);
      if (!context) el.hidden = true;
      track.el.disabled = !context?.nodes.size;
      sidePick.el.hidden = !!context && s.selection.nodes.size > 0 && context.basis.includes("selected");
      lastKey = "";
      void refresh();
    },
    tick() {
      if (!el.hidden) void refresh();
    },
    destroy() {
      request++;
      sidePick.destroy?.();
      track.destroy?.();
    },
  };
}
