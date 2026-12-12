import { isLive } from "../../state/app.js";
import { elementIndex } from "../../state/derived.js";
import * as ui from "../../ui/index.js";
import { faceDiagram } from "./diagram-face.js";
import { memberDiagram } from "./diagram-member.js";

const labels = {
  memberForce: "Member end forces",
  axialForce: "Axial force",
  materialStressStrain: "Material stress and strain",
  springForce: "Spring force",
  quadStress: "In-plane stresses",
  supportReaction: "Support reaction",
  shellStress: "Shell stress resultants",
  nodeRotation: "Rotation",
};

export function capturedResults(app) {
  const el = ui.h("div", { class: "insp-results" });
  let version = 0,
    cells = [],
    staleTimer = 0;
  // Last text per result cell, so a rebuilt panel starts from what it showed rather than blank.
  const shown = new Map<string, string>();
  // Collapse state survives rebuilds. Element end forces start folded: the Member panel draws them.
  const folded = new Map<string, boolean>([
    ["memberForce", true],
    ["shellStress", true],
    ["quadStress", true],
  ]);
  // Chosen quantity, shading and bound per field, and held diagram scales for the current run.
  const plots = new Map<string, string>();
  const held = new Map<string, number[]>();
  let diagrams = [];
  let context = "";
  // Follow the most recent recorded sample. Exact paused frames never borrow results.
  function tick(head) {
    const s = app.getState();
    const moving = s.playback.mode === "playing" || (s.playback.mode === "follow-live" && isLive(s));
    const at = head.shownFrame >= s.run.firstFrame ? head.shownFrame : head.frame;
    const token = version;
    for (const item of cells) {
      const { field, rows, status, tag, chart } = item;
      const info = s.fields.manifest.data?.fields.find((f) => f.id === field);
      if (!info || at < s.run.firstFrame) continue;
      const interval = info.option.interval;
      const target = moving
        ? s.run.firstFrame +
          interval * Math.min(info.count - 1, Math.floor((at - s.run.firstFrame) / interval))
        : at;
      if (target < s.run.firstFrame || (item.at === target && item.moving === moving)) continue;
      if (item.pending && moving) continue;
      item.at = target;
      item.moving = moving;
      const draw = (data) => {
        if (token !== version || item.at !== target) return;
        item.pending = false;
        if (!data && moving) return;
        status.hidden = !!data;
        if (!data) status.replaceChildren(unavailable(field, tag));
        for (const row of rows) {
          const text = data ? row.format(row.sign * data[row.offset]) : "–";
          row.cell.textContent = text;
          row.cell.classList.remove("is-stale");
          row.cell.title = app.frameAddress(target)?.label ?? "";
          shown.set(row.key, text);
        }
        chart?.update(data, target);
      };
      const cached = app.fieldCache.get(field, target);
      if (cached) draw(cached);
      else {
        item.pending = true;
        if (!moving)
          for (const row of rows) {
            row.cell.classList.add("is-stale");
            row.cell.title = "Showing the previous sample while this step loads";
          }
        void app.fieldCache.ensure(field, target).then((data) => {
          draw(data);
          if (token === version && moving && item.at === target) tick(app.getPlayhead());
        });
      }
    }
  }

  // Real diagrams: member stations along the length, or the element face shaded from its integration points.
  // A rebuild with the same element, layout and envelope keeps its diagram, so the last drawing holds.
  function diagram(field, g, element, rows, envelope, offset) {
    if (!element) return null;
    const key = [field, element.id, offset, element.nodes.join()].join("/");
    const kept = diagrams.find((d) => d.key === key && d.source === envelope);
    if (kept) return kept;
    const made =
      field === "memberForce"
        ? memberDiagram({ app, g, element, rows, envelope: !!envelope, held, picked: plots })
        : field === "shellStress" || field === "quadStress"
          ? faceDiagram({ app, g, element, rows, field, envelope: envelope ?? null, held, picked: plots })
          : null;
    return made && Object.assign(made, { key, source: envelope });
  }
  function retire(list = diagrams, keep = []) {
    for (const d of list) if (!keep.includes(d)) d.destroy();
    if (list === diagrams) diagrams = [];
  }
  function unavailable(field, tag) {
    const a = app.fieldAvailability(field, tag);
    return ui.h(
      "div",
      { class: "insp-result-status" },
      a.reason,
      a.fix &&
        ui.createButton({
          label: "Change capture…",
          size: "sm",
          disabled: !!app.getState().metaError,
          onClick: () => app.requestCapture(a.fix),
        }).el,
    );
  }
  async function load(s, g) {
    const token = ++version,
      p = s.selection.primary;
    const identity = [
      s.run.id,
      s.run.firstFrame,
      p?.kind,
      p?.tag,
      s.view.resultMode,
      s.view.digits,
      JSON.stringify(s.view.units),
    ].join("/");
    if (context !== identity) {
      context = identity;
      shown.clear();
      held.clear();
      retire();
      el.replaceChildren();
    }
    cells = [];

    clearTimeout(staleTimer);
    el.classList.remove("is-stale");
    if (s.modes.active != null || !g || !p || !s.run.id || s.run.count <= s.run.firstFrame) {
      retire();
      el.replaceChildren();
      return;
    }
    // Build off screen and swap once complete; the old content stays (dimmed if this is slow).
    staleTimer = window.setTimeout(() => {
      if (token === version && el.childElementCount) el.classList.add("is-stale");
    }, 250);
    const out = document.createDocumentFragment();
    const built = [];
    const node = p.kind === "node",
      element = node ? null : g.elements[elementIndex(g).get(p.tag)];
    const fields = node
      ? ["nodeRotation", ...(g.fixed.some((f) => f.node === p.tag) ? ["supportReaction"] : [])]
      : /truss/i.test(element?.type)
        ? ["axialForce", "materialStressStrain"]
        : /zeroLength|twoNodeLink/i.test(element?.type)
          ? ["springForce"]
          : /^(fourNodeQuad|quad)$/i.test(element?.type)
            ? ["quadStress"]
            : element?.nodes.length === 2
              ? ["memberForce"]
              : /shell|plate|mitc/i.test(element?.type)
                ? ["shellStress"]
                : [];
    const manifest = await app.loadFields();
    if (token !== version) return;
    const abandon = () => retire(built, diagrams);
    for (const field of fields) {
      const info = manifest?.data?.fields.find((item) => item.id === field);
      if (!info || !(s.view.resultMode === "envelope" ? info.option.envelope : info.option.history)) {
        out.append(unavailable(field, node ? undefined : p.tag));
        continue;
      }
      const layout = await app.loadFieldLayout(field);
      if (token !== version) return abandon();
      const entity = layout?.data?.byId.get(p.tag);
      if (!entity) {
        out.append(unavailable(field, node ? undefined : p.tag));
        continue;
      }
      const envelope = s.view.resultMode === "envelope";
      const prior = s.fields.envelopes.get(field)?.data;
      const res = envelope ? await app.loadFieldEnvelope(field, prior && prior.count < info.samples) : null;
      if (token !== version) return abandon();
      if (envelope && !res?.data) {
        out.append(unavailable(field, node ? undefined : p.tag));
        continue;
      }
      const rows = [],
        live = [];
      const status = ui.h("div", { hidden: true });

      entity.components.forEach((component, column) => {
        const key = field + ":" + p.tag + ":" + component;
        const cell = ui.h("span", { class: "insp-num" }, shown.get(key) ?? ""),
          sign = field === "memberForce" && component.startsWith("i:") ? -1 : 1;
        const c = component.split(":").at(-1),
          u = s.view.units;
        const unit = ui.formatUnit(
          field === "quadStress"
            ? "stress"
            : field === "materialStressStrain"
              ? c === "stress"
                ? "stress"
                : "strain"
              : field === "springForce" && Number(c) > g.ndm
                ? "moment"
                : field === "nodeRotation"
                  ? "rotation"
                  : field === "shellStress"
                    ? /^M/i.test(c)
                      ? "force"
                      : "forcePerLength"
                    : /^[MT]/i.test(c)
                      ? "moment"
                      : "force",
          u,
        );
        const format = (v) => ui.formatNumber(v, { digits: s.view.digits, unit });
        const plot = () => {
          app.setLayout({
            plots: { ...app.getState().layout.plots, fieldTarget: { field, tag: p.tag, component } },
          });
          if (app.getState().commands.has("plots.add-field")) app.runCommand("plots.add-field");
        };
        const offset = entity.offset + column;
        live.push({ cell, sign, offset, format, key, component });
        if (envelope) {
          for (const extreme of ["min", "max"]) {
            const key = sign < 0 ? (extreme === "min" ? "max" : "min") : extreme;
            const frame = res.data[key + "Frames"][offset],
              value = sign * res.data[key][offset];
            if (!Number.isFinite(value)) {
              rows.push({ label: component + " " + extreme, value: "Unavailable" });
              continue;
            }
            rows.push({
              label: component + " " + extreme,
              value: format(value),
              detail: app.frameAddress(frame)?.label ?? "—",
              onActivate: () => app.seekFrame(frame),
            });
          }
        } else {
          rows.push({
            label: component,
            node: ui.h(
              "span",
              { class: "insp-field-value" },
              cell,
              ui.createIconButton({
                icon: "chart",
                label: "Plot " + component,
                disabled: !!s.metaError,
                onClick: plot,
              }).el,
            ),
          });
        }
      });
      const chart = diagram(field, g, element, live, res?.data, entity.offset);
      if (chart) {
        built.push(chart);
        out.append(chart.el);
      }
      if (!envelope) cells.push({ field, rows: live, status, tag: node ? undefined : p.tag, chart });
      const note =
        field === "memberForce"
          ? ui.h(
              "div",
              { class: "insp-note", hidden: folded.get(field) },
              "Positive-face section forces in local axes. The recorded i end is negated.",
            )
          : null;
      out.append(
        ui.createPropertyGrid({
          sections: [
            {
              title: labels[field],
              id: field,
              meta: envelope ? "envelope" : ui.formatInt(entity.components.length) + " values",
              collapsed: folded.get(field) ?? false,
              rows,
            },
          ],
          onToggle: (id, collapsed) => {
            folded.set(id, collapsed);
            if (note) note.hidden = collapsed;
          },
        }).el,
      );
      if (!envelope) out.append(status);
      if (note) out.append(note);
    }
    if (token !== version) return abandon();
    clearTimeout(staleTimer);
    el.classList.remove("is-stale");
    retire(diagrams, built);
    diagrams = built;
    el.replaceChildren(out);

    tick(app.getPlayhead());
  }
  return {
    el,
    load,
    tick,
    destroy() {
      clearTimeout(staleTimer);
      retire();
      version++;
    },
  };
}
