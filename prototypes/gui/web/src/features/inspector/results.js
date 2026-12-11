import {elementIndex} from "../../state/derived.js";
import * as ui from "../../ui/index.js";

const labels = {
  memberForce: "Member end forces",
  supportReaction: "Support reaction",
  shellStress: "Shell stress resultants",
  nodeRotation: "Rotation"
};

export function capturedResults(app) {
  const el = ui.h("div", {class: "insp-results"});
  let version = 0, cells = [], lastFrame;
  function tick(head) {
    if (lastFrame === head.frame) return;
    lastFrame = head.frame;
    const token = version, at = head.frame;
    for (const [field, rows, status, tag] of cells) {
      const draw = data => {
        if (token !== version || at !== lastFrame) return;
        status.hidden=!!data;
        if(!data)status.replaceChildren(unavailable(field,tag));
        for (const row of rows)
          row.cell.textContent = data ? row.format(row.sign * data[row.offset]) : "–";
      };
      const cached = app.fieldCache.get(field, at);
      if (cached)
        draw(cached);
      else {
        rows.forEach(row => {
          row.cell.textContent = "…";
        });
        void app.fieldCache.ensure(field, at).then(draw);
      }
    }
  }
  function unavailable(field, tag) {
    const a=app.fieldAvailability(field,tag);
    return ui.h("div",{class:"insp-result-status"},a.reason,
      a.fix && ui.createButton({label:"Change capture…",size:"sm",disabled:!!app.getState().metaError,onClick:()=>app.requestCapture(a.fix)}).el);
  }
  async function load(s, g) {
    const token = ++version, p = s.selection.primary;
    cells = [];
    lastFrame = undefined;
    el.replaceChildren();
    if (s.modes.active != null || !g || !p || !s.run.id || s.run.count <= s.run.firstFrame) return;
    const node = p.kind === "node", element = node ? null : g.elements[elementIndex(g).get(p.tag)];
    const fields = node ?
        ["nodeRotation", ...(g.fixed.some(f => f.node === p.tag) ? ["supportReaction"] : [])] :
        element?.nodes.length === 2             ? ["memberForce"] :
        /shell|plate|mitc/i.test(element?.type) ? ["shellStress"] :
                                                  [];
    const manifest = await app.loadFields();
    if (token !== version) return;
    for (const field of fields) {
      const info = manifest?.data?.fields.find(item => item.id === field);
      if (!info || !(s.view.resultMode === "envelope" ? info.option.envelope : info.option.history)) {
        el.append(unavailable(field,node?undefined:p.tag));
        continue;
      }
      const layout = await app.loadFieldLayout(field);
      if (token !== version) return;
      const entity = layout?.data?.byId.get(p.tag);
      if (!entity) {
        el.append(unavailable(field,node?undefined:p.tag));
        continue;
      }
      const envelope = s.view.resultMode === "envelope";
      const prior = s.fields.envelopes.get(field)?.data;
      const res = envelope ? await app.loadFieldEnvelope(field, prior && prior.count < info.samples) : null;
      if (token !== version) return;
      if (envelope && !res?.data) {
        el.append(unavailable(field,node?undefined:p.tag));
        continue;
      }
      const rows = [], live = [];
      const status=ui.h("div",{hidden:true});
      if (!envelope) cells.push([field, live,status,node?undefined:p.tag]);
      entity.components.forEach((component, column) => {
        const cell = ui.h("span"), sign = field === "memberForce" && component.startsWith("i:") ? -1 : 1;
        const c = component.split(":").at(-1), u = s.view.units;
        const unit=ui.formatUnit(field==="nodeRotation"?"rotation":field==="shellStress"?
          (/^M/i.test(c)?"force":"forcePerLength"):/^[MT]/i.test(c)?"moment":"force",u);
        const format = v => ui.formatNumber(v, {digits: s.view.digits, unit});
        const plot = () => {
          app.setLayout(
              {plots: {...app.getState().layout.plots, fieldTarget: {field, tag: p.tag, component}}});
          if (app.getState().commands.has("plots.add-field")) app.runCommand("plots.add-field");
        };
        const offset = entity.offset + column;
        if (envelope) {
          for (const extreme of ["min", "max"]) {
            const key = sign < 0 ? (extreme === "min" ? "max" : "min") : extreme;
            const frame = res.data[key + "Frames"][offset], value = sign * res.data[key][offset];
            if (!Number.isFinite(value)) {
              rows.push({label: component + " " + extreme, value: "Unavailable"});
              continue;
            }
            rows.push({ label: component + " " + extreme, value: format(value),
              detail: app.frameAddress(frame)?.label ?? "—", onActivate: () => app.seekFrame(frame) });
          }
        } else {
          live.push({cell, sign, offset, format});
          rows.push({
            label: component,
            node: ui.h(
                "span", {class: "insp-field-value"}, cell,
                ui.createIconButton({icon: "chart", label: "Plot " + component, disabled:!!s.metaError, onClick: plot}).el)
          });
        }
      });
      el.append(ui.createPropertyGrid({sections: [{title: labels[field], id: field, rows}]}).el);
      if(!envelope)el.append(status);
      if (field === "memberForce")
        el.append(ui.h(
            "div", {class: "insp-note"},
            "Positive-face section forces in local axes. The recorded i end is negated."));
    }
    lastFrame = undefined;
    tick(app.getPlayhead());
  }
  return {
    el,
    load,
    tick,
    destroy() {
      version++;
    }
  };
}
