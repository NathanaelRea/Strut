import * as ui from "../../ui/index.js";

export const {h} = ui;
export const axes = ["X", "Y", "Z"];
export const button = (label, onClick, props) => ui.createButton({label, onClick, size: "sm", ...props}).el;
export const option = (value, label = value) => ({value, label});
export const select = (options, value, onChange, label) => {
  const field = ui.createSelect({options, value, onChange, size: "sm"});
  field.el.setAttribute("aria-label", label);
  return field;
};
export const number = (app, value, ref) =>
    Number.isFinite(value) ? ui.formatNumber(value, {digits: app.getState().view.digits, ref}) : "—";
export const address = (app, i) => {
  const a = app.frameAddress(i);
  return a ? a.label + (a.call == null ? "" : " · F" + a.frame) : "—";
};
export function selectLevel(app, level) {
  if (level) app.setSelection(Array.from(app.groupMembership(level).nodes, tag => ({kind: "node", tag})));
}
export function modal(title, body, actions = []) {
  const dialog = ui.createDialog({title, body, actions, onClose: () => dialog.destroy()});
  dialog.open();
  return dialog;
}
export function empty(title, help, capture = false, app) {
  const available = capture && app.fieldAvailability("elementForce");
  return ui
      .createEmptyState({
        icon: "chart",
        title,
        help,
        action: available?.fix ?
            {label: "Capture on next run", onClick: () => app.requestCapture(available.fix)} :
            undefined
      })
      .el;
}
export function units(app) {
  const {length, force, time} = app.getState().view.units;
  return {length, force, time, moment: ui.formatUnit("moment", {length, force})};
}

export function datumLabel(ref) {
  return ref ? "about " + ref.mode + " (" + ref.point.join(", ") + ")" : "datum pending";
}
export function editDatum(reference, save) {
  const field = ui.createTextField({value: reference.point.join(", ")}), msg = h("p");
  modal("Moment datum · global coordinates", h("div", {}, field.el, msg), [
    ...["origin", "centroid"].map(mode => ({
                                    label: mode === "origin" ? "Origin" : "Centroid",
                                    onClick: close => {
                                      save({mode, point: [0, 0, 0]});
                                      close();
                                    }
                                  })),
    {
      label: "Use point",
      onClick: close => {
        const parts = field.value().trim().split(/[,\s]+/), point = parts.map(Number);
        if (parts.length !== 3 || !point.every(Number.isFinite)) {
          msg.textContent = "Enter three finite coordinates.";
          return;
        }
        save({mode: "point", point});
        close();
      }
    }
  ]);
}

const ordinals = new Intl.PluralRules("en", {type: "ordinal"});
const suffixes = {one: "st", two: "nd", few: "rd", other: "th"};
export function coverageLabel(app, id, coverage) {
  const displacement = id === "nodeDisplacement";
  const {frames, total, interval} = coverage ?? app.fieldCoverage(id);
  const ordinal = suffixes[ordinals.select(interval)];
  return frames + " of " + total + (displacement ? " displacement" : " force") + " frames" +
    (interval > 1 ? ", every " + interval + ordinal : "");
}
