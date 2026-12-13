import { storedPrecision, storedValue, datumSuffix, coverageLabel, frameValues } from "./capture.js";
import * as ui from "../../ui/index.js";

import { GROUPS } from "./series.js";

function quantityOf(field, component) {
  const c = component.split(":").at(-1);
  if (field === "nodeRotation") return "rotation";
  if (
    field === "axialDeformation" ||
    field === "integrationPoints" ||
    (field === "springDeformation" && Number(c) <= 3)
  )
    return "disp";
  if (field === "springDeformation" && Number(c) > 3) return "rotation";
  if (field === "springForce" && Number(c) > 3) return "moment";
  if (/curvature|twist/i.test(c)) return "curvature";
  if (field === "nodeDisplacement") return "disp";
  if (field === "nodeVelocity") return "velocity";
  if (field === "nodeAcceleration") return "acceleration";
  if (field === "shellStress") return /^M/.test(c) ? "force" : "lineForce";
  if (/force|reaction/i.test(field) || field.startsWith("cut/")) return /^[MT]/i.test(c) ? "moment" : "force";
  if (/stress/i.test(field) && !/strain/i.test(component)) return "stress";
  return "other";
}
export function createFieldPlot(app, pin) {
  let active = false,
    epoch = 0,
    field,
    component,
    samples,
    target;
  const fields = ui.createSelect({
    label: "Captured field",
    options: [],
    onChange: (v) => {
      target = null;
      field = v;
      component = null;
      void paint();
    },
  });
  let fiberIndex = 1;
  const fiber = ui.createNumberField({
    label: "Fibre index",
    prefix: "Fibre",
    min: 1,
    value: 1,
    step: 1,
    width: 96,
    onChange: (value) => {
      target = null;
      fiberIndex = Math.round(value);
      void paint();
    },
  });
  fiber.el.hidden = true;
  const comps = ui.createSelect({
    label: "Component",
    options: [],
    onChange: (v) => {
      target = null;
      component = v;
      void paint();
    },
  });
  const status = ui.h("div", { class: "plots-field-status" });
  const chart = ui.createChart({
    series: [],
    xLabel: "Frame",
    onCursor: (x) => {
      if (samples) app.seekFrame(Math.round(x) - 1 + app.getState().run.firstFrame);
    },
  });
  const el = ui.h("div", { class: "plots-field" }, status, chart.el);
  function missing(id, tag) {
    const info = app.fieldAvailability(id, tag);
    status.replaceChildren(info.reason);
    if (info.fix)
      status.append(
        ui.createButton({
          label: "Change capture…",
          size: "sm",
          disabled: !!app.getState().metaError,
          onClick: () => app.requestCapture(info.fix),
        }).el,
      );
  }
  async function paint() {
    const serial = ++epoch,
      s = app.getState(),
      p = s.selection.primary;
    if (!active) return;
    if (target && (target.runId !== s.run.id || target.kind !== p?.kind || target.tag !== p?.tag))
      target = null;
    const offline = !!s.metaError;
    for (const control of [fields, comps, fiber, add]) control.update({ disabled: offline });
    if (offline) {
      status.textContent = "Backend unavailable";
      return;
    }
    samples = null;
    fiber.el.hidden = true;
    chart.update({ series: [] });
    status.textContent = "Loading retained samples…";
    const manifest = s.run.id && (await app.loadFields());
    if (serial !== epoch) return;
    const choices = (manifest?.data?.fields ?? [])
      .filter((f) => p && /^node|^supportReaction/.test(f.id) === (p.kind === "node"))
      .map((f) => ({ value: f.id, label: app.fieldLabel(f.id) }));
    for (const cut of s.engineering.cuts.filter((c) => c.path === s.run.path))
      choices.push({ value: "cut/" + cut.id, label: cut.name });
    if (target) {
      field = target.field;
      component = target.component;
      if (!choices.some((o) => o.value === field) && !field.startsWith("cut/"))
        choices.push({ value: field, label: app.fieldLabel(field) });
    }
    if (!choices.some((o) => o.value === field))
      field =
        choices.find((o) => o.value === (p?.kind === "element" ? "memberForce" : "supportReaction"))?.value ??
        choices[0]?.value;
    fields.update({ options: choices, value: field });
    if (!field) {
      comps.update({ options: [] });
      status.textContent = "Select a recorded node, element or saved cut.";
      return;
    }
    let datum,
      coverage,
      dependencies = [field],
      names,
      frames,
      times,
      values,
      title,
      offset = 0;
    if (field.startsWith("cut/")) {
      await app.loadCut(field.slice(4));
      const res = app.cutResultant(field.slice(4));
      if (serial !== epoch) return;
      if (!res?.data) {
        status.textContent = res?.error ?? app.fieldAvailability("elementForce").reason;
        return;
      }
      names = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
      datum = res.datum;
      coverage = res.coverage;
      dependencies = res.dependencies;
      const rows = res.history;
      frames = rows.map((r) => r.frame);
      times = rows.map((r) => r.time);
      values = (k) => rows.map((r) => (k < 3 ? r.force : r.moment)[k % 3]);
      title = choices.find((o) => o.value === field).label;
    } else {
      if (!manifest?.data?.fields?.some((f) => f.id === field)) {
        comps.update({ options: [] });
        missing(field, p?.kind === "element" ? p.tag : undefined);
        return;
      }
      const layout = await app.loadFieldLayout(field);
      if (serial !== epoch) return;
      const entity = layout?.data?.byId.get(p.tag);
      if (!entity) {
        comps.update({ options: [] });
        missing(field, p.kind === "element" ? p.tag : undefined);
        return;
      }
      const count = manifest.data.fields.find((f) => f.id === field)?.count;
      const prior = app.getState().fields.histories.get(JSON.stringify([field, p.tag]))?.data;
      const res = await app.loadFieldHistory(field, p.tag, prior && prior.frames.length < count);
      if (serial !== epoch) return;
      if (!res?.data?.frames?.length) {
        missing(field, p.kind === "element" ? p.tag : undefined);
        return;
      }
      const h = res.data;
      coverage = h.coverage ?? app.fieldCoverage(field);
      frames = h.frames;
      times = h.times;
      names = entity.components;
      if (entity.fibers?.length) {
        const count = Math.floor(entity.width / names.length);
        fiberIndex = Math.max(1, Math.min(count, fiberIndex));
        offset = (fiberIndex - 1) * names.length;
        fiber.el.hidden = false;
        fiber.update({ value: fiberIndex, max: count });
      }
      values = (k) =>
        Array.from(
          frames,
          (_, i) =>
            h.values[i * h.width + offset + k] *
            (field === "memberForce" && names[k].startsWith("i:") ? -1 : 1),
        );
      title =
        p.kind +
        " " +
        p.tag +
        " · " +
        app.fieldLabel(field) +
        (entity.fibers?.length ? " · fibre " + fiberIndex : "");
    }
    if (!names.includes(component)) component = names[0];
    comps.update({ options: names.map((value) => ({ value, label: value })), value: component });
    const y = values(names.indexOf(component));
    const x = Array.from<number, number>(frames, (f) => f - s.run.firstFrame + 1);
    const quantity = quantityOf(field, component),
      unit = GROUPS.find((g) => g.id === quantity).unit(s.view.units);
    samples = {
      field,
      name: title + " · " + component + (datum ? " about (" + datum.point.join(", ") + ")" : ""),
      datum,
      unit,
      dependencies,
      coverage,
      column: offset + names.indexOf(component),
      title,
      component,
      x,
      y,
      times,
      frames,
      quantity,
      tag: datum ? null : p?.tag,
      entity: field.startsWith("cut/") ? null : p?.kind,
    };
    status.textContent =
      [samples.name, coverageLabel(coverage)].filter(Boolean).join(" · ") +
      (field === "memberForce" ? " · Local positive-face forces, i end negated" : "");
    chart.update({
      series: [{ id: "field", name: samples.name, x, y }],
      yLabel: component,
      yUnit: unit,
      digits: s.view.digits,
    });
    cursor(app.getPlayhead());
    // A live manifest update can supersede any awaited read. Only the winning
    // paint consumes the plot request, once the requested samples exist.
    if (target && field === target.field) {
      target = null;
      pin(samples);
    }
  }
  function cursor(head) {
    if (!active || !samples) return;
    // Mark the frame on screen (shownFrame), not the buffering target, so the cursor stays
    // locked to the model during playback and scrubbing.
    const first = app.getState().run.firstFrame;
    const frame = head.shownFrame >= first ? head.shownFrame : head.frame;
    chart.setCursor(frame - first + 1);
  }
  const subs = [
    app.select(
      (s) => s.metaError,
      () => void paint(),
    ),
    app.select(
      (s) => s.selection.primary,
      () => void paint(),
    ),
    app.select(
      (s) => s.run.status,
      () => void paint(),
    ),
    app.select(
      (s) => s.fields.manifest.data,
      () => void paint(),
    ),
    app.select(
      (s) => s.engineering.cutHistories,
      () => {
        if (active && field?.startsWith("cut/") && app.cutResultant(field.slice(4))?.history) void paint();
      },
    ),
    app.select(
      (s) => s.engineering.cuts,
      () => void paint(),
    ),
    app.subscribePlayhead(cursor),
  ];
  const addCurrent = () => {
    if (samples) pin(samples);
  };
  const add = ui.createButton({ label: "Add to histories", icon: "plus", size: "sm", onClick: addCurrent });
  return {
    el,
    tools: [fields, fiber, comps, add],
    setActive(v) {
      active = v;
      if (!v) target = null;
      return paint();
    },
    target(value) {
      const { run, selection } = app.getState();
      target = value && { ...value, runId: run.id, kind: selection.primary?.kind };
    },
    exportCSV() {
      if (samples)
        ui.download(
          app.exportStem(
            "field-frames" + samples.x[0] + "-" + samples.x.at(-1) + datumSuffix(samples.datum),
          ) + ".csv",
          [
            ...app.exportHeader({
              fields: samples.dependencies,
              ...(samples.coverage && { coverage: samples.coverage }),
              "stored precision": storedPrecision,
              series: samples.name,
              ...(samples.datum && {
                datum: samples.datum,
                cut: samples.field.slice(4),
                "cut definition": app.getState().engineering.cuts.find((c) => c.id === samples.field.slice(4))
                  ?.definition,
              }),
            }),
            ui.toCSV([
              [
                ...Object.keys(app.exportColumns(null)),
                samples.name + (samples.unit ? " (" + samples.unit + ")" : ""),
              ],
              ...samples.x.map((x, i) => [
                ...frameValues(app.exportColumns(samples.frames[i])),
                storedValue(samples.y[i]),
              ]),
            ]),
          ].join("\n"),
        );
    },
    async exportPNG() {
      await chart.exportPNG(app.exportStem() + "-field.png");
    },
    destroy() {
      active = false;
      epoch++;
      subs.forEach((fn) => fn());
      for (const control of [fields, fiber, comps, add]) control.destroy?.();
      chart.destroy();
    },
  };
}
