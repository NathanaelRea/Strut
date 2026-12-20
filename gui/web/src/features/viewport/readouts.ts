// Readouts over the model: the contour legend, the one-line status and the hover
// tooltip. DOM built with the kit helpers; the legend can also paint itself onto
// an exported PNG.
import * as ui from "../../ui/index.js";

const QUANTITY = { magnitude: "|u|", x: "ux", y: "uy", z: "uz", scalar: "max |u|" };

/** Name of the coloured quantity for a field source and component. */
export function quantityName(component, source, modeNumber) {
  if (source === "mode")
    return `mode ${modeNumber} ${component === "magnitude" ? "|φ|" : "φ" + (component ?? "")}`;
  if (source === "envelope" && ["x", "y", "z"].includes(component)) return `max |u${component}|`;
  return QUANTITY[component] ?? "|u|";
}

export function createLegend(onExtreme) {
  const title = ui.h("div", { class: "vp-legend-title" });
  const bar = ui.h("div", { class: "vp-legend-bar" });
  const ticks = ui.h("div", { class: "vp-legend-ticks" });
  const extremes = ui.h("div", { class: "vp-legend-ext" });
  const el = ui.h(
    "div",
    { class: "ui-overlay vp-legend", "aria-label": "Contour legend" },
    title,
    ui.h("div", { class: "vp-legend-body" }, bar, ticks),
    extremes,
  );
  let model = null,
    tickKey = "",
    rampKey = "",
    widthKey = "";
  // Tick labels and extremes change every frame of a live run or playback. Their columns only grow
  // until the quantity, range kind or panel size changes, so the legend does not shimmer in width
  // (and the overlay layout and label placement that depend on it do not churn).
  function ratchet(key) {
    if (key !== widthKey) {
      widthKey = key;
      ticks.style.minWidth = extremes.style.minWidth = "";
    }
    for (const node of [ticks, extremes]) {
      const w = node.offsetWidth;
      if (w > (parseFloat(node.style.minWidth) || 0)) node.style.minWidth = w + "px";
    }
  }

  /** spec: { name, unit, lo, hi, min, max, minTag, maxTag, ramp, diverging, digits, rangeLabel } | null */
  function update(spec) {
    const previous = model;
    model = spec;
    if (el.hidden !== !spec) el.hidden = !spec;
    if (!spec) {
      widthKey = "";
      return;
    }
    const ref = Math.max(Math.abs(spec.hi), Math.abs(spec.lo), Math.abs(spec.max), Math.abs(spec.min)) || 1;
    const fmt = ui.fixedFormatter({ digits: spec.digits, ref, pad: false });
    if (
      !previous ||
      previous.name !== spec.name ||
      previous.unit !== spec.unit ||
      previous.rangeLabel !== spec.rangeLabel
    ) {
      ui.clear(
        title,
        ui.h("span", { class: "vp-q" }, spec.name),
        spec.unit ? ui.h("span", { class: "vp-unit" }, spec.unit) : null,
        ui.h("span", { class: "vp-unit" }, "· " + spec.rangeLabel),
      );
    }
    const colors = spec.ramp.join(",");
    if (rampKey !== colors) {
      rampKey = colors;
      bar.style.background = `linear-gradient(to top, ${colors})`;
    }
    const short = !!el.closest(".is-short");
    const key = [spec.lo, spec.hi, ref, spec.digits, short].join("|");
    if (key !== tickKey) {
      tickKey = key;
      const fractions = short ? [1, 0.5, 0] : [1, 0.75, 0.5, 0.25, 0];
      ui.clear(
        ticks,
        ...fractions.map((f) => {
          const v = spec.lo + (spec.hi - spec.lo) * f;
          return ui.h("span", null, fmt(Math.abs(v) < Math.abs(spec.hi - spec.lo) * 1e-9 ? 0 : v));
        }),
      );
    }
    for (const [label, value, tag] of [
      ["max", spec.max, spec.maxTag],
      ["min", spec.min, spec.minTag],
    ]) {
      let row = extremes.querySelector<HTMLElement>(`[data-side="${label}"]`);
      if (!row) {
        row = ui.h(
          "button",
          {
            type: "button",
            class: "vp-ext-row",
            dataset: { side: label },
            onClick: () => onExtreme(model[label + "Tag"], label),
          },
          ui.h("span", { class: "vp-ext-k" }, label),
          ui.h("span", { class: "vp-ext-v" }),
          ui.h("span", { class: "vp-ext-at" }),
        );
        extremes.append(row);
      }
      const formatted = fmt(value);
      if (row.children[1].textContent !== formatted) row.children[1].textContent = formatted;
      const at =
        (spec.entity === "element" ? "E" : "N") +
        tag +
        (spec[label + "When"] ? " · " + spec[label + "When"] : "");
      if (row.children[2].textContent !== at) row.children[2].textContent = at;
      row.title = `Select ${spec.entity ?? "node"} ${tag} and show its ${label}imum`;
    }
    ratchet([spec.name, spec.unit, spec.rangeLabel, spec.entity, spec.digits, short].join("|"));
  }

  /** Paint the legend onto an export canvas at its on-screen place and size. */
  function paint(ctx, x, y, dpr, theme) {
    if (!model || el.hidden) return;
    const r = el.getBoundingClientRect();
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.translate(x, y);
    ctx.fillStyle = theme.bg;
    ctx.globalAlpha = 0.92;
    ctx.fillRect(0, 0, r.width, r.height);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = theme.line;
    ctx.strokeRect(0.5, 0.5, r.width - 1, r.height - 1);
    const base = el.getBoundingClientRect();
    const rel = (node) => {
      const b = node.getBoundingClientRect();
      return { x: b.left - base.left, y: b.top - base.top, w: b.width, h: b.height };
    };
    const b = rel(bar);
    const g = ctx.createLinearGradient(0, b.y + b.h, 0, b.y);
    model.ramp.forEach((c, i) => g.addColorStop(i / (model.ramp.length - 1), c));
    ctx.fillStyle = g;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.textBaseline = "middle";
    for (const node of el.querySelectorAll(
      ".vp-legend-title span, .vp-legend-ticks span, .vp-ext-row span",
    )) {
      if (!node.textContent) continue;
      const cs = getComputedStyle(node),
        p = rel(node);
      ctx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
      ctx.fillStyle = cs.color;
      ctx.textAlign = cs.textAlign === "right" || cs.textAlign === "end" ? "right" : "left";
      ctx.fillText(node.textContent, ctx.textAlign === "right" ? p.x + p.w : p.x, p.y + p.h / 2);
    }
    ctx.restore();
  }

  return { el, update, paint };
}

/** The quiet line that says what is shown. */
export function statusText(s, head, field, modes) {
  const view = s.view,
    run = s.run,
    digits = view.digits;
  const fmt = (v) => ui.formatNumber(v, { digits });
  const tu = view.units.time ? " " + view.units.time : "";
  const parts = [];
  let tone = null;
  if (field.source === "mode") {
    const list = modes.list.data ?? [];
    const pos = list.findIndex((x) => x.index === modes.active);
    const m = list[pos];
    parts.push(m ? `Mode ${pos + 1} · T = ${fmt(m.period)}${tu}` : `Mode ${modes.active}`);
    parts.push("dimensionless");
    parts.push(`×${fmt(field.scale)}`);
    return { parts, tone };
  }
  if (field.source === "envelope") {
    parts.push(
      `Envelope · ${view.colorBy === "magnitude" ? "max |u|" : "peak " + view.colorBy} over ${ui.formatInt(Math.max(0, run.count - run.firstFrame))} frames`,
    );
  } else if (field.source === "frame" && head.frame >= 0) {
    parts.push(`Deformed ×${fmt(field.scale)}`);
  } else parts.push("Undeformed");
  if (head.buffering || field.bufferingGravity) tone = "pending";
  if (run.status === "running" || run.status === "starting")
    tone = s.playback.mode === "follow-live" ? (tone ?? "running") : null;
  else if (run.status === "cancelled") tone = "cancelled";
  else if (run.status === "failed") tone = "failed";
  return { parts, tone };
}

export function createTooltip(parent) {
  const el = ui.h("div", { class: "vp-tip", role: "tooltip", hidden: true });
  parent.append(el);
  return {
    el,
    show(lines, x, y) {
      ui.clear(
        el,
        ...lines.map(([k, v, cls]) =>
          ui.h(
            "div",
            { class: "vp-tip-row" + (cls ? " " + cls : "") },
            ui.h("span", { class: "vp-tip-k" }, k),
            v != null ? ui.h("span", { class: "vp-tip-v" }, v) : null,
          ),
        ),
      );
      el.hidden = false;
      const pr = parent.getBoundingClientRect();
      const w = el.offsetWidth,
        h = el.offsetHeight;
      let left = x + 14,
        top = y + 16;
      if (left + w > pr.width - 4) left = x - w - 10;
      if (top + h > pr.height - 4) top = y - h - 10;
      el.style.transform = `translate(${Math.max(4, left)}px, ${Math.max(4, top)}px)`;
    },
    hide() {
      el.hidden = true;
    },
  };
}
