import * as ui from "../../ui/index.js";

const NS = "http://www.w3.org/2000/svg";

/** SVG element with attributes. Children may be nodes, strings or null. */
export function svg(
  tag: string,
  attrs: Record<string, unknown> = {},
  ...children: (Node | string | null | false)[]
) {
  const el = document.createElementNS(NS, tag);
  for (const k in attrs) {
    const v = attrs[k];
    if (v == null || v === false) continue;
    el.setAttribute(k, String(v));
  }
  for (const c of children) if (c != null && c !== false) el.append(c);
  return el as SVGElement & SVGGraphicsElement;
}

export const px = (v: number) => (Math.round(v * 10) / 10).toString();

/** Header with a title, a native quantity picker (kept for tests and keyboard users) and extra controls. */
export function diagramHead(title: string, picker: HTMLSelectElement, ...extra: (Node | null)[]) {
  return ui.h(
    "div",
    { class: "insp-comparison-head insp-diag-head" },
    ui.h("span", { class: "insp-diag-title" }, title),
    ui.h("span", { class: "insp-diag-controls" }, ...extra.filter(Boolean), picker),
  );
}

export function quantityPicker(label: string, names: string[], value: string) {
  const picker = ui.h(
    "select",
    { "aria-label": label },
    names.map((name) => ui.h("option", { value: name }, name)),
  ) as HTMLSelectElement;
  picker.value = names.includes(value) ? value : names[0];
  return picker;
}

/** Small two- or three-way switch built from buttons with aria-pressed, compact enough for the inspector. */
export function switcher<T extends string>(
  label: string,
  options: { value: T; label: string; title?: string }[],
  value: T,
  onChange: (value: T) => void,
) {
  let current = value;
  const buttons = options.map((o) =>
    ui.h(
      "button",
      {
        type: "button",
        class: "insp-diag-switch-btn",
        title: o.title ?? o.label,
        "aria-pressed": String(o.value === value),
        onClick: () => set(o.value, true),
      },
      o.label,
    ),
  );
  const el = ui.h("span", { class: "insp-diag-switch", role: "group", "aria-label": label }, buttons);
  function set(v: T, notify = false) {
    if (v === current && notify) return;
    current = v;
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(options[i].value === v)));
    if (notify) onChange(v);
  }
  return { el, set, get: () => current };
}

/** Diverging signed colour ramp read from CSS tokens so light and dark themes both work. */
export function signedRamp(host: Element) {
  const css = getComputedStyle(host);
  const read = (name: string, fallback: string) => parse(css.getPropertyValue(name).trim() || fallback);
  const neg = read("--diag-neg", "#2f6fd0"),
    mid = read("--diag-mid", "#f4f5f7"),
    pos = read("--diag-pos", "#cf3b2e");
  return (t: number) => {
    if (!Number.isFinite(t)) return "transparent";
    const c = Math.max(-1, Math.min(1, t));
    // Gentle gamma so small values still read as signed while peaks saturate.
    const k = Math.pow(Math.abs(c), 0.8);
    const end = c < 0 ? neg : pos;
    return `rgb(${mid.map((m, i) => Math.round(m + (end[i] - m) * k)).join(",")})`;
  };
}

function parse(color: string): number[] {
  const hex = color.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
  if (hex) {
    const s = hex[1].length === 3 ? [...hex[1]].map((c) => c + c).join("") : hex[1];
    return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
  }
  const rgb = color.match(/rgba?\(([^)]+)\)/);
  if (rgb)
    return rgb[1]
      .split(/[ ,/]+/)
      .slice(0, 3)
      .map(Number);
  return [128, 128, 128];
}

/** Watch the host width and call back when it changes, so SVG text never stretches. */
export function onWidth(el: HTMLElement, callback: (width: number) => void) {
  let last = 0;
  const observer =
    typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(() => {
          const w = Math.round(el.clientWidth);
          if (w && Math.abs(w - last) > 1) {
            last = w;
            callback(w);
          }
        });
  observer?.observe(el);
  return () => observer?.disconnect();
}

export function stampText(app, at: number, prefix = "Sample") {
  return prefix + " · " + (app.frameAddress(at)?.label ?? "frame " + at);
}

export type DiagramStep = {
  requested: number;
  shown: number;
  target: number;
  state: "loading" | "missing" | "thinned";
};

export function updateSampleStamp(app, root: HTMLElement, stamp: HTMLElement, at: number, step: DiagramStep) {
  const hasSample = at >= 0;
  const current = hasSample && at === step.shown && at === step.requested;

  const reason =
    step.requested !== step.shown
      ? "waiting for " + (app.frameAddress(step.requested)?.label ?? "frame " + step.requested)
      : step.state === "thinned"
        ? "thinned history"
        : step.state === "missing"
          ? "no sample at this step"
          : "loading this step";
  root.classList.toggle("is-held", hasSample && !current);
  const text = current
    ? stampText(app, at)
    : hasSample
      ? stampText(app, at, "Sample held") + " · " + reason
      : step.state === "loading"
        ? "Waiting for sample · " + reason
        : step.state === "thinned"
          ? "No sample at this step · thinned history"
          : "No sample at this step";
  if (stamp.textContent !== text) stamp.textContent = text;
}
