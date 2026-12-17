interface SegmentOption<Value> {
  value: Value;
  label?: string;
  icon?: string;
  title?: string;
  disabled?: boolean;
  shortcut?: string;
}

export interface SpinnerProps {
  size?: number;
  label?: string;
}

export interface ButtonProps {
  variant?: string;
  size?: string;
  busy?: boolean;
  disabled?: boolean;
  onClick?: (e: MouseEvent) => void;
  label?: string;
  icon?: string;
  caret?: boolean;
  title?: string;
  ariaLabel?: string;
  shortcut?: string;
}

export interface IconButtonProps {
  variant?: string;
  size?: string;
  disabled?: boolean;
  onClick?: (e: MouseEvent) => void;
  pressed?: boolean;
  label?: string;
  icon?: string;
  badge?: string | number;
  shortcut?: string;
  title?: string;
}

export interface ToggleButtonProps {
  pressed?: boolean;
  size?: string;
  disabled?: boolean;
  onChange?: (pressed: boolean) => void;
  label?: string;
  title?: string;
  icon?: string;
  shortcut?: string;
}

export interface SegmentedProps<Value> {
  size?: string;
  options?: SegmentOption<Value>[];
  value?: Value;
  onChange?: (value: Value) => void;
  disabled?: boolean;
  label?: string;
}

export interface CheckboxProps {
  checked?: boolean;
  disabled?: boolean;
  label?: string;
  onChange?: (checked: boolean) => void;
  title?: string;
  indeterminate?: boolean;
}

// Buttons, toggles, checkboxes, switches, segmented controls, Kbd, Spinner and tooltips.
// Every factory: createX(props) -> { el, update(patch), destroy() }.
// Naming across the kit: onChange fires on a committed change, onInput while a value is live.

import { h, cx, clear, layer, place, listen } from "./dom.js";
import { icon } from "./icons.js";
import { shortcutKeys, formatShortcut, IS_MAC } from "./keys.js";
import { TOOLTIP_FOCUS_MS, TOOLTIP_HOVER_MS, TOOLTIP_WARM_MS } from "../tuning.js";

/* ---------------------------------------------------------------- Spinner, Kbd */

/** createSpinner({ size: 12 | 16, label }) */
export function createSpinner(props: SpinnerProps = {}) {
  const el = h("span", { class: "ui-spinner", role: "progressbar", "aria-busy": "true" });
  const update = (patch: SpinnerProps) => {
    Object.assign(props, patch);
    el.style.setProperty("--spin-size", `${props.size ?? 12}px`);
    el.setAttribute("aria-label", props.label ?? "Working");
  };
  update({});
  return { el, update, destroy: () => el.remove() };
}

/** createKbd({ keys: "Mod+Shift+K" }) -> key caps, platform-formatted. */
export function createKbd(props: { keys?: string }) {
  const el = h("span", { class: IS_MAC ? "ui-kbd is-mac" : "ui-kbd" });
  const update = (patch) => {
    Object.assign(props, patch);
    clear(
      el,
      (props.keys ? shortcutKeys(props.keys) : []).map((k) => h("kbd", null, k)),
    );
    el.setAttribute("aria-label", props.keys ? formatShortcut(props.keys) : "");
  };
  update({});
  return { el, update, destroy: () => el.remove() };
}

/* ---------------------------------------------------------------- Button */

/**
 * createButton({ label, icon, variant: "default"|"primary"|"quiet"|"danger", size: "sm"|"md"|"lg",
 *                busy, disabled, title, shortcut, caret, onClick })
 * busy swaps the icon for a spinner and ignores clicks but keeps focus and width.
 */
export function createButton(props: ButtonProps = {}) {
  const p = { variant: "default", size: "md", ...props };
  const el = h("button", { type: "button" });
  el.addEventListener("click", (e) => {
    if (p.busy || p.disabled) return;
    p.onClick?.(e);
  });
  function render() {
    el.className = cx("ui-btn", `ui-btn--${p.variant}`, p.size !== "md" && `ui-btn--${p.size}`, {
      "is-busy": p.busy,
      "ui-btn--icon-only": !p.label,
    });
    el.disabled = !!p.disabled;
    el.setAttribute("aria-busy", p.busy ? "true" : "false");
    const lead = p.busy ? createSpinner({ size: 12 }).el : p.icon ? icon(p.icon) : null;
    clear(
      el,
      lead,
      p.label != null && h("span", { class: "ui-btn-label" }, p.label),
      p.caret && icon("chevron-down", { className: "ui-btn-caret" }),
    );
    setTip(el, p.title ?? (p.label ? null : p.ariaLabel), p.shortcut);
    if (!p.label && p.ariaLabel) el.setAttribute("aria-label", p.ariaLabel);
    if (p.shortcut) el.setAttribute("aria-keyshortcuts", formatShortcut(p.shortcut));
  }
  render();
  return {
    el,
    update(patch: ButtonProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/**
 * createIconButton({ icon, label, shortcut, variant: "quiet"|"default", size: "sm"|"md"|"lg",
 *                    pressed (undefined = not a toggle), disabled, onClick })
 * label is the tooltip and the accessible name; it is required.
 */
export function createIconButton(props: IconButtonProps = {}) {
  const p = { variant: "quiet", size: "md", ...props };
  const el = h("button", { type: "button" });
  el.addEventListener("click", (e) => {
    if (!p.disabled) p.onClick?.(e);
  });
  function render() {
    el.className = cx("ui-iconbtn", `ui-iconbtn--${p.variant}`, p.size !== "md" && `ui-iconbtn--${p.size}`, {
      "is-pressed": p.pressed,
    });
    el.disabled = !!p.disabled;
    el.setAttribute("aria-label", p.label ?? p.icon);
    if (p.pressed !== undefined) el.setAttribute("aria-pressed", p.pressed ? "true" : "false");
    else el.removeAttribute("aria-pressed");
    clear(el, icon(p.icon));
    if (p.badge) el.append(h("span", { class: "ui-iconbtn-dot", "aria-hidden": "true" }));
    setTip(el, p.label, p.shortcut);
  }
  render();
  return {
    el,
    update(patch: IconButtonProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/**
 * createToggleButton({ label, icon, pressed, onChange(pressed), title, shortcut, size, disabled })
 * A button that stays down. Icon-only when label is omitted (then title is required).
 */
export function createToggleButton(props: ToggleButtonProps = {}) {
  const p = { pressed: false, size: "md", ...props };
  const el = h("button", { type: "button" });
  el.addEventListener("click", () => {
    if (p.disabled) return;
    p.pressed = !p.pressed;
    render();
    p.onChange?.(p.pressed);
  });
  function render() {
    el.className = cx("ui-btn", "ui-btn--toggle", p.size !== "md" && `ui-btn--${p.size}`, {
      "is-pressed": p.pressed,
      "ui-btn--icon-only": !p.label,
    });
    el.disabled = !!p.disabled;
    el.setAttribute("aria-pressed", p.pressed ? "true" : "false");
    if (!p.label) el.setAttribute("aria-label", p.title ?? "");
    clear(el, p.icon && icon(p.icon), p.label && h("span", { class: "ui-btn-label" }, p.label));
    setTip(el, p.title, p.shortcut);
  }
  render();
  return {
    el,
    update(patch: ToggleButtonProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- Segmented */

/**
 * createSegmented({ options: [{ value, label?, icon?, title? }], value, onChange(value), size, label, disabled })
 * One choice of a few. Arrow keys move and select (radio-group semantics).
 */
export function createSegmented<Value = string>(props: SegmentedProps<Value> = {}) {
  const p = { size: "md", ...props };
  const el = h("div", { role: "radiogroup" });
  el.addEventListener("keydown", (e) => {
    const dir = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!dir) return;
    e.preventDefault();
    const opts = p.options.filter((o) => !o.disabled);
    let i = opts.findIndex((o) => o.value === p.value);
    i = (i + dir + opts.length) % opts.length;
    choose(opts[i].value, true);
  });
  function choose(v: Value, focus?: boolean) {
    if (v === p.value) return;
    p.value = v;
    render();
    if (focus) el.querySelector<HTMLElement>('[aria-checked="true"]')?.focus();
    p.onChange?.(v);
  }
  function render() {
    el.className = cx("ui-seg", p.size !== "md" && `ui-seg--${p.size}`, { "is-disabled": p.disabled });
    if (p.label) el.setAttribute("aria-label", p.label);
    clear(
      el,
      p.options.map((o) => {
        const on = o.value === p.value;
        const b = h(
          "button",
          {
            type: "button",
            role: "radio",
            class: cx("ui-seg-item", { "is-on": on, "ui-seg-item--icon": o.icon && !o.label }),
            "aria-checked": on ? "true" : "false",
            tabindex: on ? "0" : "-1",
            disabled: !!(p.disabled || o.disabled),
            onClick: () => choose(o.value),
          },
          o.icon && icon(o.icon),
          o.label && h("span", null, o.label),
        );
        if (!o.label) b.setAttribute("aria-label", o.title ?? String(o.value));
        setTip(b, o.title, o.shortcut);
        return b;
      }),
    );
  }
  render();
  return {
    el,
    update(patch: SegmentedProps<Value>) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- Checkbox, Switch */

/** createCheckbox({ label, checked, indeterminate, disabled, onChange(checked), title }) */
export function createCheckbox(props: CheckboxProps = {}) {
  return checkLike("checkbox", props);
}

/** createSwitch({ label, checked, disabled, onChange(checked), title }) */
export function createSwitch(props: CheckboxProps = {}) {
  return checkLike("switch", props);
}

function checkLike(kind: "checkbox" | "switch", props: CheckboxProps) {
  const p = { checked: false, ...props };
  const input = h("input", {
    type: "checkbox",
    class: kind === "switch" ? "ui-switch-input" : "ui-check-input",
  });
  if (kind === "switch") input.setAttribute("role", "switch");
  const box = h(
    "span",
    { class: kind === "switch" ? "ui-switch-track" : "ui-check-box", "aria-hidden": "true" },
    kind === "switch"
      ? h("span", { class: "ui-switch-knob" })
      : [icon("check", { className: "ui-check-mark" }), h("span", { class: "ui-check-dash" })],
  );
  const text = h("span", { class: "ui-check-label" });
  const el = h("label", { class: kind === "switch" ? "ui-switch" : "ui-check" }, input, box, text);
  input.addEventListener("change", () => {
    p.checked = input.checked;
    p.indeterminate = false;
    input.indeterminate = false;
    p.onChange?.(p.checked);
  });
  function render() {
    input.checked = !!p.checked;
    input.indeterminate = !!p.indeterminate;
    input.disabled = !!p.disabled;
    el.classList.toggle("is-disabled", !!p.disabled);
    clear(text, p.label ?? "");
    text.hidden = p.label == null;
    if (p.label == null && p.title) input.setAttribute("aria-label", p.title);
    setTip(el, p.title);
  }
  render();
  return {
    el,
    input,
    update(patch: CheckboxProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- Tooltip */

/**
 * Tooltips are delegated: any element with data-tip="text" (and optional data-tip-kbd="Mod+K",
 * data-tip-place="top|bottom|right|left") gets one. They wait 450 ms, then show instantly while the
 * pointer moves between tipped elements. Keyboard focus shows them too. setTip(el, text, keys) sets
 * the attributes; createTooltip(props) does the same with the kit's factory shape.
 */
export function setTip(el: HTMLElement, text?: string, keys?: string, placeOpt?: string) {
  installTooltips();
  if (text) el.dataset.tip = text;
  else delete el.dataset.tip;
  if (keys) el.dataset.tipKbd = keys;
  else delete el.dataset.tipKbd;
  if (placeOpt) el.dataset.tipPlace = placeOpt;
}

/** createTooltip({ target, text, shortcut, placement }) -> { el: target, update, destroy } */
interface TooltipProps {
  target: HTMLElement;
  text?: string;
  shortcut?: string;
  placement?: string;
}

export function createTooltip(props: TooltipProps) {
  const update = (patch: Partial<TooltipProps>) => {
    Object.assign(props, patch);
    setTip(props.target, props.text, props.shortcut, props.placement);
  };
  update({});
  return {
    el: props.target,
    update,
    destroy: () => {
      delete props.target.dataset.tip;
      delete props.target.dataset.tipKbd;
    },
  };
}

let tipInstalled = false;
function installTooltips() {
  if (tipInstalled || typeof document === "undefined") return;
  tipInstalled = true;
  let tip = null;
  let timer = 0;
  let current = null;
  let lastHide = 0;
  const show = (target) => {
    if (!target.isConnected || !target.dataset.tip) return;
    if (!tip) tip = h("div", { class: "ui-tooltip", role: "tooltip", id: "ui-tooltip" });
    clear(
      tip,
      h("span", null, target.dataset.tip),
      target.dataset.tipKbd && createKbd({ keys: target.dataset.tipKbd }).el,
    );
    layer().append(tip);
    const pl = target.dataset.tipPlace || "bottom";
    place(tip, target, pl, 6);
    tip.classList.add("is-open");
    target.setAttribute("aria-describedby", "ui-tooltip");
  };
  const hide = () => {
    clearTimeout(timer);
    if (tip?.classList.contains("is-open")) lastHide = performance.now();
    tip?.classList.remove("is-open");
    tip?.remove();
    current?.removeAttribute("aria-describedby");
    current = null;
  };
  const schedule = (t, delay) => {
    clearTimeout(timer);
    current = t;
    const warm = performance.now() - lastHide < TOOLTIP_WARM_MS;
    timer = window.setTimeout(() => show(t), warm ? 0 : delay);
  };
  listen(document, "pointerover", (e) => {
    const t = (e.target as Element).closest?.("[data-tip]");
    if (t === current) return;
    if (current) hide();
    if (t && e.pointerType !== "touch" && !document.documentElement.classList.contains("ui-dragging"))
      schedule(t, TOOLTIP_HOVER_MS);
  });
  listen(document, "pointerdown", hide, true);
  listen(document, "keydown", (e) => e.key === "Escape" && hide(), true);
  listen(document, "focusin", (e) => {
    const t = (e.target as Element).closest?.("[data-tip]");
    if (t && t.matches(":focus-visible")) schedule(t, TOOLTIP_FOCUS_MS);
  });
  listen(document, "focusout", hide);
  listen(window, "blur", hide);
  listen(document, "scroll", hide, true);
}
