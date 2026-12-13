import type { DomChild } from "./dom.js";
export interface SelectOption<Value> {
  type?: string;
  value?: Value;
  label?: string;
  detail?: string;
  icon?: string;
  disabled?: boolean;
}

export interface TextFieldProps {
  value?: string | number;
  size?: string;
  className?: string;
  placeholder?: string;
  icon?: string;
  prefix?: DomChild;
  suffix?: DomChild;
  mono?: boolean;
  invalid?: boolean;
  disabled?: boolean;
  readOnly?: boolean;
  width?: string | number;
  label?: string;
  onInput?: (value: string) => void;
  onChange?: (value: string) => void;
  onKeyDown?: (e: KeyboardEvent) => void;
}

export interface SearchFieldProps {
  disabled?: boolean;
  invalid?: boolean;
  value?: string;
  placeholder?: string;
  count?: string;
  shortcut?: string;
  width?: string | number;
  size?: string;
  label?: string;
  onInput?: (value: string) => void;
  onChange?: (value: string) => void;
  onNext?: () => void;
  onPrev?: () => void;
  onClear?: () => void;
}

export interface NumberFieldProps {
  value?: number;
  min?: number;
  max?: number;
  step?: number;
  unit?: string;
  prefix?: DomChild;
  digits?: number;
  width?: string | number;
  size?: string;
  disabled?: boolean;
  format?: (value: number) => string;
  parse?: (text: string) => number;
  scrub?: boolean;
  label?: string;
  onInput?: (value: number) => void;
  onChange?: (value: number) => void;
}

export interface SelectProps<Value> {
  title?: string;
  value?: Value;
  size?: string;
  placeholder?: string;
  options?: SelectOption<Value>[];
  width?: string | number;
  disabled?: boolean;
  label?: string;
  onChange?: (value: Value) => void;
}

export interface SliderProps {
  min?: number;
  max?: number;
  value?: number;
  step?: number;
  log?: boolean;
  ticks?: number[] | number;
  tickLabels?: boolean;
  format?: (value: number) => string;
  width?: string | number;
  disabled?: boolean;
  label?: string;
  showValue?: boolean;
  onInput?: (value: number) => void;
  onChange?: (value: number) => void;
}

// Text, search and number fields, Select and Slider.
// onInput(value) fires while the value is live; onChange(value) when it is committed
// (Enter, blur, end of a drag, a menu pick).

import { h, cx, clear, clamp, drag, disposer } from "./dom.js";
import { icon } from "./icons.js";
import { createKbd, createIconButton, setTip } from "./controls.js";
import { createMenu } from "./menu.js";
import { formatNumber } from "./format.js";

/* ---------------------------------------------------------------- TextField */

/**
 * createTextField({ value, placeholder, icon, prefix, suffix, mono, invalid, disabled, readOnly, className,
 *                   width, size: "sm"|"md"|"lg", label (aria), onInput(v), onChange(v), onKeyDown(e) })
 *   -> { el, input, focus(), select(), value(), update, destroy }
 */
export function createTextField(props: TextFieldProps = {}) {
  const p = { value: "", size: "md", ...props };
  const input = h("input", { type: "text", class: "ui-input", spellcheck: false, autocomplete: "off" });
  const lead = h("span", { class: "ui-field-lead" });
  const trail = h("span", { class: "ui-field-trail" });
  const el = h("div", { class: "ui-field" }, lead, input, trail);
  let committed = String(p.value ?? "");
  input.addEventListener("input", () => p.onInput?.(input.value));
  input.addEventListener("keydown", (e) => {
    p.onKeyDown?.(e);
    if (e.defaultPrevented) return;
    if (e.key === "Enter") commit();
    else if (e.key === "Escape" && input.value !== committed && p.onChange) {
      input.value = committed;
      p.onInput?.(committed);
      e.stopPropagation();
    }
  });
  input.addEventListener("blur", () => commit());
  el.addEventListener("pointerdown", (e) => {
    if (el.classList.contains("is-scrubbable")) return;
    if (e.target === el || e.target === lead) {
      e.preventDefault();
      input.focus();
    }
  });
  function commit() {
    if (input.value === committed) return;
    committed = input.value;
    p.onChange?.(committed);
  }
  function render() {
    el.className = cx("ui-field", p.className, p.size !== "md" && `ui-field--${p.size}`, {
      "is-invalid": p.invalid,
      "is-disabled": p.disabled,
      "is-mono": p.mono,
      "is-readonly": p.readOnly,
    });
    if (p.width) el.style.width = typeof p.width === "number" ? `${p.width}px` : p.width;
    if (document.activeElement !== input && input.value !== String(p.value ?? ""))
      input.value = String(p.value ?? "");
    committed = input.value;
    input.placeholder = p.placeholder ?? "";
    input.disabled = !!p.disabled;
    input.readOnly = !!p.readOnly;
    input.setAttribute("aria-invalid", p.invalid ? "true" : "false");
    if (p.label) input.setAttribute("aria-label", p.label);
    clear(
      lead,
      p.icon && icon(p.icon),
      p.prefix != null && h("span", { class: "ui-field-prefix" }, p.prefix),
    );
    lead.hidden = !p.icon && p.prefix == null;
    clear(trail, p.suffix != null && h("span", { class: "ui-field-suffix" }, p.suffix));
    trail.hidden = p.suffix == null;
  }
  render();
  return {
    el,
    input,
    lead,
    trail,
    focus: () => input.focus(),
    select: () => input.select(),
    value: () => input.value,
    update(patch: TextFieldProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- SearchField */

/**
 * createSearchField({ value, placeholder, count: "3 of 128" | null, shortcut: "Mod+F", width, size,
 *                     onInput(v), onChange(v) (Enter), onNext(), onPrev() (Enter / Shift+Enter when given), onClear() })
 * Esc clears a non-empty field; a second Esc lets the event through to the panel.
 */
export function createSearchField(props: SearchFieldProps = {}) {
  const p = { value: "", placeholder: "Search", ...props };
  const tf = createTextField({
    className: "ui-search",
    value: p.value,
    placeholder: p.placeholder,
    icon: "search",
    width: p.width,
    size: p.size,
    label: p.label ?? p.placeholder,
    onInput: (v) => {
      sync();
      p.onInput?.(v);
    },
    onKeyDown: (e) => {
      if (e.key === "Escape" && tf.input.value) {
        e.preventDefault();
        e.stopPropagation();
        setValue("");
      } else if (e.key === "Enter" && (p.onNext || p.onPrev)) {
        e.preventDefault();
        (e.shiftKey ? p.onPrev : p.onNext)?.();
      } else if (e.key === "Enter") {
        p.onChange?.(tf.input.value);
      }
    },
  });
  const el = tf.el;
  tf.input.type = "search";
  const countEl = h("span", { class: "ui-search-count", "aria-live": "polite" });
  const clearBtn = createIconButton({ icon: "x", label: "Clear", size: "sm", onClick: () => setValue("") });
  clearBtn.el.tabIndex = -1;
  const hint = h("span", { class: "ui-search-hint" });
  function setValue(v) {
    tf.input.value = v;
    sync();
    p.onInput?.(v);
    p.onClear?.();
    tf.input.focus();
  }
  function sync() {
    const has = !!tf.input.value;
    clearBtn.el.hidden = !has;
    countEl.hidden = !has || p.count == null;
    hint.hidden = has || !p.shortcut;
  }
  function render() {
    clear(countEl, p.count ?? "");
    clear(hint, p.shortcut ? createKbd({ keys: p.shortcut }).el : null);
    clear(tf.trail, countEl, clearBtn.el, hint);
    tf.trail.hidden = false;
    sync();
  }
  render();
  return {
    el,
    input: tf.input,
    focus: () => tf.input.focus(),
    value: () => tf.input.value,
    update(patch: SearchFieldProps) {
      Object.assign(p, patch);
      const tfPatch = {};
      for (const k of ["value", "placeholder", "width", "disabled", "invalid"])
        if (k in patch) tfPatch[k] = patch[k];
      if (Object.keys(tfPatch).length) tf.update(tfPatch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- NumberField */

/**
 * createNumberField({ value, min, max, step = 1, unit, prefix, digits = 6, width, size, disabled,
 *                     format(v) -> string, parse(text) -> number, scrub = true, label,
 *                     onInput(v) (arrows, scrubbing), onChange(v) (Enter, blur, scrub end) })
 * Typed values commit on Enter and blur; Esc reverts. Up/Down step (Shift x10, Alt x0.1).
 * Dragging horizontally on the field (or on its prefix) scrubs without focusing it.
 */
export function createNumberField(props: NumberFieldProps = {}) {
  const p = { step: 1, scrub: true, ...props };
  const tf = createTextField({
    className: "ui-number",
    size: p.size,
    width: p.width,
    prefix: p.prefix,
    suffix: p.unit,
    label: p.label,
  });
  const { el, input } = tf;
  input.inputMode = "decimal";
  input.setAttribute("role", "spinbutton");
  let value = p.value ?? 0;
  const fmt = (v) => (p.format ? p.format(v) : formatNumber(v, { digits: p.digits }));
  const parse = (t) => (p.parse ? p.parse(t) : t.trim() === "" ? NaN : Number(t.trim().replace(/,/g, "")));
  const bound = (v) => clamp(v, p.min ?? -Infinity, p.max ?? Infinity);
  const snapStep = (v) => {
    const s = p.step;
    if (!s) return v;
    const base = p.min ?? 0;
    return +(Math.round((v - base) / s) * s + base).toPrecision(12);
  };
  function show() {
    input.value = fmt(value);
    input.setAttribute("aria-valuenow", String(value));
    el.classList.remove("is-invalid");
  }
  function set(v, final) {
    v = bound(v);
    if (v === value && !final) return;
    value = v;
    show();
    if (final) p.onChange?.(value);
    else p.onInput?.(value);
  }
  input.addEventListener("focus", () => {
    input.value = String(value);
    requestAnimationFrame(() => input.select());
  });
  input.addEventListener("input", () => {
    const v = parse(input.value);
    el.classList.toggle("is-invalid", Number.isNaN(v));
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const mult = e.shiftKey ? 10 : e.altKey ? 0.1 : 1;
      const cur = parse(input.value);
      const base = Number.isNaN(cur) ? value : cur;
      value = bound(+(base + (e.key === "ArrowUp" ? 1 : -1) * p.step * mult).toPrecision(12));
      input.value = String(value);
      p.onInput?.(value);
    } else if (e.key === "Enter") {
      e.preventDefault();
      commitTyped();
      input.select();
    } else if (e.key === "Escape") {
      input.value = String(value);
      el.classList.remove("is-invalid");
      input.blur();
    }
  });
  input.addEventListener("blur", () => {
    commitTyped();
    show();
  });
  let lastCommitted = value;
  function commitTyped() {
    const v = parse(input.value);
    if (Number.isNaN(v)) {
      input.value = String(value);
      el.classList.remove("is-invalid");
      return;
    }
    value = bound(v);
    input.value = String(value);
    if (value !== lastCommitted) {
      lastCommitted = value;
      p.onChange?.(value);
    }
  }
  // Scrub: press, move > 3 px horizontally, then every px is one step (Shift x10, Alt x0.1).
  el.addEventListener("pointerdown", (e) => {
    if (!p.scrub || p.disabled || e.button !== 0 || document.activeElement === input) return;
    e.preventDefault();
    const start = value;
    let scrubbing = false;
    drag(e, {
      cursor: "ew-resize",
      onMove(dx, dy, ev) {
        if (!scrubbing && Math.abs(dx) < 4) return;
        scrubbing = true;
        el.classList.add("is-scrubbing");
        const mult = ev.shiftKey ? 10 : ev.altKey ? 0.1 : 1;
        set(snapStep(start + Math.round(dx / 2) * p.step * mult), false);
      },
      onEnd() {
        el.classList.remove("is-scrubbing");
        if (scrubbing) {
          if (value !== lastCommitted) {
            lastCommitted = value;
            p.onChange?.(value);
          }
        } else input.focus();
      },
    });
  });
  function render() {
    tf.update({
      size: p.size,
      width: p.width,
      prefix: p.prefix,
      suffix: p.unit,
      disabled: p.disabled,
      label: p.label,
    });
    el.classList.toggle("is-scrubbable", !!p.scrub && !p.disabled);
    if (p.min != null) input.setAttribute("aria-valuemin", String(p.min));
    if (p.max != null) input.setAttribute("aria-valuemax", String(p.max));
    if (document.activeElement !== input) show();
  }
  render();
  return {
    el,
    input,
    value: () => value,
    focus: () => input.focus(),
    update(patch: NumberFieldProps) {
      Object.assign(p, patch);
      if ("value" in patch && patch.value != null) value = lastCommitted = patch.value;
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- Select */

/**
 * createSelect({ options: [{ value, label, detail?, icon?, disabled? } | { type: "separator" }],
 *                value, placeholder, width, size, disabled, label (aria), onChange(value) })
 * A button that opens a listbox menu. Up/Down on the closed control step through options.
 */
export function createSelect<Value = string>(props: SelectProps<Value> = {}) {
  const p = { size: "md", placeholder: "Select", ...props };
  const text = h("span", { class: "ui-select-text" });
  const lead = h("span", { class: "ui-select-icon" });
  const el = h(
    "button",
    { type: "button", class: "ui-select", "aria-haspopup": "listbox", "aria-expanded": "false" },
    lead,
    text,
    icon("chevron-down", { className: "ui-select-caret" }),
  );
  const real = () => p.options.filter((o) => o.type == null && !o.disabled);
  const menu = createMenu<SelectOption<Value> & { id?: Value; checked?: boolean }>({
    role: "listbox",
    anchorEl: el,
    onSelect: (it) => pick(it.value),
    onClose: () => el.setAttribute("aria-expanded", "false"),
  });
  el.addEventListener("click", () => openMenu());
  el.addEventListener("keydown", (e) => {
    if ((e.key === "ArrowDown" && e.altKey) || e.key === "F4") {
      e.preventDefault();
      openMenu();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const opts = real();
      const i = opts.findIndex((o) => o.value === p.value);
      const j = clamp(i + (e.key === "ArrowDown" ? 1 : -1), 0, opts.length - 1);
      if (opts[j]) pick(opts[j].value);
    }
  });
  function openMenu() {
    if (p.disabled) return;
    if (menu.isOpen()) return menu.close();
    menu.update({
      items: p.options.map((o) =>
        o.type ? o : { ...o, id: o.value, checked: o.value === p.value, label: o.label ?? String(o.value) },
      ),
      minWidth: el.offsetWidth,
    });
    el.setAttribute("aria-expanded", "true");
    menu.open(el, "bottom-start");
  }
  function pick(v) {
    if (v === p.value) return;
    p.value = v;
    render();
    p.onChange?.(v);
  }
  function render() {
    el.className = cx("ui-select", p.size !== "md" && `ui-select--${p.size}`, {
      "is-placeholder": cur() == null,
    });
    el.disabled = !!p.disabled;
    if (p.width) el.style.width = typeof p.width === "number" ? `${p.width}px` : p.width;
    const o = cur();
    clear(text, o ? (o.label ?? String(o.value)) : p.placeholder);
    clear(lead, o?.icon && icon(o.icon));
    lead.hidden = !o?.icon;
    if (p.label) el.setAttribute("aria-label", `${p.label}: ${o?.label ?? ""}`);
    setTip(el, p.title);
  }
  function cur() {
    return p.options.find((o) => o.type == null && o.value === p.value);
  }
  render();
  return {
    el,
    update(patch: SelectProps<Value>) {
      Object.assign(p, patch);
      render();
    },
    destroy() {
      menu.destroy();
      el.remove();
    },
  };
}

/* ---------------------------------------------------------------- Slider */

/**
 * createSlider({ min = 0, max = 1, value, step, log, ticks: number[] | count, tickLabels, format(v),
 *                width, disabled, label (aria), showValue, onInput(v), onChange(v) })
 * log maps position to value logarithmically (min must be > 0). Ticks are drawn at values.
 */
export function createSlider(props: SliderProps = {}) {
  const p = { min: 0, max: 1, value: 0, ...props };
  const fill = h("div", { class: "ui-slider-fill" });
  const thumb = h("div", { class: "ui-slider-thumb" });
  const ticksEl = h("div", { class: "ui-slider-ticks", "aria-hidden": "true" });
  const track = h("div", { class: "ui-slider-track" }, fill, ticksEl, thumb);
  const rail = h("div", { class: "ui-slider-rail", role: "slider", tabindex: "0" }, track);
  const valueEl = h("span", { class: "ui-slider-value" });
  const el = h("div", { class: "ui-slider" }, rail, valueEl);
  const d = disposer();
  const toPos = (v) => {
    if (p.log) return (Math.log(v) - Math.log(p.min)) / (Math.log(p.max) - Math.log(p.min));
    return (v - p.min) / (p.max - p.min || 1);
  };
  const fromPos = (t) => {
    t = clamp(t, 0, 1);
    let v = p.log
      ? Math.exp(Math.log(p.min) + t * (Math.log(p.max) - Math.log(p.min)))
      : p.min + t * (p.max - p.min);
    if (p.step && !p.log) v = Math.round((v - p.min) / p.step) * p.step + p.min;
    if (p.log) v = +v.toPrecision(3);
    return +clamp(v, p.min, p.max).toPrecision(12);
  };
  const fmt = (v) => (p.format ? p.format(v) : formatNumber(v, { digits: 3 }));
  // Every value change reaches onInput, so listeners that only follow live input still see
  // keyboard and click edits; final also commits it through onChange.
  function set(v, final) {
    v = clamp(v, p.min, p.max);
    const changed = v !== p.value;
    p.value = v;
    paint();
    if (changed) p.onInput?.(v);
    if (final) p.onChange?.(v);
  }
  function paint() {
    const t = clamp(toPos(p.value), 0, 1);
    fill.style.width = `${t * 100}%`;
    thumb.style.left = `${t * 100}%`;
    rail.setAttribute("aria-valuenow", String(p.value));
    rail.setAttribute("aria-valuetext", fmt(p.value));
    valueEl.textContent = p.showValue ? fmt(p.value) : "";
  }
  d.on(rail, "pointerdown", (e) => {
    if (p.disabled || e.button !== 0) return;
    e.preventDefault();
    rail.focus();
    const r = track.getBoundingClientRect();
    const at = (x) => fromPos((x - r.left) / r.width);
    set(at(e.clientX), false);
    el.classList.add("is-dragging");
    drag(e, {
      onMove: (dx, dy, ev) => set(at(ev.clientX), false),
      onEnd: () => {
        el.classList.remove("is-dragging");
        set(p.value, true);
      },
    });
  });
  d.on(rail, "keydown", (e) => {
    if (p.disabled) return;
    const n = p.log ? 0.02 : (p.step || (p.max - p.min) / 100) / (p.max - p.min || 1);
    const t = toPos(p.value);
    let nt = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") nt = t + n * (e.shiftKey ? 10 : 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") nt = t - n * (e.shiftKey ? 10 : 1);
    else if (e.key === "PageUp") nt = t + 0.1;
    else if (e.key === "PageDown") nt = t - 0.1;
    else if (e.key === "Home") nt = 0;
    else if (e.key === "End") nt = 1;
    if (nt == null) return;
    e.preventDefault();
    let v = fromPos(nt);
    if (v === p.value && p.step && !p.log) v = clamp(p.value + Math.sign(nt - t) * p.step, p.min, p.max);
    if (v !== p.value) set(v, true);
  });
  function render() {
    el.className = cx("ui-slider", {
      "is-disabled": p.disabled,
      "has-ticks": p.ticks,
      "has-labels": p.tickLabels,
    });
    if (p.width) el.style.width = typeof p.width === "number" ? `${p.width}px` : p.width;
    rail.setAttribute("aria-valuemin", String(p.min));
    rail.setAttribute("aria-valuemax", String(p.max));
    rail.setAttribute("aria-disabled", p.disabled ? "true" : "false");
    rail.tabIndex = p.disabled ? -1 : 0;
    if (p.label) rail.setAttribute("aria-label", p.label);
    let tv = [];
    if (Array.isArray(p.ticks)) tv = p.ticks;
    else if (typeof p.ticks === "number" && p.ticks > 1) {
      for (let i = 0; i < p.ticks; i++) tv.push(fromPos(i / (p.ticks - 1)));
    }
    clear(
      ticksEl,
      tv.map((v) =>
        h(
          "span",
          { class: "ui-slider-tick", style: { left: `${toPos(v) * 100}%` } },
          p.tickLabels && h("span", { class: "ui-slider-ticklabel" }, fmt(v)),
        ),
      ),
    );
    paint();
  }
  render();
  return {
    el,
    value: () => p.value,
    update(patch: SliderProps) {
      Object.assign(p, patch);
      render();
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}
