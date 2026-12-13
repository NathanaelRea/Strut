import type { DomChild } from "./dom.js";
import type { SelectOption } from "./fields.js";
interface PropertyRow {
  label: string;
  value?: unknown;
  unit?: string;
  kind?: string;
  digits?: number;
  tone?: string;
  title?: string;
  shortLabel?: string;
  detail?: string;
  onActivate?: (e: MouseEvent) => void;
  copy?: string | boolean;
  node?: DomChild;
  na?: boolean | string;
  edit?: {
    type?: string;
    min?: number;
    max?: number;
    step?: number;
    options?: SelectOption<unknown>[];
    onChange?: (value) => void;
  };
}
interface PropertySection {
  id: string;
  title?: string;
  meta?: DomChild;
  collapsed?: boolean;
  columns?: string[];
  rows: PropertyRow[];
}

export interface PropertyGridProps {
  sections?: PropertySection[];
  digits?: number;
  labelWidth?: string;
  onCopy?: (text: string, row: PropertyRow) => void;
  onToggle?: (id: string, collapsed: boolean) => void;
}

// Property grid: collapsible sections of label/value rows. Values copy on click
// (full precision), vectors line up as x y z columns, rows may hold editors.

import { h, cx, clear, copyText } from "./dom.js";
import { icon } from "./icons.js";
import { formatNumber, formatInt } from "./format.js";
import { setTip } from "./controls.js";
import { createNumberField, createTextField, createSelect } from "./fields.js";

/**
 * createPropertyGrid({ sections, digits = 4, labelWidth = "42%", onCopy(text), onToggle(sectionId, collapsed) })
 * Section: { id, title, meta?, collapsed?, columns?: ["x", "y", "z"], rows: Row[] }
 * Row: { label, value, unit?, kind?: "text"|"number"|"int"|"vector"|"mono"|"tag"|"node",
 *        digits?, tone?, title?, shortLabel?, detail? (secondary line), onActivate? (whole-row button), copy? (text to copy; default derived), node? (custom Node),
 *        na?: true | string (a muted "not available" value, or your wording; title is its tooltip),
 *        edit?: { type: "number"|"text"|"select", min, max, step, options, onChange(v) } }
 * A null or undefined value renders as an en dash and does not copy.
 *   -> { el, update, destroy }
 */
export function createPropertyGrid(props: PropertyGridProps = {}) {
  const p = { sections: [], digits: 4, labelWidth: "34%", ...props };
  const el = h("div", { class: "ui-props" });
  const collapsed = new Map();
  const editors = [];

  const fmt = (v, row) => {
    if (v == null) return "–";
    if (row.kind === "int" || (Number.isInteger(v) && row.kind !== "number")) return formatInt(v);
    if (typeof v === "number") return formatNumber(v, { digits: row.digits ?? p.digits });
    return String(v);
  };
  const raw = (v) =>
    Array.isArray(v) ? v.map((x) => (x == null ? "" : String(x))).join("\t") : v == null ? "" : String(v);

  function valueCell(row, section) {
    if (row.onActivate)
      return h(
        "span",
        { class: "ui-props-action-value" },
        h("span", null, row.value),
        h("small", null, row.detail),
      );
    if (row.node) return h("div", { class: "ui-props-value" }, row.node.el ?? row.node);
    if (row.na) {
      const cell = h(
        "div",
        { class: "ui-props-value is-na" },
        h("span", { class: "ui-props-text" }, row.na === true ? "not available" : row.na),
      );
      if (row.title !== null) setTip(cell, row.title ?? "Not available with this engine");
      return cell;
    }
    if (row.edit) {
      const e = row.edit;
      let ed;
      if (e.type === "select")
        ed = createSelect({
          options: e.options,
          value: row.value,
          size: "sm",
          width: "100%",
          onChange: e.onChange,
        });
      else if (e.type === "text")
        ed = createTextField({ value: row.value ?? "", size: "sm", width: "100%", onChange: e.onChange });
      else
        ed = createNumberField({
          value: row.value,
          min: e.min,
          max: e.max,
          step: e.step ?? 1,
          unit: row.unit,
          size: "sm",
          width: "100%",
          onChange: e.onChange,
          label: row.label,
        });
      editors.push(ed);
      return h("div", { class: "ui-props-value is-edit" }, ed.el);
    }
    const isVec = Array.isArray(row.value);
    const copyable = row.value != null && row.copy !== false;
    const cell = h(
      "div",
      {
        class: cx("ui-props-value", {
          "is-vector": isVec,
          "is-num": isVec || typeof row.value === "number",
          "is-mono": row.kind === "mono",
          "is-copy": copyable,
          [`is-${row.tone}`]: row.tone,
        }),
        role: copyable ? "button" : null,
        tabindex: copyable ? "0" : null,
        style: isVec ? { gridTemplateColumns: `repeat(${row.value.length}, 1fr)` } : null,
      },
      isVec
        ? row.value.map((v, i) =>
            h(
              "span",
              { title: v == null ? null : String(v) },
              section.columns?.[i] &&
                h("small", { class: "ui-props-axis" }, row.axes?.[i] ?? section.columns[i]),
              fmt(v, row),
            ),
          )
        : row.kind === "tag"
          ? h("span", { class: "ui-tag ui-tag--neutral" }, fmt(row.value, row))
          : h("span", { class: "ui-props-text" }, fmt(row.value, row)),
      row.unit && !isVec && h("span", { class: "ui-props-unit" }, row.unit),
    );
    if (copyable) {
      const text = row.copy ?? raw(row.value);
      const doCopy = async () => {
        await copyText(text);
        cell.classList.add("is-copied");
        setTimeout(() => cell.classList.remove("is-copied"), 900);
        p.onCopy?.(text, row);
      };
      cell.addEventListener("click", doCopy);
      cell.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          doCopy();
        }
      });
      setTip(cell, row.title ?? "Click to copy");
    }
    return cell;
  }

  function render() {
    for (const e of editors.splice(0)) e.destroy();
    el.style.setProperty("--props-label", p.labelWidth);
    clear(
      el,
      p.sections.map((s) => {
        const isCol = collapsed.has(s.id) ? collapsed.get(s.id) : !!s.collapsed;
        const head = h(
          "button",
          { type: "button", class: "ui-props-section", "aria-expanded": String(!isCol) },
          icon(isCol ? "caret-right" : "caret-down", { className: "ui-props-caret" }),
          h("span", { class: "ui-props-section-title" }, s.title),
          s.meta != null && h("span", { class: "ui-props-section-meta" }, s.meta),
        );
        head.addEventListener("click", () => {
          collapsed.set(s.id, !isCol);
          render();
          p.onToggle?.(s.id, !isCol);
        });
        const body = isCol
          ? null
          : h(
              "div",
              { class: "ui-props-body", role: "table", "aria-label": s.title },
              s.columns &&
                h(
                  "div",
                  { class: "ui-props-row ui-props-colhead", role: "row" },
                  h("div", { class: "ui-props-label" }),
                  h(
                    "div",
                    {
                      class: "ui-props-value is-vector is-num",
                      style: { gridTemplateColumns: `repeat(${s.columns.length}, 1fr)` },
                    },
                    s.columns.map((c) => h("span", null, c)),
                  ),
                ),
              s.rows.map((row) =>
                h(
                  row.onActivate ? "button" : "div",
                  {
                    class: cx("ui-props-row", { "is-action": !!row.onActivate }),
                    role: row.onActivate ? null : "row",
                    type: row.onActivate ? "button" : null,
                    onClick: row.onActivate,
                  },
                  h(
                    "div",
                    { class: "ui-props-label", role: "rowheader" },
                    h("span", { title: row.label }, row.shortLabel ?? row.label),
                    row.unit && Array.isArray(row.value) && h("span", { class: "ui-props-unit" }, row.unit),
                  ),
                  valueCell(row, s),
                ),
              ),
            );
        return h("section", { class: cx("ui-props-group", { "is-collapsed": isCol }) }, head, body);
      }),
    );
  }
  render();
  return {
    el,
    update(patch: PropertyGridProps) {
      Object.assign(p, patch);
      render();
    },
    destroy() {
      for (const e of editors) e.destroy();
      el.remove();
    },
  };
}
