import { type ComponentContent, nodeOf } from "./layout.js";
import type { ButtonProps } from "./controls.js";
interface DialogAction extends Omit<ButtonProps, "onClick"> {
  onClick?: (close: () => void) => void;
  autofocus?: boolean;
}
interface PaletteCommand {
  id: string;
  title: string;
  group?: string;
  shortcut?: string;
  icon?: string;
  keywords?: string | string[];
  hint?: string;
  detail?: string;
  tip?: string;
  disabled?: boolean;
}
interface RankedCommand<Command> {
  head?: string;
  cmd?: Command;
  indices?: number[];
}

export interface DialogProps {
  width?: number;
  dismissable?: boolean;
  actions?: DialogAction[];
  onClose?: (reason: string) => void;
  title?: string;
  body?: ComponentContent;
  footer?: ComponentContent;
}

export interface CommandPaletteProps<Command> {
  commands?: Command[];
  placeholder?: string;
  searchAccessory?: HTMLElement;
  recent?: string[];
  icon?: string;
  label?: string;
  runLabel?: string;
  rank?: (query: string, commands: Command[]) => RankedCommand<Command>[];
  emptyText?: (query: string) => string;
  countText?: (query: string, matches: number, total: number) => string;
  onRun?: (command: Command) => void;
  onClose?: () => void;
}

// Modal Dialog (native <dialog>: focus trap, inert page, Esc) and the Command Palette.

import { h, cx, clear, highlight, disposer } from "./dom.js";
import { icon } from "./icons.js";
import { createButton, createIconButton, createKbd } from "./controls.js";
import { fuzzyFilter } from "./text.js";
import { createVirtualList } from "./vlist.js";

// Wrap only the ends of the palette's tab order. Quick Open also has filter controls.
function wrapTab(root: HTMLElement, e: KeyboardEvent) {
  if (e.key !== "Tab" || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey) return;
  const items = [...root.querySelectorAll<HTMLElement>("input, button, [tabindex]")].filter(
    (n) => n.tabIndex >= 0 && n.getClientRects().length && !n.matches(":disabled") && !n.closest("[inert]"),
  );
  if (document.activeElement !== (e.shiftKey ? items[0] : items.at(-1))) return;
  e.preventDefault();
  (e.shiftKey ? items.at(-1) : items[0])?.focus();
}

/**
 * createDialog({ title, body: Node | component, actions: [{ label, variant, onClick(close), autofocus, disabled }],
 *                width = 440, dismissable = true, onClose(reason: "action"|"escape"|"backdrop"|"close") })
 *   -> { el, open(), close(), isOpen(), update, destroy }
 * The first action marked autofocus (else the first field, else the last action) gets focus on open.
 * Focus returns to the opener on close.
 */
export function createDialog(props: DialogProps = {}) {
  const p = { width: 440, dismissable: true, actions: [], ...props };
  const el = h("dialog", { class: "ui-dialog" });
  let returnFocus = null;
  let reason = "close";
  el.addEventListener("cancel", (e) => {
    if (!p.dismissable) e.preventDefault();
    reason = "escape";
  });
  const resize = new ResizeObserver(() => {
    const field = document.activeElement;
    if (field instanceof HTMLElement && el.querySelector(".ui-dialog-body")?.contains(field))
      field.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
  el.addEventListener("close", () => {
    resize.disconnect();
    p.onClose?.(reason);
    if (returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
  });
  el.addEventListener("pointerdown", (e) => {
    if (e.target === el && p.dismissable) {
      const r = el.getBoundingClientRect();
      const inside =
        e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
      if (!inside) close("backdrop");
    }
  });
  function close(why = "action") {
    reason = why;
    if (el.open) el.close();
  }
  function render() {
    el.style.width = `${p.width}px`;
    el.setAttribute("aria-label", p.title ?? "Dialog");
    const acts = p.actions.map((a) => {
      const b = createButton({
        variant: "default",
        ...a,
        onClick: () => (a.onClick ? a.onClick(close) : close("action")),
      });
      if (a.autofocus) b.el.autofocus = true;
      return b.el;
    });
    clear(
      el,
      h(
        "header",
        { class: "ui-dialog-head" },
        h("h2", { class: "ui-dialog-title" }, p.title),
        p.dismissable && createIconButton({ icon: "x", label: "Close", onClick: () => close("close") }).el,
      ),
      h("div", { class: "ui-dialog-body" }, nodeOf(p.body) ?? null),
      acts.length > 0 &&
        h(
          "footer",
          { class: "ui-dialog-foot" },
          nodeOf(p.footer) ?? h("span"),
          h("div", { class: "ui-dialog-actions" }, acts),
        ),
    );
  }
  render();
  return {
    el,
    open() {
      if (el.open) return;
      returnFocus = document.activeElement;
      if (!el.isConnected) document.body.append(el);
      reason = "close";
      el.showModal();
      resize.observe(el);
      const af =
        el.querySelector<HTMLElement>("[autofocus]") ??
        el.querySelector<HTMLElement>(
          ".ui-dialog-body input, .ui-dialog-body textarea, .ui-dialog-body select",
        );
      (af ?? el.querySelector<HTMLElement>(".ui-dialog-actions .ui-btn:last-child"))?.focus();
    },
    close,
    isOpen: () => el.open,
    update(patch: DialogProps) {
      Object.assign(p, patch);
      render();
    },
    destroy() {
      if (el.open) el.close();
      resize.disconnect();
      el.remove();
    },
  };
}

/**
 * createCommandPalette({ commands: [{ id, title, group?, shortcut?, icon?, keywords?, hint?, detail?, tip?, disabled? }],
 *                        placeholder, recent: id[] (shown first when the query is empty), onRun(command), onClose(),
 *                        rank(query, commands) -> [{ head: label } | { cmd, indices? }],
 *                        icon = "search", label = "Command palette", runLabel = "Run",
 *                        emptyText(query) -> string, countText(query, matches, total) -> string })
 *   -> { el, open(query?), close(), isOpen(), update, destroy }
 * Empty query: commands grouped by group (recent first). Typing: one ranked list, group shown on the right.
 * rank replaces both listings with your own rows (a picker over files, for example); detail is
 * muted text on the right of a row and tip its tooltip.
 * Up/Down, PgUp/PgDn, Home/End, Enter runs, Esc closes. Disabled commands stay visible but cannot run.
 */
export function createCommandPalette<Command extends PaletteCommand = PaletteCommand>(
  props: CommandPaletteProps<Command> = {},
) {
  const p = {
    commands: [],
    placeholder: "Type a command or search",
    recent: [],
    icon: "search",
    label: "Command palette",
    runLabel: "Run",
    ...props,
  };
  const input = h("input", {
    class: "ui-palette-input",
    type: "text",
    spellcheck: false,
    autocomplete: "off",
    role: "combobox",
    "aria-expanded": "true",
    "aria-autocomplete": "list",
  });
  let rows = []; // { kind: "head", label } | { kind: "cmd", cmd, indices }
  let active = -1;
  const lid = `ui-pal-${Math.random().toString(36).slice(2, 7)}`;
  const list = createVirtualList({
    rowHeight: 28,
    className: "ui-palette-list",
    role: "listbox",
    createRow: () => h("div", { class: "ui-palette-row" }),
    renderRow,
  });
  list.el.id = lid;
  list.el.tabIndex = -1;
  input.setAttribute("aria-controls", lid);
  const countEl = h("span", { class: "ui-palette-count" });
  const emptyEl = h("div", { class: "ui-palette-empty" });
  const runHint = h("span", null, p.runLabel);
  const foot = h(
    "div",
    { class: "ui-palette-foot" },
    hint("ArrowUp", "ArrowDown", "Navigate"),
    h("span", { class: "ui-palette-hint" }, createKbd({ keys: "Enter" }).el, runHint),
    hint("Esc", null, "Close"),
    countEl,
  );
  const searchIcon = h("span", { class: "ui-palette-search-icon" }, icon(p.icon));
  const el = h(
    "dialog",
    { class: "ui-palette", "aria-label": p.label },
    h("div", { class: "ui-palette-search" }, searchIcon, input, p.searchAccessory),
    list.el,
    emptyEl,
    foot,
  );
  const d = disposer();

  function hint(a, b, label) {
    return h(
      "span",
      { class: "ui-palette-hint" },
      createKbd({ keys: a }).el,
      b && createKbd({ keys: b }).el,
      h("span", null, label),
    );
  }

  function renderRow(row, i) {
    const r = rows[i];
    if (r.kind === "head") {
      row.className = "ui-palette-row is-head";
      row.removeAttribute("role");
      clear(row, r.label);
      return;
    }
    const c = r.cmd;
    row.className = cx("ui-palette-row", { "is-active": i === active, "is-disabled": c.disabled });
    row.setAttribute("role", "option");
    row.id = `${lid}-${i}`;
    row.setAttribute("aria-selected", i === active ? "true" : "false");
    clear(
      row,
      h("span", { class: "ui-palette-icon" }, c.icon ? icon(c.icon) : null),
      h("span", { class: "ui-palette-title" }, highlight(c.title, r.indices)),
      c.hint && h("span", { class: "ui-palette-hint-text" }, c.hint),
      // The detail (often a folder path) gives way to the title and loses its start, not its end.
      c.detail != null &&
        h("span", { class: "ui-palette-group ui-palette-detail" }, h("bdi", { dir: "ltr" }, c.detail)),
      c.detail == null && input.value && c.group && h("span", { class: "ui-palette-group" }, c.group),
      c.shortcut && createKbd({ keys: c.shortcut }).el,
    );
    if (c.tip) row.dataset.tip = c.tip;
    else delete row.dataset.tip;
  }

  function filter() {
    const q = input.value.trim();
    rows = [];
    if (p.rank) {
      for (const r of p.rank(q, p.commands))
        rows.push(
          r.head != null
            ? { kind: "head", label: r.head }
            : { kind: "cmd", cmd: r.cmd, indices: r.indices ?? [] },
        );
    } else if (!q) {
      const byId = new Map(p.commands.map((c) => [c.id, c]));
      const rec = p.recent.map((id) => byId.get(id)).filter(Boolean);
      if (rec.length) {
        rows.push({ kind: "head", label: "Recent" });
        for (const c of rec) rows.push({ kind: "cmd", cmd: c, indices: [] });
      }
      const groups = new Map();
      for (const c of p.commands) {
        const g = c.group ?? "Commands";
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push(c);
      }
      for (const [g, cs] of groups) {
        rows.push({ kind: "head", label: g });
        for (const c of cs) rows.push({ kind: "cmd", cmd: c, indices: [] });
      }
    } else {
      const res = fuzzyFilter(p.commands, q, (c) => c.title);
      // Also match on group and keywords, ranked below title hits.
      const seen = new Set(res.map((r) => r.item));
      const extra = fuzzyFilter(
        p.commands.filter((c) => !seen.has(c)),
        q,
        (c) => `${c.group ?? ""} ${c.keywords ?? ""}`,
      );
      for (const r of res) rows.push({ kind: "cmd", cmd: r.item, indices: r.indices, score: r.score });
      for (const r of extra) rows.push({ kind: "cmd", cmd: r.item, indices: [], score: r.score - 2000 });
      rows.sort((a, b) => (a.cmd.disabled ? 1 : 0) - (b.cmd.disabled ? 1 : 0) || b.score - a.score);
    }
    const n = rows.filter((r) => r.kind === "cmd").length;
    countEl.textContent = p.countText
      ? p.countText(q, n, p.commands.length)
      : q
        ? `${n} of ${p.commands.length}`
        : `${p.commands.length} commands`;
    emptyEl.hidden = n > 0;
    emptyEl.textContent = n ? "" : p.emptyText ? p.emptyText(q) : `No command matches “${q}”`;
    list.el.hidden = n === 0;
    list.el.style.height = `${Math.min(rows.length, 14) * 28}px`;
    list.setCount(rows.length);
    setActive(
      rows.findIndex((r) => r.kind === "cmd" && !r.cmd.disabled),
      true,
    );
  }

  function setActive(i, scroll) {
    active = i;
    if (i >= 0) input.setAttribute("aria-activedescendant", `${lid}-${i}`);
    else input.removeAttribute("aria-activedescendant");
    if (scroll && i >= 0) {
      // Keep the group heading above the first item visible.
      list.scrollToIndex(i > 0 && rows[i - 1].kind === "head" ? i - 1 : i);
      list.scrollToIndex(i);
    }
    list.refresh();
  }

  function move(dir, steps = 1) {
    let i = active;
    for (let s = 0; s < steps; s++) {
      let j = i;
      do j += dir;
      while (j >= 0 && j < rows.length && (rows[j].kind !== "cmd" || rows[j].cmd.disabled));
      if (j < 0 || j >= rows.length) break;
      i = j;
    }
    setActive(i, true);
  }

  function run(i) {
    const r = rows[i];
    if (!r || r.kind !== "cmd" || r.cmd.disabled) return;
    close();
    p.onRun?.(r.cmd);
  }

  d.on(input, "input", filter);
  d.on(input, "keydown", (e) => {
    const page = Math.max(1, Math.floor(list.el.clientHeight / 28) - 1);
    if (e.key === "ArrowDown") move(1);
    else if (e.key === "ArrowUp") move(-1);
    else if (e.key === "PageDown") move(1, page);
    else if (e.key === "PageUp") move(-1, page);
    else if (e.key === "Enter") run(active);
    else return;
    e.preventDefault();
  });
  d.on(list.el, "pointermove", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-palette-row");
    const i = row ? list.indexOf(row) : -1;
    if (i >= 0 && i !== active && rows[i].kind === "cmd" && !rows[i].cmd.disabled) setActive(i, false);
  });
  d.on(list.el, "click", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-palette-row");
    const i = row ? list.indexOf(row) : -1;
    if (i >= 0) run(i);
  });
  d.on(el, "pointerdown", (e) => {
    if (e.target === el) close();
  });
  d.on(el, "keydown", (e) => wrapTab(el, e));
  d.on(el, "close", () => p.onClose?.());
  let returnFocus = null;
  function close() {
    if (el.open) el.close();
    if (returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
  }
  return {
    el,
    open(query = "") {
      if (!el.isConnected) document.body.append(el);
      if (!el.open) {
        returnFocus = document.activeElement;
        el.showModal();
      }
      input.value = query;
      input.placeholder = p.placeholder;
      filter();
      input.focus();
      input.select();
    },
    close,
    focusSearch: () => input.focus(),
    isOpen: () => el.open,
    update(patch: CommandPaletteProps<Command>) {
      Object.assign(p, patch);
      if (patch.placeholder != null) input.placeholder = patch.placeholder;
      if ("icon" in patch) clear(searchIcon, icon(p.icon));
      if ("label" in patch) el.setAttribute("aria-label", p.label);
      if ("runLabel" in patch) runHint.textContent = p.runLabel;
      if (el.open) filter();
    },
    destroy() {
      d.run();
      close();
      el.remove();
    },
  };
}
