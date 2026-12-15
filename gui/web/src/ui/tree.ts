type TreeKey = string | number;
export interface TreeNode {
  id: TreeKey;
  label: string;
  icon?: string;
  count?: number;
  detail?: string;
  title?: string;
  children?: TreeNode[];
  muted?: boolean;
  tone?: string;
}
interface TreeAction {
  id: string;
  icon?: string;
  label?: string;
  pressed?: boolean;
  always?: boolean;
}

export interface TreeProps<Item> {
  roots?: Item[];
  expanded?: Iterable<TreeKey>;
  selected?: Iterable<TreeKey>;
  rowHeight?: number;
  indent?: number;
  multi?: boolean;
  label?: string;
  linked?: boolean;
  hovered?: TreeKey;
  trailing?: (node: Item) => TreeAction[];
  tooltip?: (node: Item) => string;
  /** navigated: the selection followed the keyboard cursor (arrows, Page, Home, End). */
  onSelect?: (ids: TreeKey[], node: Item, info: { navigated: boolean }) => void;
  onActivate?: (node: Item) => void;
  expandOnClick?: (node: Item) => boolean;
  onToggle?: (node: Item, expanded: boolean) => void;
  onHover?: (node: Item) => void;
  onAction?: (id: string, node: Item) => void;
  onContextMenu?: (node: Item, e: MouseEvent | KeyboardEvent) => void;
  onFocusChange?: (node: Item) => void;
}

// Virtualised tree with expand/collapse, counts, per-row trailing actions,
// keyboard navigation and multi-select. Only expanded branches are flattened.

import { h, cx, clear, disposer } from "./dom.js";
import { icon } from "./icons.js";
import { createVirtualList } from "./vlist.js";
import { formatInt } from "./format.js";

/**
 * createTree({ roots: Node[], expanded: Iterable<id>, selected: Iterable<id>, rowHeight = 24, indent = 14,
 *              multi = true, label, linked = false, hovered: id | null,
 *              trailing(node) -> [{ id, icon, label, pressed?, always? }],   // always: shown without hover
 *              tooltip(node) -> string | null,   // defaults to node.title; shown on the label
 *              onSelect(ids: id[], node, { navigated }), onActivate(node), onToggle(node, expanded), onHover(node | null),
 *              onAction(actionId, node), onContextMenu(node, event), onFocusChange(node) })
 * Node: { id, label, icon?, count?, detail?, title?, children?: Node[], muted?, tone?: "warning"|"failed"|... }
 * linked: the rows stand for model items, so the selection and the shared hover carry the
 *   viewport's selection and hover colours as a stripe. hovered marks the row hovered elsewhere.
 *   -> { el, reveal(id), scrollTo(id), select(ids), expand(id, open), expandAll(depth?), collapseAll(),
 *        selected() -> id[], nodeAt(rowEl) -> node, focus(), visibleCount(), update, destroy }
 * Keys: Up/Down, Home/End, PgUp/PgDn, Right expands or enters, Left collapses or goes to the parent,
 * Enter activates, Space selects (Ctrl+Space toggles), Shift extends, Ctrl+A selects all visible.
 */
export function createTree<Item extends TreeNode = TreeNode>(props: TreeProps<Item> = {}) {
  const p = { roots: [], rowHeight: 24, indent: 14, multi: true, ...props };
  let expanded = new Set(p.expanded ?? []);
  let selected = new Set(p.selected ?? []);
  let flat = []; // { node, depth, parent }
  let indexOf = new Map(); // id -> flat index
  let cursor = -1; // keyboard focus row
  let anchor = -1;
  let parents = null; // id -> parent node, built on demand for reveal()
  const uidBase = `ui-tree-${Math.random().toString(36).slice(2, 7)}`;
  const d = disposer();

  const list = createVirtualList({
    rowHeight: p.rowHeight,
    className: cx("ui-tree", { "ui-linked": p.linked }),
    role: "tree",
    label: p.label,
    createRow: () => h("div", { class: "ui-tree-row", role: "treeitem" }),
    renderRow,
  });
  const el = list.el;
  el.tabIndex = 0;
  if (p.multi) el.setAttribute("aria-multiselectable", "true");

  function flatten() {
    flat = [];
    indexOf = new Map();
    const walk = (nodes, depth, parent) => {
      for (const n of nodes) {
        indexOf.set(n.id, flat.length);
        flat.push({ node: n, depth, parent });
        if (n.children?.length && expanded.has(n.id)) walk(n.children, depth + 1, n);
      }
    };
    walk(p.roots, 0, null);
    list.setCount(flat.length);
  }

  function renderRow(row, i) {
    const { node: n, depth } = flat[i];
    const hasKids = !!n.children?.length;
    const open = hasKids && expanded.has(n.id);
    const sel = selected.has(n.id);
    row.className = cx("ui-tree-row", {
      "is-selected": sel,
      "is-cursor": i === cursor,
      "is-muted": n.muted,
      "is-hover": p.hovered != null && p.hovered === n.id,
      [`is-${n.tone}`]: n.tone,
    });
    row.id = `${uidBase}-${i}`;
    row.dataset.id = n.id;
    const tip = p.tooltip ? p.tooltip(n) : n.title;
    row.setAttribute("aria-level", depth + 1);
    row.setAttribute("aria-selected", sel ? "true" : "false");
    if (hasKids) row.setAttribute("aria-expanded", open ? "true" : "false");
    else row.removeAttribute("aria-expanded");
    row.style.paddingLeft = `${4 + depth * p.indent}px`;
    const acts = p.trailing ? p.trailing(n) : null;
    clear(
      row,
      h(
        "span",
        { class: "ui-tree-twisty", dataset: { twisty: "1" } },
        hasKids ? icon(open ? "caret-down" : "caret-right") : null,
      ),
      n.icon && icon(n.icon, { className: "ui-tree-icon" }),
      h("span", { class: "ui-tree-label", "data-tip": tip || null }, n.label),
      n.detail != null && h("span", { class: "ui-tree-detail" }, n.detail),
      acts?.length > 0 &&
        h(
          "span",
          { class: "ui-tree-actions" },
          acts.map((a) =>
            h(
              "span",
              {
                class: cx("ui-tree-action", { "is-pressed": a.pressed, "is-always": a.always }),
                role: "button",
                "aria-label": a.label,
                "data-tip": a.label,
                dataset: { action: a.id },
              },
              icon(a.icon),
            ),
          ),
        ),
      n.count != null &&
        h("span", { class: "ui-tree-count" }, typeof n.count === "number" ? formatInt(n.count) : n.count),
    );
  }

  function repaint() {
    list.refresh();
    const r = cursor >= 0 ? `${uidBase}-${cursor}` : null;
    if (r) el.setAttribute("aria-activedescendant", r);
    else el.removeAttribute("aria-activedescendant");
  }

  function setCursor(i, scroll = true) {
    if (!flat.length) return;
    cursor = Math.max(0, Math.min(flat.length - 1, i));
    if (scroll) list.scrollToIndex(cursor);
    repaint();
    p.onFocusChange?.(flat[cursor].node);
  }

  function emitSelect(node, navigated = false) {
    p.onSelect?.([...selected], node, { navigated });
  }

  function selectRange(a, b) {
    const [lo, hi] = a < b ? [a, b] : [b, a];
    selected = new Set();
    for (let k = lo; k <= hi; k++) selected.add(flat[k].node.id);
  }

  function clickSelect(i, ev) {
    const n = flat[i].node;
    if (p.multi && ev.shiftKey && anchor >= 0) selectRange(anchor, i);
    else if (p.multi && (ev.ctrlKey || ev.metaKey)) {
      selected.has(n.id) ? selected.delete(n.id) : selected.add(n.id);
      anchor = i;
    } else {
      selected = new Set([n.id]);
      anchor = i;
    }
    cursor = i;
    repaint();
    emitSelect(n);
  }

  function toggle(i: number, open?: boolean) {
    const n = flat[i]?.node;
    if (!n?.children?.length) return;
    const now = expanded.has(n.id);
    const next = open ?? !now;
    if (next === now) return;
    next ? expanded.add(n.id) : expanded.delete(n.id);
    const keep = flat[cursor]?.node.id;
    flatten();
    if (keep != null && indexOf.has(keep)) cursor = indexOf.get(keep);
    repaint();
    p.onToggle?.(n, next);
  }

  d.on(el, "pointerdown", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-tree-row");
    if (!row) return;
    const i = list.indexOf(row);
    if (i < 0) return;
    const act = (e.target as Element).closest<HTMLElement>(".ui-tree-action");
    if (act) {
      e.preventDefault();
      e.stopPropagation();
      p.onAction?.(act.dataset.action, flat[i].node);
      return;
    }
    if ((e.target as Element).closest<HTMLElement>("[data-twisty]")) {
      e.preventDefault();
      el.focus({ preventScroll: true });
      cursor = i;
      toggle(i);
      return;
    }
    if (e.button === 0 && flat[i].node.children?.length && p.expandOnClick?.(flat[i].node)) return;
    if (e.button === 2 && selected.has(flat[i].node.id)) return;
    if (e.button === 0 || e.button === 2) clickSelect(i, e);
  });
  // Selection repaints the label on pointerdown, so a click or dblclick may never
  // reach the row. Use the browser's press count and verify both presses hit the same item.
  let firstPress: TreeKey | null = null;
  d.on(el, "mousedown", (e) => {
    const target = e.target as Element;
    const previous = firstPress;
    firstPress = null;
    if (e.button !== 0 || target.closest(".ui-tree-action, [data-twisty]")) return;
    const row = target.closest<HTMLElement>(".ui-tree-row");
    const i = row ? list.indexOf(row) : -1;
    if (i < 0) return;
    const node = flat[i].node;
    if (node.children?.length && p.expandOnClick?.(node)) {
      if (e.detail > 1) return;
      e.preventDefault();
      el.focus({ preventScroll: true });
      cursor = i;
      toggle(i);
    } else if (e.detail === 1) firstPress = node.id;
    else if (e.detail === 2 && previous === node.id) {
      e.preventDefault();
      if (p.onActivate) p.onActivate(node);
      else toggle(i);
    }
  });
  let hoverRow = null;
  d.on(el, "pointermove", (e) => {
    if (!p.onHover) return;
    const row = (e.target as Element).closest<HTMLElement>(".ui-tree-row");
    const i = row ? list.indexOf(row) : -1;
    const n = i >= 0 ? (flat[i]?.node ?? null) : null;
    if (n === hoverRow) return;
    hoverRow = n;
    p.onHover(n);
  });
  d.on(el, "pointerleave", () => {
    if (hoverRow == null) return;
    hoverRow = null;
    p.onHover?.(null);
  });
  d.on(el, "contextmenu", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-tree-row");
    if (!row || !p.onContextMenu) return;
    const i = list.indexOf(row);
    if (i >= 0) p.onContextMenu(flat[i].node, e);
  });
  d.on(el, "focus", () => {
    if (cursor < 0 && flat.length) {
      const s = flat.findIndex((f) => selected.has(f.node.id));
      cursor = s >= 0 ? s : 0;
      repaint();
    }
  });
  d.on(el, "keydown", (e) => {
    if (!flat.length) return;
    const page = Math.max(1, Math.floor(el.clientHeight / p.rowHeight) - 1);
    const i = cursor < 0 ? 0 : cursor;
    let to = null;
    switch (e.key) {
      case "ArrowDown":
        to = i + 1;
        break;
      case "ArrowUp":
        to = i - 1;
        break;
      case "PageDown":
        to = i + page;
        break;
      case "PageUp":
        to = i - page;
        break;
      case "Home":
        to = 0;
        break;
      case "End":
        to = flat.length - 1;
        break;
      case "ArrowRight": {
        const n = flat[i].node;
        if (n.children?.length && !expanded.has(n.id)) toggle(i, true);
        else if (n.children?.length) to = i + 1;
        break;
      }
      case "ArrowLeft": {
        const { node: n, parent } = flat[i];
        if (n.children?.length && expanded.has(n.id)) toggle(i, false);
        else if (parent) to = indexOf.get(parent.id);
        break;
      }
      case "Enter":
        p.onActivate ? p.onActivate(flat[i].node) : toggle(i);
        break;
      case " ":
        clickSelect(i, { ctrlKey: e.ctrlKey || e.metaKey, shiftKey: e.shiftKey });
        break;
      case "a":
        if ((e.ctrlKey || e.metaKey) && p.multi) {
          selected = new Set(flat.map((f) => f.node.id));
          repaint();
          emitSelect(flat[i].node);
          break;
        }
        return;
      case "ContextMenu":
        p.onContextMenu?.(flat[i].node, Object.assign(e, { target: list.rowAt(i) ?? el }));
        break;
      default:
        return;
    }
    e.preventDefault();
    if (to == null) return;
    to = Math.max(0, Math.min(flat.length - 1, to));
    if (e.shiftKey && p.multi) {
      if (anchor < 0) anchor = i;
      selectRange(anchor, to);
      setCursor(to);
      emitSelect(flat[to].node);
    } else if (e.ctrlKey || e.metaKey) setCursor(to);
    else {
      selected = new Set([flat[to].node.id]);
      anchor = to;
      setCursor(to);
      emitSelect(flat[to].node, true);
    }
  });

  function buildParents() {
    parents = new Map();
    const walk = (nodes, parent) => {
      for (const n of nodes) {
        if (parent) parents.set(n.id, parent);
        if (n.children) walk(n.children, n);
      }
    };
    walk(p.roots, null);
  }

  function reveal(id, align = "center") {
    if (!parents) buildParents();
    let changed = false;
    for (let a = parents.get(id); a; a = parents.get(a.id)) {
      if (!expanded.has(a.id)) {
        expanded.add(a.id);
        changed = true;
      }
    }
    if (changed) flatten();
    const i = indexOf.get(id);
    if (i == null) return false;
    cursor = i;
    list.scrollToIndex(i, align);
    repaint();
    return true;
  }

  flatten();
  return {
    el,
    reveal,
    scrollTo(id, align = "nearest") {
      const i = indexOf.get(id);
      if (i != null) list.scrollToIndex(i, align);
    },
    select(ids, { reveal: rev = false } = {}) {
      selected = new Set(ids);
      if (rev && ids.length) reveal(ids[ids.length - 1], "nearest");
      repaint();
    },
    expand(id, open = true) {
      const i = indexOf.get(id);
      if (i != null) toggle(i, open);
      else if (open) {
        expanded.add(id);
        flatten();
      }
    },
    expandAll(maxDepth = Infinity) {
      const walk = (nodes, depth) => {
        for (const n of nodes) {
          if (n.children?.length && depth < maxDepth) {
            expanded.add(n.id);
            walk(n.children, depth + 1);
          }
        }
      };
      walk(p.roots, 0);
      flatten();
    },
    collapseAll() {
      expanded.clear();
      cursor = -1;
      flatten();
    },
    selected: () => [...selected],
    nodeAt(rowEl) {
      const i = rowEl ? list.indexOf(rowEl) : -1;
      return i >= 0 ? (flat[i]?.node ?? null) : null;
    },
    expanded: () => [...expanded],
    visibleCount: () => flat.length,
    focus: () => el.focus(),
    refresh: () => repaint(),
    update(patch: TreeProps<Item>) {
      Object.assign(p, patch);
      if ("expanded" in patch) expanded = new Set(patch.expanded);
      if ("selected" in patch) selected = new Set(patch.selected);
      if ("roots" in patch) parents = null;
      if ("roots" in patch || "expanded" in patch) flatten();
      if ("rowHeight" in patch) list.update({ rowHeight: p.rowHeight });
      if ("linked" in patch) el.classList.toggle("ui-linked", !!p.linked);
      if ("roots" in patch) hoverRow = null;
      repaint();
    },
    destroy() {
      d.run();
      list.destroy();
    },
  };
}
