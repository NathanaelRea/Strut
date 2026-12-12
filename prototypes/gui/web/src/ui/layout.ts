import type { DomChild } from "./dom.js";
export type ComponentContent = DomChild | { el: Node } | (() => DomChild);
type DockActions = ComponentContent[] | (() => ComponentContent[]);
interface DockTab {
  id: string;
  title: string;
  icon?: string;
  closable?: boolean;
  badge?: number | string;
  badgeTone?: string;
  tone?: string;
  tooltip?: string;
  content?: ComponentContent;
  actions?: DockActions;
}
interface ToolbarDecoration {
  type?: string;
  text?: string;
  node?: ComponentContent;
  priority?: number;
}
type ToolbarItem = ComponentContent | ToolbarDecoration;
interface StatusItem {
  id: string;
  text?: DomChild;
  hidden?: boolean;
  shortcut?: string;
  icon?: string;
  tone?: string;
  title?: string;
  onClick?: (e: MouseEvent) => void;
  mono?: boolean;
  minWidth?: number | string;
  node?: ComponentContent;
}

export interface SplitPaneProps {
  label?: string;
  direction?: string;
  fixed?: string;
  min?: number;
  max?: number;
  minOther?: number;
  defaultSize?: number;
  size?: number;
  collapsed?: boolean;
  collapsible?: boolean;
  keepContentCollapsed?: boolean;
  rail?: { title?: string; icon?: string };
  start?: ComponentContent;
  end?: ComponentContent;
  onChange?: (state: { size: number; collapsed: boolean }) => void;
  onResizeStart?: () => void;
  onInput?: (size: number) => void;
}

export interface DockProps {
  tabs?: DockTab[];
  active?: string;
  actions?: DockActions;
  empty?: ComponentContent;
  onActivate?: (id: string) => void;
  onClose?: (id: string) => void;
  onTabContextMenu?: (id: string, e: MouseEvent) => void;
  label?: string;
}

export interface ToolbarProps {
  size?: string;
  items?: ToolbarItem[];
  label?: string;
}

export interface StatusBarProps {
  left?: StatusItem[];
  right?: StatusItem[];
}

export interface PanelHeaderProps {
  level?: string;
  actions?: ComponentContent[];
  title?: string;
  icon?: string;
  meta?: number | string;
  collapsible?: boolean;
  collapsed?: boolean;
  onToggle?: (collapsed: boolean) => void;
}

// Window layout: SplitPane, Dock (tabbed panel), Toolbar, StatusBar, PanelHeader.

import { h, cx, clear, clamp, drag, disposer, toNode, layer } from "./dom.js";
import { icon } from "./icons.js";
import { createIconButton, setTip } from "./controls.js";
import { createMenu } from "./menu.js";

/** Accept a kit component ({ el }), a Node or a string. */
export function nodeOf(content: ComponentContent): Node | null {
  if (content == null || content === false) return null;
  if (typeof content === "object" && "el" in content && content.el instanceof Node) return content.el;
  return toNode(content as DomChild | (() => DomChild));
}

/* ---------------------------------------------------------------- SplitPane */

/**
 * createSplitPane({ direction: "horizontal" | "vertical", start: Node, end: Node,
 *                   fixed: "start" | "end",           // which pane has the size; the other flexes
 *                   size, defaultSize, min = 120, max (px, or fraction of the container when <= 1),
 *                   minOther = 200,                    // the flexing pane never drops below this
 *                   collapsible, collapsed, rail: { title, icon } ,
 *                   onInput(size) (live while dragging), onChange({ size, collapsed }) (persist this) })
 *   -> { el, setSize(px), setCollapsed(bool), toggle(), size(), collapsed(), update, destroy }
 * Drag the 1 px divider (hit area 5 px) to resize; drag past half the minimum to collapse to a rail;
 * double-click to reset to defaultSize. The divider is focusable: arrows resize (Shift x4),
 * Enter collapses or expands, Home and End go to min and max.
 */
export function createSplitPane(props: SplitPaneProps = {}) {
  const p = { direction: "horizontal", fixed: "start", min: 120, minOther: 200, ...props };
  p.defaultSize ??= p.size ?? 280;
  let size = p.size ?? p.defaultSize;
  let collapsed = !!p.collapsed;
  const horiz = p.direction === "horizontal";
  const paneA = h("div", { class: "ui-split-pane" });
  const paneB = h("div", { class: "ui-split-pane" });
  const handle = h("div", {
    class: "ui-split-handle",
    role: "separator",
    tabindex: "0",
    "aria-orientation": horiz ? "vertical" : "horizontal",
  });
  const el = h("div", { class: cx("ui-split", horiz ? "ui-split--h" : "ui-split--v") }, paneA, handle, paneB);
  const fixedPane = () => (p.fixed === "start" ? paneA : paneB);
  const d = disposer();
  let rail = null;

  const total = () => (horiz ? el.clientWidth : el.clientHeight) || 0;
  const maxSize = () => {
    const t = total();
    let m = p.max == null ? Infinity : p.max <= 1 ? p.max * t : p.max;
    if (t) m = Math.min(m, t - p.minOther - 1);
    return Math.max(p.min, m);
  };
  const bound = (s) => clamp(s, p.min, maxSize());

  function layout() {
    const fp = fixedPane();
    const other = fp === paneA ? paneB : paneA;
    const shown = collapsed ? null : bound(size);
    fp.style.flex = collapsed ? "0 0 var(--rail)" : `0 0 ${shown}px`;
    other.style.flex = "1 1 0";
    fp.classList.toggle("is-collapsed", collapsed);
    el.classList.toggle("is-collapsed", collapsed);
    handle.setAttribute("aria-valuenow", String(Math.round(collapsed ? 0 : shown)));
    handle.setAttribute("aria-valuemin", String(p.min));
    if (total()) handle.setAttribute("aria-valuemax", String(Math.round(maxSize())));
    if (collapsed && p.collapsible && !p.keepContentCollapsed) {
      if (!rail) rail = makeRail();
      if (!rail.isConnected) fp.append(rail);
    } else rail?.remove();
    for (const c of fp.children)
      if (c !== rail) (c as HTMLElement).hidden = collapsed && !p.keepContentCollapsed;
  }

  function makeRail() {
    const r = p.rail ?? {};
    const b = h(
      "button",
      {
        type: "button",
        class: cx("ui-split-rail", horiz ? "ui-split-rail--v" : "ui-split-rail--h"),
        onClick: () => setCollapsed(false),
      },
      icon(r.icon ?? (horiz ? (p.fixed === "start" ? "chevron-right" : "chevron-left") : "chevron-up")),
      r.title && h("span", { class: "ui-split-rail-title" }, r.title),
    );
    setTip(b, `Show ${r.title ?? "panel"}`, null, horiz ? (p.fixed === "start" ? "right" : "left") : "top");
    return b;
  }

  function emit() {
    p.onChange?.({ size: Math.round(size), collapsed });
  }

  function setSize(s: number, silent?: boolean) {
    size = bound(s);
    layout();
    if (!silent) emit();
  }
  function setCollapsed(c: boolean, silent?: boolean) {
    if (!p.collapsible) c = false;
    collapsed = !!c;
    layout();
    if (!silent) emit();
  }

  d.on(handle, "pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const start = collapsed ? 0 : bound(size);
    p.onResizeStart?.();
    const sign = p.fixed === "start" ? 1 : -1;
    el.classList.add("is-dragging");
    drag(e, {
      cursor: horiz ? "col-resize" : "row-resize",
      onMove(dx, dy) {
        const raw = start + sign * (horiz ? dx : dy);
        if (p.collapsible && raw < p.min / 2) {
          if (!collapsed) {
            collapsed = true;
            layout();
          }
        } else {
          collapsed = false;
          size = bound(raw);
          layout();
          p.onInput?.(Math.round(size));
        }
      },
      onEnd() {
        el.classList.remove("is-dragging");
        emit();
      },
    });
  });
  d.on(handle, "dblclick", () => {
    collapsed = false;
    setSize(p.defaultSize);
  });
  d.on(handle, "keydown", (e) => {
    const sign = p.fixed === "start" ? 1 : -1;
    const stepPx = e.shiftKey ? 64 : 16;
    const fwd = horiz ? "ArrowRight" : "ArrowDown";
    const back = horiz ? "ArrowLeft" : "ArrowUp";
    if (e.key === fwd || e.key === back) {
      const dir = (e.key === fwd ? 1 : -1) * sign;
      if (collapsed) setCollapsed(false);
      else {
        const before = bound(size);
        p.onResizeStart?.();
        setSize(before + dir * stepPx);
      }
    } else if (e.key === "Enter") setCollapsed(!collapsed);
    else if (e.key === "Home") setSize(p.min);
    else if (e.key === "End") setSize(maxSize());
    else return;
    e.preventDefault();
  });
  const ro = new ResizeObserver(() => layout());
  ro.observe(el);
  d.add(() => ro.disconnect());

  function render() {
    clear(paneA, nodeOf(p.start));
    clear(paneB, nodeOf(p.end));
    rail = null;
    handle.setAttribute("aria-label", p.label ?? "Resize");
    layout();
  }
  render();
  return {
    el,
    paneStart: paneA,
    paneEnd: paneB,
    setSize: (s) => setSize(s),
    setCollapsed: (c) => setCollapsed(c),
    toggle: () => setCollapsed(!collapsed),
    size: () => Math.round(size),
    collapsed: () => collapsed,
    update(patch: SplitPaneProps) {
      Object.assign(p, patch);
      if ("size" in patch) size = patch.size;
      if ("collapsed" in patch) collapsed = !!patch.collapsed;
      if ("start" in patch || "end" in patch) render();
      else {
        // A new rail title or icon rebuilds only the rail, so the panes keep their scroll.
        if ("rail" in patch && rail) {
          rail.remove();
          rail = null;
        }
        layout();
      }
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}

/* ---------------------------------------------------------------- Dock */

const panelActions = new WeakMap<HTMLElement, ComponentContent[]>();
/**
 * setPanelActions(panelEl, actions: (Node | component)[] | null)
 * A panel that lives in a dock tab puts its panel-wide actions (copy, export) on the dock's tab
 * strip instead of spending a toolbar row on them. panelEl is the element given as the tab's
 * content (or one inside it). Works before and after the panel is placed in a dock.
 */
export function setPanelActions(panelEl: HTMLElement, actions: ComponentContent[] | null) {
  if (actions?.length) panelActions.set(panelEl, actions);
  else panelActions.delete(panelEl);
  panelEl.dispatchEvent(new CustomEvent("ui-dock-actions", { bubbles: true }));
}

/**
 * createDock({ tabs: [{ id, title, icon?, closable?, badge?, badgeTone?, tone?, tooltip?, content: Node | () => Node,
 *                       actions?: (Node | component)[] | () => [...] }],
 *              active, actions (dock-wide, after the per-tab ones), empty (Node shown with no tabs),
 *              onActivate(id), onClose(id), onTabContextMenu(id, event), label })
 *   -> { el, activate(id), active(), body(id), update, destroy }
 * Content is created on first show and kept mounted while hidden, so scroll and state survive.
 * Tabs that do not fit scroll; an overflow button lists them all. Keyboard: Left/Right move
 * between tabs, Delete closes a closable tab, middle-click closes.
 */
export function createDock(props: DockProps = {}) {
  const p = { tabs: [], ...props };
  let active = p.active ?? p.tabs[0]?.id;
  const tabsEl = h("div", { class: "ui-dock-tabs", role: "tablist" });
  const overflowBtn = createIconButton({
    icon: "chevron-down",
    label: "All tabs",
    size: "sm",
    onClick: () => openOverflow(),
  });
  overflowBtn.el.classList.add("ui-dock-overflow");
  const actionsEl = h("div", { class: "ui-dock-actions" });
  const head = h("div", { class: "ui-dock-head" }, tabsEl, overflowBtn.el, actionsEl);
  const body = h("div", { class: "ui-dock-body" });
  const el = h("div", { class: "ui-dock" }, head, body);
  const panels = new Map(); // id -> panel element
  const d = disposer();
  const menu = createMenu({ onSelect: (it) => activate(it.id, true), anchorEl: overflowBtn.el });

  function tabEl(t) {
    const on = t.id === active;
    const b = h(
      "div",
      {
        class: cx("ui-dock-tab", { "is-active": on, "is-closable": t.closable }),
        role: "tab",
        tabindex: on ? "0" : "-1",
        "aria-selected": on ? "true" : "false",
        "aria-controls": `ui-dock-panel-${t.id}`,
        dataset: { id: t.id },
      },
      t.icon && icon(t.icon),
      h("span", { class: "ui-dock-tab-title" }, t.title),
      t.tone && h("span", { class: `ui-dot ui-dot--${t.tone}`, "aria-label": t.tone }),
      t.badge != null &&
        t.badge !== "" &&
        h(
          "span",
          { class: cx("ui-badge ui-badge--tab", t.badgeTone && `ui-badge--${t.badgeTone}`) },
          String(t.badge),
        ),
    );
    if (t.closable) {
      const x = h(
        "span",
        { class: "ui-dock-tab-close", role: "button", "aria-label": `Close ${t.title}` },
        icon("x"),
      );
      x.addEventListener("click", (e) => {
        e.stopPropagation();
        p.onClose?.(t.id);
      });
      b.append(x);
    }
    if (t.title && t.tooltip) setTip(b, t.tooltip);
    return b;
  }

  d.on(tabsEl, "pointerdown", (e) => {
    const t = (e.target as Element).closest<HTMLElement>(".ui-dock-tab");
    if (!t || (e.target as Element).closest<HTMLElement>(".ui-dock-tab-close")) return;
    if (e.button === 1) {
      e.preventDefault();
      const tab = p.tabs.find((x) => x.id === t.dataset.id);
      if (tab?.closable) p.onClose?.(tab.id);
      return;
    }
  });
  d.on(tabsEl, "click", (e) => {
    const tab = (e.target as Element).closest<HTMLElement>(".ui-dock-tab");
    if (tab) activate(tab.dataset.id, true);
  });
  d.on(tabsEl, "contextmenu", (e) => {
    const t = (e.target as Element).closest<HTMLElement>(".ui-dock-tab");
    if (t && p.onTabContextMenu) {
      e.preventDefault();
      p.onTabContextMenu(t.dataset.id, e);
    }
  });
  d.on(body, "ui-dock-actions", (e) => {
    const panel = (e.target as Element).closest?.(".ui-dock-panel");
    if (panel && panels.get(active) === panel) render();
  });
  d.on(tabsEl, "keydown", (e) => {
    const ids = p.tabs.map((t) => t.id);
    const i = ids.indexOf(active);
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      activate(active, true);
      return;
    }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      activate(ids[(i + (e.key === "ArrowRight" ? 1 : -1) + ids.length) % ids.length], true);
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      activate(ids[e.key === "Home" ? 0 : ids.length - 1], true);
    } else if (e.key === "Delete") {
      const t = p.tabs[i];
      if (t?.closable) p.onClose?.(t.id);
    }
  });

  function activate(id, focus) {
    if (!p.tabs.some((t) => t.id === id)) return;
    if (id !== active) {
      active = id;
      render();
    }
    if (focus) tabsEl.querySelector<HTMLElement>(".ui-dock-tab.is-active")?.focus();
    p.onActivate?.(id);
  }

  function openOverflow() {
    menu.update({
      items: p.tabs.map((t) => ({ id: t.id, label: t.title, icon: t.icon, checked: t.id === active })),
    });
    menu.open(overflowBtn.el, "bottom-end");
  }

  function render() {
    el.setAttribute("aria-label", p.label ?? "");
    const focused = tabsEl.contains(document.activeElement);
    // Preserve the focus target when changing panels or updating another tab's badge.
    p.tabs.forEach((t, index) => {
      const current = tabsEl.children[index] as HTMLElement | undefined;
      const key = JSON.stringify([
        t.id,
        t.title,
        t.icon,
        t.tone,
        t.badge,
        t.badgeTone,
        t.tooltip,
        t.closable,
      ]);
      if (current?.dataset.tabKey !== key) {
        const next = tabEl(t);
        next.dataset.tabKey = key;
        if (current) current.replaceWith(next);
        else tabsEl.append(next);
      } else {
        const on = t.id === active;
        current.classList.toggle("is-active", on);
        current.tabIndex = on ? 0 : -1;
        current.setAttribute("aria-selected", String(on));
      }
    });
    while (tabsEl.children.length > p.tabs.length) tabsEl.lastElementChild.remove();
    if (focused) tabsEl.querySelector<HTMLElement>(".is-active")?.focus({ preventScroll: true });
    // Panels: create lazily, keep mounted.
    for (const [id, panel] of panels) {
      if (!p.tabs.some((t) => t.id === id)) {
        panel.remove();
        panels.delete(id);
      }
    }
    const tab = p.tabs.find((t) => t.id === active) ?? p.tabs[0];
    active = tab?.id;
    if (tab && !panels.has(tab.id)) {
      const panel = h("div", {
        class: "ui-dock-panel",
        role: "tabpanel",
        id: `ui-dock-panel-${tab.id}`,
        tabindex: "-1",
      });
      const c = nodeOf(tab.content);
      if (c) panel.append(c);
      panels.set(tab.id, panel);
      body.append(panel);
    }
    for (const [id, panel] of panels) panel.hidden = id !== active;
    const own = tab ? (typeof tab.actions === "function" ? tab.actions() : tab.actions) : null;
    const content = tab ? panels.get(tab.id)?.firstElementChild : null;
    const contributed = content ? panelActions.get(content) : null;
    const ta = contributed ? [...(own ?? []), ...contributed] : own;
    const da = typeof p.actions === "function" ? p.actions() : p.actions;
    clear(
      actionsEl,
      (ta ?? []).map(nodeOf),
      ta?.length > 0 && da?.length > 0 && h("span", { class: "ui-toolbar-sep" }),
      (da ?? []).map(nodeOf),
    );
    if (!p.tabs.length) clear(body, nodeOf(p.empty));
    else if (p.empty && body.contains(nodeOf(p.empty))) (nodeOf(p.empty) as ChildNode).remove();
    requestAnimationFrame(syncOverflow);
  }

  function syncOverflow() {
    const over = tabsEl.scrollWidth > tabsEl.clientWidth + 1;
    overflowBtn.el.hidden = !over;
    tabsEl
      .querySelector<HTMLElement>(".ui-dock-tab.is-active")
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  const ro = new ResizeObserver(syncOverflow);
  ro.observe(tabsEl);
  d.add(() => ro.disconnect());
  render();
  return {
    el,
    activate: (id) => activate(id, false),
    active: () => active,
    body: (id) => panels.get(id ?? active),
    update(patch: DockProps) {
      Object.assign(p, patch);
      if ("active" in patch) active = patch.active;
      render();
    },
    destroy() {
      d.run();
      menu.destroy();
      el.remove();
    },
  };
}

/* ---------------------------------------------------------------- Toolbar */

/**
 * createToolbar({ items: (component | Node | { type: "separator" } | { type: "spacer" } |
 *                         { type: "label", text })[], size: "md" | "lg", label })
 * Left/Right arrows move focus between controls.
 */
export function createToolbar(props: ToolbarProps = {}) {
  const p = { size: "md", ...props };
  const el = h("div", { role: "toolbar" });
  el.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    if ((e.target as Element).matches("input, textarea, [role=slider], [role=radio]")) return;
    const f = [...el.querySelectorAll<HTMLElement>("button:not([disabled]), [tabindex='0']")].filter(
      (x) => x.offsetParent,
    );
    const i = f.indexOf(document.activeElement as HTMLElement);
    if (i < 0) return;
    e.preventDefault();
    f[(i + (e.key === "ArrowRight" ? 1 : -1) + f.length) % f.length].focus();
  });
  const popup = h("div", {
    class: "ui-toolbar-overflow",
    hidden: true,
    role: "group",
    "aria-label": "More controls",
  });
  const close = () => {
    popup.hidden = true;
    more.el.setAttribute("aria-expanded", "false");
  };
  function toggle(focusFirst = true) {
    if (!popup.hidden) {
      close();
      return;
    }
    layer().append(popup);
    popup.hidden = false;
    more.el.setAttribute("aria-expanded", "true");
    const rect = more.el.getBoundingClientRect();
    popup.style.left = Math.max(4, rect.right - popup.offsetWidth) + "px";
    popup.style.top = Math.min(innerHeight - popup.offsetHeight, rect.bottom + 3) + "px";
    if (focusFirst) popup.querySelector<HTMLElement>("button:not([disabled]),input")?.focus();
  }
  const more = createIconButton({ icon: "more", label: "More controls", onClick: () => toggle() });
  const outside = (e) => {
    if (
      !popup.hidden &&
      !(e.target as Element).closest<HTMLElement>(".ui-layer") &&
      !more.el.contains(e.target)
    )
      close();
  };
  popup.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      close();
      more.el.focus();
    }
  });
  let entries = [],
    order = [];
  function move(parent, node, before = null) {
    if (node.isConnected && parent.isConnected && parent.moveBefore) {
      parent.moveBefore(node, before);
      return;
    }
    const active = document.activeElement as HTMLInputElement;
    const restore = node.contains(active);
    const selection: [number, number] =
      restore && active.selectionStart != null ? [active.selectionStart, active.selectionEnd] : null;
    parent.insertBefore(node, before);
    if (restore) {
      active.focus({ preventScroll: true });
      if (selection) active.setSelectionRange(...selection);
    }
  }
  function fit() {
    if (!el.clientWidth || !entries.length) return;
    // Measure inert copies in the same CSS context. Live inputs keep their DOM positions
    // through measurement, including while a streaming update changes another control.
    const measure = el.cloneNode(false) as HTMLElement;
    measure.inert = true;
    Object.assign(measure.style, {
      position: "absolute",
      visibility: "hidden",
      width: el.offsetWidth + "px",
      maxWidth: "none",
      pointerEvents: "none",
    });
    const copies = new Map<HTMLElement, HTMLElement>(
      order.map((node) => [node, node.cloneNode(true) as HTMLElement]),
    );
    measure.append(...copies.values());
    el.after(measure);
    const overflow = new Set();
    if (measure.scrollWidth > measure.clientWidth) {
      const button = more.el.cloneNode(true) as HTMLButtonElement;
      button.hidden = false;
      measure.append(button);
      for (const entry of entries) {
        if (measure.scrollWidth <= measure.clientWidth) break;
        if (!copies.get(entry.node).getClientRects().length) continue;
        copies.get(entry.node).remove();
        overflow.add(entry.node);
      }
    }
    measure.remove();
    if (more.el.hidden !== !overflow.size) more.el.hidden = !overflow.size;
    for (const { node, anchor } of entries) {
      const leave = overflow.has(node);
      if (leave === (node.parentNode === popup)) continue;
      if (leave) {
        if (!popup.isConnected) layer().append(popup);
        // A resize can move the field being typed in. Open its destination before moving.
        if (node.contains(document.activeElement) && popup.hidden) toggle(false);
        move(popup, node);
      } else move(el, node, anchor.nextSibling);
    }
    if (!overflow.size && !popup.hidden) close();
  }
  const observer = new ResizeObserver(fit);
  const changes = new MutationObserver((records) => {
    if (
      records.some(
        (r) =>
          r.target !== more.el &&
          r.target !== popup &&
          (r.oldValue === null) !== !(r.target as Element).hasAttribute("hidden"),
      )
    )
      fit();
  });
  function render() {
    observer.disconnect();
    changes.disconnect();
    close();
    popup.replaceChildren();
    entries = [];
    order = [];
    el.className = cx("ui-toolbar", p.size !== "md" && `ui-toolbar--${p.size}`);
    if (p.label) el.setAttribute("aria-label", p.label);
    el.replaceChildren();
    for (const item of p.items) {
      const it = item as ToolbarDecoration;
      let n;
      if (it?.type === "separator") n = h("span", { class: "ui-toolbar-sep", role: "separator" });
      else if (it?.type === "spacer") n = h("span", { class: "ui-toolbar-spacer" });
      else if (it?.type === "label") n = h("span", { class: "ui-toolbar-label" }, it.text);
      else n = nodeOf(it?.node ?? (item as ComponentContent));
      if (Number.isFinite(it?.priority)) {
        const anchor = document.createComment("toolbar item");
        el.append(anchor);
        entries.push({ node: n, priority: it.priority, anchor });
      }
      if (n) {
        el.append(n);
        order.push(n);
      }
    }
    entries.sort((a, b) => a.priority - b.priority);
    more.el.hidden = true;
    if (entries.length) {
      el.append(more.el);
      document.addEventListener("pointerdown", outside, true);
      observer.observe(el);
      const options = {
        subtree: true,
        attributes: true,
        attributeOldValue: true,
        attributeFilter: ["hidden"],
      };
      changes.observe(el, options);
      changes.observe(popup, options);
      fit();
    }
  }
  render();
  return {
    el,
    update(patch: ToolbarProps) {
      Object.assign(p, patch);
      render();
    },
    destroy() {
      document.removeEventListener("pointerdown", outside, true);
      observer.disconnect();
      changes.disconnect();
      popup.remove();
      el.remove();
    },
  };
}

/* ---------------------------------------------------------------- StatusBar */

/**
 * createStatusBar({ left: [item], right: [item] })
 * item: { id, text, icon?, tone?: "running"|"completed"|"failed"|"cancelled"|"warning"|"info",
 *         title?, onClick?, mono?, minWidth?, node? }
 *   -> { el, set(id, patch), update, destroy }   set() touches one item without re-rendering the bar.
 */
export function createStatusBar(props: StatusBarProps = {}) {
  const p = { left: [], right: [], ...props };
  const items = new Map<string, { e: HTMLElement; it: StatusItem }>();
  const leftEl = h("div", { class: "ui-status-group" });
  const rightEl = h("div", { class: "ui-status-group ui-status-group--right" });
  const el = h("footer", { class: "ui-statusbar", role: "status" }, leftEl, rightEl);
  function itemEl(it: StatusItem) {
    const tag = it.onClick ? "button" : "span";
    const e = h(tag, { type: it.onClick ? "button" : null, class: "ui-status-item" });
    if (e instanceof HTMLButtonElement && it.onClick) e.addEventListener("click", (ev) => it.onClick(ev));
    paint(e, it);
    return e;
  }
  function paint(e: HTMLElement, it: StatusItem) {
    e.className = cx("ui-status-item", it.tone && `is-${it.tone}`, {
      "is-mono": it.mono,
      "is-clickable": it.onClick,
    });
    if (it.minWidth) e.style.minWidth = `${it.minWidth}px`;
    e.hidden = !!it.hidden;
    clear(
      e,
      it.tone === "running" && !it.icon
        ? h("span", { class: "ui-dot ui-dot--running" })
        : it.icon && icon(it.icon),
      it.node ? nodeOf(it.node) : h("span", { class: "ui-status-text" }, it.text ?? ""),
    );
    setTip(e, it.title, it.shortcut, "top");
  }
  function render() {
    items.clear();
    const mk = (list: StatusItem[]) =>
      list.map((it) => {
        const e = itemEl(it);
        if (it.id) items.set(it.id, { e, it });
        return e;
      });
    clear(leftEl, mk(p.left));
    clear(rightEl, mk(p.right));
  }
  render();
  return {
    el,
    set(id: string, patch: Partial<StatusItem>) {
      const rec = items.get(id);
      if (!rec) return;
      const keys = Object.keys(patch) as (keyof StatusItem)[];
      if (keys.every((key) => rec.it[key] === patch[key])) return;
      const textOnly = keys.every((key) => key === "text" || rec.it[key] === patch[key]);
      Object.assign(rec.it, patch);
      const label = rec.e.querySelector(".ui-status-text");
      if (textOnly && label && typeof rec.it.text === "string") {
        label.textContent = rec.it.text;
        return;
      }
      if ((rec.e.tagName === "BUTTON") !== !!rec.it.onClick) {
        const next = itemEl(rec.it);
        rec.e.replaceWith(next);
        rec.e = next;
      } else paint(rec.e, rec.it);
    },
    update(patch: StatusBarProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- PanelHeader */

/**
 * createPanelHeader({ title, icon?, meta? (count or short text, muted), actions: (component|Node)[],
 *                     collapsible?, collapsed?, onToggle(collapsed), level: "panel" | "section" })
 * "panel" is the 28 px bar at the top of a panel; "section" is the quieter subheading inside one.
 */
export function createPanelHeader(props: PanelHeaderProps = {}) {
  const p = { level: "panel", actions: [], ...props };
  const el = h("div");
  function render() {
    el.className = cx("ui-phead", `ui-phead--${p.level}`, {
      "is-collapsible": p.collapsible,
      "is-collapsed": p.collapsed,
    });
    const titleEl = h(
      p.collapsible ? "button" : "div",
      {
        class: "ui-phead-title",
        type: p.collapsible ? "button" : null,
        "aria-expanded": p.collapsible ? String(!p.collapsed) : null,
      },
      p.collapsible && icon(p.collapsed ? "caret-right" : "caret-down", { className: "ui-phead-caret" }),
      p.icon && icon(p.icon),
      h("span", { class: "ui-phead-text" }, p.title),
      p.meta != null && h("span", { class: "ui-phead-meta" }, String(p.meta)),
    );
    if (p.collapsible)
      titleEl.addEventListener("click", () => {
        p.collapsed = !p.collapsed;
        render();
        p.onToggle?.(p.collapsed);
      });
    clear(el, titleEl, h("div", { class: "ui-phead-actions" }, (p.actions ?? []).map(nodeOf)));
  }
  render();
  return {
    el,
    update(patch: PanelHeaderProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}
