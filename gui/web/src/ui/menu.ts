import type { ButtonProps } from "./controls.js";
export interface MenuItem {
  id?: unknown;
  value?: unknown;
  type?: string;
  label?: string;
  icon?: string;
  detail?: string;
  shortcut?: string;
  disabled?: boolean;
  checked?: boolean;
  items?: MenuItem[];
  danger?: boolean;
  title?: string;
  onClick?: () => void;
}

export interface MenuProps<Item> {
  role?: string;
  minWidth?: number;
  items?: Item[];
  anchorEl?: HTMLElement;
  onSelect?: (item: Item) => void;
  onClose?: () => void;
  label?: string;
}

export interface MenuButtonProps<Item> extends ButtonProps {
  variant?: string;
  items?: Item[];
  onSelect?: (item: Item) => void;
}

// Dropdown menus, context menus and menu buttons.
//
// Item shapes:
//   { id, label, icon?, shortcut?, detail?, checked?, disabled?, danger?, items?: [...submenu] }
//   { type: "separator" }
//   { type: "heading", label }
// onSelect(item) fires for leaf items; the menu closes itself afterwards.

import { h, cx, clear, layer, place, listen, disposer } from "./dom.js";
import { icon } from "./icons.js";
import { createKbd, createButton } from "./controls.js";
import { SUBMENU_DELAY_MS, TYPEAHEAD_RESET_MS } from "../tuning.js";

/**
 * createMenu({ items, onSelect(item), onClose(), minWidth, role: "menu"|"listbox", label })
 *   -> { el, open(anchor, placement), close(), isOpen(), update(patch), destroy() }
 * anchor: an Element, or a point { x, y }. Focus moves into the menu and returns to
 * the previously focused element on close.
 */
export function createMenu<Item extends MenuItem = MenuItem>(props: MenuProps<Item> = {}) {
  const p = { role: "menu", minWidth: 180, ...props };
  const el = h("div", { class: "ui-menu", tabindex: "-1" });
  let rows = [];
  let active = -1;
  let open = false;
  let returnFocus = null;
  let sub = null;
  let subTimer = 0;
  const d = disposer();
  let typeBuf = "";
  let typeTimer = 0;

  el.addEventListener("keydown", onKey);
  el.addEventListener("pointermove", (e) => {
    const r = (e.target as Element).closest<HTMLElement>(".ui-menu-item");
    if (!r || r.classList.contains("is-disabled")) return;
    const i = rows.indexOf(r);
    if (i !== active) {
      setActive(i, false);
      clearTimeout(subTimer);
      const item = itemAt(i);
      if (item?.items) subTimer = window.setTimeout(() => openSub(i, false), SUBMENU_DELAY_MS);
      else subTimer = window.setTimeout(closeSub, SUBMENU_DELAY_MS);
    }
  });
  el.addEventListener("click", (e) => {
    const r = (e.target as Element).closest<HTMLElement>(".ui-menu-item");
    if (!r) return;
    activate(rows.indexOf(r), false);
  });
  el.addEventListener("contextmenu", (e) => e.preventDefault());

  function itemAt(i) {
    return rows[i]?._item;
  }

  function render() {
    el.setAttribute("role", p.role);
    if (p.label) el.setAttribute("aria-label", p.label);
    el.style.minWidth = `${p.minWidth}px`;
    rows = [];
    const anyCheck = p.items.some((it) => it.checked !== undefined);
    const anyIcon = p.items.some((it) => it.icon);
    clear(
      el,
      p.items.map((it) => {
        if (it.type === "separator") return h("div", { class: "ui-menu-sep", role: "separator" });
        if (it.type === "heading")
          return h("div", { class: "ui-menu-heading", role: "presentation" }, it.label);
        const role =
          p.role === "listbox" ? "option" : it.checked !== undefined ? "menuitemcheckbox" : "menuitem";
        const r = h(
          "div",
          {
            class: cx("ui-menu-item", {
              "is-disabled": it.disabled,
              "is-danger": it.danger,
              "has-sub": it.items,
            }),
            role,
            "aria-disabled": it.disabled ? "true" : null,
            "aria-haspopup": it.items ? "menu" : null,
          },
          anyCheck && h("span", { class: "ui-menu-check" }, it.checked ? icon("check") : null),
          anyIcon && h("span", { class: "ui-menu-icon" }, it.icon ? icon(it.icon) : null),
          h("span", { class: "ui-menu-label" }, it.label),
          it.detail && h("span", { class: "ui-menu-detail" }, it.detail),
          it.shortcut && createKbd({ keys: it.shortcut }).el,
          it.items && icon("chevron-right", { className: "ui-menu-subicon" }),
        );
        if (role === "option") r.setAttribute("aria-selected", it.checked ? "true" : "false");
        else if (it.checked !== undefined) r.setAttribute("aria-checked", it.checked ? "true" : "false");
        const row = Object.assign(r, { _item: it });
        rows.push(row);
        return row;
      }),
    );
  }

  function setActive(i, scroll = true) {
    rows[active]?.classList.remove("is-active");
    active = i;
    const r = rows[i];
    if (!r) return;
    r.classList.add("is-active");
    if (scroll) r.scrollIntoView({ block: "nearest" });
  }

  function move(dir) {
    if (!rows.length) return;
    let i = active;
    for (let n = 0; n < rows.length; n++) {
      i = (i + dir + rows.length) % rows.length;
      if (!itemAt(i).disabled) break;
    }
    setActive(i);
  }

  function activate(i, viaKey) {
    const it = itemAt(i);
    if (!it || it.disabled) return;
    if (it.items) {
      openSub(i, viaKey);
      return;
    }
    closeAll();
    p.onSelect?.(it);
  }

  function openSub(i, focus) {
    const it = itemAt(i);
    if (sub && sub._index === i) {
      if (focus) sub.focusFirst();
      return;
    }
    closeSub();
    sub = createMenu({ items: it.items, onSelect: p.onSelect, minWidth: 160 });
    sub._parent = api;
    sub._index = i;
    sub.open(rows[i], "right-start", focus);
  }

  function closeSub() {
    clearTimeout(subTimer);
    if (sub) {
      sub.close(false);
      sub = null;
    }
  }

  function closeAll() {
    let m = api;
    while (m._parent) m = m._parent;
    m.close();
  }

  function onKey(e) {
    const k = e.key;
    if (k === "ArrowDown") move(1);
    else if (k === "ArrowUp") move(-1);
    else if (k === "Home") setActive(rows.findIndex((r) => !r._item.disabled));
    else if (k === "End") setActive(rows.length - 1);
    else if (k === "Enter" || k === " ") activate(active, true);
    else if (k === "ArrowRight" && itemAt(active)?.items) openSub(active, true);
    else if (k === "ArrowLeft" && api._parent) {
      api._parent.focusSelf();
      api._parent.closeSubmenu();
    } else if (k === "Escape") {
      if (api._parent) {
        api._parent.focusSelf();
        api._parent.closeSubmenu();
      } else close();
    } else if (k === "Tab") {
      closeAll();
      return;
    } else if (k.length === 1 && /\S/.test(k)) {
      clearTimeout(typeTimer);
      typeBuf += k.toLowerCase();
      typeTimer = window.setTimeout(() => (typeBuf = ""), TYPEAHEAD_RESET_MS);
      const i = rows.findIndex(
        (r) => !r._item.disabled && String(r._item.label).toLowerCase().startsWith(typeBuf),
      );
      if (i >= 0) setActive(i);
    } else return;
    e.preventDefault();
    e.stopPropagation();
  }

  function onOutside(e) {
    let m = api;
    while (m) {
      if (m.el.contains(e.target)) return;
      m = m._child?.();
    }
    if (p.anchorEl?.contains(e.target)) return;
    closeAll();
  }

  function openAt(anchor: import("./dom.js").Anchor, placement = "bottom-start", focus = true) {
    if (!open) {
      render();
      returnFocus = api._parent ? null : document.activeElement;
      layer().append(el);
      open = true;
      if (!api._parent) {
        d.on(document, "pointerdown", onOutside, true);
        d.on(window, "blur", () => closeAll());
        d.on(window, "resize", () => closeAll());
      }
    }
    place(el, anchor, placement, placement.startsWith("right") ? 0 : 2);
    const checked = rows.findIndex((r) => r._item.checked && !r._item.disabled);
    if (focus === false) {
      setActive(-1);
    } else {
      el.focus({ preventScroll: true });
      setActive(checked >= 0 ? checked : rows.findIndex((r) => !r._item.disabled));
    }
  }

  function close(restore = true) {
    if (!open) return;
    closeSub();
    open = false;
    d.run();
    el.remove();
    if (restore && returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
    p.onClose?.();
  }

  const api = {
    el,
    _parent: null as ReturnType<typeof createMenu<Item>>,
    _index: -1,
    open: openAt,
    close,
    isOpen: () => open,
    update(patch: MenuProps<Item>) {
      Object.assign(p, patch);
      if (open) render();
    },
    destroy() {
      close(false);
    },
    focusSelf: () => el.focus({ preventScroll: true }),
    focusFirst: () => {
      el.focus({ preventScroll: true });
      setActive(rows.findIndex((r) => !r._item.disabled));
    },
    closeSubmenu: closeSub,
    _child: () => sub,
  };
  return api;
}

/**
 * showContextMenu(event, items, onSelect) opens a menu at the pointer (or at the focused
 * element for keyboard-invoked context menus) and destroys it on close.
 */
export function showContextMenu<Item extends MenuItem>(ev, items: Item[], onSelect?: (item: Item) => void) {
  ev.preventDefault?.();
  const m = createMenu({ items, onSelect, onClose: () => m.destroy() });
  const fromKeyboard = ev.type === "keydown" || (ev.clientX === 0 && ev.clientY === 0);
  m.open(
    fromKeyboard ? ev.target : { x: ev.clientX, y: ev.clientY },
    fromKeyboard ? "bottom-start" : "bottom-start",
  );
  return m;
}

/**
 * createMenuButton({ label, icon, items, onSelect(item), variant, size, title })
 * A button with a caret that opens a menu. ArrowDown also opens it.
 */
export function createMenuButton<Item extends MenuItem = MenuItem>(props: MenuButtonProps<Item> = {}) {
  const p = { variant: "default", ...props };
  const btn = createButton({ ...p, caret: true, onClick: () => toggle() });
  const el = btn.el;
  el.setAttribute("aria-haspopup", "menu");
  el.setAttribute("aria-expanded", "false");
  const menu = createMenu({
    items: p.items,
    anchorEl: el,
    onSelect: (it) => p.onSelect?.(it),
    onClose: () => el.setAttribute("aria-expanded", "false"),
  });
  const offKey = listen(el, "keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      toggle(true);
    }
  });
  function toggle(force?: boolean) {
    if (menu.isOpen() && !force) return menu.close();
    menu.update({ items: p.items });
    el.setAttribute("aria-expanded", "true");
    menu.open(el, "bottom-start");
  }
  return {
    el,
    menu,
    update(patch: MenuButtonProps<Item>) {
      Object.assign(p, patch);
      btn.update(patch);
      menu.update({ items: p.items });
    },
    destroy() {
      offKey();
      menu.destroy();
      btn.destroy();
    },
  };
}
