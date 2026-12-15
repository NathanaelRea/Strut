export interface VirtualListProps {
  count?: number;
  rowHeight?: number;
  overscan?: number;
  className?: string;
  role?: string;
  label?: string;
  createRow?: () => HTMLElement;
  renderRow?: (row: HTMLElement, index: number) => void;
  onScroll?: (top: number) => void;
  stickyOffset?: number;
  minWidth?: string;
}

// Virtual list: fixed row height, recycled row elements, renders only what is visible
// plus an overscan. Tree and DataGrid are built on it; use it directly for logs and lists.

import { h, cx, clamp, disposer } from "./dom.js";

/**
 * createVirtualList({ count, rowHeight = 24, overscan = 6, renderRow(rowEl, index), createRow?() -> Element,
 *                     className, onScroll(scrollTop), role, label, minWidth })
 *   -> { el, sizer, refresh(), setCount(n), scrollToIndex(i, align: "nearest"|"start"|"center"|"end"),
 *        visibleRange() -> [first, last], rowAt(i) -> Element|null, indexOf(rowEl), update, destroy }
 * renderRow is called only when a row element is (re)assigned to an index or on refresh().
 * Row elements are absolutely positioned; give them a class, not a top margin.
 */
export function createVirtualList(props: VirtualListProps = {}) {
  const p = { count: 0, rowHeight: 24, overscan: 6, ...props };
  const sizer = h("div", { class: "ui-vlist-sizer" });
  const el = h("div", { class: cx("ui-vlist", p.className) }, sizer);
  if (p.role) el.setAttribute("role", p.role);
  if (p.label) el.setAttribute("aria-label", p.label);
  const pool = []; // { el, index }
  const byIndex = new Map();
  let first = 0;
  let last = -1;
  let viewH = 0;
  const d = disposer();

  const make = () => {
    const r = p.createRow ? p.createRow() : h("div", { class: "ui-vlist-row" });
    r.style.position = "absolute";
    r.style.left = "0";
    r.style.right = "0";
    r.style.height = `${p.rowHeight}px`;
    sizer.append(r);
    return { el: r, index: -1 };
  };

  function sync(force) {
    viewH = el.clientHeight;
    const top = el.scrollTop;
    const rh = p.rowHeight;
    const f = Math.max(0, Math.floor(top / rh) - p.overscan);
    const l = Math.min(p.count - 1, Math.ceil((top + viewH) / rh) + p.overscan);
    if (!force && f === first && l === last) return;
    first = f;
    last = l;
    const need = Math.max(0, l - f + 1);
    while (pool.length < need) pool.push(make());
    // Retained rows form one ordered interval. Insert recycled rows around it
    // so the DOM follows visual order without moving a focused, retained row.
    let firstKept = l + 1;
    const free = [];
    byIndex.clear();
    for (const r of pool) {
      if (r.index >= f && r.index <= l && !byIndex.has(r.index)) {
        byIndex.set(r.index, r);
        firstKept = Math.min(firstKept, r.index);
      } else free.push(r);
    }
    free.reverse();
    let before = byIndex.get(firstKept)?.el ?? sizer.firstChild;
    for (let i = f; i <= l; i++) {
      let r = byIndex.get(i);
      const fresh = !r;
      if (!r) {
        r = free.pop();
        r.index = i;
        byIndex.set(i, r);
        r.el.style.transform = `translateY(${i * rh}px)`;
        r.el.hidden = false;
        if (r.el !== before) sizer.insertBefore(r.el, before);
      }
      before = r.el.nextSibling;
      if (fresh || force) p.renderRow(r.el, i);
    }
    for (const r of free) {
      r.index = -1;
      r.el.hidden = true;
    }
  }

  d.on(el, "scroll", () => {
    sync(false);
    p.onScroll?.(el.scrollTop);
  });
  const ro = new ResizeObserver(() => sync(false));
  ro.observe(el);
  d.add(() => ro.disconnect());

  function setCount(n) {
    p.count = n;
    sizer.style.height = `${n * p.rowHeight}px`;
    for (const r of pool) r.index = -1;
    first = 0;
    last = -1;
    sync(true);
  }

  function scrollToIndex(i, align = "nearest") {
    if (i < 0 || i >= p.count) return;
    const rh = p.rowHeight;
    const h0 = el.clientHeight;
    const y = i * rh;
    const header = p.stickyOffset ?? 0;
    let t = el.scrollTop;
    if (align === "start") t = y - header;
    else if (align === "center") t = y - (h0 - rh) / 2;
    else if (align === "end") t = y - h0 + rh;
    else if (y < t + header) t = y - header;
    else if (y + rh > t + h0) t = y + rh - h0;
    el.scrollTop = clamp(t, 0, Math.max(0, p.count * rh - h0));
    sync(false);
  }

  setCount(p.count);
  if (p.minWidth) sizer.style.minWidth = p.minWidth;
  return {
    el,
    sizer,
    refresh: () => sync(true),
    setCount,
    scrollToIndex,
    visibleRange: () => [first, last],
    rowAt: (i) => byIndex.get(i)?.el ?? null,
    indexOf: (rowEl) => pool.find((r) => r.el === rowEl)?.index ?? -1,
    update(patch: VirtualListProps) {
      Object.assign(p, patch);
      if ("rowHeight" in patch) for (const r of pool) r.el.style.height = `${p.rowHeight}px`;
      if ("count" in patch || "rowHeight" in patch) setCount(p.count);
      else sync(true);
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}
