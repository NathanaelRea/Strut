import type { DomChild } from "./dom.js";
import { type ComponentContent, nodeOf } from "./layout.js";
type RowKey = string | number;
interface GridSort {
  key: string;
  dir: string;
}
export interface GridColumn<Row> {
  key: string;
  title: string;
  caption?: string;
  unit?: DomChild;
  width?: number;
  minWidth?: number;
  numeric?: boolean | string;
  align?: string;
  get?: (row: Row) => unknown;
  format?: (value, row: Row) => string | number | Node;
  digits?: number;
  compare?: (a: Row, b: Row) => number;
  sortable?: boolean;
  mono?: boolean;
  tone?: (value, row: Row) => string;
  tip?: string;
}

export interface DataGridProps<Row> {
  columns?: GridColumn<Row>[];
  rows?: Row[];
  rowKey?: (row: Row, index: number) => RowKey;
  sort?: GridSort;
  selected?: Iterable<RowKey>;
  rowHeight?: number;
  label?: string;
  empty?: ComponentContent;
  sortRows?: boolean;
  rowClass?: (row: Row) => string;
  linked?: boolean;
  hovered?: RowKey;
  cursor?: RowKey;
  onSort?: (sort: GridSort) => void;
  onSelect?: (keys: RowKey[], row: Row) => void;
  onActivate?: (row: Row) => void;
  onContextMenu?: (row: Row, e: MouseEvent | KeyboardEvent) => void;
  onColumnResize?: (key: string, width: number) => void;
  onFocusRow?: (row: Row) => void;
  onHover?: (row: Row) => void;
}

// Virtualised data grid: sticky header, sortable and resizable columns, numeric columns
// right-aligned in tabular figures, row selection with Shift and Ctrl, keyboard navigation,
// Ctrl+C copies the selected rows as tab-separated text with full precision.

import { h, cx, clear, drag, disposer, copyText } from "./dom.js";
import { icon } from "./icons.js";
import { createVirtualList } from "./vlist.js";
import { formatNumber } from "./format.js";

/**
 * createDataGrid({ columns, rows, rowKey(row, i) -> key, sort: { key, dir: "asc"|"desc" } | null,
 *                  selected: Iterable<key>, rowHeight = 24, label, empty: Node,
 *                  sortRows = true,           // false: the grid only reports sort clicks, you reorder rows
 *                  rowClass(row) -> string, linked = false, hovered: key | null,
 *                  onSort(sort), onSelect(keys, row), onActivate(row), onContextMenu(row, event),
 *                  onColumnResize(key, width), onFocusRow(row), onHover(row | null) })
 * Column: { key, title, width = 100, minWidth = 40, numeric?, align?: "left"|"right"|"center",
 *           get(row) -> value, format(value, row) -> string | Node, digits?, compare(a, b)?, sortable = true,
 *           mono?, tone(value, row) -> "failed"|"warning"|"completed"|"running"|"cancelled"|"muted"|"accent"|null,
 *           title tooltip via `tip` }
 * linked: rows stand for model items; the selection and the shared hover (hovered) carry the
 *   viewport's colours as a stripe. select(keys, { cursor }) and update({ selected, cursor })
 *   move the keyboard cursor and the Shift-range anchor to the row with key `cursor`.
 *   -> { el, scrollToRow(key, align), select(keys, { scroll, cursor }), setAnchor(key), selected() -> key[],
 *        focus(), viewRows() -> row[], update, destroy }
 */
export function createDataGrid<Row = unknown>(props: DataGridProps<Row> = {}) {
  const p = { columns: [], rows: [], rowHeight: 24, sortRows: true, rowKey: (r, i) => i, ...props };
  let sort = p.sort ?? null;
  let order: Int32Array = null; // Int32Array of row indices in view order
  let selected = new Set(p.selected ?? []);
  let cursor = -1;
  let anchor = -1;
  let keyToView = null;
  const d = disposer();
  const gid = `ui-grid-${Math.random().toString(36).slice(2, 7)}`;

  const headRow = h("div", { class: "ui-grid-hrow", role: "row" });
  const head = h("div", { class: "ui-grid-head", role: "rowgroup" }, headRow);
  const list = createVirtualList({
    rowHeight: p.rowHeight,
    className: "ui-grid-body",
    createRow: () => h("div", { class: "ui-grid-row", role: "row" }),
    renderRow,
    onScroll: () => {},
  });
  const emptyEl = h("div", { class: "ui-grid-empty" });
  const el = h(
    "div",
    { class: cx("ui-grid", { "ui-linked": p.linked }), role: "grid", tabindex: "0" },
    head,
    list.el,
    emptyEl,
  );
  list.el.tabIndex = -1;
  d.on(list.el, "scroll", () => {
    headRow.style.transform = `translateX(${-list.el.scrollLeft}px)`;
  });

  const colVal = (c, row) => (c.get ? c.get(row) : row[c.key]);
  const cellContent = (c, row) => {
    const v = colVal(c, row);
    if (c.format) return c.format(v, row);
    if (typeof v === "number") return c.numeric === "int" ? String(v) : formatNumber(v, { digits: c.digits });
    return v == null ? "" : String(v);
  };
  const keyOf = (vi) => p.rowKey(p.rows[order[vi]], order[vi]);

  function setWidths() {
    let total = 0;
    p.columns.forEach((c, i) => {
      const w = c.width ?? 100;
      el.style.setProperty(`--c${i}`, `${w}px`);
      total += w;
    });
    el.style.setProperty("--grid-w", `${total}px`);
    list.sizer.style.minWidth = `${total}px`;
  }

  function buildOrder() {
    const n = p.rows.length;
    order = new Int32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    if (sort && p.sortRows) {
      const c = p.columns.find((x) => x.key === sort.key);
      if (c) {
        const vals = new Array(n);
        for (let i = 0; i < n; i++) vals[i] = colVal(c, p.rows[i]);
        const dir = sort.dir === "desc" ? -1 : 1;
        const cmp =
          c.compare ??
          ((a, b) => {
            if (a == null) return b == null ? 0 : 1;
            if (b == null) return -1;
            return typeof a === "number" && typeof b === "number"
              ? a - b
              : String(a).localeCompare(String(b), undefined, { numeric: true });
          });
        order.sort((i, j) => cmp(vals[i], vals[j]) * dir || i - j);
      }
    }
    keyToView = null;
  }

  function viewIndexOfKey(k) {
    if (!keyToView) {
      keyToView = new Map();
      for (let vi = 0; vi < order.length; vi++) keyToView.set(keyOf(vi), vi);
    }
    return keyToView.get(k) ?? -1;
  }

  function renderHead() {
    head.classList.toggle(
      "has-captions",
      p.columns.some((c) => c.caption),
    );
    clear(
      headRow,
      p.columns.map((c, i) => {
        const sorted = sort?.key === c.key;
        const align = c.align ?? (c.numeric ? "right" : "left");
        const cell = h(
          "div",
          {
            class: cx("ui-grid-hcell", `is-${align}`, {
              "is-sorted": sorted,
              "is-sortable": c.sortable !== false,
            }),
            role: "columnheader",
            style: { width: `var(--c${i})` },
            "aria-sort": sorted ? (sort.dir === "asc" ? "ascending" : "descending") : "none",
            "data-tip": c.tip ?? [c.title ?? c.key, c.caption, c.unit].filter(Boolean).join(" · "),
          },
          h(
            "span",
            { class: "ui-grid-htext" },
            c.title ?? c.key,
            c.caption && h("small", { class: "ui-grid-caption" }, c.caption),
          ),
          c.unit && h("span", { class: "ui-grid-hunit" }, c.unit),
          sorted && icon(sort.dir === "asc" ? "arrow-up" : "arrow-down", { className: "ui-grid-sorticon" }),
          h("span", { class: "ui-grid-resize", dataset: { col: i }, "aria-hidden": "true" }),
        );
        cell.dataset.col = String(i);
        return cell;
      }),
      h("div", { class: "ui-grid-hfill" }),
    );
  }

  function renderRow(row, vi) {
    const ri = order[vi];
    const r = p.rows[ri];
    const k = p.rowKey(r, ri);
    const sel = selected.has(k);
    row.className = cx("ui-grid-row", p.rowClass?.(r), {
      "is-selected": sel,
      "is-cursor": vi === cursor,
      "is-odd": vi & 1,
      "is-hover": p.hovered != null && p.hovered === k,
    });
    row.id = `${gid}-${vi}`;
    row.setAttribute("aria-rowindex", vi + 2);
    row.setAttribute("aria-selected", sel ? "true" : "false");
    const cols = p.columns;
    if (row.childElementCount !== cols.length) {
      clear(
        row,
        cols.map((c, i) =>
          h("div", {
            class: cx("ui-grid-cell", `is-${c.align ?? (c.numeric ? "right" : "left")}`, {
              "is-num": c.numeric,
              "is-mono": c.mono,
            }),
            role: "gridcell",
            style: { width: `var(--c${i})` },
          }),
        ),
      );
    }
    for (let i = 0; i < cols.length; i++) {
      const c = cols[i],
        cell = row.children[i];
      const content = cellContent(c, r);
      if (content instanceof Node) cell.replaceChildren(content);
      else cell.textContent = content == null ? "" : String(content);
      if (c.tone) {
        const tone = c.tone(colVal(c, r), r);
        if (cell.dataset.tone !== (tone ?? "")) {
          if (cell.dataset.tone) cell.classList.remove(`is-${cell.dataset.tone}`);
          if (tone) cell.classList.add(`is-${tone}`);
          cell.dataset.tone = tone ?? "";
        }
      }
    }
  }

  function repaint() {
    list.refresh();
    if (cursor >= 0) el.setAttribute("aria-activedescendant", `${gid}-${cursor}`);
  }

  function emit(vi) {
    p.onSelect?.([...selected], vi >= 0 ? p.rows[order[vi]] : null);
  }

  function selectRange(a, b) {
    const [lo, hi] = a < b ? [a, b] : [b, a];
    selected = new Set();
    for (let k = lo; k <= hi; k++) selected.add(keyOf(k));
  }

  function moveTo(vi, e) {
    const n = order.length;
    if (!n) return;
    vi = Math.max(0, Math.min(n - 1, vi));
    if (e.shiftKey) {
      if (anchor < 0) anchor = cursor < 0 ? vi : cursor;
      selectRange(anchor, vi);
    } else if (!(e.ctrlKey || e.metaKey)) {
      selected = new Set([keyOf(vi)]);
      anchor = vi;
    }
    cursor = vi;
    list.scrollToIndex(vi);
    repaint();
    if (!(e.ctrlKey || e.metaKey) || e.shiftKey) emit(vi);
    p.onFocusRow?.(p.rows[order[vi]]);
  }

  // Header: sort on click, resize on drag of the right edge, autosize on double-click of the edge.
  d.on(headRow, "pointerdown", (e) => {
    const rz = (e.target as Element).closest<HTMLElement>(".ui-grid-resize");
    if (rz) {
      e.preventDefault();
      e.stopPropagation();
      const i = +rz.dataset.col;
      const c = p.columns[i];
      const w0 = c.width ?? 100;
      drag(e, {
        cursor: "col-resize",
        onMove(dx) {
          c.width = Math.max(c.minWidth ?? 40, Math.round(w0 + dx));
          setWidths();
        },
        onEnd: () => p.onColumnResize?.(c.key, c.width),
      });
    }
  });
  d.on(headRow, "click", (e) => {
    if ((e.target as Element).closest<HTMLElement>(".ui-grid-resize")) return;
    const cell = (e.target as Element).closest<HTMLElement>(".ui-grid-hcell");
    if (!cell) return;
    const c = p.columns[+cell.dataset.col];
    if (c.sortable === false) return;
    if (sort?.key !== c.key) sort = { key: c.key, dir: c.numeric ? "desc" : "asc" };
    else if (sort.dir === (c.numeric ? "desc" : "asc"))
      sort = { key: c.key, dir: c.numeric ? "asc" : "desc" };
    else sort = null;
    const curKey = cursor >= 0 ? keyOf(cursor) : null;
    buildOrder();
    renderHead();
    if (curKey != null) cursor = viewIndexOfKey(curKey);
    repaint();
    p.onSort?.(sort);
  });
  d.on(headRow, "dblclick", (e) => {
    const rz = (e.target as Element).closest<HTMLElement>(".ui-grid-resize");
    if (!rz) return;
    const i = +rz.dataset.col;
    const c = p.columns[i];
    // Autosize from the visible rows and the header.
    const probe = h("span", { class: "ui-grid-measure" });
    el.append(probe);
    let w = 0;
    const [f, l] = list.visibleRange();
    const texts: (string | number | Node)[] = [c.title ?? c.key, c.caption ?? ""];
    for (let vi = f; vi <= l && vi < order.length; vi++) texts.push(cellContent(c, p.rows[order[vi]]));
    for (const t of texts) {
      probe.textContent = t instanceof Node ? t.textContent : String(t);
      w = Math.max(w, probe.offsetWidth);
    }
    probe.remove();
    c.width = Math.max(c.minWidth ?? 40, w + 28);
    setWidths();
    p.onColumnResize?.(c.key, c.width);
  });

  d.on(list.el, "pointerdown", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-grid-row");
    if (!row) return;
    const vi = list.indexOf(row);
    if (vi < 0) return;
    if (e.button === 2 && selected.has(keyOf(vi))) return;
    if (e.button !== 0 && e.button !== 2) return;
    el.focus({ preventScroll: true });
    const k = keyOf(vi);
    if (e.shiftKey && anchor >= 0) selectRange(anchor, vi);
    else if (e.ctrlKey || e.metaKey) {
      selected.has(k) ? selected.delete(k) : selected.add(k);
      anchor = vi;
    } else {
      selected = new Set([k]);
      anchor = vi;
    }
    cursor = vi;
    repaint();
    emit(vi);
  });
  let hoverKey;
  d.on(list.el, "pointermove", (e) => {
    if (!p.onHover) return;
    const row = (e.target as Element).closest<HTMLElement>(".ui-grid-row");
    const vi = row ? list.indexOf(row) : -1;
    const k = vi >= 0 ? keyOf(vi) : undefined;
    if (k === hoverKey) return;
    hoverKey = k;
    p.onHover(vi >= 0 ? p.rows[order[vi]] : null);
  });
  d.on(list.el, "pointerleave", () => {
    if (hoverKey === undefined) return;
    hoverKey = undefined;
    p.onHover?.(null);
  });
  d.on(list.el, "dblclick", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-grid-row");
    const vi = row ? list.indexOf(row) : -1;
    if (vi >= 0) p.onActivate?.(p.rows[order[vi]]);
  });
  d.on(list.el, "contextmenu", (e) => {
    const row = (e.target as Element).closest<HTMLElement>(".ui-grid-row");
    const vi = row ? list.indexOf(row) : -1;
    if (vi >= 0 && p.onContextMenu) p.onContextMenu(p.rows[order[vi]], e);
  });
  d.on(el, "keydown", (e) => {
    const n = order.length;
    if (!n) return;
    const page = Math.max(1, Math.floor(list.el.clientHeight / p.rowHeight) - 1);
    const i = cursor < 0 ? -1 : cursor;
    const mod = e.ctrlKey || e.metaKey;
    if (e.key === "ArrowDown") moveTo(i + 1, e);
    else if (e.key === "ArrowUp") moveTo(i - 1, e);
    else if (e.key === "PageDown") moveTo(i + page, e);
    else if (e.key === "PageUp") moveTo(i - page, e);
    else if (e.key === "Home") moveTo(0, e);
    else if (e.key === "End") moveTo(n - 1, e);
    else if (e.key === "Enter" && i >= 0) p.onActivate?.(p.rows[order[i]]);
    else if (e.key === " " && i >= 0) {
      const k = keyOf(i);
      if (mod) selected.has(k) ? selected.delete(k) : selected.add(k);
      else selected = new Set([k]);
      repaint();
      emit(i);
    } else if (mod && e.key.toLowerCase() === "a") {
      selected = new Set();
      for (let vi = 0; vi < n; vi++) selected.add(keyOf(vi));
      repaint();
      emit(i);
    } else if (mod && e.key.toLowerCase() === "c") {
      copyText(selectionTSV());
    } else if (e.key === "ContextMenu" && i >= 0) {
      p.onContextMenu?.(p.rows[order[i]], Object.assign(e, { target: list.rowAt(i) ?? el }));
    } else return;
    e.preventDefault();
  });

  function selectionTSV() {
    const out = [p.columns.map((c) => c.title ?? c.key).join("\t")];
    for (let vi = 0; vi < order.length; vi++) {
      if (!selected.has(keyOf(vi))) continue;
      const r = p.rows[order[vi]];
      out.push(
        p.columns
          .map((c) => {
            const v = colVal(c, r);
            return v == null ? "" : String(v);
          })
          .join("\t"),
      );
    }
    return out.join("\n");
  }

  /** Move the keyboard cursor and the range anchor to the row with this key, if it is in view. */
  function placeCursor(key) {
    if (key == null) return;
    const vi = viewIndexOfKey(key);
    if (vi < 0) return;
    cursor = vi;
    anchor = vi;
  }

  function renderAll() {
    el.setAttribute("aria-label", p.label ?? "");
    el.setAttribute("aria-rowcount", String(p.rows.length + 1));
    el.setAttribute("aria-multiselectable", "true");
    setWidths();
    buildOrder();
    renderHead();
    list.setCount(order.length);
    emptyEl.hidden = p.rows.length > 0 || !p.empty;
    clear(emptyEl, p.rows.length ? null : nodeOf(p.empty));
    repaint();
  }
  renderAll();
  return {
    el,
    scrollToRow(key, align = "center") {
      const vi = viewIndexOfKey(key);
      if (vi >= 0) {
        list.scrollToIndex(vi, align);
        cursor = vi;
        repaint();
      }
      return vi >= 0;
    },
    select(
      keys: Iterable<RowKey>,
      { scroll = false, cursor: at }: { scroll?: boolean; cursor?: RowKey } = {},
    ) {
      selected = new Set(keys);
      placeCursor(at);
      if (scroll && selected.size) this.scrollToRow(at ?? [...selected][selected.size - 1], "nearest");
      repaint();
    },
    setAnchor(key) {
      const vi = viewIndexOfKey(key);
      if (vi >= 0) anchor = vi;
    },
    selected: () => [...selected],
    viewRows: () => Array.from(order, (i) => p.rows[i]),
    focus: () => el.focus(),
    refresh: () => repaint(),
    update(patch: DataGridProps<Row>) {
      Object.assign(p, patch);
      if ("sort" in patch) sort = patch.sort;
      if ("selected" in patch) selected = new Set(patch.selected);
      if ("linked" in patch) el.classList.toggle("ui-linked", !!p.linked);
      if ("rows" in patch) hoverKey = undefined;
      if ("rows" in patch || "columns" in patch || "sort" in patch) renderAll();
      if ("cursor" in patch) placeCursor(patch.cursor);
      if (!("rows" in patch || "columns" in patch || "sort" in patch) || "cursor" in patch) repaint();
    },
    destroy() {
      d.run();
      list.destroy();
      el.remove();
    },
  };
}
