export type DomChild = Node | string | number | bigint | boolean | null | undefined | readonly DomChild[];
type DomAttrs = Record<string, unknown>;
type PointAnchor = {
  x?: number;
  y?: number;
  clientX?: number;
  clientY?: number;
  width?: number;
  height?: number;
};
export type Anchor = Element | PointAnchor;
type UiEventMap = HTMLElementEventMap & WindowEventMap & DocumentEventMap;
type ListenerOptions = boolean | AddEventListenerOptions;
type Cleanup = () => void;
interface DragOptions {
  onMove?: (dx: number, dy: number, e: PointerEvent) => void;
  onEnd?: (e: PointerEvent) => void;
  cursor?: string;
}

// Tiny DOM helpers shared by every component. No state, no fetch.

/**
 * h("div", { class: "a b", style: { width: "4px" }, onClick: fn, dataset: { id: 1 }, "aria-label": "x" }, child, "text")
 * Children may be Nodes, strings, numbers, arrays, null or false (skipped).
 */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs?: DomAttrs,
  ...children: DomChild[]
): HTMLElementTagNameMap[K];
export function h<T extends HTMLElement>(tag: T, attrs?: DomAttrs, ...children: DomChild[]): T;
export function h(tag: string, attrs?: DomAttrs, ...children: DomChild[]): HTMLElement;
export function h(tag: string | HTMLElement, attrs?: DomAttrs, ...children: DomChild[]): HTMLElement {
  const el = typeof tag === "string" ? document.createElement(tag) : tag;
  if (attrs) setAttrs(el, attrs);
  append(el, children);
  return el;
}

export function setAttrs<T extends HTMLElement>(el: T, attrs: DomAttrs): T {
  for (const k in attrs) {
    const v = attrs[k];
    if (k === "class" || k === "className") el.className = String(v || "");
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k.startsWith("on") && typeof v === "function")
      el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
    else if (k === "text") el.textContent = String(v ?? "");
    else if (v === false || v == null) el.removeAttribute(k);
    else if (v === true) el.setAttribute(k, "");
    else if (k in el && k !== "list" && k !== "type" && typeof el[k] !== "function" && !k.includes("-"))
      el[k] = v;
    else el.setAttribute(k, String(v));
  }
  return el;
}

export function append<T extends ParentNode>(el: T, children: readonly DomChild[]): T {
  for (const c of children) {
    if (c == null || c === false) continue;
    if (Array.isArray(c)) append(el, c);
    else el.append(c instanceof Node ? c : String(c));
  }
  return el;
}

/** Replace all children. */
export function clear<T extends ParentNode>(el: T, ...children: DomChild[]): T {
  el.replaceChildren();
  return append(el, children);
}

/** Join class names, skipping falsy entries. cx("a", cond && "b", { c: true }) */
export function cx(...parts: (string | false | null | undefined | Record<string, unknown>)[]) {
  const out = [];
  for (const p of parts) {
    if (!p) continue;
    if (typeof p === "string") out.push(p);
    else for (const k in p) if (p[k]) out.push(k);
  }
  return out.join(" ");
}

/** addEventListener that returns its own remover. */
export function listen<K extends keyof UiEventMap>(
  target: EventTarget,
  type: K,
  fn: (e: UiEventMap[K]) => void,
  opts?: ListenerOptions,
): Cleanup;
export function listen(target: EventTarget, type: string, fn: EventListener, opts?: ListenerOptions): Cleanup;
export function listen(
  target: EventTarget,
  type: string,
  fn: EventListener,
  opts?: ListenerOptions,
): Cleanup {
  target.addEventListener(type, fn, opts);
  return () => target.removeEventListener(type, fn, opts);
}

/** Collects removers so destroy() is one call. */
export function disposer() {
  const fns: Cleanup[] = [];
  return {
    add<T extends Cleanup>(fn: T): T {
      if (fn) fns.push(fn);
      return fn;
    },
    on<K extends string>(
      target: EventTarget,
      type: K,
      fn: (e: K extends keyof UiEventMap ? UiEventMap[K] : Event) => void,
      opts?: ListenerOptions,
    ) {
      return this.add(listen(target, type, fn as EventListener, opts));
    },
    run() {
      while (fns.length) {
        try {
          fns.pop()();
        } catch (e) {
          console.error(e);
        }
      }
    },
  };
}

let uidN = 0;
export const uid = (prefix = "ui") => `${prefix}-${++uidN}`;
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Read a CSS custom property as seen from `el` (theme subtrees work). */
export function cssVar(name: string, el: Element = document.documentElement) {
  return getComputedStyle(el).getPropertyValue(name).trim();
}

/** Call fn whenever the effective theme may have changed. Returns a remover. */
export function onThemeChange(fn: () => void) {
  const mq = matchMedia("(prefers-color-scheme: dark)");
  const mo = new MutationObserver(fn);
  mo.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme", "class", "style"],
  });
  mq.addEventListener("change", fn);
  return () => {
    mo.disconnect();
    mq.removeEventListener("change", fn);
  };
}

/** The shared top layer for menus, tooltips, toasts. Created on first use. */
export function layer(rootOnly = false) {
  // A modal <dialog> sits in the browser's top layer and makes the page inert, so
  // popovers opened from inside it must live inside it.
  const modals: ArrayLike<HTMLDialogElement> = rootOnly
    ? []
    : document.querySelectorAll<HTMLDialogElement>("dialog[open]");
  for (let i = modals.length - 1; i >= 0; i--) {
    const m = modals[i];
    if (!m.matches(":modal")) continue;
    let inner = m.querySelector<HTMLElement>(":scope > .ui-layer");
    if (!inner) {
      inner = h("div", { class: "ui-layer" });
      m.append(inner);
    }
    return inner;
  }
  let el = document.getElementById("ui-layer");
  if (!el) {
    el = h("div", { id: "ui-layer", class: "ui-layer" });
    document.body.append(el);
  }
  return el;
}

/**
 * Position a floating element next to an anchor rect (or a point), flipping to stay
 * on screen. placement: "bottom-start" | "bottom-end" | "top-start" | "right-start" | "top" | "bottom".
 */
export function place(el: HTMLElement, anchor: Anchor, placement = "bottom-start", gap = 4) {
  const r = anchor instanceof Element ? anchor.getBoundingClientRect() : rectFrom(anchor);
  el.style.left = "0px";
  el.style.top = "0px";
  const w = el.offsetWidth;
  const hgt = el.offsetHeight;
  const vw = innerWidth;
  const vh = innerHeight;
  let [side, align] = placement.split("-");
  let x;
  let y;
  if (side === "right" || side === "left") {
    x = side === "right" ? r.right + gap : r.left - w - gap;
    if (x + w > vw - 4 && side === "right") x = r.left - w - gap;
    if (x < 4) x = r.right + gap;
    y = align === "start" ? r.top - 4 : align === "end" ? r.bottom - hgt : r.top + (r.height - hgt) / 2;
    if (y + hgt > vh - 4) y = vh - hgt - 4;
  } else {
    y = side === "top" ? r.top - hgt - gap : r.bottom + gap;
    if (side === "bottom" && y + hgt > vh - 4 && r.top - hgt - gap > 4) y = r.top - hgt - gap;
    if (side === "top" && y < 4) y = r.bottom + gap;
    x = align === "start" ? r.left : align === "end" ? r.right - w : r.left + (r.width - w) / 2;
  }
  x = clamp(x, 4, Math.max(4, vw - w - 4));
  y = clamp(y, 4, Math.max(4, vh - hgt - 4));
  el.style.left = `${Math.round(x)}px`;
  el.style.top = `${Math.round(y)}px`;
}

function rectFrom(p: PointAnchor) {
  const x = p.x ?? p.clientX ?? 0;
  const y = p.y ?? p.clientY ?? 0;
  const w = p.width ?? 0;
  const hh = p.height ?? 0;
  return { left: x, top: y, right: x + w, bottom: y + hh, width: w, height: hh };
}

/** Wrap matched character indices in <mark>. Returns a DocumentFragment. */
export function highlight(text: string, indices: readonly number[]) {
  const frag = document.createDocumentFragment();
  if (!indices || !indices.length) {
    frag.append(text);
    return frag;
  }
  const set = new Set(indices);
  let run = "";
  let inMark = false;
  const flush = () => {
    if (!run) return;
    frag.append(inMark ? h("mark", null, run) : run);
    run = "";
  };
  for (let i = 0; i < text.length; i++) {
    const m = set.has(i);
    if (m !== inMark) {
      flush();
      inMark = m;
    }
    run += text[i];
  }
  flush();
  return frag;
}

/** Copy text to the clipboard, falling back to execCommand off secure origins. */
export async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = h("textarea", { value: text, style: { position: "fixed", opacity: "0" } });
    document.body.append(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}

/** Track pointer drags with capture. onMove(dx, dy, ev), onEnd(ev). Returns nothing. */
export function drag(ev: PointerEvent, { onMove, onEnd, cursor }: DragOptions) {
  const target = ev.currentTarget as HTMLElement;
  const x0 = ev.clientX;
  const y0 = ev.clientY;
  const id = ev.pointerId;
  try {
    target.setPointerCapture(id);
  } catch {
    /* pointer may already be gone */
  }
  if (cursor) document.documentElement.style.cursor = cursor;
  document.documentElement.classList.add("ui-dragging");
  const move = (e: PointerEvent) => onMove?.(e.clientX - x0, e.clientY - y0, e);
  const up = (e: PointerEvent) => {
    target.removeEventListener("pointermove", move);
    target.removeEventListener("pointerup", up);
    target.removeEventListener("pointercancel", up);
    document.documentElement.style.cursor = "";
    document.documentElement.classList.remove("ui-dragging");
    onEnd?.(e);
  };
  target.addEventListener("pointermove", move);
  target.addEventListener("pointerup", up);
  target.addEventListener("pointercancel", up);
}

/** Make an element's focusable descendants (in tab order). */
export function focusables(root: ParentNode) {
  return [
    ...root.querySelectorAll<HTMLElement>(
      'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    ),
  ].filter((e) => e.offsetParent !== null || e === document.activeElement);
}

/** Accept a Node, a string, or a function returning either. */
export function toNode(v: DomChild | (() => DomChild)) {
  if (typeof v === "function") v = v();
  if (v == null || v === false) return null;
  return v instanceof Node ? v : document.createTextNode(String(v));
}
