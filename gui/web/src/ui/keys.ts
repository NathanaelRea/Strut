// Keyboard shortcuts: one string form everywhere, e.g. "Mod+K", "Shift+F", "Space", "?", "ArrowRight".
// "Mod" is Cmd on macOS and Ctrl elsewhere. Matching is by event.key, case-insensitive for letters.

export const IS_MAC =
  typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "");

const ALIASES: Record<string, string> = {
  esc: "Escape",
  escape: "Escape",
  space: " ",
  spacebar: " ",
  enter: "Enter",
  return: "Enter",
  up: "ArrowUp",
  down: "ArrowDown",
  left: "ArrowLeft",
  right: "ArrowRight",
  del: "Delete",
  delete: "Delete",
  backspace: "Backspace",
  tab: "Tab",
  plus: "+",
  pgup: "PageUp",
  pgdn: "PageDown",
  pageup: "PageUp",
  pagedown: "PageDown",
  home: "Home",
  end: "End",
};

/** "Mod+Shift+K" -> { ctrl, meta, shift, alt, key } */
export function parseShortcut(s: string) {
  const parts = s.split(/\+(?!$)/);
  const out = { ctrl: false, meta: false, shift: false, alt: false, key: "" };
  for (const raw of parts) {
    const p = raw.toLowerCase();
    if (p === "mod") IS_MAC ? (out.meta = true) : (out.ctrl = true);
    else if (p === "ctrl" || p === "control") out.ctrl = true;
    else if (p === "cmd" || p === "meta") out.meta = true;
    else if (p === "shift") out.shift = true;
    else if (p === "alt" || p === "option") out.alt = true;
    else out.key = ALIASES[p] || (raw.length === 1 ? raw : raw[0].toUpperCase() + raw.slice(1));
  }
  return out;
}

const cache = new Map<string, ReturnType<typeof parseShortcut>>();

/** True when a KeyboardEvent matches a shortcut string (or any of an array of them). */
export function matchShortcut(ev: KeyboardEvent, shortcut: string | string[]) {
  if (Array.isArray(shortcut)) return shortcut.some((s) => matchShortcut(ev, s));
  let p = cache.get(shortcut);
  if (!p) cache.set(shortcut, (p = parseShortcut(shortcut)));
  if (ev.ctrlKey !== p.ctrl || ev.metaKey !== p.meta || ev.altKey !== p.alt) return false;
  const k = ev.key;
  // Printable symbols such as "?" already include Shift; only demand Shift for letters and named keys.
  const symbol = p.key.length === 1 && !/[a-z0-9 ]/i.test(p.key);
  if (!symbol && ev.shiftKey !== p.shift) return false;
  if (p.key.length === 1)
    return k.toLowerCase() === p.key.toLowerCase() || ev.code === `Key${p.key.toUpperCase()}`;
  return k === p.key;
}

const MAC_GLYPHS = { ctrl: "⌃", meta: "⌘", alt: "⌥", shift: "⇧" };
const KEY_LABELS: Record<string, string> = {
  " ": "Space",
  ArrowUp: "↑",
  ArrowDown: "↓",
  ArrowLeft: "←",
  ArrowRight: "→",
  Escape: "Esc",
  Enter: IS_MAC ? "↩" : "Enter",
  Backspace: IS_MAC ? "⌫" : "Backspace",
  Delete: "Del",
  PageUp: "PgUp",
  PageDown: "PgDn",
};

/** Split a shortcut into display keys for Kbd: "Mod+Shift+K" -> ["Ctrl", "Shift", "K"] (or glyphs on macOS). */
export function shortcutKeys(s: string) {
  const p = parseShortcut(s);
  const keys = [];
  if (IS_MAC) {
    if (p.ctrl) keys.push(MAC_GLYPHS.ctrl);
    if (p.alt) keys.push(MAC_GLYPHS.alt);
    if (p.shift) keys.push(MAC_GLYPHS.shift);
    if (p.meta) keys.push(MAC_GLYPHS.meta);
  } else {
    if (p.ctrl) keys.push("Ctrl");
    if (p.alt) keys.push("Alt");
    if (p.shift) keys.push("Shift");
    if (p.meta) keys.push("Win");
  }
  keys.push(KEY_LABELS[p.key] || (p.key.length === 1 ? p.key.toUpperCase() : p.key));
  return keys;
}

/** "Mod+K" -> "Ctrl+K" (or "⌘K" on macOS). */
export function formatShortcut(s: string) {
  return shortcutKeys(s).join(IS_MAC ? "" : "+");
}

/** True when the event comes from a text input, so single-key shortcuts should not fire. */
export function isTypingTarget(ev: Event) {
  const t = ev.target;
  if (!t || !(t instanceof Element)) return false;
  if ((t as HTMLElement).isContentEditable) return true;
  if (t.tagName === "TEXTAREA" || t.tagName === "SELECT") return true;
  if (t.tagName === "INPUT")
    return !["checkbox", "radio", "button", "range"].includes((t as HTMLInputElement).type);
  return false;
}

/**
 * A small dispatcher: bindShortcuts(target, [{ keys: "Mod+K", run, allowInInputs? }]).
 * Single-key bindings skip typing targets unless allowInInputs. Returns a remover.
 */
interface ShortcutBinding {
  keys: string | string[];
  run: (ev: KeyboardEvent) => void;
  when?: (ev: KeyboardEvent) => boolean;
  allowInInputs?: boolean;
}

export function bindShortcuts(target: EventTarget, bindings: Iterable<ShortcutBinding>) {
  const onKey = (ev: KeyboardEvent) => {
    if (ev.defaultPrevented) return;
    for (const b of bindings) {
      if (!matchShortcut(ev, b.keys)) continue;
      const plain = !ev.ctrlKey && !ev.metaKey && !ev.altKey;
      if (plain && isTypingTarget(ev) && !b.allowInInputs) continue;
      if (b.when && !b.when(ev)) continue;
      ev.preventDefault();
      b.run(ev);
      return;
    }
  };
  target.addEventListener("keydown", onKey as EventListener);
  return () => target.removeEventListener("keydown", onKey as EventListener);
}
