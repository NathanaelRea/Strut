// Script bookmarks: favourite scripts with an optional note, kept in the app's persisted settings.
import * as ui from "../../ui/index.js";

export const BOOKMARKS_KEY = "strut.gui.script-bookmarks.v1";
const NOTE_LIMIT = 500;
const LIMIT = 200;

export type Bookmark = { path: string; note: string; addedAt: number };

interface SettingsApp {
  getSetting?: (key: string) => string | null;
  setSetting?: (key: string, value: string) => void;
}

export function parseBookmarks(raw: string | null | undefined): Bookmark[] {
  if (!raw) return [];
  try {
    const list = JSON.parse(raw);
    if (!Array.isArray(list)) return [];
    const seen = new Set<string>();
    const out: Bookmark[] = [];
    for (const b of list) {
      if (!b || typeof b.path !== "string" || !b.path || seen.has(b.path)) continue;
      seen.add(b.path);
      out.push({
        path: b.path,
        note: typeof b.note === "string" ? b.note.slice(0, NOTE_LIMIT) : "",
        addedAt: Number.isFinite(b.addedAt) ? b.addedAt : 0,
      });
    }
    return out.slice(0, LIMIT);
  } catch {
    return [];
  }
}

/** createBookmarks(app, onChange) -> { list(), get(path), has(path), toggle(path), setNote(path, note), remove(path), editNote(path, name) } */
export function createBookmarks(app: SettingsApp, onChange: () => void) {
  let list = read();
  function read() {
    try {
      return parseBookmarks(app.getSetting?.(BOOKMARKS_KEY));
    } catch {
      return [];
    }
  }
  function store(next: Bookmark[]) {
    list = next.slice(0, LIMIT);
    try {
      app.setSetting?.(BOOKMARKS_KEY, JSON.stringify(list));
    } catch {
      /* the bookmarks stay for this session */
    }
    onChange();
  }
  const get = (path: string) => list.find((b) => b.path === path) ?? null;
  function add(path: string, note = "") {
    const old = get(path);
    store([
      { path, note: note.trim().slice(0, NOTE_LIMIT), addedAt: old?.addedAt ?? Date.now() },
      ...list.filter((b) => b.path !== path),
    ]);
  }
  function remove(path: string) {
    if (get(path)) store(list.filter((b) => b.path !== path));
  }
  function setNote(path: string, note: string) {
    const old = get(path);
    if (!old) return add(path, note);
    store(list.map((b) => (b.path === path ? { ...b, note: note.trim().slice(0, NOTE_LIMIT) } : b)));
  }
  function toggle(path: string) {
    if (get(path)) {
      remove(path);
      ui.showToast({ tone: "info", title: "Bookmark removed", message: path, timeout: 2500 });
    } else {
      add(path);
      ui.showToast({ tone: "completed", title: "Bookmarked", message: path, timeout: 2500 });
    }
  }
  /** Dialog to write the note of a bookmark; bookmarks the script on save when it is not yet. */
  function editNote(path: string, name: string) {
    const old = get(path);
    let note = old?.note ?? "";
    const field = ui.createTextField({
      value: note,
      placeholder: "What this script is for, or what to check",
      width: "100%",
      label: "Bookmark note",
      onInput: (v) => (note = v),
    });
    const commit = (close: () => void) => {
      setNote(path, note);
      close();
    };
    field.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") (e.preventDefault(), commit(() => dialog.close()));
    });
    const dialog = ui.createDialog({
      title: old ? `Bookmark note · ${name}` : `Bookmark ${name}`,
      body: ui.h(
        "div",
        { class: "scripts-bookmark-form" },
        ui.h("p", { class: "scripts-bookmark-path" }, path),
        field.el,
      ),
      actions: [
        ...(old
          ? [
              {
                label: "Remove bookmark",
                variant: "danger",
                onClick: (close: () => void) => {
                  remove(path);
                  close();
                },
              },
            ]
          : []),
        { label: "Cancel" },
        { label: "Save", variant: "primary", onClick: commit },
      ],
      onClose: () => dialog.destroy(),
    });
    dialog.open();
    field.focus();
  }
  return {
    list: () => list,
    get,
    has: (path: string) => !!get(path),
    toggle,
    setNote,
    remove,
    editNote,
    reload() {
      list = read();
      onChange();
    },
  };
}
