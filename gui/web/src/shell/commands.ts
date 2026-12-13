import type { App } from "../panels.js";
import * as ui from "../ui/index.js";
import { parityCase, parityNote, PARITY_HELP } from "../state/organization.js";

// Keyboard and command surfaces: the one global key handler, the command palette, the
// shortcut sheet and the quick-open picker. All read the app's command registry.
const GROUP_ORDER = [
  "Run",
  "File",
  "Editor",
  "Model",
  "Selection",
  "Viewport",
  "View",
  "Playback",
  "Plots",
  "Tables",
  "Modes",
  "Console",
  "Layout",
  "Go to",
  "Preferences",
  "Help",
];

// Browser and OS shortcuts the window never takes, even if a command claims them.
const RESERVED = [
  "Mod+W",
  "Mod+T",
  "Mod+N",
  "Mod+Q",
  "Mod+L",
  "Mod+R",
  "Mod+Shift+R",
  "Mod+Shift+T",
  "Mod+Shift+N",
  "Mod+Shift+W",
  "Mod+Tab",
  "Mod+Shift+Tab",
  "Mod+PageUp",
  "Mod+PageDown",
  "F5",
  "F11",
  "F12",
  "Mod+Shift+I",
  "Mod+Shift+J",
  "Mod+Shift+C",
  "Mod+=",
  "Mod+-",
  "Mod+0",
  "Mod++",
  "Alt+ArrowLeft",
  "Alt+ArrowRight",
  "Alt+Home",
];
// Editing keys that belong to a focused text field.
const EDITING = [
  "Mod+A",
  "Mod+C",
  "Mod+V",
  "Mod+X",
  "Mod+Z",
  "Mod+Y",
  "Mod+Shift+Z",
  "Mod+ArrowLeft",
  "Mod+ArrowRight",
  "Mod+Backspace",
  "Mod+Delete",
  "Mod+Home",
  "Mod+End",
];
const ACTIVATES =
  "button, a[href], summary, [role=button], [role=tab], [role=option], [role=menuitem], [role=treeitem], " +
  "[role=checkbox], [role=switch], [role=radio], [role=slider], [role=tree], [role=grid], [role=listbox], [role=separator]";

const groupRank = (g, seen) => {
  const i = GROUP_ORDER.indexOf(g);
  return i >= 0 ? i : GROUP_ORDER.length + seen.indexOf(g);
};

/** Commands in display order: by group rank, then registration order. */
function orderedCommands(state) {
  const all = [...state.commands.values()];
  const seen = [...new Set(all.map((c) => c.group ?? "Commands"))];
  return all
    .map((c, i) => ({ c, i }))
    .sort(
      (a, b) =>
        groupRank(a.c.group ?? "Commands", seen) - groupRank(b.c.group ?? "Commands", seen) || a.i - b.i,
    )
    .map((x) => x.c);
}

const enabled = (c, s) => {
  try {
    return !c.enabled || !!c.enabled(s);
  } catch {
    return false;
  }
};

const PATHLIKE = /^(\/|~|[A-Za-z]:[\\/])/;
const folderOf = (x) => (x.group && x.group !== "." ? x.group : "");

/**
 * Rank scripts for a query. Space-separated terms must all match. A term found in the file name
 * ranks first, then a term found in the folder, then a fuzzy match on the name (letters in order).
 * Returns [{ script, score, indices }] with indices into the name.
 */
function rankScripts(scripts, query) {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const out = [];
  for (const x of scripts) {
    const folder = folderOf(x).toLowerCase();
    let score = 0,
      strong = true;
    const indices = new Set<number>();
    for (const term of terms) {
      const m = ui.fuzzyMatch(term, x.name);
      if (m && m.score >= 500) score += 2000 + m.score;
      else if (folder.includes(term)) score += 1500 - folder.indexOf(term) / 10;
      else if (m) {
        score += m.score;
        strong = false;
      } else {
        score = null;
        break;
      }
      if (m && (m.score >= 500 || !folder.includes(term))) for (const i of m.indices) indices.add(i);
    }
    if (score != null) out.push({ script: x, score, strong, indices: [...indices].sort((a, b) => a - b) });
  }
  // Scattered letter matches only fill in when nothing matches as a word.
  const strongOnly = out.some((r) => r.strong) ? out.filter((r) => r.strong) : out;
  return strongOnly.sort((a, b) => b.score - a.score);
}

// Open-by-path failures are reported where the user asked: the shell reports its own attempts
// (quick open, welcome), the Scripts panel reports its own.
export const shellOpens = { pending: false };

/** buildQuickOpen(app) -> { open(query), close(), destroy }: the kit's palette with a script ranking. */
export function openCatalogPath(app: App, path) {
  const file = app.getState().scripts.data?.find((s) => s.path === path);
  if (!file?.role || file.role === "entry") return app.openScript(path);
  ui.chooseScriptRoot(
    file,
    (root) => app.openScript(root),
    () => app.openScript(path, { inspectModel: false }).then(() => app.runCommand("focus.editor")),
  );
}

function buildQuickOpen(app: App) {
  const item = (x, indices?: number[]) => ({
    cmd: {
      id: x.path,
      path: x.path,
      title: x.name,
      detail: [
        folderOf(x),
        app.getState().organization.inspectionFailures.has(x.path)
          ? "Did not build"
          : x.role && x.role !== "entry"
            ? x.role
            : null,
        // Last, because the detail truncates from the start to keep the end of the folder.
        parityCase(x) && "Parity",
      ]
        .filter(Boolean)
        .join(" · "),
      icon: "file-code",
      tip: [x.path, parityNote(x)].filter(Boolean).join("\n"),
    },
    indices,
  });
  function rank(q, scripts) {
    const rows = [];
    if (PATHLIKE.test(q)) {
      rows.push({
        cmd: {
          id: "path:" + q,
          path: q,
          title: "Open " + (q.split(/[\\/]/).at(-1) || q),
          detail: q,
          tip: q,
          icon: "folder-open",
        },
      });
      for (const x of scripts) if (x.path.startsWith(q)) rows.push(item(x));
    } else if (q) {
      for (const r of rankScripts(scripts, q)) rows.push(item(r.script, r.indices));
    } else {
      const byPath = new Map(scripts.map((x) => [x.path, x]));
      const recent = app.visibleRecents().slice(0, 8);
      if (recent.length) rows.push({ head: "Recent" });
      for (const p of recent) {
        const x = byPath.get(p) ?? {
          path: p,
          name: p.slice(p.lastIndexOf("/") + 1),
          group: p.slice(0, p.lastIndexOf("/")),
        };
        const r = item(x);
        byPath.delete(p);
        r.cmd = { ...r.cmd, id: "recent:" + p, icon: "history" };
        rows.push(r);
      }
      if (byPath.size) rows.push({ head: "Catalog" });
      for (const x of byPath.values()) rows.push(item(x));
    }
    return rows;
  }
  const all = ui.createCheckbox({
    label: "Show all files",
    onChange: (checked) => {
      app.setEntriesOnly(!checked);
      refresh();
      palette.focusSearch();
    },
  });
  const parity = ui.createCheckbox({
    label: "Parity examples",
    title: PARITY_HELP,
    onChange: (checked) => {
      app.setParityOnly(checked);
      refresh();
      palette.focusSearch();
    },
  });
  const palette = ui.createCommandPalette({
    searchAccessory: ui.h("span", { class: "shell-quick-filters" }, parity.el, all.el),
    icon: "folder-open",
    label: "Open a script",
    runLabel: "Open",
    rank,
    emptyText: (q) =>
      app.getState().scripts.status === "ready"
        ? rankScripts(app.getState().scripts.data ?? [], q).length
          ? app.getState().organization.parityOnly && app.hasParityScripts()
            ? "Matches are hidden. Turn off Parity examples to search every script."
            : "Matches are hidden. Turn on Show all files to include dependencies, fragments and failed scripts."
          : `No script matches “${q}”. Paste an absolute path to open a file outside the catalog.`
        : "The catalog is unavailable. Paste an absolute path to a Tcl or Python script.",
    countText: (q, n, total) =>
      q && !PATHLIKE.test(q)
        ? `${ui.formatInt(n)} of ${ui.formatInt(total)}`
        : `${ui.formatInt(total)} scripts`,
    onRun: (cmd) => {
      shellOpens.pending = true;
      if ("path" in cmd && typeof cmd.path === "string") void openCatalogPath(app, cmd.path);
    },
  });
  function refresh() {
    const s = app.getState();
    const commands = app.visibleScripts();
    all.update({ checked: !s.organization.entriesOnly });
    const hasParity = app.hasParityScripts();
    parity.el.hidden = !hasParity;
    parity.update({ checked: hasParity && s.organization.parityOnly });
    palette.update({
      commands,
      placeholder:
        s.scripts.status === "ready"
          ? `Search ${ui.formatInt(commands.length)} scripts by name or folder, or paste an absolute path`
          : "Paste an absolute path to a Tcl or Python script",
    });
  }
  return {
    open(query = "") {
      refresh();
      palette.open(query);
    },
    close: () => palette.close(),
    destroy: () => palette.destroy(),
  };
}

/** buildCommandSurfaces(app, { onRan }) -> { openPalette(q), openSheet(), openQuick(q), destroy } */
export function buildCommandSurfaces(app: App) {
  const cleanups = [];
  const run = (cmd) => {
    const recent = [
      cmd.id,
      ...(app.getState().layout.recentCommands ?? []).filter((id) => id !== cmd.id),
    ].slice(0, 5);
    app.setLayout({ recentCommands: recent });
    Promise.resolve()
      .then(() => app.runCommand(cmd.id))
      .catch((error) => console.error(error));
  };

  // ---- Command palette.
  const palette = ui.createCommandPalette({ placeholder: "Type a command", onRun: run });
  const paletteItems = () => {
    const s = app.getState();
    return orderedCommands(s).map((c) => ({
      id: c.id,
      title: c.title,
      group: c.group ?? "Commands",
      shortcut: c.shortcut || undefined,
      icon: c.icon,
      keywords: c.keywords,
      hint: c.hint,
      disabled: !enabled(c, s),
    }));
  };
  function openPalette(query = "") {
    quick.close();
    palette.update({
      commands: paletteItems(),
      recent: (app.getState().layout.recentCommands ?? []).filter((id) => app.getState().commands.has(id)),
    });
    palette.open(query);
  }

  // ---- Quick open: a picker over the catalog and recents, plus "open this path".
  const quick = buildQuickOpen(app);

  // ---- Shortcut sheet, generated from the registry.
  const sheetBody = ui.h("div", { class: "shell-sheet" });
  const sheet = ui.createDialog({
    title: "Keyboard shortcuts",
    width: 720,
    body: sheetBody,
    actions: [{ label: "Close", autofocus: true }],
  });
  function openSheet() {
    const s = app.getState();
    const groups = new Map();
    for (const c of orderedCommands(s)) {
      if (!c.shortcut) continue;
      const g = c.group ?? "Commands";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(c);
    }
    // Two balanced columns that scroll together (CSS columns would overflow sideways).
    const cols = [[], []],
      rows = [0, 0];
    for (const entry of groups) {
      const k = rows[0] <= rows[1] ? 0 : 1;
      cols[k].push(entry);
      rows[k] += entry[1].length + 2;
    }
    ui.clear(
      sheetBody,
      ui.h(
        "div",
        { class: "shell-sheet-cols" },
        cols.map((col) =>
          ui.h(
            "div",
            { class: "shell-sheet-col" },
            col.map(([g, list]) =>
              ui.h(
                "section",
                { class: "shell-sheet-group" },
                ui.h("h3", null, g),
                list.map((c) =>
                  ui.h(
                    "div",
                    { class: ui.cx("shell-sheet-row", { "is-disabled": !enabled(c, s) }) },
                    ui.h("span", null, c.title),
                    ui.createKbd({ keys: c.shortcut }).el,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
      ui.h(
        "p",
        { class: "shell-sheet-note" },
        "Single-key shortcuts are ignored while you type in a field. Every command, with or without a shortcut, is in the command palette: ",
        ui.createKbd({ keys: "Mod+K" }).el,
      ),
    );
    sheet.open();
  }

  // ---- The one global key handler.
  const reserved = (e) => RESERVED.some((k) => ui.matchShortcut(e, k));
  function onKey(e) {
    if (e.defaultPrevented || e.isComposing || (e.repeat && !/^Arrow|^Page/.test(e.key))) return;
    if (["Control", "Shift", "Alt", "Meta"].includes(e.key)) return;
    if (document.querySelector("dialog[open]")) return;
    const typing = ui.isTypingTarget(e);
    const mod = e.ctrlKey || e.metaKey;
    if (typing && !mod) return;
    if (typing && EDITING.some((k) => ui.matchShortcut(e, k))) return;
    if (
      !mod &&
      !e.altKey &&
      (e.key === " " || e.key === "Enter") &&
      e.target instanceof Element &&
      e.target.closest(ACTIVATES)
    )
      return;
    if (reserved(e)) return;
    if (mod && (e.key === "c" || e.key === "C") && String(getSelection?.() ?? "")) return;
    const s = app.getState();
    for (const c of s.commands.values()) {
      if (!c.shortcut || !ui.matchShortcut(e, c.shortcut) || !enabled(c, s)) continue;
      e.preventDefault();
      Promise.resolve()
        .then(() => c.run())
        .catch((error) => console.error(error));
      return;
    }
  }
  addEventListener("keydown", onKey);
  cleanups.push(() => removeEventListener("keydown", onKey));

  return {
    openPalette,
    openQuick: (q = "") => {
      palette.close();
      quick.open(q);
    },
    openSheet,
    destroy() {
      cleanups.forEach((fn) => fn());
      palette.destroy();
      quick.destroy();
      sheet.destroy();
    },
  };
}
