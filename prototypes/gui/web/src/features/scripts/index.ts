import type { Feature } from "../registry.js";
import type { Script } from "../../contract.js";
// Scripts: open by absolute path, recents, and the catalog as a virtualised folder tree with
// fuzzy search, match highlighting, per-folder counts, keyboard navigation and failed-open marks.
import * as ui from "../../ui/index.js";
import { parityCase, parityNote, PARITY_HELP } from "../../state/organization.js";
import { createBookmarks } from "./bookmarks.js";

const PATHLIKE = /^(\/|~|[A-Za-z]:[\\/])/;
const RECENT = "recent";
const BOOKMARKS = "bookmarks";
const leafId = (path) => path;
const recentId = (path) => "r:" + path;
const bookmarkId = (path) => "b:" + path;
const rowIds = (path) => [leafId(path), recentId(path), bookmarkId(path)];
const folderOf = (s) => (s.group && s.group !== "." ? s.group : "");
const baseName = (p) => p.slice(p.lastIndexOf("/") + 1);

/** Folder tree for scripts. matches: Map(path -> {score, indices}) when searching. */
function describe(s) {
  const base = describeFile(s);
  return parityCase(s) ? "Parity · " + base : base;
}
function describeFile(s) {
  const lang = s.language === "python" || s.path.endsWith(".py") ? "Python" : "Tcl";
  if (!s.role || s.role === "entry") return lang + " · " + (s.includes?.length ?? 0) + " dependencies";
  return (
    lang +
    " · " +
    s.role +
    (s.includedBy?.length
      ? " · " + (lang === "Python" ? "imported" : "sourced") + " by " + s.includedBy.map(baseName).join(", ")
      : "")
  );
}

function catalogTree(scripts, matches, failures) {
  const root = { children: [], folders: new Map(), count: 0, score: -Infinity };
  for (const s of scripts) {
    const m = matches?.get(s.path);
    if (matches && !m) continue;
    let node = root,
      prefix = "";
    node.count++;
    for (const part of folderOf(s).split("/").filter(Boolean)) {
      prefix = prefix ? prefix + "/" + part : part;
      let next = node.folders.get(part);
      if (!next) {
        next = {
          id: "d:" + prefix,
          label: part,
          icon: "folder",
          children: [],
          folders: new Map(),
          count: 0,
          score: -Infinity,
        };
        node.folders.set(part, next);
        node.children.push(next);
      }
      next.count++;
      if (m) next.score = Math.max(next.score, m.score);
      node = next;
    }
    const offset = folderOf(s) ? folderOf(s).length + 1 : 0;
    const indices = m ? m.indices.filter((i) => i >= offset).map((i) => i - offset) : null;
    const failed = failures.get(s.path);
    const leaf = {
      id: leafId(s.path),
      path: s.path,
      label: s.name,
      icon: "file-code",
      score: m?.score ?? 0,
      tone: failed ? "failed" : undefined,
      detail: failed ? "did not build" : describe(s),
      note: parityNote(s),
    };
    // A fragment empties when appended, so highlighted labels are built afresh on every paint.
    if (indices?.length) Object.defineProperty(leaf, "label", { get: () => ui.highlight(s.name, indices) });
    node.children.push(leaf);
  }
  const finish = (node) => {
    // Compact single-folder chains ("tests" > "fixtures" > "stress" reads as "tests/fixtures/stress").
    for (const child of node.children) {
      if (!child.folders) continue;
      while (child.children.length === 1 && child.children[0].folders) {
        const only = child.children[0];
        child.id = only.id;
        child.label = child.label + "/" + only.label;
        child.children = only.children;
        child.folders = only.folders;
      }
      finish(child);
    }
    if (matches) node.children.sort((a, b) => b.score - a.score);
  };
  finish(root);
  const strip = (n) =>
    n.folders
      ? { id: n.id, label: n.label, icon: n.icon, count: n.count, children: n.children.map(strip) }
      : n;
  return { roots: root.children.map(strip), count: root.count };
}

/**
 * Search terms are separated by spaces and must all match. A term found in the file name ranks
 * first, then a term found in the folder, then a fuzzy match on the name (letters in order).
 */
function search_(scripts, query) {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const out = new Map();
  for (const x of scripts) {
    const folder = folderOf(x).toLowerCase(),
      offset = folder ? folder.length + 1 : 0;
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
      if (m && (m.score >= 500 || !folder.includes(term))) for (const i of m.indices) indices.add(i + offset);
    }
    if (score != null) out.set(x.path, { score, strong, indices: [...indices].sort((a, b) => a - b) });
  }
  // Scattered letter matches only fill in when nothing matches as a word.
  if ([...out.values()].some((r) => r.strong)) for (const [k, r] of out) if (!r.strong) out.delete(k);
  return out;
}

function folderIds(nodes, out = []) {
  for (const n of nodes)
    if (n.children) {
      out.push(n.id);
      folderIds(n.children, out);
    }
  return out;
}
function firstLeaf(nodes) {
  for (const n of nodes) {
    if (n.path) return n;
    const leaf = n.children && firstLeaf(n.children);
    if (leaf) return leaf;
  }
  return null;
}

function mount(root, app) {
  const cleanups = [];
  let query = "";
  let browseExpanded = null; // folders the user opened while not searching
  let lastPick = null;
  let pathAttempt = false; // this panel reports only the open-by-path failures it started
  const bookmarks = createBookmarks(app, () => rebuild());

  const search = ui.createSearchField({
    placeholder: "Search scripts, or paste a path",
    width: "100%",
    label: "Search the catalog or open by path",
    onInput: (v) => {
      query = v;
      rebuild();
    },
    onChange: () => openTop(),
  });
  search.input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      tree.focus();
    }
  });
  const note = ui.h("div", { class: "scripts-note", hidden: true });
  const all = ui.createCheckbox({ label: "Show all files", onChange: (on) => app.setEntriesOnly(!on) });
  const parity = ui.createCheckbox({
    label: "Parity examples",
    title: PARITY_HELP,
    onChange: (on) => app.setParityOnly(on),
  });
  parity.el.classList.add("scripts-parity");
  const engines = ui.h("span", { class: "scripts-engines" });
  const head = ui.h(
    "div",
    { class: "scripts-head" },
    search.el,
    ui.h(
      "div",
      { class: "scripts-filters" },
      ui.h("span", { class: "scripts-toggles" }, all.el, parity.el),
      engines,
    ),
    note,
  );

  const tree = ui.createTree({
    tooltip: (node) =>
      node.path
        ? [
            node.path,
            node.detail,
            node.note,
            bookmarks.get(node.path)?.note && "Note: " + bookmarks.get(node.path).note,
          ]
            .filter(Boolean)
            .join("\n")
        : node.label,
    trailing: (node) => {
      if (!node.path) return [];
      const marked = bookmarks.has(node.path);
      return [
        {
          id: "bookmark",
          icon: "pin",
          label: marked ? "Remove bookmark" : "Bookmark this script",
          pressed: marked,
          always: marked && node.id === bookmarkId(node.path),
        },
      ];
    },
    onAction: (id, node) => {
      if (id === "bookmark" && node.path) bookmarks.toggle(node.path);
    },
    onContextMenu: (node, e) => {
      if (!node.path) return;
      e.preventDefault();
      const marked = bookmarks.has(node.path);
      ui.showContextMenu(
        e,
        [
          { id: "open", label: `Open ${baseName(node.path)}`, icon: "folder-open" },
          { type: "separator" },
          { id: "bookmark", label: marked ? "Remove bookmark" : "Bookmark", icon: "pin" },
          { id: "note", label: marked ? "Edit bookmark note…" : "Bookmark with a note…" },
          { type: "separator" },
          { id: "copy", label: "Copy path", icon: "copy" },
        ],
        (item) => {
          if (item.id === "open") open(node.path);
          else if (item.id === "bookmark") bookmarks.toggle(node.path);
          else if (item.id === "note") bookmarks.editNote(node.path, baseName(node.path));
          else if (item.id === "copy") ui.copyText(node.path);
        },
      );
    },
    multi: false,
    label: "Scripts",
    roots: [],
    rowHeight: 22,
    onSelect: (_, node) => {
      lastPick = { node, at: performance.now() };
    },
    onActivate: (node) => activate(node, true),
  });
  tree.el.classList.add("scripts-tree");
  tree.el.addEventListener("click", (e) => {
    const row = (e.target as Element).closest(".ui-tree-row");
    if (
      !row ||
      (e.target as Element).closest("[data-twisty]") ||
      !lastPick ||
      performance.now() - lastPick.at > 800
    )
      return;
    activate(lastPick.node, false);
    lastPick = null;
  });
  tree.el.addEventListener("keydown", (e) => {
    lastPick = null;
    if (e.key === "Escape" && query) {
      e.preventDefault();
      search.update({ value: "" });
      query = "";
      rebuild();
      search.focus();
    }
  });
  // Panel-scoped shortcut: Ctrl+F inside the panel searches the catalog.
  root.addEventListener("keydown", (e) => {
    if (!ui.matchShortcut(e, "Mod+F")) return;
    e.preventDefault();
    search.focus();
    search.input.select();
  });
  const body = ui.h("div", { class: "scripts-body" });
  root.classList.add("scripts");
  root.append(head, body);

  function activate(node, keyboard) {
    if (!node) return;
    if (node.openPath) {
      pathAttempt = true;
      return open(node.openPath);
    }
    if (node.path) return open(node.path);
    if (!keyboard && node.children) tree.expand(node.id, !tree.expanded().includes(node.id));
  }
  function open(path) {
    const file = app.getState().scripts.data?.find((s) => s.path === path);
    if (!file || !file.role || file.role === "entry") return void app.openScript(path);
    ui.chooseScriptRoot(
      file,
      (root) => app.openScript(root),
      () => app.openScript(path, { inspectModel: false }).then(() => app.runCommand("focus.editor")),
    );
  }
  function openTop() {
    const q = query.trim();
    if (PATHLIKE.test(q)) {
      pathAttempt = true;
      return open(q);
    }
    const leaf = firstLeaf(currentRoots);
    if (leaf) open(leaf.path);
  }

  let currentRoots = [];
  let shown = null;
  function show(node) {
    if (shown === node) return;
    shown = node;
    body.replaceChildren(node);
  }

  function rebuild() {
    const s = app.getState();
    const res = s.scripts;
    const failures = s.organization.inspectionFailures;

    if (res.status === "loading" || (res.status === "idle" && !res.data)) {
      search.update({ count: null, disabled: false });
      return show(ui.createSkeleton({ rows: 12, columns: [0.7, 0.12] }).el);
    }
    if (res.status === "error" && !res.data) {
      if (s.metaError) {
        search.update({ disabled: true });
        return show(
          ui.createEmptyState({ title: "Catalog offline", help: "Reconnect from the start screen." }).el,
        );
      }
      return show(
        ui.createEmptyState({
          icon: "error",
          tone: "failed",
          title: "Could not list scripts",
          help: res.error,
          action: { label: "Retry", icon: "rerun", onClick: () => void app.loadScripts() },
        }).el,
      );
    }
    const scripts = app.visibleScripts();
    all.update({ checked: !s.organization.entriesOnly });
    const hasParity = app.hasParityScripts();
    parity.el.hidden = !hasParity;
    parity.update({ checked: hasParity && s.organization.parityOnly });
    const py = s.meta?.engines?.[".py"];
    engines.textContent = py ? "Tcl · " + (py.available ? "Python" : "Python unavailable") : "";
    const tcl = s.meta?.engines?.[".tcl"];
    engines.title = [
      tcl && "Tcl · " + tcl.name + " · " + tcl.version,
      py?.available
        ? "Python · " + py.name + " · " + py.version + "\n" + (s.meta.pythonInterpreter ?? py.binary ?? "")
        : "No Python interpreter with Strut available",
    ]
      .filter(Boolean)
      .join("\n");
    const q = query.trim();
    const pathLike = PATHLIKE.test(q);
    let matches = null;
    if (q && !pathLike) {
      matches = search_(scripts, q);
    } else if (pathLike) {
      matches = new Map(
        scripts
          .filter((x) => x.path.startsWith(q) || q.startsWith(x.path))
          .map((x) => [x.path, { score: 0, indices: [] }]),
      );
    }
    const { roots, count } = catalogTree(scripts, matches, failures);
    const visible = new Set(scripts.map((x) => x.path));
    const hidden =
      q && !pathLike && scripts.length !== (res.data?.length ?? 0)
        ? search_(
            (res.data ?? []).filter((x) => !visible.has(x.path)),
            q,
          ).size
        : 0;
    const parityOn = hasParity && s.organization.parityOnly;
    const extra = [];
    if (pathLike)
      extra.push({ id: "open-path", openPath: q, label: `Open ${q}`, icon: "folder-open", detail: "Enter" });
    const marks = bookmarks.list();
    if (marks.length && !pathLike) {
      const known = new Map<string, Script>((res.data ?? []).map((x) => [x.path, x]));
      const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
      const shownMarks = marks.filter((b) =>
        terms.every((t) => b.path.toLowerCase().includes(t) || b.note.toLowerCase().includes(t)),
      );
      if (shownMarks.length)
        extra.push({
          id: BOOKMARKS,
          label: "Bookmarks",
          icon: "pin",
          count: shownMarks.length,
          children: shownMarks.map((b) => {
            const x = known.get(b.path),
              failed = failures.get(b.path);
            return {
              id: bookmarkId(b.path),
              path: b.path,
              label: x?.name ?? baseName(b.path),
              icon: "file-code",
              tone: failed ? "failed" : undefined,
              detail:
                b.note ||
                (failed ? "did not build" : x ? describe(x) : b.path.slice(0, b.path.lastIndexOf("/"))),
              note: x && parityNote(x),
            };
          }),
        });
    }
    if (!q && s.recents.length) {
      const known = new Map<string, Script>((res.data ?? []).map((x) => [x.path, x]));
      const recent = app.visibleRecents().slice(0, 8);
      if (recent.length)
        extra.push({
          id: RECENT,
          label: "Recent",
          icon: "history",
          count: recent.length,
          children: recent.map((path) => {
            const x = known.get(path),
              failed = failures.get(path);
            return {
              id: recentId(path),
              path,
              label: x?.name ?? baseName(path),
              icon: "file-code",
              tone: failed ? "failed" : undefined,
              detail: failed ? "did not build" : x ? describe(x) : path.slice(0, path.lastIndexOf("/")),
              note: x && parityNote(x),
            };
          }),
        });
    }
    currentRoots = [...extra, ...roots];
    search.update({
      value: query,
      count: q && !pathLike ? `${ui.formatInt(count)} shown · ${hidden} hidden matches` : null,
      placeholder: `Search ${ui.formatInt(scripts.length)} scripts, or paste a path`,
    });
    if (!res.data?.length && !pathLike) {
      return show(
        ui.createEmptyState({
          icon: "folder",
          title: "The catalog is empty",
          help: "Start serve.py with --root DIR or a script path, or paste an absolute path above.",
        }).el,
      );
    }
    if (!currentRoots.length) {
      return show(
        ui.createEmptyState({
          icon: "search",
          compact: true,
          title: `No script matches “${q}”`,
          help: hidden
            ? parityOn
              ? "Turn off Parity examples to search every script in the catalog."
              : "Turn on Show all files to see dependencies, fragments and scripts that failed to load."
            : "Letters match in order across the folder and file name. Paste an absolute path to open a file outside the catalog.",
        }).el,
      );
    }
    let expanded;
    if (q) {
      if (browseExpanded == null) browseExpanded = tree.expanded();
      expanded = folderIds(currentRoots);
    } else {
      expanded = browseExpanded ?? defaultExpanded(s);
      browseExpanded = null;
    }
    const open = s.script?.path;
    tree.update({ roots: currentRoots, expanded, selected: open ? rowIds(open) : [] });
    show(tree.el);
    if (q) tree.el.scrollTop = 0;
  }
  function defaultExpanded(s) {
    const ids = [BOOKMARKS, RECENT];
    const open = s.script;
    if (open) {
      let prefix = "";
      for (const part of folderOf(open).split("/").filter(Boolean))
        ids.push("d:" + (prefix = prefix ? prefix + "/" + part : part));
    }
    return ids;
  }

  cleanups.push(
    app.select(
      (s) => s.openError,
      (err) => {
        if (err && !pathAttempt) err = null;
        if (err) pathAttempt = false;
        note.hidden = !err;
        note.classList.toggle("is-error", !!err && !err.unsupported);
        note.textContent = !err
          ? ""
          : err.unsupported
            ? "Opening by path is not available with this backend. Pick a script from the catalog, or restart serve.py with the script path as an argument."
            : `Could not open: ${err.error}`;
      },
    ),
  );
  cleanups.push(
    app.select((s) => s.organization.entriesOnly, rebuild),
    app.select((s) => s.organization.parityOnly, rebuild),
    app.select((s) => s.organization.inspectionFailures, rebuild),
    app.select((s) => s.meta, rebuild),
  );
  cleanups.push(
    app.registerCommand({
      id: "scripts.parity",
      title: "Toggle parity examples",
      group: "File",
      keywords: "parity verified catalog filter",
      enabled: () => app.hasParityScripts(),
      run: () => app.setParityOnly(!app.getState().organization.parityOnly),
    }),
    app.registerCommand({
      id: "scripts.all-files",
      title: "Toggle all catalog files",
      group: "File",
      run: () => app.setEntriesOnly(!app.getState().organization.entriesOnly),
    }),
  );
  cleanups.push(
    app.select(
      (s) => s.scripts,
      () => rebuild(),
    ),
  );
  cleanups.push(
    app.select(
      (s) => s.recents,
      () => {
        if (!query) rebuild();
      },
    ),
  );
  // Reveal the open script.
  cleanups.push(
    app.select(
      (s) => s.script,
      (script) => {
        if (!script) {
          tree.select([]);
          return;
        }
        tree.select(rowIds(script.path));
        if (!query) requestAnimationFrame(() => tree.reveal(leafId(script.path), "nearest"));
      },
    ),
  );
  cleanups.push(
    app.registerCommand({
      id: "scripts.reveal",
      title: "Reveal the open script in the catalog",
      group: "File",
      icon: "target",
      enabled: (s) => !!s.script,
      run: () => {
        if (query) {
          search.update({ value: "" });
          query = "";
          rebuild();
        }
        app.runCommand("focus.scripts");
        requestAnimationFrame(() => {
          tree.reveal(leafId(app.getState().script.path));
          tree.focus();
        });
      },
    }),
  );
  cleanups.push(
    app.registerCommand({
      id: "scripts.bookmark",
      title: "Bookmark the open script",
      group: "File",
      icon: "pin",
      keywords: "favourite favorite bookmark star pin",
      enabled: (s) => !!s.script,
      run: () => bookmarks.toggle(app.getState().script.path),
    }),
    app.registerCommand({
      id: "scripts.bookmark-note",
      title: "Edit the open script's bookmark note…",
      group: "File",
      keywords: "favourite favorite bookmark note",
      enabled: (s) => !!s.script,
      run: () => {
        const script = app.getState().script;
        bookmarks.editNote(script.path, script.name ?? baseName(script.path));
      },
    }),
    app.registerCommand({
      id: "scripts.bookmarks",
      title: "Show bookmarked scripts",
      group: "File",
      icon: "pin",
      keywords: "favourite favorite bookmarks",
      run: () => {
        if (query) {
          search.update({ value: "" });
          query = "";
        }
        rebuild();
        app.runCommand("focus.scripts");
        requestAnimationFrame(() => {
          tree.expand(BOOKMARKS, true);
          tree.reveal(BOOKMARKS);
          tree.focus();
        });
      },
    }),
  );
  cleanups.push(
    app.registerCommand({
      id: "scripts.search",
      title: "Search scripts",
      group: "File",
      icon: "search",
      keywords: "catalog find filter",
      enabled: (s) => !s.metaError,
      run: () => {
        app.runCommand("focus.scripts");
        requestAnimationFrame(() => {
          search.focus();
          search.input.select();
        });
      },
    }),
  );

  return () => {
    cleanups.forEach((fn) => fn());
    tree.destroy();
  };
}

export default { id: "scripts", panels: [{ title: "Scripts", slot: "left", mount }] } satisfies Feature;
