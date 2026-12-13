import type { ApiError, Script, Source } from "../../contract.js";
import * as ui from "../../ui/index.js";

import { samePath } from "./errors.js";

/** The editor can show another file while the shared script, model and run still refer to the entry. */
type FileRow = {
  id: string;
  file: string;
  label: string;
  icon: string;
  detail: string;
  tone?: string;
  title: string;
  line?: number;
  children: FileRow[];
};

export function editorFiles(shared) {
  let path = null,
    rootPath = shared.getState().script?.path;
  type Buffer = {
    script: Script | { path: string; name: string };
    source: { status: string; data?: Source; error?: string; unsupported?: boolean };
    edit: { text: string; dirty: boolean; saving: boolean; error?: string; unsupported?: boolean };
    pending?: Promise<boolean>;
  };
  const buffers = new Map<string, Buffer>(),
    listeners = new Set<() => void>();
  const dirty = () => [...buffers].filter(([, b]) => b.edit.dirty).map(([p]) => p);
  function reportDirty() {
    const paths = dirty(),
      previous = shared.getState().edit.dirtyFiles ?? [];
    if (paths.length !== previous.length || paths.some((p, i) => p !== previous[i]))
      shared.setDirtyFiles(paths);
  }
  const notify = () => {
    reportDirty();
    for (const listener of listeners) listener();
  };
  function snapshot(s) {
    if (s.script?.path !== rootPath) {
      rootPath = s.script?.path;
      path = null;
      buffers.clear();
    }
    const b = buffers.get(path);
    return b ? { ...s, script: b.script, source: b.source, edit: b.edit } : s;
  }
  const current = () => snapshot(shared.getState());
  const app = Object.create(shared);
  app.getState = current;
  app.select = (select, callback) => {
    let prior,
      initialized = false;
    const emit = () => {
      const s = current(),
        value = select(s);
      if (!initialized || !Object.is(prior, value)) {
        initialized = true;
        prior = value;
        callback(value, s);
      }
    };
    const off = shared.select((s) => select(snapshot(s)), emit);
    listeners.add(emit);
    return () => {
      off();
      listeners.delete(emit);
    };
  };
  async function open(file, force = false) {
    if (file === rootPath) {
      path = null;
      notify();
      return;
    }
    path = file;
    if (!force && buffers.has(file)) {
      notify();
      return;
    }
    const script = shared.getState().scripts.data?.find((s) => s.path === file) ?? {
      path: file,
      name: file.split("/").at(-1),
    };
    const b: Buffer = {
      script,
      source: { status: "loading" },
      edit: { text: "", dirty: false, saving: false },
    };
    buffers.set(file, b);
    notify();
    try {
      const data = await shared.readFileSource(file);
      b.source = { status: "ready", data };
      b.edit = { ...b.edit, text: data.text };
    } catch (failure) {
      const error = failure as ApiError;
      b.source = { status: "error", error: error.message, unsupported: error.unsupported };
    }
    if (buffers.get(file) === b) notify();
  }
  app.openScript = (file) =>
    file === path && file !== rootPath ? open(file, true) : shared.openScript(file);
  app.editSource = (text) => {
    const b = buffers.get(path);
    if (!b) return shared.editSource(text);
    b.edit = { ...b.edit, text, dirty: text !== b.source.data?.text, error: null };
    notify();
  };
  async function saveFile(file) {
    const b = buffers.get(file);
    if (!b?.edit.dirty) return true;
    if (b.pending) return b.pending;
    const text = b.edit.text;
    b.edit = { ...b.edit, saving: true, error: null };
    b.pending = (async () => {
      try {
        const data = await shared.writeFileSource(file, text);
        b.source = { status: "ready", data: { ...data, text } };
        b.edit = { ...b.edit, saving: false, dirty: b.edit.text !== text };
        return !b.edit.dirty;
      } catch (failure) {
        const error = failure as ApiError;
        b.edit = { ...b.edit, saving: false, error: error.message, unsupported: error.unsupported };
        ui.showToast({ tone: "failed", title: "Could not save " + file, message: error.message });
        return false;
      } finally {
        b.pending = null;
        notify();
      }
    })();
    notify();
    return b.pending;
  }
  app.saveSource = () => (path ? saveFile(path) : shared.saveSource());
  app.registerCommand = (c) =>
    shared.registerCommand({ ...c, enabled: c.enabled ? (s) => c.enabled(snapshot(s)) : undefined });
  async function saveAll() {
    for (const file of dirty()) if (!(await saveFile(file))) return false;
    return true;
  }
  function discard() {
    for (const p of dirty()) {
      const b = buffers.get(p);
      b.edit = { ...b.edit, text: b.source.data.text, dirty: false, error: null };
    }
    notify();
  }
  const tree = ui.createTree({
    label: "Entry script and included files",
    roots: [],
    onSelect: (_, row) => {
      if (!row?.file) return;
      void open(row.file).then(() => {
        if (row.line && current().script?.path === row.file) reveal?.(row.line);
      });
    },
  });
  const el = ui.h("aside", { class: "ed-files" }, ui.h("strong", null, "Entry files"), tree.el);
  let reveal, last;
  function paint() {
    const s = shared.getState(),
      root = s.script?.path,
      files = s.organization.scriptTrees.get(root)?.data?.files ?? [];
    const location = s.run.path === root ? s.run.errorLocation : null;
    const keys = [files, root, path, location, dirty().join("\n"), s.edit.dirty];
    if (last?.every((v, i) => v === keys[i])) return;
    last = keys;
    el.hidden = files.length < 2;
    if (el.hidden) return;
    const nodes = new Map<string, FileRow>(
      files.map((f) => {
        const frame = (location?.frames ?? []).findLast((r) => samePath(r.file, f.path));
        const line = location && samePath(location.file, f.path) ? location.line : frame?.line;
        const modified = f.path === root ? s.edit.dirty : buffers.get(f.path)?.edit.dirty;
        return [
          f.path,
          {
            id: f.path,
            file: f.path,
            label: f.path.split("/").at(-1),
            icon: "file-code",
            detail: [modified ? "Unsaved" : null, line ? "L" + line : null].filter(Boolean).join(" · "),
            tone: line ? "failed" : undefined,
            title: f.path + (line ? " · " + location.message : ""),
            line,
            children: [],
          },
        ];
      }),
    );
    const roots = [];
    for (const f of files) (nodes.get(f.parent)?.children ?? roots).push(nodes.get(f.path));
    tree.update({ roots, expanded: [...nodes.keys()], selected: [path ?? root] });
  }
  const off = shared.select((s) => s.organization.scriptTrees, paint);
  const offState = app.select((s) => s.edit, paint);
  const offErrors = shared.select((s) => s.run.errorLocation, paint);
  listeners.add(paint);
  async function revealError() {
    const s = shared.getState(),
      location = s.run.errorLocation;
    const files = s.organization.scriptTrees.get(rootPath)?.data?.files ?? [];
    const frames = [location, ...(location?.frames ?? []).slice().reverse()];
    for (const frame of frames) {
      if (!frame?.line) continue;
      const file =
        files.find((f) => samePath(f.path, frame.file))?.path ??
        (!frame.file || samePath(rootPath, frame.file) ? rootPath : null);
      if (!file) continue;
      await open(file);
      if (current().script?.path === file) reveal?.(frame.line);
      return;
    }
  }
  return {
    app,
    el,
    saveAll,
    discard,
    revealError,
    open,
    root: () => rootPath,
    onReveal: (fn) => {
      reveal = fn;
    },
    destroy() {
      off();
      offState();
      offErrors();
      tree.destroy();
      listeners.clear();
    },
  };
}
