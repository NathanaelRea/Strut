import type { App } from "../panels.js";
import * as ui from "../ui/index.js";
import { watch, splitPath } from "./util.js";
import { parityCase, parityNote } from "../state/organization.js";
import { shellOpens, openCatalogPath } from "./commands.js";

// Whole-window states: the welcome surface when no script is open, backend unreachable,
// a script whose model failed to build, and a failed open-by-path.
const START = "uv run prototypes/gui/serve.py";

/** buildStates(app, frame, { openQuick, focusPanel, banner }) -> { destroy } */
export function buildStates(app: App, frame, shell) {
  const cleanups = [];
  const overlay = frame.overlay;

  // ---- Welcome surface.
  const pathField = ui.createTextField({
    placeholder: "Absolute path to a .tcl or .py file",
    icon: "folder",
    width: "100%",
    label: "Script path",
    onInput: (value) => openBtn.update({ disabled: !value.trim() }),
    onKeyDown: (e) => {
      if (e.key === "Enter") openPath();
    },
  });
  const openBtn = ui.createButton({ label: "Open", disabled: true, onClick: () => openPath() });
  const pathNote = ui.h("p", { class: "shell-welcome-note", role: "alert" });
  function openPath() {
    const path = pathField.value().trim();
    if (path) {
      shellOpens.pending = true;
      void openCatalogPath(app, path);
    }
  }
  const catalogBtn = ui.h(
    "button",
    { type: "button", class: "shell-cmdbtn shell-welcome-search", onClick: () => shell.openQuick() },
    ui.icon("search"),
    ui.h("span", { class: "shell-welcome-search-text" }, "Search the catalog"),
    ui.createKbd({ keys: "Mod+O" }).el,
  );
  const failedOpens = ui.createButton({
    label: "Failed opens",
    size: "sm",
    variant: "quiet",
    icon: "warning",
    onClick: () => app.runCommand("console.failed-opens"),
  });
  const diagnosticsBtn = ui.createButton({
    label: "Diagnostics",
    size: "sm",
    variant: "quiet",
    icon: "history",
    title: "Search the recorded opens, inspections and runs",
    onClick: () => app.runCommand("console.diagnostics"),
  });
  const recentList = ui.h("div", {
    class: "shell-recents",
    role: "group",
    "aria-label": "Suggested scripts",
  });
  const recentSection = ui.h(
    "section",
    { class: "shell-welcome-section" },
    ui.h("h3", null, "Recent"),
    recentList,
  );
  const backendBox = ui.h("div", { class: "shell-welcome-backend" });
  const welcome = ui.h(
    "div",
    { class: "shell-welcome" },
    ui.h(
      "div",
      { class: "shell-welcome-inner" },
      ui.h(
        "div",
        { class: "shell-welcome-head" },
        ui.h("span", { class: "shell-brand-mark shell-brand-mark--lg", "aria-hidden": "true" }, "S"),
        ui.h(
          "div",
          null,
          ui.h("h2", null, "Open a Tcl or Python script"),
          ui.h("p", null, "Check the model, run it, watch it, and read the results."),
        ),
      ),
      backendBox,
      ui.h("section", { class: "shell-welcome-section" }, ui.h("h3", null, "Catalog"), catalogBtn),
      ui.h(
        "section",
        { class: "shell-welcome-section" },
        ui.h("h3", null, "Open by path"),
        ui.h("div", { class: "shell-welcome-path" }, pathField.el, openBtn.el),
        pathNote,
      ),
      ui.h("div", { class: "shell-welcome-links" }, failedOpens.el, diagnosticsBtn.el),
      recentSection,
      ui.h(
        "p",
        { class: "shell-welcome-keys" },
        ui.createKbd({ keys: "Mod+O" }).el,
        " open  ",
        ui.createKbd({ keys: "Mod+K" }).el,
        " commands  ",
        ui.createKbd({ keys: "?" }).el,
        " shortcuts",
      ),
    ),
  );

  // ---- Script failed to build.
  const failure = ui.h("div", { class: "shell-failure" });

  let mode = "";
  function show(next: string, node?: HTMLElement) {
    if (next === mode) return;
    mode = next;
    overlay.hidden = !next;
    overlay.replaceChildren(node ?? "");
    frame.centre.classList.toggle("has-overlay", !!next);
    for (const panel of frame.centre.children) {
      if (panel instanceof HTMLElement && panel !== overlay) panel.inert = Boolean(next);
    }
  }

  cleanups.push(
    watch(
      app,
      (s) => [
        s.script,
        s.model.status,
        s.model.error,
        s.model.log,
        s.run.status,
        s.metaError,
        s.scripts,
        s.recents,
        s.organization.entriesOnly,
        s.organization.parityOnly,
        s.openError,
        s.openFailures,
      ],
      (s) => {
        if (!s.script) {
          renderWelcome(s);
          show("welcome", welcome);
          return;
        }
        if (s.model.status === "error" && s.run.status === "idle") {
          renderFailure(s);
          mode = "";
          show("failure:" + s.script.path + s.model.error, failure);
          return;
        }
        show("");
      },
    ),
  );

  function renderWelcome(s) {
    failedOpens.el.hidden = !s.openFailures.length || !s.commands.has("console.failed-opens");
    const down = !!s.metaError && s.scripts.status === "error";
    ui.clear(
      backendBox,
      down &&
        ui.createBanner({
          tone: "failed",
          title: "Cannot reach the Strut backend",
          message: ui.h(
            "span",
            null,
            "Start it from the repository root with ",
            ui.h("code", null, START),
            ", then retry. To try the window without an engine, add ?api=mock to the address.",
          ),
          details: s.metaError,
          detailsLabel: "Error",
          actions: [
            { label: "Retry", icon: "rerun", onClick: () => void app.init() },
            { label: "Copy command", icon: "copy", onClick: () => ui.copyText(START) },
          ],
        }).el,
    );
    backendBox.hidden = !down;
    welcome.querySelector<HTMLElement>(".shell-welcome-head").hidden = down;
    welcome.querySelector<HTMLElement>(".shell-welcome-keys").hidden = down;
    catalogBtn.disabled = s.scripts.status !== "ready";
    catalogBtn.querySelector(".shell-welcome-search-text").textContent =
      s.scripts.status === "ready"
        ? `Search ${ui.formatInt(app.visibleScripts().length)} scripts by name or folder`
        : s.scripts.status === "loading"
          ? "Loading the catalog…"
          : "The catalog is unavailable";
    for (const item of welcome.querySelectorAll<HTMLElement>(".shell-welcome-section")) item.hidden = down;
    pathField.update({ disabled: down });
    openBtn.update({ disabled: down || !pathField.value().trim() });
    const err = s.openError;
    pathNote.textContent = err
      ? err.unsupported
        ? "Opening by path is not available with this backend. Pick a script from the catalog, or restart serve.py with the script path as an argument."
        : `Could not open: ${err.error}`
      : "";
    pathNote.classList.toggle("is-error", !!err && !err.unsupported);
    pathNote.hidden = !err;
    const byPath = new Map<string, { name: string; group?: string; parityCase?: string | null }>(
      (s.scripts.data ?? []).map((x) => [x.path, x]),
    );
    const unresolved = new Set(s.openFailures.filter((f) => !f.resolvedAt).map((f) => f.path));
    const paths = app
      .visibleRecents()
      .filter((path) => !unresolved.has(path))
      .slice(0, 3);
    const hasRecent = paths.length > 0;
    // These scripts have parity coverage, which can use separate setup steps.
    const visible = app.visibleScripts();
    for (const script of [
      ...visible.filter((x) => parityCase(x)),
      ...visible.filter((x) => !parityCase(x)),
    ]) {
      if (paths.length >= 5) break;
      if (
        !unresolved.has(script.path) &&
        !paths.includes(script.path) &&
        (!script.role || script.role === "entry")
      )
        paths.push(script.path);
    }
    recentSection.querySelector("h3").textContent = hasRecent ? "Recent scripts and examples" : "Examples";
    const rows = paths.map((path) => {
      const x = byPath.get(path);
      const name = x?.name ?? path.slice(path.lastIndexOf("/") + 1),
        folder = x?.group ?? path.slice(0, path.lastIndexOf("/"));
      const b = ui.h(
        "button",
        { type: "button", class: "shell-recent", onClick: () => void openCatalogPath(app, path) },
        ui.icon("file-code"),
        ui.h("span", { class: "shell-recent-name" }, name),
        ui.h("span", { class: "shell-recent-folder" }, parityCase(x) ? "Parity · " + folder : folder),
      );
      ui.setTip(b, [path, parityNote(x)].filter(Boolean).join("\n"));
      return b;
    });
    ui.clear(recentList, rows);
    recentSection.hidden = down || !rows.length;
  }

  function renderFailure(s) {
    const { name } = splitPath(s.script);
    ui.clear(
      failure,
      ui.h(
        "div",
        { class: "shell-failure-inner" },
        ui.createBanner({
          tone: "failed",
          title: `${name} did not build a model`,
          message: s.model.error ?? "The engine stopped before the first analyze.",
          details: s.model.log ?? undefined,
          detailsLabel: "Engine output",
          open: true,
          actions: [
            {
              label: "Open in editor",
              icon: "code",
              variant: "primary",
              onClick: () => shell.focusPanel("editor"),
            },
            { label: "Retry", icon: "rerun", onClick: () => void app.openScript(s.script.path) },
            { label: "Open another script", icon: "folder-open", onClick: () => shell.openQuick() },
          ],
        }).el,
        ui.h(
          "p",
          { class: "shell-welcome-note", role: "alert" },
          "Library files and fragments of a larger script often build no model on their own. You can still run the script.",
        ),
      ),
    );
  }

  // ---- Failed open-by-path while a script is already open: a banner under the toolbar.
  cleanups.push(
    watch(
      app,
      (s) => [s.openError, s.script, s.model.stale, s.run.geometry, s.run.stale],
      (s) => {
        const err = s.openError;
        if (!err || !s.script || !shellOpens.pending) {
          shell.banner(
            (s.run.geometry ? s.run.stale : s.model.geometry && s.model.stale)
              ? ui.createBanner({
                  tone: "warning",
                  title: "Model is from the previous saved revision",
                  actions: [{ label: "Reinspect", onClick: () => app.reinspect() }],
                }).el
              : null,
          );
          return;
        }
        shellOpens.pending = false;
        shell.banner(
          ui.createBanner({
            tone: err.unsupported ? "info" : "failed",
            title: err.unsupported
              ? "Opening by path is not available with this backend"
              : "Could not open the script",
            message: err.unsupported
              ? "Pick a script from the catalog, or restart serve.py with the script path as an argument."
              : err.error,
            onDismiss: () => shell.banner(null),
          }).el,
        );
      },
    ),
  );

  return {
    destroy() {
      cleanups.forEach((fn) => fn());
    },
  };
}
