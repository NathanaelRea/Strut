import { runOptions, runPresets } from "../state/capture.js";
import type { App, Panel } from "../panels.js";
import { confirmRunEdits } from "./edits.js";
import { buildCaptureSheet } from "./capture.js";
// The window: toolbar, docks around the viewport, status bar, command surfaces, preferences
// and whole-window states. Features declare a slot; the shell places them.
//
// Modules: frame (docks and tabs), toolbar, statusbar, commands (key handler, palette, shortcut
// sheet, quick open), prefs, states (welcome, model failure, open errors), notify (toasts,
// document title, unsaved-edits guard), util.
//
// Shortcut rule: commands in the registry are global; the shell's one key handler runs them.
// A panel may handle a key itself while focus is inside it (Ctrl+F finds in that panel, Escape
// closes its find bar); it calls preventDefault and the global handler then leaves the key alone.
import * as ui from "../ui/index.js";
import { isLive, runActive, backgroundRun, LAYOUT_DEFAULTS } from "../state/app.js";
import { buildFrame, type Adapt } from "./frame.js";
import { buildWorkspace } from "./workspace.js";
import { buildToolbar } from "./toolbar.js";
import { buildStatusBar } from "./statusbar.js";
import { buildCommandSurfaces } from "./commands.js";
import { buildPreferences } from "./prefs.js";
import { buildStates } from "./states.js";
import { buildNotify } from "./notify.js";
import { buildBatch, type BatchApi } from "./batch.js";

function applyTheme(app: App, override) {
  return app.select(
    (s) => s.layout.theme,
    (saved) => {
      const chosen = override === "light" || override === "dark" ? override : saved;
      if (chosen === "light" || chosen === "dark") document.documentElement.dataset.theme = chosen;
      else delete document.documentElement.dataset.theme;
    },
  );
}

/**
 * mountShell(root: HTMLElement, app: App, panels: Panel[], { solo, theme, mock, adapt, api }) -> cleanup
 * panels come from composeFeatures(); slots are left, right, bottom, centre, under-centre and debug
 * (debug panels become a bottom-dock tab). adapt supplies the adaptive workspace's panel
 * recommendations; without it every dock panel is shown unless the user hides it. api enables batch
 * runs, parameter sweeps and project downloads (see batch.ts).
 */
export function mountShell(
  root: HTMLElement,
  app: App,
  panels: Panel[],
  {
    solo = false,
    theme = null,
    mock = false,
    adapt = null as Adapt | null,
    api = null as BatchApi | null,
  } = {},
) {
  const cleanups = [];
  const themeOverride = theme === "light" || theme === "dark" ? theme : null;
  cleanups.push(app.select((s) => s.view.digits, ui.setFormatDigits));
  cleanups.push(applyTheme(app, themeOverride));

  if (solo) {
    const host = ui.h("div", { class: "shell-solo" });
    root.append(host);
    const stops = panels.map((panel) => {
      const el = ui.h("div", { class: `feature-panel panel-${panel.feature}`, id: panel.id });
      host.append(el);
      const dispose = panel.mount(el, app);
      return typeof dispose === "function" ? dispose : () => {};
    });
    if (!panels.length)
      host.append(
        ui.createEmptyState({
          icon: "unavailable",
          title: "Unknown feature",
          help: "Check the ?solo= value against the feature folders.",
        }).el,
      );
    const surfaces = buildCommandSurfaces(app);
    cleanups.push(
      ...registerHelp(app, surfaces),
      () => surfaces.destroy(),
      () => stops.forEach((fn) => fn()),
      () => host.remove(),
    );
    return () => cleanups.reverse().forEach((fn) => fn());
  }

  const host = ui.h("div", { class: "shell" });
  root.append(host);
  // Panels announce their renderer while they mount, so listen before building the frame.
  let renderer = null,
    status = null;
  const onRenderer = (e) => {
    renderer = e.detail;
    status?.setRenderer(renderer);
  };
  root.addEventListener("strut-renderer", onRenderer);
  cleanups.push(() => root.removeEventListener("strut-renderer", onRenderer));
  const stage = ui.h("div", { class: "shell-stage", "aria-hidden": "true" });
  host.append(stage);
  // The workspace surfaces need the frame and the frame calls back into them; bind late.
  let workspace: ReturnType<typeof buildWorkspace> | null = null;
  const frame = buildFrame(app, panels, stage, {
    adapt: adapt ?? undefined,
    onTabMenu: (id, e) => workspace?.tabMenu(id, e),
    onManage: (slot) => workspace?.open(slot),
    onReveal: (id) => workspace?.reveal(id),
  });
  workspace = buildWorkspace(app, frame);
  const surfaces = buildCommandSurfaces(app);
  const prefs = buildPreferences(app, { themeOverride });
  const bannerSlot = ui.h("div", { class: "shell-banner", hidden: true });

  const setTheme = (value) => app.setLayout({ theme: value });
  const shell = {
    openQuick: (q) => {
      if (!app.getState().metaError) surfaces.openQuick(q);
    },
    openPalette: (q) => surfaces.openPalette(q),
    workspaceButton: workspace.menuButton,
    batchChip: null as HTMLElement | null,
    focusPanel: (id) => frame.focusPanel(id),
    panelVisible: (id) => frame.panelVisible(id),
    banner(node) {
      bannerSlot.replaceChildren(node ?? "");
      bannerSlot.hidden = !node;
    },
    settingsItems() {
      const l = app.getState().layout;
      return [
        { id: "prefs", label: "Preferences…", icon: "settings", shortcut: "Mod+,", run: () => prefs.open() },
        { id: "units", label: "Unit labels…", icon: "ruler", run: () => prefs.open("units") },
        {
          id: "theme",
          label: "Theme",
          icon: "contrast",
          items: [
            {
              id: "auto",
              label: "System",
              checked: (l.theme ?? "auto") === "auto",
              run: () => setTheme("auto"),
            },
            { id: "light", label: "Light", checked: l.theme === "light", run: () => setTheme("light") },
            { id: "dark", label: "Dark", checked: l.theme === "dark", run: () => setTheme("dark") },
          ],
        },
        { type: "separator" },
        { id: "workspace", label: "Workspace", icon: "panel-left", items: workspace.menuItems() },
        {
          id: "panels",
          label: "Manage panels…",
          icon: "list",
          run: () => workspace.open(),
        },
        {
          id: "max",
          label: l.maximized ? "Restore docks" : "Maximise viewport",
          icon: l.maximized ? "restore" : "maximize",
          shortcut: "Mod+\\",
          run: () => app.runCommand("layout.maximize"),
        },
        { id: "reset", label: "Reset layout", icon: "rerun", run: () => app.runCommand("layout.reset") },
        { type: "separator" },
        {
          id: "palette",
          label: "Command palette",
          icon: "command",
          shortcut: "Mod+K",
          run: () => surfaces.openPalette(),
        },
        {
          id: "keys",
          label: "Keyboard shortcuts",
          icon: "keyboard",
          shortcut: "?",
          run: () => surfaces.openSheet(),
        },
      ];
    },
  };

  // Batches start runs straight through the API, so they need it; without it the chip is absent.
  const batch = api ? buildBatch(app, { api }) : null;
  shell.batchChip = batch?.el ?? null;
  const toolbar = buildToolbar(app, shell);
  status = buildStatusBar(app, { mock, openUnits: () => prefs.open("units") });
  status.setRenderer(renderer);
  stage.remove();
  host.append(toolbar.el, bannerSlot, frame.el, status.el);
  const states = buildStates(app, frame, shell);
  const notify = buildNotify(app, shell);

  // The first script opened from the welcome state shows its model: the left dock moves from the
  // catalog to the model tree. Later opens leave the user's tab alone.
  const browserPanel = panels.find((p) => p.feature === "browser"),
    scriptsPanel = panels.find((p) => p.feature === "scripts");
  let hadScript = !!app.getState().script;
  cleanups.push(
    app.select(
      (s) => !!s.script,
      (has, s) => {
        if (
          has &&
          !hadScript &&
          browserPanel &&
          scriptsPanel &&
          (s.layout.tabs.left ?? scriptsPanel.id) === scriptsPanel.id &&
          frame.docks.left?.dock.active() === scriptsPanel.id
        )
          app.setLayout({ tabs: { left: browserPanel.id } });
        hadScript = has;
      },
    ),
  );

  // Clear a stale Modes tab at startup and on model switches, before modal results
  // can reveal it. Keep explicit choices made on Welcome (including ?tab=modes).
  let previousPath: string | null | undefined;
  cleanups.push(
    app.select(
      (s) => s.script?.path ?? null,
      (path, s) => {
        const fromWelcome = previousPath === null;
        previousPath = path;
        if (fromWelcome) return;
        const { ws, placed } = frame.workspace(s);
        for (const [slot, panels] of Object.entries(placed)) {
          if (s.layout.tabs[slot] !== "modes" || !panels.some((p) => p.id === "modes")) continue;
          if (ws.active && ws.saved[ws.active]?.geometry.tabs?.[slot] === "modes") return;
          if (panels.some((p) => p.id === "inspector" && p.shown))
            app.setLayout({ tabs: { [slot]: "inspector" } });
        }
      },
    ),
  );

  // Shell commands. Features register first; an id a feature already owns is left to it.
  const running = (s) => isLive(s) || s.launching;
  const register = (cmd) => {
    if (app.getState().commands.has(cmd.id)) return () => {};
    return app.registerCommand(cmd);
  };
  const threads = () => {
    const s = app.getState(),
      t = s.meta?.threads;
    return t ? (s.layout.threads ?? t.default) : undefined;
  };
  let deciding = false;
  async function startRun(useSaved = false, capture = null, retried = false, steps: number | null = null) {
    const s = app.getState();
    if (!s.script || isLive(s) || deciding) return;
    const { path, name } = s.script;
    const bg = backgroundRun(s);
    if (bg) {
      // Only one run executes at a time. Say so instead of ignoring the request.
      ui.showToast({
        tone: "warning",
        title: `Run ${bg.number ?? ""} is still running`,
        message: "Cancel it or wait for it to finish before starting another run.",
        action: { label: "Show run", onClick: () => app.displayRun(bg.id) },
      });
      return;
    }
    // Model diagnostics remain visible in the browser. The solver decides whether it can run.
    if (!useSaved && app.getState().edit.dirtyFiles?.length) {
      deciding = true;
      try {
        if (!(await confirmRunEdits(app))) return;
      } finally {
        deciding = false;
      }
      if (app.getState().script?.path !== path) return;
    }
    deciding = true;
    let confirmEvict;
    try {
      // The server checks storage atomically on start. Only ask for confirmation
      // if that exact request would evict results.
      while (retried) {
        await app.loadRuns();
        if (app.getState().script?.path !== path) return;
        const history = app.getState().runHistory;
        const victim = history.retention?.wouldEvict;
        if (!victim) break;
        const label = (row) => (row.path?.split("/").pop() ?? "Run") + " · " + row.runId;
        const others = (history.data ?? []).filter(
          (row) => row.runId !== victim.runId && !row.pinned && !row.saved && row.status !== "running",
        );
        const select = ui.h(
          "select",
          { "aria-label": "Run to delete" },
          others.map((row) => ui.h("option", { value: row.runId }, label(row))),
        );
        const choice = await new Promise((resolve) => {
          let picked = "cancel";
          const action = (label, value, disabled = false) => ({
            label,
            disabled,
            onClick: (close) => {
              picked = value;
              close();
            },
          });
          const dialog = ui.createDialog({
            title: "Make room for this run",
            width: 620,
            body: ui.h(
              "div",
              null,
              ui.h("p", null, "Starting this run would remove " + label(victim) + " from stored results."),
              others.length > 0 && ui.h("label", null, "Delete another stored run ", select),
            ),
            actions: [
              action("Cancel", "cancel"),
              action("Save this run", "pin"),
              action("Delete selected run", "delete", !others.length),
              action("Continue and remove run", "continue"),
            ],
            onClose: () => {
              dialog.destroy();
              resolve(picked);
            },
          });
          dialog.open();
        });
        if (app.getState().script?.path !== path || choice === "cancel") return;
        if (choice === "continue") {
          confirmEvict = victim.runId;
          break;
        }
        if (choice === "pin") await app.pinRun(victim.runId, true);
        else await app.deleteRun(select.value);
      }
      if (app.getState().script?.path !== path) return;
      const id = await app.run({ threads: threads(), useSaved, capture, steps, confirmEvict });
      if (!id && app.getState().run.status === "failed") {
        const reason = app.getState().run.error;
        await app.loadRuns();
        const history = app.getState().runHistory;
        if (history.retention?.refusal && app.getState().script?.path === path)
          showStorageRefusal(reason ?? history.retention.refusal, history.data);
      }
      if (s.edit.dirty && !useSaved && !app.getState().edit.dirty)
        ui.showToast({ title: "Saved " + name + " before running" });
    } catch (error) {
      if (error.needsDecision === "cannot-save") {
        ui.showToast({
          tone: "warning",
          title: "Could not save " + name,
          action: { label: "Run the saved file", onClick: () => startRun(true, capture, false, steps) },
        });
      } else if (error.needsDecision === "would-evict") {
        // The stored runs changed after the user decided; ask again with the run now at risk.
        if (!retried) queueMicrotask(() => startRun(useSaved, capture, true, steps));
        else
          ui.showToast({
            tone: "warning",
            title: "Stored results are full",
            message:
              "Starting this run would remove a stored run. Open History to save or delete a run, then try again.",
          });
      } else ui.showToast({ tone: "failed", title: "Could not run " + name, message: error.message });
    } finally {
      deciding = false;
    }
  }
  function showStorageRefusal(reason, rows) {
    const saved = (rows ?? [])
      .filter((row) => row.saved ?? row.pinned)
      .map((row) => row.path?.split("/").pop() + " · " + row.runId);
    const dialog = ui.createDialog({
      title: "Stored results leave too little room",
      width: 560,
      body: ui.h(
        "div",
        null,
        ui.h("p", null, reason),
        saved.length > 0 &&
          ui.h(
            "details",
            null,
            ui.h("summary", null, "Saved runs (" + saved.length + ")"),
            ui.h(
              "ul",
              null,
              saved.map((label) => ui.h("li", null, label)),
            ),
          ),
        ui.h("p", null, "Unsave or delete runs in History, or reduce the capture."),
      ),
      actions: [
        { label: "Close", onClick: (close) => close() },
        {
          label: "Open History",
          onClick: (close) => {
            close();
            app.runCommand("console.history");
          },
        },
        {
          label: "Change capture",
          onClick: (close) => {
            close();
            sheet.open();
          },
        },
      ],
      onClose: () => dialog.destroy(),
    });
    dialog.open();
  }
  let rerunning = false;
  async function rerun() {
    if (rerunning) return;
    rerunning = true;
    try {
      const path = app.getState().script.path;
      if (runActive(app.getState())) {
        await app.cancel();
        await new Promise<void>((resolve) => {
          let stop = () => {};
          stop = app.select(
            (s) => runActive(s) && !s.activeRun?.error,
            (live) => {
              if (!live) {
                queueMicrotask(() => stop());
                resolve();
              }
            },
          );
        });
      }
      if (app.getState().script?.path === path) await startRun(false, null);
    } finally {
      rerunning = false;
    }
  }
  const sheet = buildCaptureSheet(app, (capture, steps) => startRun(false, capture, false, steps), threads);
  cleanups.push(() => sheet.destroy());
  const dockCommands = [
    ["left", "Toggle left dock", "Mod+B"],
    ["right", "Toggle right dock", "Mod+Alt+B"],
    ["bottom", "Toggle bottom dock", "Mod+`"],
  ]
    .filter(([slot]) => frame.hasDock(slot))
    .map(([slot, title, shortcut]) => ({
      id: `layout.toggle-${slot}`,
      title,
      group: "Layout",
      shortcut,
      icon: `panel-${slot}`,
      run: () => frame.toggleDock(slot),
    }));
  const focusCommands = panels
    .filter((p) => p.slot !== "centre" && p.slot !== "under-centre")
    .map((p) => ({
      id: `focus.${p.id}`,
      title: `Show ${p.title}`,
      group: "Go to",
      keywords: p.feature,
      run: () => frame.focusPanel(p.id),
    }));
  const commands = [
    {
      id: "app.run",
      title: "Run script",
      group: "Run",
      shortcut: "Mod+Enter",
      icon: "play",
      enabled: (s) => !!s.script && !running(s),
      run: () => startRun(false, runOptions(app.getState().layout.runPreset)),
    },
    ...runPresets.map((preset) => ({
      id: "app.default." + preset,
      title: "Default recording: " + (preset === "last" ? "last settings" : preset),
      group: "Run",
      run: () => {
        app.setLayout({ runPreset: preset });
        if (app.getState().script) void app.warmPlan();
      },
    })),
    {
      id: "app.configureRun",
      title: "Configure run…",
      group: "Run",
      enabled: (s) => !!s.script && !running(s),
      run: () => sheet.open(),
    },
    {
      id: "app.capture",
      title: "Configure capture for next run",
      group: "Run",
      enabled: (s) => !!s.script && !running(s),
      run: () => sheet.open(),
    },
    ...(
      [
        ["global", "global element forces", ["elementForce"]],
        ["member", "local member forces", ["memberForce"]],
        ["section", "section response", ["sectionDeformation", "sectionForce"]],
        ["spring", "spring response", ["springDeformation", "springForce"]],
        ["axial", "truss response", ["axialDeformation", "axialForce"]],
        ["fiber", "fibre response", ["fiberStressStrain"]],
        ["reaction", "support reactions", ["supportReaction"]],
      ] satisfies [string, string, string[]][]
    ).map(([group, title, quantities]) => ({
      id: "app.capture-" + group,
      title: "Configure recording for " + title + "…",
      group: "Run",
      enabled: (s) => !!s.script && !running(s),
      run: () => {
        const s = app.getState();
        const options = s.capture.options ?? s.capture.plan.data?.capture ?? { preset: "standard" };
        const overrides = { ...options.quantities };
        for (const id of quantities) {
          const option = overrides[id] || s.capture.plan.data?.quantities.find((q) => q.id === id)?.option;
          overrides[id] = { envelope: true, interval: 1, ...option, history: true };
          if (
            s.selection.elements.size &&
            (group === "fiber" ||
              (group === "member" && (option?.elements?.length || option?.groups?.length)))
          )
            overrides[id] = {
              ...overrides[id],
              groups: [],
              elements: Array.from(s.selection.elements, (tag) => [tag, tag]),
            };
        }
        sheet.open({ quantities }, { ...options, quantities: overrides });
      },
    })),
    {
      id: "app.run-saved",
      title: "Run the saved file",
      group: "Run",
      enabled: (s) => !!s.script && !running(s),
      run: () => startRun(true),
    },
    {
      id: "app.cancel",
      title: "Cancel run",
      group: "Run",
      shortcut: "Mod+.",
      icon: "stop",
      enabled: (s) => runActive(s) && !s.activeRun?.cancelling,
      run: () => app.cancel(),
    },
    {
      id: "app.rerun",
      title: "Run with last settings",
      group: "Run",
      shortcut: "Mod+Shift+Enter",
      icon: "rerun",
      enabled: (s) => !!s.script,
      run: rerun,
    },
    {
      id: "app.open",
      title: "Open script…",
      group: "File",
      enabled: (s) => !s.metaError,
      shortcut: "Mod+O",
      icon: "folder-open",
      run: () => surfaces.openQuick(),
    },
    {
      id: "app.reopen",
      title: "Reopen script from disk",
      group: "File",
      icon: "rerun",
      keywords: "reload inspect",
      enabled: (s) => !!s.script && !running(s),
      run: () => app.openScript(app.getState().script.path),
    },
    {
      id: "app.palette",
      title: "Command palette",
      group: "Help",
      shortcut: "Mod+K",
      icon: "command",
      run: () => surfaces.openPalette(),
    },
    ...dockCommands,
    ...["bottom", "left", "right"]
      .filter((slot) => frame.hasDock(slot))
      .map((slot) => ({
        id: "layout.maximize-" + slot,
        title: "Maximise or restore " + slot + " dock",
        group: "Layout",
        run: () => frame.maximizeDock(slot),
      })),
    {
      id: "layout.maximize",
      title: "Maximise viewport (hide or restore docks)",
      group: "Layout",
      shortcut: "Mod+\\",
      icon: "maximize",
      run: () => app.setLayout({ maximized: !app.getState().layout.maximized }),
    },
    {
      id: "layout.reset",
      title: "Reset layout",
      group: "Layout",
      icon: "rerun",
      keywords: "workspace docks sizes panels",
      run: () => {
        workspace.resetPanels();
        app.setLayout({
          sizes: { ...LAYOUT_DEFAULTS.sizes },
          maximizedDock: null,
          collapsed: { left: null, right: null, bottom: null },
          maximized: false,
          tabs: { left: frame.docks.left?.tabs[0]?.id, ...LAYOUT_DEFAULTS.tabs },
        });
      },
    },
    ...workspace.commands(),
    ...focusCommands,
    {
      id: "view.theme-auto",
      title: "Theme: system",
      group: "Preferences",
      icon: "contrast",
      run: () => setTheme("auto"),
    },
    {
      id: "view.theme-light",
      title: "Theme: light",
      group: "Preferences",
      icon: "sun",
      run: () => setTheme("light"),
    },
    {
      id: "view.theme-dark",
      title: "Theme: dark",
      group: "Preferences",
      icon: "moon",
      run: () => setTheme("dark"),
    },
    {
      id: "app.preferences",
      title: "Preferences…",
      group: "Preferences",
      shortcut: "Mod+,",
      icon: "settings",
      run: () => prefs.open(),
    },
    {
      id: "app.units",
      title: "Unit labels…",
      group: "Preferences",
      icon: "ruler",
      keywords: "units length force time mass",
      run: () => prefs.open("units"),
    },
    {
      id: "selection.clear",
      title: "Clear selection",
      group: "Selection",
      shortcut: "Escape",
      icon: "x",
      enabled: (s) => s.selection.nodes.size + s.selection.elements.size > 0,
      run: () => app.clearSelection(),
    },
  ];
  cleanups.push(...commands.map(register), ...registerHelp(app, surfaces));

  cleanups.push(
    () => notify.destroy(),
    () => states.destroy(),
    () => status.destroy(),
    () => toolbar.destroy(),
    () => batch?.destroy(),
    () => prefs.destroy(),
    () => surfaces.destroy(),
    () => workspace.destroy(),
    () => frame.destroy(),
    () => host.remove(),
  );
  return () => cleanups.reverse().forEach((fn) => fn());
}

function registerHelp(app: App, surfaces) {
  const has = (id) => app.getState().commands.has(id);
  return [
    !has("help.shortcuts") &&
      app.registerCommand({
        id: "help.shortcuts",
        title: "Keyboard shortcuts",
        group: "Help",
        shortcut: "?",
        icon: "keyboard",
        run: () => surfaces.openSheet(),
      }),
    !has("app.palette") &&
      app.registerCommand({
        id: "app.palette",
        title: "Command palette",
        group: "Help",
        shortcut: "Mod+K",
        icon: "command",
        run: () => surfaces.openPalette(),
      }),
  ].filter(Boolean);
}
