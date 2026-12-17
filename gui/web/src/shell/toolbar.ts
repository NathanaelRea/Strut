import type { App } from "../panels.js";
import { dirty } from "./edits.js";
import * as ui from "../ui/index.js";
import { isLive, backgroundRun } from "../state/app.js";
import { watch, clock, splitPath } from "./util.js";
import { RUN_CLOCK_MS } from "../tuning.js";

// Top toolbar: product mark, open script, run controls, run status, command search, settings.
const RUN_PRESETS = [
  { id: "quick", label: "Quick", chip: "Quick", tip: "Run with the Quick preset" },
  { id: "standard", label: "Standard", chip: "Standard", tip: "Run with the Standard preset" },
  { id: "full", label: "Full", chip: "Full", tip: "Run with the Full preset" },
  {
    id: "last",
    label: "Script's last settings",
    chip: "Last",
    tip: "Use the last recording settings for this script, or the recommended preset on the first run",
  },
];
const LAST_PRESET = RUN_PRESETS[3];
const STATUS_TEXT = {
  running: "Running",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled · partial",
};

/**
 * Split Run button: the main half runs with the saved default (app.run); the caret opens a
 * menu that picks the default (app.default.<preset>) or opens Configure run… (app.configureRun).
 * buildRunSplit(app) -> { el, setState({ live, hidden, disabled }), destroy }
 */
function buildRunSplit(app: App) {
  const readRunDefault = () =>
    RUN_PRESETS.find((p) => p.id === app.getState().layout.runPreset) ?? LAST_PRESET;
  let preset = readRunDefault();
  let live = false,
    disabled = false;
  const lead = ui.h("span", { class: "run-split-lead" });
  const chip = ui.h("span", { class: "run-split-preset" });
  const main = ui.h(
    "button",
    {
      type: "button",
      class: "ui-btn ui-btn--primary run-split-main",
      "aria-keyshortcuts": ui.formatShortcut("Mod+Enter"),
      onClick: () => {
        if (!live && !disabled) void app.runCommand("app.run");
      },
    },
    lead,
    // Both words share one grid cell, so the button keeps its width when Run becomes Running.
    ui.h(
      "span",
      { class: "run-split-label" },
      ui.h("span", { class: "run-split-idle" }, "Run"),
      ui.h("span", { class: "run-split-busy" }, "Running"),
    ),
    chip,
  );
  const caret = ui.h(
    "button",
    {
      type: "button",
      class: "ui-btn ui-btn--primary run-split-caret",
      "aria-label": "Run options",
      "aria-haspopup": "menu",
      "aria-expanded": "false",
      onClick: () => toggle(),
      onKeydown: (e: KeyboardEvent) => {
        if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
        e.preventDefault();
        toggle(true);
      },
    },
    ui.icon("chevron-down"),
  );
  ui.setTip(caret, "Run options: default preset, Configure run…");
  const el = ui.h("div", { class: "run-split", role: "group", "aria-label": "Run" }, main, caret);
  const menu = ui.createMenu({
    label: "Run options",
    minWidth: 220,
    anchorEl: caret,
    onSelect: (item) => {
      if (item.id === "configure") return void app.runCommand("app.configureRun");
      void Promise.resolve(app.runCommand("app.default." + String(item.id))).finally(sync);
    },
    onClose: () => caret.setAttribute("aria-expanded", "false"),
  });

  function items() {
    return [
      { type: "heading", label: "Run uses" },
      ...RUN_PRESETS.map((p) => ({ id: p.id, label: p.label, checked: p.id === preset.id })),
      { type: "separator" },
      { id: "configure", label: "Configure run…" },
    ];
  }

  function toggle(force = false) {
    if (menu.isOpen() && !force) return menu.close();
    sync();
    menu.update({ items: items() });
    caret.setAttribute("aria-expanded", "true");
    menu.open(caret, "bottom-start");
    // The presets are one exclusive choice: expose them as radios, not independent checkboxes.
    for (const row of menu.el.querySelectorAll("[role=menuitemcheckbox]"))
      row.setAttribute("role", "menuitemradio");
  }

  function render() {
    el.classList.toggle("is-live", live);
    main.classList.toggle("is-busy", live);
    main.setAttribute("aria-label", live ? "Running" : "Run");
    main.setAttribute("aria-busy", live ? "true" : "false");
    main.setAttribute("aria-disabled", live || disabled ? "true" : "false");
    caret.disabled = disabled;
    if (lead.dataset.live !== String(live)) {
      lead.dataset.live = String(live);
      lead.replaceChildren(live ? ui.createSpinner({ size: 12, label: "Running" }).el : ui.icon("play"));
    }
    const s = app.getState();
    const previous = s.capture.last.get(s.script?.path)?.data;
    const first = preset === LAST_PRESET && !previous?.capture;
    chip.textContent = first ? "Auto" : preset.chip;
    main.setAttribute("aria-description", preset.tip);
    chip.dataset.preset = preset.id;
    const active = s.run.capturePlan?.capture.preset;
    ui.setTip(main, live ? (active ? "Running · " + active : "Running") : preset.tip, "Mod+Enter");
  }

  function sync() {
    const next = readRunDefault();
    if (next === preset) return;
    preset = next;
    render();
    if (menu.isOpen()) toggle(true);
  }

  render();

  return {
    el,
    setState(next: { live: boolean; hidden: boolean; disabled: boolean }) {
      live = next.live;
      disabled = next.disabled;
      el.hidden = next.hidden;
      preset = readRunDefault();
      render();
    },
    destroy() {
      menu.destroy();
    },
  };
}

/**
 * buildToolbar(app, shell) -> { el, destroy } where shell has openQuick, openPalette, settingsItems,
 * runSelected and, when batches are available, batchChip (the batch queue's progress chip).
 */
export function buildToolbar(app: App, shell) {
  const cleanups = [];
  const brand = ui.h(
    "div",
    { class: "shell-brand" },
    ui.h("span", { class: "shell-brand-mark", "aria-hidden": "true" }, "S"),
    "Strut",
  );
  const nav = (direction: "back" | "forward", label: string, shortcut: string) => {
    const button = ui.createIconButton({
      icon: direction === "back" ? "chevron-left" : "chevron-right",
      label,
      shortcut,
      onClick: () => app.navigateSelection(direction),
    });
    cleanups.push(
      app.registerCommand({
        id: "selection." + direction,
        title: label,
        group: "Go to",
        shortcut,
        enabled: (s) => s.navigation[direction].length > 0,
        run: () => app.navigateSelection(direction),
      }),
    );
    cleanups.push(
      app.select(
        (s) => s.navigation[direction].length > 0,
        (enabled) => button.update({ disabled: !enabled }),
      ),
    );
    return button.el;
  };
  const navigation = ui.h(
    "span",
    { class: "shell-selection-nav", role: "group", "aria-label": "Selection history" },
    nav("back", "Previous selection", "Backspace"),
    nav("forward", "Next selection", "Shift+Backspace"),
  );
  const crumbFolder = ui.h("span", { class: "shell-crumb-folder" });
  const crumbName = ui.h("b", { class: "shell-crumb-name" });
  const crumbSep = ui.h("span", { class: "shell-crumb-sep" }, "/");
  const crumb = ui.h(
    "button",
    { type: "button", class: "shell-crumb", onClick: () => shell.openQuick() },
    ui.icon("file-code"),
    crumbFolder,
    crumbSep,
    crumbName,
  );
  const openBtn = ui.createIconButton({
    icon: "folder-open",
    label: "Open script",
    shortcut: "Mod+O",
    onClick: () => shell.openQuick(),
  });

  const run = buildRunSplit(app);
  cleanups.push(run.destroy);
  const cancelBtn = ui.createButton({
    label: "Cancel",
    icon: "stop",
    variant: "danger",
    shortcut: "Mod+.",
    title: "Cancel the run; frames so far are kept",
    onClick: () => app.runCommand("app.cancel"),
  });
  cancelBtn.el.classList.add("run-cancel");
  const statusTag = ui.h("span", { class: "shell-runstate", role: "status" });
  const elapsed = ui.h("span", { class: "shell-elapsed" });
  const partial = ui.h("span", { class: "shell-partial", hidden: true, role: "status" });
  let partialRun,
    lastSequence = -1;
  const stopped = new Map();
  cleanups.push(
    app.select(
      (s) => s.run.lines,
      (lines, s) => {
        if (s.run.id !== partialRun) {
          partialRun = s.run.id;
          lastSequence = -1;
          stopped.clear();
        }
        for (let i = lines.length - 1; i >= 0 && lines[i].seq > lastSequence; i--) {
          const e = lines[i];
          if (e.kind === "capture-stopped") {
            const label = app.fieldLabel(e.field) + (e.historyOnly ? " history" : "");
            stopped.set(label, e.reason);
            ui.showToast({
              timeout: 3000,
              tone: "warning",
              title: "Partial capture · " + label,
              message: e.reason,
            });
          }
        }
        lastSequence = lines.at(-1)?.seq ?? -1;
        partial.hidden = !stopped.size;
        partial.textContent = stopped.size ? "Partial · " + [...stopped.keys()].join(", ") : "";
        partial.title = [...stopped.values()].join("\n");
      },
    ),
  );
  // One fixed slot for status, clock and Cancel so nothing after it moves while a run is live.
  const runState = ui.h("div", { class: "shell-runinfo run-status" }, statusTag, elapsed, cancelBtn.el);

  const search = ui.h(
    "button",
    { type: "button", class: "shell-cmdbtn", onClick: () => shell.openPalette() },
    ui.icon("search"),
    ui.h("span", null, "Search commands"),
    ui.createKbd({ keys: "Mod+K" }).el,
  );
  const settingsBtn = ui.createIconButton({
    icon: "settings",
    label: "Settings",
    onClick: () => {
      menu.update({ items: shell.settingsItems() });
      menu.open(settingsBtn.el, "bottom-end");
    },
  });
  const menu = ui.createMenu({
    label: "Settings",
    minWidth: 240,
    anchorEl: settingsBtn.el,
    onSelect: (item) => {
      if ("run" in item && typeof item.run === "function") item.run();
    },
  });

  const bar = ui.createToolbar({
    size: "lg",
    label: "Main",
    items: [
      brand,
      { type: "separator" },
      // Last to overflow: Backspace and Shift+Backspace still step through selections.
      { node: navigation, priority: 3 },
      crumb,
      { node: openBtn, priority: 2 },
      { type: "separator" },
      run.el,
      runState,
      partial,
      ...(shell.batchChip ? [{ node: shell.batchChip, priority: 1 }] : []),
      { type: "spacer" },
      ...(shell.workspaceButton ? [{ node: shell.workspaceButton, priority: 1 }] : []),
      { node: search, priority: 0 },
      settingsBtn,
    ],
  });
  bar.el.classList.add("shell-toolbar");

  cleanups.push(
    watch(
      app,
      (s) => [s.script, dirty(s.edit), s.run.script, s.run.number],
      (s) => {
        const { folder, name } = splitPath(s.run.script ?? s.script);
        const other = s.run.script && s.run.script.path !== s.script?.path;
        crumbFolder.textContent = other && s.run.number != null ? `Run ${s.run.number}` : folder;
        crumbSep.hidden = !crumbFolder.textContent;
        crumbName.textContent = s.script
          ? name + (other ? " · Open: " + s.script.name : "") + (dirty(s.edit) ? " •" : "")
          : "No script open";
        navigation.hidden = !s.script;
        openBtn.el.hidden = !s.script;
        crumb.disabled = !s.script || !!s.metaError;
        crumb.classList.toggle("is-empty", !s.script);
        ui.setTip(
          crumb,
          s.script
            ? `${s.run.script ? "Results: " + s.run.script.path + "\nOpen: " : ""}${s.script.path}${s.edit.dirty ? " (unsaved edits)" : ""}`
            : "Open a script",
          "Mod+O",
        );
      },
    ),
  );

  cleanups.push(
    app.select(
      (s) => !!s.metaError,
      (offline) => {
        openBtn.update({ disabled: offline });
        crumb.disabled = offline || !app.getState().script;
      },
    ),
  );

  let timer = 0;
  const tick = () => {
    const bg = backgroundRun(app.getState());
    elapsed.textContent = clock(bg ? Date.now() - bg.startedAt : app.elapsed());
  };
  let lastTag = "";
  cleanups.push(
    watch(
      app,
      (s) => [
        s.run.status,
        s.run.exitCode,
        s.run.outcome,
        s.script,
        s.model.status,
        s.layout.runPreset,
        !!s.capture.last.get(s.script?.path)?.data?.capture,
        s.launching,
        s.activeRun,
      ],
      (s) => {
        const status = s.run.status,
          bg = backgroundRun(s),
          // An older run on display does not end the one still executing: keep its controls here.
          live = isLive(s) || !!bg,
          cancelling = !!s.activeRun?.cancelling;
        run.setState({
          live: live || s.launching,
          hidden: !s.script || !!bg,
          disabled: !s.script || live || s.launching,
        });
        cancelBtn.el.hidden = !live;
        cancelBtn.update({
          label: cancelling ? "Cancelling…" : "Cancel",
          disabled: cancelling || !s.activeRun,
          title: s.activeRun?.error
            ? "Could not cancel: " + s.activeRun.error
            : bg
              ? `Cancel run ${bg.number ?? ""} in the background; frames so far are kept`
              : "Cancel the run; frames so far are kept",
        });
        cancelBtn.el.classList.add("run-cancel");
        let tag = null;
        // While live the busy Run button already says "Running"; only the clock shows here.
        if (bg)
          tag = {
            status: "background",
            text: `Show live run ${bg.number ?? ""}`,
          };
        else if (s.launching && !live) tag = { status: "pending", text: "Starting…" };
        else if (live) tag = null;
        else if (status === "failed")
          tag = {
            status: "failed",
            text: s.run.exitCode != null ? `Failed (exit ${s.run.exitCode})` : "Failed",
          };
        else if (s.run.outcome === "completed-with-failures")
          tag = { status: "warning", text: "Completed with failed calls" };
        else if (STATUS_TEXT[status]) tag = { status, text: STATUS_TEXT[status] };
        else if (s.model.status === "loading") tag = { status: "pending", text: "Building model" };
        const key = JSON.stringify(tag);
        if (key !== lastTag) {
          lastTag = key;
          statusTag.replaceChildren(
            tag?.status === "warning"
              ? ui.createButton({
                  label: tag.text,
                  icon: "warning",
                  onClick: () => app.runCommand("console.calls"),
                }).el
              : tag?.status === "background"
                ? ui.createButton({
                    variant: "quiet",
                    label: tag.text,
                    icon: "eye",
                    title: "Show the run in progress",
                    onClick: () => {
                      const id = app.getState().activeRun?.id;
                      if (id) app.displayRun(id);
                    },
                  }).el
                : tag
                  ? ui.createTag(tag).el
                  : "",
          );
        }
        runState.hidden = !s.script;
        // is-live hides the status text; a background run keeps its label visible.
        runState.classList.toggle("is-live", live && !bg);
        if (live && !timer) timer = window.setInterval(tick, RUN_CLOCK_MS);
        if (!live && timer) {
          clearInterval(timer);
          timer = 0;
        }
        if (status === "idle") elapsed.textContent = "";
        else tick();
      },
    ),
  );
  cleanups.push(() => clearInterval(timer));

  return {
    el: bar.el,
    destroy() {
      cleanups.forEach((fn) => fn());
      menu.destroy();
      bar.destroy();
    },
  };
}
