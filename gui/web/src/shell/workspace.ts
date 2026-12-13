import type { App } from "../panels.js";
import * as ui from "../ui/index.js";
import {
  DOCK_SLOTS,
  PRESETS,
  applyNamed,
  deleteNamed,
  isPreset,
  movePanel,
  readWorkspace,
  reorderPanel,
  resetArrangement,
  saveNamed,
  setModelScope,
  setPinned,
  setPreset,
  setShown,
  storeArrangement,
  type Arrangement,
  type DockSlot,
  type WorkspaceState,
} from "../state/workspace.js";
import type { buildFrame } from "./frame.js";

// Workspace surfaces: the toolbar's workspace menu, the panel manager dialog, dock tab context
// menus and the Layout commands. All edits go through app.setLayout({ workspace }), so they
// persist with the rest of the layout. The frame lays the panels out from the same state.
type Frame = ReturnType<typeof buildFrame>;

const DOCK_NAMES: Record<DockSlot, string> = {
  left: "Left dock",
  right: "Right dock",
  bottom: "Bottom dock",
};
const presetLabel = (id: string) => PRESETS.find((p) => p.id === id)?.label ?? id;
const fileName = (path: string) => path.slice(path.lastIndexOf("/") + 1);

/** buildWorkspace(app, frame) -> { menuButton, open(slot?), tabMenu(id, e), reveal(id), menuItems(), commands(), destroy } */
export function buildWorkspace(app: App, frame: Frame) {
  const cleanups: (() => void)[] = [];
  const panels = () => frame.dockPanels();
  const title = (id: string) => panels().find((p) => p.id === id)?.title ?? id;

  function write(ws: WorkspaceState) {
    app.setLayout({ workspace: ws });
  }
  /** Edit the arrangement in effect (the model's own or the shared one). */
  function edit(fn: (arr: Arrangement) => Arrangement) {
    const { ws, path, arrangement } = frame.workspace();
    write(storeArrangement(ws, path, fn(arrangement)));
  }
  const show = (id: string, shown: boolean) => edit((a) => setShown(a, id, shown));
  const pin = (id: string, pinned: boolean) =>
    edit((a) => (pinned ? setPinned(setShown(a, id, true), id, true) : setPinned(a, id, false)));
  const move = (id: string, slot: DockSlot, index?: number) => {
    edit((a) => movePanel(a, panels(), id, slot, index));
    app.setLayout({ tabs: { [slot]: id }, collapsed: { [slot]: false } });
  };
  const reorder = (id: string, delta: number) => edit((a) => reorderPanel(a, panels(), id, delta));
  const choosePreset = (preset: string) => {
    if (isPreset(preset)) edit((a) => setPreset(a, preset));
  };
  const shownNow = (id: string) =>
    DOCK_SLOTS.some((s) => frame.workspace().placed[s].some((x) => x.id === id && x.shown));
  function reveal(id: string) {
    show(id, true);
  }
  function maximizePanel(id: string) {
    const slot = frame.slotOf(id);
    if (!slot || slot === "centre") return;
    app.setLayout({ tabs: { [slot]: id } });
    if (app.getState().layout.maximizedDock !== slot) frame.maximizeDock(slot);
  }
  function setScope(own: boolean) {
    const { ws, path } = frame.workspace();
    if (path) write(setModelScope(ws, path, own));
  }
  function resetPanels() {
    const { ws, path } = frame.workspace();
    write(resetArrangement(ws, path));
  }
  function geometry() {
    const l = app.getState().layout;
    return { sizes: { ...l.sizes }, collapsed: { ...l.collapsed }, tabs: { ...l.tabs } };
  }
  function saveAs(name: string) {
    const { ws, arrangement } = frame.workspace();
    const key = name.trim();
    if (!key) return false;
    write(saveNamed(ws, key, arrangement, geometry()));
    ui.showToast({ title: `Saved workspace “${key}”` });
    return true;
  }
  function apply(name: string) {
    const { ws, path } = frame.workspace();
    const named = ws.saved[name];
    if (!named) return;
    const g = named.geometry;
    app.setLayout({
      workspace: applyNamed(ws, name, path),
      ...(g.sizes && { sizes: g.sizes }),
      ...(g.collapsed && { collapsed: g.collapsed }),
      ...(g.tabs && { tabs: g.tabs }),
      maximized: false,
      maximizedDock: null,
    });
  }
  function remove(name: string) {
    write(deleteNamed(frame.workspace().ws, name));
  }

  // ---- Dock tab context menu.
  function tabMenu(id: string, event: MouseEvent) {
    const { arrangement, placed } = frame.workspace();
    const slot = DOCK_SLOTS.find((s) => placed[s].some((x) => x.id === id));
    if (!slot) return;
    const shown = placed[slot].filter((x) => x.shown);
    const index = shown.findIndex((x) => x.id === id);
    const shiftVisible = (delta: number) => {
      const target = shown[index + delta];
      if (target)
        reorder(
          id,
          placed[slot].findIndex((x) => x.id === target.id) - placed[slot].findIndex((x) => x.id === id),
        );
    };
    const pinned = arrangement.pinned.includes(id);
    const name = title(id);
    const items = [
      { id: "hide", label: `Hide ${name}`, icon: "eye-off", run: () => show(id, false) },
      {
        id: "pin",
        label: pinned ? "Unpin" : "Pin in every preset",
        icon: pinned ? "unlock" : "pin",
        checked: pinned,
        run: () => pin(id, !pinned),
      },
      { type: "separator" },
      {
        id: "earlier",
        label: "Move earlier",
        icon: "chevron-left",
        disabled: index <= 0,
        run: () => shiftVisible(-1),
      },
      {
        id: "later",
        label: "Move later",
        icon: "chevron-right",
        disabled: index < 0 || index >= shown.length - 1,
        run: () => shiftVisible(1),
      },
      {
        id: "move",
        label: "Move to",
        icon: "move",
        items: DOCK_SLOTS.filter((s) => s !== slot).map((s) => ({
          id: "move-" + s,
          label: DOCK_NAMES[s],
          icon: "panel-" + s,
          run: () => move(id, s),
        })),
      },
      {
        id: "max",
        label: app.getState().layout.maximizedDock === slot ? "Restore dock" : "Maximise",
        icon: "maximize",
        run: () => maximizePanel(id),
      },
      { type: "separator" },
      { id: "manage", label: "Manage panels…", icon: "list", run: () => open(slot) },
    ];
    ui.showContextMenu(event, items, (item) => (item as { run?: () => void }).run?.());
  }

  // ---- Panel manager dialog.
  const body = ui.h("div", { class: "shell-panels" });
  const noMatch = ui.h("p", { class: "shell-pref-help", hidden: true }, "No matching panels.");
  function filterPanels(value: string) {
    const query = value.trim().toLowerCase();
    let count = 0;
    for (const dock of body.querySelectorAll<HTMLElement>(".shell-panels-dock")) {
      let matches = 0;
      for (const row of dock.querySelectorAll<HTMLElement>(".shell-panels-row")) {
        row.hidden = !title(row.dataset.panel).toLowerCase().includes(query);
        if (!row.hidden) matches++;
      }
      dock.hidden = !!query && !matches;
      count += matches;
    }
    noMatch.hidden = !query || !!count;
  }
  const search = ui.createSearchField({ placeholder: "Search panels", onInput: filterPanels });
  const dialog = ui.createDialog({
    title: "Panels and workspaces",
    width: 640,
    body,
    actions: [
      { label: "Reset panels", onClick: () => resetPanels() },
      { label: "Done", variant: "primary", autofocus: true },
    ],
  });
  let focusSlot: DockSlot | null = null;
  let focusSave = false;
  let draftName = "";

  function presetRow() {
    const { arrangement, suggested } = frame.workspace();
    const select = ui.createSelect({
      label: "Workspace preset",
      width: 180,
      value: arrangement.preset,
      options: PRESETS.map((p) => ({
        value: p.id,
        label: p.label,
        detail: p.id === "automatic" && suggested ? presetLabel(suggested) : undefined,
      })),
      onChange: (v) => choosePreset(v),
    });
    const help = PRESETS.find((p) => p.id === arrangement.preset)?.help ?? "";
    return ui.h(
      "div",
      { class: "shell-panels-preset" },
      ui.h("label", { class: "shell-pref-label" }, "Preset"),
      select.el,
      ui.h(
        "span",
        { class: "shell-panels-note" },
        arrangement.preset === "automatic" && suggested ? `${help} · now ${presetLabel(suggested)}` : help,
      ),
    );
  }

  function scopeRow() {
    const { path, scope } = frame.workspace();
    if (!path) return null;
    const box = ui.createCheckbox({
      label: `Keep this arrangement for ${fileName(path)} only`,
      checked: scope === "model",
      onChange: (own) => setScope(own),
    });
    return ui.h("div", { class: "shell-panels-scope" }, box.el);
  }

  function panelRow(id: string, shown: boolean, slot: DockSlot, index: number, count: number) {
    const { arrangement, recommended } = frame.workspace();
    const name = title(id);
    const pinned = arrangement.pinned.includes(id);
    const choice = arrangement.choices[arrangement.preset]?.[id];
    const note = pinned
      ? "Pinned"
      : choice != null
        ? shown
          ? "Shown by you"
          : "Hidden by you"
        : recommended && !recommended.has(id)
          ? "Not recommended for this preset"
          : "Recommended";
    const box = ui.createCheckbox({ label: name, checked: shown, onChange: (on) => show(id, on) });
    const dock = ui.createSelect({
      label: `Dock for ${name}`,
      width: 120,
      size: "sm",
      value: slot,
      options: DOCK_SLOTS.map((s) => ({ value: s, label: DOCK_NAMES[s], icon: "panel-" + s })),
      onChange: (s) => move(id, s as DockSlot),
    });
    const btn = (icon: string, label: string, onClick: () => void, disabled = false, pressed?: boolean) =>
      ui.createIconButton({ icon, label, size: "sm", disabled, pressed, onClick }).el;
    return ui.h(
      "div",
      { class: ui.cx("shell-panels-row", { "is-hidden": !shown }), dataset: { panel: id } },
      ui.h("div", { class: "shell-panels-name" }, box.el, ui.h("span", { class: "shell-panels-note" }, note)),
      btn(
        pinned ? "unlock" : "pin",
        pinned ? `Unpin ${name}` : `Pin ${name}`,
        () => pin(id, !pinned),
        false,
        pinned,
      ),
      btn("chevron-up", `Move ${name} earlier`, () => reorder(id, -1), index <= 0),
      btn("chevron-down", `Move ${name} later`, () => reorder(id, 1), index >= count - 1),
      dock.el,
      btn("maximize", `Maximise ${name}`, () => maximizePanel(id), !shown),
    );
  }

  function savedSection() {
    const { ws } = frame.workspace();
    const name = ui.createTextField({
      placeholder: "Workspace name",
      label: "Workspace name",
      value: draftName,
      width: 220,
      onInput: (v) => {
        draftName = v;
      },
      onKeyDown: (e: KeyboardEvent) => {
        if (e.key === "Enter") {
          e.preventDefault();
          save();
        }
      },
    });
    const save = () => {
      if (saveAs(name.value())) draftName = "";
    };
    const rows = Object.values(ws.saved).map((w) =>
      ui.h(
        "div",
        { class: ui.cx("shell-panels-saved", { "is-active": ws.active === w.name }) },
        ui.h("span", { class: "shell-panels-saved-name" }, w.name),
        ui.h("span", { class: "shell-panels-note" }, presetLabel(w.preset)),
        ui.createButton({ label: "Apply", size: "sm", onClick: () => apply(w.name) }).el,
        ui.createIconButton({
          icon: "x",
          label: `Delete ${w.name}`,
          size: "sm",
          onClick: () => remove(w.name),
        }).el,
      ),
    );
    if (focusSave) {
      focusSave = false;
      requestAnimationFrame(() => name.focus());
    }
    return ui.h(
      "section",
      { class: "shell-pref-section" },
      ui.h("h3", null, "Saved workspaces"),
      rows.length
        ? rows
        : ui.h(
            "p",
            { class: "shell-pref-help" },
            "Save the panels, docks and sizes you use now under a name.",
          ),
      ui.h(
        "div",
        { class: "shell-panels-save" },
        name.el,
        ui.createButton({ label: "Save current", icon: "save", onClick: save }).el,
      ),
    );
  }

  function render() {
    const { placed } = frame.workspace();
    const focused = document.activeElement;
    const focusKey =
      focused instanceof HTMLElement && body.contains(focused)
        ? (focused.getAttribute("aria-label") ?? focused.textContent)
        : null;
    ui.clear(
      body,
      presetRow(),
      scopeRow(),
      search.el,
      noMatch,
      DOCK_SLOTS.map((slot) =>
        ui.h(
          "section",
          { class: "shell-pref-section shell-panels-dock", dataset: { slot } },
          ui.h("h3", null, DOCK_NAMES[slot]),
          placed[slot].length
            ? placed[slot].map((x, i) => panelRow(x.id, x.shown, slot, i, placed[slot].length))
            : ui.h(
                "p",
                { class: "shell-pref-help" },
                "No panels. Choose this dock for a panel to move it here.",
              ),
        ),
      ),
      savedSection(),
    );
    filterPanels(search.input.value);
    // Keep keyboard focus on the same control across a re-render.
    if (focusKey)
      [...body.querySelectorAll<HTMLElement>("button, input, [tabindex]")]
        .find((el) => (el.getAttribute("aria-label") ?? el.textContent) === focusKey)
        ?.focus({ preventScroll: true });
    if (focusSlot) {
      body.querySelector(`.shell-panels-dock[data-slot=${focusSlot}]`)?.scrollIntoView({ block: "nearest" });
      focusSlot = null;
    }
  }
  function open(slot?: DockSlot, { saving = false } = {}) {
    search.update({ value: "" });
    focusSlot = slot ?? null;
    focusSave = saving;
    render();
    if (!dialog.isOpen()) dialog.open();
  }

  // ---- Toolbar workspace menu: presets, saved workspaces and the panel manager.
  function buttonText() {
    const { arrangement, suggested, scope, ws } = frame.workspace();
    const base = ws.active ?? presetLabel(arrangement.preset);
    const auto =
      arrangement.preset === "automatic" && suggested && !ws.active ? ` · ${presetLabel(suggested)}` : "";
    return base + auto + (scope === "model" ? " · model" : "");
  }
  function menuItems() {
    const { arrangement, ws, path, scope } = frame.workspace();
    const saved = Object.values(ws.saved);
    return [
      { type: "heading", label: "Preset" },
      ...PRESETS.map((p) => ({
        id: "preset-" + p.id,
        label: p.label,
        detail: p.help,
        checked: arrangement.preset === p.id && !ws.active,
        run: () => choosePreset(p.id),
      })),
      ...(saved.length
        ? [
            { type: "separator" },
            { type: "heading", label: "Saved" },
            ...saved.map((w) => ({
              id: "saved-" + w.name,
              label: w.name,
              checked: ws.active === w.name,
              run: () => apply(w.name),
            })),
          ]
        : []),
      { type: "separator" },
      { id: "manage", label: "Manage panels…", icon: "list", run: () => open() },
      { id: "save", label: "Save workspace as…", icon: "save", run: () => open(undefined, { saving: true }) },
      ...(path
        ? [
            {
              id: "scope",
              label: `Keep for ${fileName(path)} only`,
              checked: scope === "model",
              run: () => setScope(scope !== "model"),
            },
          ]
        : []),
      { id: "reset", label: "Reset panels", icon: "rerun", run: () => resetPanels() },
    ];
  }
  const label = ui.h("span", { class: "shell-workspace-label" });
  const menuButton = ui.h(
    "button",
    {
      type: "button",
      class: "ui-btn ui-btn--quiet shell-workspace-btn",
      "aria-haspopup": "menu",
      "aria-label": "Workspace",
      onClick: () => {
        menu.update({ items: menuItems() });
        menu.open(menuButton, "bottom-end");
      },
    },
    ui.icon("panel-left"),
    label,
    ui.icon("chevron-down", { className: "ui-btn-caret" }),
  );
  ui.setTip(menuButton, "Workspace: preset, panels and saved layouts");
  const menu = ui.createMenu({
    label: "Workspace",
    minWidth: 260,
    anchorEl: menuButton,
    onSelect: (item) => (item as { run?: () => void }).run?.(),
  });
  // Repaint the button and an open manager as the workspace, model or recommendation changes.
  cleanups.push(
    app.select(
      (s) => {
        const w = frame.workspace(s);
        return JSON.stringify([w.ws, w.path, w.placed, w.suggested, s.layout.maximizedDock]);
      },
      () => {
        if (dialog.isOpen()) render();
        label.textContent = buttonText();
      },
    ),
  );

  // ---- Commands.
  function commands() {
    const list = panels();
    return [
      {
        id: "layout.panels",
        title: "Manage panels…",
        group: "Layout",
        icon: "list",
        keywords: "workspace show hide pin move reorder dock",
        run: () => open(),
      },
      {
        id: "layout.save-workspace",
        title: "Save workspace as…",
        group: "Layout",
        icon: "save",
        run: () => open(undefined, { saving: true }),
      },
      {
        id: "layout.reset-panels",
        title: "Reset panels",
        group: "Layout",
        icon: "rerun",
        keywords: "workspace show hide pin order",
        run: resetPanels,
      },
      {
        id: "layout.model-scope",
        title: "Keep or share this model's workspace",
        group: "Layout",
        keywords: "model specific override",
        enabled: (s) => !!s.script,
        run: () => setScope(frame.workspace().scope !== "model"),
      },
      ...PRESETS.map((p) => ({
        id: "layout.preset-" + p.id,
        title: "Workspace preset: " + p.label,
        group: "Layout",
        keywords: "workspace " + p.help,
        run: () => choosePreset(p.id),
      })),
      ...list.flatMap((p) => [
        {
          id: `layout.toggle-panel.${p.id}`,
          title: `Show or hide ${p.title} panel`,
          group: "Layout",
          icon: p.icon,
          run: () => show(p.id, !shownNow(p.id)),
        },
        {
          id: `layout.pin.${p.id}`,
          title: `Pin or unpin ${p.title} panel`,
          group: "Layout",
          icon: "pin",
          run: () => pin(p.id, !frame.workspace().arrangement.pinned.includes(p.id)),
        },
        ...DOCK_SLOTS.map((slot) => ({
          id: `layout.move.${p.id}.${slot}`,
          title: `Move ${p.title} to ${DOCK_NAMES[slot].toLowerCase()}`,
          group: "Layout",
          icon: "panel-" + slot,
          enabled: () => frame.slotOf(p.id) !== slot,
          run: () => move(p.id, slot),
        })),
        {
          id: `layout.maximize-panel.${p.id}`,
          title: `Maximise ${p.title} panel`,
          group: "Layout",
          icon: "maximize",
          run: () => {
            if (!frame.slotOf(p.id)) reveal(p.id);
            maximizePanel(p.id);
          },
        },
      ]),
    ];
  }

  // Saved workspaces appear in the command palette while they exist.
  let savedStops: (() => void)[] = [];
  cleanups.push(
    app.select(
      (s) => Object.keys(readWorkspace(s.layout).saved).join("\n"),
      (names) => {
        savedStops.forEach((fn) => fn());
        savedStops = names
          ? names.split("\n").map((name) =>
              app.registerCommand({
                id: "layout.workspace." + name,
                title: "Workspace: " + name,
                group: "Layout",
                keywords: "saved workspace apply",
                run: () => apply(name),
              }),
            )
          : [];
      },
    ),
    () => savedStops.forEach((fn) => fn()),
  );

  return {
    menuButton,
    open,
    tabMenu,
    reveal,
    menuItems,
    commands,
    resetPanels,
    destroy() {
      cleanups.reverse().forEach((fn) => fn());
      menu.destroy();
      dialog.destroy();
    },
  };
}
