import type { App, Panel, Snapshot } from "../panels.js";
import * as ui from "../ui/index.js";
import { LAYOUT_DEFAULTS } from "../state/app.js";
import {
  arrangementFor,
  readWorkspace,
  resolveDocks,
  type DockPanel,
  type DockSlot,
} from "../state/workspace.js";
import { SLOTS, defaultSize, shownSize } from "./util.js";

// The window body: left, right and bottom docks around the centre column, built from the
// kit's SplitPane and Dock. Features declare a slot; the workspace arrangement (state/workspace)
// decides which dock panels are shown, in which dock and in what order. The three docks always
// exist, so panels appearing or leaving never move the viewport's neighbours.
const ORDER = [
  "browser",
  "scripts",
  "viewport",
  "transport",
  "inspector",
  "modes",
  "console",
  "plots",
  "tables",
  "editor",
  "debug",
];
const ICONS = {
  scripts: "file-code",
  browser: "tree",
  inspector: "inspector",
  modes: "modes",
  console: "terminal",
  plots: "chart",
  tables: "table",
  editor: "code",
  debug: "bug",
};
const DOCK = {
  left: { label: "Left dock", min: 220, icon: "panel-left", hide: "Hide left dock" },
  right: { label: "Right dock", min: 220, icon: "panel-right", hide: "Hide right dock" },
  bottom: { label: "Bottom dock", min: 120, icon: "panel-bottom", hide: "Hide bottom dock" },
};
interface DockTab {
  id: string;
  title: string;
  icon: string;
  content: HTMLElement;
  badgeOf?: (state: Snapshot) => { text?: string; tone?: string } | null;
}
interface Dock {
  dock: ReturnType<typeof ui.createDock>;
  /** The tabs shown now, in order. */
  tabs: DockTab[];
  maximize: ReturnType<typeof ui.createDockMaximize>;
  setActive(id: string): void;
}
/** Recommendations from the adaptive workspace (state/adaptive), injected by main.ts. */
export interface Adapt {
  recommendPanels?: (state: Snapshot, preset: string) => string[];
  suggestPreset?: (state: Snapshot) => string;
}
export interface FrameOptions {
  adapt?: Adapt;
  /** Context menu for a dock tab. */
  onTabMenu?: (id: string, event: MouseEvent) => void;
  /** Open the panel manager, optionally at one dock. */
  onManage?: (slot?: DockSlot) => void;
  /** Show a hidden panel (the frame calls this before focusing it). */
  onReveal?: (id: string) => void;
}
const rank = (p) => {
  const i = ORDER.indexOf(p.feature);
  return i < 0 ? ORDER.length : i;
};

/** Mount one feature panel into its own element. A panel that throws shows an error state instead. */
function mountPanel(panel: Panel, app: App, stage: HTMLElement) {
  const el = ui.h("div", { class: `feature-panel panel-${panel.feature}`, id: panel.id });
  // Mount inside the document so events a panel dispatches while mounting (strut-renderer) reach the root.
  stage?.append(el);
  let stop = () => {};
  try {
    const result = panel.mount(el, app);
    if (typeof result === "function") stop = result;
  } catch (error) {
    console.error(`Panel ${panel.id} failed to mount`, error);
    el.replaceChildren(
      ui.createEmptyState({
        icon: "error",
        tone: "failed",
        title: `${panel.title} failed to load`,
        help: String(error?.message ?? error),
      }).el,
    );
  }
  return {
    el,
    panel,
    stop: () => {
      try {
        stop();
      } catch (error) {
        console.error(error);
      }
      el.replaceChildren();
    },
  };
}

/**
 * buildFrame(app, panels) -> { el, centre, overlay, docks, focusPanel(id), toggleDock(slot), showDock(slot),
 *   panelVisible(id), slotOf(id), setTab(id, patch), destroy() }
 * Dock tabs show each panel's badge(state) ({ text, tone } or null): a count on Model, errors on
 * Console, an unsaved mark on the script editor.
 */
export function buildFrame(app: App, panels: Panel[], stage: HTMLElement, options: FrameOptions = {}) {
  const mounted = new Map();
  const cleanups = [];
  const sorted = [...panels].sort((a, b) => rank(a) - rank(b));
  const inSlot = (slot) => sorted.filter((p) => (p.slot === "debug" ? "bottom" : p.slot) === slot);

  // Centre column: viewport panels fill, under-centre panels sit below at their own height.
  const overlay = ui.h("div", { class: "shell-overlay", hidden: true });
  const centre = ui.h("div", { class: "shell-centre" });
  for (const panel of [...inSlot("centre"), ...inSlot("under-centre")]) {
    const m = mountPanel(panel, app, stage);
    m.el.classList.add(panel.slot === "centre" ? "shell-centre-main" : "shell-centre-under");
    mounted.set(panel.id, m);
    centre.append(m.el);
  }
  if (!inSlot("centre").length)
    centre.prepend(ui.h("div", { class: "shell-centre-main shell-centre-blank" }));
  centre.append(overlay);

  // Docks. Every dock panel is mounted once; the arrangement moves its element between docks and
  // a hidden stash, so a panel keeps its state while hidden or moved.
  const docks: Partial<Record<keyof typeof DOCK, Dock>> = {};
  const layout0 = app.getState().layout;
  const stash = ui.h("div", { class: "shell-stash", hidden: true });
  const dockPanels: DockPanel[] = sorted
    .filter((p) => p.slot === "debug" || SLOTS.includes(p.slot))
    .map((p) => ({ id: p.id, slot: (p.slot === "debug" ? "bottom" : p.slot) as DockSlot }));
  const debugIds = sorted.filter((p) => p.slot === "debug").map((p) => p.id);
  const tabInfo = new Map<string, DockTab>();
  for (const panel of sorted) {
    if (!dockPanels.some((d) => d.id === panel.id)) continue;
    const m = mountPanel(panel, app, stage);
    mounted.set(panel.id, m);
    const slot = panel.slot === "debug" ? "bottom" : panel.slot;
    tabInfo.set(panel.id, {
      id: panel.id,
      title: panel.title,
      icon: ICONS[panel.feature] ?? "panel-" + slot,
      content: m.el,
      badgeOf:
        panel.id === "editor"
          ? (s) => panel.badge?.(s) ?? (s.edit.dirtyFiles?.length ? { tone: "info" } : null)
          : panel.badge,
    });
  }

  // What the arrangement shows. Recommendations only add panels while one model and preset
  // stay open, so docks do not lose tabs as results arrive; a new model or preset starts afresh.
  let sticky = new Set<string>(),
    stickyKey = "";
  function workspaceOf(s = app.getState()) {
    let ws = readWorkspace(s.layout);
    const path = s.script?.path ?? null;
    const { arrangement, scope } = arrangementFor(ws, path);
    if (ws.active) {
      const { name, geometry, ...saved } = ws.saved[ws.active];
      if (JSON.stringify(saved) !== JSON.stringify(arrangement)) ws = { ...ws, active: null };
    }
    let recommended: Set<string> | null = null;
    if (options.adapt?.recommendPanels)
      try {
        recommended = new Set(options.adapt.recommendPanels(s, arrangement.preset));
      } catch (error) {
        console.error(error);
      }
    const key = `${path}\n${arrangement.preset}`;
    if (key !== stickyKey) {
      stickyKey = key;
      sticky = new Set();
    }
    // Debug panels exist only when asked for (?debug=1), so they are always recommended.
    if (recommended) for (const id of [...recommended, ...debugIds]) sticky.add(id);
    let suggested: string | null = null;
    if (arrangement.preset === "automatic" && options.adapt?.suggestPreset)
      try {
        suggested = options.adapt.suggestPreset(s);
      } catch (error) {
        console.error(error);
      }
    const placed = resolveDocks(dockPanels, arrangement, recommended ? sticky : null);
    return { ws, path, arrangement, scope, recommended, suggested, placed };
  }
  const placementKey = (s) => {
    const w = workspaceOf(s);
    return JSON.stringify([w.placed, w.arrangement.preset, w.scope]);
  };

  for (const slot of SLOTS as DockSlot[]) {
    const hide = ui.createIconButton({
      icon: "minus",
      label: DOCK[slot].hide,
      size: "sm",
      onClick: () => app.setLayout({ maximizedDock: null, collapsed: { [slot]: true } }),
    });
    const maximize = ui.createDockMaximize({
      label: DOCK[slot].label.toLowerCase(),
      onClick: () => maximizeDock(slot),
    });
    const manage = ui.createIconButton({
      icon: "list",
      label: "Panels in this dock…",
      size: "sm",
      onClick: () => options.onManage?.(slot),
    });
    manage.el.classList.add("shell-dock-manage");
    let syncing = false;
    const dock = ui.createDock({
      label: DOCK[slot].label,
      tabs: [],
      actions: [manage, maximize, hide],
      empty: ui.createEmptyState({
        icon: "panel-" + slot,
        title: "No panels here",
        help: "Show or move a panel into this dock.",
        compact: true,
        action: { label: "Manage panels", onClick: () => options.onManage?.(slot) },
      }),
      onActivate: (id) => {
        if (!syncing) app.setLayout({ tabs: { [slot]: id }, collapsed: { [slot]: false } });
      },
      onTabContextMenu: (id, e) => options.onTabMenu?.(id, e),
    });
    docks[slot] = {
      dock,
      tabs: [],
      maximize,
      setActive(id) {
        syncing = true;
        dock.update({ active: id });
        syncing = false;
      },
    };
  }
  /** Put each shown panel in its dock and stash the rest. Keeps the active tab where possible. */
  function arrange(first = false) {
    const { placed } = workspaceOf();
    const layout = app.getState().layout;
    const wanted = {};
    for (const slot of SLOTS) {
      const d = docks[slot];
      const tabs = placed[slot].filter((x) => x.shown).map((x) => tabInfo.get(x.id));
      const current = d.dock.active();
      const saved = layout.tabs[slot];
      wanted[slot] = tabs.some((t) => t.id === saved)
        ? saved
        : first && slot === "left" && !app.getState().script && tabs.some((t) => t.id === "scripts")
          ? "scripts"
          : tabs.some((t) => t.id === current)
            ? current
            : tabs[0]?.id;
      if (tabs.length !== d.tabs.length || tabs.some((t, i) => t !== d.tabs[i])) {
        d.tabs = tabs;
        d.dock.update({ tabs });
      }
    }
    // A panel that left a dock lost its body; create bodies now so shown panels live in the document.
    for (const slot of SLOTS) {
      const d = docks[slot];
      for (const t of d.tabs) if (!d.dock.body(t.id)?.contains(t.content)) d.setActive(t.id);
      if (wanted[slot] && wanted[slot] !== d.dock.active()) d.setActive(wanted[slot]);
    }
    for (const t of tabInfo.values())
      if (!SLOTS.some((slot) => docks[slot].tabs.includes(t)) && t.content.parentElement !== stash)
        stash.append(t.content);
  }
  arrange(true);
  // Splits: bottom under the centre column, right beside it, left outside both. A size still at the
  // state default is shown scaled to the window and saved only once the user changes it.
  // A dock owns its geometry. Changing the active panel must never resize a
  // neighbouring panel or change the canvas underneath the pointer.
  const compact = () => ({
    left: innerWidth < 1050,
    right: innerWidth < 900 || (innerWidth <= 1100 && !app.getState().selection.primary),
    bottom: true,
  });
  let responsive = compact();
  function isCollapsed(layout, slot) {
    return layout.collapsed[slot] ?? responsive[slot];
  }
  const collapsed = Object.fromEntries(SLOTS.map((slot) => [slot, isCollapsed(layout0, slot)]));
  const size0 = (slot) => shownSize(slot, layout0.sizes[slot]);
  const save =
    (slot) =>
    ({ size, collapsed: c }) => {
      const l = app.getState().layout;
      const saved = size === shownSize(slot, l.sizes[slot]) ? l.sizes[slot] : size;
      if (l.sizes[slot] !== saved || l.collapsed[slot] !== c)
        app.setLayout({ sizes: { [slot]: saved }, collapsed: { [slot]: c } });
    };
  // The rail of a collapsed dock names the tab that opens, then the others.
  const rail = (slot) => {
    const d = docks[slot],
      first = d.tabs.find((t) => t.id === d.dock?.active?.()) ?? d.tabs[0];
    return {
      title: first
        ? [first, ...d.tabs.filter((t) => t !== first)].map((t) => t.title).join(" · ")
        : DOCK[slot].label,
      icon: DOCK[slot].icon,
    };
  };
  const splits: Partial<Record<keyof typeof DOCK, ReturnType<typeof ui.createSplitPane>>> = {};
  let body = centre;
  if (docks.bottom) {
    splits.bottom = ui.createSplitPane({
      direction: "vertical",
      fixed: "end",
      size: size0("bottom"),
      defaultSize: defaultSize("bottom"),
      min: DOCK.bottom.min,
      max: 0.45,
      minOther: 180,
      collapsible: true,
      collapsed: !!collapsed.bottom,
      keepContentCollapsed: true,
      label: "Resize bottom dock",
      start: body,
      end: docks.bottom.dock.el,
      onChange: save("bottom"),
    });
    body = splits.bottom.el;
  }
  if (docks.right) {
    splits.right = ui.createSplitPane({
      direction: "horizontal",
      fixed: "end",
      size: size0("right"),
      defaultSize: defaultSize("right"),
      min: DOCK.right.min,
      max: 0.3,
      minOther: 400,
      collapsible: true,
      collapsed: !!collapsed.right,
      rail: rail("right"),
      label: "Resize right dock",
      start: body,
      end: docks.right.dock.el,
      onChange: save("right"),
      onInput: () => constrain(),
    });
    body = splits.right.el;
  }
  if (docks.left) {
    splits.left = ui.createSplitPane({
      direction: "horizontal",
      fixed: "start",
      size: size0("left"),
      defaultSize: defaultSize("left"),
      min: DOCK.left.min,
      max: 0.3,
      minOther: 400,
      collapsible: true,
      collapsed: !!collapsed.left,
      rail: rail("left"),
      label: "Resize left dock",
      start: docks.left.dock.el,
      end: body,
      onChange: save("left"),
      onInput: () => constrain(),
    });
    body = splits.left.el;
  }
  for (const [slot, split] of Object.entries(splits)) {
    (slot === "left" ? split.paneStart : split.paneEnd).classList.add(
      "shell-dock-pane",
      `shell-dock-${slot}`,
    );
    split.el.querySelector(":scope > .ui-split-handle").classList.add("shell-dock-handle");
  }
  const el = ui.h("div", { class: "shell-body" }, body, stash);
  const playback = mounted.get("transport")?.el;
  if (playback)
    cleanups.push(
      app.select(
        (s) => Boolean(s.run.count || s.modes.active != null),
        (visible) => {
          playback.hidden = !visible;
        },
      ),
    );
  // In compact windows, reveal Inspector on selection unless the user collapsed the dock.
  cleanups.push(
    app.select(
      (s) => Boolean(s.selection.primary),
      (_, s) => {
        responsive = compact();
        if (s.layout.collapsed.right == null) splits.right?.update({ collapsed: responsive.right });
      },
    ),
  );
  function maximizeDock(slot) {
    const active = app.getState().layout.maximizedDock;
    app.setLayout({
      maximized: false,
      maximizedDock: active === slot ? null : slot,
      collapsed: { [slot]: false },
    });
  }
  function updateWorkspace(layout) {
    el.dataset.fullDock = layout.maximized ? "" : (layout.maximizedDock ?? "");
    for (const [slot, dock] of Object.entries(docks))
      dock.maximize.setMaximized(el.dataset.fullDock === slot);
  }

  // The viewport keeps at least half the window width: the side docks share the other half.
  const RAIL = 28;
  function constrain() {
    const width = el.clientWidth;
    if (!width) return;
    const { left, right } = splits;
    const layout = app.getState().layout;
    const dragged = ["left", "right"].some((slot) => layout.sizes[slot] !== LAYOUT_DEFAULTS.sizes[slot]);
    const budget = dragged ? width - 320 : width / 2;
    if (left)
      left.update({
        max: Math.max(DOCK.left.min, budget - (right ? (right.collapsed() ? RAIL : DOCK.right.min) : 0)),
      });
    const leftShown = left ? (left.collapsed() ? RAIL : left.paneStart.offsetWidth) : 0;
    if (right) right.update({ max: Math.max(DOCK.right.min, budget - leftShown) });
  }
  // Window resizes rescale the docks that are still at their default size.
  let lastW = innerWidth,
    lastH = innerHeight;
  function rescale() {
    if (innerWidth === lastW && innerHeight === lastH) return;
    lastW = innerWidth;
    lastH = innerHeight;
    responsive = compact();
    const l = app.getState().layout;
    updateWorkspace(l);
    for (const [slot, split] of Object.entries(splits)) {
      split.update({ defaultSize: defaultSize(slot), collapsed: isCollapsed(l, slot) });
      if (l.sizes[slot] == null || l.sizes[slot] === LAYOUT_DEFAULTS.sizes[slot])
        split.update({ size: defaultSize(slot) });
    }
  }
  const ro = new ResizeObserver(() => {
    rescale();
    constrain();
  });
  ro.observe(el);
  for (const panel of centre.querySelectorAll<HTMLElement>(":scope > .shell-centre-under")) ro.observe(panel);
  cleanups.push(() => ro.disconnect());

  // Follow layout changes made elsewhere (commands, reset, ?tab=).
  cleanups.push(
    app.select(
      (s) => s.layout,
      (layout) => {
        for (const [slot, split] of Object.entries(splits)) {
          const size = shownSize(slot, layout.sizes[slot]);
          const c = isCollapsed(layout, slot);
          if (split.size() !== size || split.collapsed() !== c) split.update({ size, collapsed: c });
        }
        for (const [slot, d] of Object.entries(docks)) {
          const id = layout.tabs[slot];
          if (id && id !== d.dock.active() && d.tabs.some((t) => t.id === id)) d.setActive(id);
          splits[slot]?.update({ rail: rail(slot) });
        }
        updateWorkspace(layout);
        el.classList.toggle("is-max", !!layout.maximized);
        constrain();
      },
    ),
  );

  // Follow the arrangement: presets, user choices and recommendations as the model changes.
  cleanups.push(
    app.select(placementKey, () => {
      arrange();
      for (const slot of SLOTS) splits[slot]?.update({ rail: rail(slot) });
    }),
  );

  // Tab badges from each panel's badge(state), repainted only when one changes.
  const withBadge = [...tabInfo.values()].filter((t) => t.badgeOf);
  if (withBadge.length)
    cleanups.push(
      app.select(
        (s) =>
          withBadge
            .map((t) => {
              let b = null;
              try {
                b = t.badgeOf(s);
              } catch (error) {
                console.error(error);
              }
              return b ? `${b.text ?? ""}|${b.tone ?? ""}` : "";
            })
            .join("\n"),
        (_, s) => {
          for (const t of withBadge) {
            let b = null;
            try {
              b = t.badgeOf(s);
            } catch {
              b = null;
            }
            const tone =
              { error: "failed", warn: "warning", info: undefined, running: "running" }[b?.tone] ??
              (b?.tone === "info" ? undefined : b?.tone);
            setTab(
              t.id,
              b?.text
                ? { badge: b.text, badgeTone: tone, tone: undefined }
                : { badge: undefined, badgeTone: undefined, tone: b ? (tone ?? "info") : undefined },
            );
          }
        },
      ),
    );

  /** The dock showing a panel now, "centre" for centre panels, or null when hidden or absent. */
  function slotOf(id) {
    return (
      Object.keys(docks).find((slot) => docks[slot].tabs.some((t) => t.id === id)) ??
      (mounted.has(id) && !tabInfo.has(id) ? "centre" : null)
    );
  }

  /** Patch a dock tab (title, tooltip, badge, tone); repaints only on a change. */
  function setTab(id, patch) {
    const tab = tabInfo.get(id);
    if (!tab || Object.entries(patch).every(([k, v]) => tab[k] === v)) return;
    Object.assign(tab, patch);
    const d = docks[slotOf(id)];
    if (d) d.dock.update({ tabs: d.tabs });
  }

  function showDock(slot) {
    const l = app.getState().layout;
    const patch: { maximized?: boolean; maximizedDock?: string | null; collapsed?: Record<string, boolean> } =
      {};
    if (l.maximized) patch.maximized = false;
    if (l.maximizedDock && l.maximizedDock !== slot) patch.maximizedDock = null;
    if (splits[slot]?.collapsed()) patch.collapsed = { [slot]: false };
    if (Object.keys(patch).length) app.setLayout(patch);
  }

  return {
    el,
    centre,
    overlay,
    docks,
    slotOf,
    showDock,
    maximizeDock,
    /** Toggle one dock; a maximised viewport restores the docks first. */
    toggleDock(slot) {
      if (!splits[slot]) return;
      const l = app.getState().layout;
      if (l.maximized) app.setLayout({ maximized: false, collapsed: { [slot]: false } });
      else app.setLayout({ collapsed: { [slot]: !splits[slot].collapsed() } });
    },
    /** Reveal a panel: restore its dock, activate its tab and move focus into it. */
    focusPanel(id) {
      if (tabInfo.has(id) && !slotOf(id)) options.onReveal?.(id);
      const slot = slotOf(id);
      if (!slot) return;
      if (docks[slot]) {
        showDock(slot);
        app.setLayout({ tabs: { [slot]: id } });
      }
      requestAnimationFrame(() => {
        const host = mounted.get(id)?.el;
        if (!host) return;
        const target = host.querySelector(
          "[autofocus], input:not([type=hidden]), textarea, [tabindex='0'], button:not([disabled])",
        );
        (target ?? host.closest(".ui-dock-panel") ?? host).focus?.({ preventScroll: true });
      });
    },
    /** Whether a panel is on screen now (its dock open and its tab active). */
    panelVisible(id) {
      const slot = slotOf(id);
      if (!slot || slot === "centre") return !!slot;
      const l = app.getState().layout;
      return !l.maximized && !splits[slot].collapsed() && docks[slot].dock.active() === id;
    },
    hasDock: (slot) => !!splits[slot],
    setTab,
    /** The workspace in effect: arrangement, scope, recommendation and placement per dock. */
    workspace: (s?: Snapshot) => workspaceOf(s),
    /** Dock panels in their default order, with titles and icons. */
    dockPanels: () =>
      dockPanels.map((p) => ({ ...p, title: tabInfo.get(p.id).title, icon: tabInfo.get(p.id).icon })),
    destroy() {
      cleanups.reverse().forEach((fn) => fn());
      for (const m of mounted.values()) m.stop();
      for (const d of Object.values(docks)) d.dock.destroy();
      for (const s of Object.values(splits)) s.destroy();
    },
  };
}
