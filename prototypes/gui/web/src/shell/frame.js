import * as ui from "../ui/index.js";
import { LAYOUT_DEFAULTS } from "../state/app.js";
import { SLOTS, defaultSize, shownSize } from "./util.js";

// The window body: left, right and bottom docks around the centre column, built from the
// kit's SplitPane and Dock. Features declare a slot; the frame places them.
const ORDER = ["browser", "scripts", "viewport", "transport", "inspector", "modes", "console", "plots", "tables", "editor", "debug"];
const ICONS = { scripts: "file-code", browser: "tree", inspector: "inspector", modes: "modes", console: "terminal",
  plots: "chart", tables: "table", editor: "code", debug: "bug" };
const DOCK = {
  left: { label: "Left dock", min: 180, icon: "panel-left", hide: "Hide left dock" },
  right: { label: "Right dock", min: 220, icon: "panel-right", hide: "Hide right dock" },
  bottom: { label: "Bottom dock", min: 120, icon: "panel-bottom", hide: "Hide bottom dock" },
};
const rank = (p) => { const i = ORDER.indexOf(p.feature); return i < 0 ? ORDER.length : i; };

/** Mount one feature panel into its own element. A panel that throws shows an error state instead. */
function mountPanel(panel, app, stage) {
  const el = ui.h("div", { class: `feature-panel panel-${panel.feature}`, id: panel.id });
  // Mount inside the document so events a panel dispatches while mounting (strut-renderer) reach the root.
  stage?.append(el);
  let stop = () => {};
  try {
    const result = panel.mount(el, app);
    if (typeof result === "function") stop = result;
  } catch (error) {
    console.error(`Panel ${panel.id} failed to mount`, error);
    el.replaceChildren(ui.createEmptyState({ icon: "error", tone: "failed", title: `${panel.title} failed to load`,
      help: String(error?.message ?? error) }).el);
  }
  return { el, panel, stop: () => { try { stop(); } catch (error) { console.error(error); } el.replaceChildren(); } };
}

/**
 * buildFrame(app, panels) -> { el, centre, overlay, docks, focusPanel(id), toggleDock(slot), showDock(slot),
 *   panelVisible(id), slotOf(id), setTab(id, patch), destroy() }
 * Dock tabs show each panel's badge(state) ({ text, tone } or null): a count on Model, errors on
 * Console, an unsaved mark on the script editor.
 */
export function buildFrame(app, panels, stage) {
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
  if (!inSlot("centre").length) centre.prepend(ui.h("div", { class: "shell-centre-main shell-centre-blank" }));
  centre.append(overlay);

  // Docks.
  const docks = {};
  const layout0 = app.getState().layout;
  for (const slot of SLOTS) {
    const list = inSlot(slot);
    if (!list.length) continue;
    const tabs = list.map((panel) => {
      const m = mountPanel(panel, app, stage);
      mounted.set(panel.id, m);
      return { id: panel.id, title: panel.title, icon: ICONS[panel.feature] ?? "panel-" + (slot === "bottom" ? "bottom" : slot), content: m.el,
        badgeOf: panel.id === "editor" ? s => panel.badge?.(s) ?? (s.edit.dirtyFiles?.length ? {tone:"info"} : null) : panel.badge };
    });
    const hide = ui.createIconButton({ icon: "minus", label: DOCK[slot].hide, size: "sm",
      onClick: () => app.setLayout({ maximizedDock: null, collapsed: { [slot]: true } }) });
    const maximize = ui.createDockMaximize({label: DOCK[slot].label.toLowerCase(), onClick: () => maximizeDock(slot)});
    const saved = layout0.tabs[slot];
    const active = tabs.some((t) => t.id === saved) ? saved : slot === "left" && !app.getState().script &&
      tabs.some((t) => t.id === "scripts") ? "scripts" : tabs[0].id;
    let syncing = false;
    const dock = ui.createDock({ label: DOCK[slot].label, tabs, active: tabs[0].id, actions: [maximize, hide],
      onActivate: (id) => { if (!syncing) app.setLayout({ tabs: { [slot]: id } }); } });
    // Create every panel body now so all panels live in the document from the start.
    syncing = true;
    for (const t of tabs) dock.update({ active: t.id });
    dock.update({ active });
    syncing = false;
    docks[slot] = { dock, tabs, maximize, setActive(id) { syncing = true; dock.update({ active: id }); syncing = false; } };
  }

  // Splits: bottom under the centre column, right beside it, left outside both. A size still at the
  // state default is shown scaled to the window and saved only once the user changes it.
  const readingTabs = ["editor", "tables", "response", "member", "plots", "storeys"];
  const compact = () => ({ left: innerWidth < 1400, right: innerWidth <= 850, bottom: innerHeight < 820 });
  let responsive = compact();
  function isCollapsed(layout, slot) {
    const reading = readingTabs.includes(layout.tabs.bottom) && layout.collapsed.bottom === false;
    return layout.collapsed[slot] ?? (responsive[slot] || (reading && innerWidth <= 1400 && slot !== "bottom"));
  }
  const collapsed = Object.fromEntries(SLOTS.map((slot) => [slot, isCollapsed(layout0, slot)]));
  const bottomSize = (layout) => {
    const tab = layout.tabs.bottom ?? "console";
    return layout.bottomHeights?.[tab] ??
      (readingTabs.includes(tab) ? Math.max(360, Math.round(innerHeight * 0.38)) : shownSize("bottom", layout.sizes.bottom));
  };
  const size0 = (slot) => slot === "bottom" ? bottomSize(layout0) : shownSize(slot, layout0.sizes[slot]);
  const save = (slot) => ({ size, collapsed: c }) => {
    const l = app.getState().layout;
    if (slot === "bottom") {
      const tab = l.tabs.bottom ?? "console";
      app.setLayout({ bottomHeights: { ...l.bottomHeights, [tab]: size }, collapsed: { bottom: c } });
      return;
    }
    const saved = size === shownSize(slot, l.sizes[slot]) ? l.sizes[slot] : size;
    if (l.sizes[slot] !== saved || l.collapsed[slot] !== c) app.setLayout({ sizes: { [slot]: saved }, collapsed: { [slot]: c } });
  };
  // The rail of a collapsed dock names the tab that opens, then the others.
  const rail = (slot) => {
    const d = docks[slot], first = d.tabs.find((t) => t.id === d.dock?.active?.()) ?? d.tabs[0];
    return { title: [first, ...d.tabs.filter((t) => t !== first)].map((t) => t.title).join(" · "), icon: DOCK[slot].icon };
  };
  const splits = {};
  let body = centre;
  if (docks.bottom) {
    splits.bottom = ui.createSplitPane({ direction: "vertical", fixed: "end", size: size0("bottom"), defaultSize: defaultSize("bottom"),
      min: DOCK.bottom.min, max: 0.45, minOther: 180, collapsible: true, collapsed: !!collapsed.bottom, rail: rail("bottom"),
      label: "Resize bottom dock", start: body, end: docks.bottom.dock.el, onChange: save("bottom") });
    body = splits.bottom.el;
  }
  if (docks.right) {
    splits.right = ui.createSplitPane({ direction: "horizontal", fixed: "end", size: size0("right"), defaultSize: defaultSize("right"),
      min: DOCK.right.min, max: 0.3, minOther: 400, collapsible: true, collapsed: !!collapsed.right, rail: rail("right"),
      label: "Resize right dock", start: body, end: docks.right.dock.el, onChange: save("right"), onInput: () => constrain() });
    body = splits.right.el;
  }
  if (docks.left) {
    splits.left = ui.createSplitPane({ direction: "horizontal", fixed: "start", size: size0("left"), defaultSize: defaultSize("left"),
      min: DOCK.left.min, max: 0.3, minOther: 400, collapsible: true, collapsed: !!collapsed.left, rail: rail("left"),
      label: "Resize left dock", start: docks.left.dock.el, end: body, onChange: save("left"), onInput: () => constrain() });
    body = splits.left.el;
  }
  for (const [slot, split] of Object.entries(splits)) {
    (slot === "left" ? split.paneStart : split.paneEnd).classList.add("shell-dock-pane", `shell-dock-${slot}`);
    split.el.querySelector(":scope > .ui-split-handle").classList.add("shell-dock-handle");
  }
  const switcher = ui.createSegmented({label:"Workspace", options:[
    {value:"model", label:"Model view"}, {value:"results", label:"Results workspace"}],
    onChange: mode => app.setLayout({maximized:false, maximizedDock:null, collapsed:{bottom:mode === "model"}})});
  const switchBar = ui.h("div", {class:"shell-workspace-switch"}, switcher.el);
  const el = ui.h("div", { class: "shell-body" }, switchBar, body);
  function maximizeDock(slot) {
    const active = app.getState().layout.maximizedDock;
    app.setLayout({maximized:false, maximizedDock:active === slot ? null : slot, collapsed:{[slot]:false}});
  }
  function updateWorkspace(layout) {
    const results = !layout.maximized && !isCollapsed(layout, "bottom");
    switcher.update({value:results ? "results" : "model"});
    el.classList.toggle("single-results", results);
    el.dataset.fullDock = layout.maximized ? "" : layout.maximizedDock ?? "";
    for (const [slot, dock] of Object.entries(docks))
      dock.maximize.setMaximized(el.dataset.fullDock === slot);
  }

  // The viewport keeps at least half the window width: the side docks share the other half.
  const RAIL = 28;
  function constrain() {
    const width = el.clientWidth;
    if (!width) return;
    const { left, right } = splits;
    const under = [...centre.querySelectorAll(":scope > .shell-centre-under")].reduce((h, n) => h + n.offsetHeight, 0);
    const toolbar = centre.querySelector(".shell-centre-main [role=toolbar]")?.offsetHeight ?? 0;
    const availableHeight = el.clientHeight - under - toolbar - (splits.bottom?.collapsed() ? RAIL : DOCK.bottom.min) - 5;
    const layout = app.getState().layout;
    const dragged = ["left", "right"].some((slot) => layout.sizes[slot] !== LAYOUT_DEFAULTS.sizes[slot]);
    const budget = dragged ? width - 320 : Math.min(width / 2 - 4, width - Math.ceil(width * innerHeight / (2 * Math.max(1, availableHeight))) - 4);
    if (left) left.update({ max: Math.max(DOCK.left.min, budget - (right ? (right.collapsed() ? RAIL : DOCK.right.min) : 0)) });
    const leftShown = left ? (left.collapsed() ? RAIL : left.paneStart.offsetWidth) : 0;
    if (right) right.update({ max: Math.max(DOCK.right.min, budget - leftShown) });
    if (splits.bottom) {
      const active = docks.bottom.dock.active();
      const roomy = readingTabs.includes(active) || layout.bottomHeights?.[active];
      const viewportWidth = centre.clientWidth || width;
      const room = el.clientHeight - under - toolbar - width * innerHeight / (2 * viewportWidth);
      const modelReserve = Math.ceil(innerHeight / 3);
      const canvasHeight = centre.querySelector(".shell-centre-main canvas")?.getBoundingClientRect().height;
      const centreChrome = canvasHeight > 0 ? centre.clientHeight - canvasHeight : under + toolbar;
      const maxReading = splits.bottom.el.clientHeight - centreChrome - modelReserve - 6;
      splits.bottom.update({max: Math.max(DOCK.bottom.min, roomy ? maxReading : Math.min(maxReading, room - 4))});
    }
  }
  // Window resizes rescale the docks that are still at their default size.
  let lastW = innerWidth, lastH = innerHeight;
  function rescale() {
    if (innerWidth === lastW && innerHeight === lastH) return;
    lastW = innerWidth; lastH = innerHeight; responsive = compact();
    const l = app.getState().layout;
    updateWorkspace(l);
    for (const [slot, split] of Object.entries(splits)) {
      split.update({ defaultSize: defaultSize(slot), collapsed: isCollapsed(l, slot) });
      if (l.sizes[slot] == null || l.sizes[slot] === LAYOUT_DEFAULTS.sizes[slot]) split.update({ size: slot === "bottom" ? bottomSize(l) : defaultSize(slot) });
    }
  }
  const ro = new ResizeObserver(() => { rescale(); constrain(); });
  ro.observe(el);
  for (const panel of centre.querySelectorAll(":scope > .shell-centre-under")) ro.observe(panel);
  cleanups.push(() => ro.disconnect());

  // Follow layout changes made elsewhere (commands, reset, ?tab=).
  cleanups.push(app.select((s) => s.layout, (layout) => {
    for (const [slot, split] of Object.entries(splits)) {
      const size = slot === "bottom" ? bottomSize(layout) : shownSize(slot, layout.sizes[slot]);
      const c = isCollapsed(layout, slot);
      if (split.size() !== size || split.collapsed() !== c) split.update({ size, collapsed: c });
    }
    for (const [slot, d] of Object.entries(docks)) {
      const id = layout.tabs[slot];
      if (id && id !== d.dock.active() && d.tabs.some((t) => t.id === id)) d.setActive(id);
      splits[slot]?.update({ rail: rail(slot) });
    }
    for (const slot of SLOTS) el.classList.toggle("show-" + slot, layout.collapsed[slot] === false && !!layout.tabs[slot]);
    updateWorkspace(layout);
    el.classList.toggle("is-max", !!layout.maximized);
    constrain();
  }));

  // Tab badges from each panel's badge(state), repainted only when one changes.
  const withBadge = Object.values(docks).flatMap((d) => d.tabs.filter((t) => t.badgeOf));
  if (withBadge.length) cleanups.push(app.select((s) => withBadge.map((t) => {
    let b = null;
    try { b = t.badgeOf(s); } catch (error) { console.error(error); }
    return b ? `${b.text ?? ""}|${b.tone ?? ""}` : "";
  }).join("\n"), (_, s) => {
    for (const t of withBadge) {
      let b = null;
      try { b = t.badgeOf(s); } catch { b = null; }
      const tone = { error: "failed", warn: "warning", info: undefined, running: "running" }[b?.tone] ?? (b?.tone === "info" ? undefined : b?.tone);
      setTab(t.id, b?.text ? { badge: b.text, badgeTone: tone, tone: undefined } : { badge: undefined, badgeTone: undefined, tone: b ? tone ?? "info" : undefined });
    }
  }));

  function slotOf(id) {
    return Object.keys(docks).find((slot) => docks[slot].tabs.some((t) => t.id === id)) ?? (mounted.has(id) ? "centre" : null);
  }

  /** Patch a dock tab (title, tooltip, badge, tone); repaints only on a change. */
  function setTab(id, patch) {
    const d = docks[slotOf(id)];
    if (!d) return;
    const tab = d.tabs.find((t) => t.id === id);
    if (Object.entries(patch).every(([k, v]) => tab[k] === v)) return;
    Object.assign(tab, patch);
    d.dock.update({ tabs: d.tabs });
  }

  function showDock(slot) {
    const l = app.getState().layout;
    const patch = {};
    if (l.maximized) patch.maximized = false;
    if (l.maximizedDock && l.maximizedDock !== slot) patch.maximizedDock = null;
    if (splits[slot]?.collapsed()) patch.collapsed = { [slot]: false };
    if (slot !== "bottom" && matchMedia("(max-width:1280px) and (max-height:720px)").matches)
      patch.collapsed = { ...patch.collapsed, bottom:true };
    if (Object.keys(patch).length) app.setLayout(patch);
  }

  return {
    el,
    centre,
    overlay,
    docks,
    slotOf,
    showDock, maximizeDock,
    /** Toggle one dock; a maximised viewport restores the docks first. */
    toggleDock(slot) {
      if (!splits[slot]) return;
      const l = app.getState().layout;
      if (l.maximized) app.setLayout({ maximized: false, collapsed: { [slot]: false } });
      else app.setLayout({ collapsed: { [slot]: !splits[slot].collapsed() } });
    },
    /** Reveal a panel: restore its dock, activate its tab and move focus into it. */
    focusPanel(id) {
      const slot = slotOf(id);
      if (!slot) return;
      if (docks[slot]) {
        showDock(slot);
        app.setLayout({ tabs: { [slot]: id } });
      }
      requestAnimationFrame(() => {
        const host = mounted.get(id)?.el;
        if (!host) return;
        const target = host.querySelector("[autofocus], input:not([type=hidden]), textarea, [tabindex='0'], button:not([disabled])");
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
    destroy() {
      cleanups.reverse().forEach((fn) => fn());
      for (const m of mounted.values()) m.stop();
      for (const d of Object.values(docks)) d.dock.destroy();
      for (const s of Object.values(splits)) s.destroy();
    },
  };
}
