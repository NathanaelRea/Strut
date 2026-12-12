// createDataGrid columns accept caption (second header line) and tip (full hover text).
// notRecorded(reason = "Not recorded") returns an em dash with a tooltip and accessible label.
import { h } from "./dom.js";
export function notRecorded(reason = "Not recorded") {
  return h("span", { title: reason, "aria-label": reason }, "—");
}
// formatUnit("moment", {force:"kN", length:"m"}) → kN·m; a missing length gives kN × length.
// Quantities: force, length, time, mass, moment, stress, forcePerLength, curvature, rotation, acceleration.
// formatNumber(value, {ref}) and fixedFormatter({ref}) share precision and relative noise handling.
// displayValue(value, ref) applies the same noise floor before choosing a governing value.
// createDockMaximize({label, maximized, onClick}) returns a control with setMaximized(boolean).
import { createIconButton } from "./controls.js";
export function createDockMaximize({
  label = "dock",
  maximized = false,
  onClick,
}: {
  label?: string;
  maximized?: boolean;
  onClick?: (e: MouseEvent) => void;
}) {
  const button = createIconButton({ icon: "maximize", size: "sm", onClick });
  const setMaximized = (on: boolean) =>
    button.update({
      pressed: on,
      label: (on ? "Restore " : "Maximise ") + label,
      icon: on ? "panel-bottom" : "maximize",
    });
  setMaximized(maximized);
  return { ...button, setMaximized };
}
// Engineering charts use createChart({mode:"diagram"|"xy"|"profile", series, ...}).
// diagram: x = distance, y = value, baseline defaults to 0, optional min/max arrays.
// xy: preserve sample order, setCursor(sampleIndex), equalAxes:true for equal units per pixel.
// profile: x = value, y = height, min/max are x bounds per level, setCursor(height).
// createSwatchLegend({items:[{id,label,color,visible}],onVisibility(id,visible)}).
export { createSwatchLegend } from "./swatches.js";
// Strut UI kit: the single import point. DOM only: no app state, no fetch, imports only ui/.
// Showcase and test bench: web/kit.html. Styles: link styles/tokens.css then styles/ui/index.css.
//
// createToolbar({ items: [{ node: fitButton, priority: 10 }, ...] }): lower numbers move
// into More first; bare nodes stay visible. The menu hosts the original controls.
// longText(text: string) returns a two-line span with the full text on hover.
// revealPanel(app, slot, panelId, target?) opens the dock and focuses target (selector or node).
// Use proportional tabular figures throughout. Reserve monospace for Tcl, code and logs.
// formatNumber(value, { digits }) uses significant digits; fixedFormatter({ ref, digits })
// pads the column and suppresses numerical noise against its maximum. Both use the view precision.
// ── Conventions ─────────────────────────────────────────────────────────────────────────────
// * Every component is a factory: createX(props) -> { el, update(patch), destroy(), ...extras }.
//   update() merges a partial props object and re-renders. Append `el` wherever you like.
// * onChange(value) fires on a committed change (Enter, blur, pick, drag end).
//   onInput(value) fires while a value is live (typing, scrubbing, dragging).
// * Slots that take content accept a Node, a string, or a kit component (anything with .el).
// * Every class the kit emits starts with "ui-". Feature CSS may lay out kit elements but
//   should not restyle their insides; ask for a variant instead.
// * Sizes: rows and controls are 24 px (--row, --ctl); "sm" is 20 px, "lg" is 28 px.
// * Status words: "running" | "completed" | "failed" | "cancelled" | "warning" | "info" | "pending".
//   They always render as a mark plus a word; never use colour alone.
// * Numbers: format with formatNumber / fixedFormatter / formatInt; the kit renders tabular figures.
//
// ── Usage, one example per component ────────────────────────────────────────────────────────
//   import * as ui from "../../ui/index.js";
//
// Layout
//   const split = ui.createSplitPane({ direction: "horizontal", fixed: "start", size: 280, min: 180,
//     max: 0.5, collapsible: true, rail: { title: "Model", icon: "tree" }, start: left, end: centre,
//     onChange: ({ size, collapsed }) => prefs.save({ size, collapsed }) });
//   const dock = ui.createDock({ tabs: [{ id: "console", title: "Console", icon: "terminal", content: logEl,
//     actions: [ui.createIconButton({ icon: "download", label: "Save log" })] },
//     { id: "plots", title: "Plots", icon: "chart", closable: true, badge: 3, content: () => makePlots() }],
//     active: "console", onActivate: (id) => {}, onClose: (id) => {} });
//   ui.setPanelActions(panelEl, [exportBtn]);  // a docked panel's own actions, shown on its tab strip
//   const bar = ui.createToolbar({ size: "lg", items: [runBtn, { type: "separator" }, fitBtn, { type: "spacer" }, search] });
//   const status = ui.createStatusBar({ left: [{ id: "run", tone: "running", text: "analyze #2 · step 412 / 1,000" }],
//     right: [{ id: "units", text: "kN, m, s", onClick: openUnits }] });  status.set("run", { text: "..." });
//   const head = ui.createPanelHeader({ title: "Model", meta: "27,220 nodes", actions: [collapseBtn] });
//
// Controls
//   ui.createButton({ label: "Run", icon: "play", variant: "primary", shortcut: "Mod+Enter", onClick });
//   ui.createButton({ label: "Cancel", icon: "stop", variant: "danger", busy: false });
//   ui.createIconButton({ icon: "fit", label: "Fit view", shortcut: "F", onClick });   // label = tooltip
//   ui.createToggleButton({ icon: "labels", title: "Node labels", pressed: false, onChange: (on) => {} });
//   ui.createSegmented({ options: [{ value: "wire", label: "Wire" }, { value: "shaded", label: "Shaded" }],
//     value: "wire", onChange: (v) => {} });
//   ui.createCheckbox({ label: "Undeformed", checked: true, onChange });  ui.createSwitch({ label: "Follow live" });
//   ui.createSelect({ options: [{ value: "mag", label: "|u|" }, { value: "ux", label: "ux" }], value: "mag", onChange });
//   ui.createMenuButton({ label: "Export", icon: "download", items: [{ id: "csv", label: "CSV", shortcut: "Mod+E" }], onSelect });
//   ui.showContextMenu(event, [{ id: "hide", label: "Hide", icon: "eye-off", shortcut: "H" }, { type: "separator" },
//     { id: "iso", label: "Isolate", items: [{ id: "iso-sel", label: "Selection" }] }], (item) => {});
//   ui.createTextField({ value: "", placeholder: "Path", icon: "folder", mono: true, onChange });
//   ui.createSearchField({ placeholder: "Find by tag", count: "3 of 128", shortcut: "Mod+F", onInput, onNext, onPrev });
//   ui.createNumberField({ value: 0.005, min: 0, step: 0.001, prefix: "dt", unit: "s", onInput, onChange });
//   ui.createSlider({ min: 0.25, max: 16, value: 1, log: true, ticks: [0.25, 1, 4, 16], tickLabels: true, onInput });
//   ui.setTip(el, "Fit view", "F");  // or data-tip="..." data-tip-kbd="F" on any element
//   ui.createKbd({ keys: "Mod+K" });  ui.createSpinner({ size: 12 });
//
// Data
//   const tree = ui.createTree({ roots, expanded: ["elements"], multi: true,
//     trailing: (n) => [{ id: "vis", icon: n.hidden ? "eye-off" : "eye", label: "Show or hide", always: n.hidden }],
//     onSelect: (ids) => {}, onAction: (id, node) => {}, onContextMenu: (node, ev) => {} });
//   tree.reveal(1656);
//   // Model-linked lists: linked: true marks the shared selection and hover with the viewport's colours;
//   // onHover(node) reports hover, update({ hovered: id }) shows hover from elsewhere, tooltip(node) per row.
//   const grid = ui.createDataGrid({ rows, rowKey: (r) => r.tag, columns: [
//     { key: "tag", title: "Node", width: 72, numeric: "int" },
//     { key: "ux", title: "ux", unit: "m", width: 96, numeric: true, format: ui.fixedFormatter({ digits: 4, ref: peak }) }],
//     onSelect: (keys) => {}, onSort: (sort) => {} });
//   grid.scrollToRow(1656);
//   // linked, onHover(row), update({ hovered: key }); select(keys, { cursor: key }) moves the keyboard
//   // cursor and Shift anchor; setAnchor(key); column.tone(value, row) -> "failed"|"warning"|... per cell.
//   ui.createPropertyGrid({ sections: [{ id: "node", title: "Node 1656", columns: ["x", "y", "z"], rows: [
//     { label: "Coordinates", value: [10, 10, 45], unit: "m" }, { label: "Peak |u|", value: 0.08743, unit: "m" },
//     { label: "Mass", na: true, title: "Not available with this engine" }] }] });   // na: muted "not available"
//   ui.createVirtualList({ count: 20000, rowHeight: 20, renderRow: (row, i) => { row.textContent = lines[i]; } });
//
// Feedback
//   ui.createProgressBar({ value: 0.41, label: "analyze #2 · Newton", detail: "412 / 1,000 · 38.2 steps/s · 15 s left" });
//   ui.createTag({ status: "cancelled", text: "Cancelled · partial" });  ui.createBadge({ text: "3" });
//   ui.showToast({ tone: "completed", title: "Run completed", message: "1,000 steps in 26.2 s" });
//   ui.createDialog({ title: "Discard edits?", body: "...", actions: [{ label: "Cancel" },
//     { label: "Discard", variant: "danger", autofocus: true, onClick: (close) => { discard(); close(); } }] }).open();
//   ui.createEmptyState({ icon: "chart", title: "No node selected", help: "Click a node in the viewport to plot its history.",
//     action: { label: "Select node 1", onClick } });
//   ui.createBanner({ tone: "failed", title: "analyze failed at step 213", message: "Newton did not converge",
//     details: engineStderr, actions: [{ label: "Open script", onClick }] });
//   ui.createSkeleton({ rows: 8 });
//   const palette = ui.createCommandPalette({ commands: [{ id: "run", title: "Run analysis", group: "Run",
//     shortcut: "Mod+Enter", icon: "play" }], onRun: (cmd) => {} });  palette.open();
//   // A picker with its own ranking: rank(query, items) -> [{ head } | { cmd: { id, title, detail, tip }, indices }],
//   // plus icon, label, runLabel, emptyText(q), countText(q, n, total).
//
// Visualisation
//   const tl = ui.createTimeline({ start: 0, end: 20, value: 0, unit: "s",
//     segments: [{ start: 0, end: 1, label: "analyze #1 · gravity" }, { start: 1, end: 20, label: "analyze #2" }],
//     buffered: [[0, 12.4]], liveAt: 12.4, onInput: (t) => store.setTime(t) });   tl.setValue(t) // per frame
//   // ticks: [{ at, label, major }] draws your own axis (false: none); onKeyDown(e) -> true replaces the keys.
//   const chart = ui.createChart({ series: [{ id: "ux", name: "ux", x: times, y: ux }], xLabel: "t", xUnit: "s",
//     yLabel: "Displacement", yUnit: "m", onCursor: (t, phase) => store.setTime(t) });
//   chart.setCursor(t);  // per frame, cheap
//   chart.update({ markers: [{ x: 4.2, y: 0.087, color, dir: "up", label: "0.087" }] });  // peak marks
//   // Stacked charts: xTickLabels: false on all but the last; minLeft from the widest onLayout().natural.
//   ui.h("div", { class: "ui-overlay" }, "...");  // a readout floating over the viewport (legend, chip)
//   await chart.exportPNG("node-1656.png");
//
// Helpers
//   ui.formatNumber(0.019897) -> "0.01990";  ui.formatNumber(1.9897e-5) -> "1.990e-05";  ui.formatInt(27220) -> "27,220"
//   ui.fixedFormatter({ digits: 4, ref: 0.0874 })(-0.003912) -> "-0.003912" padded to a constant width
//   ui.formatDuration(7254) -> "7.25 s";  ui.niceTicks(0, 0.087, 6)
//   ui.matchShortcut(ev, "Mod+K");  ui.formatShortcut("Mod+Enter");  ui.bindShortcuts(window, [{ keys: "F", run }])
//   ui.fuzzyFilter(items, "dbc", (x) => x.name);  ui.download("nodes.csv", ui.toCSV(rows, columns))
//   ui.h("div", { class: "x", onClick }, child);  ui.icon("play");  ui.copyText("0.019897")

export {
  h,
  cx,
  clear,
  listen,
  disposer,
  uid,
  clamp,
  cssVar,
  onThemeChange,
  layer,
  place,
  highlight,
  copyText,
  drag,
} from "./dom.js";
export {
  formatUnit,
  displayValue,
  setFormatDigits,
  formatNumber,
  fixedFormatter,
  formatInt,
  formatDuration,
  formatRate,
  formatBytes,
  niceTicks,
  tickFormatter,
} from "./format.js";
export {
  IS_MAC,
  parseShortcut,
  matchShortcut,
  shortcutKeys,
  formatShortcut,
  isTypingTarget,
  bindShortcuts,
} from "./keys.js";
export { fuzzyMatch, fuzzyFilter, toCSV, download } from "./text.js";
export { icon, ICONS, iconNames } from "./icons.js";
export {
  createButton,
  createIconButton,
  createToggleButton,
  createSegmented,
  createCheckbox,
  createSwitch,
  createKbd,
  createSpinner,
  createTooltip,
  setTip,
} from "./controls.js";
export {
  createTextField,
  createSearchField,
  createNumberField,
  createSelect,
  createSlider,
} from "./fields.js";
export { createMenu, createMenuButton, showContextMenu } from "./menu.js";
export {
  createSplitPane,
  createDock,
  setPanelActions,
  createToolbar,
  createStatusBar,
  createPanelHeader,
  nodeOf,
} from "./layout.js";
export { createVirtualList } from "./vlist.js";
export { createTree } from "./tree.js";
export { createDataGrid } from "./grid.js";
export { createPropertyGrid } from "./propgrid.js";
export {
  STATUS,
  createProgressBar,
  createBadge,
  createTag,
  createBanner,
  createEmptyState,
  createSkeleton,
  showToast,
} from "./feedback.js";
export { createDialog, createCommandPalette } from "./dialog.js";
export { createTimeline } from "./timeline.js";
export { createChart, valueAt } from "./chart.js";

export function longText(text: string) {
  const span = document.createElement("span");
  span.className = "ui-long-text";
  span.textContent = span.title = text;
  return span;
}

interface PanelLayoutHost {
  setLayout(layout: {
    maximized: boolean;
    maximizedDock: null;
    tabs: Record<string, string>;
    collapsed: Record<string, boolean>;
  }): void;
}

export function revealPanel(
  app: PanelLayoutHost,
  slot: string,
  panelId: string,
  target?: string | HTMLElement,
) {
  app.setLayout({
    maximized: false,
    maximizedDock: null,
    tabs: { [slot]: panelId },
    collapsed: { [slot]: false },
  });
  requestAnimationFrame(() => {
    const host = document.getElementById(panelId);
    const el = typeof target === "string" ? host?.querySelector<HTMLElement>(target) : target;
    (el ?? host)?.focus({ preventScroll: true });
    el?.scrollIntoView({ block: "nearest" });
  });
}

export { chooseScriptRoot } from "./script-root.js";
