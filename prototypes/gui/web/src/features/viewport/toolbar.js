// The strip above the viewport: views, projection, style, display toggles,
// section cut, box select and export. Built from the kit; reflects state.view.
import * as ui from "../../ui/index.js";

/**
 * @param {object} app
 * @param {{ run: (id: string) => void, local: { boxTool: boolean, animate: boolean } }} ctx
 */
export function createViewportToolbar(app, ctx) {
  const run = (id) => () => ctx.run(id);
  const setView = (values) => app.setView(values);

  const fit = ui.createIconButton({ icon: "fit", label: "Fit selection or everything", shortcut: "F", onClick: run("viewport.fit") });
  const views = [
    ["front", "view-front", "Front view", "1"],
    ["right", "view-side", "Right view", "4"],
    ["top", "view-top", "Top view", "5"],
    ["iso", "cube", "Isometric view", "6"],
  ].map(([name, icon, label, key]) => ui.createIconButton({ icon, label, shortcut: key, onClick: run("viewport.view." + name) }));

  const projection = ui.createSegmented({
    label: "Projection",
    size: "sm",
    options: [
      { value: "perspective", label: "Persp", title: "Perspective (P)" },
      { value: "orthographic", label: "Ortho", title: "Orthographic (P)" },
    ],
    onChange: (projection) => setView({ projection }),
  });
  const style = ui.createSegmented({
    label: "Display style",
    size: "sm",
    options: [
      { value: "wireframe", label: "Wire", title: "Wireframe (W cycles)" },
      { value: "shaded", label: "Shaded", title: "Shaded faces, no outlines (W cycles)" },
      { value: "both", label: "Both", title: "Shaded faces with outlines (W cycles)" },
    ],
    onChange: (style) => setView({ style }),
  });

  const toggle = (key, icon, title, shortcut) => {
    const t = ui.createToggleButton({ icon, title, shortcut, onChange: (on) => setView({ [key]: on }) });
    t.key = key;
    return t;
  };
  const toggles = [
    toggle("nodes", "node", "Node dots"),
    toggle("nodeLabels", "labels", "Node tags (when few enough to read)", "N"),
    toggle("elementLabels", "tag", "Element tags (when few enough to read)", "Shift+N"),
    toggle("supports", "support", "Supports by fixity: fixed, pinned, roller"),
    toggle("masses", "mass", "Nodal masses"),
    toggle("constraints", "constraint", "Constraints: rigid diaphragms and links"),
    toggle("undeformed", "deform", "Undeformed shape under the deformed one", "U"),
  ];

  // section cut: a toggle, then axis, position and side while it is on
  const sectionToggle = ui.createToggleButton({ icon: "section", title: "Section cut", shortcut: "X",
    onChange: (on) => setView({ clip: { enabled: on, ...(on && ctx.clipDefault()) } }) });
  const axis = ui.createSegmented({ label: "Cut axis", size: "sm",
    options: ["x", "y", "z"].map((a) => ({ value: a, label: a.toUpperCase(), title: `Cut across ${a.toUpperCase()}` })),
    onChange: (a) => setView({ clip: { axis: a, position: ctx.clipDefault(a).position } }) });
  const slider = ui.createSlider({ min: 0, max: 1, value: 0.5, width: 96, showValue: true, label: "Cut position",
    onInput: (v) => setView({ clip: { position: v } }) });
  const flip = ui.createIconButton({ icon: "arrow-up", label: "Keep the other side", size: "sm",
    onClick: () => setView({ clip: { flip: !app.getState().view.clip.flip } }) });
  const sectionGroup = ui.h("span", { class: "vp-section-controls" }, axis.el, slider.el, flip.el);

  const animate = ui.createToggleButton({ icon: "modes", title: "Animate the mode shape", shortcut: "M",
    onChange: run("viewport.modeAnimation") });
  const box = ui.createToggleButton({ icon: "box-select", title: "Box select: drag a box (Ctrl+drag anytime; right to left also takes what it touches)",
    shortcut: "B", onChange: run("viewport.boxSelect") });
  let moreItems = [];
  const moreMenu = ui.createMenu({ items: [], onSelect: (item) => item.run?.() });
  const more = ui.createIconButton({ icon: "more", label: "More views and display options",
    onClick: () => (moreMenu.isOpen() ? moreMenu.close() : (moreMenu.update({ items: moreItems }), moreMenu.open(more.el, "bottom-end"))) });
  const shot = ui.createIconButton({ icon: "camera", label: "Export the view as PNG", onClick: run("viewport.exportPNG") });

  const bar = ui.createToolbar({
    label: "Viewport",
    items: [fit, { type: "separator" }, ...views, { type: "separator" }, projection, style, { type: "separator" },
      ...toggles, { type: "separator" }, sectionToggle, sectionGroup, { type: "spacer" }, animate, box, shot, more].map((node, i) =>
        node.type || node === fit || node === more ? node : { node, priority: node === shot ? 10 : i }),
  });
  bar.el.classList.add("vp-toolbar");

  function sync(view, info) {
    projection.update({ value: view.projection, disabled: info.ndm !== 3 });
    style.update({ value: view.style });
    for (const t of toggles) t.update({ pressed: !!view[t.key], disabled: t.key === "masses" && !info.hasMasses ||
      t.key === "constraints" && !info.hasConstraints });
    const c = view.clip;
    sectionToggle.update({ pressed: !!c.enabled, disabled: !info.ndm });
    sectionGroup.hidden = !c.enabled;
    if (c.enabled && info.bounds) {
      const k = { x: 0, y: 1, z: 2 }[c.axis] ?? 2;
      const lo = info.bounds.min[k], hi = info.bounds.max[k];
      axis.update({ value: c.axis });
      slider.update({ min: lo, max: hi > lo ? hi : lo + 1, value: c.position, step: (hi - lo) / 200 || 0.01,
        format: (v) => ui.formatNumber(v, { digits: view.digits }) });
      flip.update({ icon: c.flip ? "arrow-down" : "arrow-up", label: c.flip ? "Keep the side below the cut" : "Keep the side above the cut" });
    }
    animate.el.style.display = info.mode ? "" : "none";
    animate.update({ pressed: ctx.local.animate });
    box.update({ pressed: ctx.local.boxTool });
    moreItems = ([
      { id: "legend", label: "Legend", checked: view.legend, run: () => setView({ legend: !view.legend }) },
      { id: "triad", label: "View cube and axes", checked: view.triad, run: () => setView({ triad: !view.triad }) },
      { type: "separator" },
      { id: "fitAll", label: "Fit everything", shortcut: "Shift+F", run: run("viewport.fitAll") },
      { id: "bottom", label: "Bottom view", run: run("viewport.view.bottom") },
      { id: "back", label: "Back view", shortcut: "2", run: run("viewport.view.back") },
      { id: "left", label: "Left view", shortcut: "3", run: run("viewport.view.left") },
      { type: "separator" },
      { id: "hide", label: "Hide selection", shortcut: "H", disabled: !info.selection, run: run("viewport.hideSelection") },
      { id: "isolate", label: "Isolate selection", shortcut: "I", disabled: !info.selection, run: run("viewport.isolateSelection") },
      { id: "show", label: "Show everything", shortcut: "Alt+H", disabled: !info.filtered, run: run("viewport.showAll") },
    ]);
  }

  return { el: bar.el, sync, destroy: () => (moreMenu.destroy(), bar.destroy?.()) };
}
