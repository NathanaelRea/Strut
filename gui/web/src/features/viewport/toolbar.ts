// The strip above the viewport. Fit and the four standard views stay visible; the
// rest sits in labelled menus: View (other views, projection, view cube, display presets), Display
// (style, annotations, legend) and More (hide, isolate, export). Section cut and box
// select stay as toggles because they change how the viewport behaves. Every item
// names its keyboard shortcut; the shortcuts themselves are viewport commands.
import * as ui from "../../ui/index.js";

/**
 * @param {object} app
 * @param {{ run: (id: string) => void, local: { boxTool: boolean, animate: boolean }, presets: () => object[] }} ctx
 */
export function createViewportToolbar(app, ctx) {
  const run = (id) => () => ctx.run(id);
  const setView = (values) => app.setView(values);
  const onSelect = (item) => item.run?.();

  const fit = ui.createIconButton({
    icon: "fit",
    label: "Fit selection or everything",
    shortcut: "F",
    onClick: run("viewport.fit"),
  });
  const views = [
    ["front", "view-front", "Front view", "1"],
    ["right", "view-side", "Right view", "4"],
    ["top", "view-top", "Top view", "5"],
    ["iso", "cube", "Isometric view", "6"],
  ].map(([name, icon, label, key]) =>
    ui.createIconButton({ icon, label, shortcut: key, onClick: run("viewport.view." + name) }),
  );
  // The four common views; the View menu repeats them, so narrow panels drop this group.
  const viewGroup = ui.h(
    "span",
    { class: "vp-views", role: "group", "aria-label": "Standard views" },
    ...views.map((v) => v.el),
  );

  const menuButton = (label: string, title: string) =>
    ui.createMenuButton({ label, title, variant: "quiet", items: [], onSelect });
  const viewMenu = menuButton("View", "Other views, projection, view cube and display presets");
  const displayMenu = menuButton("Display", "Display style, labels, supports and legend");
  viewMenu.el.classList.add("vp-menu-button");
  displayMenu.el.classList.add("vp-menu-button");

  const solids = ui.createToggleButton({
    label: "Solid model",
    title: "Solid model",
    icon: "cube",
    onChange: (on) => setView({ solids: on }),
  });
  // Compact opacity control, shown only while solids are on. The slider is keyboard operable
  // (arrows/Page/Home/End) and reports a percentage; it drives app.setView({ solidOpacity }).
  const opacity = ui.createSlider({
    min: 0,
    max: 1,
    value: 1,
    step: 0.05,
    width: 72,
    showValue: true,
    label: "Solid opacity",
    format: (v) => Math.round(v * 100) + "%",
    onInput: (v) => setView({ solidOpacity: v }),
  });
  const opacityGroup = ui.h(
    "span",
    { class: "vp-opacity-controls", role: "group", "aria-label": "Solid opacity", hidden: true },
    ui.h(
      "span",
      { class: "vp-opacity-icon", title: "Solid opacity", "aria-hidden": "true" },
      ui.icon("contrast"),
    ),
    opacity.el,
  );
  // section cut: a toggle, then axis, position and side while it is on
  const sectionToggle = ui.createToggleButton({
    icon: "section",
    title: "Section cut",
    shortcut: "X",
    onChange: (on) => setView({ clip: { enabled: on, ...(on && ctx.clipDefault()) } }),
  });
  const axis = ui.createSegmented({
    label: "Cut axis",
    size: "sm",
    options: ["x", "y", "z"].map((a) => ({
      value: a,
      label: a.toUpperCase(),
      title: `Cut across ${a.toUpperCase()}`,
    })),
    onChange: (a) => setView({ clip: { axis: a, position: ctx.clipDefault(a).position } }),
  });
  const slider = ui.createSlider({
    min: 0,
    max: 1,
    value: 0.5,
    width: 96,
    showValue: true,
    label: "Cut position",
    onInput: (v) => setView({ clip: { position: v } }),
  });
  const flip = ui.createIconButton({
    icon: "arrow-up",
    label: "Keep the other side",
    size: "sm",
    onClick: () => setView({ clip: { flip: !app.getState().view.clip.flip } }),
  });
  const sectionGroup = ui.h(
    "span",
    { class: "vp-section-controls", role: "group", "aria-label": "Section cut settings" },
    axis.el,
    slider.el,
    flip.el,
  );

  const animate = ui.createToggleButton({
    icon: "modes",
    title: "Animate the mode shape",
    shortcut: "M",
    onChange: run("viewport.modeAnimation"),
  });
  const box = ui.createToggleButton({
    icon: "box-select",
    title: "Box select: drag a box (Ctrl+drag anytime; right to left also takes what it touches)",
    shortcut: "B",
    onChange: run("viewport.boxSelect"),
  });
  let moreItems = [];
  const moreMenu = ui.createMenu({ items: [], label: "More viewport actions", onSelect });
  const more = ui.createIconButton({
    icon: "more",
    label: "More viewport actions: hide, isolate, export",
    onClick: () =>
      moreMenu.isOpen()
        ? moreMenu.close()
        : (moreMenu.update({ items: moreItems }), moreMenu.open(more.el, "bottom-end")),
  });
  more.el.setAttribute("aria-haspopup", "menu");

  // No overflow popup: narrow panels hide the duplicated view icons and wrap the
  // section settings onto a second line (viewport.css).
  const bar = ui.createToolbar({
    label: "Viewport",
    items: [
      fit,
      viewGroup,
      viewMenu,
      displayMenu,
      solids,
      opacityGroup,
      { type: "separator" },
      sectionToggle,
      sectionGroup,
      { type: "spacer" },
      animate,
      box,
      more,
    ],
  });
  bar.el.classList.add("vp-toolbar");

  function sync(view, info) {
    const three = info.ndm === 3;
    const check = (id: string, label: string, key: string, extra = {}) => ({
      id,
      label,
      checked: !!view[key],
      run: () => setView({ [key]: !view[key] }),
      ...extra,
    });
    viewMenu.update({
      items: [
        { id: "fitAll", label: "Fit everything", shortcut: "Shift+F", run: run("viewport.fitAll") },
        { type: "separator" },
        { type: "heading", label: "Standard views" },
        { id: "front", label: "Front", shortcut: "1", run: run("viewport.view.front") },
        { id: "back", label: "Back", shortcut: "2", run: run("viewport.view.back") },
        { id: "left", label: "Left", shortcut: "3", run: run("viewport.view.left") },
        { id: "right", label: "Right", shortcut: "4", run: run("viewport.view.right") },
        { id: "top", label: "Top", shortcut: "5", run: run("viewport.view.top") },
        { id: "bottom", label: "Bottom", run: run("viewport.view.bottom") },
        { id: "iso", label: "Isometric", shortcut: "6", run: run("viewport.view.iso") },
        { type: "separator" },
        { type: "heading", label: "Projection" },
        ...[
          ["perspective", "Perspective"],
          ["orthographic", "Orthographic"],
        ].map(([value, label]) => ({
          id: value,
          label,
          shortcut: "P",
          checked: view.projection === value,
          disabled: !three,
          run: () => setView({ projection: value }),
        })),
        { type: "separator" },
        check("triad", "View cube and axes", "triad"),
        { type: "separator" },
        ...ctx.presets(),
      ],
    });
    displayMenu.update({
      items: [
        { type: "heading", label: "Style" },
        ...[
          ["wireframe", "Wireframe"],
          ["shaded", "Shaded"],
          ["both", "Shaded with outlines"],
        ].map(([value, label]) => ({
          id: value,
          label,
          shortcut: "W",
          checked: view.style === value,
          run: () => setView({ style: value }),
        })),
        { type: "separator" },
        {
          id: "colour",
          label: "Colour by",
          items: Object.entries({
            result: "Default",
            type: "Element type",
            group: "Group",
            section: "Section",
            material: "Material",
          }).map(([id, label]) => ({
            id: "colour-" + id,
            label,
            checked: view.colorMode === id && !view.viewportScalar,
            run: () => setView({ colorMode: id, viewportScalar: null }),
          })),
        },
        { type: "heading", label: "Show" },
        check("nodes", "Node dots", "nodes"),
        check("nodeLabels", "Node tags", "nodeLabels", { shortcut: "N", detail: "When few enough to read" }),
        check("elementLabels", "Element tags", "elementLabels", {
          shortcut: "Shift+N",
          detail: "When few enough to read",
        }),
        check("supports", "Supports", "supports", { detail: "Fixed, pinned, roller" }),
        check("masses", "Nodal masses", "masses", { disabled: !info.hasMasses }),
        check("constraints", "Constraints", "constraints", {
          detail: "Diaphragms and links",
          disabled: !info.hasConstraints,
        }),
        check("undeformed", "Undeformed shape", "undeformed", { shortcut: "U" }),
        { type: "separator" },
        check("legend", "Legend", "legend"),
      ],
    });
    const c = view.clip;
    solids.update({
      pressed: !!info.solids,
      disabled: !!info.solidsBlocked,
      title:
        info.solidsBlocked ||
        "Show section profiles and wall thickness. Members without profiles remain lines.",
    });
    // Opacity rides alongside the toggle: present only while solids are actually drawn.
    opacityGroup.hidden = !info.solids;
    if (info.solids) opacity.update({ value: view.solidOpacity ?? 1 });
    sectionToggle.update({ pressed: !!c.enabled, disabled: !info.ndm });
    sectionGroup.hidden = !c.enabled;
    if (c.enabled && info.bounds) {
      const k = { x: 0, y: 1, z: 2 }[c.axis] ?? 2;
      const lo = info.bounds.min[k],
        hi = info.bounds.max[k];
      axis.update({ value: c.axis });
      slider.update({
        min: lo,
        max: hi > lo ? hi : lo + 1,
        value: c.position,
        step: (hi - lo) / 200 || 0.01,
        format: (v) => ui.formatNumber(v, { digits: view.digits }),
      });
      flip.update({
        icon: c.flip ? "arrow-down" : "arrow-up",
        label: c.flip ? "Keep the side below the cut" : "Keep the side above the cut",
      });
    }
    animate.el.hidden = !info.mode;
    animate.update({ pressed: ctx.local.animate });
    box.update({ pressed: ctx.local.boxTool });
    moreItems = [
      {
        id: "hide",
        label: "Hide selection",
        shortcut: "H",
        disabled: !info.selection,
        run: run("viewport.hideSelection"),
      },
      {
        id: "isolate",
        label: "Isolate selection",
        shortcut: "I",
        disabled: !info.selection,
        run: run("viewport.isolateSelection"),
      },
      {
        id: "show",
        label: "Show everything",
        shortcut: "Alt+H",
        disabled: !info.filtered,
        run: run("viewport.showAll"),
      },
      { type: "separator" },
      { id: "png", label: "Export view as PNG", icon: "camera", run: run("viewport.exportPNG") },
    ];
  }

  return {
    el: bar.el,
    sync,
    destroy: () => (
      moreMenu.destroy(),
      viewMenu.destroy(),
      displayMenu.destroy(),
      opacity.destroy(),
      bar.destroy?.()
    ),
  };
}
