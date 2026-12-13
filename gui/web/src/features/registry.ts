// Every feature module default-exports { id, panels, commands? }.
// id is a unique URL-safe string and the feature directory name. panels is a
// nonempty array of { title, slot, mount, id? }. slot is left, right, bottom,
// centre, under-centre, or debug. A single panel defaults to the feature id.
// Multiple panels supply distinct local ids, prefixed with the feature id.
// Optional badge(state) returns { text?: string, tone?: "info"|"warn"|"error"|"running" } or null.
// mount(el, app) populates its panel element and returns an unmount function
// that releases callbacks, subscriptions, observers and renderer resources.
// Optional commands(app) returns command descriptors for app.registerCommand.
// Commands tied to a mounted panel can register from mount and unregister on
// disposal. The shell owns shortcut handling. Features never import each other.
// main.ts supplies the full feature list, selects debug/solo and mounts the
// registry into the shell's slots. Solo mounts all panels from one feature.

import type { App, Panel, Snapshot } from "../panels.js";

type FeaturePanel = Omit<Panel, "id" | "feature"> & { id?: string };

type FeatureCommand = {
  id: string;
  title: string;
  group?: string;
  shortcut?: string;
  icon?: string;
  run: (state?: Snapshot) => unknown;
  enabled?: (state: Snapshot) => boolean;
};

export type Feature = {
  id: string;
  panels: FeaturePanel[];
  commands?: (app: App) => FeatureCommand[];
};

/** Validate and resolve panel ids without importing any concrete features. */
export function composeFeatures(features: Feature[]) {
  const ids = new Set<string>(),
    panelIds = new Set<string>();
  const panels: Panel[] = [];
  const slots = ["left", "right", "bottom", "centre", "under-centre", "debug"];
  for (const feature of features) {
    if (!feature.id || ids.has(feature.id) || !feature.panels?.length)
      throw new Error("Invalid feature: " + feature.id);
    ids.add(feature.id);
    for (const panel of feature.panels) {
      const id = panel.id ? feature.id + "-" + panel.id : feature.id;
      if (panelIds.has(id) || !slots.includes(panel.slot) || typeof panel.mount !== "function")
        throw new Error("Invalid feature panel: " + id);
      panelIds.add(id);
      panels.push({ ...panel, id, feature: feature.id });
    }
  }
  return {
    panels,
    registerCommands(app: App) {
      const register = (command: FeatureCommand) => app.registerCommand(command);
      const dispose = [
        ...engineeringCommands(app).map(register),
        ...features.flatMap((feature) => (feature.commands?.(app) ?? []).map(register)),
      ];
      return () => dispose.reverse().forEach((fn) => fn());
    },
  };
}

/** Shared engineering commands available independently of panel mounts. */
export function engineeringCommands(app) {
  const view = (id, title, run) => ({ id, title, group: "Results", run });
  return [
    view("diagram.toggle", "Toggle member diagrams", () =>
      app.setView({ diagram: { visible: !app.getState().view.diagram.visible } }),
    ),
    ...["N", "Vy", "Vz", "T", "My", "Mz"].map((component) =>
      view(`diagram.component.${component}`, `Member diagram ${component}`, () =>
        app.setView({ diagram: { component, visible: true } }),
      ),
    ),
    view("reactions.toggle", "Toggle support reactions", () =>
      app.setView({ reactions: { visible: !app.getState().view.reactions.visible } }),
    ),
    ...["result", "group", "type", "section", "material"].map((colorMode) =>
      view(`color-mode.${colorMode}`, `Color by ${colorMode}`, () => app.setView({ colorMode })),
    ),
    {
      ...view("cut.add-selection", "Add cut from selection", () => app.addCutFromSelection()),
      enabled: (state) => state.selection.elements.size > 0,
    },
    {
      ...view("group.create-selection", "Create group from selection", () => app.createGroup()),
      enabled: (state) => state.selection.elements.size + state.selection.nodes.size > 0,
    },
  ];
}
