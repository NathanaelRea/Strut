// Display presets: named looks for the viewport, kept apart from the workspace layout.
// A preset holds display settings (style, overlays, colouring, contour, scales, section cut)
// and the camera. Applying one goes through app.setView only, so selection, hidden or isolated
// elements, the result source, units and capture settings stay as they are.
// The camera restores exactly on the model it was saved on; on another model a preset keeps
// its viewing direction and refits, and a section cut keeps its axis but recentres.
import * as ui from "../../ui/index.js";

const KEY = "strut.gui.displayPresets.v1";
/** View settings a preset owns. Everything else in state.view stays untouched. */
const DISPLAY = [
  "style",
  "solids",
  "solidOpacity",
  "nodes",
  "nodeLabels",
  "elementLabels",
  "supports",
  "masses",
  "constraints",
  "undeformed",
  "legend",
  "triad",
  "projection",
  "colorBy",
  "colorMode",
  "viewportScalar",
  "elementScalar",
  "deformation",
  "legendRange",
  "diagram",
  "reactions",
  "clip",
] as const;

type Camera = { az: number; el: number; target: number[]; zoom: number };
type Preset = {
  name: string;
  display: Record<string, unknown>;
  camera?: Camera | string;
  model?: string | null;
};
interface PresetRenderer {
  view(name: string, opt?: { animate?: boolean }): void;
  fit(preset?: string, opt?: { animate?: boolean }): void;
  camera?(): Camera;
  setCamera?(c: { position?: number[]; target?: number[]; zoom?: number }): void;
}

const plain = { nodeLabels: false, elementLabels: false, clip: { enabled: false } };
const contour = { colorMode: "result", viewportScalar: null };
/** Built-in looks. They set the camera by standard view name, so they suit any model. */
export const BUILT_IN: readonly Preset[] = [
  {
    name: "Model check",
    camera: "iso",
    display: {
      ...plain,
      style: "both",
      nodes: true,
      supports: true,
      masses: true,
      constraints: true,
      colorMode: "type",
      viewportScalar: null,
      diagram: { visible: false },
      reactions: { visible: false },
    },
  },
  {
    name: "Deformed shape",
    camera: "iso",
    display: {
      ...plain,
      ...contour,
      style: "both",
      nodes: false,
      undeformed: true,
      legend: true,
      colorBy: "magnitude",
      deformation: { mode: "auto" },
      legendRange: { mode: "run" },
      diagram: { visible: false },
      reactions: { visible: false },
    },
  },
  {
    name: "Bending moment elevation",
    camera: "front",
    display: {
      ...plain,
      ...contour,
      style: "wireframe",
      projection: "orthographic",
      diagram: { visible: true, component: "Mz", scale: { mode: "auto" } },
      reactions: { visible: true },
    },
  },
  {
    name: "Plan",
    camera: "top",
    display: { ...plain, style: "both", projection: "orthographic", supports: true, triad: true },
  },
];

function load(storage: Storage | null, key: string): Preset[] {
  try {
    const list = JSON.parse(storage?.getItem(key) ?? "[]");
    return Array.isArray(list) ? list.filter((p) => typeof p?.name === "string" && p.display) : [];
  } catch {
    return [];
  }
}

export function createDisplayPresets(
  app,
  renderer: PresetRenderer,
  clipDefault: (axis?: string) => { position: number },
) {
  const mock = new URLSearchParams(location.search).get("api") === "mock";
  const key = (mock ? "mock." : "") + KEY;
  let storage: Storage | null = null;
  try {
    storage = localStorage;
  } catch {
    /* presets last only for this page */
  }
  let saved = load(storage, key);
  let raf = 0;
  const changed = new Set<() => void>();
  function store(next: Preset[]) {
    saved = next;
    try {
      storage?.setItem(key, JSON.stringify(saved));
    } catch {
      /* optional */
    }
    changed.forEach((fn) => fn());
  }
  const modelId = () => app.getState().model?.modelId ?? null;

  function capture(name: string): Preset {
    const view = app.getState().view;
    const display = Object.fromEntries(DISPLAY.map((k) => [k, structuredClone(view[k])]));
    const c = renderer.camera?.();
    return {
      name,
      display,
      model: modelId(),
      ...(c && { camera: { az: c.az, el: c.el, target: [...c.target], zoom: c.zoom } }),
    };
  }

  function apply(preset: Preset) {
    const same = !!preset.model && preset.model === modelId();
    const display = { ...preset.display };
    const clip = display.clip as { enabled?: boolean; axis?: string } | undefined;
    if (clip?.enabled && !same) display.clip = { ...clip, ...clipDefault(clip.axis) };
    app.setView(display);
    // Projection reaches the renderer with the next paint; move the camera after it.
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => moveCamera(preset.camera, same));
  }
  function moveCamera(c: Preset["camera"], same: boolean) {
    if (typeof c === "string") return renderer.view(c);
    if (!c || !renderer.setCamera) return;
    const dir = [Math.sin(c.az) * Math.cos(c.el), -Math.cos(c.az) * Math.cos(c.el), Math.sin(c.el)];
    const target = same ? c.target : (renderer.camera?.().target ?? c.target);
    // Aim about the origin first: offsetting by the target loses the direction near the poles.
    renderer.setCamera({ position: dir, target: [0, 0, 0] });
    renderer.setCamera({ target, ...(same && { zoom: c.zoom }) });
    if (!same) renderer.fit(undefined, { animate: false });
  }

  function save() {
    let name = "";
    const field = ui.createTextField({
      label: "Preset name",
      placeholder: "Name",
      onInput: (v) => (name = v.trim()),
    });
    const commit = (close) => {
      if (!name) return field.focus();
      store([...saved.filter((p) => p.name !== name), capture(name)]);
      close();
      ui.showToast({ tone: "completed", title: "Display preset saved", message: name });
    };
    field.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") (e.preventDefault(), commit(() => dialog.close()));
    });
    const dialog = ui.createDialog({
      title: "Save display preset",
      body: ui.h(
        "div",
        { class: "vp-preset-form" },
        ui.h(
          "p",
          null,
          "Saves the camera, overlays, colours, contour and scales. A preset with the same name is replaced.",
        ),
        field.el,
      ),
      actions: [{ label: "Cancel" }, { label: "Save", variant: "primary", onClick: commit }],
      onClose: () => dialog.destroy(),
    });
    dialog.open();
    field.focus();
  }
  const remove = (name: string) => store(saved.filter((p) => p.name !== name));

  /** View menu items: built-in presets, saved presets, save and delete. */
  function menuItems() {
    const item = (p: Preset, prefix: string) => ({ id: prefix + p.name, label: p.name, run: () => apply(p) });
    return [
      { type: "heading", label: "Display presets" },
      ...BUILT_IN.map((p) => item(p, "preset-builtin-")),
      ...(saved.length ? [{ type: "separator" }] : []),
      ...saved.map((p) => item(p, "preset-")),
      { id: "preset-save", label: "Save display preset…", run: save },
      {
        id: "preset-delete",
        label: "Delete display preset",
        disabled: !saved.length,
        items: saved.map((p) => ({
          id: "preset-delete-" + p.name,
          label: p.name,
          danger: true,
          run: () => remove(p.name),
        })),
      },
    ];
  }

  return {
    menuItems,
    save,
    apply,
    onChange: (fn: () => void) => (changed.add(fn), () => changed.delete(fn)),
    destroy: () => (cancelAnimationFrame(raf), changed.clear()),
  };
}
