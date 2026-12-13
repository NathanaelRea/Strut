// Workspace arrangement: which dock panels are shown, where they sit and in what order.
// Pure data and functions, no DOM. The shell reads and writes it through app.setLayout, so it
// persists with the rest of the layout under layout.workspace.
//
// A panel is shown when it is pinned, when the user showed it in the current preset, or when
// the preset recommends it and the user has not hidden it there. Show and hide are remembered
// per preset; pins, docks and order apply in every preset. A model can carry its own
// arrangement, which replaces the shared one while that model is open.

export type DockSlot = "left" | "right" | "bottom";
export const DOCK_SLOTS: DockSlot[] = ["left", "right", "bottom"];

export const PRESETS = [
  { id: "automatic", label: "Automatic", help: "Follows the open model and its results" },
  { id: "general", label: "General", help: "Model tree, inspector, console and plots" },
  { id: "building", label: "Building", help: "Storeys, drifts, modes and member forces" },
  { id: "bridge", label: "Bridge", help: "Members, response histories and tables" },
  { id: "geotechnical", label: "Geotechnical", help: "Response histories, materials and tables" },
  { id: "component", label: "Component", help: "Member and section response in detail" },
] as const;
export type PresetId = (typeof PRESETS)[number]["id"];
export const isPreset = (value: unknown): value is PresetId => PRESETS.some((p) => p.id === value);

export interface Arrangement {
  preset: PresetId;
  /** Per preset: panel id -> true (shown) or false (hidden). */
  choices: Partial<Record<PresetId, Record<string, boolean>>>;
  /** Shown in every preset. */
  pinned: string[];
  /** Dock for panels moved away from their feature's dock. */
  slots: Record<string, DockSlot>;
  /** Tab order per dock; panels missing from a list follow it in their default order. */
  order: Partial<Record<DockSlot, string[]>>;
}

/** Dock sizes and tabs kept with a named workspace. */
export interface WorkspaceGeometry {
  sizes?: Record<string, number>;
  collapsed?: Record<string, boolean | null>;
  tabs?: Record<string, string>;
}
export interface SavedWorkspace extends Arrangement {
  name: string;
  geometry: WorkspaceGeometry;
}

export interface WorkspaceState {
  /** The shared arrangement, used for every model without its own. */
  current: Arrangement;
  /** Named workspaces, keyed by name. */
  saved: Record<string, SavedWorkspace>;
  /** Arrangements kept for one model, keyed by script path. */
  models: Record<string, Arrangement>;
  /** The named workspace last applied, cleared when the arrangement changes. */
  active: string | null;
}

export interface DockPanel {
  id: string;
  /** The dock the feature declares (debug panels arrive as bottom). */
  slot: DockSlot;
}

export const emptyArrangement = (preset: PresetId = "automatic"): Arrangement => ({
  preset,
  choices: {},
  pinned: [],
  slots: {},
  order: {},
});
export const emptyWorkspace = (): WorkspaceState => ({
  current: emptyArrangement(),
  saved: {},
  models: {},
  active: null,
});

const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
const strings = (value: unknown) =>
  Array.isArray(value) ? [...new Set(value.filter((v): v is string => typeof v === "string"))] : [];
const isSlot = (value: unknown): value is DockSlot => DOCK_SLOTS.includes(value as DockSlot);

/** Read an arrangement from untrusted storage, dropping anything malformed. */
export function readArrangement(value: unknown): Arrangement {
  const raw = record(value);
  const choices: Arrangement["choices"] = {};
  for (const [preset, list] of Object.entries(record(raw.choices))) {
    if (!isPreset(preset)) continue;
    const entries = Object.entries(record(list)).filter(([, v]) => typeof v === "boolean");
    if (entries.length) choices[preset] = Object.fromEntries(entries) as Record<string, boolean>;
  }
  const slots = Object.fromEntries(Object.entries(record(raw.slots)).filter(([, v]) => isSlot(v)));
  const order: Arrangement["order"] = {};
  for (const [slot, list] of Object.entries(record(raw.order)))
    if (isSlot(slot) && strings(list).length) order[slot] = strings(list);
  return {
    preset: isPreset(raw.preset) ? raw.preset : "automatic",
    choices,
    pinned: strings(raw.pinned),
    slots: slots as Record<string, DockSlot>,
    order,
  };
}

// Persisted layout slices are immutable. Decode once per edit, even during playback.
const decoded = new WeakMap<object, WorkspaceState>();
const defaults = emptyWorkspace();
/** Read the workspace state persisted under layout.workspace. */
export function readWorkspace(layout: unknown): WorkspaceState {
  const source = record(layout).workspace;
  if (!source || typeof source !== "object") return defaults;
  const existing = decoded.get(source);
  if (existing) return existing;
  const raw = record(source);
  const saved: Record<string, SavedWorkspace> = Object.create(null);
  for (const [name, value] of Object.entries(record(raw.saved))) {
    const geometry = record(record(value).geometry);
    saved[name] = {
      ...readArrangement(value),
      name,
      geometry: {
        sizes: geometry.sizes ? (record(geometry.sizes) as Record<string, number>) : undefined,
        collapsed: geometry.collapsed
          ? (record(geometry.collapsed) as Record<string, boolean | null>)
          : undefined,
        tabs: geometry.tabs ? (record(geometry.tabs) as Record<string, string>) : undefined,
      },
    };
  }
  const models: Record<string, Arrangement> = Object.create(null);
  for (const [path, value] of Object.entries(record(raw.models))) models[path] = readArrangement(value);
  const workspace = {
    current: readArrangement(raw.current),
    saved,
    models,
    active: typeof raw.active === "string" && raw.active in saved ? raw.active : null,
  };
  decoded.set(source, workspace);
  return workspace;
}

/** The arrangement in effect for a script, and whether it belongs to that model. */
export function arrangementFor(ws: WorkspaceState, path: string | null | undefined) {
  const own = path ? ws.models[path] : undefined;
  return own
    ? { arrangement: own, scope: "model" as const }
    : { arrangement: ws.current, scope: "shared" as const };
}

/** Store an edited arrangement where it came from: the model's own, or the shared one. */
export function storeArrangement(ws: WorkspaceState, path: string | null | undefined, next: Arrangement) {
  if (path && ws.models[path]) return { ...ws, models: { ...ws.models, [path]: next }, active: null };
  return { ...ws, current: next, active: null };
}

/** Keep the arrangement in effect for this model only, or drop the model's own arrangement. */
export function setModelScope(ws: WorkspaceState, path: string, own: boolean): WorkspaceState {
  const models = { ...ws.models };
  if (own) models[path] = structuredClone(arrangementFor(ws, path).arrangement);
  else delete models[path];
  return { ...ws, models };
}

/** Whether a panel is shown, given the preset's recommendation (null: no recommendation). */
export function isShown(arr: Arrangement, id: string, recommended: ReadonlySet<string> | null) {
  if (arr.pinned.includes(id)) return true;
  const choice = arr.choices[arr.preset]?.[id];
  if (choice != null) return choice;
  return !recommended || recommended.has(id);
}

/** The dock a panel sits in under this arrangement. */
export const slotOf = (arr: Arrangement, panel: DockPanel): DockSlot => arr.slots[panel.id] ?? panel.slot;

/**
 * Lay out dock panels: per dock, every panel in tab order with whether it is shown.
 * panels are given in their default order.
 */
export function resolveDocks(
  panels: DockPanel[],
  arr: Arrangement,
  recommended: ReadonlySet<string> | null,
): Record<DockSlot, { id: string; shown: boolean }[]> {
  const out = { left: [], right: [], bottom: [] } as Record<DockSlot, { id: string; shown: boolean }[]>;
  for (const slot of DOCK_SLOTS) {
    const here = panels.filter((p) => slotOf(arr, p) === slot).map((p) => p.id);
    const listed = (arr.order[slot] ?? []).filter((id) => here.includes(id));
    // Unlisted panels keep their default position relative to the listed ones.
    const ordered = [...listed];
    for (const id of here) {
      if (ordered.includes(id)) continue;
      const before = here
        .slice(0, here.indexOf(id))
        .filter((x) => ordered.includes(x))
        .at(-1);
      ordered.splice(before ? ordered.indexOf(before) + 1 : 0, 0, id);
    }
    out[slot] = ordered.map((id) => ({ id, shown: isShown(arr, id, recommended) }));
  }
  return out;
}

/** Show or hide a panel in the current preset. Hiding a pinned panel unpins it. */
export function setShown(arr: Arrangement, id: string, shown: boolean): Arrangement {
  const choices = { ...arr.choices, [arr.preset]: { ...arr.choices[arr.preset], [id]: shown } };
  return { ...arr, choices, pinned: shown ? arr.pinned : arr.pinned.filter((x) => x !== id) };
}

/** Pin a panel (shown in every preset) or unpin it. */
export function setPinned(arr: Arrangement, id: string, pinned: boolean): Arrangement {
  const rest = arr.pinned.filter((x) => x !== id);
  return { ...arr, pinned: pinned ? [...rest, id] : rest };
}

export const setPreset = (arr: Arrangement, preset: PresetId): Arrangement => ({ ...arr, preset });

/** Move a panel to a dock, at index among that dock's tabs (default: the end). */
export function movePanel(
  arr: Arrangement,
  panels: DockPanel[],
  id: string,
  slot: DockSlot,
  index?: number,
): Arrangement {
  const panel = panels.find((p) => p.id === id);
  if (!panel) return arr;
  const slots = { ...arr.slots };
  if (slot === panel.slot) delete slots[id];
  else slots[id] = slot;
  const moved = { ...arr, slots };
  const ids = resolveDocks(panels, moved, null)
    [slot].map((x) => x.id)
    .filter((x) => x !== id);
  ids.splice(index == null ? ids.length : Math.max(0, Math.min(index, ids.length)), 0, id);
  const from = slotOf(arr, panel);
  const order = { ...arr.order, [slot]: ids };
  if (from !== slot) order[from] = (order[from] ?? []).filter((x) => x !== id);
  return { ...moved, order };
}

/** Move a panel by delta places among the panels of its dock. */
export function reorderPanel(arr: Arrangement, panels: DockPanel[], id: string, delta: number) {
  const panel = panels.find((p) => p.id === id);
  if (!panel) return arr;
  const slot = slotOf(arr, panel);
  const index = resolveDocks(panels, arr, null)[slot].findIndex((x) => x.id === id);
  return movePanel(arr, panels, id, slot, index + delta);
}

/** Save the arrangement and dock geometry under a name, replacing a workspace of that name. */
export function saveNamed(
  ws: WorkspaceState,
  name: string,
  arr: Arrangement,
  geometry: WorkspaceGeometry,
): WorkspaceState {
  const key = name.trim();
  if (!key) return ws;
  return {
    ...ws,
    saved: {
      ...ws.saved,
      [key]: { ...structuredClone(arr), name: key, geometry: structuredClone(geometry) },
    },
    active: key,
  };
}

export function deleteNamed(ws: WorkspaceState, name: string): WorkspaceState {
  const saved = { ...ws.saved };
  delete saved[name];
  return { ...ws, saved, active: ws.active === name ? null : ws.active };
}

/** Apply a named workspace to the arrangement in effect for this script. */
export function applyNamed(ws: WorkspaceState, name: string, path: string | null | undefined) {
  const named = ws.saved[name];
  if (!named) return ws;
  const { name: _name, geometry: _geometry, ...arr } = structuredClone(named);
  return { ...storeArrangement(ws, path, arr), active: name };
}

/** Clear panel choices, pins, moves and order; keep the preset, named and model workspaces. */
export function resetArrangement(ws: WorkspaceState, path: string | null | undefined) {
  const { arrangement } = arrangementFor(ws, path);
  return storeArrangement(ws, path, emptyArrangement(arrangement.preset));
}
