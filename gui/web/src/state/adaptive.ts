// Adaptive workspace recommendations from the resolved model and run.
// Pure functions over the app snapshot: they never fetch, mutate or guess units.
// Detection is conservative. A domain preset is only suggested when the model
// carries clear evidence for it; otherwise the general preset applies.

import type { createApp } from "./app.js";
import { displayGeometry } from "./app.js";
import type { PresetId } from "./workspace.js";
import type { Geometry } from "../contract.js";

export type AppState = ReturnType<ReturnType<typeof createApp>["getState"]>;

export type DomainPreset = Exclude<PresetId, "automatic">;

export type Capabilities = {
  hasModel: boolean;
  elementCount: number;
  nodeCount: number;
  frame: boolean;
  soil: boolean;
  bearing: boolean;
  mass: boolean;
  levels: number;
  modal: boolean;
  static: boolean;
  transient: boolean;
  frames: number;
  /** Long in one plan direction against its height and width. */
  elongated: boolean;
};

const FRAME = /beam|column|elasticTimoshenko|dispBeam|forceBeam|nonlinearBeam|mvlem|gradientInelastic/i;
const SOIL = /up$|pressuredepend|pressureindepend/i;
const BEARING =
  /bearing|isolator|elastomeric|frictionpendulum|singlefp|doublefp|triplefp|flatslider|kikuchi|yamamoto|leadrubber|hdr|rjwatson/i;

// The geometry object is replaced on domain changes. Pan, selection and playback
// updates must not rescan the mesh.
const typeCache = new WeakMap<Geometry, Record<string, number>>();
const shapeCache = new WeakMap<Geometry, { levels: number; elongated: boolean }>();
/** Element type counts from the model summary, else the displayed geometry. */
function elementTypes(state: AppState, geometry: Geometry | null): Record<string, number> {
  const summary = state.model.summary?.elementTypes;
  if (summary && Object.keys(summary).length && !state.run.geometry) return summary;
  if (geometry && typeCache.has(geometry)) return typeCache.get(geometry)!;
  const counts: Record<string, number> = {};
  for (const e of geometry?.elements ?? []) counts[e.type] = (counts[e.type] ?? 0) + 1;
  if (geometry && geometry.elements.length) typeCache.set(geometry, counts);
  return Object.keys(counts).length ? counts : (summary ?? {});
}

/** Distinct elevation levels along the vertical axis, rounded to a model-relative tolerance. */
function elevationLevels(geometry: Geometry | null): number {
  if (!geometry || geometry.ndm < 2) return 0;
  const n = geometry.nodeIds.length,
    d = geometry.ndm,
    axis = d === 3 ? 2 : 1;
  if (n < 2) return n;
  let lo = Infinity,
    hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = geometry.coords[i * 3 + axis];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const span = hi - lo;
  if (!(span > 0)) return 1;
  const tol = span * 1e-3;
  const levels = new Set<number>();
  for (let i = 0; i < n; i++) levels.add(Math.round((geometry.coords[i * 3 + axis] - lo) / tol));
  return levels.size;
}

function extents(geometry: Geometry | null): number[] {
  if (!geometry) return [];
  const d = geometry.ndm,
    lo = Array(d).fill(Infinity),
    hi = Array(d).fill(-Infinity);
  for (let i = 0; i < geometry.coords.length; i++) {
    const a = i % 3;
    if (a >= d) continue;
    lo[a] = Math.min(lo[a], geometry.coords[i]);
    hi[a] = Math.max(hi[a], geometry.coords[i]);
  }
  return lo.map((v, a) => (Number.isFinite(v) ? hi[a] - v : 0));
}

/** Long in one plan direction against both its height and its width, as a bridge is. */
function elongated(geometry: Geometry | null): boolean {
  const e = extents(geometry);
  if (e.length < 2) return false;
  const up = e.length === 3 ? 2 : 1;
  const plan = e.filter((_, i) => i !== up);
  const longest = Math.max(...plan),
    shortest = plan.length > 1 ? Math.min(...plan) : 0;
  return longest > 4 * e[up] && longest > 4 * shortest;
}

/** What the resolved model and run can show. Everything absent reads as false. */
export function capabilities(state: AppState): Capabilities {
  const geometry: Geometry | null = displayGeometry(state) ?? null;
  const types = elementTypes(state, geometry);
  let shape = geometry && shapeCache.get(geometry);
  if (geometry && !shape) {
    shape = { levels: elevationLevels(geometry), elongated: elongated(geometry) };
    shapeCache.set(geometry, shape);
  }
  const has = (re: RegExp) => Object.entries(types).some(([t, c]) => c > 0 && re.test(t));
  const metaLevels = state.organization?.metadata?.data?.levels?.length ?? 0;
  const calls: { kind: string }[] = state.run.calls ?? [];
  const modes = state.modes.list.data ?? [];
  const totalMass = state.model.summary?.totalMass ?? [];
  const soil = has(SOIL);
  return {
    hasModel: !!geometry,
    elementCount: geometry?.elements.length ?? 0,
    nodeCount: geometry?.nodeIds.length ?? 0,
    frame: has(FRAME),
    soil,
    bearing: has(BEARING),
    mass: !!geometry?.masses?.nodes.length || totalMass.some((m) => m > 0),
    levels: metaLevels || shape?.levels || 0,
    modal: modes.length > 0,
    static: calls.some((c) => c.kind === "static"),
    transient: calls.some((c) => c.kind === "transient"),
    frames: Math.max(0, state.run.count - state.run.firstFrame),
    elongated: shape?.elongated ?? false,
  };
}

/** Domains the model shows clear evidence for, strongest first. May be empty or mixed. */
export function detectDomains(caps: Capabilities): DomainPreset[] {
  if (!caps.hasModel || !caps.elementCount) return [];
  const domains: DomainPreset[] = [];
  if (caps.soil) domains.push("geotechnical");
  if (caps.elementCount <= 4 && caps.nodeCount <= 8 && !caps.soil) domains.push("component");
  if (caps.elementCount > 4) {
    if (caps.bearing && caps.frame) domains.push("bridge");
    else if (caps.frame && caps.elongated && caps.levels <= 3) domains.push("bridge");
    if (caps.frame && caps.levels >= 3 && !caps.elongated && !caps.bearing) domains.push("building");
  }
  return domains;
}
/** The preset the model suggests. Ambiguous or mixed evidence falls back to general. */
export function suggestPreset(state: AppState): string {
  const domains = detectDomains(capabilities(state));
  return domains.length === 1 ? domains[0] : "general";
}

const CORE = ["scripts", "editor", "browser", "viewport", "inspector", "console"];
const DOMAIN_PANELS: Record<DomainPreset, string[]> = {
  general: ["plots", "tables"],
  building: ["storeys", "modes", "response", "plots", "member", "tables"],
  bridge: ["member", "response", "modes", "plots", "tables"],
  geotechnical: ["response", "plots", "tables"],
  component: ["response", "plots", "member", "tables"],
};

/** Whether a panel has something to show for this model and run. */
function available(id: string, caps: Capabilities): boolean {
  switch (id) {
    case "transport":
      return caps.frames > 0 || caps.static || caps.transient;
    case "member":
      return caps.frame;
    case "storeys":
      return caps.levels >= 2 && caps.frame;
    case "modes":
      return caps.modal || caps.mass;
    case "response":
      return caps.hasModel || caps.frames > 0;
    default:
      return true;
  }
}

/**
 * Recommended panel ids for a preset. "automatic" unions the panels of every
 * detected domain, so mixed models keep each domain's views. Panels without
 * data for the model or run are left out. Order is stable and de-duplicated.
 */
export function recommendPanels(state: AppState, preset: string): string[] {
  const caps = capabilities(state);
  const name = String(preset ?? "").toLowerCase();
  let domains: DomainPreset[];
  if (name === "automatic" || !Object.hasOwn(DOMAIN_PANELS, name)) {
    const detected = detectDomains(caps);
    domains = detected.length ? detected : ["general"];
  } else domains = [name as DomainPreset];
  const ids = [...CORE, "transport"];
  for (const d of domains) ids.push(...DOMAIN_PANELS[d]);
  if (caps.modal) ids.push("modes");
  if (name === "automatic" && caps.frame) ids.push("member");
  if (caps.transient || caps.static) ids.push("plots");
  return [...new Set(ids)].filter((id) => available(id, caps));
}

export type StageKind = "modal" | "static" | "transient";
export type Stage = {
  id: string;
  kind: StageKind;
  label: string;
  /** Short axis key for the transport readout. */
  key: string;
  /** Unit for the key, only when the user has chosen one. Static pseudo-time has none. */
  unit: string;
  call: number | null;
  firstFrame: number | null;
  endFrame: number | null;
  status: "ok" | "failed" | "live";
};

/** Analysis stages: one modal stage when modes exist, then one per analyze call. */
let lastStages: { calls: unknown; modes: unknown; unit: string; stages: Stage[] } | undefined;
export function analysisStages(state: AppState): Stage[] {
  if (
    lastStages &&
    lastStages.calls === state.run.calls &&
    lastStages.modes === state.modes.list.data &&
    lastStages.unit === state.view.units.time
  )
    return lastStages.stages;
  const stages: Stage[] = [];
  const modes = state.modes.list.data ?? [];
  if (modes.length)
    stages.push({
      id: "modal",
      kind: "modal",
      label: `Modal · ${modes.length} mode${modes.length === 1 ? "" : "s"}`,
      key: "mode",
      unit: "",
      call: null,
      firstFrame: null,
      endFrame: null,
      status: "ok",
    });
  const timeUnit = state.view.units.time || "";
  for (const c of state.run.calls ?? []) {
    const transient = c.kind === "transient";
    const steps = c.steps ?? c.stepsDone;
    stages.push({
      id: `call:${c.call}`,
      kind: transient ? "transient" : "static",
      label: `#${c.call} ${transient ? "transient" : "static"}${steps ? ` · ${steps} step${steps === 1 ? "" : "s"}` : ""}`,
      key: transient ? "t" : "step",
      unit: transient ? timeUnit : "",
      call: c.call,
      firstFrame: c.firstFrame,
      endFrame: c.endFrame ?? (c.firstFrame ?? 0) + (c.stepsDone ?? 0),
      status: c.rc == null ? "live" : c.rc === 0 ? "ok" : "failed",
    });
  }
  lastStages = { calls: state.run.calls, modes: state.modes.list.data, unit: state.view.units.time, stages };
  return stages;
}

/** The stage holding an absolute frame, or the modal stage when a mode is shown. */
export function stageAt(state: AppState, frame: number): Stage | null {
  const stages = analysisStages(state);
  if (state.modes.active != null) return stages.find((s) => s.kind === "modal") ?? null;
  let lo = stages[0]?.kind === "modal" ? 1 : 0,
    hi = stages.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (stages[mid].firstFrame <= frame) lo = mid + 1;
    else hi = mid;
  }
  const stage = stages[lo - 1];
  return stage?.firstFrame != null && frame < stage.endFrame ? stage : null;
}

export type PlotSuggestion = { command: string; label: string; detail: string };

/** Plots worth offering for the analyses that ran. Only commands with data behind them. */
export function suggestPlots(state: AppState): PlotSuggestion[] {
  const caps = capabilities(state);
  const out: PlotSuggestion[] = [];
  const picked = state.selection.primary;
  if (caps.transient) {
    if (picked)
      out.push({ command: "plots.plot-selection", label: "Selected response vs time", detail: "transient" });
    if (!state.run.reactions.unsupported)
      out.push({ command: "plots.reactions", label: "Base reactions vs time", detail: "transient" });
  }
  if (caps.static) {
    if (picked)
      out.push({ command: "plots.plot-selection", label: "Selected response vs step", detail: "static" });
    if (!state.run.reactions.unsupported)
      out.push({ command: "plots.reactions", label: "Base reactions vs step", detail: "static" });
  }
  if (caps.frames > 0)
    out.push({ command: "plots.field", label: "Captured field history", detail: "recorded" });
  if (caps.modal) out.push({ command: "focus.modes", label: "Modal periods and shapes", detail: "modal" });
  return out;
}
