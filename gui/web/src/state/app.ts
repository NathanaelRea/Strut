import {
  chosenThreads,
  createCaptureState,
  captureResources,
  runOptions,
  type RunPreset,
} from "./capture.js";
import { createFieldState, fieldResources } from "./fields.js";
import { createEngineeringState, engineeringResources } from "./engineering.js";
import { createOrganizationState, organizationResources } from "./organization.js";
import { elementIndex, nodeIndex, meshProfile } from "./derived.js";
import { mergeMonitor, mergeMotions, normalizeMonitorEvents, type MonitorMotion } from "./monitor.js";
import { TERMINAL } from "../contract.js";
import type {
  Api,
  ApiError,
  DiagnosticsQuery,
  Check,
  ElementDetail,
  Envelope,
  Geometry,
  Meta,
  Model,
  ModelSummary,
  Mode,
  NodeDetail,
  NodeHistory,
  Output,
  OutputOptions,
  OutputRead,
  Properties,
  Property,
  Reactions,
  Retention,
  RunInfo,
  RunOutcome,
  Script,
  Source,
} from "../contract.js";

export type Resource<T> = {
  status: "idle" | "loading" | "ready" | "error";
  data: T | null;
  error: string | null;
  unsupported: boolean;
};
export type ResourceFactory = <T = never>(
  status?: Resource<T>["status"],
  data?: T,
  error?: ApiError,
) => Resource<T>;
export type Scheduler = { request(callback: (ms: number) => void): number; cancel(id: number): void };

export type Pick = { kind: "node" | "element"; tag: number };

type CutExport = { dependencies?: string[] };

const resource = <T = never>(
  status: Resource<T>["status"] = "idle",
  data: T = null,
  error: ApiError = null,
): Resource<T> => ({ status, data, error: error?.message ?? null, unsupported: !!error?.unsupported });
const PREFS = "strut.gui.preferences.v1";
const OPEN_FAILURES = "strut.gui.open-failures.v1";
const OPEN_FAILURE_LIMIT = 20;
/** The run the engine is executing, displayed or not. count and startedAt track it in the background. */
export type ActiveRun = {
  id: string;
  number: number | null;
  startedAt: number;
  count: number;
  cancelling: boolean;
  error: string | null;
};
/** Browser retry list. Legacy entries are imported once by the local service. */
export type OpenFailure = {
  path: string;
  message: string;
  file: string | null;
  line: number | null;
  firstAt: number;
  lastAt: number;
  repeats: number;
  resolvedAt: number | null;
};
function readOpenFailures(text: string | null): OpenFailure[] {
  try {
    const list = JSON.parse(text ?? "[]");
    if (!Array.isArray(list)) return [];
    return list
      .filter((f) => f && typeof f.path === "string" && typeof f.message === "string")
      .slice(0, OPEN_FAILURE_LIMIT)
      .map((f) => ({
        path: f.path,
        message: f.message,
        file: typeof f.file === "string" ? f.file : null,
        line: Number.isFinite(f.line) ? f.line : null,
        firstAt: Number(f.firstAt) || 0,
        lastAt: Number(f.lastAt) || 0,
        repeats: Math.max(1, Math.floor(Number(f.repeats)) || 1),
        resolvedAt: Number.isFinite(f.resolvedAt) ? f.resolvedAt : null,
      }));
  } catch {
    return [];
  }
}
export const LAYOUT_DEFAULTS = {
  threads: undefined as number | undefined,
  runPreset: "last" as RunPreset,
  sizes: { left: 280, right: 285, bottom: 330 },
  collapsed: {},
  tabs: { bottom: "console", right: "inspector" },
  theme: "auto",
};
const cleanSelection = () => ({
  nodes: new Set<number>(),
  elements: new Set<number>(),
  primary: null as Pick | null,
  hover: null as Pick | null,
});
type SelectionSnapshot = ReturnType<typeof cleanSelection>;
const cleanNavigation = () => ({ back: [] as SelectionSnapshot[], forward: [] as SelectionSnapshot[] });
const sameTags = (a: Set<number>, b: Set<number>) => a.size === b.size && [...a].every((tag) => b.has(tag));
// Selection sets are replaced on edit. Share their contents and bound memory for large box picks.
function remember(stack: SelectionSnapshot[], current: SelectionSnapshot) {
  const next = [...stack, { ...current, hover: null }];
  let tags = 0;
  for (let i = next.length - 1; i >= 0; i--) {
    tags += next[i].nodes.size + next[i].elements.size;
    if (i < next.length - 1 && (next.length - i > 50 || tags > 150000)) return next.slice(i + 1);
  }
  return next;
}
const cleanEdit = () => ({
  text: "",
  dirty: false,
  saving: false,
  error: null,
  unsupported: false,
  reveal: null,
  dirtyFiles: [],
});
const details = () => ({
  nodes: new Map<number, Resource<NodeDetail>>(),
  elements: new Map<number, Resource<ElementDetail>>(),
  sections: new Map<string, Resource<Property>>(),
  checks: resource<Check[]>(),
  properties: resource<Properties>(),
});
const cleanModel = () => ({
  status: "idle",
  stale: false,
  geometry: null as Geometry | null,
  modelId: null as string | null,
  summary: null as ModelSummary | null,
  error: null,
  log: null,
  ms: 0,
  ...details(),
});
const cleanRun = () => ({
  units: null as Record<string, string> | null,
  id: null,
  status: "idle" as RunOutcome,
  outcome: "idle" as RunOutcome,
  failedCalls: [],
  script: null,
  number: null,
  engine: null,
  stale: false,
  usedSaved: false,
  path: null,
  startedAt: 0,
  wallMs: null,
  elapsed: 0,
  exitCode: null,
  error: null,
  errorLocation: null,
  lines: [],
  dropped: 0,
  calls: [],
  /** Input motion sampled by analyze monitors, merged across calls. */
  monitorMotions: [] as MonitorMotion[],
  monitorDomain: 0,
  progress: null,
  etaSeconds: null,
  geometry: null as Geometry | null,
  firstFrame: 0,
  count: 0,
  times: new Float64Array(),
  peaks: new Float32Array(),
  peak: 0,
  peakFrame: -1,
  histories: new Map<number, Resource<NodeHistory>>(),
  reactions: resource<Reactions>(),
  envelope: resource<Envelope>(),
});
const cleanModes = (): {
  modelId: string | null;
  list: Resource<Mode[]>;
  requested?: number;
  started?: number;
  duration?: number;
  shapes: Map<number, Resource<Float32Array>>;
  active: number | null;
  path?: string;
  mtime?: number;
} => ({ modelId: null, list: resource(), shapes: new Map(), active: null });
const cleanOutputs = () => ({ list: resource<Output[]>(), reads: new Map<string, Resource<OutputRead>>() });
const cleanHead = () => ({ frame: -1, time: null as number | null, shownFrame: -1, buffering: false });
const newVisibility = () => ({ hiddenTypes: {}, hiddenElements: new Set(), isolatedElements: new Set() });
const MAX_LOG = 5000;
const FALLBACK_FPS = 24;
const COMPONENTS = ["ux", "uy", "uz"];
const COLORS = ["magnitude", ...COMPONENTS];
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

/** Whether the displayed run is starting or running. */
export const isLive = (s) => s.run.status === "starting" || s.run.status === "running";
/** Whether any run is executing, including one left running behind an older displayed run. */
export const runActive = (s) => isLive(s) || !!s.activeRun;
/** The executing run when an older run is displayed instead. */
export const backgroundRun = (s): ActiveRun | null =>
  s.activeRun && s.activeRun.id !== s.run.id ? s.activeRun : null;
/** Hidden panels must retire rendered results on a domain change, before their next resize. */
export const resultDomainKey = (s) =>
  s.run.id ? `run:${s.run.id}:${s.run.firstFrame}` : `script:${s.script?.path ?? ""}`;
/** Geometry for the displayed domain. */
export const displayGeometry = (s) =>
  s.run.geometry ??
  (s.run.firstFrame === 0 && (!s.run.path || s.run.path === s.script?.path) ? s.model.geometry : null);
/** Cache key for a recorder read with a given column order and row limit. */
export const outputKey = (name: string, options: OutputOptions = {}) =>
  JSON.stringify([name, options.cols ?? null, options.maxRows ?? null]);

/**
 * Headless app entry point. Snapshot slices are session (meta, scripts, script,
 * source, edit, recents), model, run, runHistory, playback, view, selection, capture, fields, engineering, organization,
 * outputs, plots, modes, layout and commands. Treat all returned data as
 * read-only. Run times and peaks are typed and indexed by absolute frame.
 * Unavailable earlier-domain metadata is NaN. Analysis-call records expose
 * command, kind, steps, stepsDone, rate (steps/s), rc, startTime, endTime, firstFrame
 * and endFrame (exclusive), plus wallMs measured from the call start. Run elapsed and wallMs are milliseconds. The
 * playback mode is follow-live, paused or playing. View deformation modes are
 * auto, true or custom; legend ranges are frame, run or custom. Hidden and
 * isolated element collections contain element tags.
 */
export function createApp(
  api: Api,
  {
    scheduler,
    storage,
    frameCacheBytes = 512 * 1024 * 1024,
    fieldCacheBytes = 64 * 1024 * 1024,
  }: {
    scheduler: Scheduler;
    storage?: { getItem(key: string): string | null; setItem(key: string, value: string): void };
    frameCacheBytes?: number;
    fieldCacheBytes?: number;
  },
) {
  let prefs: {
    view?: {
      colorBy?: string;
      resultMode?: string;
      unitsChosen?: boolean;
      units?: Record<string, string>;
      digits?: number;
    };
    recents?: string[];
    layout?: Partial<typeof LAYOUT_DEFAULTS>;
  } = {};
  try {
    prefs = JSON.parse(storage?.getItem(PREFS) ?? "{}") ?? {};
  } catch {
    /* optional preferences */
  }
  let openFailures: OpenFailure[] = [];
  try {
    openFailures = readOpenFailures(storage?.getItem(OPEN_FAILURES) ?? null);
  } catch {
    /* optional history */
  }
  const {
    colorBy = "magnitude",
    resultMode = colorBy === "envelope" ? "envelope" : "step",
    ...viewPrefs
  } = prefs.view ?? {};
  const defaultUnits = { length: "", force: "", time: "", mass: "", ...prefs.view?.units };
  const defaults = {
    units: defaultUnits,
    digits: prefs.view?.digits ?? 4,
    unitsChosen: prefs.view?.unitsChosen ?? !!prefs.view?.units,
  };
  let ownUnits = defaults.unitsChosen;
  const modelPrefs = (path: string) => "strut.gui.units.v1." + path;
  function modelView(path: string) {
    let view = defaults;
    try {
      const saved = JSON.parse(storage?.getItem(modelPrefs(path)) ?? "null");
      if (saved?.units && Number.isInteger(saved.digits)) view = saved;
    } catch {
      /* use the defaults */
    }
    ownUnits = view.unitsChosen;
    return { units: view.units, digits: view.digits };
  }
  let state = {
    launching: false,
    activeRun: null as ActiveRun | null,
    capture: captureResources(resource),
    fields: fieldResources(resource),
    engineering: engineeringResources(),
    organization: organizationResources(resource),
    meta: null as Meta | null,
    metaError: null as string | null,
    scripts: resource<Script[]>(),
    script: null as Script | null,
    source: resource<Source>(),
    openError: null,
    /** Recent failed model opens, newest first. Browser-local; resolvedAt marks a later successful open. */
    openFailures,
    edit: cleanEdit(),
    recents: prefs.recents ?? [],
    model: cleanModel(),
    run: cleanRun(),
    runHistory: {
      ...resource<RunInfo[] & { retention?: Retention }>(),
      retention: { budgetBytes: null, usedBytes: 0, wouldEvict: null, lastEvicted: null },
    },
    playback: { mode: "follow-live", speed: 1, loop: false },
    selection: cleanSelection(),
    navigation: cleanNavigation(),
    view: {
      resultMode,
      colorBy: COLORS.includes(colorBy) ? colorBy : "magnitude",
      deformation: { mode: "auto", value: 1, subtractGravity: true },
      legendRange: { mode: "run", value: 1 },
      style: "both",
      solids: null as boolean | null,
      solidOpacity: 1,
      expandProfile: true,
      nodes: false,
      nodeLabels: false,
      elementLabels: false,
      supports: true,
      masses: false,
      constraints: false,
      undeformed: true,
      legend: true,
      triad: true,
      projection: "perspective",
      clip: { enabled: false, axis: "z", position: 0, flip: false },
      ...newVisibility(),
      units: { length: "", force: "", time: "", mass: "" },
      digits: 4,
      ...viewPrefs,
      /** Member diagram display options and scale in model units. */
      diagram: { component: "Mz", visible: false, scale: { mode: "auto", value: 1 } },
      /** Whether to show nodal reaction arrows. */
      reactions: { visible: false },
      /** Categorical or result-based element coloring. */
      colorMode: "result",
      elementScalar: { field: "memberForce", component: "i:Mz" },
    },
    modes: cleanModes(),
    outputs: cleanOutputs(),
    plots: { series: [], data: new Map() },
    layout: {
      ...LAYOUT_DEFAULTS,
      ...prefs.layout,
      sizes: { ...LAYOUT_DEFAULTS.sizes, ...prefs.layout?.sizes },
      tabs: { ...LAYOUT_DEFAULTS.tabs, ...prefs.layout?.tabs },
    },
    commands: new Map(),
  };
  type Snapshot = typeof state;
  const subscriptions = new Set<(snapshot: Snapshot) => void>();
  const cursorSubscriptions = new Set<(value: ReturnType<typeof cleanHead>) => void>();
  const cacheSubscriptions = new Set<() => void>(),
    pointerSubscriptions = new Set<(value: unknown) => void>(),
    warnedShortcuts = new Set<string>();
  let cacheNotice,
    pointer = null,
    openGuard = null,
    revealSeq = 0,
    wantsEnvelope = false;
  const pending = new Map(),
    refreshed = new Map(),
    cache = new Map(),
    ranges = new Map();
  const diagonals = new WeakMap(),
    envelopes = new WeakMap(),
    shapePeaks = new WeakMap();
  let bytes = 0,
    head = cleanHead(),
    shown = null,
    field = null;
  let openAttempt = 0,
    openRequest = 0,
    openEpoch = 0,
    runEpoch = 0,
    domainEpoch = 0,
    modeEpoch = 0,
    geometryEpoch = -1;
  let stopWatch, stopBackgroundWatch, geometryRequest, animation, lastTick, playClock;
  const runRecords = new Map(),
    runNumbers = new Map(),
    sourceRevisions = new Map();
  let saveTask,
    runRequest,
    inspectRequest = 0;
  let eventDomain = 0,
    eventModel = 0;
  let frameError = null,
    finalEnvelope = false,
    lastFieldRefresh = 0;
  let times = new Float64Array(),
    peaks = new Float32Array(),
    clocks = new Float64Array();
  let dispatching = false,
    changed = false;

  function set(values) {
    state = { ...state, ...values };
    if (dispatching) {
      changed = true;
      return;
    }
    dispatching = true;
    try {
      do {
        changed = false;
        for (const notify of subscriptions) notify(state);
      } while (changed);
    } finally {
      dispatching = false;
    }
  }
  const patch = (slice, values) => set({ [slice]: { ...state[slice], ...values } });
  const updateMap = (slice, field, key, value) =>
    patch(slice, { [field]: new Map(state[slice][field]).set(key, value) });

  function persist() {
    try {
      storage?.setItem(
        PREFS,
        JSON.stringify({
          recents: state.recents,
          layout: state.layout,
          view: defaults,
        }),
      );
    } catch {
      /* optional preferences */
    }
  }
  function saveOpenFailures(list: OpenFailure[]) {
    set({ openFailures: list });
    try {
      storage?.setItem(OPEN_FAILURES, JSON.stringify(list));
    } catch {
      /* optional history */
    }
  }
  function noteOpenFailure(path: string, error) {
    const message = String(error?.message ?? error ?? "Unknown error"),
      file = typeof error?.file === "string" ? error.file : null,
      line = Number.isFinite(error?.line) ? error.line : null,
      now = Date.now(),
      old = state.openFailures.find((f) => f.path === path),
      repeat = old && !old.resolvedAt && old.message === message;
    const entry: OpenFailure = {
      path,
      message,
      file,
      line,
      firstAt: repeat ? old.firstAt : now,
      lastAt: now,
      repeats: repeat ? old.repeats + 1 : 1,
      resolvedAt: null,
    };
    saveOpenFailures(
      [entry, ...state.openFailures.filter((f) => f.path !== path)].slice(0, OPEN_FAILURE_LIMIT),
    );
  }
  function noteOpenSuccess(path: string) {
    if (!state.openFailures.some((f) => f.path === path && !f.resolvedAt)) return;
    const now = Date.now();
    saveOpenFailures(
      state.openFailures.map((f) => (f.path === path && !f.resolvedAt ? { ...f, resolvedAt: now } : f)),
    );
  }
  function emit(next: ReturnType<typeof cleanHead> = head, force = false) {
    if (
      !force &&
      next.frame === head.frame &&
      next.time === head.time &&
      next.shownFrame === head.shownFrame &&
      next.buffering === head.buffering
    )
      return;
    head = next;
    for (const callback of cursorSubscriptions) callback(head);
  }
  function notifyCache() {
    if (cacheNotice != null || !cacheSubscriptions.size) return;
    cacheNotice = scheduler.request(() => {
      cacheNotice = null;
      for (const callback of cacheSubscriptions) callback();
    });
  }
  const revision = (path) => sourceRevisions.get(path) ?? 0;

  async function inspect(path) {
    const request = ++inspectRequest,
      epoch = openEpoch,
      inspected = revision(path);
    const started = performance.now();
    try {
      const model = await api.inspect(path);
      if (epoch !== openEpoch || request !== inspectRequest) return;
      app.noteInspection(path);
      noteOpenSuccess(path);
      diagonal(model.geometry);
      nodeIndex(model.geometry);
      elementIndex(model.geometry);
      set({
        ...(!state.run.geometry && state.model.modelId !== model.modelId
          ? { navigation: cleanNavigation() }
          : {}),
        model: {
          ...cleanModel(),
          ...model,
          status: "ready",
          stale: revision(path) !== inspected,
          ms: performance.now() - started,
        },
        ...(!state.run.geometry && state.modes.modelId && state.modes.modelId !== model.modelId
          ? { modes: cleanModes() }
          : {}),
      });
      if (!state.run.geometry) void app.loadModelMetadata();
      if (
        state.capture.plan.status === "idle" &&
        !state.capture.planStale &&
        !state.edit.dirty &&
        !state.edit.dirtyFiles.length
      )
        void app.warmPlan();
    } catch (error) {
      if (epoch === openEpoch && request === inspectRequest) {
        app.noteInspection(path, error.message);
        noteOpenFailure(path, error);
        patch("model", {
          status: "error",
          error: error.message,
          log: error.log ?? null,
          file: error.file,
          line: error.line,
          trace: error.trace,
        });
      }
    }
    if (epoch !== openEpoch || request !== inspectRequest) return;
    await app.loadScripts();
    if (epoch === openEpoch && request === inspectRequest)
      await app.loadScriptTree(app.scriptRoots()[0] ?? path, true);
  }

  function scriptIdentity(path, mtime = null) {
    if (!path) return null;
    const script =
      state.script?.path === path ? state.script : state.scripts.data?.find((entry) => entry.path === path);
    const slash = path.lastIndexOf("/");
    return {
      ...script,
      path,
      name: script?.name ?? path.slice(slash + 1),
      group: script?.group ?? (path.slice(0, slash < 0 ? 0 : slash) || "."),
      mtime,
    };
  }

  function runNumber(id) {
    if (!runNumbers.has(id)) runNumbers.set(id, runNumbers.size + 1);
    return runNumbers.get(id);
  }

  function callAt(calls, index) {
    let lo = 0,
      hi = calls.length;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (calls[mid].firstFrame <= index) lo = mid + 1;
      else hi = mid;
    }
    const call = calls[lo - 1];
    return call && (call.rc == null || call.endFrame == null || index < call.endFrame) ? call : null;
  }

  // Keep the reference resident even when streaming displaces it from the frame LRU.
  let gravity: { index: number; data: Float32Array | null } | null = null;
  let relative: { raw: Float32Array; disp: Float32Array; peaks: number[] } | null = null;
  // One incremental reduction per uninterrupted transient sequence. Keep all
  // four extrema, including unvisited frames, without filling the frame LRU.
  const relativeRanges = new Map<number, { next: number; peaks: number[]; pending: boolean }>();
  function relativePeaks(reference: number, current: number[]) {
    let range = relativeRanges.get(reference);
    if (!range) {
      range = { next: reference + 1, peaks: [0, 0, 0, 0], pending: false };
      relativeRanges.set(reference, range);
    }
    const { id, calls, count } = state.run;
    let i = calls.length - 1;
    while (i > 0 && calls[i].gravityFrame !== reference) i--;
    const last = calls[i];
    const end = last.rc == null ? count : Math.min(count, last.endFrame);
    if (!range.pending && end > range.next) {
      range.pending = true;
      void api.relativePeaks(id, reference, range.next, end - range.next).then(
        (peaks) => {
          if (relativeRanges.get(reference) !== range) return;
          range.pending = false;
          range.next = end;
          for (let i = 0; i < 4; i++) range.peaks[i] = Math.max(range.peaks[i], peaks[i]);
          emit(head, true);
        },
        () => {
          // Keep the observed peaks and retry on the next playback update.
          range.pending = false;
        },
      );
    }
    for (let i = 0; i < 4; i++) range.peaks[i] = Math.max(range.peaks[i], current[i]);
    return range.peaks;
  }
  function gravityFrame(index: number) {
    const { calls, firstFrame } = state.run;
    const reference = callAt(calls, index)?.gravityFrame;
    return reference != null && reference >= firstFrame ? reference : null;
  }
  function loadGravity(index: number) {
    if (gravity?.index === index) return;
    relative = null;
    const request = { index, data: getFrame(index) };
    gravity = request;
    if (!request.data)
      void ensure(index).then((data) => {
        if (gravity !== request) return;
        if (!data) {
          gravity = null;
          return;
        }
        request.data = data;
        emit(head, true);
      });
  }
  function relativeFrame(raw: Float32Array, base: Float32Array) {
    if (relative?.raw === raw) return relative;
    const disp = new Float32Array(raw.length);
    const maxima = [0, 0, 0, 0];
    let peak2 = 0;
    for (let i = 0; i < raw.length; i += 3) {
      const x = raw[i] - base[i];
      const y = raw[i + 1] - base[i + 1];
      const z = raw[i + 2] - base[i + 2];
      disp[i] = x;
      disp[i + 1] = y;
      disp[i + 2] = z;
      maxima[0] = Math.max(maxima[0], Math.abs(x));
      maxima[1] = Math.max(maxima[1], Math.abs(y));
      maxima[2] = Math.max(maxima[2], Math.abs(z));
      peak2 = Math.max(peak2, x * x + y * y + z * z);
    }
    maxima[3] = Math.sqrt(peak2);
    relative = { raw, disp, peaks: maxima };
    return relative;
  }

  function invalidateFrames(keepMetadata = false) {
    domainEpoch++;
    geometryEpoch = -1;
    fieldState.reset();
    set({
      engineering: {
        ...engineeringResources(),
        cuts: state.engineering.cuts,
        storeyReference: state.engineering.storeyReference,
      },
      ...(!keepMetadata ? { organization: { ...state.organization, metadata: resource() } } : {}),
    });
    lastFieldRefresh = 0;
    refreshed.clear();
    finalEnvelope = false;
    if (cache.size) {
      cache.clear();
      notifyCache();
    }
    ranges.clear();
    bytes = 0;
    gravity = relative = null;
    relativeRanges.clear();
    shown = field = null;
    frameError = null;
    playClock = lastTick = undefined;
  }
  function resetRun(keepMetadata = false) {
    stopWatch?.();
    stopWatch = null;
    if (animation != null) scheduler.cancel(animation);
    animation = null;
    runEpoch++;
    wantsEnvelope = false;
    eventDomain = 0;
    eventModel = 0;
    invalidateFrames(keepMetadata);
    times = new Float64Array();
    peaks = new Float32Array();
    clocks = new Float64Array();
  }
  function hasFrames() {
    return state.run.count > state.run.firstFrame && geometryEpoch === domainEpoch;
  }
  function getFrame(index) {
    const value = cache.get(index);
    if (value) {
      cache.delete(index);
      cache.set(index, value);
    }
    return value ?? (shown?.index === index ? shown.disp : null);
  }
  function cacheFrame(index, values) {
    if (values.byteLength > frameCacheBytes) return;
    bytes -= cache.get(index)?.byteLength ?? 0;
    cache.delete(index);
    cache.set(index, values);
    bytes += values.byteLength;
    notifyCache();
    while (bytes > frameCacheBytes) {
      const key = cache.keys().next().value;
      bytes -= cache.get(key).byteLength;
      cache.delete(key);
    }
  }

  async function ensure(index, direction = 0) {
    const { firstFrame, count, id, geometry } = state.run;
    if (!hasFrames() || !Number.isInteger(index) || index < firstFrame || index >= count) return null;
    const existing = getFrame(index);
    if (existing) return existing;
    if (ranges.has(index)) {
      const epoch = domainEpoch;
      const result = await ranges.get(index);
      if (epoch !== domainEpoch || !result) return null;
      if (result.has(index)) return result.get(index);
      if (!ranges.has(index) && result.size) return ensure(index);
      return null;
    }
    const width = geometry.coords.length;
    const chunk = direction
      ? clamp(Math.floor(Math.min(frameCacheBytes, 4 * 1024 * 1024) / (width * 4 || 1)), 1, 16)
      : 1;
    let from = index,
      end = index + 1;
    const low = Math.max(firstFrame, index - chunk + 1),
      high = Math.min(count, index + chunk);
    if (direction < 0) while (from > low && !cache.has(from - 1) && !ranges.has(from - 1)) from--;
    if (direction > 0) while (end < high && !cache.has(end) && !ranges.has(end)) end++;
    const epoch = domainEpoch;
    const task = Promise.resolve()
      .then(() => api.framesData(id, from, end - from))
      .then((data) => {
        if (epoch !== domainEpoch || data.width !== width) return null;
        const result = new Map();
        for (let j = 0; j < data.count; j++) {
          const i = data.from + j;
          if (i < from || i >= end) continue;
          const values = data.count === 1 ? data : data.slice(j * width, (j + 1) * width);
          cacheFrame(i, values);
          result.set(i, values);
        }
        return result;
      })
      .catch((error) => {
        if (epoch === domainEpoch && frameError !== error.message) {
          frameError = error.message;
          patch("run", { error: frameError });
        }
        return null;
      })
      .finally(() => {
        for (let i = from; i < end; i++) if (ranges.get(i) === task) ranges.delete(i);
      });
    for (let i = from; i < end; i++) ranges.set(i, task);
    const result = await task;
    if (result && !result.has(index) && from !== index && epoch === domainEpoch) return ensure(index);
    return result?.get(index) ?? null;
  }
  function prefetch(index, direction = 1) {
    if (!direction || !hasFrames() || state.run.geometry.coords.length * 8 > frameCacheBytes) return;
    // Request the next block before the current one runs out. During live follow
    // only fetch the immediate neighbour, since the next step has yet to arrive.
    const step = Math.sign(direction);
    const horizon =
      state.playback.mode === "playing"
        ? Math.min(6, Math.floor(frameCacheBytes / Math.max(1, state.run.geometry.coords.length * 8)))
        : 1;
    for (let i = 1; i <= horizon; i++) {
      const adjacent = index + i * step;
      if (ranges.has(adjacent)) break;
      if (!cache.has(adjacent)) {
        void ensure(adjacent, direction);
        break;
      }
    }
  }
  let loadingHead;
  function show(index, direction = 0) {
    if (!hasFrames()) return;
    index = clamp(index, state.run.firstFrame, state.run.count - 1);
    const data = getFrame(index);
    if (data) {
      loadingHead = null;
      shown = { index, disp: data };
    }
    emit({
      frame: index,
      time: Number.isFinite(times[index]) ? times[index] : null,
      shownFrame: shown?.index ?? -1,
      buffering: !data,
    });
    if (data) {
      prefetch(index, direction);
      return;
    }
    const epoch = domainEpoch;
    if (loadingHead?.index === index && loadingHead.epoch === epoch) return;
    const request = { index, epoch };
    loadingHead = request;
    void ensure(index, direction).then((values) => {
      if (loadingHead !== request || epoch !== domainEpoch || head.frame !== index) return;
      loadingHead = null;
      if (values) {
        shown = { index, disp: values };
        emit({ ...head, shownFrame: index, buffering: false }, true);
      }
      if (epoch !== domainEpoch || head.frame !== index) return;
      // Live metadata may have advanced several steps during this transfer.
      if (state.playback.mode === "follow-live" && index < state.run.count - 1) syncHead();
      else if (values) prefetch(index, direction);
    });
  }
  function syncHead() {
    if (!hasFrames()) return;
    if (state.playback.mode === "follow-live") {
      // At most one outstanding live target. Continuous progress cannot starve the display.
      if (loadingHead?.epoch !== domainEpoch) show(state.run.count - 1, -1);
    } else if (head.frame < state.run.firstFrame || head.buffering)
      show(Math.max(head.frame, state.run.firstFrame));
    else emit(head, true);
  }

  function domain(firstFrame) {
    if (firstFrame < state.run.firstFrame) return;
    if (firstFrame !== state.run.firstFrame) {
      invalidateFrames();
      set({
        run: {
          ...state.run,
          firstFrame,
          geometry: null,
          modelId: null,
          summary: null,
          peak: 0,
          peakFrame: -1,
          histories: new Map<number, Resource<NodeHistory>>(),
          reactions: resource<Reactions>(),
          envelope: resource<Envelope>(),
        },
        model: { ...state.model, ...details() },
        plots: { ...state.plots, data: new Map() },
        organization: {
          ...state.organization,
          hidden: new Set(),
          hiddenBeforeGroups: new Set(),
          isolated: null,
        },
        view: { ...state.view, ...newVisibility() },
      });
      emit(cleanHead(), true);
    }
    void geometry();
  }
  async function geometry() {
    const epoch = domainEpoch;
    if (geometryEpoch === epoch || geometryRequest?.epoch === epoch) return;
    const request = { epoch };
    geometryRequest = request;
    try {
      const model = await api.runGeometry(state.run.id);
      if (domainEpoch !== epoch) return;
      geometryEpoch = epoch;
      const previousModelId = app.currentModel().modelId;
      const sameScript = state.run.path === state.script?.path;
      const modelId =
        model.modelId ??
        (sameScript && !state.run.stale && !state.model.stale && !state.run.firstFrame
          ? state.model.modelId
          : null);
      // The run frequently returns the exact snapshot already under inspection.
      // Keep the renderer, detail rows and selection mounted across that handoff.
      const previous = app.currentModel().geometry;
      const unchanged = !!model.modelId && modelId === previousModelId && !!previous;
      const geometry = unchanged ? previous : model.geometry;
      diagonal(geometry);
      const nodes = nodeIndex(geometry),
        elements = elementIndex(geometry);
      const selected = state.selection;
      let selection = selected;
      if (!unchanged) {
        const valid = (pick: Pick) => (pick.kind === "node" ? nodes : elements).has(pick.tag);
        const remaining = [
          ...Array.from(selected.nodes, (tag) => ({ kind: "node" as const, tag })),
          ...Array.from(selected.elements, (tag) => ({ kind: "element" as const, tag })),
        ].filter(valid);
        selection = {
          nodes: new Set(remaining.filter((p) => p.kind === "node").map((p) => p.tag)),
          elements: new Set(remaining.filter((p) => p.kind === "element").map((p) => p.tag)),
          primary: selected.primary && valid(selected.primary) ? selected.primary : (remaining[0] ?? null),
          hover: null,
        };
      }
      set({
        selection,
        ...(!unchanged ? { navigation: cleanNavigation() } : {}),
        run: {
          ...state.run,
          ...model,
          geometry,
          modelId,
          summary: model.summary ?? (modelId && modelId === state.model.modelId ? state.model.summary : null),
        },
        ...(!unchanged || (sameScript && !state.run.stale && state.model.stale)
          ? {
              model: {
                ...state.model,
                ...(!unchanged ? details() : {}),
                stale: sameScript && !state.run.stale ? false : state.model.stale,
              },
            }
          : {}),
        ...(state.modes.modelId != null && modelId !== state.modes.modelId ? { modes: cleanModes() } : {}),
      });
      if (
        TERMINAL.includes(state.run.status) &&
        state.playback.mode === "paused" &&
        head.frame < 0 &&
        state.run.peakFrame >= 0
      )
        show(state.run.peakFrame);
      else syncHead();
      refreshResults(TERMINAL.includes(state.run.status));
      void app.loadModelMetadata(true);
      void refreshEngineering();
    } catch (error) {
      if (epoch === domainEpoch && error.status !== 404) patch("run", { error: error.message });
    } finally {
      if (geometryRequest === request) geometryRequest = null;
    }
  }
  function metadata(meta) {
    const old = state.run;
    if (meta.firstFrame < old.firstFrame || meta.count < old.count) return;
    if (meta.firstFrame !== old.firstFrame || (meta.count && geometryEpoch !== domainEpoch))
      domain(meta.firstFrame);
    if (meta.count === old.count) return;
    if (times.length < meta.count) {
      const size = Math.max(meta.count, times.length * 2, 128);
      const t = new Float64Array(size).fill(NaN),
        p = new Float32Array(size).fill(NaN),
        c = new Float64Array(size).fill(NaN);
      t.set(times);
      p.set(peaks);
      c.set(clocks);
      times = t;
      peaks = p;
      clocks = c;
    }
    const start = meta.count - meta.times.length;
    times.set(meta.times, start);
    peaks.set(meta.peaks, start);
    let { peak, peakFrame } = state.run;
    for (let i = Math.max(start, meta.firstFrame); i < meta.count; i++) {
      if (peakFrame < 0 || peaks[i] > peak) {
        peak = peaks[i] || 0;
        peakFrame = i;
      }
      const dt = times[i] - times[i - 1];
      clocks[i] = i === meta.firstFrame ? 0 : (clocks[i - 1] || 0) + (dt > 0 ? dt : 1 / FALLBACK_FPS);
    }
    patch("run", {
      count: meta.count,
      times: times.subarray(0, meta.count),
      peaks: peaks.subarray(0, meta.count),
      peak,
      peakFrame,
    });
    syncHead();
    if (isLive(state)) refreshResults();
  }

  function severity(e) {
    if (e.kind === "log") {
      if (
        e.stream === "stderr" ||
        /\berror\b|can't read|invalid command name|while executing|\(file ".*" line \d+\)/i.test(e.text)
      )
        return "error";
      if (/\bwarn(?:ing)?\b/i.test(e.text)) return "warn";
    }
    return e.kind === "error" ||
      (e.kind === "analyze" && e.rc !== 0) ||
      (e.kind === "status" && e.status === "failed")
      ? "error"
      : "info";
  }
  function events(status, batch) {
    let { wallMs, exitCode, progress, error, lines, dropped, monitorMotions } = state.run;
    const calls = new Map(state.run.calls.map((c) => [c.call, c]));
    let failedCalls = state.run.failedCalls;
    let errorLocation = state.run.errorLocation;
    let latestDomain,
      callChanged = false,
      statusEvent = false;
    if (batch.length) lines = lines.slice();
    // Collect one page before merging. Restoring thousands of one-step calls
    // must not rebuild the complete input record after every call.
    const pendingMotions = new Map<number, MonitorMotion>();
    batch = normalizeMonitorEvents(batch);
    for (const event of batch) {
      const e = { ...event, level: severity(event) };
      lines.push(e);
      if (e.kind === "model") {
        latestDomain = eventDomain = e.firstFrame;
        eventModel++;
        progress = null;
        monitorMotions = [];
        pendingMotions.clear();
      }
      if (e.kind === "status") {
        wallMs = e.wallMs ?? wallMs;
        exitCode = e.exitCode ?? exitCode;
        statusEvent = true;
      }
      if (e.kind === "error") {
        errorLocation = e;
        error = e.message;
      }
      if (e.kind === "log" && e.level === "error" && !errorLocation) error = e.text;
      if (!["analyze-start", "progress", "analyze"].includes(e.kind)) continue;
      const old = calls.get(e.call),
        prev = calls.get(e.call - 1);
      if (old?.rc != null && e.kind !== "analyze") continue;
      const callModel = old?.model ?? eventModel;
      const steps = e.steps ?? old?.steps ?? (Number(e.command?.match(/^analyze\s+(\d+)/)?.[1]) || null);
      const command = e.command ?? old?.command ?? "";
      const dt = Number(command.match(/^analyze\([^,]+,\s*([^,)]+)/)?.[1] ?? command.trim().split(/\s+/)[2]);
      const kind = Number.isFinite(dt) ? "transient" : "static";
      const firstFrame = old?.firstFrame ?? Math.max(prev?.endFrame ?? 0, eventDomain);
      // A static preload may span many increments. Carry its last saved state
      // across split transient calls and retries, never across a model wipe.
      const gravityFrame =
        kind !== "transient" || !prev || prev.model !== callModel
          ? null
          : prev.kind === "transient"
            ? prev.gravityFrame
            : prev.rc === 0 && prev.endFrame > prev.firstFrame && prev.endFrame === firstFrame
              ? firstFrame - 1
              : null;
      const finishedSteps = e.kind === "analyze" ? Math.max(0, e.frames - firstFrame) : null;
      if (e.kind === "analyze" && e.rc !== 0 && old?.rc == null) failedCalls = [...failedCalls, e.call];
      const call = {
        call: e.call,
        command,
        kind,
        dt: kind === "transient" ? dt : null,
        steps,
        stepsDone: e.step ?? (e.rc === 0 ? steps : null) ?? finishedSteps ?? old?.stepsDone ?? 0,
        rate: e.stepsPerSec ?? old?.rate ?? null,
        rc: e.rc ?? old?.rc ?? null,
        startMs: old?.startMs ?? e.ms,
        wallMs: Math.max(0, e.ms - (old?.startMs ?? e.ms)),
        startTime: old?.startTime ?? prev?.endTime ?? 0,
        endTime: e.time ?? old?.endTime ?? null,
        patternFactors: e.patternFactors ?? old?.patternFactors ?? null,
        monitor: mergeMonitor(old?.monitor, e.monitor, e.kind === "analyze"),
        model: callModel,
        gravityFrame,
        firstFrame,
        endFrame: e.frames ?? old?.endFrame ?? null,
      };
      if (
        (e.kind === "progress" && old?.endTime == null && kind === "transient") ||
        (e.time != null && e.time < call.startTime)
      ) {
        call.startTime = Number.isFinite(dt) ? e.time - call.stepsDone * dt : e.time;
      }
      if (callModel === eventModel) {
        for (const motion of e.monitor?.motions ?? []) {
          let pending = pendingMotions.get(motion.axis);
          if (!pending) {
            pending = { axis: motion.axis, times: [], values: [] };
            pendingMotions.set(motion.axis, pending);
          }
          for (let i = 0; i < motion.times.length; i++) {
            pending.times.push(motion.times[i]);
            pending.values.push(motion.values[i]);
          }
        }
      }
      calls.set(e.call, call);
      callChanged = true;
      if (callModel === eventModel) {
        if (e.kind !== "analyze") progress = call;
        else if (progress?.call === e.call) progress = null;
      }
    }
    monitorMotions = mergeMotions(monitorMotions, [...pendingMotions.values()]);
    const newest = batch.at(-1);
    if (progress && newest) {
      const wallMs = Math.max(0, newest.ms - progress.startMs);
      if (wallMs !== progress.wallMs) {
        progress = { ...progress, wallMs };
        calls.set(progress.call, progress);
        callChanged = true;
      }
      if (TERMINAL.includes(status)) progress = null;
    }
    if (lines.length > MAX_LOG) {
      dropped += lines.length - MAX_LOG;
      lines = lines.slice(-MAX_LOG);
    }
    if (latestDomain != null) domain(latestDomain);
    if (TERMINAL.includes(status) && state.activeRun?.id === state.run.id) set({ activeRun: null });
    const outcome = status === "completed" && failedCalls.length ? "completed-with-failures" : status;
    if (state.run.id) {
      const record = runRecords.get(state.run.id) ?? {};
      runRecords.set(state.run.id, { ...record, outcome });
    }
    patch("run", {
      status,
      outcome,
      failedCalls,
      wallMs,
      exitCode,
      error,
      errorLocation,
      lines,
      dropped,
      progress,
      elapsed: wallMs ?? Date.now() - state.run.startedAt,
      calls: callChanged ? [...calls.values()] : state.run.calls,
      monitorMotions,
      monitorDomain: eventDomain,
      etaSeconds:
        progress?.rate > 0 && progress.steps != null
          ? Math.max(0, (progress.steps - progress.stepsDone) / progress.rate)
          : null,
    });
    if (
      batch.some((event) => ["analyze-start", "capture-stopped", "model", "analyze"].includes(event.kind)) ||
      statusEvent
    ) {
      void refreshEngineering();
      // The domain geometry owns metadata. Analyze calls do not change its groups.
    } else if (progress && Date.now() - lastFieldRefresh >= 750) {
      void refreshEngineering();
    }
    if (statusEvent) {
      void app.loadRuns();
      if (
        TERMINAL.includes(status) &&
        state.script?.path === state.run.path &&
        !state.edit.dirty &&
        !state.edit.dirtyFiles.length
      )
        void app.warmPlan();
    }
  }

  function watch(id) {
    const epoch = runEpoch;
    stopWatch = api.watchRun(id, {
      onEvents: (status, batch) => {
        if (epoch === runEpoch) events(status, batch);
      },
      onMeta: (meta) => {
        if (epoch === runEpoch) metadata(meta);
      },
      onError: (error) => {
        if (epoch !== runEpoch) return;
        patch("run", { error: error.message });
      },
      onEnd: () => {
        if (epoch !== runEpoch) return;
        if (state.activeRun?.id === id) set({ activeRun: null });
        stopWatch = null;
        if (isLive(state)) patch("run", { status: "failed", outcome: "failed" });
        const following = state.playback.mode === "follow-live";
        playback("paused");
        if (following && hasFrames()) show(state.run.count - 1);
        else if (state.run.peakFrame >= 0 && head.frame < 0) show(state.run.peakFrame);
        void app.loadOutputs(true);
        void app.loadScripts().then(() => {
          if (epoch === runEpoch && state.run.path === state.script?.path)
            void app.loadScriptTree(app.scriptRoots()[0] ?? state.run.path, true);
        });
        refreshResults(true);
        void refreshEngineering();
      },
    });
  }

  function load(key, read, write, fetchData, valid, { force = false, live = false, interval = 750 } = {}) {
    if (pending.has(key)) {
      const task = pending.get(key);
      return force && live && !isLive(state)
        ? task.then((value) =>
            valid() ? load(key, read, write, fetchData, valid, { force, live, interval }) : value,
          )
        : task;
    }
    const old = read() ?? resource();
    if (
      !force &&
      (old.unsupported ||
        (old.status === "ready" && (!live || !isLive(state))) ||
        (live && isLive(state) && Date.now() - (refreshed.get(key) ?? -Infinity) < interval))
    )
      return Promise.resolve(old);
    const loading = resource("loading");
    if (live) refreshed.set(key, Date.now());
    const task = Promise.resolve()
      .then(fetchData)
      .then(
        (data) => resource("ready", data),
        (error) => resource("error", null, error),
      )
      .then((value) => {
        // A transient refresh failure must not blank the last valid live result.
        if (valid()) {
          if (live && isLive(state) && old.status === "ready" && value.status === "error") return old;
          write(value);
        } else if (read() === loading) write(resource());
        return value;
      })
      .finally(() => {
        if (pending.get(key) === task) pending.delete(key);
      });
    pending.set(key, task);
    if (old.status !== "ready") write(loading);
    return task;
  }
  function modelResource(name, tag, method, force) {
    const context = app.currentModel(),
      epoch = domainEpoch,
      open = openEpoch;
    const id = context.modelId;
    const mapped = tag != null;
    return load(
      JSON.stringify(["model", open, epoch, id, name, tag]),
      () => (mapped ? state.model[name].get(tag) : state.model[name]),
      (value) => (mapped ? updateMap("model", name, tag, value) : patch("model", { [name]: value })),
      () => {
        if (id == null) throw Object.assign(new Error("Model details unavailable"), { unsupported: true });
        return mapped ? api[method](id, tag) : api[method](id);
      },
      () =>
        open === openEpoch &&
        epoch === domainEpoch &&
        id === app.currentModel().modelId &&
        context.geometry === app.currentModel().geometry,
      { force },
    );
  }
  function resultResource(name, tag, method, force) {
    const { id } = state.run;
    if (!id) return Promise.resolve(resource());
    const epoch = domainEpoch,
      mapped = tag != null;
    if (!hasFrames()) {
      const old = mapped ? state.run[name].get(tag) : state.run[name];
      if (old && old.status !== "idle") return Promise.resolve(old);
      const value = resource(isLive(state) ? "loading" : "idle");
      if (mapped) updateMap("run", name, tag, value);
      else patch("run", { [name]: value });
      return Promise.resolve(value);
    }
    return load(
      JSON.stringify(["result", epoch, name, tag]),
      () => (mapped ? state.run[name].get(tag) : state.run[name]),
      (value) => {
        if (name === "envelope" && value.data) {
          const g = displayGeometry(state);
          if (g) nodeIndex(g);
          rememberEnvelope(value.data);
        }
        if (mapped) updateMap("run", name, tag, value);
        else patch("run", { [name]: value });
        if (name === "envelope") emit(head, true);
        if (value.status === "loading") return;
        for (const spec of state.plots.series) {
          if (
            (name === "histories" && spec.kind === "node" && spec.tag === tag) ||
            (name === "reactions" && spec.kind === "reaction")
          ) {
            const data = value.data;
            updateMap(
              "plots",
              "data",
              spec.id,
              data ? resource("ready", { x: data.times, y: data[spec.component] }) : value,
            );
          }
        }
      },
      () => (mapped ? api[method](id, tag) : api[method](id)),
      () => epoch === domainEpoch,
      {
        force: name === "envelope" && isLive(state) ? false : force,
        live: true,
        interval: name === "envelope" ? 2000 : 750,
      },
    );
  }
  function viewWantsEnvelope() {
    return (
      state.view.resultMode === "envelope" ||
      (COMPONENTS.includes(state.view.colorBy) && state.view.legendRange.mode === "run")
    );
  }
  function refreshResults(force = false) {
    if (!hasFrames()) return;
    for (const tag of state.run.histories.keys()) void app.loadNodeHistory(tag, force);
    if (state.run.reactions.status !== "idle") void app.loadReactions(force);
    if ((wantsEnvelope || viewWantsEnvelope()) && (!force || !finalEnvelope)) void app.loadEnvelope(force);
    if (force)
      for (const spec of state.plots.series) if (spec.kind === "output") void app.loadSeries(spec.id, true);
  }
  function alignOutputRows(data) {
    const { firstFrame, count } = state.run;
    const { frameStart, frameStop, stride, rows, totalRows } = data ?? {};
    if (!(
      Number.isInteger(frameStart) &&
      frameStart >= firstFrame &&
      frameStop <= count &&
      stride > 0 &&
      frameStop - frameStart === totalRows &&
      rows.length === Math.ceil(totalRows / stride) &&
      rows.length
    )) {
      return {
        frames: null,
        times: null,
        reason: "Recorder rows cannot be matched to committed frames from its declaration and row count.",
      };
    }
    return { frames: Int32Array.from(rows, (_, i) => frameStart - firstFrame + i * stride + 1), times: null };
  }
  async function seriesData(spec, force) {
    const epoch = domainEpoch;
    if (!state.run.id) return resource();
    let result, data;
    if (spec.kind === "node") result = await app.loadNodeHistory(spec.tag, force);
    else if (spec.kind === "reaction") result = await app.loadReactions(force);
    else {
      const withoutTime = spec.timeColumn === null;
      result = await app.readOutput(
        spec.name,
        { cols: withoutTime ? [spec.column] : [spec.timeColumn ?? 0, spec.column], maxRows: spec.maxRows },
        force,
      );
      if (result.data) {
        if (withoutTime) {
          const aligned = alignOutputRows(result.data);
          data = {
            x: aligned.frames ?? result.data.rows.map((_, i) => i * result.data.stride + 1),
            y: result.data.rows.map((row) => row[0]),
            xKind: aligned.frames ? "frame" : "row",
            reason: aligned.reason,
          };
        } else data = { x: result.data.rows.map((row) => row[0]), y: result.data.rows.map((row) => row[1]) };
      }
    }
    if (!data && result.data) data = { x: result.data.times, y: result.data[spec.component] };
    const value = data ? resource("ready", data) : result;
    if (
      epoch === domainEpoch &&
      state.plots.series.includes(spec) &&
      (data || !isLive(state) || !state.plots.data.get(spec.id)?.data)
    )
      updateMap("plots", "data", spec.id, value);
    return value;
  }

  function byClock(time, direction) {
    let lo = state.run.firstFrame,
      hi = state.run.count - 1;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (clocks[mid] <= time) lo = mid;
      else hi = mid - 1;
    }
    return direction < 0 && clocks[lo] < time && lo + 1 < state.run.count ? lo + 1 : lo;
  }
  function tick(now) {
    animation = null;
    if (state.playback.mode !== "playing") return;
    const dt = Math.max(0, (now - (lastTick ?? now)) / 1000);
    lastTick = now;
    if (hasFrames()) {
      const { firstFrame, count } = state.run;
      const end = count - 1;
      if (head.frame < firstFrame || head.buffering) show(Math.max(head.frame, firstFrame));
      else {
        const speed = state.playback.speed,
          direction = Math.sign(speed);
        playClock = (playClock ?? clocks[head.frame]) + dt * speed;
        if (playClock < 0 || playClock > clocks[end]) {
          if (state.playback.loop) {
            const restart = direction > 0 ? firstFrame : end;
            playClock = clocks[restart];
            show(restart, direction);
          } else {
            const boundary = direction > 0 ? end : firstFrame;
            playClock = clocks[boundary];
            show(boundary, direction);
            if (!isLive(state) || direction < 0) app.pause();
          }
        } else {
          const index = byClock(playClock, direction);
          if (index !== head.frame) show(index, direction);
        }
      }
    }
    if (state.playback.mode === "playing") animation = scheduler.request(tick);
  }
  function playback(mode) {
    if (animation != null) scheduler.cancel(animation);
    animation = null;
    playClock = lastTick = undefined;
    if (state.playback.mode !== mode) patch("playback", { mode });
    if (mode === "playing") {
      prefetch(head.frame, Math.sign(state.playback.speed));
      animation = scheduler.request(tick);
    }
    if (mode === "follow-live") syncHead();
  }
  function diagonal(g) {
    if (!diagonals.has(g)) {
      const min = [Infinity, Infinity, Infinity],
        max = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < g.coords.length; i++) {
        const k = i % 3;
        min[k] = Math.min(min[k], g.coords[i]);
        max[k] = Math.max(max[k], g.coords[i]);
      }
      diagonals.set(g, g.coords.length ? Math.hypot(...max.map((v, k) => v - min[k])) || 1 : 1);
    }
    return diagonals.get(g);
  }
  function rememberEnvelope(data) {
    if (envelopes.has(data)) return;
    const disp = new Float32Array((data.length * 3) / 4);
    let peak = 0;
    const components = [0, 0, 0];
    for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
      disp[j] = data[i];
      disp[j + 1] = data[i + 1];
      disp[j + 2] = data[i + 2];
      for (let k = 0; k < 3; k++) components[k] = Math.max(components[k], data[i + k]);
      peak = Math.max(peak, data[i + 3]);
    }
    envelopes.set(data, { disp, peak, components });
  }

  function engineeringRead(slice, bucket, key, loader, force?, scope?, revisionKey?, guard = () => true) {
    const id = state.run.id,
      first = state.run.firstFrame,
      epoch = domainEpoch;
    if (!scope && !id) return Promise.resolve(resource());
    const owner = scope ? scope() : [id, epoch];
    const read = () => (key == null ? state[slice][bucket] : state[slice][bucket].get(key));
    const write = (value) => {
      if (bucket === "interiors" || bucket === "storeys" || bucket === "diagrams") {
        const map = new Map(state.engineering[bucket]);
        map.delete(key);
        map.set(key, value);
        // Replaying should reuse profiles. Bound memory by both frame and level count.
        const capacity =
          bucket === "storeys"
            ? clamp(Math.floor(32768 / (state.organization.metadata.data?.levels.length || 128)), 16, 512)
            : bucket === "diagrams"
              ? 256
              : 5;
        while (map.size > capacity) map.delete(map.keys().next().value);
        patch(slice, { [bucket]: map });
      } else if (key == null) patch(slice, { [bucket]: value });
      else updateMap(slice, bucket, key, value);
    };
    return load(
      JSON.stringify([slice, bucket, owner, key, revisionKey]),
      read,
      write,
      () => loader(id, first),
      () => guard() && (scope ? owner === scope() : epoch === domainEpoch && id === state.run.id),
      { force, live: slice === "fields" && (bucket === "manifest" || bucket === "envelopes") },
    );
  }

  async function refreshEngineering() {
    const epoch = domainEpoch;
    lastFieldRefresh = Date.now();
    const manifest = await app.loadFields(true);
    if (epoch !== domainEpoch || manifest?.data?.firstFrame !== state.run.firstFrame) return;
    const { scriptMtime, outcome } = manifest.data;
    for (const info of manifest.data.fields) {
      const cached = state.fields.envelopes.get(info.id);
      // Only rotations are preloaded. Keep other requested envelopes current through the final step.
      if (info.id === "nodeRotation") void app.loadFieldLayout(info.id);
      else if (!cached) continue;
      if (info.option.envelope && info.samples > (cached?.data?.count ?? 0))
        void app.loadFieldEnvelope(info.id, true);
    }
    const script = state.run.script;
    if (script && scriptMtime != null && script.mtime !== scriptMtime) {
      const identity = { ...script, mtime: scriptMtime };
      const latest = state.script?.path === identity.path ? state.source.data?.mtime : null;
      patch("run", { script: identity, stale: state.run.stale || (latest != null && latest > scriptMtime) });
      const record = runRecords.get(state.run.id);
      runRecords.set(state.run.id, { ...record, script: identity });
    }
    if (outcome && TERMINAL.includes(state.run.status) && manifest.data.status === state.run.status)
      patch("run", { outcome });
    const pick = state.selection.primary;
    if (pick?.kind === "element" && state.engineering.pairs.has(pick.tag))
      void app.loadResponsePairs(pick.tag, true);
  }

  let sourceVersion = 0,
    evictionExpected,
    dismissedEviction;
  function visibleRetention(retention) {
    const notice = retention.lastEvicted;
    return { ...retention, lastEvicted: notice && notice.byRunId !== dismissedEviction ? notice : null };
  }
  function stalePlan() {
    sourceVersion++;
    evictionExpected = undefined;
    if (!state.capture.planStale) patch("capture", { planStale: true });
  }
  async function preparePlan(path) {
    while (state.script?.path === path && (state.edit.dirty || state.edit.dirtyFiles.length)) {
      if (state.edit.dirty) {
        const saved = await app.saveSource();
        if (saved?.error) throw saved.error;
      }
      if (state.edit.dirtyFiles.length) {
        const saved = await app.runCommand("editor.save-includes");
        if (saved !== true) throw new Error("Save the edited include files before planning this run.");
      }
    }
  }
  const context = {
    get: () => state,
    patch,
    read: engineeringRead,
    resource,
    get app() {
      return app;
    },
    preparePlan,
    sourceVersion: () => sourceVersion,
  };
  const fieldState = createFieldState(api, context, fieldCacheBytes);
  const captureState = createCaptureState(api, context);
  const core = {
    /** Read the app snapshot. The playhead has a separate channel. */
    getState: () => state,
    getSetting: (key: string) => storage?.getItem(key) ?? null,
    setSetting: (key: string, value: string) => storage?.setItem(key, value),
    diagnostics: (query: DiagnosticsQuery = {}) =>
      api.diagnostics?.(query) ?? Promise.resolve({ items: [], total: 0 }),
    /**
     * Read a selected value immediately and thereafter on Object.is changes.
     * Callback receives (value, snapshot). Return a scalar or stable reference
     * from the selector. Returns an unsubscribe function.
     */
    select<T>(selector: (snapshot: Snapshot) => T, callback: (value: T, snapshot: Snapshot) => void) {
      let current = selector(state);
      const sub = (snapshot: Snapshot) => {
        const next = selector(snapshot);
        if (Object.is(next, current)) return;
        current = next;
        callback(current, snapshot);
      };
      subscriptions.add(sub);
      callback(current, state);
      return () => subscriptions.delete(sub);
    },
    /** Read the cursor. shownFrame can lag frame while buffering. */
    getPlayhead: () => head,
    /** Subscribe immediately and on changes to {frame,time,shownFrame,buffering}. */
    subscribePlayhead(callback: (value: ReturnType<typeof cleanHead>) => void) {
      cursorSubscriptions.add(callback);
      callback(head);
      return () => cursorSubscriptions.delete(callback);
    },
    subscribeFrameCache(callback: () => void) {
      cacheSubscriptions.add(callback);
      return () => cacheSubscriptions.delete(callback);
    },
    setPointer(value) {
      pointer = value;
      for (const callback of pointerSubscriptions) callback(pointer);
    },
    subscribePointer(callback) {
      pointerSubscriptions.add(callback);
      callback(pointer);
      return () => pointerSubscriptions.delete(callback);
    },
    setOpenGuard(fn) {
      openGuard = fn;
    },
    revealSource({ path, line, column }) {
      patch("edit", { reveal: { path, line, column, seq: ++revealSeq } });
    },
    /** Load engine metadata, catalog and history at startup. */
    async init() {
      await Promise.all([
        app.loadScripts(),
        app.loadRuns(),
        api.meta().then(
          (meta) => set({ meta, metaError: null }),
          (error) => set({ metaError: error.message }),
        ),
      ]);
    },
    /** Refresh the catalog in scripts.data. */
    loadScripts: () =>
      load(
        "scripts",
        () => state.scripts,
        (scripts) => set({ scripts }),
        () => api.listScripts(),
        () => true,
        { force: true },
      ),
    /** Read and inspect an entry. Skip inspection when opening it alongside a saved run. */
    async openScript(path, { inspectModel = true } = {}) {
      const request = ++openAttempt;
      if (openGuard && !(await openGuard(path))) return;
      if (request < openRequest) return;
      openRequest = request;
      set({ openError: null });
      let script = state.scripts.data?.find((s) => s.path === path);
      if (!script) {
        try {
          script = await api.openScript(path);
        } catch (error) {
          if (openRequest === request) {
            set({ openError: resource("error", null, error) });
            noteOpenFailure(path, error);
          }
          return;
        }
        if (openRequest !== request) return;
        void app.loadScripts();
      }
      if (state.activeRun) await app.cancel();
      if (request !== openRequest) return;
      const epoch = ++openEpoch;
      captureState.cancel();
      evictionExpected = undefined;
      resetRun();
      stopBackgroundWatch?.();
      stopBackgroundWatch = null;
      const recents = [path, ...state.recents.filter((p) => p !== path)].slice(0, 20);
      set({
        script,
        activeRun: null,
        launching: false,
        recents,
        capture: {
          ...captureResources(resource),
          options: runOptions(state.layout.runPreset),
          steps: null,
          last: state.capture.last,
        },
        source: resource("loading"),
        edit: cleanEdit(),
        run: cleanRun(),
        model: { ...cleanModel(), status: inspectModel ? "loading" : "idle" },
        selection: cleanSelection(),
        navigation: cleanNavigation(),
        organization: {
          ...state.organization,
          hidden: new Set(),
          hiddenBeforeGroups: new Set(),
          isolated: null,
        },
        view: { ...state.view, ...modelView(path), ...newVisibility(), expandProfile: true },
        playback: { ...state.playback, mode: "follow-live" },
        modes: cleanModes(),
        outputs: cleanOutputs(),
        plots: { series: [], data: new Map() },
      });
      emit(cleanHead(), true);
      persist();

      await Promise.all([
        api.readSource(path).then(
          (source) => {
            if (epoch !== openEpoch) return;
            const edit = state.edit.dirty
              ? { ...state.edit, dirty: state.edit.text !== source.text }
              : { ...state.edit, text: source.text };
            set({ source: resource("ready", source), edit });
          },
          (error) => {
            if (epoch === openEpoch) set({ source: resource("error", null, error) });
          },
        ),
        ...(inspectModel ? [inspect(path)] : []),
      ]);
    },
    /** Forget recorded failed opens: one path, or all of them. */
    clearOpenFailures(path?: string) {
      saveOpenFailures(path == null ? [] : state.openFailures.filter((f) => f.path !== path));
    },
    /** Open a recorded failure again. Success marks it resolved; failure counts a repeat. */
    retryOpenFailure(path: string) {
      return app.openScript(path);
    },
    warmPlan() {
      return captureState.actions.requestPlan({
        background: true,
        options: runOptions(state.layout.runPreset),
        steps: null,
        threads: chosenThreads(state.meta, state.layout),
      });
    },
    /** Change the Tcl edit buffer and recalculate its dirty flag. */
    editSource(text) {
      if (text !== state.edit.text) stalePlan();
      patch("edit", { text, dirty: state.source.data?.text !== text, error: null });
    },
    /** Read file text and mtime without opening it in the app. */
    async readFileSource(path) {
      const { text, mtime } = await api.readSource(path);
      return { path, text, mtime };
    },
    /** Save a file and mark the model and displayed run stale. */
    async writeFileSource(path, text) {
      const epoch = openEpoch;
      while (epoch === openEpoch && state.script?.path === path && saveTask?.epoch === epoch) {
        await saveTask.promise;
      }
      if (state.script?.path === path) {
        const previous = state.source.data;
        app.editSource(text);
        const saved = await app.saveSource();
        if (saved?.error) throw saved.error;
        return { path, mtime: (saved?.source ?? previous)?.mtime };
      }
      const root = state.script?.path,
        runPath = state.run.path;
      const { mtime } = await api.saveSource(path, text);
      stalePlan();
      for (const affected of new Set([root, runPath])) {
        if (affected) sourceRevisions.set(affected, revision(affected) + 1);
      }
      const model =
        root && state.script?.path === root && state.model.geometry
          ? { ...state.model, stale: true }
          : state.model;
      const run = runPath && state.run.path === runPath ? { ...state.run, stale: true } : state.run;
      if (model !== state.model || run !== state.run) set({ model, run });
      return { path, mtime };
    },
    /** Track unsaved non-root files, notifying subscribers when membership changes. */
    setDirtyFiles(paths) {
      const dirtyFiles = [...new Set(paths)].filter((path) => path !== state.script?.path);
      const current = state.edit.dirtyFiles;
      if (dirtyFiles.length === current.length && current.every((path) => dirtyFiles.includes(path))) return;
      stalePlan();
      patch("edit", { dirtyFiles });
    },
    /** Save the captured buffer, preserving any newer edits made during the write. */
    async saveSource() {
      if (!state.script || !state.edit.dirty) return;
      const epoch = openEpoch,
        path = state.script.path,
        text = state.edit.text;
      if (saveTask?.epoch === epoch) return saveTask.promise;
      const task: {
        epoch: number;
        promise?: Promise<{ source?: { path: string; mtime: number }; error?: ApiError }>;
      } = { epoch };
      saveTask = task;
      patch("edit", { saving: true, error: null, unsupported: false });
      task.promise = (async () => {
        try {
          const source = await api.saveSource(path, text);
          stalePlan();
          sourceRevisions.set(path, revision(path) + 1);
          const model =
            state.script?.path === path && state.model.geometry
              ? { ...state.model, stale: true }
              : state.model;
          const run = state.run.path === path ? { ...state.run, stale: true } : state.run;
          set({
            model,
            run,
            ...(epoch === openEpoch
              ? {
                  source: resource("ready", { ...source, text }),
                  edit: { ...state.edit, saving: false, dirty: state.edit.text !== text },
                }
              : {}),
          });
          return { source };
        } catch (error) {
          if (epoch === openEpoch)
            patch("edit", { saving: false, error: error.message, unsupported: !!error.unsupported });
          return { error };
        } finally {
          if (saveTask === task) saveTask = null;
        }
      })();
      return task.promise;
    },
    /** Rebuild the open script's model from disk. */
    reinspect() {
      if (!state.script) return undefined;
      if (!state.run.geometry) modeEpoch++;
      patch("model", { status: "loading", error: null });
      return inspect(state.script.path);
    },
    /** Read the displayed geometry, modelId, and model summary. */
    currentModel() {
      if (!displayGeometry(state)) return { geometry: null, modelId: null, summary: null };
      const { geometry, modelId, summary } = state.run.geometry
        ? (state.run as typeof state.run & Partial<Model>)
        : state.model;
      return { geometry, modelId, summary };
    },
    /** Load details into model.nodes, keyed by node tag. */
    loadNode: (tag: number, force?: boolean) => modelResource("nodes", tag, "nodeDetail", force),
    /** Load details into model.elements, keyed by element tag. */
    loadElement: (tag: number, force?: boolean) => modelResource("elements", tag, "elementDetail", force),
    /** Load properties into model.properties. */
    loadProperties: (force?: boolean) => modelResource("properties", null, "properties", force),
    /** Load one section and its fibers into model.sections, keyed by string tag. */
    loadSection: (tag: string | number, force?: boolean) =>
      modelResource("sections", String(tag), "section", force),
    /** Load structural checks into model.checks. */
    loadChecks: (force?: boolean) => modelResource("checks", null, "checks", force),

    /** Start the open script with an optional thread count and capture configuration. Resolves to the accepted run id. */
    async run(options) {
      if (!state.script || runActive(state) || runRequest) return;
      const {
        threads = state.capture.threads,
        useSaved = false,
        capture = state.capture.options ?? undefined,
        steps = state.capture.steps ?? undefined,
        confirmEvict,
      } = typeof options === "number" ? { threads: options } : (options ?? {});
      const request = { epoch: openEpoch, run: runEpoch };
      const current = () => request.epoch === openEpoch && request.run === runEpoch;
      runRequest = request;
      set({ launching: true });
      try {
        while (!useSaved && state.edit.dirty && current()) {
          const saved = await app.saveSource();
          if (saved?.error?.unsupported) throw Object.assign(saved.error, { needsDecision: "cannot-save" });
          if (saved?.error) throw saved.error;
        }
        if (!current()) return;
        const path = state.script.path,
          runRevision = revision(path);
        const script = scriptIdentity(path, state.source.data?.mtime),
          startedAt = Date.now();
        const plan =
          !state.capture.planStale && JSON.stringify(capture) === JSON.stringify(state.capture.options)
            ? state.capture.plan.data
            : null;
        let id, failure;
        try {
          id = await api.startRun(
            path,
            threads,
            capture ?? undefined,
            steps ?? undefined,
            confirmEvict,
            state.view.units,
          );
        } catch (error) {
          if (error.needsDecision === "would-evict") {
            if (current()) {
              evictionExpected = error.expectedBytes;
              patch("runHistory", {
                retention: visibleRetention(
                  error.retention ?? { ...state.runHistory.retention, wouldEvict: error.run },
                ),
              });
            }
            throw error;
          }
          // A rejected launch has no replacement results. Keep the current run in view.
          if (current() && state.run.id) throw error;
          failure = error;
        }
        if (!current()) {
          if (id) await api.cancelRun(id);
          return;
        }
        evictionExpected = undefined;
        const clearDetails = app.currentModel().modelId !== state.model.modelId;
        resetRun(!clearDetails && !state.model.stale);
        const usedSaved = useSaved === true,
          status = failure ? "failed" : "running";
        const run = {
          ...cleanRun(),
          id: id ?? null,
          units: { ...state.view.units },
          number: id ? runNumber(id) : null,
          path,
          status,
          outcome: status,
          usedSaved,
          script,
          startedAt,
          capturePlan: plan,
        };
        if (failure) {
          run.error = failure.message;
          if (failure.log)
            run.lines = [{ seq: 0, ms: 0, kind: "log", level: "error", stream: "stderr", text: failure.log }];
        }
        set({
          run,
          activeRun: id
            ? { id, number: run.number, startedAt, count: 0, cancelling: false, error: null }
            : null,
          ...(clearDetails ? { model: { ...state.model, ...details() } } : {}),
          outputs: cleanOutputs(),
          plots: { ...state.plots, data: new Map() },
          playback: { ...state.playback, mode: failure ? "paused" : "follow-live" },
        });
        emit(cleanHead(), true);
        if (!id) return;
        runRecords.set(id, { script, revision: runRevision, usedSaved });
        watch(id);
        void app.loadLastCapture(path, true);
        void app.loadRuns();
        return id;
      } finally {
        if (runRequest === request) {
          runRequest = null;
          set({ launching: false });
        }
      }
    },

    /**
     * Cancel the active run, displayed or in the background. Received results remain available.
     * activeRun.cancelling stays set until the run ends, so repeated requests are ignored.
     */
    async cancel() {
      const id = state.activeRun?.id;
      if (!id || state.activeRun?.cancelling) return;
      set({ activeRun: { ...state.activeRun, cancelling: true, error: null } });
      try {
        await api.cancelRun(id);
      } catch (error) {
        if (state.activeRun?.id !== id) return;
        set({ activeRun: { ...state.activeRun, cancelling: false, error: error.message } });
        if (state.run.id === id) patch("run", { error: error.message });
      }
    },
    /** Read elapsed milliseconds including time since the most recent progress event. */
    elapsed() {
      const run = state.run;
      return run.wallMs ?? (isLive(state) && run.startedAt ? Date.now() - run.startedAt : run.elapsed);
    },

    /** Refresh the newest-first history in runHistory.data. */
    loadRuns: () =>
      load(
        "runs",
        () => state.runHistory,
        (runHistory) =>
          set({
            runHistory: {
              ...runHistory,
              retention: visibleRetention(runHistory.data?.retention ?? state.runHistory.retention),
            },
          }),
        async () => {
          const { runs: rows, retention } = api.runHistory
            ? await api.runHistory(
                evictionExpected ??
                  (state.capture.planStale ? 0 : (state.capture.plan.data?.totalBytes ?? 0)),
              )
            : { runs: await api.listRuns() };
          for (let i = rows.length - 1; i >= 0; i--) runNumber(rows[i].runId);
          return Object.assign(
            rows.map((row) => ({
              ...row,
              outcome: row.outcome ?? runRecords.get(row.runId)?.outcome ?? row.status,
            })),
            { retention },
          );
        },
        () => true,
        { force: true },
      ),
    /** Dismiss the eviction notice for this browser session. */
    dismissEviction() {
      const retention = state.runHistory.retention;
      if (!retention.lastEvicted) return;
      dismissedEviction = retention.lastEvicted.byRunId;
      patch("runHistory", { retention: visibleRetention(retention) });
    },
    /** Read the immutable script revision and sidecar of a retained run. */
    async loadRunSource(id = state.run.id) {
      if (!id || !api.runSource) return resource();
      try {
        return resource("ready", await api.runSource(id));
      } catch (error) {
        return resource("error", null, error);
      }
    },
    /** Save a retained run or return it to the session cache. */
    async pinRun(id, pinned) {
      const updated = await api.pinRun(id, pinned);
      await pending.get("runs");
      await app.loadRuns();
      return updated;
    },
    /** Remove a retained run explicitly. */
    async deleteRun(id) {
      await api.deleteRun(id);
      if (
        state.run.id === id ||
        state.runHistory.data?.some((row) => row.runId === state.run.id && row.parentRunId === id)
      ) {
        resetRun();
        set({
          run: cleanRun(),
          selection: cleanSelection(),
          navigation: cleanNavigation(),
          outputs: cleanOutputs(),
          plots: { series: [], data: new Map() },
        });
        emit(cleanHead(), true);
      }
      await pending.get("runs");
      await app.loadRuns();
    },
    /** Switch the displayed run and replay its events and metadata from their initial cursor. */
    displayRun(id) {
      if (id === state.run.id) return;
      const info = state.runHistory.data?.find((r) => r.runId === id);
      if (state.activeRun && state.activeRun.id === state.run.id) {
        const background = state.activeRun.id;
        stopBackgroundWatch?.();
        let failed = false;
        // A quick return to the live run can precede the next metadata response.
        const count = Math.max(state.activeRun.count, state.run.count);
        patch("activeRun", { count });
        const finish = async () => {
          if (state.activeRun?.id === background) set({ activeRun: null });
          stopBackgroundWatch?.();
          stopBackgroundWatch = null;
          await pending.get("runs");
          await app.loadRuns();
        };
        stopBackgroundWatch = api.watchRun(background, {
          onEvents(status, batch) {
            failed ||= batch.some((event) => event.kind === "analyze" && event.rc !== 0);
            if (!TERMINAL.includes(status)) return;
            const record = runRecords.get(background) ?? {};
            const outcome = status === "completed" && failed ? "completed-with-failures" : status;
            runRecords.set(background, { ...record, outcome });
            void finish();
          },
          onMeta(meta) {
            if (state.activeRun?.id === background && meta.count > state.activeRun.count)
              set({ activeRun: { ...state.activeRun, count: meta.count } });
          },
          onError() {},
          onEnd: finish,
        });
      } else if (state.activeRun?.id === id) {
        stopBackgroundWatch?.();
        stopBackgroundWatch = null;
      }
      resetRun();
      const record = runRecords.get(id);
      const script = record?.script ?? scriptIdentity(info?.path, info?.scriptMtime ?? info?.mtime);
      const currentMtime = state.script?.path === script?.path ? state.source.data?.mtime : null;
      const stale =
        !!script &&
        (revision(script.path) > (record?.revision ?? 0) ||
          (script.mtime != null && currentMtime != null && currentMtime > script.mtime));
      set({
        view: {
          ...state.view,
          units: { ...(info?.units ?? modelView(info?.path ?? state.script?.path).units) },
        },
        run: {
          ...cleanRun(),
          id,
          number: runNumber(id),
          units: info?.units,
          provenance: info?.provenance,
          script,
          path: script?.path ?? null,
          status: info?.status ?? "running",
          outcome: info?.outcome ?? info?.status ?? "running",
          usedSaved: record?.usedSaved ?? false,
          stale,
          startedAt: info?.startedAt ?? Date.now(),
          wallMs: info?.wallMs ?? null,
          engine: info?.engine ?? null,
        },
        model: { ...state.model, ...details() },
        selection: cleanSelection(),
        navigation: cleanNavigation(),
        outputs: cleanOutputs(),
        plots: { series: [], data: new Map() },
        playback: { ...state.playback, mode: "follow-live" },
      });
      emit(cleanHead(), true);
      watch(id);
    },

    /** Bounded LRU of displacement data for the current domain, indexed by absolute frame. */
    frameCache: {
      /** Return Float32Array|null without requesting data. */
      get: (index) => (app.resultSuspension() ? null : getFrame(index)),
      /** Match the viewport when a secondary field holds an earlier frame. */
      displayed(index: number) {
        const raw = getFrame(index);
        const reference = gravityFrame(index);
        if (!raw || reference == null || !state.view.deformation.subtractGravity) return raw;
        if (gravity?.index !== reference || !gravity.data) return null;
        return relativeFrame(raw, gravity.data).disp;
      },
      /** Test LRU membership without updating access order. */
      has: (index) => !app.resultSuspension() && cache.has(index),
      /** Fetch a frame, sharing any overlapping in-flight read. */
      ensure: (index) => (app.resultSuspension() ? Promise.resolve(null) : ensure(index)),
      /** Request a chunk next to index in direction +1 or -1. */
      prefetch,
      /** Resident cache usage excluding the one held viewport frame. */
      stats: () => ({
        frames: cache.size,
        total: state.run.count - state.run.firstFrame,
        bytes,
        capacity: frameCacheBytes,
        limit: frameCacheBytes,
        pending: ranges.size,
      }),
    },
    /** Provenance lines for exported images and copied mode tables. */
    exportHeader(
      extra: Record<string, unknown> & {
        context?: string;
        fields?: string | string[];
        cut?: string | CutExport;
      } = {},
    ) {
      const { run, meta, fields, view, modes } = state;
      const lines = (entries) =>
        Object.entries(entries).map(
          ([key, value]) =>
            `# ${key}: ${(typeof value === "object" && value != null ? JSON.stringify(value) : String(value ?? "")).replace(/[\r\n]+/g, " ")}`,
        );
      if (app.resultSuspension() || (extra.context === "mode" && modes.list.data)) {
        const mode = modes.list.data?.find((item) => item.index === modes.active);
        const { fields: _, context, ...details } = extra;
        const engine = meta?.engines?.[modes.path?.match(/\.[^.]+$/)?.[0]] ?? meta?.engine;
        return lines({
          script: modes.path ?? state.script?.path,
          "script revision time": modes.mtime,
          model: modes.modelId,
          engine: [engine?.name, engine?.version].filter(Boolean).join(" "),
          modes: modes.list.data?.length,
          ...(mode ? { mode: mode.index, eigenvalue: mode.eigenvalue } : {}),
          normalisation: "Engine eigenvector scaling",
          ...details,
        });
      }
      const script = run.script;
      const engine = run.engine ?? meta?.engines?.[script?.path?.match(/\.[^.]+$/)?.[0]] ?? meta?.engine;
      const { fields: specified, cut, context, ...details } = extra;
      const cutResult = typeof cut === "string" ? app.cutResultant(cut) : cut;
      const involved = cutResult?.dependencies ?? specified;
      const manifest = fields.manifest.data?.fields ?? [];
      const statuses = (
        Array.isArray(involved) ? involved : involved ? [involved] : manifest.map((item) => item.id)
      ).map((id) => {
        const info = manifest.find((item) => item.id === id);
        const last =
          info?.lastFrame ?? (info?.count ? run.firstFrame + (info.count - 1) * info.option.interval : null);
        const coverage = app.fieldCoverage(id);
        const thinned = info?.option.history && coverage.interval > 1;
        return [
          app.fieldLabel(id),
          !info
            ? "not captured"
            : info.historyStopped ||
                info.error ||
                run.status === "running" ||
                run.status === "cancelled" ||
                run.status === "failed"
              ? `partial (last frame kept: ${last == null ? "none" : last - run.firstFrame + 1})` +
                (thinned ? `; thinned (from ${coverage.frames} of ${coverage.total} frames)` : "")
              : !info.option.history && info.option.envelope
                ? "envelope only"
                : thinned
                  ? `thinned (from ${coverage.frames} of ${coverage.total} frames)`
                  : "complete",
        ];
      });
      return Object.entries({
        script: script?.path ?? state.script?.path,
        run: run.number,
        "run id": run.id,
        "script revision time": script?.mtime,
        engine: [engine?.name, engine?.version].filter(Boolean).join(" "),
        outcome: run.outcome,
        "result mode": view.resultMode,
        units: view.units,
        ...(cutResult?.coverage ? { "cut coverage": cutResult.coverage } : {}),
        ...Object.fromEntries(statuses.map(([label, status]) => [`capture ${label}`, status])),
        ...(manifest.length
          ? {
              coverage: Object.fromEntries(
                manifest
                  .filter((item) => !involved || [involved].flat().includes(item.id))
                  .map((item) => [item.id, app.fieldCoverage(item.id)]),
              ),
            }
          : {}),
        ...details,
      }).map(
        ([key, value]) =>
          `# ${key}: ${(typeof value === "object" && value != null ? JSON.stringify(value) : String(value ?? "")).replace(/[\r\n]+/g, " ")}`,
      );
    },
    /** Unformatted CSV columns for a zero-based absolute frame. */
    exportColumns(index) {
      const address = app.frameAddress(index);
      return {
        frame: address?.frame ?? "",
        call: address?.call ?? "",
        kind: address?.kind ?? "",
        step: address?.step ?? "",
        pseudoTime: address?.pseudoTime ?? null,
        patternFactors: address?.patternFactors ?? null,
        lambda: address?.lambda ?? null,
        loadFactor: address?.loadFactor ?? null,
        time: address?.time ?? "",
      };
    },
    /** Build an export filename stem from the displayed run. */
    exportStem(suffix?: string) {
      const { script, number } = state.run;
      const name = (script?.name ?? state.script?.name ?? "strut")
        .replace(/\.[^.]+$/, "")
        .replace(/[^\w.-]+/g, "_");
      return name + (number == null ? "" : "-run" + number) + (suffix ? "-" + suffix : "");
    },
    /** Describe a zero-based absolute frame using one-based domain and call numbering. */
    frameAddress(index) {
      if (app.resultSuspension()) return null;
      const { firstFrame, count, calls } = state.run;
      if (!Number.isInteger(index) || index < firstFrame || index >= count) return null;
      const call = callAt(calls, index);
      const value = Number.isFinite(times[index]) ? times[index] : null;
      const frame = index - firstFrame + 1;
      if (!call)
        return {
          frame,
          count: count - firstFrame,
          call: null,
          kind: null,
          step: null,
          steps: null,
          time: null,
          pseudoTime: null,
          patternFactors: null,
          lambda: null,
          loadFactor: null,
          label: "Frame " + frame,
        };
      const step = index - call.firstFrame + 1;
      const transient = call.kind === "transient";
      const digits = clamp(Math.round(state.view.digits) || 4, 1, 15);
      const formatted = value == null ? "–" : String(Number(value.toPrecision(digits)));
      const patternFactors =
        !transient &&
        call.endFrame === index + 1 &&
        call.rc === 0 &&
        Object.keys(call.patternFactors ?? {}).length
          ? call.patternFactors
          : null;
      const factors = Object.values(patternFactors ?? {});
      const loadFactor = factors.length === 1 ? factors[0] : null;
      return {
        frame,
        count: count - firstFrame,
        call: call.call,
        kind: call.kind,
        step,
        steps: call.steps,
        time: transient ? value : null,
        pseudoTime: transient ? null : value,
        patternFactors,
        lambda: loadFactor,
        loadFactor,
        label: transient
          ? `#${call.call} transient · t ${formatted}`
          : `#${call.call} static · step ${step} · t* (static) ${formatted}`,
      };
    },
    /** Whether the displayed domain's field manifest and export layouts are resolved. */
    runFieldsReady() {
      if (!state.run.id || app.resultSuspension()) return false;
      const { manifest, layouts, envelopes } = state.fields;
      if (manifest.unsupported) return true;
      if (manifest.data?.firstFrame !== state.run.firstFrame) return false;
      const rotation = manifest.data.fields.find((item) => item.id === "nodeRotation");
      if (!rotation) return true;
      if (layouts.get(rotation.id)?.status !== "ready") return false;
      return (
        state.view.resultMode !== "envelope" ||
        !rotation.option.envelope ||
        !rotation.samples ||
        envelopes.get(rotation.id)?.status === "ready"
      );
    },
    /** Last absolute frame shared by the display envelope and a loaded node history, when supplied. */
    aggregateWatermark(tag?: number) {
      if (app.resultSuspension()) return null;
      const { run } = state;
      const count = run.envelope.data?.count;
      if (!count) return null;
      const history = tag == null ? null : run.histories.get(tag)?.data;
      return run.firstFrame + (history ? Math.min(count, history.times.length) : count) - 1;
    },
    /** Nodal history limited to the aggregate watermark, for like-for-like peak comparison. */
    nodeAggregateHistory(tag) {
      const end = app.aggregateWatermark();
      const { firstFrame, histories } = state.run;
      const history = histories.get(tag)?.data;
      if (end == null || !history || history.times.length <= end - firstFrame) return null;
      const count = end - firstFrame + 1;
      return {
        ...history,
        times: history.times.slice(0, count),
        ux: history.ux.slice(0, count),
        uy: history.uy.slice(0, count),
        uz: history.uz.slice(0, count),
        frame: end,
      };
    },
    /** Return the recorded component peaks and peak instantaneous magnitude for a node. */
    nodeEnvelope(tag) {
      if (app.resultSuspension()) return null;
      const data = state.run.envelope.data,
        g = displayGeometry(state);
      if (!data || !g) return null;
      const index = nodeIndex(g).get(tag);
      if (index == null || index * 4 + 3 >= data.length) return null;
      const i = index * 4;
      return {
        ux: data[i],
        uy: data[i + 1],
        uz: data[i + 2],
        magnitude: data[i + 3],
        frame: app.aggregateWatermark(),
        rotation: app.nodeRotation(tag),
      };
    },
    /** Load the envelope in run.envelope, with four Float32 values per node. */
    loadEnvelope(force?: boolean) {
      if (state.run.id || isLive(state)) wantsEnvelope = true;
      if (TERMINAL.includes(state.run.status) && hasFrames()) {
        // Both panels and the watcher can ask for the terminal snapshot.
        force = !finalEnvelope || (force && state.run.envelope.status === "error");
        finalEnvelope = true;
      }
      return resultResource("envelope", null, "envelope", force);
    },
    /** Load a time history in run.histories. Requested histories refresh at most every 750 ms live. */
    loadNodeHistory: (tag: number, force?: boolean) => resultResource("histories", tag, "nodeHistory", force),
    /** Load summed base reactions in run.reactions. */
    loadReactions: (force?: boolean) => resultResource("reactions", null, "reactions", force),

    /** Follow the latest frame. */
    followLive: () => playback("follow-live"),
    /** Play with recorded time differences and a 24 fps fallback for non-increasing times. */
    play: () => playback("playing"),
    /** Pause at the cursor. */
    pause: () => playback("paused"),
    /** Toggle playing and paused. */
    togglePlay: () => playback(state.playback.mode === "playing" ? "paused" : "playing"),
    /** Set a signed, nonzero multiple of real-time playback speed. */
    setSpeed(speed) {
      if (Number.isFinite(speed) && speed !== 0) {
        patch("playback", { speed });
        playback(state.playback.mode);
      }
    },
    /** Set wraparound at the playback boundary. */
    setLoop: (loop) => patch("playback", { loop }),
    /** Pause and seek to an absolute frame index in the current domain. */
    seekFrame(index) {
      if (Number.isFinite(index)) {
        playback("paused");
        show(Math.round(index));
      }
    },
    /** Pause at the nearest recorded time in the current domain. Ties prefer the latest frame. */
    seekTime(time) {
      if (!hasFrames() || !Number.isFinite(time)) return;
      let index = state.run.firstFrame,
        delta = Infinity;
      for (let i = index; i < state.run.count; i++) {
        const d = Math.abs(times[i] - time);
        if (d <= delta) {
          index = i;
          delta = d;
        }
      }
      app.seekFrame(index);
    },
    /** Pause and step by a signed frame delta. */
    step: (delta = 1) => app.seekFrame(Math.max(state.run.firstFrame, head.frame) + delta),

    /**
     * Read the displayed field as {disp,scale,colorMax,source,colorBy}.
     * The field is the last available frame, the selected mode or the envelope.
     * Returns the same object until a field or its display settings change.
     * For a signed component, the renderer computes a single frame's range.
     * Whole-run signed ranges are symmetric about zero, using the per-component
     * maxima in run.envelope.data where available.
     */
    screenField() {
      const { run, modes, view } = state;
      const g = displayGeometry(state);
      let disp = shown?.disp ?? null,
        source = disp ? "frame" : "none";
      let peak = shown ? run.peaks[shown.index] || 0 : 0;
      let scalePeak = run.peak;
      const shape = modes.shapes.get(modes.active)?.data;
      const envelope = run.envelope.data && envelopes.get(run.envelope.data);
      if (shape && modes.modelId === app.currentModel().modelId && shape.length === g?.coords.length) {
        disp = shape;
        source = "mode";
        peak = scalePeak = shapePeaks.get(shape) ?? 0;
      } else if (view.resultMode === "envelope" && envelope) {
        disp = envelope.disp;
        source = "envelope";
        peak = scalePeak = envelope.peak;
      }
      const reference = source === "frame" && view.resultMode === "step" ? gravityFrame(shown.index) : null;
      let relativeMax = null;
      if (reference != null && view.deformation.subtractGravity) {
        loadGravity(reference);
        if (gravity?.data) {
          const delta = relativeFrame(disp, gravity.data);
          disp = delta.disp;
          peak = delta.peaks[3];
          relativeMax = relativePeaks(reference, delta.peaks);
          scalePeak = relativeMax[3];
        } else {
          source = "none";
          disp = null;
        }
      }
      const scale =
        view.deformation.mode === "custom"
          ? view.deformation.value
          : view.deformation.mode === "auto" && g && scalePeak > 0
            ? (0.07 * diagonal(g)) / scalePeak / (view.expandProfile ? meshProfile(g).factor : 1)
            : 1;
      const component = COMPONENTS.indexOf(view.colorBy);
      if (source === "envelope" && component >= 0) peak = envelope.components[component];
      const runColorPeak = relativeMax
        ? relativeMax[component >= 0 ? component : 3]
        : (source === "frame" || source === "envelope") && component >= 0
          ? (envelope?.components[component] ?? scalePeak)
          : scalePeak;
      const colorMax =
        view.legendRange.mode === "custom"
          ? view.legendRange.value
          : (view.legendRange.mode === "run" ? runColorPeak : peak) || 1;
      const colorBy = view.colorBy;
      const mode = source === "mode" ? modes.active : null;
      const unit = mode == null ? view.units.length : null;
      if (
        !field ||
        field.quantity.unit !== unit ||
        (field.quantity.mode ?? null) !== mode ||
        field.gravityFrame !== reference ||
        field.disp !== disp ||
        field.scale !== scale ||
        field.colorMax !== colorMax ||
        field.source !== source ||
        field.colorBy !== colorBy
      )
        field = {
          gravityFrame: reference,
          bufferingGravity: reference != null && !disp,
          disp,
          scale,
          colorMax,
          source,
          colorBy,
          suspendedBy: mode == null ? null : "mode",
          quantity: mode == null ? { kind: "displacement", unit } : { kind: "mode-shape", unit, mode },
        };
      return field;
    },
    /** Reason run-derived quantities are suspended in the current view. */
    resultSuspension: () => app.screenField().suspendedBy ?? null,
    /** Set the result source independently of its displacement component. */
    setResultMode(mode) {
      app.setView({ resultMode: mode });
    },
    /** Merge view settings. Nested deformation, legendRange, clip and units merge by key. */
    setView(values) {
      const view = { ...state.view, ...values };
      if (values.solidOpacity != null)
        view.solidOpacity = Number.isFinite(values.solidOpacity)
          ? clamp(values.solidOpacity, 0, 1)
          : state.view.solidOpacity;
      if (values.solids && view.style === "wireframe") view.style = "both";
      if (values.colorBy === "envelope") {
        view.colorBy = "magnitude";
        view.resultMode = "envelope";
      }
      if (view.resultMode !== "step" && view.resultMode !== "envelope")
        view.resultMode = state.view.resultMode;
      if (!COLORS.includes(view.colorBy)) view.colorBy = state.view.colorBy;
      for (const key of ["deformation", "legendRange", "clip", "units", "diagram", "reactions"])
        if (values[key]) view[key] = { ...state.view[key], ...values[key] };
      if (values.diagram?.scale)
        view.diagram.scale = { ...state.view.diagram.scale, ...values.diagram.scale };
      if (values.units) ownUnits = true;
      set({ view });
      if (values.units || values.digits != null) {
        const settings = { units: view.units, digits: view.digits, unitsChosen: ownUnits };
        if (state.script) app.setSetting(modelPrefs(state.script.path), JSON.stringify(settings));
        else {
          Object.assign(defaults, settings);
          persist();
        }
      }
      if (viewWantsEnvelope() && hasFrames()) void app.loadEnvelope();
      emit(head, true);
    },
    /** Toggle visibility of all elements of one type. */
    toggleType(type) {
      const hiddenTypes = { ...state.view.hiddenTypes };
      if (hiddenTypes[type]) delete hiddenTypes[type];
      else hiddenTypes[type] = true;
      app.setView({ hiddenTypes });
    },

    /**
     * Apply a Pick or Pick[] using replace, add, toggle or clear. history "amend" replaces the
     * current selection without remembering it, so a run of steps returns to where it began.
     */
    setSelection(picks, mode = "replace", { history = "push" }: { history?: "push" | "amend" } = {}) {
      const prior = state.selection;
      const replace = mode === "replace" || mode === "clear";
      const next = {
        nodes: new Set(replace ? [] : prior.nodes),
        elements: new Set(replace ? [] : prior.elements),
        primary: replace ? null : prior.primary,
        hover: prior.hover,
      };
      for (const pick of mode === "clear" || !picks ? [] : Array.isArray(picks) ? picks : [picks]) {
        const tags = pick.kind === "node" ? next.nodes : next.elements;
        if (mode === "toggle" && tags.has(pick.tag)) {
          tags.delete(pick.tag);
          if (next.primary?.kind === pick.kind && next.primary.tag === pick.tag) next.primary = null;
        } else {
          tags.add(pick.tag);
          next.primary = pick;
        }
      }
      if (!next.primary && next.nodes.size)
        next.primary = { kind: "node", tag: next.nodes.values().next().value };
      if (!next.primary && next.elements.size)
        next.primary = { kind: "element", tag: next.elements.values().next().value };
      if (
        prior.primary?.kind === next.primary?.kind &&
        prior.primary?.tag === next.primary?.tag &&
        sameTags(prior.nodes, next.nodes) &&
        sameTags(prior.elements, next.elements)
      )
        return;
      const { back } = state.navigation;
      set({
        selection: next,
        navigation: {
          back: prior.primary && history === "push" ? remember(back, prior) : back,
          forward: [],
        },
      });
    },
    navigateSelection(direction: "back" | "forward") {
      const nav = state.navigation;
      const target = nav[direction].at(-1);
      if (!target) return;
      const other = direction === "back" ? "forward" : "back";
      set({
        selection: target,
        navigation: {
          ...nav,
          [direction]: nav[direction].slice(0, -1),
          [other]: remember(nav[other], state.selection),
        },
      });
    },
    /** Clear selected nodes and elements. */
    clearSelection: () => app.setSelection(null, "clear"),
    /** Set the shared hovered item, or clear it with null. */
    setHover(pick: Pick | null) {
      const before = state.selection.hover;
      if (before?.tag !== pick?.tag || before?.kind !== pick?.kind) patch("selection", { hover: pick });
    },

    /** List recorder outputs in outputs.list. */
    loadOutputs(force = false) {
      const { id } = state.run,
        epoch = runEpoch;
      if (!id) return Promise.resolve(resource());
      return load(
        "outputs:" + epoch,
        () => state.outputs.list,
        (list) => patch("outputs", { list }),
        () => api.listOutputs(id),
        () => epoch === runEpoch,
        { force },
      );
    },
    /** Read zero-based recorder columns, cached under outputKey(name, options) in outputs.reads. */
    readOutput(name: string, options?: OutputOptions, force = false) {
      const { id } = state.run,
        epoch = runEpoch,
        key = outputKey(name, options);
      if (!id) return Promise.resolve(resource());
      return load(
        JSON.stringify(["output", epoch, key]),
        () => state.outputs.reads.get(key),
        (value) => updateMap("outputs", "reads", key, value),
        () => api.readOutput(id, name, options),
        () => epoch === runEpoch,
        { force },
      );
    },
    /** Align output rows by time, or by the proven recorder lifetime when timeColumn is null. */
    async alignOutput(name, timeColumn) {
      const epoch = runEpoch,
        domain = domainEpoch;
      const series = state.plots.series.find(
        (spec) =>
          spec.kind === "output" &&
          spec.name === name &&
          (spec.timeColumn === undefined ? 0 : spec.timeColumn) === timeColumn,
      );
      if (timeColumn === null) {
        const result = await app.readOutput(
          name,
          { cols: [series?.column ?? 0], maxRows: series?.maxRows },
          isLive(state),
        );
        return epoch === runEpoch && domain === domainEpoch
          ? alignOutputRows(result.data)
          : { frames: null, times: null, reason: "The displayed run changed." };
      }
      const options = series
        ? { cols: [timeColumn, series.column], maxRows: series.maxRows }
        : { cols: [timeColumn] };
      const result = await app.readOutput(name, options, !series && isLive(state));
      const data = result.data;
      const outputTimes = Float64Array.from(data?.rows ?? [], (row) => row[0] ?? NaN);
      const unavailable = (reason) => ({ frames: null, times: outputTimes, reason });
      if (epoch !== runEpoch || domain !== domainEpoch) return unavailable("The displayed run changed.");
      if (!data) return unavailable(result.error ?? "Recorder data is unavailable.");
      const { calls, count, firstFrame } = state.run;
      const candidates = [];
      for (let i = 0; i < calls.length; i++) {
        const call = calls[i];
        const lower = Math.max(firstFrame, call.firstFrame);
        const upper = Math.min(
          count,
          call.rc == null ? (calls[i + 1]?.firstFrame ?? count) : (call.endFrame ?? count),
        );
        if (lower < upper) candidates.push({ call, lower, upper });
      }
      if (!outputTimes.length || !candidates.length)
        return unavailable("There are no recorder rows or analysis calls to align.");

      if (candidates.every(({ call }) => call.kind === "static"))
        return unavailable("Static calls have load factors instead of recorder times.");

      function matchTime(call, time, lower, upper, direction) {
        if (!Number.isFinite(time)) return -1;
        const tolerance = Math.max(Math.abs(call.dt) * 1e-3, Math.abs(time) * Number.EPSILON * 16);
        if (call.kind === "static") {
          // Static load factors may reverse within a call. Include potential matches
          // only to detect ambiguous rows and explain why they cannot be aligned.
          for (let i = direction > 0 ? lower : upper - 1; i >= lower && i < upper; i += direction)
            if (Math.abs(times[i] - time) <= tolerance) return i;
          return -1;
        }
        const sign = call.dt < 0 ? -1 : 1;
        const target = sign * time - direction * tolerance;
        let lo = lower,
          hi = upper;
        while (lo < hi) {
          const mid = Math.floor((lo + hi) / 2);
          const value = sign * times[mid];
          if (value < target || (direction < 0 && value === target)) lo = mid + 1;
          else hi = mid;
        }
        const frame = direction > 0 ? lo : lo - 1;
        return frame >= lower && frame < upper && Math.abs(times[frame] - time) <= tolerance ? frame : -1;
      }

      // Walk in each direction to detect recorder times reused after loadConst or wipe.
      function match(direction) {
        const frames = new Int32Array(outputTimes.length);
        let c = direction > 0 ? 0 : candidates.length - 1;
        let bound = direction > 0 ? firstFrame : count;
        for (
          let row = direction > 0 ? 0 : frames.length - 1;
          row >= 0 && row < frames.length;
          row += direction
        ) {
          let found = -1;
          for (; c >= 0 && c < candidates.length; c += direction) {
            const { call, lower: start, upper: end } = candidates[c];
            if (data.calls && data.calls[row] !== call.call) continue;
            const lower = direction > 0 ? Math.max(start, bound) : start;
            const upper = direction < 0 ? Math.min(end, bound) : end;
            if (lower >= upper) continue;
            found = matchTime(call, outputTimes[row], lower, upper, direction);
            if (found >= 0) break;
          }
          if (found < 0) return null;
          frames[row] = found - firstFrame + 1;
          bound = found + (direction > 0 ? 1 : 0);
        }
        return frames;
      }

      const earliest = match(1),
        latest = match(-1);
      if (!earliest || !latest)
        return unavailable("Recorder times do not match the displayed analysis calls.");
      if (earliest.some((frame, row) => frame !== latest[row]))
        return unavailable("Recorder times match more than one analysis call.");
      if (earliest.some((frame) => callAt(calls, frame + firstFrame - 1)?.kind === "static"))
        return unavailable("Static calls have load factors instead of recorder times.");
      return { frames: earliest, times: outputTimes };
    },
    /** Read a history for comparison without registering it in the plot list. */
    readSeries: (spec) => seriesData(spec, false),
    /** Add a PlotSeries or replace the matching id. Data is a Resource<{x,y}> in plots.data. */
    addSeries(spec) {
      patch("plots", { series: [...state.plots.series.filter((s) => s.id !== spec.id), spec] });
      return seriesData(spec, false);
    },
    /** Remove a series and its derived plot data. */
    removeSeries(id) {
      const data = new Map(state.plots.data);
      data.delete(id);
      patch("plots", { data, series: state.plots.series.filter((s) => s.id !== id) });
    },
    /** Refresh the data for a registered series id. */
    loadSeries(id, force = false) {
      const spec = state.plots.series.find((s) => s.id === id);
      return spec ? seriesData(spec, force) : Promise.resolve(resource());
    },

    /** Request modes for the open script, replacing the list and shape cache. */
    async requestModes(count) {
      if (!state.script) return resource();
      const epoch = ++modeEpoch,
        open = openEpoch,
        path = state.script.path,
        mtime = state.source.data?.mtime;
      const started = performance.now();
      set({ modes: { ...cleanModes(), list: resource("loading"), requested: count, started } });
      try {
        const result = await api.modes(path, count);
        const modelId = result.modelId;
        const cumulative = {};
        const modes = result.modes.map((mode) => {
          let suspect = mode.participationSuspect ?? false;
          for (const [axis, value] of Object.entries(mode.participationMassRatios ?? {})) {
            const sum = (cumulative[axis] = (cumulative[axis] ?? 0) + value);
            const reported = mode.cumulativeParticipationMassRatios?.[axis];
            suspect ||=
              !Number.isFinite(sum) ||
              value < -0.01 ||
              sum > 100.01 ||
              (reported != null && Math.abs(sum - reported) > 0.01);
          }
          return { ...mode, participationSuspect: !!suspect };
        });
        const list = resource("ready", modes);
        if (epoch === modeEpoch && open === openEpoch) {
          const current = app.currentModel().modelId;
          if (current && current !== modelId)
            throw new Error(
              "These modes belong to a different model. Reopen the current script to view its modes.",
            );
          patch("modes", { modelId, list, path, mtime, duration: performance.now() - started });
        }
        return list;
      } catch (error) {
        const list = resource("error", null, error);
        if (epoch === modeEpoch && open === openEpoch)
          patch("modes", { list, duration: performance.now() - started });
        return list;
      }
    },
    /** Load a mode shape into modes.shapes by contract index. */
    loadModeShape(index) {
      const { modelId } = state.modes,
        epoch = modeEpoch,
        open = openEpoch;
      if (modelId == null || !Number.isInteger(index) || index < 1) return Promise.resolve(resource());
      return load(
        JSON.stringify(["mode", epoch, open, index]),
        () => state.modes.shapes.get(index),
        (value) => {
          if (value.data) {
            let peak = 0;
            for (let i = 0; i < value.data.length; i += 3)
              peak = Math.max(peak, Math.hypot(value.data[i], value.data[i + 1], value.data[i + 2]));
            shapePeaks.set(value.data, peak);
          }
          updateMap("modes", "shapes", index, value);
          emit(head, true);
        },
        () => api.modeShape(modelId, index),
        () => epoch === modeEpoch && open === openEpoch && state.modes.modelId === modelId,
      );
    },
    /** Display the selected mode, or switch back to run data with null. */
    setActiveMode(index) {
      if (index != null && (!Number.isInteger(index) || index < 1)) return;
      patch("modes", { active: index });
      emit(head, true);
      if (index != null) return app.loadModeShape(index);
    },

    /** Merge and persist sizes, collapsed flags, active tab ids and theme. */
    setLayout(values) {
      const layout = { ...state.layout, ...values };
      for (const key of ["sizes", "collapsed", "tabs"])
        if (values[key]) layout[key] = { ...state.layout[key], ...values[key] };
      set({ layout });
      persist();
    },
    /** Register a Command and return an unregister function. */
    registerCommand(command) {
      if (state.commands.has(command.id)) throw new Error("Duplicate command: " + command.id);
      if (command.shortcut) {
        const shortcut = command.shortcut.toLowerCase();
        for (const existing of state.commands.values()) {
          if (existing.enabled || existing.shortcut?.toLowerCase() !== shortcut) continue;
          const key = JSON.stringify([shortcut, ...[existing.id, command.id].sort()]);
          if (warnedShortcuts.has(key)) continue;
          warnedShortcuts.add(key);
          console.warn(`Shortcut ${command.shortcut} is claimed by ${existing.id} and ${command.id}`);
        }
      }
      set({ commands: new Map(state.commands).set(command.id, command) });
      return () => {
        if (state.commands.get(command.id) !== command) return;
        const commands = new Map(state.commands);
        commands.delete(command.id);
        set({ commands });
      };
    },
    /** Run the registered command if its enabled test passes. */
    runCommand(id, ...args: unknown[]) {
      const cmd = state.commands.get(id);
      if (cmd && (!cmd.enabled || cmd.enabled(state))) return cmd.run(...args);
    },
    /** Stop watches, scheduled animation and subscriptions. */
    destroy() {
      captureState.cancel();
      cacheSubscriptions.clear();
      pointerSubscriptions.clear();
      if (cacheNotice != null) scheduler.cancel(cacheNotice);
      cacheNotice = null;
      resetRun();
      stopBackgroundWatch?.();
      subscriptions.clear();
      cursorSubscriptions.clear();
    },
  };
  const extensions = {
    get: context.get,
    patch,
    read: engineeringRead,
    app: core,
    geometry: () => displayGeometry(state),
    unitsChosen: () => ownUnits || !!state.run.units,
    setUnits: (units) => patch("view", { units: { length: "", force: "", time: "", mass: "", ...units } }),
  };
  const app = Object.assign(
    core,
    captureState.actions,
    fieldState.actions,
    createOrganizationState(api, extensions),
    createEngineeringState(api, extensions, fieldState.actions.fieldCache),
  );
  // Scripts without a motion sidecar still show the excitation the analyze monitors sampled.
  const metadataMotion = app.inputMotion;
  const noMotions = [];
  let motionView = { source: null, units: null, value: noMotions };
  function inputMotions() {
    const own = metadataMotion();
    const units = state.view.units;
    const source =
      own ??
      (app.screenField?.().source !== "mode" && state.run.monitorDomain === state.run.firstFrame
        ? state.run.monitorMotions
        : noMotions);
    if (motionView.source !== source || motionView.units !== units)
      motionView = {
        source,
        units,
        value: own
          ? [own]
          : source.map((motion: MonitorMotion) => ({
              axis: motion.axis,
              times: motion.times,
              acceleration: motion.values,
              units: units.length && units.time ? `${units.length}/${units.time}²` : "",
              source: "monitor",
            })),
      };
    return motionView.value;
  }
  return Object.assign(app, {
    inputMotions,
    inputMotion: () => inputMotions()[0] ?? null,
  });
}
