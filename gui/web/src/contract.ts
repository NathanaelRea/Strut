// Browser API. See README.md for the wire protocol and cursor semantics.
export type Meta = {
  entry?: string;
  engine: { name: string; version: string; binary?: string };
  roots: string[];
  engines?: Record<string, { name: string; version: string; binary: string | null; available: boolean }>;
  pythonInterpreter?: string | null;
  /** `auto`: the service calibrates CPU workers itself when a launch sends no thread count. */
  threads?: { default: number; max: number; auto?: boolean };
  savedRunsDirectory?: string;
  retention?: { budgetBytes: number | null; sessionOnly: boolean; savedRunsDirectory?: string };
};
export type Script = {
  path: string;
  name: string;
  group: string;
  language?: "tcl" | "python";
  role?: "entry" | "included" | "fragment";
  includes?: string[];
  includedBy?: string[];
  roots?: string[];
  parityCase?: string | null;
};
export type Source = { path: string; text: string; mtime?: number };
/** Implicitly closed material patches in local [y,z] section coordinates. */
export type SectionProfile = { loops: number[][][]; materials?: string[] };
export type Element = {
  profile?: string;
  vecxz?: number[];
  thickness?: number;
  id: number;
  type: string;
  nodes: number[];
  section?: string | null;
  material?: string | null;
};
export type Geometry = {
  profiles?: Record<string, SectionProfile>;
  ndm: 1 | 2 | 3;
  nodeIds: number[];
  coords: number[];
  elements: Element[];
  fixed: { node: number; dofs: number[] }[];
  masses?: { nodes: number[]; values: number[] };
  constraints?: { type: string; retained: number; constrained: number[] }[];
};
export type ModelSummary = {
  ndf: number;
  elementTypes: Record<string, number>;
  materials: number;
  sections: number;
  transforms: number;
  totalMass: number[];
  bbox: number[];
};
export type Model = { geometry: Geometry; modelId?: string; summary?: ModelSummary };
export type NodeDetail = {
  tag: number;
  ndf: number;
  coords: number[];
  fixed: number[];
  mass: number[];
  loads: { pattern: number; values: number[] }[];
};
export type ElementDetail = Element & { length?: number; props: Record<string, unknown> };
export type Fiber = { y: number; z: number; area: number; material: string | number };
export type Property = {
  tag: string;
  type: string;
  kind?: string;
  source?: { path: string; line: number };
  cyclicTest?: [number, number][];
  fiberCount?: number;
  fibers?: Fiber[];
} & Record<string, unknown>;
export type Properties = { materials: Property[]; sections: Property[]; transforms: Property[] };
export type Check = {
  level: "info" | "warn" | "error";
  code: string;
  message: string;
  nodes?: number[];
  elements?: number[];
};
// Mode indices are 1-based, including shape requests.
export type Mode = {
  index: number;
  eigenvalue: number;
  period: number;
  frequency: number;
  participationMassRatios?: Record<string, number>;
  cumulativeParticipationMassRatios?: Record<string, number>;
  participationSuspect?: boolean;
};
export type RunStatus = "running" | "completed" | "failed" | "cancelled";
export type RunOutcome = RunStatus | "idle" | "starting" | "completed-with-failures";
export type RunInfo = {
  units?: Record<string, string>;
  domainIndex?: number;
  parentRunId?: string;
  provenance?: {
    scriptHash: string;
    engine: { name: string; version: string };
    dependencies: { path: string; sha256: string }[];
    omitted: string[];
    capture: Capture;
    parameters: Record<string, number>;
  };
  runId: string;
  path: string;
  status: RunStatus;
  outcome?: RunOutcome;
  mtime?: number | null;
  scriptMtime?: number | null;
  startedAt: number;
  wallMs?: number;
  frames: number;
  threads?: number;
  calls?: number;
  error?: string;
  pinned?: boolean;
  saved?: boolean;
  bytes?: number;
  engine?: { name: string; version: string };
};
export type Retention = {
  budgetBytes: number | null;
  usedBytes: number;
  savedBytes?: number;
  refusal?: string | null;
  wouldEvict: RunInfo | null;
  lastEvicted?: { run: RunInfo; at: number; byRunId: string } | null;
};
type MotionPayload = { axis: number; times: number[]; values: number[] };
type MonitorPayload = {
  algorithm?: string;
  test?: string;
  tolerance?: number;
  iterations?: number;
  norms?: (number | "inf" | "Infinity" | null)[];
  steps?: {
    step: number;
    time: number;
    iterations: number | null;
    norms: (number | "inf" | "Infinity" | null)[];
    rc: number;
  }[];
  motion?: MotionPayload;
  motions?: MotionPayload[];
  omittedSteps?: number;
};
export type RunEvent = { seq: number; ms: number } & (
  | { kind: "log"; stream: "stdout" | "stderr"; text: string }
  | {
      kind: "error";
      message: string;
      file?: string;
      line?: number;
      trace: string;
      frames?: { file: string; line: number; name: string }[];
    }
  | { kind: "model"; nodes: number; elements: number; firstFrame: number }
  | { kind: "analyze-start"; call: number; command: string; steps?: number }
  | {
      kind: "progress";
      call: number;
      step: number;
      steps?: number;
      time: number;
      frames: number;
      stepsPerSec: number;
      monitor?: MonitorPayload;
    }
  | {
      kind: "analyze";
      call: number;
      command: string;
      rc: number;
      time: number;
      frames: number;
      patternFactors?: Record<string, number>;
      monitor?: MonitorPayload;
    }
  | { kind: "capture-stopped"; field: string; reason: string; historyOnly: boolean }
  | { kind: "status"; status: RunStatus; exitCode?: number; wallMs?: number }
);
export type Events = { status: RunStatus; events: RunEvent[]; next: number };
export type FramesMeta = {
  firstFrame: number;
  count: number;
  next: number;
  times: number[];
  peaks: number[];
};
export type FrameData = Float32Array & { from: number; count: number; width: number; coverage?: Coverage };
export type Envelope = Float32Array & { count: number };
export type NodeHistory = { times: number[]; ux: number[]; uy: number[]; uz: number[] };
export type Reactions = {
  nodalBalance?: { applied: number[]; residual: number[]; relative: number };
  nodes: number[];
  times: number[];
  fx: number[];
  fy: number[];
  fz: number[];
};
export type Output = { name: string; bytes: number; cols: number; rows?: number };
// Optional OutputRead.calls contains the 1-based analyze call for each returned row.
export type OutputOptions = { cols?: number[]; maxRows?: number };
export type OutputRead = {
  name: string;
  cols: number[];
  rows: number[][];
  totalRows: number;
  stride: number;
  calls?: number[];
  frameStart?: number;
  frameStop?: number;
};
export type ApiError = Error & {
  unsupported?: boolean;
  status?: number;
  log?: string;
  file?: string;
  line?: number;
  trace?: string;
  needsDecision?: "would-evict" | "cannot-save";
  run?: RunInfo;
  retention?: Retention;
  expectedBytes?: number;
};
export type RunWatcher = {
  onEvents: (status: RunStatus, events: RunEvent[]) => void;
  onMeta: (meta: FramesMeta) => void;
  onError: (error: ApiError) => void;
  onEnd: () => void;
};
export type TagRange = [number, number];
export type CaptureOption = {
  history?: boolean;
  envelope?: boolean;
  interval?: number;
  groups?: string[];
  elements?: TagRange[];
};
export type Capture = {
  preset?: "quick" | "standard" | "full" | "none";
  quantities?: Record<string, false | CaptureOption>;
};
export type PlanQuantity = {
  warning?: string;
  id: string;
  label: string;
  available: boolean;
  availableEntities: number;
  availabilityReason: string | null;
  entities: number;
  values: number;
  recorderValuesPerStep: number;
  option: CaptureOption | null;
  bytesPerStep: number;
  per100StepsBytes?: number;
  envelopeBytes: number;
  totalBytes: number | null;
  refusal?: string;
  suggestedScope?: CaptureOption;
  solverOverheadNsPerValue?: number | null;
  solverOverheadRangeMs?: number[] | null;
};
export type PlanTime = {
  source: "history" | "cost-model" | "unknown";
  rangeMs: number[] | null;
  label?: string | null;
  per100StepsRangeMs?: number[] | null;
  includesCapture: boolean;
  baselineRangeMs: number[] | null;
  extraSource: "history" | "calibration" | "none" | "unknown";
  extraRangeMs: number[] | null;
  knownRecorderRangeMs: number[] | null;
  unknownRecorderQuantities: string[];
};
export type CaptureRecommendation = { preset: "quick" | "standard" | "full"; reason: string };
export type Plan = {
  capture: Capture;
  recommended: CaptureRecommendation;
  threads: number | null;
  quantities: PlanQuantity[];
  stepCount: number | null;
  stepSource: string;
  legacyFrameBytes: number | null;
  totalBytes: number | null;
  per100StepsBytes?: number;
  wouldEvict?: RunInfo | null;
  retention?: Retention;
  freeBytes: number;
  reserveBytes: number;
  fits: boolean | null;
  refusal?: string;
  time: PlanTime;
};
export type Group = {
  id: string;
  name: string | null;
  parent?: string | null;
  kind?: string;
  elements: TagRange[];
  nodes: TagRange[];
};
export type Level = { id: string; name: string; z: number; nodes: TagRange[] };
export type ModelMetadata = {
  title?: string;
  units?: Record<string, string>;
  groups: Group[];
  levels: Level[];
  levelSource: string;
  verticalAxis: number;
  patterns: object[];
  timeSeries: object[];
  inputMotion?: object;
};
export type Coverage = { frames: number; total: number; interval: number };
export type NativeRecorder = {
  name: string;
  response: string;
  elements: number[];
  columns: { from: number | null; to: number | null; time: number | null };
};
export type RecorderRegistration = {
  name: string;
  quantity: string;
  response: string;
  point?: number;
  elements: number[];
  columnRanges: Record<number, TagRange>;
  timeColumn: number | null;
};
export type DiagramPeak = { member: number; station: number; value: number; frame: number };
export type Field = {
  id: string;
  quantity: string;
  width: number;
  entityCount: number;
  option: Required<CaptureOption>;
  count: number;
  lastFrame?: number | null;
  samples: number;
  historyStopped: string | null;
  error: string | null;
  historyBytes: number;
  envelopeBytes: number;
  parseMs: number;
  storeMs: number;
  coverage?: Coverage;
  envelopeCoverage?: Coverage;
};
// Fibre entities use the two repeating component names stress/strain over Entity.fibers.
export type Entity = {
  id: number;
  offset: number;
  width: number;
  components: string[];
  point?: number;
  fibers?: number[][];
  nodes?: number[];
};
export type FieldIndex = {
  from: number;
  count: number;
  width: number;
  steps: Uint32Array;
  times: Float64Array;
  coverage?: Coverage | null;
};
export type FieldEnvelope = {
  count: number;
  width: number;
  min: Float32Array;
  max: Float32Array;
  minFrames: Uint32Array;
  maxFrames: Uint32Array;
  coverage?: Coverage | null;
};
export type Pair = {
  tag: number;
  xField: string;
  yField: string;
  xComponent: number;
  yComponent: number;
  xLabel: string;
  yLabel: string;
  fiber?: number[];
};
export type Diagram = {
  source: string;
  interior?: "recorded" | "equilibrium" | "interpolated";
  memberLoads?: boolean | null;
  discontinuities?: number[];
  components: string[];
  stations: number[];
  coverage?: Coverage;
  recordedComponents: string[][];
  axes: number[][] | null;
  frame?: number;
  values?: number[][];
  min?: number[][];
  max?: number[][];
  minFrames?: number[][];
  maxFrames?: number[][];
};
export type FieldAvailability = {
  status:
    | "captured"
    | "not-captured"
    | "unsupported-type"
    | "over-budget"
    | "partial"
    | "frame-missing"
    | "suspended"
    | "thinned";
  reason: string;
  coverage?: Coverage;
  nativeRecorders?: NativeRecorder[];
  suspendedBy?: "mode";
  fix: { quantities: string[]; scope: CaptureOption } | null;
};
export type Reference = { mode: "centroid" | "origin" | "point"; point: number[] };
export type Cut = {
  plane?: { normal: number[]; point: number[]; elements?: number[]; continuum?: "mean" };
  elements?: number[];
  nodes?: number[];
  axis?: number;
  coordinate?: number;
  group?: string;
  tolerance?: number;
  reference?: Reference;
  about?: number[];
  from?: number;
  count?: number;
};

export type StoreyProfileRow = {
  level: string;
  z: number;
  error?: string;
  terms?: number;
  force?: number[];
  moment?: number[];
  shear?: number[];
  overturningMoment?: number[];
  displacement?: number[];
  drift?: number[];
  meanDrift?: number[];
  localDrift?: number[];
  localDriftNodes?: number[][];
};
export type StoreyProfile = {
  frame: number;
  about: number[];
  reference?: Reference;
  verticalAxis?: number;
  rows: StoreyProfileRow[];
  coverage?: Coverage;
  displacementCoverage?: Coverage;
  availability?: Record<string, FieldAvailability>;
};

export type DiagnosticKind = "open" | "inspection" | "run";
export type DiagnosticStatus = "success" | "failed" | "cancelled" | "running";
/** One recorded open, inspection or run, from the backend's SQLite diagnostics history. */
export type DiagnosticEvent = {
  id: number;
  kind: DiagnosticKind;
  path: string;
  status: DiagnosticStatus;
  /** Epoch milliseconds. */
  startedAt: number;
  durationMs: number;
  message: string;
  file?: string;
  line?: number;
  scriptHash: string;
  environment: Record<string, unknown>;
  options: Record<string, unknown>;
  model: Record<string, unknown>;
  stages: Record<string, unknown>[];
  diagnostics: Record<string, unknown>[];
  runId?: string;
  frames?: number;
  artifacts?: { state: string; directory?: string | null; files: { path: string; bytes: number }[] };
  /** Failure after an earlier success on this model and operation. */
  regression: boolean;
  /** Failure followed by a later success on this model and operation. */
  resolved: boolean;
};
/** status also accepts "regression" and "resolved", which filter on those flags. */
export type DiagnosticsQuery = {
  q?: string;
  kind?: string;
  status?: string;
  limit?: number;
  offset?: number;
};
export type DiagnosticsPage = { items: DiagnosticEvent[]; total: number };

export interface Api {
  scriptTree: (
    path: string,
  ) => Promise<{ path: string; files: { path: string; parent: string | null; line: number | null }[] }>;
  lastCapture: (path: string) => Promise<{ capture: Capture | null }>;
  planRun: (
    path: string,
    threads?: number | null,
    capture?: Capture,
    steps?: number,
    modelId?: string,
  ) => Promise<Plan>;
  modelMetadata: (id: string) => Promise<ModelMetadata>;
  runMetadata: (id: string) => Promise<ModelMetadata>;
  fields: (id: string) => Promise<{
    firstFrame: number;
    status: RunStatus;
    outcome?: RunOutcome;
    scriptMtime?: number;
    fields: Field[];
    nativeRecorders?: RecorderRegistration[];
    capturePlan?: Plan;
    supported?: Record<string, TagRange[]>;
  }>;
  fieldLayout: (
    id: string,
    field: string,
    from?: number,
    count?: number,
  ) => Promise<{ id: string; from: number; next: number; total: number; entities: Entity[] }>;
  fieldData: (id: string, field: string, from?: number, count?: number) => Promise<FrameData>;
  fieldIndex: (id: string, field: string, from?: number, count?: number) => Promise<FieldIndex>;
  fieldEntity: (id: string, field: string, tag: number, from?: number, count?: number) => Promise<FrameData>;
  fieldEnvelope: (id: string, field: string) => Promise<FieldEnvelope>;
  memberInteriors?: (
    id: string,
    frame: number,
    envelope: boolean,
  ) => Promise<Record<string, Diagram | string>>;
  memberDiagram: (id: string, tag: number, frame?: number, envelope?: boolean) => Promise<Diagram>;
  responsePairs: (id: string, tag: number) => Promise<{ pairs: Pair[] }>;
  pairHistory: (
    id: string,
    tag: number,
    index: number,
    from?: number,
    count?: number,
  ) => Promise<Pair & { frames: number[]; times: number[]; x: number[]; y: number[]; next: number }>;
  nodeExtremes: (
    id: string,
    tag: number,
  ) => Promise<{
    node: number;
    firstFrame: number;
    min: number[];
    max: number[];
    minFrame: number[];
    maxFrame: number[];
    peakAbs?: number[];
    peakAbsFrame?: number[];
    peakMagnitude: number;
    peakMagnitudeFrame: number;
  }>;
  sectionCut: (
    id: string,
    definition: Cut,
  ) => Promise<{
    about: number[];
    reference?: Reference;
    terms: number;
    meanStressElements?: number[];
    coverage?: Coverage;
    dependencies?: string[];
    rows: { frame: number; time: number; force: number[]; moment: number[] }[];
    next: number;
  }>;
  storeyProfile: (id: string, frame: number, group?: string, reference?: Reference) => Promise<StoreyProfile>;
  storeyEnvelope: (
    id: string,
    group?: string,
    reference?: Reference,
  ) => Promise<{
    ready: boolean;
    done: number;
    total: number;
    rows: object[];
    reference?: Reference;
    verticalAxis?: number;
    availability?: Record<string, FieldAvailability>;
    error?: string;
  }>;
  meta: () => Promise<Meta>;
  listScripts: () => Promise<Script[]>;
  openScript: (path: string) => Promise<Script>;
  readSource: (path: string) => Promise<Source>;
  saveSource: (path: string, text: string) => Promise<{ path: string; mtime: number }>;
  inspect: (path: string) => Promise<Model>;
  nodeDetail: (modelId: string, tag: number) => Promise<NodeDetail>;
  elementDetail: (modelId: string, id: number) => Promise<ElementDetail>;
  properties: (modelId: string) => Promise<Properties>;
  section: (modelId: string, tag: string | number) => Promise<Property>;
  checks: (modelId: string) => Promise<Check[]>;
  modes: (path: string, count: number) => Promise<{ modelId: string; modes: Mode[] }>;
  modeShape: (modelId: string, index: number) => Promise<Float32Array>;
  startRun: (
    path: string,
    threads?: number | null,
    capture?: Capture,
    steps?: number,
    confirmEvict?: string,
    units?: Record<string, string>,
    parameters?: Record<string, number>,
  ) => Promise<string>;
  projectUrl?: (id: string) => string;
  listRuns: () => Promise<RunInfo[]>;
  runHistory: (expectedBytes?: number) => Promise<{ runs: RunInfo[]; retention: Retention }>;
  runSource?: (id: string) => Promise<Source & { sidecar: object }>;
  pinRun: (id: string, pinned: boolean) => Promise<RunInfo>;
  deleteRun: (id: string) => Promise<object>;
  events: (id: string, since?: number, signal?: AbortSignal) => Promise<Events>;
  runGeometry: (id: string) => Promise<Model>;
  framesMeta: (id: string, since?: number, signal?: AbortSignal) => Promise<FramesMeta>;
  relativePeaks: (id: string, reference: number, from: number, count: number) => Promise<number[]>;
  framesData: (id: string, from: number, count: number) => Promise<FrameData>;
  nodeHistory: (id: string, tag: number) => Promise<NodeHistory>;
  envelope: (id: string) => Promise<Envelope>;
  reactions: (id: string) => Promise<Reactions>;
  listOutputs: (id: string) => Promise<Output[]>;
  readOutput: (id: string, name: string, options?: OutputOptions) => Promise<OutputRead>;
  cancelRun: (id: string) => Promise<void>;
  watchRun: (id: string, watcher: RunWatcher) => () => void;
  diagnostics?: (query: DiagnosticsQuery) => Promise<DiagnosticsPage>;
}

export const TERMINAL: readonly RunOutcome[] = ["completed", "failed", "cancelled"];
