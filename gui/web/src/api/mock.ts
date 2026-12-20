// In-browser fake of the backend. No DOM, no network: also importable from node.
// Same cursor semantics as api/http.js so the store sees the same call pattern.
import { TERMINAL } from "../contract.js";
import type {
  Api,
  Capture,
  CaptureRecommendation,
  DiagnosticEvent,
  DiagnosticKind,
  DiagnosticStatus,
  Diagram,
  Entity,
  FieldAvailability,
  Geometry,
  Level,
  ModelMetadata,
  OutputOptions,
  Plan,
  RecorderRegistration,
  Reference,
  RunEvent,
  RunInfo,
  RunOutcome,
  RunStatus,
  Script,
  Source,
  StoreyProfile,
  StoreyProfileRow,
  TagRange,
} from "../contract.js";

type MockScript = Omit<Script, "name"> & {
  model: string;
  thinned?: boolean;
  recover?: boolean;
  sparse?: boolean;
  native?: boolean;
  guard?: boolean;
  source?: string;
};
type MockModel = ReturnType<typeof build> & {
  scriptPath?: string;
  towerMemberLoads?: boolean;
  modeCount?: number;
};
interface MockRun extends Omit<RunInfo, "frames" | "outcome"> {
  script: MockScript;
  outcome: RunOutcome;
  failedCalls: number;
  model: MockModel;
  events: RunEvent[];
  times: number[];
  peaks: number[];
  phases: number[];
  rates: number[];
  sparseFrames: number[];
  firstFrame: number;
  plan?: Plan;
  sourceRevision?: Source & { sidecar: object };
  capture?: Capture;
  timer?: ReturnType<typeof setTimeout>;
  cancel?: () => void;
  guardFrame?: number;
  storeyTerms?: WeakMap<
    object,
    Map<string, { level: Level; cut?: ReturnType<typeof mockCutTerms>; error?: string }[]>
  >;
  storeyEnvelopes?: Map<string, StoreyEnvelopeProgress>;
}

type StoreyEnvelopeProgress = Awaited<ReturnType<Api["storeyEnvelope"]>> & {
  rows: StoreyEnvelopeRow[];
  coverage?: ReturnType<typeof mockCoverage>;
  displacementCoverage?: ReturnType<typeof mockCoverage>;
  about?: number[];
};
type StoreyEnvelopeRow = {
  level: string;
  z: number;
  error?: string;
  min: Record<string, number[]>;
  max: Record<string, number[]>;
  minFrames: Record<string, number[]>;
  maxFrames: Record<string, number[]>;
  localDriftMinNodes: number[][];
  localDriftMaxNodes: number[][];
};

type WithoutPosition<Event> = Event extends RunEvent ? Omit<Event, "seq" | "ms"> : never;
type MockRunEvent = WithoutPosition<RunEvent>;

type MockEndpoints = {
  [K in Exclude<keyof Api, "watchRun" | "projectUrl">]-?: (
    ...args: Parameters<Api[K]>
  ) => Awaited<ReturnType<Api[K]>>;
};

const delay = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- models -------------------------------------------------------------

function builder(ndm: Geometry["ndm"]) {
  const g: Geometry = { ndm, nodeIds: [], coords: [], elements: [], fixed: [] };
  let eid = 1;
  return {
    g,
    node(tag, x, y, z = 0) {
      g.nodeIds.push(tag);
      g.coords.push(x, y, z);
    },
    el(type, nodes) {
      g.elements.push({ id: eid++, type, nodes });
    },
    fix(node, dofs) {
      g.fixed.push({ node, dofs });
    },
  };
}

// nx * ny grid of columns, `levels` floors above the base, Z up.
function frame3d(nx, ny, levels, bay = 6, story = 3.5) {
  const b = builder(3);
  const tag = (i, j, k) => 1 + i + nx * (j + ny * k);
  for (let k = 0; k <= levels; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) b.node(tag(i, j, k), i * bay, j * bay, k * story);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) b.fix(tag(i, j, 0), [1, 2, 3, 4, 5, 6]);
  for (let k = 1; k <= levels; k++) {
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) b.el("forceBeamColumn3d", [tag(i, j, k - 1), tag(i, j, k)]);
    for (let j = 0; j < ny; j++)
      for (let i = 0; i + 1 < nx; i++) b.el("elasticBeamColumn3d", [tag(i, j, k), tag(i + 1, j, k)]);
    for (let j = 0; j + 1 < ny; j++)
      for (let i = 0; i < nx; i++) b.el("elasticBeamColumn3d", [tag(i, j, k), tag(i, j + 1, k)]);
  }
  return b.g;
}

function portal2d() {
  const b = builder(2);
  const nx = 4,
    levels = 3;
  const tag = (i, k) => 10 * k + i + 1;
  for (let k = 0; k <= levels; k++) for (let i = 0; i < nx; i++) b.node(tag(i, k), i * 7.2, k * 3.6);
  for (let i = 0; i < nx; i++) b.fix(tag(i, 0), [1, 2, 3]);
  for (let k = 1; k <= levels; k++) {
    for (let i = 0; i < nx; i++) b.el("dispBeamColumn2d", [tag(i, k - 1), tag(i, k)]);
    for (let i = 0; i + 1 < nx; i++) b.el("elasticBeamColumn2d", [tag(i, k), tag(i + 1, k)]);
  }
  b.el("Truss", [tag(0, 0), tag(1, 1)]); // Parallel braces carry self-equilibrating fixture loads.
  b.el("Truss", [tag(0, 0), tag(1, 1)]);
  b.el("zeroLength", [tag(3, 0), tag(3, 0)]);
  return b.g;
}

function shellPlate() {
  const b = builder(3);
  const nx = 12,
    ny = 8,
    L = 12,
    W = 8;
  const tag = (i, j) => 1 + i + (nx + 1) * j;
  for (let j = 0; j <= ny; j++)
    for (let i = 0; i <= nx; i++) b.node(tag(i, j), (i * L) / nx, (j * W) / ny, 0);
  for (let j = 0; j <= ny; j++)
    for (let i = 0; i <= nx; i++) if (i === 0 || j === 0 || i === nx || j === ny) b.fix(tag(i, j), [1, 2, 3]);
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      if (i < 2 && j < 2) {
        b.el("ShellDKGT", [tag(i, j), tag(i + 1, j), tag(i + 1, j + 1)]);
        b.el("ShellDKGT", [tag(i, j), tag(i + 1, j + 1), tag(i, j + 1)]);
      } else b.el("ShellMITC4", [tag(i, j), tag(i + 1, j), tag(i + 1, j + 1), tag(i, j + 1)]);
    }
  return b.g;
}

function soilBlock() {
  const b = builder(3);
  const nx = 6,
    ny = 3,
    nz = 4,
    h = 1.5;
  const tag = (i, j, k) => 1 + i + (nx + 1) * (j + (ny + 1) * k);
  for (let k = 0; k <= nz; k++)
    for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) b.node(tag(i, j, k), i * h, j * h, k * h);
  for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) b.fix(tag(i, j, 0), [1, 2, 3]);
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++)
        b.el("stdBrick", [
          tag(i, j, k),
          tag(i + 1, j, k),
          tag(i + 1, j + 1, k),
          tag(i, j + 1, k),
          tag(i, j, k + 1),
          tag(i + 1, j, k + 1),
          tag(i + 1, j + 1, k + 1),
          tag(i, j + 1, k + 1),
        ]);
  // a pile cap on top: a short column and a lumped mass node
  const top = 10000;
  b.node(top, 4.5, 2.25, nz * h + 3);
  b.el("elasticBeamColumn3d", [tag(3, 1, nz), top]);
  b.node(top + 1, 4.5, 2.25, nz * h + 3);
  b.el("zeroLength", [top, top + 1]);
  return b.g;
}

// Mega-tall-sized tower: ~27k nodes, ~50k elements. A shell core (two cells of
// walls, two shell rows per story) inside a setback perimeter frame with radial
// and ring beams, braced bays and outriggers every tenth floor.
function megaTall() {
  const b = builder(3);
  const STORIES = 120,
    H = 5,
    CS = 12,
    CH = 24; // core: CS segments per side, side CH m
  const NP = 7; // perimeter segments per side: 28 columns
  let tag = 0;
  const add = (x, y, z) => (b.node(++tag, x, y, z), tag);
  // core plan: 4*CS perimeter points, then the two cross walls (shared centre)
  const half = CH / 2,
    step = CH / CS;
  const corePlan = [];
  for (let side = 0; side < 4; side++)
    for (let i = 0; i < CS; i++) {
      const t = -half + i * step;
      corePlan.push(
        [
          [t, -half],
          [half, t],
          [-t, half],
          [-half, -t],
        ][side],
      );
    }
  const wallA = [],
    wallB = []; // plan indices along y=0 and x=0, ends on the core perimeter
  wallA.push(3 * CS + CS / 2);
  for (let i = 1; i < CS; i++) wallA.push(corePlan.push([-half + i * step, 0]) - 1);
  wallA.push(CS + CS / 2);
  const centre = wallA[CS / 2];
  wallB.push(CS / 2);
  for (let i = 1; i < CS; i++) wallB.push(i === CS / 2 ? centre : corePlan.push([0, -half + i * step]) - 1);
  wallB.push(2 * CS + CS / 2);
  const coreLevels = 2 * STORIES + 1;
  const core = []; // core[level][planIndex] -> tag
  for (let j = 0; j < coreLevels; j++) core.push(corePlan.map(([x, y]) => add(x, y, (j * H) / 2)));
  for (const t of core[0]) b.fix(t, [1, 2, 3, 4, 5, 6]);
  const quad = (lo, hi, a, c) => b.el("ShellMITC4", [lo[a], lo[c], hi[c], hi[a]]);
  for (let j = 0; j + 1 < coreLevels; j++) {
    const lo = core[j],
      hi = core[j + 1];
    for (let i = 0; i < 4 * CS; i++) quad(lo, hi, i, (i + 1) % (4 * CS));
    for (const w of [wallA, wallB]) for (let i = 0; i + 1 < w.length; i++) quad(lo, hi, w[i], w[i + 1]);
  }
  // perimeter: a square that steps in with height
  const sideAt = (k) => (k <= 40 ? 60 : k <= 80 ? 52 : k <= 100 ? 44 : 36);
  const ring = (L) => {
    const pts = [],
      hl = L / 2,
      d = L / NP;
    for (let side = 0; side < 4; side++)
      for (let i = 0; i < NP; i++) {
        const t = -hl + i * d;
        pts.push(
          [
            [t, -hl],
            [hl, t],
            [-t, hl],
            [-hl, -t],
          ][side],
        );
      }
    return pts;
  };
  const NC = 4 * NP;
  let prevCols = null;
  for (let k = 0; k <= STORIES; k++) {
    const z = k * H,
      pts = ring(sideAt(k));
    const cols = pts.map(([x, y]) => add(x, y, z));
    if (k === 0) {
      for (const t of cols) b.fix(t, [1, 2, 3, 4, 5, 6]);
      prevCols = cols;
      continue;
    }
    const mids = pts.map(([x, y], i) => {
      const [x2, y2] = pts[(i + 1) % NC];
      return add((x + x2) / 2, (y + y2) / 2, z);
    });
    const coreFloor = core[2 * k];
    const radial = pts.map(([x, y], i) => {
      const [cx, cy] = corePlan[Math.round((i * 4 * CS) / NC) % (4 * CS)];
      return add((x + cx) / 2, (y + cy) / 2, z);
    });
    for (let i = 0; i < NC; i++) {
      const n = (i + 1) % NC;
      b.el("DispBeamColumn3d", [prevCols[i], cols[i]]);
      b.el("DispBeamColumn3d", [cols[i], mids[i]]);
      b.el("DispBeamColumn3d", [mids[i], cols[n]]);
      b.el("DispBeamColumn3d", [cols[i], radial[i]]);
      b.el("DispBeamColumn3d", [radial[i], coreFloor[Math.round((i * 4 * CS) / NC) % (4 * CS)]]);
      b.el("DispBeamColumn3d", [radial[i], radial[n]]);
      b.el("DispBeamColumn3d", [mids[i], radial[i]]);
      b.el("Truss", [prevCols[i], mids[i]]);
      if (k % 10 === 0) {
        const c = Math.round((i * 4 * CS) / NC) % (4 * CS);
        b.el("ElasticBeam3d", [cols[i], core[2 * k - 1][c]]);
        b.el("ElasticBeam3d", [prevCols[i], core[2 * k][c]]);
      }
    }
    for (let i = 0; i < 4 * CS; i++) b.el("DispBeamColumn3d", [coreFloor[i], coreFloor[(i + 1) % (4 * CS)]]);
    prevCols = cols;
  }
  return b.g;
}

const FACTORIES = {
  frame: () => frame3d(4, 3, 4),
  portal: portal2d,
  torsion: () => frame3d(2, 2, 1, 4, 4),
  shell: shellPlate,
  soil: soilBlock,
  grid: () => frame3d(8, 9, 22), // 1,656 nodes, 4,378 elements
  huge: () => frame3d(15, 15, 29), // 6,750 nodes, 18,705 elements
  megatall: megaTall, // 26,737 nodes, 50,592 elements
};
// ---- scripts ------------------------------------------------------------

const BASE: MockScript[] = [
  { path: "examples/frames/frame3d_pushover.tcl", group: "examples/frames", model: "frame" },
  { path: "examples/frames/torsion.tcl", group: "examples/frames", model: "torsion" },
  { path: "examples/frames/thinned_capture.tcl", group: "examples/frames", model: "frame", thinned: true },
  { path: "examples/frames/portal2d_dynamic.tcl", group: "examples/frames", model: "portal" },
  { path: "examples/shells/plate_mitc4.tcl", group: "examples/shells", model: "shell" },
  { path: "examples/soil/brick_column_pile.tcl", group: "examples/soil", model: "soil" },
  { path: "tests/fixtures/multi_batch/frame_grid.tcl", group: "tests/fixtures/multi_batch", model: "grid" },
  { path: "tests/fixtures/stress/huge_frame.tcl", group: "tests/fixtures/stress", model: "huge" },
  { path: "tests/fixtures/stress/megatall_tower.tcl", group: "tests/fixtures/stress", model: "megatall" },
  { path: "examples/frames/recovered_analyze.tcl", group: "examples/frames", model: "frame", recover: true },
  { path: "examples/frames/sparse_recorder.tcl", group: "examples/frames", model: "frame", sparse: true },
  { path: "examples/frames/portal2d_moment.tcl", group: "examples/frames", model: "portal" },
  { path: "examples/frames/two_domains.tcl", group: "examples/frames", model: "domains" },
  { path: "tests/fixtures/broken/convergence.tcl", group: "tests/fixtures/broken", model: "problems" },
  { path: "tests/fixtures/broken/missing_material.tcl", group: "tests/fixtures/broken", model: "broken" },
];
const KINDS = ["frame", "portal", "shell", "soil"];
const GROUPS = [
  "parity/elements",
  "parity/materials",
  "parity/sections",
  "parity/analysis",
  "verification",
  "benchmarks",
];
const SCRIPTS = [...BASE];
const mockDefinitions = {
  materials: [
    "uniaxialMaterial Steel02 1 345 200000 0.01 18 0.925 0.15",
    "uniaxialMaterial Concrete02 2 -35 -0.002 -7 -0.006 0.1 3 200",
    "nDMaterial ElasticIsotropic 3 30000 0.2",
  ],
  sections: [
    "section Fiber 1 { ... }",
    "section Fiber 2 { ... }",
    "section ElasticMembranePlateSection 3 30000 0.2 0.25 0",
  ],
  transforms: ["geomTransf Linear 1", "geomTransf PDelta 2 0 1 0"],
};
const tclIncludes = ["examples/frames/library.tcl", "examples/frames/loads.tcl"];
BASE[0].includes = tclIncludes;
SCRIPTS.push(
  {
    path: tclIncludes[0],
    group: "examples/frames",
    model: "frame",
    role: "included",
    includedBy: [BASE[0].path],
    roots: [BASE[0].path],
    source: ["proc frameMaterial {} { return 1 }", ...mockDefinitions.materials, ""].join("\n"),
  },
  {
    path: tclIncludes[1],
    group: "examples/frames",
    model: "frame",
    role: "included",
    includedBy: [BASE[0].path],
    roots: [BASE[0].path],
    source: "load $roofNode 1.0 0.0 0.0\n",
  },
  {
    path: "examples/frames/member_fragment.tcl",
    group: "examples/frames",
    model: "broken",
    role: "fragment",
    source: "element elasticBeamColumn $tag $i $j $A $E $I $transf\n",
  },
  {
    path: "examples/python/native_section_recorder.py",
    group: "examples/python",
    model: "portal",
    native: true,
  },
  {
    path: "examples/python/portal.py",
    group: "examples/python",
    model: "portal",
    includes: ["examples/python/sections.py"],
    source:
      "import sections\nfrom strut import opensees as ops\nops.model('basic', '-ndm', 2)\nops.node(1, 0, 0)\nops.node(2, 0, 3)\nops.analyze(10)\n",
  },
  {
    path: "examples/python/sections.py",
    group: "examples/python",
    model: "portal",
    role: "included",
    includedBy: ["examples/python/portal.py"],
    roots: ["examples/python/portal.py"],
    source: "steel_modulus = 200e9\n",
  },
  { path: "examples/frames/capture_disk_guard.tcl", group: "examples/frames", model: "frame", guard: true },
);
for (let i = 0; i < 1073; i++) {
  const group = `tests/${GROUPS[i % GROUPS.length]}`;
  const word = ["beam", "column", "truss", "wall", "slab", "brace", "pier", "frame"][(i * 7) % 8];
  SCRIPTS.push({ path: `${group}/${word}_${String(i).padStart(4, "0")}.tcl`, group, model: KINDS[i % 4] });
}
const nameOf = (p) => p.slice(p.lastIndexOf("/") + 1);

function sourceFor(s, g) {
  if (s.source) return s.source;
  const includeLines = (s.includes ?? []).map(
    (path) => `source [file join [file dirname [info script]] ${nameOf(path)}]`,
  );
  const lines = [
    ...includeLines,
    `# ${s.path}`,
    `# mock source: the real backend returns the file text`,
    "wipe",
    `model BasicBuilder -ndm ${g ? g.ndm : 3} -ndf ${g && g.ndm === 2 ? 3 : 6}`,
  ];
  if (!g) return [...lines, "uniaxialMaterial Steel02 1 $Fy $E 0.01", "# $Fy is never set", ""].join("\n");
  if (!s.includes?.includes(tclIncludes[0])) lines.push(...mockDefinitions.materials);
  lines.push(...mockDefinitions.sections, ...mockDefinitions.transforms);
  const shown = Math.min(g.nodeIds.length, 40);
  for (let i = 0; i < shown; i++)
    lines.push(
      `node ${g.nodeIds[i]} ${g.coords
        .slice(3 * i, 3 * i + g.ndm)
        .map((v) => +v.toFixed(3))
        .join(" ")}`,
    );
  if (shown < g.nodeIds.length) lines.push(`# ... ${g.nodeIds.length - shown} more nodes`);
  for (const f of g.fixed.slice(0, 10)) lines.push(`fix ${f.node} ${f.dofs.map(() => 1).join(" ")}`);
  for (const e of g.elements.slice(0, 30)) lines.push(`element ${e.type} ${e.id} ${e.nodes.join(" ")} ...`);
  lines.push(
    "",
    g.ndm === 2
      ? "pattern Plain 1 Linear { load 11 0 -10 8 }"
      : "pattern Plain 1 Linear { load 5 0 -10 0 0 0 0 }",
    "system BandGeneral; numberer RCM; constraints Plain",
    "integrator LoadControl 0.1; algorithm Newton; analysis Static",
    "analyze 10",
    "loadConst -time 0.0",
    "recorder Node -file roof_disp.out -time -node 5 -dof 1 2 disp",
    ...(s.sparse ? ["recorder Node -file roof_sparse.out -time -dT 0.06 -node 5 -dof 1 2 3 disp"] : []),
    "analysis Transient",
    s.model === "problems"
      ? 'if {[analyze 600 0.02] != 0} { error "transient analysis failed" }'
      : "analyze 600 0.02",
    ...(s.recover ? ["loadConst -time 0.0", "analyze 40 0.02"] : []),
    ...(s.model === "domains"
      ? ["wipe", "model BasicBuilder -ndm 2 -ndf 3", "source portal2d_dynamic.tcl"]
      : []),
    "",
  );
  return lines.join("\n");
}

const MATERIALS = [
  { tag: "1", type: "Steel02", kind: "uniaxial", Fy: 345, E0: 200000, b: 0.01 },
  { tag: "2", type: "Concrete02", kind: "uniaxial", fpc: -35, epsc0: -0.002 },
  { tag: "3", type: "ElasticIsotropic", kind: "nd", E: 30000, nu: 0.2 },
];
// [y min, z min, y max, z max, rows, columns] for each mock patch.
const patches = {
  "1": [
    [-0.3, -0.15, -0.27, 0.15, 2, 8],
    [-0.27, -0.012, 0.27, 0.012, 8, 2],
    [0.27, -0.15, 0.3, 0.15, 2, 8],
  ],
  "2": [[-0.225, -0.2, 0.225, 0.2, 9, 8]],
};
const profiles = Object.fromEntries(
  Object.entries(patches).map(([id, rects]) => [
    id,
    {
      loops: rects.map(([a, b, c, d]) => [
        [a, b],
        [c, b],
        [c, d],
        [a, d],
      ]),
      materials: rects.map(() => id),
    },
  ]),
);
const SECTIONS = [
  { tag: "1", type: "Fiber", fiberCount: 48 },
  { tag: "2", type: "Fiber", fiberCount: 72 },
  { tag: "3", type: "ElasticMembranePlateSection", thickness: 0.25, material: "3" },
];
const TRANSFORMS = [
  { tag: "1", type: "Linear" },
  { tag: "2", type: "PDelta", vecxz: [0, 1, 0] },
];

function build(kind: string) {
  const geometry: Geometry = (FACTORIES[kind] ?? FACTORIES.frame)();
  if (kind === "problems") {
    geometry.nodeIds.push(99999);
    geometry.coords.push(0, 0, 0);
    geometry.fixed = [];
  }
  const { nodeIds, coords, elements, ndm } = geometry;
  const min = [Infinity, Infinity, Infinity],
    max = [-Infinity, -Infinity, -Infinity];
  const elementTypes = {};
  const floors = new Map();
  const fixed = new Map(geometry.fixed.map(({ node, dofs }) => [node, dofs]));
  const indices = new Map();
  const samples = new Map();
  const axis = kind === "portal" ? 1 : 2;
  for (let i = 0; i < nodeIds.length; i++) {
    const tag = nodeIds[i];
    indices.set(tag, i);
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], coords[3 * i + k]);
      max[k] = Math.max(max[k], coords[3 * i + k]);
    }
    const height = coords[3 * i + axis];
    samples.set(height, i);
    if (height > 0 && ndm === 3 && kind !== "soil" && !fixed.has(tag)) {
      if (!floors.has(height)) floors.set(height, []);
      floors.get(height).push(tag);
    }
  }
  for (const { type } of elements) elementTypes[type] = (elementTypes[type] ?? 0) + 1;
  const massNodes = kind === "problems" ? [] : nodeIds.filter((tag, i) => !fixed.has(tag) && i % 4 === 0);
  geometry.masses = { nodes: massNodes, values: massNodes.flatMap(() => [2.5, 2.5, 1.25]) };
  geometry.constraints = Array.from(floors.values())
    .filter((floor) => floor.length > 1)
    .map(([retained, ...constrained]) => ({ type: "rigidDiaphragm", retained, constrained }));
  const summary = {
    ndf: ndm === 2 || kind === "soil" ? 3 : 6,
    elementTypes,
    materials: MATERIALS.length,
    sections: SECTIONS.length,
    transforms: TRANSFORMS.length,
    totalMass: [2.5, 2.5, 1.25].map((v) => v * massNodes.length),
    bbox: [...min, ...max],
  };
  const modelId = `mock-model-${kind}`;
  const sampleIndices = kind === "shell" ? [58] : [...samples.values()];
  return { geometry, summary, modelId, kind, indices, fixed, massTags: new Set(massNodes), sampleIndices };
}

// Motion is separable by elevation (or by the plate's plan coordinates). The
// same evaluator serves a full frame, an exact peak and a single-node history.
function spaceFrameMotion(reach, sine, second, out, offset) {
  out[offset] = 0.08 * reach * sine + 0.015 * Math.sin(Math.PI * reach) * second;
  out[offset + 1] = 0.03 * reach * second;
  out[offset + 2] = -0.002 * reach;
}

function motion(m, t) {
  const {
    kind,
    geometry: { coords },
    summary: { bbox },
  } = m;
  const s = Math.sin(2 * Math.PI * t),
    q = Math.sin(4 * Math.PI * t + 0.6);
  return (i, out, offset) => {
    const j = i * 3;
    let x = 0,
      y = 0,
      z = 0;
    if (kind === "portal") {
      const r = coords[j + 1] / bbox[4];
      x = 0.06 * r * s + 0.01 * Math.sin(Math.PI * r) * q;
      y = -0.002 * r;
    } else if (kind === "torsion") {
      const angle = (0.016 * s * coords[j + 2]) / bbox[5];
      x = -(coords[j + 1] - bbox[4] / 2) * angle;
      y = (coords[j] - bbox[3] / 2) * angle;
    } else if (kind === "shell") {
      z =
        -0.05 *
        Math.sin((Math.PI * coords[j]) / bbox[3]) *
        Math.sin((Math.PI * coords[j + 1]) / bbox[4]) *
        (0.6 + 0.4 * s);
    } else {
      spaceFrameMotion(coords[j + 2] / bbox[5], s, q, out, offset);
      return;
    }
    out[offset] = x;
    out[offset + 1] = y;
    out[offset + 2] = z;
  };
}

const missing = (what) => Object.assign(new Error(`No such ${what}`), { status: 404 });
const unsupported = (route) =>
  Object.assign(new Error(`Route not found: ${route}`), { status: 404, unsupported: true });
const descriptor = ({
  path,
  group,
  role = "entry",
  includes = [],
  includedBy = [],
  roots = role === "entry" ? [path] : [],
}: MockScript): Script => ({
  path,
  group,
  name: nameOf(path),
  role,
  includes,
  includedBy,
  roots,
  language: path.endsWith(".py") ? "python" : "tcl",
});
const DIAGNOSTIC_ENVIRONMENT = {
  engine: "mock 1.0.0",
  python: "/mock/bin/python",
  platform: "mock-linux",
  threads: 4,
};
const DIAGNOSTIC_EPOCH = Date.parse("2026-12-01T08:00:00Z");

/** Mock diagnostics history: a deterministic, newest-last record of opens, inspections and runs. */
function createDiagnosticLog() {
  const events: DiagnosticEvent[] = [];
  function record(
    kind: DiagnosticKind,
    path: string,
    status: DiagnosticStatus,
    extra: Partial<DiagnosticEvent> = {},
  ) {
    const matching = events.filter((e) => e.kind === kind && e.path === path);
    if (status === "success") for (const e of matching) if (e.status === "failed") e.resolved = true;
    const event: DiagnosticEvent = {
      id: events.length + 1,
      kind,
      path,
      status,
      startedAt: Date.now(),
      durationMs: 0,
      message: status === "success" ? "" : status,
      scriptHash: hashText(path),
      environment: DIAGNOSTIC_ENVIRONMENT,
      options: {},
      model: {},
      stages: [],
      diagnostics: [],
      regression: status === "failed" && matching.some((e) => e.status === "success"),
      resolved: false,
      ...extra,
    };
    events.push(event);
    return event;
  }
  const paths = [
    "examples/frames/portal2d_dynamic.tcl",
    "tests/fixtures/broken/convergence.tcl",
    "examples/frames/frame3d.tcl",
  ];
  const broken = "tests/fixtures/broken/missing_material.tcl";
  const kinds: DiagnosticKind[] = ["open", "inspection", "run"];
  for (let i = 0; i < 60; i++) {
    const kind = kinds[i % 3],
      path = paths[Math.floor(i / 3) % paths.length];
    const status: DiagnosticStatus = kind === "run" && i % 9 === 8 ? "cancelled" : "success";
    record(kind, path, status, {
      startedAt: DIAGNOSTIC_EPOCH + i * 60_000,
      durationMs: 40 + ((i * 37) % 900),
      message: status === "cancelled" ? "Cancelled by user" : "",
      options: kind === "run" ? { threads: 4, capture: "standard" } : {},
      model: kind === "open" ? {} : { ndm: 2, ndf: 3, nodes: 6 + i, elements: 6 + i },
      stages:
        kind === "run"
          ? [
              { name: "model", durationMs: 12 },
              { name: "analysis", durationMs: 30 + i, steps: 100 },
            ]
          : [],
      ...(kind === "run" ? { runId: `mock-seed-${i}`, frames: 100 + i } : {}),
    });
  }
  const failure = {
    message: 'can\'t read "Fy": no such variable',
    file: broken,
    line: 5,
    diagnostics: [{ level: "error", message: 'can\'t read "Fy": no such variable', file: broken, line: 5 }],
  };
  record("inspection", broken, "success", {
    startedAt: DIAGNOSTIC_EPOCH + 61 * 60_000,
    durationMs: 120,
    model: { ndm: 2, ndf: 3, nodes: 4, elements: 3 },
  });
  record("inspection", broken, "failed", {
    startedAt: DIAGNOSTIC_EPOCH + 62 * 60_000,
    durationMs: 80,
    ...failure,
  });
  record("inspection", broken, "failed", {
    startedAt: DIAGNOSTIC_EPOCH + 63 * 60_000,
    durationMs: 75,
    ...failure,
  });
  record("inspection", broken, "success", {
    startedAt: DIAGNOSTIC_EPOCH + 64 * 60_000,
    durationMs: 130,
    model: { ndm: 2, ndf: 3, nodes: 4, elements: 3 },
    diagnostics: [{ level: "warning", message: "Material 1 is defined but unused" }],
  });
  return {
    record,
    query({ q = "", kind = "", status = "", limit = 50, offset = 0 }) {
      const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
      const items = events
        .filter(
          (e) =>
            (!kind || e.kind === kind) &&
            (!status ||
              (status === "regression"
                ? e.regression
                : status === "resolved"
                  ? e.resolved
                  : e.status === status)) &&
            terms.every((t) =>
              [e.path, e.message, e.file ?? "", e.runId ?? "", e.kind, e.status].some((x) =>
                x.toLowerCase().includes(t),
              ),
            ),
        )
        .reverse();
      return { items: items.slice(offset, offset + limit), total: items.length };
    },
  };
}
function hashText(text: string) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return (h >>> 0).toString(16).padStart(8, "0");
}

const OUT = { "roof_disp.out": 4, "base_shear.out": 2, "large_recorder.out": 16 };

/**
 * In-memory v1 and v2 service. durationMs accelerates smoke tests, and
 * unavailable accepts Api method names to exercise unsupported views.
 */
export function createMockApi({
  latency = 5,
  durationMs = 20000,
  unavailable = [],
  budgetBytes = null,
  savedRuns = new Map(),
  towerMemberLoads = false,
}: {
  latency?: number;
  durationMs?: number;
  unavailable?: (keyof Api)[];
  budgetBytes?: number | null;
  savedRuns?: Map<string, MockRun>;
  towerMemberLoads?: boolean;
} = {}): Api {
  const scripts = new Map(SCRIPTS.map((s) => [s.path, s]));
  const diagnosticLog = createDiagnosticLog();
  const sources = new Map<string, Source>();
  const models = new Map<string, MockModel>();
  const runs = new Map(savedRuns),
    captures = new Map<string, Capture>(
      SCRIPTS.filter((script) => script.guard || script.thinned).map(({ path, guard }) => [
        path,
        guard
          ? { preset: "full" }
          : { preset: "standard", quantities: { elementForce: { interval: 4, envelope: true } } },
      ]),
    );
  for (const r of runs.values()) if (r.model) models.set(r.model.modelId, r.model);
  const get = <K, V>(map: Map<K, V>, key: K, what: string) => {
    if (!map.has(key)) throw missing(`${what}: ${key}`);
    return map.get(key);
  };
  const script = (path) => get(scripts, path, "script");
  const run = (id: string) => get(runs, id, "run");
  const model = (id) => get(models, id, "model");
  function getModel(kind) {
    const id = `mock-model-${kind}`;
    if (!models.has(id)) {
      const m: MockModel = build(kind);
      m.towerMemberLoads = towerMemberLoads;
      models.set(id, m);
    }
    return models.get(id);
  }
  function scriptModel(s) {
    if (s.model === "broken") return null;
    // Share the geometry, but each entry script has its own definition locations.
    const base = getModel(s.model === "domains" ? "frame" : s.model);
    const modelId = base.modelId + ":" + s.path;
    if (!models.has(modelId)) models.set(modelId, { ...base, modelId, scriptPath: s.path });
    return models.get(modelId);
  }
  function publicModel(m: MockModel) {
    engineeringModel(m);
    const { geometry, modelId, summary } = m;
    return { geometry, modelId, summary };
  }

  function start(r: MockRun) {
    const push = (event: MockRunEvent) => {
      if (event.kind === "analyze-start") r.calls++;
      if (event.kind === "error") r.error ??= event.message.split("\n", 1)[0];
      r.events.push({ seq: r.events.length, ms: Date.now() - r.startedAt, ...event });
    };
    const log = (text: string, stream: "stdout" | "stderr" = "stdout") => push({ kind: "log", text, stream });
    function fail(message, line, context = "") {
      const trace = `${message}${context}\n    (file "${r.path}" line ${line})`;
      push({ kind: "error", message, file: r.path, line, trace });
      log(trace, "stderr");
      finish("failed", 1);
    }
    function finish(status: RunStatus, exitCode: number) {
      clearInterval(r.timer);
      r.status = status;
      r.outcome = status === "completed" && r.failedCalls ? "completed-with-failures" : status;
      r.wallMs = Date.now() - r.startedAt;
      push({ kind: "status", status, exitCode, wallMs: r.wallMs });
      diagnosticLog.record("run", r.path, status === "completed" ? "success" : status, {
        startedAt: r.startedAt,
        durationMs: r.wallMs,
        message: r.error ?? (status === "cancelled" ? "Cancelled by user" : ""),
        runId: r.runId,
        frames: r.times.length,
        options: { threads: r.threads ?? 4 },
      });
      if (r.pinned) {
        r.saved = true;
        savedRuns.set(r.runId, r);
      }
    }
    r.cancel = () => {
      log("Cancelled by user");
      finish("cancelled", -15);
    };
    log(`strut-mock running ${r.path} with ${r.threads ?? 4} threads`);
    if (!r.model) {
      r.timer = setTimeout(() => fail('can\'t read "Fy": no such variable', 5), 120);
      return;
    }
    function domain(m) {
      r.model = m;
      r.firstFrame = r.times.length;
      r.guardFrame = null;
      const { nodeIds, elements } = m.geometry;
      push({ kind: "model", nodes: nodeIds.length, elements: elements.length, firstFrame: r.firstFrame });
    }
    function frame(time, call, step, stepLimit) {
      const at = r.times.length;
      const phase = ((call === 1 ? 1 : 8) * (step - 1)) / (stepLimit - 1);
      const sample = motion(r.model, phase);
      const xyz = [0, 0, 0];
      let peak = 0;
      for (const i of r.model.sampleIndices) {
        sample(i, xyz, 0);
        peak = Math.max(peak, Math.hypot(...xyz));
      }
      r.times[at] = time;
      r.peaks[at] = peak;
      r.phases[at] = phase;
      r.rates[at] = (call === 1 ? 1 : 8) / (((stepLimit - 1) * time) / step);
      if (r.script.guard && call === 2 && step >= 120 && r.guardFrame == null) {
        const optional = mockLayouts(r.model, r.capture).list.get("fiberStressStrain.1");
        if (optional?.option.history) {
          r.guardFrame = at;
          push({
            kind: "capture-stopped",
            field: optional.id,
            reason: "Disk guard reserve reached",
            historyOnly: true,
          });
        }
      }
      if (r.script.sparse && call > 1 && step % 3 === 0) r.sparseFrames.push(at);
    }
    domain(r.model);
    let call = 1,
      step = 0,
      steps = 10,
      command = "analyze 10",
      callAt = Date.now();
    push({ kind: "analyze-start", call, command, steps });
    const interval = Math.min(250, Math.max(10, durationMs / 80));
    r.timer = setInterval(() => {
      const elapsed = Date.now() - callAt;
      const duration =
        call === 1
          ? Math.min(500, durationMs / 5)
          : call === 2
            ? durationMs
            : Math.max(100, (durationMs * steps) / 600);
      const failing = (r.script.model === "problems" || r.script.recover) && call === 2;
      const end = failing ? 210 : steps;
      const target = Math.min(end, Math.max(step, Math.floor((elapsed * steps) / duration)));
      if (target === step) return;
      if (failing && step < 120 && target >= 120) log("WARNING: Newton iteration limit approached");
      const dt = call === 1 ? 0.1 : 0.02;
      while (step < target) frame(++step * dt, call, step, steps);
      const time = r.times.at(-1);
      push({
        kind: "progress",
        call,
        step,
        steps,
        time,
        frames: r.times.length,
        stepsPerSec: (step * 1000) / elapsed,
      });
      if (step < end) return;
      push({
        kind: "analyze",
        call,
        command,
        rc: failing ? -3 : 0,
        time,
        frames: r.times.length,
        patternFactors: call === 1 ? { 1: time * 2 } : undefined,
      });
      if (failing) r.failedCalls++;
      if (failing && !r.script.recover) {
        const text = sources.get(r.path)?.text ?? sourceFor(r.script, r.model.geometry);
        const line =
          text.split("\n").findIndex((line) => line.includes('error "transient analysis failed"')) + 1;
        fail(
          "transient analysis failed",
          line || 1,
          '\n    while executing "error \"transient analysis failed\""',
        );
      } else if (call === 1 || (call === 2 && (r.script.model === "domains" || r.script.recover))) {
        if (call === 2 && r.script.model === "domains") domain(getModel("portal"));
        else log("loadConst -time 0.0; switching to Transient");
        call++;
        steps = call === 2 ? 600 : 40;
        command = `analyze ${steps} 0.02`;
        step = 0;
        callAt = Date.now();
        push({ kind: "analyze-start", call, command, steps });
      } else {
        log("analysis done");
        finish("completed", 0);
      }
    }, interval);
  }

  function history(r, tag) {
    const i = get(r.model.indices, tag, "node");
    const times = r.times.slice(r.firstFrame),
      ux = [],
      uy = [],
      uz = [];
    const xyz = [0, 0, 0];
    for (let j = r.firstFrame; j < r.times.length; j++) {
      motion(r.model, r.phases[j])(i, xyz, 0);
      ux.push(xyz[0]);
      uy.push(xyz[1]);
      uz.push(xyz[2]);
    }
    return { times, ux, uy, uz };
  }

  let nextRun = Math.max(0, ...[...runs.keys()].map((id) => Number(id.split("-").at(-1)) || 0)),
    lastEvicted = null;
  const runInfo = ({
    runId,
    path,
    status,
    outcome,
    mtime,
    startedAt,
    wallMs,
    times,
    threads,
    calls,
    error,
    pinned,
    saved,
    bytes,
  }: MockRun): RunInfo => ({
    runId,
    path,
    status,
    outcome,
    mtime,
    scriptMtime: mtime,
    startedAt,
    wallMs,
    frames: times.length,
    threads,
    calls,
    error,
    pinned,
    saved,
    bytes,
  });
  function retention(expected = 0) {
    const usedBytes = [...runs.values()].reduce((sum, item) => sum + item.bytes, 0);
    const victim = [...runs.values()].find((item) => item.status !== "running" && !item.pinned);
    const savedBytes = [...runs.values()].reduce((sum, item) => sum + (item.saved ? item.bytes : 0), 0);
    const overflow = budgetBytes != null && usedBytes + expected > budgetBytes;
    const refusal =
      overflow && (!victim || usedBytes - victim.bytes + expected > budgetBytes)
        ? `Run needs ${expected} bytes. Saved runs occupy ${savedBytes} bytes against the ${budgetBytes}-byte budget.`
        : null;
    return {
      budgetBytes,
      usedBytes,
      savedBytes,
      refusal,
      lastEvicted,
      wouldEvict: victim && overflow ? runInfo(victim) : null,
    };
  }
  function previous(path) {
    return [...runs.values()]
      .reverse()
      .find(
        (r) =>
          r.path === path &&
          r.status === "completed" &&
          !r.failedCalls &&
          r.mtime === (sources.get(path)?.mtime ?? 1_800_000_000),
      );
  }
  const impl: Omit<MockEndpoints, "storeyProfile"> & {
    storeyProfile(
      id: string,
      frame: number,
      group?: string,
      reference?: Reference,
      sampled?: boolean,
    ): StoreyProfile;
  } = {
    scriptTree(path) {
      const files = [],
        seen = new Set();
      function visit(path, parent = null, line = null) {
        if (seen.has(path)) return;
        seen.add(path);
        files.push({ path, parent, line });
        (script(path).includes ?? []).forEach((child, i) => visit(child, path, i + 1));
      }
      visit(path);
      return { path, files };
    },
    lastCapture: (path) => ({ capture: captures.get(script(path).path) ?? null }),
    planRun(path, threads, capture, steps) {
      const s = script(path),
        m = scriptModel(s);
      if (!m) throw missing("model");
      const plan = mockPlan(m, capture, threads, previous(path), steps);
      plan.retention = retention(plan.totalBytes);
      return { ...plan, wouldEvict: plan.retention.wouldEvict };
    },
    modelMetadata: (id) => engineeringModel(model(id)).metadata,
    runMetadata: (id) => engineeringModel(run(id).model).metadata,
    fields(id) {
      const r = run(id);
      const fields = r.model
        ? [...mockLayouts(r.model, r.capture).list.values()].map((field) => {
            const count = mockCount(r, field),
              samples = r.times.length - r.firstFrame;
            return {
              id: field.id,
              coverage: mockCoverage(r, field),
              envelopeCoverage: mockCoverage(r, field, true),
              quantity: field.quantity,
              width: field.width,
              entityCount: field.entities.length,
              option: field.option,
              count,
              samples,
              lastFrame: count ? mockFrame(r, field, count - 1) : null,
              historyStopped:
                r.guardFrame != null && field.id === "fiberStressStrain.1"
                  ? "Disk guard reserve reached"
                  : null,
              error: null,
              historyBytes: count * (field.width * 4 + 12),
              envelopeBytes: field.option.envelope ? field.width * 16 : 0,
              parseMs: samples * 0.03,
              storeMs: count * 0.01,
            };
          })
        : [];
      const supported: Record<string, Set<number>> = {};
      if (r.model)
        for (const field of mockLayouts(r.model, ALL_MOCK_CAPTURE).list.values()) {
          const tags = (supported[field.quantity] ??= new Set());
          for (const entity of field.entities) tags.add(entity.id);
        }
      return {
        nativeRecorders: r.times.length > r.firstFrame ? mockNativeRecorders(r) : [],
        firstFrame: r.firstFrame,
        status: r.status,
        outcome: r.outcome,
        scriptMtime: r.mtime,
        fields,
        capturePlan: r.plan,
        supported: Object.fromEntries(Object.entries(supported).map(([key, tags]) => [key, ranges(tags)])),
      };
    },
    fieldLayout(id, name, from = 0, count = 1) {
      const layout = mockField(run(id), name),
        total = layout.entities.length;
      from = Math.min(from, total);
      const next = Math.min(total, from + Math.min(count, 1000));
      return { id: name, from, next, total, entities: layout.entities.slice(from, next) };
    },
    fieldData(id, name, from = 0, count = 1) {
      const r = run(id);
      return mockFieldPage(r, mockField(r, name), from, count);
    },
    fieldEntity(id, name, tag, from = 0, count = 1) {
      const r = run(id);
      return mockFieldPage(r, mockField(r, name), from, count, tag);
    },
    fieldIndex(id, name, from = 0, count = 1) {
      const r = run(id),
        field = mockField(r, name);
      from = Math.min(from, mockCount(r, field));
      count = Math.min(count, mockCount(r, field) - from);
      const steps = Uint32Array.from({ length: count }, (_, i) => (from + i) * field.option.interval);
      const times = Float64Array.from(steps, (step) => r.times[r.firstFrame + step]);
      return { from, count, width: 12, steps, times, coverage: mockCoverage(r, field) };
    },
    fieldEnvelope(id, name) {
      const r = run(id);
      return mockEnvelope(r, mockField(r, name));
    },
    memberInteriors(id, frame, envelope) {
      const r = run(id),
        { list } = mockLayouts(r.model, r.capture);
      const field = list.get("memberForce"),
        catalog = engineeringModel(r.model);
      if (!field || !mockCount(r, field) || (!envelope && (frame - r.firstFrame) % field.option.interval))
        return {};
      const result: Record<string, Diagram | string> = { _defaultInterior: "equilibrium" };
      const sections = list.get("sectionForce.2");
      const tags = new Set<number>(catalog.loadedMembers);
      if (r.model.kind !== "megatall") for (const tag of sections?.byId.keys() ?? []) tags.add(tag);
      for (const tag of tags) {
        if (!field.byId.has(tag)) continue;
        const diagram = mockDiagram(r, tag, frame, envelope);
        if (diagram.memberLoads || diagram.interior === "recorded") result[tag] = diagram;
      }
      return result;
    },
    memberDiagram: (id, tag, frame = 0, envelope = false) => mockDiagram(run(id), tag, frame, envelope),
    responsePairs: (id, tag) => mockPairs(run(id), tag),
    pairHistory: (id, tag, pair, from = 0, count = 1) => mockPairHistory(run(id), tag, pair, from, count),
    nodeExtremes(id, tag) {
      const r = run(id),
        { ux, uy, uz } = history(r, tag);
      if (!ux.length) throw missing("node envelope");
      const min = [Infinity, Infinity, Infinity],
        max = [-Infinity, -Infinity, -Infinity];
      const minFrame = [0, 0, 0],
        maxFrame = [0, 0, 0];
      let peakMagnitude = -1,
        peakMagnitudeFrame = r.firstFrame;
      ux.forEach((_, i) => {
        const xyz = [ux[i], uy[i], uz[i]].map(Math.fround),
          frame = r.firstFrame + i;
        xyz.forEach((v, j) => {
          if (v < min[j]) {
            min[j] = v;
            minFrame[j] = frame;
          }
          if (v > max[j]) {
            max[j] = v;
            maxFrame[j] = frame;
          }
        });
        const magnitude = Math.hypot(...xyz);
        if (magnitude > peakMagnitude) {
          peakMagnitude = magnitude;
          peakMagnitudeFrame = frame;
        }
      });
      const absFrame = minFrame.map((at, i) =>
        -min[i] > max[i] ? at : -min[i] < max[i] ? maxFrame[i] : Math.min(at, maxFrame[i]),
      );
      const abs = min.map((value, i) => Math.max(-value, max[i]));
      return {
        node: tag,
        firstFrame: r.firstFrame,
        min,
        max,
        minFrame,
        maxFrame,
        peakMagnitude,
        peakMagnitudeFrame,
        peakAbs: abs,
        peakAbsFrame: absFrame,
      };
    },
    sectionCut(id, request) {
      const r = run(id),
        cut = mockCutTerms(r, request);
      const coverage = mockResultantCoverage(r, cut.field);
      const from = request.from ?? 0,
        next = Math.min(from + Math.min(request.count ?? 10000, 10000), coverage.frames);
      const rows = [];
      for (let i = from; i < next; i++)
        rows.push(mockResultant(r, r.firstFrame + i * coverage.interval, cut));
      return {
        about: cut.about,
        reference: cut.reference,
        terms: cut.picks.length,
        rows,
        next,
        coverage,
        dependencies: ["elementForce"],
      };
    },
    storeyProfile(
      id,
      frame,
      group,
      reference: Reference = { mode: "origin", point: zero },
      allSteps = false,
    ) {
      const r = run(id),
        info = engineeringModel(r.model),
        field = mockLayouts(r.model, r.capture).list.get("elementForce");
      const relative = frame - r.firstFrame,
        ordinal = relative / (field?.option.interval ?? 1);
      if (relative < 0 || frame >= r.times.length) throw missing("storey frame");
      const coverage = allSteps ? mockResultantCoverage(r, field) : mockCoverage(r, field);
      const sampled =
        field &&
        ((allSteps && coverage.interval === 1 && relative < coverage.frames) ||
          (Number.isInteger(ordinal) && ordinal < mockCount(r, field)));
      r.storeyTerms ??= new WeakMap();
      if (!r.storeyTerms.has(info)) r.storeyTerms.set(info, new Map());
      const cache = r.storeyTerms.get(info),
        key = JSON.stringify([group, reference, !!sampled]);
      if (reference.mode === "centroid")
        reference = {
          mode: "centroid",
          point: mockCentroid([...r.model.geometry.nodeIds].map((tag) => info.coord(tag))),
        };
      if (!cache.has(key))
        cache.set(
          key,
          info.metadata.levels.map((level) => {
            if (!sampled) return { level };
            try {
              return {
                level,
                cut: mockCutTerms(r, {
                  coordinate: level.z,
                  group,
                  reference: { mode: "point", point: reference.point },
                }),
              };
            } catch (error) {
              return { level, error: error.message };
            }
          }),
        );
      const rows = cache.get(key).map(({ level, cut, error }): StoreyProfileRow => {
        const base = { level: level.id, z: level.z };
        if (error || !cut) return error ? { ...base, error } : base;
        const { force, moment } = mockResultant(r, frame, cut);
        return { ...base, force, moment, terms: cut.picks.length };
      });
      const sample = mockSample(r, frame);
      let previous;
      for (const row of rows) {
        const tags = info.floors.get(row.z) ?? [];
        const displacement = [0, 0, 0],
          xyz = [0, 0, 0];
        for (const tag of tags) {
          sample.displacement(r.model.indices.get(tag), xyz, 0);
          xyz.forEach((value, i) => {
            displacement[i] += value / tags.length;
          });
        }
        row.displacement = tags.length ? displacement : null;
        const height = row.z - (previous?.z ?? row.z);
        row.meanDrift = row.drift =
          height > 0 && previous.displacement && row.displacement
            ? displacement.map((value, i) =>
                i === info.axis ? 0 : (value - previous.displacement[i]) / height,
              )
            : null;
        row.localDrift = row.localDriftNodes = null;
        const pairs = info.driftPairs.get(row.z);
        if (height > 0 && pairs?.length) {
          const local = [0, 0, 0],
            nodes = [null, null, null],
            a = [0, 0, 0],
            b = [0, 0, 0];
          for (const entry of pairs) {
            sample.displacement(r.model.indices.get(entry.nodes[0]), a, 0);
            sample.displacement(r.model.indices.get(entry.nodes[1]), b, 0);
            for (let i = 0; i < 3; i++) {
              if (i === info.axis) continue;
              const value = (b[i] - a[i]) / height;
              if (!nodes[i] || Math.abs(value) > Math.abs(local[i])) {
                local[i] = value;
                nodes[i] = entry.nodes;
              }
            }
          }
          row.localDrift = local;
          row.localDriftNodes = nodes;
        }
        row.shear = row.force;
        row.overturningMoment = row.moment;
        previous = row;
      }
      return {
        frame,
        about: reference.point,
        reference,
        verticalAxis: info.axis,
        rows,
        coverage,
        displacementCoverage: { frames: coverage.total, total: coverage.total, interval: 1 },
        availability: mockStoreyAvailability(r, field),
      };
    },
    storeyEnvelope(id, group, reference) {
      const r = run(id),
        field = mockLayouts(r.model, r.capture).list.get("elementForce");
      const total = r.times.length - r.firstFrame,
        key = JSON.stringify([r.firstFrame, total, group, reference]);
      r.storeyEnvelopes ??= new Map();
      if (!r.storeyEnvelopes.has(key))
        r.storeyEnvelopes.set(key, {
          ready: false,
          done: 0,
          total,
          rows: [],
          availability: mockStoreyAvailability(r, field),
        });
      const state = r.storeyEnvelopes.get(key);
      if (state.ready) return state;
      const stop = Math.min(total, state.done + Math.max(1, Math.ceil(total / 4)));
      for (; state.done < stop; state.done++) {
        const frame = r.firstFrame + state.done;
        const profile = impl.storeyProfile(id, frame, group, reference, true);
        state.coverage = profile.coverage;
        state.displacementCoverage = profile.displacementCoverage;
        state.reference = profile.reference;
        state.about = profile.about;
        state.verticalAxis = profile.verticalAxis;
        for (const [i, row] of profile.rows.entries()) {
          const item = (state.rows[i] ??= {
            level: row.level,
            z: row.z,
            error: row.error,
            min: {},
            max: {},
            minFrames: {},
            maxFrames: {},
            localDriftMinNodes: [null, null, null],
            localDriftMaxNodes: [null, null, null],
          });
          for (const name of [
            "shear",
            "overturningMoment",
            "displacement",
            "drift",
            "meanDrift",
            "localDrift",
          ]) {
            const vector = row[name];
            if (!vector) continue;
            for (const [kind, comparison] of [
              ["min", Math.min],
              ["max", Math.max],
            ] as const) {
              const values = (item[kind][name] ??= vector.slice());
              const frames = (item[kind + "Frames"][name] ??= [frame, frame, frame]);
              vector.forEach((value, j) => {
                if (value !== values[j] && value === comparison(values[j], value)) {
                  values[j] = value;
                  frames[j] = frame;
                }
                if (name === "localDrift" && frames[j] === frame)
                  item[kind === "min" ? "localDriftMinNodes" : "localDriftMaxNodes"][j] =
                    row.localDriftNodes[j];
              });
            }
          }
        }
      }
      state.ready = state.done === total;
      return { ...state, rows: state.ready ? state.rows : [] };
    },
    meta: () => ({
      savedRunsDirectory: "/mock/saved-runs",
      retention: { budgetBytes, sessionOnly: false, savedRunsDirectory: "/mock/saved-runs" },
      engine: { name: "mock", version: "1.0.0" },
      roots: ["examples", "tests"],
      engines: {
        ".tcl": { name: "mock", version: "1.0.0", binary: null, available: true },
        ".py": { name: "mock-python", version: "1.0.0", binary: "/mock/bin/python", available: true },
      },
      pythonInterpreter: "/mock/bin/python",
      threads: { default: 4, max: 32 },
    }),
    listScripts: () => [...scripts.values()].map(descriptor),
    openScript(path) {
      if (!path.trim() || !/\.(?:tcl|py)$/i.test(path)) {
        diagnosticLog.record("open", path, "failed", { message: `No such script: ${path}` });
        throw missing(`script: ${path}`);
      }
      diagnosticLog.record("open", path, "success");
      if (!scripts.has(path))
        scripts.set(path, {
          path,
          group: path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : ".",
          model: "frame",
        });
      return descriptor(script(path));
    },
    readSource(path) {
      const s = script(path);
      return (
        sources.get(path) ?? { path, mtime: 1_800_000_000, text: sourceFor(s, scriptModel(s)?.geometry) }
      );
    },
    saveSource(path, text) {
      script(path);
      const previousMtime = sources.get(path)?.mtime ?? 1_800_000_000;
      const mtime = Math.max(Date.now() / 1000, previousMtime + 0.001);
      sources.set(path, { path, text, mtime });
      return { path, mtime };
    },
    inspect(path) {
      const m = scriptModel(script(path));
      if (!m) {
        const error = new Error('can\'t read "Fy": no such variable');
        const trace = `${error.message}\n    while executing "uniaxialMaterial Steel02 1 $Fy $E 0.01"\n    (file "${path}" line 5)`;
        diagnosticLog.record("inspection", path, "failed", {
          message: error.message,
          file: path,
          line: 5,
          diagnostics: [{ level: "error", message: error.message, file: path, line: 5, trace }],
        });
        throw Object.assign(error, { status: 400, file: path, line: 5, trace, log: trace });
      }
      diagnosticLog.record("inspection", path, "success", {
        model: {
          ndm: m.geometry.ndm,
          nodes: m.geometry.nodeIds.length,
          elements: m.geometry.elements.length,
        },
      });
      performance.mark("gui:geometry-parsed");
      return publicModel(m);
    },
    nodeDetail(id, tag) {
      const m = model(id);
      const i = get(m.indices, Number(tag), "node");
      const fixed = m.fixed.get(tag) ?? [];
      const ndf = m.summary.ndf;
      const mass = Array.from({ length: ndf }, (_, k) =>
        m.massTags.has(tag) ? ([2.5, 2.5, 1.25][k] ?? 0) : 0,
      );
      const values = Array.from({ length: ndf }, (_, k) =>
        k === m.geometry.ndm - 1 ? -10 : m.geometry.ndm === 2 && k === 2 ? 8 : 0,
      );
      return {
        tag,
        ndf,
        coords: m.geometry.coords.slice(3 * i, 3 * i + 3),
        fixed,
        mass,
        loads: fixed.length ? [] : [{ pattern: 1, values }],
      };
    },
    elementDetail(id, tag) {
      const m = model(id);
      const element = m.geometry.elements[Number(tag) - 1];
      if (!element) throw missing(`element: ${tag}`);
      const [a, b] = element.nodes.map((node) => 3 * m.indices.get(node));
      const c = m.geometry.coords;
      return {
        ...element,
        ...(element.nodes.length === 2
          ? { length: Math.hypot(c[a] - c[b], c[a + 1] - c[b + 1], c[a + 2] - c[b + 2]) }
          : {}),
        props: {
          section: element.section,
          material: element.material,
          transformation: "2",
        },
      };
    },
    properties(id) {
      const m = model(id);
      const entry = m.scriptPath && script(m.scriptPath);
      function located(rows, group: keyof typeof mockDefinitions) {
        if (!entry) return rows;
        const file =
          group === "materials" && entry.includes?.includes(tclIncludes[0]) ? script(tclIncludes[0]) : entry;
        const lines = (sources.get(file.path)?.text ?? sourceFor(file, m.geometry)).split("\n");
        return rows.map((row, i) => {
          const line = lines.indexOf(mockDefinitions[group][i]) + 1;
          return line ? { ...row, source: { path: file.path, line } } : row;
        });
      }
      return {
        materials: located(MATERIALS, "materials"),
        sections: located(SECTIONS, "sections"),
        transforms: located(TRANSFORMS, "transforms"),
      };
    },
    section(id, tag) {
      model(id);
      const section = SECTIONS.find((s) => s.tag === String(tag));
      if (!section) throw missing(`section: ${tag}`);
      const fibers = (patches[section.tag] ?? []).flatMap(([a, b, c, d, ny, nz]) =>
        Array.from({ length: ny * nz }, (_, i) => ({
          y: a + ((Math.floor(i / nz) + 0.5) * (c - a)) / ny,
          z: b + (((i % nz) + 0.5) * (d - b)) / nz,
          area: ((c - a) * (d - b)) / (ny * nz),
          material:
            section.tag === "1" || ((i % nz === 0 || i % nz === nz - 1) && (i < nz || i >= (ny - 1) * nz))
              ? "1"
              : "2",
        })),
      );
      return { ...section, ...profiles[section.tag], fibers };
    },
    checks(id) {
      return model(id).kind === "problems"
        ? [
            {
              level: "error",
              code: "free-node",
              message: "Node 99999 has no connected elements",
              nodes: [99999],
            },
            { level: "error", code: "no-support", message: "The model has no supports" },
            { level: "warn", code: "zero-mass", message: "Transient analysis has no nodal mass" },
          ]
        : [{ level: "info", code: "ok", message: "No issues detected by the mock checks" }];
    },
    modes(path, count) {
      const m = scriptModel(script(path));
      if (!m) throw missing("model");
      const modes = Array.from({ length: Math.max(0, Math.min(50, count)) }, (_, i) => {
        const frequency = (i + 1) * 0.38;
        return {
          index: i + 1,
          eigenvalue: (2 * Math.PI * frequency) ** 2,
          frequency,
          period: 1 / frequency,
          participationMassRatios: { MX: 45 / 2 ** i, MY: 40 / 2 ** i },
          cumulativeParticipationMassRatios: { MX: 90 * (1 - 2 ** (-i - 1)), MY: 80 * (1 - 2 ** (-i - 1)) },
          participationSuspect: false,
        };
      });
      m.modeCount = Math.max(m.modeCount ?? 0, modes.length);
      return { modelId: m.modelId, modes };
    },
    modeShape(id, index) {
      const m = model(id);
      if (!Number.isInteger(index) || index < 1 || index > (m.modeCount ?? 0))
        throw missing(`mode: ${index}`);
      const shape = new Float32Array(m.geometry.coords.length);
      const axis = m.kind === "portal" ? 1 : 2;
      for (let i = 0; i < m.geometry.nodeIds.length; i++) {
        if (m.fixed.has(m.geometry.nodeIds[i])) continue;
        const r = m.geometry.coords[3 * i + axis] / (m.summary.bbox[3 + axis] || 1);
        shape[3 * i + (m.kind === "shell" ? 2 : (index - 1) % (m.kind === "portal" ? 1 : 2))] = Math.sin(
          (index - 0.5) * Math.PI * (m.kind === "shell" ? m.geometry.coords[3 * i] / m.summary.bbox[3] : r),
        );
      }
      return shape;
    },
    startRun(path, threads, capture, steps, confirmEvict) {
      const s = script(path),
        runId = `mock-${++nextRun}`;
      const r: MockRun = {
        runId,
        path,
        script: s,
        threads,
        startedAt: Date.now(),
        status: "running",
        outcome: "running",
        calls: 0,
        failedCalls: 0,
        mtime: sources.get(path)?.mtime ?? 1_800_000_000,
        model: scriptModel(s),
        events: [],
        times: [],
        peaks: [],
        phases: [],
        rates: [],
        sparseFrames: [],
        firstFrame: 0,
      };
      validateMockSteps(steps);
      const plan = r.model
        ? mockPlan(r.model, capture ?? captures.get(path), threads, previous(path), steps)
        : null;
      if (plan?.fits === false)
        throw Object.assign(new Error("Capture plan exceeds free disk space"), {
          status: 400,
        });
      const storage = retention(plan?.totalBytes),
        candidate = storage.wouldEvict;
      if (storage.refusal) throw Object.assign(new Error(storage.refusal), { status: 400 });
      if (candidate && candidate.runId !== confirmEvict)
        throw Object.assign(new Error("Confirm eviction of the older run before starting a new run"), {
          status: 409,
          needsDecision: "would-evict",
          run: candidate,
          retention: storage,
          expectedBytes: plan?.totalBytes ?? 0,
        });
      if (candidate) {
        runs.delete(candidate.runId);
        lastEvicted = { run: candidate, at: Date.now(), byRunId: runId };
      }
      r.plan = plan;
      r.pinned = r.saved = false;
      r.sourceRevision = {
        path,
        text: sources.get(path)?.text ?? sourceFor(s, r.model?.geometry),
        mtime: r.mtime,
        sidecar: {},
      };
      r.bytes = plan?.totalBytes ?? 0;
      r.capture = plan?.capture ?? normalizeMockCapture(capture ?? captures.get(path) ?? { preset: "quick" });
      if (capture != null) captures.set(path, r.capture);
      runs.set(runId, r);
      start(r);
      return runId;
    },
    listRuns: () => [...runs.values()].reverse().map(runInfo),
    runHistory: (expected) => ({
      runs: [...runs.values()].reverse().map(runInfo),
      retention: retention(expected),
    }),
    runSource: (id) => run(id).sourceRevision,
    pinRun(id, pinned) {
      const r = run(id);
      r.pinned = pinned;
      r.saved = pinned && r.status !== "running";
      if (r.saved) savedRuns.set(id, r);
      else savedRuns.delete(id);
      return runInfo(r);
    },
    deleteRun(id) {
      if (run(id).status === "running") throw new Error("Cancel the run before deleting it");
      runs.delete(id);
      savedRuns.delete(id);
      return {};
    },
    events(id, since = 0) {
      const r = run(id);
      return { status: r.status, events: r.events.slice(since), next: r.events.length };
    },
    runGeometry(id) {
      const m = run(id).model;
      if (!m) throw missing("analysis geometry");
      return publicModel(m);
    },
    framesMeta(id, since = 0) {
      const r = run(id);
      const from = Math.max(since, r.firstFrame);
      return {
        firstFrame: r.firstFrame,
        count: r.times.length,
        next: r.times.length,
        times: r.times.slice(from),
        peaks: r.peaks.slice(from),
      };
    },
    relativePeaks(id, reference, from, count) {
      const r = run(id);
      const peaks = [0, 0, 0, 0];
      const base = motion(r.model, r.phases[reference]);
      const a = new Float32Array(3),
        b = new Float32Array(3);
      for (let f = from; f < from + count; f++) {
        const sample = motion(r.model, r.phases[f]);
        for (const i of r.model.sampleIndices) {
          base(i, a, 0);
          sample(i, b, 0);
          for (let k = 0; k < 3; k++) {
            b[k] -= a[k];
            peaks[k] = Math.max(peaks[k], Math.abs(b[k]));
          }
          peaks[3] = Math.max(peaks[3], Math.hypot(...b));
        }
      }
      return peaks;
    },
    framesData(id, from, count) {
      const r = run(id);
      from = Math.min(r.times.length, Math.max(from, r.firstFrame));
      count = Math.min(Math.max(0, count), r.times.length - from);
      const width = r.model?.geometry.coords.length ?? 0;
      const values = new Float32Array(width * count);
      for (let f = 0; f < count; f++) {
        const sample = motion(r.model, r.phases[from + f]);
        for (let i = 0; i < width / 3; i++) sample(i, values, f * width + 3 * i);
      }
      return Object.assign(values, { from, count, width });
    },
    nodeHistory(id, tag) {
      return history(run(id), tag);
    },
    envelope(id) {
      const r = run(id),
        m = r.model;
      const n = m?.geometry.nodeIds.length ?? 0;
      const values = new Float32Array(4 * n);
      const computed = new Map();
      const xyz = [0, 0, 0];
      const evaluate = r.phases.slice(r.firstFrame).map((t) => motion(m, t));
      for (let i = 0; i < n; i++) {
        const key = ["shell", "torsion"].includes(m.kind)
          ? i
          : m.geometry.coords[3 * i + (m.kind === "portal" ? 1 : 2)];
        if (!computed.has(key)) {
          const peak = [0, 0, 0, 0];
          for (const sample of evaluate) {
            sample(i, xyz, 0);
            for (let k = 0; k < 3; k++) peak[k] = Math.max(peak[k], Math.abs(xyz[k]));
            peak[3] = Math.max(peak[3], Math.hypot(...xyz));
          }
          computed.set(key, peak);
        }
        values.set(computed.get(key), 4 * i);
      }
      return Object.assign(values, { count: evaluate.length });
    },
    reactions(id) {
      const r = run(id);
      if (r.model.kind === "megatall") {
        const totals = r.times.map((_, frame) => mockSample(r, frame).tower[0][0]);
        return {
          nodes: [...r.model.fixed.keys()],
          times: r.times.slice(),
          fx: totals.map((force) => force[0]),
          fy: totals.map((force) => force[1]),
          fz: totals.map((force) => force[2]),
        };
      }
      const { times, ux, uy, uz } = history(r, r.model.geometry.nodeIds.at(-1));
      return {
        nodes: [...r.model.fixed.keys()],
        times,
        fx: ux.map((v) => (r.model.fixed.size ? -1800 * v : 0)),
        fy: uy.map((v) => (r.model.fixed.size ? -1800 * v : 0)),
        fz: uz.map((v) => (r.model.fixed.size ? -1800 * v : 0)),
      };
    },
    listOutputs(id) {
      const r = run(id);
      if (!r.times.length) return [];
      const available = r.script.native
        ? { ...OUT, "section_force.out": 6, "section_defo.out": 6 }
        : r.script.sparse
          ? { ...OUT, "roof_sparse.out": 4 }
          : OUT;
      return Object.entries(available).map(([name, cols]) => {
        const rows =
          name === "roof_sparse.out"
            ? r.sparseFrames.length
            : name === "large_recorder.out"
              ? r.times.length * 150
              : r.times.length;
        return { name, cols, rows, bytes: rows * cols * 14 };
      });
    },
    readOutput(id, name, { cols, maxRows = 5000 }: OutputOptions = {}) {
      const r = run(id),
        sparse = name === "roof_sparse.out" && r.script.sparse;
      const native = r.script.native && ["section_force.out", "section_defo.out"].includes(name);
      const width = native ? 6 : sparse ? 4 : OUT[name];
      if (!width) throw missing(`output: ${name}`);
      cols ??= Array.from({ length: width }, (_, i) => i);
      if (cols.some((i) => !Number.isInteger(i) || i < 0 || i >= width))
        throw new Error("Output column is out of range");
      const large = name === "large_recorder.out";
      const totalRows = sparse ? r.sparseFrames.length : large ? r.times.length * 150 : r.times.length;
      const stride = Math.max(1, Math.ceil(totalRows / Math.max(1, maxRows)));
      const rows = [],
        xyz = [0, 0, 0];
      for (let i = 0; i < totalRows; i += stride) {
        const index = sparse ? r.sparseFrames[i] : i;
        const t = large ? i * 0.0005 : r.times[index];
        const m = index < r.firstFrame ? scriptModel(r.script) : r.model;
        if (!large) motion(m, r.phases[index])(m.geometry.nodeIds.length - 1, xyz, 0);
        rows.push(
          cols.map((k) =>
            native
              ? xyz[0] * (k + 1)
              : k === 0
                ? t
                : large
                  ? Math.sin(t * (k + 1)) / k
                  : name === "roof_disp.out" || sparse
                    ? xyz[k - 1]
                    : -1800 * xyz[0],
          ),
        );
      }
      return {
        name,
        cols,
        rows,
        totalRows,
        stride,
        ...(native ? { frameStart: 0, frameStop: r.times.length } : {}),
      };
    },
    diagnostics: (query) => diagnosticLog.query(query),
    cancelRun(id) {
      const r = run(id);
      if (r.status === "running") r.cancel();
    },
  };

  const endpoints = Object.fromEntries(
    Object.entries(impl).map(([name, fn]) => [
      name,
      async (...args: unknown[]) => {
        if (latency) await delay(latency);
        if (unavailable.includes(name as keyof Api)) throw unsupported(name);
        return Reflect.apply(fn, undefined, args);
      },
    ]),
  ) as Omit<Api, "watchRun" | "projectUrl">;
  const watchRun: Api["watchRun"] = (id, watcher) => {
    let stopped = false,
      ev = 0,
      fr = 0,
      domain = -1,
      status;
    async function poll() {
      while (!stopped) {
        try {
          const events = await endpoints.events(id, ev);
          if (stopped) return;
          if (events.next !== ev || events.status !== status) watcher.onEvents(events.status, events.events);
          ev = events.next;
          status = events.status;
          const meta = await endpoints.framesMeta(id, fr);
          if (stopped) return;
          if (meta.next !== fr || meta.firstFrame !== domain) watcher.onMeta(meta);
          fr = meta.next;
          domain = meta.firstFrame;
          if (TERMINAL.includes(status)) break;
        } catch (error) {
          if (!stopped) watcher.onError(error);
          break;
        }
        await delay(Math.min(100, Math.max(10, durationMs / 10)));
      }
      if (!stopped) watcher.onEnd();
    }
    void poll();
    return () => {
      stopped = true;
    };
  };
  return { ...endpoints, watchRun };
}

// Small frames transfer a shared roof load through columns to the footings.
// The tower accumulates distributed floor loads through columns and walls.
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const minus = (a, b) => a.map((v, i) => v - b[i]);
const unit = (vector) => vector.map((v) => v / Math.hypot(...vector));
const contains = (ranges, tag) => ranges.some(([first, last]) => tag >= first && tag <= last);
const zero = [0, 0, 0];
const catalog = {
  nodeDisplacement: "Node displacement",
  nodeRotation: "Node rotation",
  nodeVelocity: "Node velocity",
  nodeAcceleration: "Node acceleration",
  supportReaction: "Support reactions",
  elementForce: "Global element nodal forces",
  memberForce: "Local member end forces",
  memberAxes: "Member axes",
  integrationPoints: "Integration point locations",
  sectionForce: "Section forces",
  sectionDeformation: "Section deformations",
  fiberStressStrain: "Fibre stress and strain",
  axialForce: "Truss axial force",
  axialDeformation: "Truss elongation",
  materialStressStrain: "Truss material stress and strain",
  springForce: "Spring basic force",
  springDeformation: "Spring deformation",
  shellStress: "Shell stress resultants",
  shellStrain: "Shell generalized strains",
  quadStress: "Quad stresses",
  quadStrain: "Quad strains",
};
function ranges(tags: Iterable<number>): TagRange[] {
  const result: TagRange[] = [];
  for (const tag of [...new Set(tags)].sort((a, b) => a - b)) {
    if (result.at(-1)?.[1] === tag - 1) result.at(-1)[1] = tag;
    else result.push([tag, tag]);
  }
  return result;
}

function engineeringModel(model) {
  if (model.engineering) return model.engineering;
  const { geometry: g, kind, indices } = model;
  g.profiles = profiles;
  const axis = g.ndm === 2 ? 1 : 2,
    planar = axis === 1;
  const coord = (tag) => g.coords.slice(indices.get(tag) * 3, indices.get(tag) * 3 + 3);
  const height = model.summary.bbox[3 + axis];
  const elements = new Map(),
    supports = new Map(),
    floors = new Map(),
    systems = new Map();
  for (const tag of g.nodeIds) {
    const p = coord(tag),
      z = p[axis];
    if (kind === "megatall" && (z === 0 || z % 5)) continue;
    if (!floors.has(z)) floors.set(z, []);
    floors.get(z).push(tag);
  }
  const columns = new Map();
  for (const item of g.elements) {
    const positions = item.nodes.map(coord),
      a = positions[0],
      b = positions[1];
    const delta = minus(b, a),
      length = Math.hypot(...delta);
    const beam = /beam/i.test(item.type),
      integrated = /^(?:force|disp)beam/i.test(item.type);
    const shell = /shell/i.test(item.type),
      truss = /truss/i.test(item.type),
      spring = /zerolength|link/i.test(item.type);
    const low = Math.min(...positions.map((p) => p[axis])),
      high = Math.max(...positions.map((p) => p[axis]));
    const column =
      beam &&
      delta[axis] > 0 &&
      (kind === "megatall"
        ? delta[axis] === 5 && Math.max(Math.abs(a[0]), Math.abs(a[1])) >= 18
        : length === delta[axis]);
    const x = length ? unit(delta) : [1, 0, 0];
    const z = planar ? [0, 0, 1] : unit(cross(x, Math.abs(x[2]) > 0.95 ? [0, 1, 0] : [0, 0, 1]));
    const axes = [x, cross(z, x), z];
    const entry = {
      ...item,
      positions,
      length,
      axes,
      beam,
      integrated,
      shell,
      truss,
      spring,
      low,
      high,
      column,
      roof: null,
      braceSign: truss && kind === "portal" ? (item.id % 2 ? 1 : -1) : 0,
    };
    elements.set(item.id, entry);
    item.section = beam ? (integrated ? "2" : "1") : shell ? "3" : null;
    item.material = truss || spring ? "1" : beam ? item.section : shell ? "3" : null;
    if (beam) {
      item.profile = item.section;
      item.vecxz = z;
    }
    if (shell) item.thickness = 0.25;
    if (column) columns.set(item.nodes[0], entry);
    const zTop = high;
    const label =
      kind === "megatall"
        ? shell
          ? item.id % 5 === 0
            ? "Internal core walls"
            : "Core walls"
          : column
            ? "Mega-columns"
            : truss
              ? "Braces"
              : delta[axis] !== 0
                ? "Outriggers"
                : zTop % 50 === 0
                  ? "Belt trusses"
                  : item.id % 4 === 0
                    ? "Perimeter beams"
                    : item.id % 4 === 1
                      ? "Radial beams"
                      : item.id % 4 === 2
                        ? "Ring beams"
                        : "Floor beams"
        : column
          ? "Columns"
          : beam
            ? "Beams"
            : truss
              ? "Braces"
              : spring
                ? "Springs"
                : shell
                  ? "Shells"
                  : "Solids";
    const system = systems.get(label) ?? [];
    system.push(entry);
    systems.set(label, system);
  }
  for (const tag of kind === "megatall" ? [] : model.fixed.keys()) {
    const path = [];
    let next = tag;
    while (columns.has(next)) {
      const entry = columns.get(next);
      path.push(entry);
      next = entry.nodes[1];
    }
    const roof = coord(next);
    if (!path.length || roof[axis] !== height) continue;
    for (const entry of path) entry.roof = roof;
    supports.set(tag, roof);
  }
  const towerSupports = new Map(),
    towerCuts = new Map();
  if (kind === "megatall") {
    const shellCount = [...elements.values()].filter((entry) => entry.shell && !entry.low).length;
    const columnCount = [...columns.values()].filter((entry) => !entry.low).length;
    for (const entry of elements.values()) {
      if (entry.high > entry.low) {
        if (!towerCuts.has(entry.low)) towerCuts.set(entry.low, []);
        towerCuts.get(entry.low).push(entry.id);
      }
      if (!entry.column && !entry.shell) continue;
      entry.towerShare = entry.shell ? 0.4 / (2 * shellCount) : 0.6 / columnCount;
      const endOffset = entry.shell
        ? [0, 0, entry.high - entry.low]
        : minus(entry.positions[1], entry.positions[0]);
      entry.towerKey = JSON.stringify([entry.low, entry.towerShare, endOffset]);
      if (entry.low !== 0) continue;
      entry.nodes.forEach((tag, end) => {
        if (!model.fixed.has(tag)) return;
        if (!towerSupports.has(tag)) towerSupports.set(tag, []);
        towerSupports.get(tag).push({ entry, end });
      });
    }
  }
  const groups = [];
  function addGroup(id, name, parent, kind, entries) {
    groups.push({
      id,
      name,
      parent,
      kind,
      elements: ranges(entries.map(({ id }) => id)),
      nodes: ranges(entries.flatMap(({ nodes }) => nodes)),
    });
  }
  for (const [label, entries] of systems) {
    const id = label.toLowerCase().replaceAll(" ", "-");
    addGroup(id, label, null, "system", entries);
    if (kind === "megatall")
      for (let i = 0; i < 6; i++) {
        const subset = entries.filter(
          (entry) => Math.min(5, Math.max(0, Math.ceil(entry.high / 100) - 1)) === i,
        );
        if (subset.length) addGroup(`${id}-zone-${i + 1}`, `Zone ${i + 1}`, id, "zone", subset);
      }
  }
  addGroup("region-1", null, null, "region", [...elements.values()].slice(0, 8));
  const levels = [...floors]
    .sort(([a], [b]) => a - b)
    .map(([z, tags], i) => ({
      id: `L${String(i + 1).padStart(3, "0")}`,
      name: z === 0 ? "Base" : `Level ${z / (kind === "megatall" ? 5 : 1)}`,
      z,
      nodes: ranges(tags),
    }));
  const metadata: ModelMetadata = {
    title:
      { megatall: "Mega-tall tower", portal: "2D portal", frame: "Small space frame" }[kind] ??
      `Mock ${kind}`,
    units: { length: "m", force: "kN", mass: "t", time: "s" },
    groups,
    levels,
    verticalAxis: axis,
    levelSource: ["megatall", "portal", "frame"].includes(kind) ? "sidecar" : "derived",
    patterns: [
      { id: 1, type: "Plain", timeSeries: 1 },
      { id: 2, type: "UniformExcitation", timeSeries: 2 },
    ],
    timeSeries: [
      { id: 1, type: "Linear" },
      { id: 2, type: "Path" },
    ],
  };
  if (kind === "portal")
    metadata.inputMotion = {
      times: Array.from({ length: 601 }, (_, i) => i / 50),
      acceleration: Array.from({ length: 601 }, (_, i) => 1.2 * Math.sin(i / 12)),
      axis: 0,
      units: "m/s²",
    };
  const loadedMembers = [];
  if (kind === "frame" || kind === "portal" || (model.towerMemberLoads && kind === "megatall")) {
    const beams = [...elements.values()].filter(
      (entry) => entry.beam && !entry.roof && entry.high === entry.low,
    );
    if (beams[0]) {
      beams[0].memberLoad = { magnitude: -4, simplySupported: true };
      loadedMembers.push(beams[0].id);
    }
    if (beams[1]) {
      beams[1].memberLoad = { magnitude: -4, tip: 7 };
      loadedMembers.push(beams[1].id);
    }
  }
  const driftPairs = new Map();
  const lowerLevels = new Map(levels.slice(1).map((level, i) => [level.z, levels[i].z]));
  for (const entry of elements.values()) {
    if (!entry.column || lowerLevels.get(entry.high) !== entry.low) continue;
    if (!driftPairs.has(entry.high)) driftPairs.set(entry.high, []);
    driftPairs.get(entry.high).push(entry);
  }
  return (model.engineering = {
    elements,
    coord,
    supports,
    axis,
    planar,
    metadata,
    floors,
    towerSupports,
    towerCuts,
    loadedMembers,
    driftPairs,
    layouts: new WeakMap(),
  });
}

function normalizeMockCapture(capture) {
  const { preset = "standard", quantities = {} } = capture;
  if (!["quick", "standard", "full", "none"].includes(preset)) throw new Error("Unknown capture preset");
  return { preset, quantities };
}

function mockLayouts(model, capture) {
  const info = engineeringModel(model);
  if (info.layouts.has(capture)) return info.layouts.get(capture);
  const { elements, planar, metadata } = info;
  const list = new Map(),
    options = new Map();
  const quick = ["nodeDisplacement", "supportReaction"];
  const standard = [...quick, "nodeRotation", "elementForce", "memberForce", "memberAxes"];
  for (const id of Object.keys(catalog)) {
    const raw = capture.quantities[id];
    const history =
      capture.preset === "full" ||
      (capture.preset === "standard" ? standard : capture.preset === "quick" ? quick : []).includes(id);
    const envelope =
      ["full", "standard"].includes(capture.preset) && !["integrationPoints", "memberAxes"].includes(id);
    if (raw === false || (!raw && !history && !envelope && id !== "integrationPoints")) continue;
    const option = { history, envelope, interval: 1, groups: [], elements: [], ...raw };
    if (!Number.isInteger(option.interval) || option.interval < 1)
      throw new Error("Capture interval must be a positive integer");
    if (raw && !history && !envelope && raw.history == null) option.history = true;
    for (const group of option.groups)
      if (!metadata.groups.some(({ id }) => id === group))
        throw new Error("Capture refers to an unknown group");
    if (option.history || option.envelope) options.set(id, option);
  }
  if (
    capture.quantities.integrationPoints === undefined &&
    options.get("sectionForce")?.history &&
    !options.has("integrationPoints")
  )
    options.set("integrationPoints", {
      ...options.get("sectionForce"),
      history: true,
      envelope: false,
      interval: 1,
    });
  const scopes = new Map(
    [...options].map(([id, option]) => {
      const intervals = [
        ...option.elements,
        ...option.groups.flatMap((group) => metadata.groups.find(({ id }) => id === group).elements),
      ].sort(([a], [b]) => a - b);
      const merged = [];
      for (const [lo, hi] of intervals) {
        const last = merged.at(-1);
        if (last && lo <= last[1] + 1) last[1] = Math.max(last[1], hi);
        else merged.push([lo, hi]);
      }
      return [id, merged];
    }),
  );
  function inScope(intervals, tag) {
    let lo = 0,
      hi = intervals.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (intervals[mid][1] < tag) lo = mid + 1;
      else hi = mid;
    }
    return lo < intervals.length && intervals[lo][0] <= tag;
  }
  function add(
    quantity: string,
    tag: number,
    components: string[],
    extra: Pick<Entity, "nodes" | "fibers"> = {},
    point?: number,
    scoped = true,
  ) {
    const option = options.get(quantity),
      scope = scopes.get(quantity);
    if (!option || (scoped && scope.length && !inScope(scope, tag))) return;
    const id = point == null ? quantity : `${quantity}.${point}`;
    if (!list.has(id)) list.set(id, { id, quantity, option, width: 0, entities: [], byId: new Map() });
    const layout = list.get(id),
      width = components.length * (extra.fibers?.length ?? 1);
    const entity: Entity = { id: tag, offset: layout.width, width, components, ...extra };
    if (point != null) entity.point = point;
    layout.width += width;
    layout.entities.push(entity);
    layout.byId.set(tag, entity);
  }
  const translation = ["ux", "uy", "uz"];
  const global = planar ? ["Fx", "Fy", "Mz"] : ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
  const local = planar ? ["N", "Vy", "Mz"] : ["N", "Vy", "Vz", "T", "My", "Mz"];
  for (const tag of model.geometry.nodeIds) {
    add("nodeDisplacement", tag, translation, {}, null, false);
    if (model.summary.ndf > model.geometry.ndm)
      add("nodeRotation", tag, planar ? ["rz"] : ["rx", "ry", "rz"], {}, null, false);
    if (model.kind === "portal") {
      add("nodeVelocity", tag, ["vx", "vy"], {}, null, false);
      add("nodeAcceleration", tag, ["ax", "ay"], {}, null, false);
    }
    if (model.fixed.has(tag))
      add("supportReaction", tag, global.slice(0, model.summary.ndf), {}, null, false);
  }
  // Sample four rows and columns from the same grid used by the section preview.
  const [a, b, c, d, ny, nz] = patches["2"][0];
  const fibers = [0, 3, 5, ny - 1].flatMap((i) =>
    [0, 2, 5, nz - 1].map((j) => [a + ((i + 0.5) * (c - a)) / ny, b + ((j + 0.5) * (d - b)) / nz]),
  );
  const fiberComponents = ["stress", "strain"];
  const memberComponents = ["i", "j"].flatMap((end) => local.map((name) => `${end}:${name}`));
  const globalComponents = new Map();
  const atPoints = (names) => [1, 2, 3, 4].flatMap((point) => names.map((name) => `${point}:${name}`));
  const shellStress = atPoints(["N11", "N22", "N12", "M11", "M22", "M12", "Q1", "Q2"]);
  const shellStrain = atPoints(["e11", "e22", "g12", "k11", "k22", "k12", "g13", "g23"]);
  for (const entry of elements.values()) {
    const { id, nodes, beam, integrated, spring, truss, shell } = entry;
    const names = truss || /brick/i.test(entry.type) ? global.slice(0, planar ? 2 : 3) : global;
    if (beam || spring || truss || shell || /brick/i.test(entry.type)) {
      const key = `${nodes.length}:${names.length}`;
      if (!globalComponents.has(key))
        globalComponents.set(
          key,
          nodes.flatMap((_, i) => names.map((name) => `${i}:${name}`)),
        );
      add("elementForce", id, globalComponents.get(key), { nodes });
    }
    if (beam) {
      add("memberForce", id, memberComponents);
      for (let point = 1; point <= 3; point++) add("memberAxes", id, ["x", "y", "z"], {}, point);
    }
    if (integrated) {
      add("integrationPoints", id, ["1", "2", "3"]);
      for (let point = 1; point <= 3; point++) {
        add("sectionForce", id, planar ? ["P", "Mz"] : ["P", "Mz", "My", "T"], {}, point);
        add(
          "sectionDeformation",
          id,
          planar ? ["axialStrain", "curvatureZ"] : ["axialStrain", "curvatureZ", "curvatureY", "twist"],
          {},
          point,
        );
        add("fiberStressStrain", id, fiberComponents, { fibers }, point);
      }
    }
    if (truss) {
      add("axialForce", id, ["N"]);
      if (planar) add("axialDeformation", id, ["elongation"]);
      add("materialStressStrain", id, ["stress", "strain"]);
    }
    if (spring) {
      add("springForce", id, ["1"]);
      add("springDeformation", id, ["1"]);
    }
    if (entry.type === "ShellMITC4") {
      add("shellStress", id, shellStress);
      add("shellStrain", id, shellStrain);
    }
  }
  const result = { list, options };
  info.layouts.set(capture, result);
  return result;
}

// Layout construction is lazy and independent of the number of recorded frames.
const ALL_MOCK_CAPTURE = { preset: "full", quantities: {} };
function mockField(r, id) {
  const field = mockLayouts(r.model, r.capture).list.get(id);
  if (!field) throw missing(`capture field ${id}`);
  return field;
}
function mockCount(r, field) {
  const samples = r.times.length - r.firstFrame;
  const stop =
    r.guardFrame != null && field.id === "fiberStressStrain.1" ? r.guardFrame - r.firstFrame : samples;
  return field.option.history ? Math.ceil(Math.max(0, Math.min(stop, samples)) / field.option.interval) : 0;
}
function mockCoverage(r, field, envelope = false) {
  const total = r.times.length - r.firstFrame;
  return envelope
    ? { frames: field?.option.envelope ? total : 0, total, interval: 1 }
    : { frames: field ? mockCount(r, field) : 0, total, interval: field?.option.interval ?? 1 };
}
function mockResultantCoverage(r, field) {
  const coverage = mockCoverage(r, field);
  if (
    coverage.interval > 1 &&
    field.entities.length <= 8192 &&
    (field.width * 4 + 12) * coverage.total <= 16 * 2 ** 20
  )
    return { frames: coverage.total, total: coverage.total, interval: 1 };
  return coverage;
}
function mockNativeRecorders(r: MockRun): RecorderRegistration[] {
  if (!r.script.native) return [];
  return [
    { name: "section_force.out", quantity: "sectionForce", response: "section 1 force" },
    { name: "section_defo.out", quantity: "sectionDeformation", response: "section 1 deformation" },
  ].map((item) => ({ ...item, point: 1, elements: [1], columnRanges: { 1: [0, 6] }, timeColumn: null }));
}
function mockStoreyAvailability(r, field): Record<string, FieldAvailability> {
  const fix = { quantities: ["elementForce"], scope: {} };
  const capture: FieldAvailability = !field
    ? { status: "not-captured", reason: "Global element nodal forces were not recorded in this run.", fix }
    : !mockCount(r, field)
      ? { status: "frame-missing", reason: "Global element nodal forces have no retained samples.", fix }
      : { status: "captured", reason: "Global element nodal forces are captured in this run.", fix: null };
  return { shear: capture, overturningMoment: capture };
}
function mockFrame(r, field, ordinal) {
  return r.firstFrame + ordinal * field.option.interval;
}
// Each half-storey contributes gravity and a lateral load proportional to its
// sway. Accumulate the loads and their moments about each floor from the top.
function towerSums(model, sine, second) {
  const pitch = 2.5,
    bands = model.summary.bbox[5] / pitch;
  const forces = [0, 0, 0],
    moments = [0, 0, 0],
    sway = [0, 0, 0];
  const sums = new Array(bands);
  for (let band = bands - 1; band >= 0; band--) {
    spaceFrameMotion((band + 1) / bands, sine, second, sway, 0);
    forces[0] -= 900 * sway[0];
    forces[1] -= 900 * sway[1];
    forces[2] += 1800 * (1 - 15 * sway[2]);
    moments[0] -= pitch * forces[1];
    moments[1] += pitch * forces[0];
    sums[band] = [[...forces], [...moments]];
  }
  return sums;
}

function towerEnd(sample, entry, end) {
  const upper = entry.positions[end][2] === entry.high;
  const [force, moment] = sample.tower[entry.low / 2.5];
  const offset = !upper
    ? zero
    : entry.shell
      ? [0, 0, entry.high - entry.low]
      : minus(entry.positions[1], entry.positions[0]);
  const shift = cross(offset, force),
    scale = entry.towerShare * (upper ? -1 : 1);
  return [force.map((v) => scale * v), moment.map((v, i) => scale * (v - shift[i]))];
}

function towerReaction(sample, tag) {
  const values = [0, 0, 0, 0, 0, 0];
  for (const { entry, end } of sample.info.towerSupports.get(tag) ?? []) {
    const [force, moment] = towerEnd(sample, entry, end);
    force.forEach((v, i) => {
      values[i] += v;
      values[i + 3] += moment[i];
    });
  }
  return values;
}

function mockSample(r, frame) {
  const m = r.model,
    info = engineeringModel(m),
    phase = r.phases[frame],
    displacement = motion(m, phase);
  const roof = [0, 0, 0],
    last = m.geometry.nodeIds.length - 1;
  displacement(last, roof, 0);
  const base = roof.map((v) => (m.fixed.size ? -1800 * v : 0));
  const p = 2 * Math.PI * phase,
    sine = Math.sin(p),
    cosine = Math.cos(p);
  let tower;
  return {
    m,
    info,
    p,
    sine,
    cosine,
    get tower() {
      return (tower ??= towerSums(m, sine, Math.sin(2 * p + 0.6)));
    },
    rate: 2 * Math.PI * r.rates[frame],
    displacement,
    base,
    load: base.map((v) => v / (info.supports.size || m.fixed.size || 1)),
  };
}
function globalEnd(sample, entry, end) {
  if (entry.towerShare) return towerEnd(sample, entry, end);
  if (entry.memberLoad) {
    const { magnitude, simplySupported, tip = 0 } = entry.memberLoad;
    const factor = 0.75 + 0.25 * sample.sine;
    const load = magnitude * entry.length * factor,
      point = tip * factor;
    const force = simplySupported ? -load / 2 : end ? point : -load - point;
    const moment = simplySupported || end ? 0 : -(load / 2 + point) * entry.length;
    return [entry.axes[1].map((value) => force * value), entry.axes[2].map((value) => moment * value)];
  }
  const sign = end ? -1 : 1;
  const { sine, cosine } = sample;
  const axial = entry.braceSign * (8 * sine + 1.5 * cosine);
  const spring = entry.spring ? 24 * sine + 6 * cosine : 0;
  const force = entry.roof
    ? sample.load.map((v) => sign * v)
    : axial || spring
      ? entry.axes[0].map((value) => -sign * value * (axial + spring))
      : zero;
  return [force, entry.roof ? cross(minus(entry.roof, entry.positions[end]), force) : zero];
}
function localEnd(sample, entry, end) {
  const [force, moment] = globalEnd(sample, entry, end);
  return sample.info.planar
    ? [dot(entry.axes[0], force), dot(entry.axes[1], force), moment[2]]
    : [...entry.axes.map((axis) => dot(axis, force)), ...entry.axes.map((axis) => dot(axis, moment))];
}
function mockMemberSection(sample, entry, station, rightSide = true) {
  const a = localEnd(sample, entry, 0),
    b = localEnd(sample, entry, 1);
  const t = station / entry.length,
    memberLoad = entry.memberLoad;
  if (!memberLoad || !t || t === 1) return a.map((value, i) => (t - 1) * value + t * b[i]);
  const { magnitude } = memberLoad;
  const load = magnitude * (0.75 + 0.25 * sample.sine);
  const point = a.map((value) => -value);
  point[1] -= load * station;
  point[point.length - 1] += a[1] * station + (load * station * station) / 2;
  return point;
}
function mockValues(sample, field, entity, out, offset) {
  const { m, info, displacement, p, sine, cosine, rate, load } = sample;
  const tag = entity.id,
    point = entity.point,
    quantity = field.quantity;
  const entry = info.elements.get(tag);
  switch (quantity) {
    case "nodeDisplacement":
      displacement(m.indices.get(tag), out, offset);
      return;
    case "nodeRotation":
      out[offset + entity.width - 1] = m.fixed.has(tag) ? 0 : 0.002 * sine;
      return;
    case "nodeVelocity":
    case "nodeAcceleration": {
      const reach = m.geometry.coords[m.indices.get(tag) * 3 + 1] / m.summary.bbox[4];
      out[offset] =
        quantity === "nodeVelocity"
          ? rate * (0.06 * reach * cosine + 0.02 * Math.sin(Math.PI * reach) * Math.cos(2 * p + 0.6))
          : -(rate ** 2) * (0.06 * reach * sine + 0.04 * Math.sin(Math.PI * reach) * Math.sin(2 * p + 0.6));
      return;
    }
    case "supportReaction": {
      if (m.kind === "megatall") {
        out.set(towerReaction(sample, tag), offset);
        return;
      }
      if (info.supports.size && !info.supports.has(tag)) return;
      const top = info.supports.get(tag),
        moment = top ? cross(minus(top, info.coord(tag)), load) : zero;
      const values = info.planar ? [load[0], load[1], moment[2]] : [...load, ...moment];
      out.set(values.slice(0, entity.width), offset);
      return;
    }
    case "elementForce": {
      if (!entry.towerShare && !entry.roof && !entry.braceSign && !entry.spring && !entry.memberLoad) return;
      for (let end = 0; end < entry.nodes.length; end++) {
        const [force, moment] = globalEnd(sample, entry, end);
        const values = info.planar ? [force[0], force[1], moment[2]] : [...force, ...moment];
        const width = entity.width / entry.nodes.length;
        out.set(values.slice(0, width), offset + end * width);
      }
      return;
    }
    case "memberForce":
      if (entry.roof || entry.towerShare || entry.memberLoad)
        for (let end = 0; end < 2; end++)
          out.set(localEnd(sample, entry, end), offset + (end * entity.width) / 2);
      return;
    case "memberAxes":
      out.set(entry.axes[point - 1], offset);
      return;
    case "integrationPoints":
      out.set([0, entry.length / 2, entry.length], offset);
      return;
    case "sectionForce":
    case "sectionDeformation": {
      const section = mockMemberSection(sample, entry, ((point - 1) * entry.length) / 2);
      const names = info.planar ? [0, 2] : [0, 5, 4, 3];
      names.forEach((j, i) => {
        const force = section[j];
        out[offset + i] = quantity === "sectionForce" ? force : force * 0.00002 + (i ? 0.0003 * cosine : 0);
      });
      return;
    }
    case "fiberStressStrain":
      entity.fibers.forEach(([y, z], i) => {
        const strain = (y || 0.07) * 0.012 * sine + z * 0.004 * Math.sin(2 * p);
        out[offset + 2 * i] = 20000 * strain + 1.5 * cosine;
        out[offset + 2 * i + 1] = strain;
      });
      return;
    case "axialForce":
      out[offset] = entry.braceSign * (8 * sine + 1.5 * cosine);
      return;
    case "axialDeformation":
      out[offset] = entry.braceSign * 0.008 * sine;
      return;
    case "materialStressStrain":
      out[offset] = (entry.braceSign * (8 * sine + 1.5 * cosine)) / 0.03;
      out[offset + 1] = (entry.braceSign * 0.008 * sine) / entry.length;
      return;
    case "springForce":
      out[offset] = 24 * sine + 6 * cosine;
      return;
    case "springDeformation":
      out[offset] = 0.01 * sine;
      return;
    case "shellStress":
    case "shellStrain":
      if (entry.towerShare) {
        const [force, moment] = towerEnd(sample, entry, 0);
        const [axial, shear] = entry.axes;
        const resultants = [
          0,
          -2 * force[2],
          2 * dot(axial, force),
          0,
          2 * dot(axial, moment),
          2 * dot(shear, moment),
          2 * dot(shear, force),
          0,
        ];
        for (let j = 0; j < entity.width; j++)
          out[offset + j] = resultants[j % 8] * (quantity === "shellStress" ? 1 : 1e-7);
        return;
      }
      for (let j = 0; j < entity.width; j++)
        out[offset + j] =
          sine *
          ((j % 8) + 1) *
          [0.3, 1.0, 0.6, -0.1][Math.floor(j / 8)] *
          (quantity === "shellStress" ? 3 : 0.00001);
  }
}
function mockFieldPage(r: MockRun, field, from: number, count: number, tag?: number) {
  const entity = tag == null ? null : field.byId.get(tag);
  if (tag != null && !entity) throw missing(`field entity ${tag}`);
  from = Math.min(mockCount(r, field), from);
  count = Math.min(count, mockCount(r, field) - from);
  const width = entity?.width ?? field.width;
  const result = new Float32Array(width * count);
  for (let i = 0; i < count; i++) {
    const sample = mockSample(r, mockFrame(r, field, from + i));
    if (entity) mockValues(sample, field, entity, result, i * width);
    else for (const item of field.entities) mockValues(sample, field, item, result, i * width + item.offset);
  }
  return Object.assign(result, { from, count, width, coverage: mockCoverage(r, field) });
}

function mockEnvelope(r, field) {
  const { width } = field,
    count = r.times.length - r.firstFrame;
  if (!field.option.envelope || !count) throw missing("field envelope");
  const min = new Float32Array(width),
    max = new Float32Array(width);
  const minFrames = new Uint32Array(width),
    maxFrames = new Uint32Array(width);
  // Reuse the history for entities with identical spatial coefficients.
  const info = engineeringModel(r.model),
    extrema = new Map();
  const samples = Array.from({ length: count }, (_, i) => mockSample(r, r.firstFrame + i));
  for (const entity of field.entities) {
    const entry = info.elements.get(entity.id),
      tag = entity.id;
    let key;
    switch (field.quantity) {
      case "nodeDisplacement":
      case "nodeVelocity":
      case "nodeAcceleration":
      case "nodeRotation":
        key = r.model.kind === "shell" ? tag : `${info.coord(tag)[info.axis]}:${r.model.fixed.has(tag)}`;
        break;
      case "supportReaction":
        if (r.model.kind === "megatall") {
          key = JSON.stringify(info.towerSupports.get(tag)?.map(({ entry }) => entry.towerKey));
          break;
        }
        key = info.supports.size
          ? JSON.stringify(info.supports.has(tag) ? minus(info.supports.get(tag), info.coord(tag)) : null)
          : "support";
        break;
      case "elementForce":
      case "memberForce":
      case "sectionForce":
      case "sectionDeformation":
        key = entry.memberLoad
          ? `loaded:${entry.id}`
          : (entry.towerKey ??
            (entry.roof
              ? JSON.stringify([entry.positions.map((point) => minus(entry.roof, point)), entry.axes])
              : `zero:${entity.width}:${entry.braceSign}:${entry.spring}`));
        break;
      case "memberAxes":
        key = entry.axes[entity.point - 1].join();
        break;
      case "integrationPoints":
        key = entry.length;
        break;
      case "axialForce":
      case "axialDeformation":
      case "materialStressStrain":
        key = `${entry.braceSign}:${entry.length}`;
        break;
      case "shellStress":
      case "shellStrain":
        key = entry.towerKey ? JSON.stringify([entry.towerKey, entry.axes]) : entity.width;
        break;
      default:
        key = entity.width;
    }
    if (!extrema.has(key)) {
      const n = entity.width,
        low = new Float32Array(n).fill(Infinity),
        high = new Float32Array(n).fill(-Infinity);
      const lowFrame = new Uint32Array(n),
        highFrame = new Uint32Array(n),
        row = new Float32Array(n);
      samples.forEach((sample, i) => {
        mockValues(sample, field, entity, row, 0);
        for (let j = 0; j < n; j++) {
          if (row[j] < low[j]) {
            low[j] = row[j];
            lowFrame[j] = r.firstFrame + i;
          }
          if (row[j] > high[j]) {
            high[j] = row[j];
            highFrame[j] = r.firstFrame + i;
          }
        }
      });
      extrema.set(key, [low, high, lowFrame, highFrame]);
    }
    [min, max, minFrames, maxFrames].forEach((target, i) => target.set(extrema.get(key)[i], entity.offset));
  }
  return { count, width, min, max, minFrames, maxFrames, coverage: mockCoverage(r, field, true) };
}

function validateMockSteps(steps) {
  if (steps != null && (!Number.isSafeInteger(steps) || steps < 1))
    throw Object.assign(new Error("steps must be a positive safe integer"), { status: 400 });
}

const STANDARD_MOCK_CAPTURE: Capture = { preset: "standard", quantities: {} };

function mockPlan(
  model: MockModel,
  capture: Capture,
  threads: number,
  previous: MockRun,
  steps: number,
): Plan {
  validateMockSteps(steps);
  const full = mockEstimate(model, { preset: "full", quantities: {} }, threads, previous, steps);
  const standard = mockEstimate(model, STANDARD_MOCK_CAPTURE, threads, previous, steps);
  function limit(plan: Omit<Plan, "recommended">) {
    const duration = plan.time.extraRangeMs ?? plan.time.knownRecorderRangeMs;
    if (plan.fits === false) return "More detailed recording would exceed available space.";
    if (plan.totalBytes > 128 * 2 ** 20) return "More detailed recording would use over 128 MiB.";
    if (duration?.[1] > 20000) return "More detailed recording could add over 20 seconds.";
    if (!plan.time.extraRangeMs && model.geometry.elements.length > 5000)
      return "Recording costs are uncertain for this model.";
    return null;
  }
  const fullLimit = limit(full),
    standardLimit = limit(standard);
  const recommended: CaptureRecommendation = !fullLimit
    ? { preset: "full", reason: "Full recording fits the default storage and time limits." }
    : standardLimit
      ? { preset: "quick", reason: standardLimit }
      : { preset: "standard", reason: fullLimit };
  const selection = normalizeMockCapture(capture ?? recommended);
  const plan =
    selection.preset === "full" && !Object.keys(selection.quantities).length
      ? full
      : selection.preset === "standard" && !Object.keys(selection.quantities).length
        ? standard
        : mockEstimate(model, selection, threads, previous, steps);
  return { ...plan, recommended };
}

function mockEstimate(
  model: MockModel,
  capture: Capture,
  threads: number,
  previous: MockRun,
  steps: number,
): Omit<Plan, "recommended"> {
  const all = mockLayouts(model, ALL_MOCK_CAPTURE),
    selected = mockLayouts(model, capture);
  const stepCount = steps ?? previous?.times.length ?? (model.kind === "domains" ? 650 : 610);
  const quantities = Object.entries(catalog).map(([id, label]) => {
    const available = [...all.list.values()].filter(({ quantity }) => quantity === id);
    const chosen = [...selected.list.values()].filter(({ quantity }) => quantity === id);
    const option = selected.options.get(id) ?? null;
    const unique = (fields) =>
      new Set(fields.flatMap((field) => field.entities.map((entity) => entity.id))).size;
    const values = chosen.reduce((sum, field) => sum + field.width, 0);
    const bytesPerStep = option?.history ? 4 * values + 12 * chosen.length : 0;
    const envelopeBytes = option?.envelope ? 16 * values : 0;
    const recorderValuesPerStep = values * (id === "fiberStressStrain" ? 3 : 1);
    const ns = ["sectionForce", "sectionDeformation", "memberAxes"].includes(id)
      ? null
      : id === "nodeDisplacement"
        ? 0
        : 420;
    const expectedMs = ns == null ? null : (recorderValuesPerStep * stepCount * ns) / 1e6;
    const totalBytes = envelopeBytes + (option ? bytesPerStep * Math.ceil(stepCount / option.interval) : 0);
    const fibreMs = (recorderValuesPerStep * 207.9) / 1e6;
    const warning =
      id === "fiberStressStrain" &&
      (fibreMs >= 50 || fibreMs * stepCount > 60_000 || totalBytes > 128 * 2 ** 20)
        ? "Large fibre recording. Narrow the scope to save time and storage."
        : undefined;
    return {
      id,
      label,
      available: !!available.length,
      availableEntities: unique(available),
      availabilityReason: !available.length
        ? "No recorder layout for this model"
        : option && !chosen.length
          ? "No supported entities in the selected scope"
          : null,
      entities: unique(chosen),
      values,
      option,
      recorderValuesPerStep,
      bytesPerStep,
      envelopeBytes,
      warning,
      totalBytes,
      solverOverheadNsPerValue: values ? ns : null,
      solverOverheadRangeMs: values && expectedMs !== null ? [expectedMs * 0.8, expectedMs * 1.3] : null,
    };
  });
  const legacyFrameBytes = stepCount * model.geometry.coords.length * 4;
  const totalBytes = legacyFrameBytes + quantities.reduce((sum, row) => sum + row.totalBytes, 0);
  const reserveBytes = 128 * 2 ** 20,
    freeBytes = (model.kind === "megatall" ? 4 : 20) * 2 ** 30;
  const unknownRecorderQuantities = quantities
    .filter((row) => row.values && row.solverOverheadNsPerValue == null)
    .map(({ id }) => id);
  const knownRecorderRangeMs = [0, 1].map((i) =>
    quantities.reduce((sum, row) => sum + (row.solverOverheadRangeMs?.[i] ?? 0), 0),
  );
  const estimate = stepCount * Math.max(50 / 610, model.geometry.elements.length * 0.00085);
  const baselineRangeMs = [estimate * 0.8, estimate * 1.25];
  const timed =
    previous && previous.threads === threads && JSON.stringify(previous.capture) === JSON.stringify(capture);
  const includesCapture = !!timed || !unknownRecorderQuantities.length;
  const wallMs = timed ? previous.wallMs * (steps == null ? 1 : steps / previous.times.length) : null;
  const rangeMs = timed
    ? [wallMs * 0.8, wallMs * 1.25]
    : baselineRangeMs.map((value, i) => value + (includesCapture ? knownRecorderRangeMs[i] : 0));
  return {
    capture,
    threads: threads ?? null,
    quantities,
    stepCount,
    stepSource: steps != null ? "user" : previous ? "history" : "synthetic",
    legacyFrameBytes,
    totalBytes,
    reserveBytes,
    freeBytes,
    fits: totalBytes <= freeBytes - reserveBytes,
    time: {
      source: timed ? "history" : "cost-model",
      rangeMs,
      includesCapture,
      baselineRangeMs,
      extraSource: timed ? "history" : includesCapture ? "calibration" : "unknown",
      extraRangeMs: includesCapture ? knownRecorderRangeMs : null,
      knownRecorderRangeMs,
      unknownRecorderQuantities,
    },
  };
}

function mockPairs(r, tag) {
  const { list } = mockLayouts(r.model, r.capture),
    pairs = [];
  function add(
    xField: string,
    yField: string,
    xComponent: number,
    yComponent: number,
    xLabel: string,
    yLabel: string,
    fiber?: number[],
  ) {
    const x = list.get(xField),
      y = list.get(yField);
    if (!x?.byId.has(tag) || !y?.byId.has(tag) || !mockCount(r, x) || !mockCount(r, y)) return;
    pairs.push({ tag, xField, yField, xComponent, yComponent, xLabel, yLabel, ...(fiber ? { fiber } : {}) });
  }
  for (let point = 1; point <= 3; point++) {
    const x = `sectionDeformation.${point}`,
      y = `sectionForce.${point}`,
      id = `fiberStressStrain.${point}`;
    add(x, y, 1, 1, "curvatureZ", "Mz");
    if (!engineeringModel(r.model).planar) add(x, y, 2, 2, "curvatureY", "My");
    list
      .get(id)
      ?.byId.get(tag)
      ?.fibers.forEach((fiber, i) => add(id, id, 2 * i + 1, 2 * i, "strain", "stress", fiber));
  }
  add("axialDeformation", "axialForce", 0, 0, "elongation", "N");
  add("materialStressStrain", "materialStressStrain", 1, 0, "strain", "stress");
  add("springDeformation", "springForce", 0, 0, "1", "1");
  return { pairs };
}
function mockPairHistory(r, tag, index, from, count) {
  const pair = mockPairs(r, tag).pairs[index];
  if (!pair) throw missing("response pair");
  const xField = mockField(r, pair.xField),
    yField = mockField(r, pair.yField);
  const xs = xField.byId.get(tag),
    ys = yField.byId.get(tag);
  const x = [],
    y = [],
    frames = [],
    times = [];
  const xValues = new Float32Array(xs.width),
    yValues = new Float32Array(ys.width);
  const a = xField.option.interval,
    b = yField.option.interval;
  const limit = Math.min(mockCount(r, xField) * a, mockCount(r, yField) * b);
  for (
    let step = Math.max(0, from - r.firstFrame);
    step < limit && frames.length < Math.min(10000, count);
    step++
  ) {
    if (step % a || step % b) continue;
    const frame = r.firstFrame + step,
      sample = mockSample(r, frame);
    mockValues(sample, xField, xs, xValues, 0);
    mockValues(sample, yField, ys, yValues, 0);
    x.push(xValues[pair.xComponent]);
    y.push(yValues[pair.yComponent]);
    frames.push(frame);
    times.push(r.times[frame]);
  }
  return { ...pair, frames, times, x, y, next: frames.length ? frames.at(-1) + 1 : from };
}

function mockDiagram(r: MockRun, tag: number, at: number, envelope: boolean): Diagram {
  const field = mockField(r, "memberForce"),
    member = field.byId.get(tag);
  if (!member || !mockCount(r, field)) throw missing("member history");
  const info = engineeringModel(r.model),
    entry = info.elements.get(tag),
    width = member.width / 2;
  const components = member.components.slice(0, width).map((name) => name.slice(2));
  const interval = field.option.interval,
    { list } = mockLayouts(r.model, r.capture);
  const interior = list.get("sectionForce.2"),
    points = list.get("integrationPoints");
  const sampled = (layout, frame) =>
    layout?.byId.has(tag) &&
    (frame - r.firstFrame) % layout.option.interval === 0 &&
    frame >= r.firstFrame &&
    frame < r.firstFrame + mockCount(r, layout) * layout.option.interval;
  const hasInterior = envelope
    ? [interior, points].every(
        (layout) =>
          sampled(layout, r.firstFrame) &&
          layout.option.interval === interval &&
          mockCount(r, layout) >= mockCount(r, field),
      )
    : sampled(interior, at) && sampled(points, at);
  const memberLoad = entry.memberLoad;
  const source = memberLoad ? "equilibrium" : hasInterior ? "section-forces" : "linear-end-forces";
  const critical = memberLoad
    ? memberLoad.simplySupported
      ? entry.length / 2
      : entry.length + memberLoad.tip / memberLoad.magnitude
    : null;
  const stations = memberLoad
    ? [
        ...new Set([
          ...Array.from({ length: 21 }, (_, i) => (entry.length * i) / 20),
          critical > 0 && critical < entry.length ? critical : 0,
        ]),
      ].sort((a, b) => a - b)
    : hasInterior
      ? [0, entry.length / 2, entry.length]
      : envelope
        ? Array.from({ length: 21 }, (_, i) => (entry.length * i) / 20)
        : [0, entry.length];
  if (memberLoad?.position != null)
    stations.splice(stations.indexOf(memberLoad.position), 0, memberLoad.position);
  const recordedComponents = stations.map((_, i) =>
    i === 0 || i === stations.length - 1
      ? components
      : hasInterior && !memberLoad
        ? components.filter((component) =>
            interior.byId.get(tag).components.includes(component === "N" ? "P" : component),
          )
        : [],
  );
  const axes = [1, 2, 3].every((point) =>
    sampled(list.get(`memberAxes.${point}`), envelope ? r.firstFrame : at),
  )
    ? entry.axes
    : null;
  const result: Diagram = {
    source,
    stations,
    components,
    axes,
    recordedComponents,
    interior: memberLoad || !hasInterior ? "equilibrium" : "recorded",
    coverage: mockCoverage(r, field),
    memberLoads: !!memberLoad,
    discontinuities: memberLoad?.position == null ? [] : [memberLoad.position],
  };
  const values = (frame) => {
    const sample = mockSample(r, frame);
    return stations.map((station, i) =>
      mockMemberSection(sample, entry, station, stations[i + 1] !== station).map(Math.fround),
    );
  };
  if (!envelope) {
    if (!sampled(field, at)) throw missing("member history frame");
    return { ...result, frame: at, values: values(at) };
  }
  const min = values(r.firstFrame),
    max = min.map((row) => [...row]);
  const minFrames = min.map((row) => row.map(() => r.firstFrame)),
    maxFrames = minFrames.map((row) => [...row]);
  for (let ordinal = 1; ordinal < mockCount(r, field); ordinal++) {
    const frame = mockFrame(r, field, ordinal);
    values(frame).forEach((row, i) =>
      row.forEach((value, j) => {
        if (value < min[i][j]) {
          min[i][j] = value;
          minFrames[i][j] = frame;
        }
        if (value > max[i][j]) {
          max[i][j] = value;
          maxFrames[i][j] = frame;
        }
      }),
    );
  }
  return { ...result, min, max, minFrames, maxFrames };
}

function mockCentroid(points) {
  return [0, 1, 2].map((i) =>
    points.length ? points.reduce((sum, point) => sum + point[i], 0) / points.length : 0,
  );
}
function mockCutTerms(r, request) {
  const field = mockField(r, "elementForce"),
    info = engineeringModel(r.model);
  const { elements, nodes, group, axis = info.axis, plane, tolerance = 1e-6, about = zero } = request;
  const coordinate = plane ? 0 : request.coordinate;
  const magnitude = plane ? Math.hypot(...plane.normal) : 1;
  if (
    plane &&
    (!magnitude ||
      !Number.isFinite(magnitude) ||
      plane.normal.length !== 3 ||
      plane.point.length !== 3 ||
      !plane.point.every(Number.isFinite))
  )
    throw new Error("Pass a finite plane point and nonzero normal");
  if (group != null && !info.metadata.groups.some(({ id }) => id === group)) throw missing("capture group");
  if (elements == null && !Number.isFinite(coordinate))
    throw new Error("Pass a plane axis and finite coordinate");
  const nodeSet = new Set(nodes);
  const groupRanges = group == null ? null : info.metadata.groups.find(({ id }) => id === group).elements;
  const towerFloor =
    !plane &&
    r.model.kind === "megatall" &&
    axis === info.axis &&
    coordinate >= 0 &&
    coordinate % 5 === 0 &&
    tolerance === 1e-6;
  const candidates =
    elements ??
    plane?.elements ??
    (towerFloor ? (info.towerCuts.get(coordinate) ?? []) : info.elements.keys());
  const picks = [];
  for (const tag of candidates) {
    if (groupRanges && !contains(groupRanges, tag)) continue;
    const entry = info.elements.get(tag);
    if (!entry) throw new Error(`Unknown element ${tag}`);
    const heights = entry.positions.map((p) =>
      plane ? dot(minus(p, plane.point), plane.normal) / magnitude : p[axis],
    );
    if (
      elements == null &&
      (Math.max(...heights) <= coordinate + tolerance || Math.min(...heights) > coordinate + tolerance)
    )
      continue;
    if (elements == null && Math.min(...heights) < coordinate - tolerance) {
      if (!plane || entry.nodes.length !== 2)
        throw new Error(`Plane cuts through the interior of element ${tag}`);
      if (!field.byId.has(tag)) throw new Error(`Element ${tag} lacks global force capture`);
      const ratio = heights[0] / (heights[0] - heights[1]);
      const intersection = entry.positions[0].map((x, i) => x + ratio * (entry.positions[1][i] - x));
      picks.push({ entry, end: heights[1] > 0 ? 1 : 0, ratio, intersection });
      continue;
    }
    if (!field.byId.has(tag)) throw new Error(`Element ${tag} lacks global force capture`);
    entry.nodes.forEach((node, i) => {
      if (elements == null ? Math.abs(heights[i] - coordinate) <= tolerance : nodeSet.has(node))
        picks.push({ entry, end: i });
    });
  }
  const reference = request.reference ?? { mode: request.about ? "point" : "origin", point: about };
  const unique = new Map(
    picks.map(({ entry, end, intersection }) => [
      intersection ?? entry.nodes[end],
      intersection ?? entry.positions[end],
    ]),
  );
  const point =
    reference.mode === "centroid"
      ? mockCentroid([...unique.values()])
      : reference.mode === "origin"
        ? zero
        : reference.point;
  return { field, picks, about: point, reference: { mode: reference.mode, point } };
}
function mockResultant(r, frame, cut) {
  const sample = mockSample(r, frame),
    force = [0, 0, 0],
    moment = [0, 0, 0];
  for (const { entry, end, ratio, intersection } of cut.picks) {
    if (!entry.towerShare && !entry.roof && !entry.braceSign && !entry.spring && !entry.memberLoad) continue;
    const [f, m] = globalEnd(sample, entry, end);
    const offset = cross(minus(entry.positions[end], cut.about), f.map(Math.fround));
    const sign = intersection ? -1 : 1;
    if (intersection && entry.memberLoad) {
      const length = entry.length * (end ? 1 - ratio : ratio);
      const load = entry.memberLoad.magnitude * (0.75 + 0.25 * sample.sine) * length;
      const distributed = entry.axes[1].map((v) => v * load);
      const midpoint = intersection.map((v, i) => (v + entry.positions[end][i]) / 2);
      const torque = cross(minus(midpoint, cut.about), distributed);
      for (let i = 0; i < 3; i++) {
        force[i] -= distributed[i];
        moment[i] -= torque[i];
      }
    }
    for (let i = 0; i < 3; i++) {
      force[i] += sign * Math.fround(f[i]);
      moment[i] += sign * (Math.fround(m[i]) + offset[i]);
    }
  }
  return { frame, time: r.times[frame], force, moment };
}
