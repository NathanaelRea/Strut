import * as ui from "./src/ui/index.js";
import type { DomChild } from "./src/ui/dom.js";
import type { TreeNode } from "./src/ui/tree.js";

declare global {
  interface Window {
    ui: typeof ui;
    palette: typeof palette;
    kitBench: typeof kitBench;
    kitReady: boolean;
  }
}

const { h } = ui;
window.ui = ui;

// ------------------------------------------------------------------ deterministic data
let seed = 7;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

const ELEMENT_TYPES: [name: string, count: number, icon: string][] = [
  ["DispBeamColumn3d", 29550, "beam"],
  ["ShellMITC4", 16616, "shell"],
  ["Truss", 3568, "truss"],
  ["ElasticBeam3d", 616, "beam"],
];

function modelTree() {
  let tag = 1;
  const types = ELEMENT_TYPES.map(([name, n, ic]) => {
    const kids = new Array<TreeNode>(n);
    for (let i = 0; i < n; i++) {
      const t = tag++;
      kids[i] = {
        id: `e${t}`,
        label: `${t}`,
        detail: `${name === "ShellMITC4" ? 4 : 2} nodes · sec ${1 + (t % 7)}`,
        icon: "element",
      };
    }
    return { id: `type-${name}`, label: name, count: n, icon: ic, children: kids };
  });
  const nodes = [];
  for (let i = 1; i <= 27220; i++)
    nodes.push({ id: `n${i}`, label: `${i}`, icon: "node", detail: i <= 116 ? "fixed 111111" : null });
  return [
    { id: "nodes", label: "Nodes", count: 27220, icon: "node", children: nodes },
    { id: "elements", label: "Elements", count: 50350, icon: "element", children: types },
    {
      id: "sections",
      label: "Sections",
      count: 7,
      icon: "section",
      children: [
        { id: "s1", label: "1 · Fiber", detail: "48 fibers", icon: "section" },
        { id: "s2", label: "2 · Fiber", detail: "64 fibers", icon: "section" },
        { id: "s3", label: "3 · Elastic", icon: "section" },
        { id: "s4", label: "4 · ElasticMembranePlateSection", icon: "section" },
        { id: "s5", label: "5 · Aggregator", icon: "section" },
        { id: "s6", label: "6 · Fiber", detail: "120 fibers", icon: "section" },
        { id: "s7", label: "7 · Elastic", icon: "section" },
      ],
    },
    {
      id: "materials",
      label: "Materials",
      count: 4,
      icon: "material",
      children: [
        { id: "m1", label: "1 · Concrete02", icon: "material" },
        { id: "m2", label: "2 · Steel02", icon: "material" },
        { id: "m3", label: "3 · Elastic", icon: "material" },
        { id: "m4", label: "4 · ElasticIsotropic", icon: "material" },
      ],
    },
    { id: "constraints", label: "Constraints", count: 120, icon: "constraint", detail: "rigidDiaphragm" },
    { id: "masses", label: "Masses", count: 26904, icon: "mass" },
    {
      id: "checks",
      label: "Model checks",
      count: 2,
      icon: "warning",
      tone: "warning",
      children: [
        { id: "c1", label: "3 free nodes", icon: "warning", tone: "warning", detail: "4417, 4418, 9002" },
        { id: "c2", label: "Zero mass at 12 nodes in a transient run", icon: "warning", tone: "warning" },
      ],
    },
  ];
}

function nodeRows(n) {
  const rows = new Array(n);
  for (let i = 0; i < n; i++) {
    const z = (i % 120) * 3.75;
    const amp = (z / 450) ** 1.6;
    const ux = amp * 0.0874 * Math.sin(i * 0.013) + (rnd() - 0.5) * 1e-4;
    const uy = amp * 0.0326 * Math.cos(i * 0.007);
    const uz = -amp * 0.0039 * rnd();
    rows[i] = {
      tag: i + 1,
      x: ((i * 7) % 60) - 30,
      y: ((i * 13) % 40) - 20,
      z,
      ux,
      uy,
      uz,
      mag: Math.hypot(ux, uy, uz),
      type: i % 9 === 0 ? "ShellMITC4" : "DispBeamColumn3d",
    };
  }
  return rows;
}

function histories(nSeries = 8, nPts = 4000, dt = 0.005) {
  const x = new Float64Array(nPts);
  for (let i = 0; i < nPts; i++) x[i] = i * dt;
  const names = ["ux 1656", "uy 1656", "uz 1656", "ux 1201", "uy 1201", "ux 804", "uy 804", "base Fx / W"];
  return Array.from({ length: nSeries }, (_, s) => {
    const y = new Float64Array(nPts);
    const f = 0.45 + s * 0.17;
    const a = 0.0874 / (1 + s * 0.45);
    for (let i = 0; i < nPts; i++) {
      const t = x[i];
      const env = Math.min(1, t / 3) * Math.exp(-Math.max(0, t - 12) * 0.15);
      y[i] =
        a * env * (Math.sin(2 * Math.PI * f * t + s) + 0.3 * Math.sin(2 * Math.PI * 3.1 * f * t)) +
        (s === 2 ? -0.004 * env : 0);
    }
    return { id: `s${s}`, name: names[s], x, y };
  });
}

const LOG = (() => {
  const out = [];
  let t = 0;
  out.push([
    "info",
    "strut 0.1.2 · opensees/OpenSeesExamples/MegaTallBuildingBenchmark/Model1/dynamiccpu.tcl",
  ]);
  out.push(["info", "model: 27,220 nodes, 50,350 elements, ndf 6"]);
  out.push(["info", "analyze #1 · gravity · 10 steps · LoadControl 0.1"]);
  for (let i = 0; i < 20000; i++) {
    t += 0.01;
    const k = i % 97;
    if (k === 13)
      out.push([
        "warn",
        `WARNING: CTestNormDispIncr::test() - failed to converge after 25 iterations, step ${i}`,
      ]);
    else if (k === 14)
      out.push(["info", `  retry with ModifiedNewton -initial, step ${i}: converged in 7 iterations`]);
    else if (i === 19990) out.push(["err", "analyze failed: return code -3 at t = 199.91 s"]);
    else
      out.push([
        "info",
        `step ${i + 1}  t ${t.toFixed(3)}  iters ${2 + (i % 4)}  norm ${(1e-7 * (1 + (i % 9))).toExponential(3)}`,
      ]);
  }
  return out;
})();

// ------------------------------------------------------------------ helpers
function spec(
  parent: HTMLElement,
  caption: string,
  body: DomChild,
  opts: { cls?: string; right?: DomChild; h?: number } = {},
) {
  const b = h("div", { class: "body" }, body);
  const s = h(
    "div",
    { class: `kit-spec ${opts.cls ?? ""}` },
    h("div", { class: "cap" }, h("span", null, caption), opts.right ?? null),
    b,
  );
  if (opts.h) b.style.height = `${opts.h}px`;
  parent.append(s);
  return b;
}
const row = (label, ...kids) =>
  h(
    "div",
    { class: "row kv" },
    label != null && h("span", { class: "lbl" }, label),
    h("div", { class: "items" }, ...kids),
  );
const E = (c) => c.el;

// ------------------------------------------------------------------ theme switch
const themeSeg = ui.createSegmented({
  size: "sm",
  label: "Theme",
  options: [
    { value: "system", label: "System", icon: "contrast" },
    { value: "light", label: "Light", icon: "sun" },
    { value: "dark", label: "Dark", icon: "moon" },
  ],
  value: new URLSearchParams(location.search).get("theme") ?? "system",
  onChange: setTheme,
});
function setTheme(v) {
  if (v === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", v);
}
setTheme(new URLSearchParams(location.search).get("theme") ?? "system");
document.getElementById("theme-slot").append(themeSeg.el);

// ------------------------------------------------------------------ viewport mock
function drawViewport(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = devicePixelRatio || 1;
  canvas.width = Math.max(1, r.width * dpr);
  canvas.height = Math.max(1, r.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cs = getComputedStyle(canvas);
  const v = (n) => cs.getPropertyValue(n).trim();
  const ramp = [0, 1, 2, 3, 4].map((k) => v(`--ramp-${k}`));
  const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const lerp = (t) => {
    t = Math.max(0, Math.min(1, t)) * 4;
    const i = Math.min(3, Math.floor(t));
    const a = hex(ramp[i]);
    const b = hex(ramp[i + 1]);
    const f = t - i;
    return `rgb(${a.map((x, k) => Math.round(x + (b[k] - x) * f)).join(",")})`;
  };
  ctx.clearRect(0, 0, r.width, r.height);
  const W = r.width;
  const H = r.height;
  const nx = 4,
    ny = 4,
    nz = 14;
  const sc = Math.min(W / 22, H / 36);
  const ox = W * 0.5;
  const oy = H * 0.93;
  const P = (x: number, y: number, z: number, d: number): [number, number] => [
    ox + (x - y) * sc * 0.9 + d * sc,
    oy - z * sc * 2.0 + (x + y) * sc * 0.45,
  ];
  ctx.lineWidth = 1;
  // undeformed
  ctx.strokeStyle = v("--vp-undeformed");
  const seg = (a: [number, number], b: [number, number], col: string) => {
    ctx.strokeStyle = col;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
  };
  const defl = (z) => 2.2 * (z / nz) ** 1.6;
  for (let z = 0; z <= nz; z++)
    for (let x = 0; x <= nx; x++)
      for (let y = 0; y <= ny; y++) {
        const c = lerp(z / nz);
        const p0 = P(x, y, z, defl(z));
        if (z < nz) seg(p0, P(x, y, z + 1, defl(z + 1)), lerp((z + 0.5) / nz));
        if (z > 0 && x < nx) seg(p0, P(x + 1, y, z, defl(z)), c);
        if (z > 0 && y < ny) seg(p0, P(x, y + 1, z, defl(z)), c);
      }
  // supports
  ctx.fillStyle = v("--vp-support");
  for (let x = 0; x <= nx; x++)
    for (let y = 0; y <= ny; y++) {
      const [px, py] = P(x, y, 0, 0);
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px - 4, py + 7);
      ctx.lineTo(px + 4, py + 7);
      ctx.fill();
    }
  // selection
  const [sx, sy] = P(nx, 0, nz, defl(nz));
  ctx.strokeStyle = v("--vp-select");
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(sx, sy, 5, 0, Math.PI * 2);
  ctx.stroke();
  // triad
  const t0: [number, number] = [28, H - 28];
  const axes: [color: string, direction: [number, number], label: string][] = [
    [v("--axis-x"), [18, 8], "X"],
    [v("--axis-y"), [-14, 8], "Y"],
    [v("--axis-z"), [0, -20], "Z"],
  ];
  ctx.lineWidth = 1.5;
  ctx.font = `10px ${v("--font")}`;
  for (const [c, d, l] of axes) {
    ctx.strokeStyle = c;
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.moveTo(...t0);
    ctx.lineTo(t0[0] + d[0], t0[1] + d[1]);
    ctx.stroke();
    ctx.fillText(l, t0[0] + d[0] * 1.35 - 3, t0[1] + d[1] * 1.35 + 3);
  }
}

// ------------------------------------------------------------------ the frame
function buildFrame(slot: HTMLElement, opts: { height?: number; left?: number; right?: number } = {}) {
  const { height } = opts;
  const frame = h("div", { class: "frame" });
  if (height) frame.style.height = `${height}px`;
  slot.append(frame);
  let running = true;

  // Title toolbar
  const runBtn = ui.createButton({
    label: "Running",
    icon: "play",
    variant: "primary",
    busy: true,
    shortcut: "Mod+Enter",
    title: "Run analysis",
  });
  const cancelBtn = ui.createButton({
    label: "Cancel",
    icon: "stop",
    variant: "default",
    shortcut: "Escape",
    title: "Cancel run",
  });
  const cmd = h(
    "button",
    { class: "cmdbtn", type: "button", onClick: () => palette.open() },
    ui.icon("search"),
    h("span", null, "Search commands"),
    ui.createKbd({ keys: "Mod+K" }).el,
  );
  const top = ui.createToolbar({
    size: "lg",
    label: "Main",
    items: [
      h("div", { class: "brand" }, h("span", { class: "brand-mark" }, "S"), "Strut"),
      { type: "separator" },
      h(
        "div",
        { class: "crumb" },
        ui.icon("file-code"),
        h("span", null, "MegaTallBuildingBenchmark / Model1 /"),
        h("b", null, "dynamiccpu.tcl"),
      ),
      ui.createIconButton({ icon: "folder-open", label: "Open script", shortcut: "Mod+O" }),
      { type: "separator" },
      runBtn,
      { node: cancelBtn, priority: 5 },
      ui.createIconButton({ icon: "rerun", label: "Rerun with last settings", shortcut: "Mod+Shift+Enter" }),
      { type: "separator" },
      ui.createIconButton({ icon: "fit", label: "Fit view", shortcut: "F" }),
      ui.createSegmented({
        label: "View",
        options: [
          { value: "iso", icon: "cube", title: "Isometric", shortcut: "1" },
          { value: "xy", icon: "view-top", title: "Top (XY)", shortcut: "2" },
          { value: "xz", icon: "view-front", title: "Front (XZ)", shortcut: "3" },
          { value: "yz", icon: "view-side", title: "Side (YZ)", shortcut: "4" },
        ],
        value: "iso",
      }),
      ui.createSegmented({
        label: "Render",
        options: [
          { value: "wire", icon: "cube", title: "Wireframe" },
          { value: "shaded", icon: "cube-solid", title: "Shaded" },
        ],
        value: "wire",
      }),
      ui.createToggleButton({ icon: "labels", title: "Node and element labels", pressed: false }),
      ui.createToggleButton({ icon: "support", title: "Supports", pressed: true }),
      ui.createToggleButton({ icon: "box-select", title: "Box select", shortcut: "B" }),
      { type: "spacer" },
      cmd,
      ui.createIconButton({ icon: "settings", label: "Preferences", shortcut: "Mod+," }),
    ],
  });

  // Left dock: model tree
  const hidden = new Set(["type-Truss"]);
  const tree = ui.createTree({
    roots: modelTree(),
    expanded: ["elements", "checks"],
    label: "Model",
    trailing: (n) =>
      n.children || n.id.startsWith("type-")
        ? [
            {
              id: "vis",
              icon: hidden.has(n.id) ? "eye-off" : "eye",
              label: hidden.has(n.id) ? "Show" : "Hide",
              always: hidden.has(n.id),
              pressed: false,
            },
            { id: "iso", icon: "isolate", label: "Isolate" },
          ]
        : [],
    onAction: (id, n) => {
      if (id === "vis") {
        hidden.has(n.id) ? hidden.delete(n.id) : hidden.add(n.id);
        tree.refresh();
      }
    },
    onContextMenu: (n, ev) =>
      ui.showContextMenu(ev, [
        { id: "sel", label: "Select in viewport", icon: "pointer" },
        { id: "zoom", label: "Zoom to", icon: "fit", shortcut: "F" },
        { type: "separator" },
        { id: "hide", label: "Hide", icon: "eye-off", shortcut: "H" },
        { id: "iso", label: "Isolate", icon: "isolate", shortcut: "I" },
        { type: "separator" },
        { id: "copy", label: "Copy tags", icon: "copy", shortcut: "Mod+C" },
      ]),
  });
  tree.select(["e18"]);
  const treeSearch = ui.createSearchField({
    placeholder: "Find node or element by tag",
    width: "100%",
    shortcut: "Mod+F",
  });
  const modelPanel = h(
    "div",
    { style: { display: "flex", flexDirection: "column", height: "100%" } },
    h("div", { style: { padding: "6px 6px 4px", flex: "none" } }, treeSearch.el),
    tree.el,
  );
  const scriptsList = ui.createTree({
    roots: [
      {
        id: "f1",
        label: "MegaTallBuildingBenchmark/Model1",
        icon: "folder",
        count: 3,
        children: [
          { id: "x1", label: "dynamiccpu.tcl", icon: "file-code" },
          { id: "x2", label: "gravity.tcl", icon: "file-code" },
          {
            id: "x3",
            label: "sections.tcl",
            icon: "file-code",
            tone: "failed",
            detail: "library file: builds no model",
          },
        ],
      },
      {
        id: "f2",
        label: "multi_batch",
        icon: "folder",
        count: 1,
        children: [{ id: "x4", label: "frame_grid.tcl", icon: "file-code" }],
      },
    ],
    expanded: ["f1", "f2"],
    selected: ["x1"],
  });
  const left = ui.createDock({
    label: "Left",
    tabs: [
      {
        id: "model",
        title: "Model",
        icon: "tree",
        content: modelPanel,
        actions: [
          ui.createIconButton({ icon: "filter", label: "Filter", size: "sm" }),
          ui.createIconButton({ icon: "more", label: "More", size: "sm" }),
        ],
      },
      { id: "scripts", title: "Scripts", icon: "file-code", content: scriptsList },
    ],
    active: "model",
  });

  // Right dock: inspector
  const props = ui.createPropertyGrid({
    sections: [
      {
        id: "node",
        title: "Node 1656",
        meta: "selected",
        columns: ["x", "y", "z"],
        rows: [
          { label: "Coordinates", value: [10, 10, 45], unit: "m" },
          { label: "Fixity", value: [0, 0, 0], copy: "0 0 0 0 0 0" },
          { label: "Mass", value: [12.5, 12.5, 0], unit: "t" },
          { label: "Displacement", value: [0.019897, 0.008126, -0.003912], unit: "m" },
          { label: "Peak", value: [0.08743, 0.03257, -0.01412], unit: "m" },
        ],
      },
      {
        id: "resp",
        title: "Response",
        rows: [
          { label: "|u| now", value: 0.02185, unit: "m" },
          { label: "|u| peak", value: 0.08743, unit: "m" },
          { label: "Peak at", value: 6.235, unit: "s" },
          { label: "Frame", value: 1241, kind: "int" },
        ],
      },
      {
        id: "elem",
        title: "Connected elements",
        meta: "4",
        rows: [
          { label: "4068", value: "DispBeamColumn3d", kind: "tag" },
          { label: "4069", value: "DispBeamColumn3d", kind: "tag" },
          { label: "12001", value: "ShellMITC4", kind: "tag" },
          { label: "Transformation", value: "PDelta 2", kind: "mono" },
        ],
      },
    ],
  });
  const right = ui.createDock({
    label: "Right",
    tabs: [
      {
        id: "insp",
        title: "Inspector",
        icon: "inspector",
        content: props,
        actions: [ui.createIconButton({ icon: "pin", label: "Pin selection", size: "sm" })],
      },
      {
        id: "modes",
        title: "Modes",
        icon: "modes",
        content: ui.createEmptyState({
          icon: "modes",
          title: "No modes computed",
          help: "Compute the first modes without editing the script.",
          action: { label: "Compute 6 modes", icon: "play" },
        }),
      },
    ],
    active: "insp",
  });

  // Bottom dock: console, plots, tables, script
  const prog = ui.createProgressBar({
    value: 0.412,
    label: "analyze #2 · Transient · Newton",
    detail: "step 412 of 1,000 · t 4.120 s · 38.2 steps/s · 15 s left",
  });
  const log = ui.createVirtualList({
    count: LOG.length,
    rowHeight: 18,
    createRow: () => h("div", { class: "log-row" }, h("span", { class: "t" }), h("span", { class: "m" })),
    renderRow: (r, i) => {
      const [lvl, text] = LOG[i];
      r.className = `log-row ${lvl}`;
      r.firstChild.textContent = (i * 0.01).toFixed(2);
      r.lastChild.textContent = text;
    },
  });
  const consolePanel = h("div", { class: "console" }, h("div", { class: "prog" }, prog.el), log.el);
  const series = histories(3, 4000);
  const chart = ui.createChart({
    series,
    xLabel: "t",
    xUnit: "s",
    yLabel: "Displacement",
    yUnit: "m",
    cursor: 6.2,
  });
  const grid = ui.createDataGrid({
    rows: nodeRows(27220),
    rowKey: (r) => r.tag,
    columns: [
      { key: "tag", title: "Node", width: 72, numeric: "int" },
      { key: "x", title: "x", unit: "m", width: 70, numeric: true },
      { key: "y", title: "y", unit: "m", width: 70, numeric: true },
      { key: "z", title: "z", unit: "m", width: 70, numeric: true },
      {
        key: "ux",
        title: "ux",
        unit: "m",
        width: 96,
        numeric: true,
        format: ui.fixedFormatter({ digits: 4, ref: 0.0874 }),
      },
      {
        key: "uy",
        title: "uy",
        unit: "m",
        width: 96,
        numeric: true,
        format: ui.fixedFormatter({ digits: 4, ref: 0.0874 }),
      },
      {
        key: "mag",
        title: "|u|",
        unit: "m",
        width: 96,
        numeric: true,
        format: ui.fixedFormatter({ digits: 4, ref: 0.0874 }),
      },
    ],
    sort: { key: "mag", dir: "desc" },
  });
  const bottom = ui.createDock({
    label: "Bottom",
    tabs: [
      {
        id: "console",
        title: "Console",
        icon: "terminal",
        tone: "running",
        content: consolePanel,
        actions: [
          ui.createSearchField({ placeholder: "Filter log", width: 180, size: "sm" }),
          ui.createIconButton({ icon: "download", label: "Save log", size: "sm" }),
        ],
      },
      {
        id: "plots",
        title: "Plots",
        icon: "chart",
        badge: 3,
        content: chart,
        actions: [
          ui.createIconButton({ icon: "camera", label: "Export PNG", size: "sm" }),
          ui.createIconButton({ icon: "download", label: "Export CSV", size: "sm" }),
        ],
      },
      { id: "tables", title: "Tables", icon: "table", content: grid },
      {
        id: "script",
        title: "dynamiccpu.tcl",
        icon: "file-code",
        closable: true,
        content: ui.createSkeleton({ rows: 10 }),
      },
    ],
    active: "console",
  });

  // Viewport + transport
  const canvas = h("canvas");
  const vp = h(
    "div",
    { class: "vp" },
    canvas,
    h(
      "div",
      { class: "vp-legend" },
      h("span", { class: "title" }, "|u|  m"),
      h("div", { class: "bar" }),
      h(
        "div",
        { class: "lab" },
        h("span", null, "8.743e-02"),
        h("span", null, "4.372e-02"),
        h("span", null, "0"),
      ),
    ),
    h("div", { class: "vp-info" }, "Deformed × 37.8 · frame 1,241 · t 6.205 s"),
  );
  const timeline = ui.createTimeline({
    start: 0,
    end: 20,
    value: 6.205,
    unit: "s",
    buffered: [[0, 9.6]],
    liveAt: 12.4,
    segments: [
      { start: 0, end: 1, label: "#1 gravity", tone: "completed" },
      { start: 1, end: 12.4, label: "#2 transient · 1,240 steps", tone: "running" },
    ],
  });
  let playing = false;
  const playBtn = ui.createIconButton({
    icon: "play",
    label: "Play",
    shortcut: "Space",
    onClick: () => {
      playing = !playing;
      playBtn.update({ icon: playing ? "pause" : "play", label: playing ? "Pause" : "Play" });
    },
  });
  const tReadout = h(
    "span",
    { class: "readout" },
    h("span", null, "t"),
    h("b", null, "6.205 s"),
    h("span", null, "frame 1,241 / 2,480"),
  );
  const transport = h(
    "div",
    { class: "transport" },
    ui.createToolbar({
      label: "Transport",
      items: [
        ui.createIconButton({ icon: "skip-start", label: "First frame", shortcut: "Home" }),
        ui.createIconButton({ icon: "step-back", label: "Previous frame", shortcut: "ArrowLeft" }),
        playBtn,
        ui.createIconButton({ icon: "step-forward", label: "Next frame", shortcut: "ArrowRight" }),
        ui.createIconButton({ icon: "skip-end", label: "Last frame", shortcut: "End" }),
        ui.createToggleButton({ icon: "loop", title: "Loop", pressed: true }),
        { type: "separator" },
        tReadout,
        ui.createSelect({
          options: [0.25, 0.5, 1, 2, 4].map((v) => ({ value: v, label: `${v}× real time` })),
          value: 1,
          width: 116,
          label: "Speed",
        }),
        ui.createSwitch({ label: "Follow live", checked: true }),
        { type: "spacer" },
        ui.createSelect({
          options: [
            { value: "mag", label: "|u|" },
            { value: "ux", label: "ux" },
            { value: "uy", label: "uy" },
            { value: "uz", label: "uz" },
            { type: "separator" },
            { value: "env", label: "Envelope |u|" },
          ],
          value: "mag",
          width: 96,
          label: "Component",
        }),
        ui.createNumberField({
          value: 37.8,
          min: 0,
          step: 0.1,
          prefix: "Scale",
          width: 96,
          label: "Deformation scale",
        }),
        ui.createSelect({
          options: [
            { value: "frame", label: "Range: this frame" },
            { value: "run", label: "Range: whole run" },
            { value: "typed", label: "Range: typed" },
          ],
          value: "run",
          width: 132,
          label: "Legend range",
        }),
      ],
    }).el,
    timeline.el,
  );
  transport.firstElementChild.classList.add("ui-toolbar--flat");
  const centreTop = h(
    "div",
    { style: { display: "flex", flexDirection: "column", height: "100%" } },
    vp,
    transport,
  );

  const centre = ui.createSplitPane({
    direction: "vertical",
    fixed: "end",
    size: 240,
    min: 120,
    minOther: 240,
    collapsible: true,
    rail: { title: "Console", icon: "terminal" },
    start: centreTop,
    end: bottom,
  });
  const mid = ui.createSplitPane({
    direction: "horizontal",
    fixed: "end",
    size: opts.right ?? 330,
    min: 220,
    max: 0.35,
    collapsible: true,
    rail: { title: "Inspector", icon: "inspector" },
    start: centre,
    end: right,
  });
  const outer = ui.createSplitPane({
    direction: "horizontal",
    fixed: "start",
    size: opts.left ?? 260,
    min: 180,
    max: 0.3,
    collapsible: true,
    rail: { title: "Model", icon: "tree" },
    start: left,
    end: mid,
  });

  const status = ui.createStatusBar({
    left: [
      { id: "engine", icon: "terminal", text: "strut 0.1.2 · 8 threads", title: "Engine" },
      {
        id: "run",
        tone: "running",
        text: "Running · analyze #2 · step 412 / 1,000 · 38.2 steps/s",
        minWidth: 330,
      },
      { id: "sel", icon: "pointer", text: "1 node selected" },
    ],
    right: [
      { id: "cursor", text: "x 10.000  y 10.000  z 45.000", mono: true },
      { id: "units", text: "Units: kN, m, s", onClick: () => {}, title: "Change units" },
      { id: "renderer", text: "WebGL2 · 60 fps" },
    ],
  });

  frame.append(top.el, h("div", { class: "frame-body" }, outer.el), status.el);
  const ro = new ResizeObserver(() => drawViewport(canvas));
  ro.observe(vp);
  ui.onThemeChange(() => requestAnimationFrame(() => drawViewport(canvas)));
  // Animate the playhead and chart cursor to show the per-frame paths.
  let t = 6.205;
  const tick = () => {
    if (playing) {
      t += 1 / 60;
      if (t > 12.4) t = 0;
      timeline.setValue(t);
      chart.setCursor(t);
      tReadout.children[1].textContent = `${t.toFixed(3)} s`;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  return { tree, grid, chart, timeline, status };
}

const app = buildFrame(document.getElementById("frame-slot"));
buildFrame(document.getElementById("both-light"), { left: 190, right: 250 });
buildFrame(document.getElementById("both-dark"), { left: 190, right: 250 });

// ------------------------------------------------------------------ foundations
const found = document.getElementById("found");
{
  const scale = [
    ["--fs-xl 18 / 600", 18, 600, "0.08743 m"],
    ["--fs-lg 15 / 600", 15, 600, "No node selected"],
    ["--fs-md 13 / 600", 13, 600, "Node 1656 · Inspector"],
    ["--fs-sm 12 / 400", 12, 400, "DispBeamColumn3d 29,550 · ux 1.9897e-02"],
    ["--fs-xs 11 / 400", 11, 400, "step 412 of 1,000 · 38.2 steps/s"],
    ["--fs-2xs 10 / 400", 10, 400, "0  2  4  6  8  10  12 s"],
    ["--mono 11.5", 11.5, 400, "WARNING: CTestNormDispIncr::test() failed", true],
  ];
  spec(
    found,
    "Type scale (system UI stack, tabular figures)",
    scale.map(([k, s, w, t, mono]) =>
      h(
        "div",
        { class: "type-row" },
        h("code", null, k),
        h(
          "span",
          { style: { fontSize: `${s}px`, fontWeight: w, fontFamily: mono ? "var(--mono)" : null } },
          t,
        ),
      ),
    ),
  );
  const compactTools = ui.createToolbar({
    label: "Overflow example",
    items: [
      ui.createButton({ label: "Run", icon: "play" }),
      { node: ui.createButton({ label: "Fit view", icon: "fit" }), priority: 10 },
      { node: ui.createButton({ label: "Export results", icon: "download" }), priority: 1 },
    ],
  });
  spec(found, "Priority toolbar", h("div", { style: { width: "168px" } }, compactTools.el));
  spec(
    found,
    "Two-line text",
    h(
      "div",
      { style: { maxWidth: "160px" } },
      ui.longText("Long model descriptions wrap onto two lines. Hover to read the complete description."),
    ),
  );
  const nums = [0.019897, -0.003912, 1.9897e-5, 0.08743, 123456.7, 0, -12.5];
  const f = ui.fixedFormatter({ digits: 4, ref: 0.0874 });
  spec(
    found,
    "Numbers: formatNumber and fixedFormatter (right-aligned)",
    h(
      "div",
      { style: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "2px 16px" } },
      h("span", { class: "ui-muted" }, "value"),
      h("span", { class: "ui-muted ui-num" }, "formatNumber"),
      h("span", { class: "ui-muted ui-num" }, "fixed, ref 0.0874"),
      nums.flatMap((v) => [
        h("code", { class: "ui-mono" }, String(v)),
        h("span", { class: "ui-num" }, ui.formatNumber(v)),
        h("span", { class: "ui-num" }, f(v)),
      ]),
      h("code", { class: "ui-mono" }, "27220"),
      h("span", { class: "ui-num" }, ui.formatInt(27220)),
      h("span", { class: "ui-num" }, ui.formatDuration(7254)),
    ),
  );
  const groups = [
    ["Surfaces", ["--bg", "--panel", "--panel-2", "--panel-3", "--field", "--overlay"]],
    [
      "Lines and text",
      ["--line", "--line-strong", "--line-field", "--fg", "--fg-2", "--muted", "--fg-disabled"],
    ],
    [
      "Interaction",
      ["--hover", "--active", "--sel-bg", "--sel-bg-inactive", "--accent", "--accent-soft", "--focus"],
    ],
    [
      "Status",
      [
        "--st-running",
        "--st-completed",
        "--st-failed",
        "--st-cancelled",
        "--st-warning",
        "--danger-soft",
        "--ok-soft",
      ],
    ],
    [
      "Viewport",
      ["--vp-bg", "--vp-model", "--vp-face", "--vp-support", "--vp-select", "--vp-hover", "--vp-marker"],
    ],
    [
      "Plot chrome",
      ["--plot-bg", "--plot-grid", "--plot-axis", "--plot-text", "--plot-cursor", "--playhead", "--buffered"],
    ],
  ];
  const swBody = h("div", { class: "col" });
  for (const [g, vars] of groups) {
    swBody.append(h("div", { class: "ui-muted", style: { fontSize: "11px", marginTop: "4px" } }, g));
    const box = h("div", { class: "swatches" });
    for (const v of vars) {
      const code = h("code");
      box.append(
        h(
          "div",
          { class: "sw" },
          h("i", { style: { background: `var(${v})` } }),
          h("div", null, h("div", null, v.replace("--", "")), code),
        ),
      );
      requestAnimationFrame(() => (code.textContent = ui.cssVar(v, code)));
    }
    swBody.append(box);
  }
  spec(found, "Colour roles", swBody, { cls: "wide" });

  const rampStops = [0, 1, 2, 3, 4];
  const rampBody = h(
    "div",
    { class: "col" },
    h(
      "div",
      { class: "ramp" },
      rampStops.map((k) => h("i", { style: { background: `var(--ramp-${k})` } })),
    ),
    h("div", {
      class: "ramp ramp-cont",
      style: {
        background:
          "linear-gradient(90deg, var(--ramp-0), var(--ramp-1), var(--ramp-2), var(--ramp-3), var(--ramp-4))",
      },
    }),
    h(
      "div",
      { class: "swatches" },
      rampStops.map((k) => {
        const c = h("code");
        requestAnimationFrame(() => (c.textContent = ui.cssVar(`--ramp-${k}`, c)));
        return h(
          "div",
          { class: "sw" },
          h("i", { style: { background: `var(--ramp-${k})` } }),
          h("div", null, h("div", null, `ramp-${k}`), c),
        );
      }),
    ),
    h(
      "div",
      { class: "ui-muted", style: { fontSize: "11px" } },
      "OKLCH lightness is monotonic: falling 0.70 to 0.47 on light so the peak is darkest, rising 0.52 to 0.90 on dark so the peak is brightest. Same cold-to-warm hue order in both.",
    ),
  );
  spec(found, "Displacement ramp (--ramp-0..4)", rampBody);

  const palBody = h("div", { class: "col" });
  const pal = h("div", { class: "swatches" });
  for (let i = 1; i <= 8; i++) {
    const c = h("code");
    requestAnimationFrame(() => (c.textContent = ui.cssVar(`--plot-${i}`, c)));
    pal.append(
      h(
        "div",
        { class: "sw" },
        h("i", { style: { background: `var(--plot-${i})` } }),
        h("div", null, h("div", null, `plot-${i}`), c),
      ),
    );
  }
  palBody.append(
    pal,
    h(
      "div",
      { class: "ui-muted", style: { fontSize: "11px" } },
      "Fixed order, validated for protan, deutan and tritan vision on both panel colours (adjacent CVD dE >= 8.4, normal-vision dE >= 19.3). Pin a colour to an entity, never to its rank.",
    ),
  );
  spec(found, "Series palette (--plot-1..8)", palBody);

  const sp = h(
    "div",
    { class: "col" },
    [2, 4, 6, 8, 12, 16, 24, 32].map((n, i) =>
      h(
        "div",
        { class: "row" },
        h("code", { class: "ui-mono", style: { width: "60px" } }, `--sp-${i}`),
        h("i", { style: { display: "block", width: `${n}px`, height: "8px", background: "var(--accent)" } }),
        h("span", { class: "ui-muted" }, `${n} px`),
      ),
    ),
  );
  spec(found, "Spacing", sp);

  const icons = h(
    "div",
    { class: "icons" },
    ui.iconNames().map((n) => h("div", null, ui.icon(n), n)),
  );
  spec(found, `Icons (${ui.iconNames().length}, 16 px, 1 px stroke)`, icons, { cls: "wide" });
}

// ------------------------------------------------------------------ controls
const ctl = document.getElementById("ctl");
{
  const b = (o) => E(ui.createButton(o));
  spec(
    ctl,
    "Button: variants and states",
    h(
      "div",
      { class: "col" },
      row(
        "primary",
        b({ label: "Run", icon: "play", variant: "primary", shortcut: "Mod+Enter" }),
        b({ label: "Running", variant: "primary", busy: true }),
        b({ label: "Run", variant: "primary", disabled: true }),
      ),
      row(
        "default",
        b({ label: "Open script", icon: "folder-open" }),
        b({ label: "Export", icon: "download", caret: true }),
        b({ label: "Disabled", disabled: true }),
      ),
      row(
        "quiet",
        b({ label: "Clear", variant: "quiet" }),
        b({ label: "Rerun", icon: "rerun", variant: "quiet" }),
        b({ label: "Show all", variant: "quiet", disabled: true }),
      ),
      row(
        "danger",
        b({ label: "Cancel run", icon: "stop", variant: "danger" }),
        b({ label: "Cancelling", variant: "danger", busy: true }),
      ),
      row(
        "sizes",
        b({ label: "Small", size: "sm" }),
        b({ label: "Medium" }),
        b({ label: "Large", size: "lg", variant: "primary", icon: "play" }),
      ),
    ),
  );
  const ib = (o) => E(ui.createIconButton(o));
  spec(
    ctl,
    "IconButton and ToggleButton",
    h(
      "div",
      { class: "col" },
      row(
        "quiet",
        ib({ icon: "fit", label: "Fit view", shortcut: "F" }),
        ib({ icon: "camera", label: "Screenshot" }),
        ib({ icon: "more", label: "More" }),
        ib({ icon: "settings", label: "Preferences", badge: true }),
        ib({ icon: "x", label: "Close", disabled: true }),
      ),
      row(
        "default",
        ib({ icon: "zoom-in", label: "Zoom in", variant: "default" }),
        ib({ icon: "zoom-out", label: "Zoom out", variant: "default" }),
      ),
      row(
        "pressed",
        ib({ icon: "labels", label: "Labels", pressed: true }),
        ib({ icon: "support", label: "Supports", pressed: false }),
        E(ui.createToggleButton({ icon: "loop", title: "Loop", pressed: true })),
        E(ui.createToggleButton({ label: "Envelope", icon: "envelope", pressed: true })),
        E(ui.createToggleButton({ label: "Undeformed" })),
      ),
      row(
        "sizes",
        ib({ icon: "eye", label: "sm", size: "sm" }),
        ib({ icon: "eye", label: "md" }),
        ib({ icon: "eye", label: "lg", size: "lg" }),
      ),
    ),
  );
  spec(
    ctl,
    "Segmented, Checkbox, Switch",
    h(
      "div",
      { class: "col" },
      row(
        "text",
        E(
          ui.createSegmented({
            options: [
              { value: "w", label: "Wire" },
              { value: "s", label: "Shaded" },
              { value: "b", label: "Both" },
            ],
            value: "w",
          }),
        ),
      ),
      row(
        "icons",
        E(
          ui.createSegmented({
            options: [
              { value: "iso", icon: "cube", title: "Iso" },
              { value: "xy", icon: "view-top", title: "XY" },
              { value: "xz", icon: "view-front", title: "XZ" },
              { value: "yz", icon: "view-side", title: "YZ" },
            ],
            value: "xz",
          }),
        ),
        E(
          ui.createSegmented({
            size: "sm",
            options: [
              { value: "p", label: "Persp" },
              { value: "o", label: "Ortho" },
            ],
            value: "o",
          }),
        ),
      ),
      row(
        "checkbox",
        E(ui.createCheckbox({ label: "Undeformed", checked: true })),
        E(ui.createCheckbox({ label: "Nodes" })),
        E(ui.createCheckbox({ label: "Some types", indeterminate: true })),
        E(ui.createCheckbox({ label: "Disabled", disabled: true, checked: true })),
      ),
      row(
        "switch",
        E(ui.createSwitch({ label: "Follow live", checked: true })),
        E(ui.createSwitch({ label: "Loop" })),
        E(ui.createSwitch({ label: "Disabled", disabled: true })),
      ),
    ),
  );
  spec(
    ctl,
    "Fields",
    h(
      "div",
      { class: "col" },
      row(
        "text",
        E(ui.createTextField({ placeholder: "Path to a .tcl script", icon: "folder", width: 260 })),
        E(ui.createTextField({ value: "PDelta 2", mono: true, width: 100 })),
      ),
      row(
        "search",
        E(ui.createSearchField({ value: "1656", count: "3 of 128", width: 220 })),
        E(ui.createSearchField({ placeholder: "Find", shortcut: "Mod+F", width: 160 })),
      ),
      row(
        "number",
        E(ui.createNumberField({ value: 37.8, prefix: "Scale", step: 0.1, min: 0, width: 100 })),
        E(ui.createNumberField({ value: 0.005, prefix: "dt", unit: "s", step: 0.001, width: 110 })),
        E(ui.createNumberField({ value: 6, min: 1, max: 50, width: 64, label: "Modes" })),
      ),
      row(
        "states",
        E(ui.createTextField({ value: "1.9897e-0x", invalid: true, width: 120 })),
        E(ui.createTextField({ value: "disabled", disabled: true, width: 100 })),
        E(ui.createTextField({ value: "read-only", readOnly: true, width: 100 })),
      ),
      row(
        "select",
        E(
          ui.createSelect({
            options: [
              { value: "mag", label: "|u| magnitude" },
              { value: "ux", label: "ux" },
              { value: "uy", label: "uy" },
            ],
            value: "mag",
            width: 150,
          }),
        ),
        E(ui.createSelect({ options: [{ value: 1, label: "1×" }], placeholder: "Speed", width: 90 })),
        E(ui.createSelect({ options: [{ value: 1, label: "Small" }], value: 1, size: "sm", width: 90 })),
      ),
    ),
  );
  spec(
    ctl,
    "Slider",
    h(
      "div",
      { class: "col" },
      row(
        "linear",
        E(
          ui.createSlider({
            min: 0,
            max: 100,
            value: 38,
            step: 1,
            width: 260,
            showValue: true,
            format: (v) => `${v} %`,
          }),
        ),
      ),
      row(
        "log, ticks",
        E(
          ui.createSlider({
            min: 0.25,
            max: 16,
            value: 1,
            log: true,
            ticks: [0.25, 0.5, 1, 2, 4, 8, 16],
            tickLabels: true,
            width: 300,
            showValue: true,
            format: (v) => `${ui.formatNumber(v, { digits: 3 })}×`,
          }),
        ),
      ),
      row("disabled", E(ui.createSlider({ min: 0, max: 1, value: 0.3, width: 260, disabled: true }))),
    ),
  );
  const mixed = h(
    "div",
    { class: "row guide" },
    E(ui.createButton({ label: "Run", icon: "play", variant: "primary" })),
    E(ui.createButton({ label: "Default" })),
    E(ui.createIconButton({ icon: "fit", label: "Fit", variant: "default" })),
    E(
      ui.createSegmented({
        options: [
          { value: "a", label: "Wire" },
          { value: "b", label: "Shaded" },
        ],
        value: "a",
      }),
    ),
    E(ui.createSelect({ options: [{ value: 1, label: "|u|" }], value: 1, width: 70 })),
    E(ui.createNumberField({ value: 0.005, unit: "s", step: 0.001, width: 80 })),
    E(ui.createSearchField({ placeholder: "Find", width: 110 })),
    E(ui.createCheckbox({ label: "Labels", checked: true })),
    E(ui.createSwitch({ label: "Live", checked: true })),
    E(ui.createKbd({ keys: "Mod+Shift+K" })),
  );
  spec(ctl, "Alignment: every control type on one row; the dashed box is exactly 24 px tall", mixed, {
    cls: "wide",
  });
}

// ------------------------------------------------------------------ menus, dialogs, palette
const menuSec = document.getElementById("menu");
const commandRows: [string, string, string, string | null, string, boolean?][] = [
  ["run", "Run analysis", "Run", "Mod+Enter", "play"],
  ["cancel", "Cancel run", "Run", "Escape", "stop"],
  ["rerun", "Rerun with last settings", "Run", "Mod+Shift+Enter", "rerun"],
  ["open", "Open script…", "File", "Mod+O", "folder-open"],
  ["save", "Save script", "File", "Mod+S", "save"],
  ["fit", "Fit view", "View", "F", "fit"],
  ["iso", "View: isometric", "View", "1", "cube"],
  ["xy", "View: top (XY)", "View", "2", "view-top"],
  ["xz", "View: front (XZ)", "View", "3", "view-front"],
  ["yz", "View: side (YZ)", "View", "4", "view-side"],
  ["labels", "Toggle node labels", "View", "L", "labels"],
  ["shot", "Export viewport PNG", "Export", null, "camera"],
  ["csv", "Export table as CSV", "Export", "Mod+E", "download"],
  ["find", "Find node or element by tag", "Model", "Mod+F", "search"],
  ["checks", "Show model checks", "Model", null, "warning"],
  ["modes", "Compute modes", "Model", null, "modes"],
  ["theme", "Toggle light and dark theme", "Preferences", null, "contrast"],
  ["units", "Set units…", "Preferences", null, "ruler"],
  ["keys", "Keyboard shortcuts", "Help", "?", "keyboard"],
  ["debug", "Show state inspector", "Help", null, "bug", true],
];
const commands = commandRows.map(([id, title, group, shortcut, icon, disabled]) => ({
  id,
  title,
  group,
  shortcut,
  icon,
  disabled,
}));
const palette = ui.createCommandPalette({
  commands,
  recent: ["run", "fit"],
  onRun: (c) =>
    ui.showToast({ tone: "info", title: c.title, message: `Command "${c.id}" ran from the palette.` }),
});
window.palette = palette;
ui.bindShortcuts(window, [{ keys: "Mod+K", run: () => palette.open(), allowInInputs: true }]);
{
  const items = [
    { id: "sel", label: "Select in viewport", icon: "pointer" },
    { id: "zoom", label: "Zoom to selection", icon: "fit", shortcut: "F" },
    { type: "separator" },
    { id: "labels", label: "Node labels", checked: true, shortcut: "L" },
    { id: "elabels", label: "Element labels", checked: false },
    { type: "separator" },
    { id: "hide", label: "Hide", icon: "eye-off", shortcut: "H" },
    {
      id: "iso",
      label: "Isolate",
      icon: "isolate",
      items: [
        { id: "iso-sel", label: "Selection" },
        { id: "iso-type", label: "Same element type" },
        { id: "iso-sec", label: "Same section" },
      ],
    },
    { id: "plot", label: "Plot history", icon: "chart", disabled: true, detail: "needs a run" },
    { type: "separator" },
    { id: "del", label: "Remove from plot", icon: "x", danger: true },
  ];
  const staticSlot = h("div", { style: { height: "300px" } });
  const m = ui.createMenu({ items });
  spec(menuSec, "Menu (static copy)", staticSlot);
  requestAnimationFrame(() => {
    m.open(staticSlot, "bottom-start", false);
    m.el.classList.add("static-pop");
    staticSlot.append(m.el);
  });
  const tipDemo = h("div", { class: "row" });
  const fakeTip = h(
    "div",
    { class: "ui-tooltip static-pop" },
    h("span", null, "Fit view"),
    ui.createKbd({ keys: "F" }).el,
  );
  tipDemo.append(E(ui.createIconButton({ icon: "fit", label: "Fit view", shortcut: "F" })), fakeTip);
  spec(
    menuSec,
    "Menu button, context menu, tooltip",
    h(
      "div",
      { class: "col" },
      row(
        "button",
        E(
          ui.createMenuButton({
            label: "Export",
            icon: "download",
            items: [
              { id: "png", label: "Viewport PNG", icon: "camera" },
              { id: "csv", label: "Table CSV", icon: "table", shortcut: "Mod+E" },
            ],
            onSelect: (it) => ui.showToast({ title: `Export ${it.label}` }),
          }),
        ),
      ),
      row(
        "context",
        h(
          "div",
          {
            tabindex: "0",
            style: { padding: "6px 10px", border: "1px dashed var(--line-strong)", color: "var(--fg-2)" },
            onContextmenu: (e) => ui.showContextMenu(e, items, (it) => ui.showToast({ title: it.label })),
          },
          "Right-click here",
        ),
      ),
      row("tooltip", tipDemo),
    ),
  );
  const dialog = ui.createDialog({
    title: "Discard unsaved edits?",
    body: h(
      "div",
      null,
      h("p", null, "dynamiccpu.tcl has 3 unsaved edits. Running now uses the file on disk."),
      E(ui.createCheckbox({ label: "Don't ask again this session" })),
    ),
    actions: [{ label: "Keep editing" }, { label: "Discard and run", variant: "danger", autofocus: true }],
  });
  const dialogWithSelect = ui.createDialog({
    title: "Compute modes",
    width: 380,
    body: h(
      "div",
      { class: "col" },
      row("Modes", E(ui.createNumberField({ value: 6, min: 1, max: 50, width: 80 }))),
      row(
        "Solver",
        E(
          ui.createSelect({
            options: [
              { value: "g", label: "genBandArpack" },
              { value: "f", label: "fullGenLapack" },
            ],
            value: "g",
            width: 160,
          }),
        ),
      ),
    ),
    actions: [{ label: "Cancel" }, { label: "Compute", variant: "primary", icon: "play", autofocus: true }],
  });
  spec(
    menuSec,
    "Dialog, palette, toast (open the real ones)",
    h(
      "div",
      { class: "col" },
      row(
        null,
        E(ui.createButton({ label: "Open dialog", onClick: () => dialog.open() })),
        E(ui.createButton({ label: "Dialog with fields", onClick: () => dialogWithSelect.open() })),
        E(
          ui.createButton({
            label: "Command palette",
            icon: "command",
            shortcut: "Mod+K",
            onClick: () => palette.open(),
          }),
        ),
      ),
      row(
        null,
        E(
          ui.createButton({
            label: "Toast: completed",
            onClick: () =>
              ui.showToast({
                tone: "completed",
                title: "Run completed",
                message: "1,000 steps in 26.2 s · 14 analyze calls",
                action: { label: "Show results" },
              }),
          }),
        ),
        E(
          ui.createButton({
            label: "Toast: failed",
            onClick: () =>
              ui.showToast({
                tone: "failed",
                title: "analyze #3 failed at step 213",
                message: "Newton did not converge (rc -3). Results after t = 2.13 s are partial.",
              }),
          }),
        ),
        E(
          ui.createButton({
            label: "Toast: running",
            onClick: () => ui.showToast({ tone: "running", title: "Computing 6 modes…", timeout: 3000 }),
          }),
        ),
      ),
    ),
  );
  // A static palette and dialog for review.
  const pslot = h("div", { style: { height: "420px", position: "relative" } });
  spec(menuSec, 'Command palette (static copy, query "vi")', pslot, { cls: "wide" });
  const pal2 = ui.createCommandPalette({ commands, recent: [] });
  pal2.el.setAttribute("open", "");
  pal2.el.style.position = "static";
  pal2.el.style.margin = "16px auto";
  pal2.el.style.display = "flex";
  pslot.append(pal2.el);
  requestAnimationFrame(() => {
    const inp = pal2.el.querySelector("input");
    inp.value = "vi";
    inp.dispatchEvent(new Event("input"));
    inp.blur();
  });
  const dslot = h("div", { style: { padding: "16px", background: "var(--scrim)" } });
  const d2 = ui.createDialog({
    title: "Discard unsaved edits?",
    width: 420,
    body: h("p", null, "dynamiccpu.tcl has 3 unsaved edits. Running now uses the file on disk."),
    actions: [{ label: "Keep editing" }, { label: "Discard and run", variant: "danger" }],
  });
  d2.el.setAttribute("open", "");
  d2.el.style.position = "static";
  d2.el.style.margin = "0 auto";
  dslot.append(d2.el);
  spec(menuSec, "Dialog (static copy)", dslot);
}

// ------------------------------------------------------------------ data
const dat = document.getElementById("dat");
let bigTree, bigGrid;
{
  const roots = modelTree();
  const hidden = new Set(["type-Truss"]);
  const countEl = h("span", null);
  bigTree = ui.createTree({
    roots,
    expanded: ["elements", "type-DispBeamColumn3d", "type-ShellMITC4", "type-Truss", "type-ElasticBeam3d"],
    trailing: (n) => [
      {
        id: "vis",
        icon: hidden.has(n.id) ? "eye-off" : "eye",
        label: hidden.has(n.id) ? "Show" : "Hide",
        always: hidden.has(n.id),
      },
    ],
    onAction: (id, n) => {
      hidden.has(n.id) ? hidden.delete(n.id) : hidden.add(n.id);
      bigTree.refresh();
    },
    onSelect: (ids) => (countEl.textContent = `${ui.formatInt(ids.length)} selected`),
  });
  const find = ui.createSearchField({
    placeholder: "Reveal element by tag",
    width: 200,
    onChange: (v) => {
      const ok = bigTree.reveal(`e${v.trim()}`);
      find.update({ count: ok ? "found" : "no match" });
      if (ok) bigTree.select([`e${v.trim()}`]);
    },
  });
  const body = spec(
    dat,
    "Tree: 50,350 visible rows of 77,600",
    h(
      "div",
      { style: { display: "flex", flexDirection: "column", height: "100%" } },
      h("div", { class: "row", style: { padding: "6px", flex: "none" } }, find.el, countEl),
      bigTree.el,
    ),
    { cls: "flush", h: 420, right: h("span", null, `${ui.formatInt(bigTree.visibleCount())} rows`) },
  );
  const rows = nodeRows(100000);
  const fmt = ui.fixedFormatter({ digits: 4, ref: 0.0874 });
  const selInfo = h("span");
  bigGrid = ui.createDataGrid({
    rows,
    rowKey: (r) => r.tag,
    label: "Nodes",
    columns: [
      { key: "tag", title: "Node", width: 72, numeric: "int" },
      { key: "type", title: "Element type", width: 140 },
      { key: "x", title: "x", unit: "m", width: 72, numeric: true },
      { key: "y", title: "y", unit: "m", width: 72, numeric: true },
      { key: "z", title: "z", unit: "m", width: 72, numeric: true },
      { key: "ux", title: "ux", unit: "m", width: 92, numeric: true, format: fmt },
      { key: "uy", title: "uy", unit: "m", width: 92, numeric: true, format: fmt },
      { key: "uz", title: "uz", unit: "m", width: 92, numeric: true, format: fmt },
      {
        key: "mag",
        title: "|u|",
        unit: "m",
        width: 92,
        numeric: true,
        format: (v) => ui.formatNumber(v, { digits: 5 }),
      },
    ],
    onSelect: (keys) => (selInfo.textContent = `${ui.formatInt(keys.length)} selected`),
  });
  const jump = ui.createSearchField({
    placeholder: "Scroll to node",
    width: 160,
    onChange: (v) => bigGrid.scrollToRow(Number(v)) && bigGrid.select([Number(v)]),
  });
  const csvBtn = ui.createButton({
    label: "CSV",
    icon: "download",
    size: "sm",
    onClick: () =>
      ui.download(
        "nodes.csv",
        ui.toCSV(rows.slice(0, 1000), [
          { key: "tag", title: "node" },
          { key: "ux" },
          { key: "uy" },
          { key: "uz" },
        ]),
      ),
  });
  spec(
    dat,
    "DataGrid: 100,000 rows, sort, resize, Shift/Ctrl select, Ctrl+C",
    h(
      "div",
      { style: { display: "flex", flexDirection: "column", height: "100%" } },
      h("div", { class: "row", style: { padding: "6px", flex: "none" } }, jump.el, csvBtn.el, selInfo),
      bigGrid.el,
    ),
    { cls: "flush", h: 420 },
  );

  const props = ui.createPropertyGrid({
    sections: [
      {
        id: "n",
        title: "Node 1656",
        columns: ["x", "y", "z"],
        rows: [
          { label: "Coordinates", value: [10, 10, 45], unit: "m" },
          { label: "Displacement", value: [0.019897, 0.008126, -0.003912], unit: "m" },
          { label: "Peak", value: [0.08743, 0.03257, -1.412e-5], unit: "m" },
          { label: "Reaction", value: [null, null, null], unit: "kN" },
        ],
      },
      {
        id: "e",
        title: "Element 4068",
        rows: [
          { label: "Type", value: "DispBeamColumn3d", kind: "tag" },
          { label: "Nodes", value: "1655  1656", kind: "mono" },
          { label: "Length", value: 3.75, unit: "m" },
          { label: "Section", value: "1 · Fiber (48 fibers)" },
          { label: "Integration", value: "Lobatto, 5 points" },
          { label: "Status", value: "yielded at t 4.215 s", tone: "warning" },
        ],
      },
      {
        id: "edit",
        title: "Editable",
        rows: [
          { label: "Scale", value: 37.8, edit: { type: "number", step: 0.1, min: 0 } },
          { label: "Time step", value: 0.005, unit: "s", edit: { type: "number", step: 0.001, min: 0 } },
          {
            label: "Component",
            value: "mag",
            edit: {
              type: "select",
              options: [
                { value: "mag", label: "|u|" },
                { value: "ux", label: "ux" },
              ],
            },
          },
          { label: "Label", value: "Roof corner", edit: { type: "text" } },
        ],
      },
      { id: "c", title: "Collapsed section", collapsed: true, rows: [{ label: "x", value: 1 }] },
    ],
  });
  spec(dat, "PropertyGrid: click a value to copy it", props.el, { cls: "flush", h: 420 });
  const log = ui.createVirtualList({
    count: LOG.length,
    rowHeight: 18,
    createRow: () => h("div", { class: "log-row" }, h("span", { class: "t" }), h("span", { class: "m" })),
    renderRow: (r, i) => {
      const [lvl, text] = LOG[i];
      r.className = `log-row ${lvl}`;
      r.firstChild.textContent = (i * 0.01).toFixed(2);
      r.lastChild.textContent = text;
    },
  });
  spec(dat, "VirtualList: 20,003-line log", log.el, { cls: "flush", h: 420 });
}

// ------------------------------------------------------------------ feedback
const fb = document.getElementById("fb");
{
  spec(
    fb,
    "ProgressBar",
    h(
      "div",
      { class: "col", style: { gap: "14px" } },
      E(
        ui.createProgressBar({
          value: 0.412,
          label: "analyze #2 · Transient · Newton",
          detail: "step 412 of 1,000 · 38.2 steps/s · 15 s left",
        }),
      ),
      E(ui.createProgressBar({ value: null, label: "Opening model…", detail: "27,220 nodes read" })),
      E(
        ui.createProgressBar({
          value: 1,
          tone: "completed",
          label: "Completed",
          detail: "1,000 steps in 26.2 s",
        }),
      ),
      E(
        ui.createProgressBar({
          value: 0.213,
          tone: "failed",
          label: "Failed at step 213",
          detail: "rc -3 · results partial",
        }),
      ),
      E(
        ui.createProgressBar({
          value: 0.58,
          tone: "cancelled",
          label: "Cancelled at step 580",
          detail: "results partial",
        }),
      ),
      E(ui.createProgressBar({ value: 0.7, size: "sm" })),
    ),
  );
  const st = ["running", "completed", "failed", "cancelled", "warning", "info", "pending"];
  spec(
    fb,
    "Tag, Badge, Spinner, Kbd",
    h(
      "div",
      { class: "col" },
      row(
        "status",
        st.slice(0, 4).map((s) => E(ui.createTag({ status: s }))),
      ),
      row(
        "",
        st.slice(4).map((s) => E(ui.createTag({ status: s }))),
        E(ui.createTag({ status: "cancelled", text: "Cancelled · partial" })),
      ),
      row(
        "text",
        E(ui.createTag({ status: "neutral", text: "DispBeamColumn3d" })),
        E(ui.createTag({ status: "failed", text: "rc -3" })),
      ),
      row(
        "badge",
        ["3", "128", "27,220"].map((t) => E(ui.createBadge({ text: t }))),
        E(ui.createBadge({ text: "2", tone: "failed" })),
        E(ui.createBadge({ text: "New", tone: "accent" })),
        E(ui.createBadge({ text: "4", tone: "warning" })),
      ),
      row("spinner", E(ui.createSpinner({ size: 12 })), E(ui.createSpinner({ size: 16 }))),
      row(
        "kbd",
        E(ui.createKbd({ keys: "Mod+K" })),
        E(ui.createKbd({ keys: "Mod+Shift+Enter" })),
        E(ui.createKbd({ keys: "Space" })),
        E(ui.createKbd({ keys: "?" })),
        E(ui.createKbd({ keys: "ArrowLeft" })),
      ),
    ),
  );
  const engine = `strut: error in "analyze 1000 0.01": analysis failed at step 213
WARNING: CTestNormDispIncr::test() - failed to converge
after: 25 iterations  current Norm: 0.000412 (max: 1e-08, Norm deltaR: 3.18)
NewtonRaphson::solveCurrentStep() -the ConvergenceTest object failed in test()
DirectIntegrationAnalysis::analyze() - the Algorithm failed at time 2.13
OpenSees > analyze failed, returned: -3 error flag
    while executing
"analyze 1000 0.01"
    (file "dynamiccpu.tcl" line 412)`;
  spec(
    fb,
    "Banner: inline errors with engine text",
    h(
      "div",
      { class: "col" },
      E(
        ui.createBanner({
          tone: "failed",
          title: "analyze #3 failed at step 213 (t 2.13 s)",
          message:
            "Newton did not converge. Frames after t 2.13 s are missing; earlier frames are shown as partial.",
          details: engine,
          open: true,
          actions: [{ label: "Go to line 412", icon: "code" }],
        }),
      ),
      E(
        ui.createBanner({
          tone: "warning",
          title: "3 free nodes",
          message: "Nodes 4417, 4418 and 9002 connect to no element.",
          actions: [{ label: "Select" }],
          onDismiss: () => {},
        }),
      ),
      E(
        ui.createBanner({
          tone: "cancelled",
          title: "Run cancelled at step 580",
          message: "Results up to t 5.80 s are partial.",
        }),
      ),
    ),
    { cls: "wide" },
  );
  spec(
    fb,
    "EmptyState: empty",
    E(
      ui.createEmptyState({
        icon: "chart",
        title: "No node selected",
        help: "Click a node in the viewport or the model tree to plot its history.",
        action: { label: "Select node by tag", icon: "search", shortcut: "Mod+F" },
      }),
    ),
    { h: 220 },
  );
  spec(
    fb,
    "EmptyState: error",
    E(
      ui.createEmptyState({
        icon: "error",
        tone: "failed",
        title: "Could not open model",
        help: 'The script stopped before its first analyze: invalid command name "fixZ" (line 88).',
        action: { label: "Open script at line 88", icon: "code" },
      }),
    ),
    { h: 220 },
  );
  spec(
    fb,
    "EmptyState: not available",
    E(
      ui.createEmptyState({
        icon: "unavailable",
        title: "Reactions are not available",
        help: "This engine build does not report reactions yet.",
      }),
    ),
    { h: 220 },
  );
  spec(fb, "Skeleton (loading)", E(ui.createSkeleton({ rows: 7 })), { cls: "flush", h: 220 });
  const ts = h("div", { class: "kit-toast-static col" });
  for (const [tone, title, message] of [
    ["completed", "Run completed", "1,000 steps in 26.2 s · 14 analyze calls"],
    ["failed", "analyze #3 failed at step 213", "Newton did not converge (rc -3)."],
    ["running", "Computing 6 modes…", null],
  ]) {
    const t = ui.showToast({
      tone,
      title,
      message,
      timeout: 0,
      action: tone === "completed" ? { label: "Open" } : null,
    });
    ts.append(t.el);
  }
  spec(fb, "Toast (static copies)", ts);
}

// ------------------------------------------------------------------ timeline and chart
const viz = document.getElementById("viz");
let bigChart;
{
  const tlRead = h("span", { class: "ui-muted" }, "hover the track");
  const tl = ui.createTimeline({
    start: 0,
    end: 30,
    value: 8.42,
    unit: "s",
    buffered: [
      [0, 14.5],
      [17, 19.2],
    ],
    liveAt: 21.3,
    segments: [
      { start: 0, end: 1, label: "#1 gravity · 10 steps", tone: "completed" },
      { start: 1, end: 11, label: "#2 transient · 1,000 steps", tone: "completed" },
      { start: 11, end: 13.4, label: "#3 failed at step 213", tone: "failed" },
      { start: 13.4, end: 21.3, label: "#4 transient (running)", tone: "running" },
    ],
    markers: [{ at: 13.4, tone: "failed", label: "rc -3" }],
    onHover: (t) =>
      (tlRead.textContent = t == null ? "hover the track" : `hover ${ui.formatNumber(t, { digits: 4 })} s`),
    onInput: (t) => (tlRead.textContent = `scrub ${ui.formatNumber(t, { digits: 4 })} s`),
  });
  const tl2 = ui.createTimeline({
    start: 0,
    end: 2.48e-3,
    value: 1.1e-3,
    unit: "s",
    buffered: [[0, 2.48e-3]],
  });
  spec(
    viz,
    "Timeline: segments per analyze call, buffered range, live edge, markers",
    h("div", { class: "col", style: { gap: "18px", paddingTop: "18px" } }, tl.el, tl2.el, tlRead),
    { cls: "wide" },
  );

  const series = histories(8, 4000);
  const curRead = h("span", { class: "ui-muted" });
  bigChart = ui.createChart({
    series,
    xLabel: "t",
    xUnit: "s",
    yLabel: "Displacement",
    yUnit: "m",
    cursor: 5,
    onCursor: (x, phase) =>
      (curRead.textContent = `cursor ${ui.formatNumber(x, { digits: 5 })} s (${phase})`),
  });
  let anim = false;
  const playBtn = ui.createButton({
    label: "Animate cursor",
    icon: "play",
    size: "sm",
    onClick: () => {
      anim = !anim;
      playBtn.update({ label: anim ? "Stop" : "Animate cursor", icon: anim ? "pause" : "play" });
    },
  });
  let cx = 5;
  const step = () => {
    if (anim) {
      cx = (cx + 1 / 60) % 20;
      bigChart.setCursor(cx);
    }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  const pngBtn = ui.createButton({
    label: "PNG",
    icon: "camera",
    size: "sm",
    onClick: () => bigChart.exportPNG("history.png"),
  });
  const resetBtn = ui.createButton({
    label: "Reset zoom",
    size: "sm",
    variant: "quiet",
    onClick: () => bigChart.resetView(),
  });
  spec(
    viz,
    "Chart: 8 series × 4,000 points",
    h(
      "div",
      { style: { display: "flex", flexDirection: "column", height: "100%" } },
      h(
        "div",
        { class: "row", style: { padding: "6px", flex: "none" } },
        playBtn.el,
        pngBtn.el,
        resetBtn.el,
        curRead,
      ),
      bigChart.el,
    ),
    { cls: "wide flush", h: 380 },
  );
}

// ------------------------------------------------------------------ bench
const benchOut = h("div", { class: "bench" }, "not run");
spec(
  document.getElementById("benchgrid"),
  "Measurements",
  h(
    "div",
    { class: "col", style: { alignItems: "flex-start" } },
    E(
      ui.createButton({
        label: "Run bench",
        icon: "play",
        onClick: async () => (benchOut.textContent = JSON.stringify(await kitBench(), null, 1)),
      }),
    ),
    benchOut,
  ),
  { cls: "wide" },
);

const frame = () => new Promise((r) => requestAnimationFrame(r));
async function scrollBench(scroller, steps = 120) {
  // Synchronous cost: set scrollTop, dispatch scroll, force style+layout.
  const max = scroller.scrollHeight - scroller.clientHeight;
  const sync = [];
  for (let i = 0; i < steps; i++) {
    const t0 = performance.now();
    scroller.scrollTop = (max * i) / steps;
    scroller.dispatchEvent(new Event("scroll"));
    scroller.getBoundingClientRect();
    void scroller.lastChild?.offsetHeight;
    document.body.offsetHeight;
    sync.push(performance.now() - t0);
  }
  // Frame cost: big jumps every animation frame.
  const intervals = [];
  let last = performance.now();
  for (let i = 0; i < 90; i++) {
    scroller.scrollTop = Math.random() * max;
    await frame();
    const now = performance.now();
    intervals.push(now - last);
    last = now;
  }
  sync.sort((a, b) => a - b);
  intervals.sort((a, b) => a - b);
  const q = (a, f) => +a[Math.floor(a.length * f)].toFixed(2);
  return {
    rows: Math.round(scroller.scrollHeight / 24),
    syncMedianMs: q(sync, 0.5),
    syncP95Ms: q(sync, 0.95),
    frameMedianMs: q(intervals, 0.5),
    frameP95Ms: q(intervals, 0.95),
  };
}
async function kitBench() {
  document.getElementById("data").scrollIntoView();
  await frame();
  const tree = await scrollBench(bigTree.el);
  const grid = await scrollBench(bigGrid.el.querySelector(".ui-grid-body"));
  // Chart: overlay (cursor) redraw and base redraw.
  document.getElementById("time").scrollIntoView();
  await frame();
  await frame();
  const N = 600;
  let t0 = performance.now();
  for (let i = 0; i < N; i++) {
    bigChart.update({ cursor: (i / N) * 20 });
    bigChart._drawOverlayNow();
  }
  const overlay = (performance.now() - t0) / N;
  t0 = performance.now();
  for (let i = 0; i < 30; i++) bigChart._drawBaseNow();
  const base = (performance.now() - t0) / 30;
  // Cursor at display rate: frame intervals while moving the cursor every frame.
  const iv = [];
  let last = performance.now();
  for (let i = 0; i < 120; i++) {
    bigChart.setCursor((i / 120) * 20);
    await frame();
    const now = performance.now();
    iv.push(now - last);
    last = now;
  }
  iv.sort((a, b) => a - b);
  // Sort 100k rows by |u|.
  const hc = [...bigGrid.el.querySelectorAll(".ui-grid-hcell")].find((c) => c.textContent.startsWith("|u|"));
  t0 = performance.now();
  hc.click();
  const sortMs = performance.now() - t0;
  // Tree expand all (77k rows).
  t0 = performance.now();
  bigTree.expandAll();
  const expandMs = performance.now() - t0;
  return {
    tree,
    grid,
    chart: {
      series: 8,
      points: 4000,
      overlayRedrawMs: +overlay.toFixed(3),
      baseRedrawMs: +base.toFixed(2),
      cursorFrameMedianMs: +iv[60].toFixed(2),
      cursorFrameP95Ms: +iv[114].toFixed(2),
    },
    gridSort100kMs: +sortMs.toFixed(1),
    treeExpandAllMs: +expandMs.toFixed(1),
    treeRowsAfterExpand: bigTree.visibleCount(),
  };
}
window.kitBench = kitBench;
const results = ui.h(
  "section",
  { class: "kit-sec", id: "engineering-charts" },
  ui.h("h2", null, "Engineering charts"),
);
const examples = [
  {
    mode: "diagram",
    name: "Member moment",
    xLabel: "Distance",
    yLabel: "Moment",
    x: [0, 2, 4],
    y: [4, 0, -4],
    min: [1, -1, -5],
    max: [5, 1, -2],
  },
  {
    mode: "xy",
    name: "Material response",
    xLabel: "Strain",
    yLabel: "Stress",
    x: [0, 1, 0, -1, 0],
    y: [0, 1, 2, 1, 0],
  },
  {
    mode: "profile",
    name: "Storey shear",
    xLabel: "Shear",
    yLabel: "Elevation",
    x: [1, 2, 1],
    y: [0, 3, 6],
    min: [0, 1, 0],
    max: [2, 3, 2],
  },
];
for (const { mode, xLabel, yLabel, ...series } of examples) {
  const chart = ui.createChart({ mode, xLabel, yLabel, series: [{ id: mode, ...series }], cursor: 1 });
  chart.el.style.height = "150px";
  results.append(chart.el);
}
results.append(
  ui.createSwatchLegend({
    items: [
      { id: "core", label: "Core", color: "var(--plot-1)" },
      { id: "outer", label: "Outer wall", color: "var(--plot-2)" },
    ],
  }).el,
);
document.querySelector("#bench").before(results);
const demo = ui.createDockMaximize({
  onClick: () => {
    results.classList.toggle("kit-expanded");
    demo.setMaximized(results.classList.contains("kit-expanded"));
  },
});
results.prepend(
  demo.el,
  ui.h(
    "p",
    null,
    [
      ui.formatUnit("moment", { force: "kN" }),
      ui.formatUnit("stress", { force: "kN", length: "m" }),
      ui.fixedFormatter({ ref: 1200 })(-2.096e-10),
      ui.formatNumber(-10.43),
    ].join(" · "),
  ),
);
const captionGrid = ui.createDataGrid({
  columns: [
    {
      key: "force",
      title: "Axial force",
      caption: "Integration point 3",
      width: 135,
      format: (v) => v ?? ui.notRecorded("Not recorded at this station"),
    },
  ],
  rows: [{ force: "12.7 kN" }, { force: null }],
});
captionGrid.el.style.height = "100px";
results.append(captionGrid.el);
window.kitReady = true;
