import { expect, test, type Page } from "@playwright/test";
import type { Geometry } from "../src/contract.js";
import { modelHealth, propertyProblems } from "../src/features/browser/health.js";
import {
  cleanNorms,
  convergenceRate,
  diagnose,
  mergeMonitor,
  mergeMotion,
  normalizeMonitorEvents,
  readMonitor,
} from "../src/state/monitor.js";
import { callTarget, nextFailed } from "../src/features/console/navigate.js";

// A two-bay portal: nodes 1-2-3 at the base, 4-5-6 at the roof, a floating stub 7-8, a node 9
// coincident with 5 but untied, a free node 10, and a very short member 11-12 off node 6.
function portal(): Geometry {
  const pts: Record<number, number[]> = {
    1: [0, 0, 0],
    2: [5, 0, 0],
    3: [10, 0, 0],
    4: [0, 0, 3],
    5: [5, 0, 3],
    6: [10, 0, 3],
    7: [20, 0, 0],
    8: [20, 0, 3],
    9: [5, 0, 3],
    10: [30, 0, 0],
    11: [10, 0, 3.001],
  };
  const nodeIds = Object.keys(pts).map(Number);
  return {
    ndm: 3,
    nodeIds,
    coords: nodeIds.flatMap((t) => pts[t]),
    elements: [
      { id: 1, type: "elasticBeamColumn", nodes: [1, 4], material: null, section: "1" },
      { id: 2, type: "elasticBeamColumn", nodes: [2, 5], section: "1" },
      { id: 3, type: "elasticBeamColumn", nodes: [3, 6], section: "1" },
      { id: 4, type: "elasticBeamColumn", nodes: [4, 5], section: "1" },
      { id: 5, type: "elasticBeamColumn", nodes: [5, 6], section: "1" },
      { id: 6, type: "elasticBeamColumn", nodes: [7, 8], section: "1" },
      { id: 7, type: "elasticBeamColumn", nodes: [9, 4], section: "1" },
      { id: 8, type: "elasticBeamColumn", nodes: [6, 11], section: "1" },
    ],
    fixed: [
      { node: 1, dofs: [1, 2, 3, 4, 5, 6] },
      { node: 2, dofs: [1, 2, 3, 4, 5, 6] },
      { node: 3, dofs: [1, 2, 3, 4, 5, 6] },
    ],
    masses: { nodes: [4, 5, 6], values: [1, 0, 0, 2, 0, 0, 1, 0, 1] },
    constraints: [{ type: "equalDOF", retained: 4, constrained: [6] }],
  };
}

test("model health finds connectivity, geometry, load path, mass and constraint problems", () => {
  const g = portal();
  const r = modelHealth(g, {
    ndf: 6,
    verticalAxis: 2,
    levels: [
      { id: "base", name: "Base", z: 0, nodes: [1, 2, 3] },
      { id: "roof", name: "Roof", z: 3, nodes: [4, 5, 6] },
    ],
  });
  const byId = new Map(r.items.map((i) => [i.id, i]));
  expect(byId.get("connectivity:free-node")?.nodes).toEqual([10]);
  expect(byId.get("geometry:coincident")?.nodes?.sort()).toEqual([5, 9]);
  expect(byId.get("geometry:short")?.elements).toEqual([8]);
  expect(byId.get("loadpath:floating")?.level).toBe("error");
  // The stub 7-8 reaches no support; node 9 joins node 4 through element 7.
  expect(byId.get("loadpath:floating")?.nodes?.sort((a, b) => a - b)).toEqual([7, 8]);
  expect(byId.get("connectivity:parts")?.level).toBe("warn");
  expect(byId.get("mass:direction")?.title).toBe("No mass in Y");
  expect(r.tributary?.map((t) => [t.name, Math.round(t.share * 100)])).toEqual([
    ["Base", 0],
    ["Roof", 100],
  ]);
  expect(r.counts.error).toBeGreaterThan(0);
  expect(r.categories.map((c) => c.id)).toContain("loadpath");
});

test("model health checks restraints, constraints, properties and equilibrium", () => {
  const g = portal();
  g.fixed = [{ node: 1, dofs: [1, 3] }];
  g.constraints = [
    { type: "equalDOF", retained: 4, constrained: [5] },
    { type: "equalDOF", retained: 5, constrained: [6] },
    { type: "equalDOF", retained: 6, constrained: [5, 99] },
  ];
  const r = modelHealth(g, {
    ndf: 6,
    verticalAxis: 2,
    properties: {
      materials: [{ tag: "1", type: "Steel02", Fy: 345, E0: -1, b: 1.2 }],
      sections: [{ tag: "1", type: "Elastic", E: 200000, A: 0, Iz: 1 }],
      transforms: [],
    },
    reactions: { nodes: [1], times: [0, 1], fx: [0, 0.1], fy: [0, 0], fz: [0, 9.80665 * 0.5] },
    lengthUnit: "m",
  });
  const ids = r.items.map((i) => i.id);
  expect(ids).toContain("restraints:direction");
  expect(r.items.find((i) => i.id === "restraints:direction")?.title).toContain("Y");
  expect(ids).toContain("constraints:missing");
  expect(ids).toContain("constraints:multiple");
  expect(ids).toContain("constraints:chained");
  expect(r.items.find((i) => i.id === "properties:sections:1:A")?.elements?.length).toBe(8);
  expect(ids).toContain("properties:materials:1:E0");
  expect(ids).toContain("properties:materials:1:b");
  expect(r.equilibrium?.ratio).toBeCloseTo(0.5, 6);
  expect(r.items.find((i) => i.id === "equilibrium:resultant")?.level).toBe("warn");
  expect(propertyProblems({ tag: "1", type: "Steel01", Fy: 400, E0: 2000 })[0].key).toBe("yield-strain");
});

test("monitor payloads drop padding and merge across events", () => {
  expect(cleanNorms([1, 0.1, 0.001, 0, 0, 0], null)).toEqual([1, 0.1, 0.001]);
  expect(cleanNorms([1, 0.1, 0.001, 0, 0, 0], 2)).toEqual([1, 0.1]);
  expect(readMonitor({})).toBeNull();
  const a = readMonitor({
    algorithm: "Newton",
    test: "NormDispIncr",
    tolerance: 1e-8,
    iterations: 3,
    norms: [1e-2, 1e-5, 1e-11, 0, 0],
    steps: [{ step: 1, time: 0.01, iterations: 3, norms: [1e-2, 1e-5, 1e-11], rc: 0 }],
    motion: { axis: 0, times: [0, 0.01, "x"], values: [0, 1] },
  });
  expect(a?.norms).toEqual([1e-2, 1e-5, 1e-11]);
  expect(a?.motion).toEqual({ axis: 0, times: [0, 0.01], values: [0, 1] });
  const b = readMonitor({
    iterations: 2,
    norms: [1, 0.1],
    steps: [{ step: 2, time: 0.02, iterations: 2, norms: [1, 0.1], rc: 0 }],
    motion: { axis: 0, times: [0.01, 0.02], values: [1.5, 2] },
  });
  const m = mergeMonitor(a, b);
  expect(m?.algorithm).toBe("Newton");
  expect(m?.steps.map((s) => s.step)).toEqual([1, 2]);
  expect(m?.motion).toEqual({ axis: 0, times: [0, 0.01, 0.02], values: [0, 1.5, 2] });
  expect(mergeMotion(m?.motion, { axis: 0, times: [0.02], values: [2] })).toBe(m?.motion);
  const [event] = normalizeMonitorEvents([{ kind: "analyze", monitor: { junk: 1 } }]);
  expect("monitor" in event).toBe(false);
});

test("convergence rates and run diagnostics name failures and retries", () => {
  expect(convergenceRate([1e-1, 1e-3, 1e-7]).kind).toBe("quadratic");
  expect(convergenceRate([1, 0.1, 0.01, 0.001]).kind).toBe("linear");
  expect(convergenceRate([1, 0.95, 0.93, 0.92, 0.91]).kind).toBe("stagnating");
  expect(convergenceRate([1, 0.5, 2, 8]).kind).toBe("diverging");
  const monitor = (norms: number[], algorithm = "Newton") => ({
    algorithm,
    test: "NormDispIncr",
    tolerance: 1e-8,
    iterations: norms.length,
    norms,
    steps: [],
    omittedSteps: 0,
    motion: null,
    motions: [],
  });
  const call = (n: number, rc: number, norms: number[], algorithm?: string) => ({
    call: n,
    command: "analyze 1 0.01",
    rc,
    startTime: 0,
    endTime: n * 0.01,
    firstFrame: n - 1,
    endFrame: n,
    monitor: monitor(norms, algorithm),
  });
  const d = diagnose([
    call(1, 0, [1e-1, 1e-3, 1e-7, 1e-14]),
    call(2, -3, [1, 0.9, 0.85, 0.84, 0.83]),
    call(3, 0, [1, 0.1, 0.01, 0.001, 1e-9], "ModifiedNewton"),
    call(4, -3, [1, 2, 4, 8]),
  ]);
  expect(d.failed.map((a) => a.call.call)).toEqual([2, 4]);
  expect(d.retries).toBe(1);
  expect(d.recovered).toBe(1);
  expect(d.findings[0]).toMatchObject({ level: "error", call: 4 });
  expect(d.findings[0].title).toContain("diverging");
  expect(d.findings.some((f) => f.title.includes("recovered on retry"))).toBe(true);
  expect(d.maxIterations).toBe(5);
});

test("failed calls navigate to the last state they committed", () => {
  const run = {
    status: "completed",
    firstFrame: 0,
    count: 10,
    calls: [
      { call: 1, rc: 0, firstFrame: 0, endFrame: 6 },
      { call: 2, rc: -3, firstFrame: 6, endFrame: 6 },
      { call: 3, rc: -3, firstFrame: 6, endFrame: 9 },
      { call: 4, rc: 0, firstFrame: 9, endFrame: 10 },
    ],
  };
  expect(callTarget(run, run.calls[0])).toEqual({ frame: 0, note: null });
  expect(callTarget(run, run.calls[1]).frame).toBe(5);
  expect(callTarget(run, run.calls[2]).frame).toBe(8);
  expect(callTarget({ ...run, firstFrame: 7 }, run.calls[1])).toMatchObject({ frame: null });
  expect(nextFailed(run.calls, null)?.call).toBe(2);
  expect(nextFailed(run.calls, 2)?.call).toBe(3);
  expect(nextFailed(run.calls, 3)?.call).toBe(2);
  expect(nextFailed(run.calls, 3, -1)?.call).toBe(2);
});

// ---- Browser: a fake-engine run whose events are replaced with monitored calls.
const MONITORED = [
  { kind: "model", nodes: 6, elements: 5, firstFrame: 0 },
  { kind: "analyze-start", call: 1, command: "analyze 2 0.01", steps: 2 },
  {
    kind: "analyze",
    call: 1,
    command: "analyze 2 0.01",
    rc: 0,
    time: 0.02,
    frames: 2,
    monitor: {
      algorithm: "Newton",
      test: "NormDispIncr",
      tolerance: 1e-8,
      iterations: 3,
      norms: [1e-2, 1e-5, 1e-11, 0, 0, 0],
      steps: [{ step: 2, time: 0.02, iterations: 3, norms: [1e-2, 1e-5, 1e-11], rc: 0 }],
      motion: { axis: 0, times: [0, 0.02], values: [0, 0.5] },
    },
  },
  { kind: "analyze-start", call: 2, command: "analyze 1 0.01", steps: 1 },
  {
    kind: "analyze",
    call: 2,
    command: "analyze 1 0.01",
    rc: -3,
    time: 0.02,
    frames: 2,
    monitor: {
      algorithm: "Newton",
      test: "NormDispIncr",
      tolerance: 1e-8,
      iterations: 10,
      norms: [1e-2, 9e-3, 8.5e-3, 8.2e-3, 8e-3, 7.9e-3, 7.8e-3, 7.7e-3, 7.6e-3, 7.5e-3],
      steps: [],
    },
  },
  { kind: "analyze-start", call: 3, command: "analyze 1 0.005", steps: 1 },
  {
    kind: "analyze",
    call: 3,
    command: "analyze 1 0.005",
    rc: 0,
    time: 0.025,
    frames: 3,
    monitor: {
      algorithm: "ModifiedNewton",
      test: "NormDispIncr",
      tolerance: 1e-6,
      iterations: 6,
      norms: [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7],
      steps: [{ step: 3, time: 0.025, iterations: 6, norms: [], rc: 0 }],
      motion: { axis: 0, times: [0.02, 0.025], values: [0.5, 0.8] },
    },
  },
  { kind: "status", status: "completed", exitCode: 0, wallMs: 50 },
].map((e, i) => ({ seq: i + 1, ms: i * 5, ...e }));

async function monitoredRun(page: Page) {
  await page.route("**/api/runs/*/events?since=*", (route) => {
    const since = Number(new URL(route.request().url()).searchParams.get("since"));
    return route.fulfill({
      json: {
        status: "completed",
        next: MONITORED.length,
        events: since ? [] : MONITORED,
      },
    });
  });
  await page.route("**/api/runs/*/frames/meta?since=*", (route) =>
    route.fulfill({
      json: {
        next: 3,
        firstFrame: 0,
        count: 3,
        times: [0.01, 0.02, 0.025],
        peaks: [0, 0, 0],
        status: "completed",
      },
    }),
  );
  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  await page.locator(".run-split-main").click();
  await expect(page.locator(".con-head")).toContainText("Completed with failed calls");
}

test("the analysis monitor shows convergence, retries and the input motion", async ({ page }) => {
  await monitoredRun(page);
  await page.evaluate(() => window.__gui!.app.runCommand("console.monitor"));
  const mon = page.locator(".con-mon");
  await expect(mon.locator(".con-mon-summary")).toContainText("ModifiedNewton");
  await expect(mon.locator(".con-mon-summary")).toContainText("1 · 1 recovered");
  await expect(mon.locator(".con-mon-summary")).toContainText("Retries");
  await expect(mon.locator(".con-mon-findings")).toContainText("1 of 1 failed call recovered on retry");
  await expect(mon.locator(".ui-grid-row")).toHaveCount(3);
  await expect(mon.getByText("Input motion · X")).toBeVisible();
  await expect(mon.locator(".con-mon-tile").nth(2)).toContainText("3 samples");
  // The engineering motion API serves the monitor's samples to every panel.
  const motion = await page.evaluate(() => window.__gui!.app.inputMotion());
  expect(motion).toMatchObject({ axis: 0, times: [0, 0.02, 0.025], acceleration: [0, 0.5, 0.8] });

  // Going to the failed call selects it, shows its norm history and moves the playhead to the
  // state it started from (it committed no step).
  await mon.getByRole("button", { name: "Go to #2" }).click();
  await expect(mon.locator(".con-mon-tile").first()).toContainText("Convergence · analyze #2");
  await expect(mon.locator(".con-mon-tile").first()).toContainText("stalled");
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().frame)).toBe(1);
  await page.locator(".con-toolbar").getByRole("button", { name: "Follow latest" }).click();
  await expect(mon.locator(".con-mon-tile").first()).toContainText("Convergence · analyze #3");
});

test("failed call navigation reaches a call that committed no frames", async ({ page }) => {
  await monitoredRun(page);
  await page.locator(".con-banner").getByRole("button", { name: "Go to analyze #2" }).click();
  await expect(page.getByRole("radio", { name: /^Calls/ })).toBeChecked();
  await expect(page.locator(".con-calls .ui-grid-row.con-call-failed")).toHaveCount(1);
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().frame)).toBe(1);
  await expect(page.getByText("analyze #2 committed no step")).toBeVisible();
  await page.getByRole("button", { name: "Next failed call" }).click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().frame)).toBe(1);
});

test("the model health panel summarises preflight checks and locates findings", async ({ page }) => {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  const panel = page.locator(".browser-checks");
  await expect(panel.locator(".browser-health-summary")).toContainText("Model health");
  await expect(panel.locator(".browser-health-head")).not.toHaveText("checking…");
  if (!(await panel.evaluate((el: HTMLDetailsElement) => el.open))) await panel.locator("summary").click();
  await expect(panel.locator(".browser-health-cat").first()).toBeVisible();
  const passed = panel.locator(".browser-health-passed");
  if (await passed.count()) {
    await passed.click();
    await expect(panel.locator('.browser-health-item[data-level="ok"]').first()).toBeVisible();
  }
  const target = panel.locator(".browser-health-item.is-locatable").first();
  await target.click();
  await expect
    .poll(() =>
      page.evaluate(() => {
        const s = window.__gui!.app.getState();
        return s.selection.nodes.size + s.selection.elements.size;
      }),
    )
    .toBeGreaterThan(0);
  // A category chip filters the list to that category.
  const chip = panel.locator(".browser-health-cat").first();
  await chip.click();
  await expect(chip).toHaveAttribute("aria-pressed", "true");
  await expect(panel.locator(".browser-health-group")).toHaveCount(0);
});
