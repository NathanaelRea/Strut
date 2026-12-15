import { expect, test, type Page } from "@playwright/test";
import {
  expandSweep,
  parseValues,
  scriptJobs,
  sweepJobs,
  sweepSize,
  templateTokens,
} from "../src/shell/batch-plan.js";
import { createBatchQueue, type BatchRunner } from "../src/shell/batch-queue.js";
import { provenanceFacts, provenanceJson } from "../src/shell/provenance.js";
import type { RunInfo, RunStatus, RunWatcher } from "../src/contract.js";

test("template tokens match the server's {{name}} shape in first-seen order", () => {
  const text = "set E {{E}}\nset A {{area}} ;# {{E}} again\nset bad {{ spaced }} {{1x}}";
  expect(templateTokens(text)).toEqual(["E", "area"]);
});

test("value lists, stepped ranges and counted ranges parse; mistakes explain themselves", () => {
  expect(parseValues("1, 2  5;7")).toEqual([1, 2, 5, 7]);
  expect(parseValues("0:1:0.25")).toEqual([0, 0.25, 0.5, 0.75, 1]);
  expect(parseValues("0:0.3:0.1")).toEqual([0, 0.1, 0.2, 0.3]);
  expect(parseValues("1:3")).toEqual([1, 2, 3]);
  expect(parseValues("0:1 x5")).toEqual([0, 0.25, 0.5, 0.75, 1]);
  expect(parseValues("2:-2:-2")).toEqual([2, 0, -2]);
  expect(parseValues("1e3, -.5")).toEqual([1000, -0.5]);
  expect(() => parseValues("")).toThrow(/at least one/);
  expect(() => parseValues("1, two")).toThrow(/"two" is not a number/);
  expect(() => parseValues("0:1:0")).toThrow(/Step cannot be 0/);
  expect(() => parseValues("0:1:-1")).toThrow(/away from Stop/);
  expect(() => parseValues("0:1000:1")).toThrow(/At most 500/);
  expect(() => parseValues(",, ;")).toThrow(/at least one/);
});

test("values and generated ranges must stay finite", () => {
  expect(() => parseValues("1e999")).toThrow(/"1e999" is out of range/);
  expect(() => parseValues("1, -1e999")).toThrow(/out of range/);
  expect(() => parseValues("0:1e999 x3")).toThrow(/Stop: "1e999" is out of range/);
  expect(() => parseValues("0:1:1e999")).toThrow(/Step: "1e999" is out of range/);
  expect(parseValues("0:1e308 x3")).toEqual([0, 5e307, 1e308]);
  expect(() => parseValues("-1e308:1e308 x3")).toThrow(/out of range/);
  expect(() => parseValues("-1e308:1e308:1e307")).toThrow(/At most 500/);
  expect(parseValues("0:1.7976931348623157e308 x2").every(Number.isFinite)).toBe(true);
});

test("sweeps expand as a grid or zipped by position", () => {
  const axes = [
    { name: "E", values: [1, 2] },
    { name: "A", values: [10, 20, 30] },
  ];
  expect(sweepSize(axes, "grid")).toBe(6);
  expect(expandSweep(axes, "grid")).toEqual([
    { E: 1, A: 10 },
    { E: 1, A: 20 },
    { E: 1, A: 30 },
    { E: 2, A: 10 },
    { E: 2, A: 20 },
    { E: 2, A: 30 },
  ]);
  expect(() => expandSweep(axes, "zip")).toThrow(/E has 2, A has 3/);
  expect(
    expandSweep(
      [
        { name: "E", values: [1, 2] },
        { name: "A", values: [10, 20] },
      ],
      "zip",
    ),
  ).toEqual([
    { E: 1, A: 10 },
    { E: 2, A: 20 },
  ]);
  const big = Array.from({ length: 3 }, (_, i) => ({ name: "p" + i, values: parseValues("1:10") }));
  expect(() => expandSweep(big, "grid")).toThrow(/1000 runs/);
  const jobs = sweepJobs("models/frame.tcl", [{ E: 1, A: 10 }]);
  expect(jobs[0]).toMatchObject({ path: "models/frame.tcl", parameters: { E: 1, A: 10 } });
  expect(jobs[0].label).toBe("frame.tcl · E=1, A=10");
  expect(scriptJobs(["a.tcl", " ", "dir/b.py "]).map((j) => j.path)).toEqual(["a.tcl", "dir/b.py"]);
});

test("provenance facts cover hashes, dependencies, parameters, units and lineage", () => {
  const row: RunInfo = {
    runId: "run-7",
    path: "models/frame.tcl",
    status: "completed",
    startedAt: 0,
    frames: 10,
    wallMs: 1500,
    units: { length: "m", force: "kN", time: "", mass: "" },
    parentRunId: "run-3",
    domainIndex: 2,
    provenance: {
      scriptHash: "a".repeat(64),
      engine: { name: "strut", version: "0.9" },
      dependencies: [{ path: "models/sections.tcl", sha256: "b".repeat(64) }],
      omitted: ["/abs/ground.at2"],
      capture: { preset: "quick" },
      parameters: { E: 200, scale: 0.5 },
    },
  };
  const f = provenanceFacts(row);
  expect(f.known).toBe(true);
  expect(f.run.find((x) => x.label === "Script SHA-256")).toMatchObject({
    value: "aaaaaaaaaaaa…",
    copy: "a".repeat(64),
  });
  expect(f.run.find((x) => x.label === "Engine").value).toBe("strut 0.9");
  expect(f.dependencies).toEqual([
    { label: "models/sections.tcl", value: "bbbbbbbbbbbb…", mono: true, copy: "b".repeat(64) },
  ]);
  expect(f.omitted).toEqual(["/abs/ground.at2"]);
  expect(f.parameters.map((x) => x.label + "=" + x.value)).toEqual(["E=200", "scale=0.5"]);
  expect(f.units.map((x) => x.value)).toEqual(["m", "kN"]);
  expect(f.lineage.map((x) => x.value)).toEqual(["run-3", "#3"]);
  expect(JSON.parse(f.capture)).toEqual({ preset: "quick" });
  expect(provenanceJson(row)).toMatchObject({
    runId: "run-7",
    parentRunId: "run-3",
    parameters: { E: 200, scale: 0.5 },
  });
  const bare = provenanceFacts({ runId: "r", path: "a.tcl", status: "failed", startedAt: 0, frames: 0 });
  expect([bare.known, bare.dependencies.length, bare.capture]).toEqual([false, 0, ""]);
});

function fakeRunner() {
  const started: { path: string; parameters?: object; id: string }[] = [];
  const cancelled: string[] = [];
  const watchers = new Map<string, RunWatcher>();
  let failNext: string | null = null;
  const runner: BatchRunner = {
    async startRun(path, parameters) {
      if (failNext) {
        const message = failNext;
        failNext = null;
        throw new Error(message);
      }
      const id = "r" + (started.length + 1);
      started.push({ path, parameters, id });
      return id;
    },
    async cancelRun(id) {
      cancelled.push(id);
      queueMicrotask(() => end(id, "cancelled"));
    },
    watchRun(id, watcher) {
      watchers.set(id, watcher);
      return () => watchers.delete(id);
    },
  };
  function end(id: string, status: RunStatus, rc = 0) {
    watchers
      .get(id)
      ?.onEvents(status, [
        { seq: 1, ms: 1, kind: "analyze", call: 1, command: "analyze", rc, time: 1, frames: 3 },
      ]);
  }
  function progress(id: string, step: number, steps: number) {
    watchers
      .get(id)
      ?.onEvents("running", [
        { seq: 0, ms: 0, kind: "progress", call: 1, step, steps, time: step, frames: step, stepsPerSec: 1 },
      ]);
  }
  return {
    runner,
    started,
    cancelled,
    watchers,
    end,
    progress,
    failStart: (m: string) => (failNext = m),
  };
}
const settle = () => new Promise((r) => setTimeout(r, 0));

test("the queue runs one job at a time and passes each job's parameters", async () => {
  const fake = fakeRunner();
  const finished: string[] = [];
  let idle = 0;
  const q = createBatchQueue(fake.runner, {
    onRunFinished: (j) => finished.push(j.runId + ":" + j.status),
    onIdle: () => idle++,
  });
  q.enqueue(sweepJobs("t.tcl", [{ E: 1 }, { E: 2 }]).concat(scriptJobs(["b.tcl"])));
  await settle();
  expect(fake.started).toEqual([{ path: "t.tcl", parameters: { E: 1 }, id: "r1" }]);
  fake.progress("r1", 5, 10);
  expect(q.snapshot().progress).toBeCloseTo(0.5 / 3);
  fake.end("r1", "completed");
  await settle();
  expect(fake.started.map((s) => s.parameters)).toEqual([{ E: 1 }, { E: 2 }]);
  fake.end("r2", "completed", 1);
  await settle();
  expect(fake.started[2]).toMatchObject({ path: "b.tcl", parameters: undefined });
  fake.end("r3", "failed");
  await settle();
  expect(finished).toEqual(["r1:completed", "r2:completed-with-failures", "r3:failed"]);
  const s = q.snapshot();
  expect([s.done, s.active, s.progress]).toEqual([3, false, 1]);
  expect(idle).toBe(1);
});

test("cancel stops the running job and skips the rest; retry queues them again", async () => {
  const fake = fakeRunner();
  const q = createBatchQueue(fake.runner);
  q.enqueue(scriptJobs(["a.tcl", "b.tcl", "c.tcl"]));
  await settle();
  await q.cancel();
  await settle();
  expect(fake.cancelled).toEqual(["r1"]);
  expect(q.snapshot().jobs.map((j) => j.status)).toEqual(["cancelled", "skipped", "skipped"]);
  expect(q.snapshot().active).toBe(false);
  expect(fake.started).toHaveLength(1);
  q.retry();
  await settle();
  expect(fake.started.map((s) => s.path)).toEqual(["a.tcl", "a.tcl"]);
  expect(q.snapshot().jobs.map((j) => j.status)).toEqual(["running", "pending", "pending"]);
});

test("a rejected start fails that job only, unless the batch stops on failure", async () => {
  const fake = fakeRunner();
  const q = createBatchQueue(fake.runner);
  fake.failStart("Missing template token {{E}}");
  q.enqueue(scriptJobs(["a.tcl", "b.tcl"]));
  await settle();
  await settle();
  expect(q.snapshot().jobs[0]).toMatchObject({ status: "failed", error: "Missing template token {{E}}" });
  expect(fake.started.map((s) => s.path)).toEqual(["b.tcl"]);

  const strict = fakeRunner();
  const q2 = createBatchQueue(strict.runner, { stopOnFailure: true });
  q2.enqueue(scriptJobs(["a.tcl", "b.tcl"]));
  await settle();
  strict.end("r1", "failed");
  await settle();
  expect(q2.snapshot().jobs.map((j) => j.status)).toEqual(["failed", "skipped"]);
  expect(strict.started).toHaveLength(1);
});

test("a watch that ends before a terminal status fails the job and moves on", async () => {
  const fake = fakeRunner();
  const q = createBatchQueue(fake.runner);
  q.enqueue(scriptJobs(["a.tcl", "b.tcl"]));
  await settle();
  fake.watchers.get("r1").onEnd();
  await settle();
  expect(q.snapshot().jobs[0]).toMatchObject({ status: "failed", error: "Lost contact with the run" });
  expect(fake.started).toHaveLength(2);
});

async function openBatch(page: Page) {
  await page.keyboard.press("Control+k");
  await page.keyboard.insertText("Parameter sweep");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("dialog", { name: "Batch runs" })).toBeVisible();
}

test("a parameter sweep queues one run per value, shows progress and steps through results", async ({
  page,
}) => {
  test.setTimeout(60000);
  // The served template gains tokens; the server receives each run without them so the
  // fake engine runs the unchanged script.
  await page.route("**/api/scripts/source?*", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const response = await route.fetch();
    const json = await response.json();
    await route.fulfill({ json: { ...json, text: json.text + "\n# {{E}} {{scale}}\n" } });
  });
  const bodies: Record<string, unknown>[] = [];
  await page.route("**/api/runs", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    const body = route.request().postDataJSON();
    bodies.push(body);
    const { parameters: _, ...rest } = body;
    await route.continue({ postData: JSON.stringify(rest) });
  });
  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  const path = await page.evaluate(() => window.__gui.app.getState().script.path);
  await openBatch(page);
  const dialog = page.getByRole("dialog", { name: "Batch runs" });
  await expect(dialog.getByLabel("Template script path")).toHaveValue(path);
  const valuesE = dialog.getByLabel("Values for E");
  await expect(valuesE).toBeVisible();
  const previewE = dialog.locator(".batch-token[data-token=E] .batch-token-preview");
  for (const bad of ["1e999", ",,", "-1e308:1e308 x3"]) {
    await valuesE.fill(bad);
    await expect(previewE).toHaveClass(/is-error/);
    await expect(valuesE).toHaveAttribute("aria-invalid", "true");
  }
  await valuesE.fill("");
  // Typing key by key repaints the composer on every input; focus must stay in the field.
  await valuesE.pressSequentially("1, 2");
  await expect(valuesE).toHaveValue("1, 2");
  await expect(valuesE).toBeFocused();
  await expect(previewE).toHaveText("1, 2");
  await dialog.getByLabel("Values for scale").fill("0.5:1 x2");
  await expect(dialog.locator(".batch-summary")).toHaveText("4 runs will be queued");
  await dialog.getByRole("radio", { name: "Pair by position" }).click();
  await expect(dialog.locator(".batch-summary")).toHaveText("2 runs will be queued");
  await dialog.getByRole("button", { name: "Queue 2 runs" }).click();
  // The fake engine takes about 20 s per run: wait for the first to finish and the second to
  // start, which is enough to see the serial hand-off and both parameter sets.
  await expect(dialog.locator(".batch-job[data-status=completed]")).toHaveCount(1, { timeout: 60000 });
  await expect(dialog.locator(".batch-job[data-status=running]")).toHaveCount(1);
  expect(bodies.map((b) => b.parameters)).toEqual([
    { E: 1, scale: 0.5 },
    { E: 2, scale: 1 },
  ]);
  expect(bodies.every((b) => b.path === path)).toBe(true);
  await expect(dialog.locator(".batch-job-params").first()).toHaveText("E=1, scale=0.5");
  await expect(page.locator(".batch-chip")).toContainText("Batch 2/2");
  await dialog.getByRole("button", { name: "Previous result" }).click();
  await expect(dialog.locator(".batch-job.is-shown")).toHaveCount(1);
  const first = await page.evaluate(() => window.__gui.app.getState().run.id);
  await dialog.getByRole("button", { name: "Next result" }).click();
  await expect.poll(() => page.evaluate(() => window.__gui.app.getState().run.id)).not.toBe(first);

  await dialog.getByRole("button", { name: "Provenance" }).first().click();
  const prov = page.getByRole("dialog", { name: /^Provenance/ });
  await expect(prov).toBeVisible();
  await expect(prov).toContainText("Run");
  await expect(prov.getByRole("button", { name: "Show results" })).toBeVisible();
  const download = page.waitForEvent("download");
  await prov.getByRole("button", { name: "Download project" }).click();
  expect((await download).suggestedFilename()).toMatch(/\.zip$/);
  await prov.getByRole("button", { name: "Show results" }).click();
  await expect(prov).toHaveCount(0);
});

test("cancelling a batch stops the active run and skips queued scripts", async ({ page }) => {
  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  let release!: () => void;
  const gate = new Promise<void>((r) => (release = r));
  await page.route("**/api/runs", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    await gate;
    await route.continue();
  });
  await page.keyboard.press("Control+k");
  await page.keyboard.insertText("Batch runs");
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Batch runs" });
  const path = await page.evaluate(() => window.__gui.app.getState().script.path);
  const paths = dialog.getByLabel("Script paths, one per line");
  await paths.pressSequentially(path);
  await expect(paths).toHaveValue(path);
  await expect(paths).toBeFocused();
  for (let i = 0; i < 2; i++) await dialog.getByRole("button", { name: "Add open script" }).click();
  await dialog.getByRole("button", { name: "Queue 3 runs" }).click();
  await expect(dialog.locator(".batch-job")).toHaveCount(3);
  await dialog.getByRole("button", { name: "Cancel batch" }).click();
  release();
  await expect(dialog.locator(".batch-job[data-status=skipped]")).toHaveCount(2);
  await expect(dialog.locator(".batch-job[data-status=cancelled]")).toHaveCount(1, { timeout: 15000 });
  await expect(dialog.getByRole("button", { name: "Retry failed" })).toBeVisible();
});
