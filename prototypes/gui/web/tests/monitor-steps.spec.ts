import { test, expect, type Page } from "@playwright/test";
import {
  readMonitor,
  mergeMonitor,
  committedSteps,
  failedAttempt,
  stepFrame,
  diagnose,
  MAX_STEPS,
  type MonitoredCall,
} from "../src/state/monitor.js";

// A traced multi-step call: every committed step reports its own time, iterations and norms. The
// final failed attempt of a failed call is the monitor's top-level test state and has no step entry.
const step = (n: number, time: number, norms: number[]) => ({
  step: n,
  time,
  iterations: norms.length,
  norms,
  rc: 0,
});
const okMonitor = {
  algorithm: "Newton",
  test: "NormDispIncr",
  tolerance: 1e-8,
  iterations: 2,
  norms: [1e-3, 1e-9, 0, 0],
  steps: [
    step(1, 0.01, [1e-2, 1e-6, 1e-12]),
    step(2, 0.02, [1e-2, 1e-5, 1e-9, 1e-14]),
    step(3, 0.03, [1e-3, 1e-9]),
  ],
};
const failMonitor = {
  algorithm: "Newton",
  test: "NormDispIncr",
  tolerance: 1e-8,
  iterations: 10,
  norms: [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7],
  steps: [step(1, 0.04, [1e-2, 1e-6, 1e-12]), step(2, 0.05, [1e-2, 1e-4, 1e-7, 1e-10])],
};
const call = (
  n: number,
  rc: number,
  firstFrame: number,
  endFrame: number,
  monitor: unknown,
): MonitoredCall => ({
  call: n,
  command: "analyze 3 0.01",
  rc,
  startTime: null,
  endTime: null,
  firstFrame,
  endFrame,
  monitor: readMonitor(monitor),
});

test("committed steps stay apart from a failed call's final attempt", () => {
  const ok = call(1, 0, 0, 3, okMonitor);
  const failed = call(2, -3, 3, 5, failMonitor);
  expect(committedSteps(ok.monitor).map((s) => s.step)).toEqual([1, 2, 3]);
  expect(committedSteps(failed.monitor).map((s) => s.time)).toEqual([0.04, 0.05]);
  expect(failedAttempt(ok)).toBeNull();
  const attempt = failedAttempt(failed)!;
  expect(attempt.iterations).toBe(10);
  expect(attempt.norms).toHaveLength(10);
  expect(attempt.afterStep).toBe(2);
  // Diagnostics still read the call's final state, so a failed call reports the failed attempt.
  expect(diagnose([ok, failed]).attempts[1].iterations).toBe(10);

  // A legacy single-step failure has a failed step entry and no committed step.
  const legacy = call(3, -3, 5, 5, {
    iterations: 4,
    norms: [1, 2, 3, 4],
    steps: [{ ...step(1, 0.06, [1, 2, 3, 4]), rc: -3 }],
  });
  expect(committedSteps(legacy.monitor)).toEqual([]);
  expect(failedAttempt(legacy)).toMatchObject({ iterations: 4, afterStep: 0 });
  // Without a trace, a multi-step failure reports no steps; how many it committed is unknown.
  expect(failedAttempt(call(4, -3, 5, 7, { iterations: 3, norms: [1, 2, 3] }))?.afterStep).toBeNull();
});

test("a committed step maps to the frame it wrote, when that frame exists", () => {
  const run = { firstFrame: 0, count: 5 };
  const failed = call(2, -3, 3, 5, failMonitor);
  const [s1, s2] = committedSteps(failed.monitor);
  expect(stepFrame(run, failed, s1)).toEqual({ frame: 3 });
  expect(stepFrame(run, failed, s2)).toEqual({ frame: 4 });
  // Capture stopped after the first frame of the call.
  expect(stepFrame({ firstFrame: 0, count: 4 }, failed, s2).frame).toBeNull();
  // The call ran in a model the script wiped.
  expect(stepFrame({ firstFrame: 6, count: 9 }, failed, s1).frame).toBeNull();
  expect(stepFrame(run, failed, { ...s1, rc: -3 }).frame).toBeNull();
});

test("steps beyond the per-call limit are counted, not dropped silently", () => {
  const many = Array.from({ length: MAX_STEPS + 5 }, (_, i) => step(i + 1, i, [1, 1e-9]));
  const m = readMonitor({ steps: many })!;
  expect(m.steps).toHaveLength(MAX_STEPS);
  expect(m.steps[0].step).toBe(6);
  expect(m.omittedSteps).toBe(5);

  const merged = mergeMonitor(
    m,
    readMonitor({ steps: [step(MAX_STEPS + 6, 1, [1]), step(MAX_STEPS + 7, 2, [1])] }),
  )!;
  expect(merged.steps).toHaveLength(MAX_STEPS);
  expect(merged.steps.at(-1)!.step).toBe(MAX_STEPS + 7);
  expect(merged.omittedSteps).toBe(7);
  // A repeated report of the same steps adds nothing.
  expect(mergeMonitor(merged, readMonitor({ steps: [step(MAX_STEPS + 7, 2, [1])] }))!.steps).toBe(
    merged.steps,
  );
});

async function mount(page: Page, runCount = 5) {
  await page.goto("/?api=mock&renderer=canvas2d");
  await page.evaluate(
    async ({ okMonitor, failMonitor, runCount }) => {
      const { createMonitor }: typeof import("../src/features/console/monitor.js") = await import(
        "/src/features/console/monitor.js" as string
      );
      const { readMonitor }: typeof import("../src/state/monitor.js") = await import(
        "/src/state/monitor.js" as string
      );
      const seeks: number[] = [];
      (window as unknown as { __seeks: number[] }).__seeks = seeks;
      const app = { seekFrame: (i: number) => seeks.push(i), seekTime: () => {}, inputMotions: () => [] };
      const monitor = createMonitor(app);
      (window as unknown as { __monitor: typeof monitor }).__monitor = monitor;
      const host = document.createElement("div");
      host.className = "con";
      host.id = "monitor-host";
      Object.assign(host.style, {
        position: "fixed",
        inset: "0",
        zIndex: "calc(var(--z-popover) - 1)",
        background: "var(--bg, #fff)",
        display: "flex",
        flexDirection: "column",
      });
      host.append(monitor.tools, monitor.el);
      document.body.append(host);
      const mk = (
        n: number,
        rc: number,
        firstFrame: number,
        endFrame: number,
        endTime: number,
        m: unknown,
      ) => ({
        call: n,
        command: "analyze 3 0.01",
        rc,
        startTime: null,
        endTime,
        firstFrame,
        endFrame,
        monitor: readMonitor(m),
      });
      monitor.paint({
        run: {
          id: "steps",
          status: "failed",
          firstFrame: 0,
          count: runCount,
          calls: [mk(1, 0, 0, 3, 0.03, okMonitor), mk(2, -3, 3, 5, 0.05, failMonitor)],
        },
      });
    },
    { okMonitor, failMonitor, runCount },
  );
  return page.locator("#monitor-host");
}

const seeks = (page: Page) =>
  page.evaluate(() => (window as unknown as { __seeks: number[] }).__seeks.slice());

test("the step picker walks committed steps and keeps the failed attempt separate", async ({ page }) => {
  const host = await mount(page);
  const steps = host.getByRole("group", { name: /Steps of analyze/ });
  const note = host.locator(".con-mon-tile").first().locator(".con-mon-note");
  const field = steps.getByRole("spinbutton", { name: "Committed step" });
  const failed = steps.getByRole("button", { name: "Failed attempt" });

  // Following the latest call: a failed call opens on its final attempt.
  await expect(steps).toHaveAccessibleName("Steps of analyze #2");
  await expect(failed).toHaveAttribute("aria-pressed", "true");
  await expect(steps).toContainText("of 2 committed · showing failed attempt");
  await expect(note).toContainText("Failed attempt after step 2 · 10 iterations · diverging");
  await expect(steps.getByRole("button", { name: "Next step" })).toBeDisabled();

  // Back to the last committed step: its own norms, time and iterations, and its frame.
  await steps.getByRole("button", { name: "Previous step" }).click();
  await expect(failed).toHaveAttribute("aria-pressed", "false");
  await expect(field).toHaveValue("2");
  await expect(note).toContainText("Step 2 · t 0.05000 · 4 iterations");
  expect(await seeks(page)).toEqual([4]);
  // Picking a step pins the call, so a live run would not move the selection.
  await expect(host.getByRole("button", { name: "Follow latest" })).toBeEnabled();

  await field.fill("1");
  await field.press("Enter");
  await expect(note).toContainText("Step 1 · t 0.04000 · 3 iterations");
  await expect(steps.getByRole("button", { name: "Previous step" })).toBeDisabled();
  expect(await seeks(page)).toEqual([4, 3]);

  await steps.getByRole("button", { name: "Show frame" }).click();
  expect(await seeks(page)).toEqual([4, 3, 3]);

  // The failed attempt committed nothing; its frame is the last state the call committed.
  await failed.click();
  await expect(note).toContainText("Failed attempt after step 2");
  expect((await seeks(page)).at(-1)).toBe(4);

  // A successful call has no failed attempt and opens on its latest committed step.
  await page.evaluate(() =>
    (window as unknown as { __monitor: { select(c: number): void } }).__monitor.select(1),
  );
  await expect(steps).toHaveAccessibleName("Steps of analyze #1");
  await expect(failed).toBeHidden();
  await expect(steps).toContainText("of 3 committed");
  await expect(note).toContainText("Step 3 · t 0.03000 · 2 iterations");

  // The per-call iteration chart is still there.
  await expect(host.getByLabel("Iterations per analyze call")).toBeVisible();
});

test("a step whose frame was not recorded cannot be shown", async ({ page }) => {
  // Capture stopped after the failed call's first frame.
  const host = await mount(page, 4);
  const steps = host.getByRole("group", { name: "Steps of analyze #2" });
  await steps.getByRole("button", { name: "Previous step" }).click();
  await expect(steps.getByRole("spinbutton", { name: "Committed step" })).toHaveValue("2");
  await expect(steps.getByRole("button", { name: "Show frame" })).toBeDisabled();
  expect(await seeks(page)).toEqual([]);
  await steps.getByRole("button", { name: "Previous step" }).click();
  expect(await seeks(page)).toEqual([3]);
  await expect(steps.getByRole("button", { name: "Show frame" })).toBeEnabled();
});

test("final steps replace incremental estimates and motion merges by axis and time", () => {
  const x = { axis: 0, times: [0, 0.01], values: [1, 2] };
  const y = { axis: 1, times: [0.01, 0], values: [3, 4] };
  const first = readMonitor({ steps: [okMonitor.steps[1]], motion: x, motions: [x, y] })!;
  const second = readMonitor({ steps: okMonitor.steps.slice(0, 2) })!;
  const live = mergeMonitor(first, second)!;
  expect(live.steps.map((s) => s.step)).toEqual([1, 2]);
  expect(live.iterations).toBe(4);
  expect(live.motions).toEqual([x, { axis: 1, times: [0, 0.01], values: [4, 3] }]);

  const final = readMonitor({
    steps: [step(1, 0.01, [1, 0.001])],
    motions: [{ axis: 0, times: [0.01, 0.02], values: [9, 10] }],
  });
  const result = mergeMonitor(live, final, true)!;
  expect(result.steps).toEqual(final.steps);
  expect(result.motions).toEqual([{ axis: 0, times: [0, 0.01, 0.02], values: [1, 9, 10] }, live.motions[1]]);
});

test("a streamed call updates the live monitor and exposes both motion channels", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  await page.evaluate(
    async ({ stepOne, stepTwo }) => {
      const { createApp }: typeof import("../src/state/app.js") = await import("/src/state/app.js" as string);
      const { createMockApi }: typeof import("../src/api/mock.js") = await import(
        "/src/api/mock.js" as string
      );
      const { createMonitor }: typeof import("../src/features/console/monitor.js") = await import(
        "/src/features/console/monitor.js" as string
      );
      const { createSpectra }: typeof import("../src/features/plots/spectra.js") = await import(
        "/src/features/plots/spectra.js" as string
      );
      const { profiles }: typeof import("../src/features/storeys/profiles.js") = await import(
        "/src/features/storeys/profiles.js" as string
      );
      const api = createMockApi();
      let watcher: Parameters<typeof api.watchRun>[1];
      api.watchRun = (_id, callbacks) => {
        watcher = callbacks;
        return () => {};
      };
      const app = createApp(api, {
        scheduler: { request: requestAnimationFrame.bind(window), cancel: cancelAnimationFrame.bind(window) },
      });
      await app.openScript("examples/frames/frame3d_pushover.tcl");
      await app.loadModelMetadata();
      await app.run({});
      const monitor = createMonitor(app);
      const spectra = createSpectra(app, { prefs: {}, savePrefs: () => {} });
      const host = document.createElement("div");
      host.id = "streaming-monitor";
      host.className = "con";
      Object.assign(host.style, {
        position: "fixed",
        inset: "0",
        zIndex: "calc(var(--z-popover) - 1)",
        background: "var(--panel)",
      });
      Object.assign(spectra.el.style, { position: "relative", height: "240px" });
      monitor.el.style.height = "320px";
      host.append(monitor.tools, monitor.el, ...spectra.tools.map((tool) => tool.el), spectra.el);
      document.body.append(host);
      spectra.setActive(true);
      spectra.el.hidden = false;
      let seq = 0;
      const motion = (values: number[], axis: number) => ({ axis, times: [0, 0.005, 0.01, 0.02], values });
      const x = motion([1, 2, 3, 4], 0);
      const y = motion([-1, -2, -3, -4], 1);
      const emit = (...rows) => {
        watcher.onEvents(
          "running",
          rows.map((row) => ({ ...row, seq: ++seq, ms: 100 * seq })),
        );
        monitor.paint(app.getState());
      };
      const report = (kind, changes) => ({
        kind,
        call: 1,
        command: "analyze 8 0.01",
        ...changes,
      });
      emit(
        report("analyze-start", { steps: 8 }),
        report("progress", {
          step: 1,
          time: 0.01,
          frames: 1,
          monitor: { steps: [stepOne], motion: x, motions: [x, y] },
        }),
      );
      Object.assign(window, {
        mountStoreyMotion: () => {
          const storeys = document.createElement("section");
          const tools = document.createElement("div");
          const body = document.createElement("div");
          storeys.id = "monitor-storeys";
          storeys.append(tools, body);
          host.prepend(storeys);
          profiles(app, body, tools, () => {}, false).update();
        },
        advanceMonitor: () =>
          emit(
            report("progress", {
              step: 2,
              time: 0.02,
              frames: 2,
              monitor: { steps: [stepTwo], motions: [y] },
            }),
          ),
        finishMonitor: () =>
          emit(
            report("analyze", {
              rc: 0,
              time: 0.02,
              frames: 2,
              monitor: { steps: [stepOne, { ...stepTwo, iterations: 1, norms: [0.0001] }], motions: [x, y] },
            }),
          ),
        wipeMonitor: () => {
          emit(
            { kind: "model", firstFrame: 2, nodes: 4, elements: 2 },
            report("analyze", { rc: 0, time: 0.02, frames: 2, monitor: { motions: [x, y] } }),
          );
          return app.inputMotions();
        },
      });
    },
    { stepOne: okMonitor.steps[0], stepTwo: okMonitor.steps[1] },
  );
  const host = page.locator("#streaming-monitor");
  const convergence = host.locator(".con-mon-tile").first().locator(".con-mon-note");
  await expect(convergence).toContainText("Step 1");
  await expect(convergence).toContainText("live");
  await expect(host.locator(".con-mon-motion")).toContainText("X 4 · Y 4 samples");
  await host.getByRole("button", { name: "Monitor motion channel: All axes" }).click();
  const channel = page.getByRole("option", { name: "Y", exact: true });
  await expect(channel).toBeVisible();
  await page.evaluate(() => (window as unknown as { advanceMonitor(): void }).advanceMonitor());
  await expect(convergence).toContainText("Step 2 · t 0.02000 · 4 iterations");
  await channel.click();
  await expect(host.locator(".con-mon-motion")).toContainText("Input motion · Y");
  await host.getByRole("button", { name: /Series: Input acceleration · X/ }).press("ArrowDown");
  await expect(host.getByLabel("Fourier amplitude of Input acceleration · Y")).toBeVisible();

  await page.evaluate(() => (window as unknown as { finishMonitor(): void }).finishMonitor());
  await expect(convergence).toContainText("Step 2 · t 0.02000 · 1 iteration");
  await expect(host.locator(".con-mon-motion")).toContainText("4 samples");
  await page.evaluate(() => (window as unknown as { mountStoreyMotion(): void }).mountStoreyMotion());
  const storeys = page.locator("#monitor-storeys");
  await expect(storeys).toContainText("Input motion · X");
  await storeys.getByRole("button", { name: "Storey motion channel" }).press("ArrowDown");
  await expect(storeys).toContainText("Input motion · Y");
  expect(await page.evaluate(() => (window as unknown as { wipeMonitor(): unknown }).wipeMonitor())).toEqual(
    [],
  );
});
