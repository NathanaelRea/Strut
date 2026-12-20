import type { Page } from "@playwright/test";
import { expect, test, type BrowserModules } from "./browser-modules.js";

async function open(page: Page) {
  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
}
// The toolbar split button; empty plot states in the dock offer their own Run button too.
const runButton = (page: Page) =>
  page.getByRole("group", { name: "Run", exact: true }).getByRole("button", { name: "Run", exact: true });
async function configure(page: Page) {
  await page.getByRole("button", { name: "Run options" }).click();
  await page.getByRole("menuitem", { name: "Configure run…" }).click();
}
test("a warm estimate is shared with Configure and launching skips replanning", async ({ page }) => {
  let plans = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/api/runs/plan")) plans++;
  });
  const ready = page.waitForResponse("**/api/runs/plan");
  await open(page);
  expect((await ready).ok()).toBeTruthy();
  await configure(page);
  await expect(page.locator(".capture-summary")).toContainText("Capture size");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await configure(page);
  await expect(page.locator(".capture-summary")).toContainText("Capture size");
  const accepted = page.waitForResponse(
    (r) => r.url().endsWith("/api/runs") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Start run" }).click();
  expect((await accepted).ok()).toBeTruthy();
  expect(plans).toBe(1);
});
test("a delayed estimate does not gate a one-click launch with a persisted preset", async ({ page }) => {
  await open(page);
  const menu = page.getByRole("button", { name: "Run options" });
  await menu.press("ArrowDown");
  await page.getByRole("menuitemradio", { name: "Quick" }).click();
  await expect(page.locator(".run-split-preset")).toHaveText("Quick");
  // Wait for the server to save the preset before reloading the page.
  await expect
    .poll(async () => {
      const values = await (await page.request.get("/api/settings")).json();
      const prefs = values["strut.gui.preferences.v1"];
      return prefs ? JSON.parse(prefs).layout?.runPreset : undefined;
    })
    .toBe("quick");
  let release!: () => void;
  const gate = new Promise<void>((r) => {
    release = r;
  });
  await page.route("**/api/runs/plan", async (route) => {
    await gate;
    await route.continue();
  });
  const started = page.waitForRequest("**/api/runs/plan");
  await open(page);
  await started;
  await expect(page.locator(".run-split-preset")).toHaveText("Quick");
  await configure(page);
  await expect(page.getByRole("button", { name: "Start run" })).toBeEnabled();
  await page.keyboard.press("Escape");
  const request = page.waitForRequest((r) => r.url().endsWith("/api/runs") && r.method() === "POST", {
    timeout: 3000,
  });
  try {
    await runButton(page).click();
    expect((await request).postDataJSON().capture).toEqual({ preset: "quick" });
    await expect(page.getByRole("dialog")).toHaveCount(0);
  } finally {
    release();
  }
});

test("live playback makes forward progress when frame transfers lag behind steps", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  const result = await page.evaluate(async () => {
    const { createMockApi, createApp }: BrowserModules = await import("/__playwright_modules.js" as string);
    const api = createMockApi({ durationMs: 2000, latency: 0 });
    const fetchFrames = api.framesData;
    api.framesData = async (...args) => {
      await new Promise((resolve) => setTimeout(resolve, 235));
      return fetchFrames(...args);
    };
    const app = createApp(api, {
      scheduler: { request: requestAnimationFrame.bind(window), cancel: cancelAnimationFrame.bind(window) },
    });
    await app.init();
    await app.openScript(app.getState().scripts.data![0].path);
    const shown = new Set<number>();
    const done = new Promise<void>((resolve) =>
      app.subscribePlayhead((head) => {
        const run = app.getState().run;
        if (run.status === "running" && head.shownFrame >= 0) shown.add(head.shownFrame);
        if (run.status === "completed" && head.shownFrame === run.count - 1 && run.count > 0) resolve();
      }),
    );
    await app.run({ capture: { preset: "quick" } });
    await done;
    const previous = app.getState().run.id;
    api.startRun = async () => {
      throw new Error("Insufficient space");
    };
    const rejection = await app.run().catch((error: Error) => error.message);
    if (rejection !== "Insufficient space" || app.getState().run.id !== previous)
      throw new Error("A rejected launch replaced completed results");
    app.destroy();
    return [...shown];
  });
  expect(result.length).toBeGreaterThan(1);
  expect(result).toEqual([...result].sort((a, b) => a - b));
});

test("cancel discards step and thread edits before a default launch", async ({ page }) => {
  await open(page);
  await configure(page);
  const steps = page.getByRole("spinbutton", { name: "Expected steps" });
  await steps.fill("2");
  await steps.press("Tab");
  await page.locator(".capture-estimate summary").click();
  const threads = page.getByRole("spinbutton", { name: "Solver threads" });
  const original = await threads.inputValue();
  await threads.fill(original === "1" ? "2" : "1");
  await threads.press("Tab");
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  const request = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith("/api/runs"));
  await runButton(page).click();
  const params = (await request).postDataJSON();
  expect(params.steps).toBeUndefined();
  expect(String(params.threads)).toEqual(original);
});
test("rapid recording edits merge into one launch even with an outstanding estimate", async ({ page }) => {
  await open(page);
  await configure(page);
  await page.locator(".capture-recording summary").click();
  await page.locator('.capture-row[data-quantity="nodeDisplacement"] button').click();
  const interval = page.getByRole("spinbutton", { name: "Step interval" });
  const envelope = page.getByRole("checkbox", { name: "Envelope", exact: true });
  const checked = await envelope.isChecked();
  await interval.fill("7");
  await interval.press("Tab");
  await envelope.press("Space");
  const request = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith("/api/runs"));
  await page.getByRole("button", { name: "Start run" }).click();
  const params = (await request).postDataJSON();
  expect(params.capture.quantities.nodeDisplacement).toMatchObject({ interval: 7, envelope: !checked });
});

test("closing an untouched dialog retains the estimate that finished while open", async ({ page }) => {
  let plans = 0;
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/api/runs/plan", async (route) => {
    plans++;
    await gate;
    await route.continue();
  });
  const requested = page.waitForRequest("**/api/runs/plan");
  await open(page);
  await requested;
  await configure(page);
  release();
  await expect(page.locator(".capture-summary")).toContainText("Capture size");
  await page.keyboard.press("Escape");
  await configure(page);
  await expect(page.locator(".capture-summary")).toContainText("Capture size");
  expect(plans).toBe(1);
});

test("reaction envelopes include the final recorded steps after a live preview", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  const counts = await page.evaluate(async () => {
    const { createMockApi, createApp }: BrowserModules = await import("/__playwright_modules.js" as string);
    const app = createApp(createMockApi({ durationMs: 1500, latency: 0 }), {
      scheduler: { request: requestAnimationFrame.bind(window), cancel: cancelAnimationFrame.bind(window) },
    });
    await app.init();
    await app.openScript(app.getState().scripts.data![0].path);
    const count = () => app.getState().fields.envelopes.get("supportReaction")?.data?.count ?? 0;
    const samples = () =>
      app.getState().fields.manifest.data?.fields.find((f) => f.id === "supportReaction")?.samples ?? 0;
    const until = async (ready: () => boolean) => {
      for (let i = 0; i < 250 && !ready(); i++) await new Promise((resolve) => setTimeout(resolve, 20));
      if (!ready())
        throw new Error(
          JSON.stringify({ status: app.getState().run.status, count: count(), samples: samples() }),
        );
    };
    await app.run({ capture: { preset: "standard" } });
    await until(() => app.getState().run.count > 0);
    await app.loadFieldEnvelope("supportReaction");
    const first = count();
    await until(() => app.getState().run.status === "completed" && count() === samples() && count() > first);
    const last = count();
    app.destroy();
    return { first, last };
  });
  expect(counts.first).toBeGreaterThan(0);
  expect(counts.last).toBeGreaterThan(counts.first);
});

test("capture suggestions reveal missing histories without enabling them", async ({ page }) => {
  await open(page);
  await configure(page);
  await page.getByRole("radio", { name: "Quick" }).click();
  const suggestion = page.locator(".capture-suggestions").getByRole("button", { name: "Fibre response" });
  await suggestion.click();
  const row = page.locator('.capture-row[data-quantity="fiberStressStrain"]');
  await expect(row).toBeVisible();
  await expect(row.getByRole("checkbox")).not.toBeChecked();
  await row.getByRole("checkbox").press("Space");
  await expect(suggestion).toHaveCount(0);
  await expect(row.getByRole("checkbox")).toBeChecked();
});

test("a filtered node profile retains its frame and changes coordinate axes", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d&demo=1");
  await expect(page.locator(".panel-transport")).toBeVisible();
  await page.keyboard.press("Control+k");
  await page.keyboard.insertText("Show node table");
  await page.keyboard.press("Enter");
  const table = page.locator(".panel-tables");
  await table.locator("input[placeholder^='Filter']").fill("1-10");
  await expect(table.locator(".tables-count")).toContainText("10 of");
  await table.getByRole("button", { name: "Displacement profile of filtered nodes" }).click();
  const dialog = page.getByRole("dialog", { name: "Displacement profile" });
  await expect(dialog).toContainText("10 of 10 nodes");
  await dialog.getByRole("radio", { name: "Y", exact: true }).click();
  await expect(dialog).toContainText("distinct Y coordinates");
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
});

test("wide fibre histories and envelopes warn without blocking launch", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  const result = await page.evaluate(async () => {
    const { createMockApi }: BrowserModules = await import("/__playwright_modules.js" as string);
    const api = createMockApi({ latency: 0 });
    const path = "tests/fixtures/stress/huge_frame.tcl";
    const plans = [];
    for (const history of [true, false]) {
      const capture = {
        preset: "quick" as const,
        quantities: { fiberStressStrain: { history, envelope: !history } },
      };
      const plan = await api.planRun(path, 1, capture, 2);
      const row = plan.quantities.find((q) => q.id === "fiberStressStrain")!;
      const id = await api.startRun(path, 1, capture, 2);
      await api.cancelRun(id);
      plans.push({
        width: row.recorderValuesPerStep,
        warning: row.warning,
        fits: plan.fits,
        refusal: plan.refusal,
      });
    }
    return plans;
  });
  for (const plan of result) {
    expect(plan.width).toBeGreaterThan(290304);
    expect(plan.warning).toBeTruthy();
    expect(plan.fits).toBe(true);
    expect(plan.refusal).toBeUndefined();
  }
});

test("auto threads omit the count until overridden, and clearing the field returns to auto", async ({
  page,
}) => {
  // Two complete 600-step fake analyses precede the third launch.
  test.setTimeout(90000);
  await page.route("**/api/meta", async (route) => {
    const response = await route.fetch();
    const meta = await response.json();
    await route.fulfill({ response, json: { ...meta, threads: { ...meta.threads, auto: true } } });
  });
  // Start with fresh preferences and keep thread overrides out of the shared settings database.
  await page.route("**/api/settings", (route) => route.fulfill({ json: {} }));
  const launch = async () => {
    const request = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith("/api/runs"));
    await page.getByRole("button", { name: "Start run" }).click();
    return (await request).postDataJSON();
  };
  const settled = () =>
    expect
      .poll(() => page.evaluate(() => window.__gui!.app.getState().run.status), { timeout: 30000 })
      .toBe("completed");
  const threadsField = async () => {
    await configure(page);
    await page.locator(".capture-estimate summary").click();
    return page.getByRole("spinbutton", { name: "Solver threads" });
  };
  const plan = page.waitForRequest((r) => r.url().endsWith("/api/runs/plan"));
  await open(page);
  let threads = await threadsField();
  expect("threads" in (await plan).postDataJSON()).toBe(false);
  await expect(threads).toHaveValue("");
  await expect(threads).toHaveAttribute("placeholder", "Auto");
  expect("threads" in (await launch())).toBe(false);

  await settled();
  threads = await threadsField();
  await threads.fill("2");
  await threads.press("Tab");
  expect((await launch()).threads).toBe(2);
  expect(await page.evaluate(() => window.__gui!.app.getState().layout.threads)).toBe(2);

  await settled();
  threads = await threadsField();
  await expect(threads).toHaveValue("2");
  await threads.fill("");
  await threads.press("Tab");
  expect("threads" in (await launch())).toBe(false);
  expect(await page.evaluate(() => window.__gui!.app.getState().layout.threads)).toBeUndefined();
});

test("Δu buffers and retries its reference and scales to unvisited relative peaks", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  const result = await page.evaluate(async () => {
    const { createMockApi, createApp }: BrowserModules = await import("/__playwright_modules.js" as string);
    const api = createMockApi({ durationMs: 150, latency: 0 });
    const app = createApp(api, {
      frameCacheBytes: 0,
      scheduler: { request: requestAnimationFrame.bind(window), cancel: cancelAnimationFrame.bind(window) },
    });
    await app.init();
    await app.openScript("examples/frames/frame3d_pushover.tcl");
    await app.run({});
    const until = async (ready: () => boolean) => {
      while (!ready()) await new Promise((resolve) => setTimeout(resolve, 10));
    };
    await until(() => app.getState().run.status === "completed" && app.getPlayhead().shownFrame === 609);
    app.pause();
    const original = api.framesData;
    let attempts = 0;
    let release: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    api.framesData = async (id, from, count) => {
      if (from === 9) {
        if (++attempts === 1) throw new Error("temporary read failure");
        await gate;
      }
      const data = await original(id, from, count);
      data.fill(0);
      data[0] = from === 9 ? 1 : -1;
      return data;
    };
    const ranges: number[][] = [];
    api.relativePeaks = async (_id, reference, start, count) => {
      ranges.push([reference, start, count]);
      return [2, 3, 4, 5];
    };
    app.seekFrame(20);
    await until(() => app.getPlayhead().shownFrame === 20);
    const initial = app.screenField();
    await until(() => attempts === 1);
    await new Promise((resolve) => setTimeout(resolve, 10));
    const retry = app.screenField();
    await until(() => attempts === 2);
    release!();
    await until(() => app.screenField().colorMax === 5);
    const field = app.screenField();
    app.setView({ colorBy: "ux" });
    const component = app.screenField().colorMax;
    app.setView({ legendRange: { mode: "frame" }, colorBy: "magnitude" });
    const frame = app.screenField().colorMax;
    const { coords } = app.getState().run.geometry!;
    const axes = [0, 1, 2].map((axis) => Array.from(coords as Float32Array).filter((_, i) => i % 3 === axis));
    const diagonal = Math.hypot(...axes.map((axis) => Math.max(...axis) - Math.min(...axis)));
    app.destroy();
    return {
      initial: initial.disp,
      pending: retry.bufferingGravity,
      retry: retry.disp,
      attempts,
      x: field.disp[0],
      scale: field.scale / diagonal,
      component,
      frame,
      ranges,
    };
  });
  expect(result).toMatchObject({
    initial: null,
    pending: true,
    retry: null,
    attempts: 2,
    x: -2,
    component: 2,
    frame: 2,
    ranges: [[9, 10, 600]],
  });
  expect(result.scale).toBeCloseTo(0.07 / 5);
});
