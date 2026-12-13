import type { Page } from "@playwright/test";
import { expect, test, type BrowserModules } from "./browser-modules.js";

async function frame(page: Page) {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
}
test("member stays selected from the inspected section through live end forces", async ({ page }) => {
  await frame(page);
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 1 }));
  const section = page.locator(".insp-fibre-canvas");
  await expect(section).toBeVisible();
  await page.locator(".insp-chip").filter({ hasText: "Steel02" }).click();
  await expect(page.locator(".insp-matresp-svg")).toBeVisible();
  await page.locator(".insp-chip").filter({ hasText: "Section" }).click();
  await expect(section).toBeVisible();
  const selected = await page.evaluateHandle(() => {
    const app = window.__gui!.app;
    const log: number[] = [];
    const before = app.currentModel().geometry;
    app.select(
      (s) => s.selection.primary,
      (p) => log.push(p?.tag ?? -1),
    );
    return { log, before };
  });
  await page.getByRole("button", { name: "Run", exact: true }).click();
  const comparison = page.locator(".insp-comparison");
  await expect(comparison).toContainText("Sample", { timeout: 9000 });
  const picker = comparison.getByRole("combobox");
  await picker.selectOption("Vy");
  const first = await comparison.locator("small").innerText();
  await expect(comparison.locator("small")).not.toHaveText(first);
  await expect(picker).toHaveValue("Vy");
  await expect(comparison.locator(".insp-diag-axis")).toHaveCount(1);
  const chart = comparison.locator(".insp-diag-svg");
  const mounted = await chart.elementHandle();
  await chart.focus();
  await chart.press("End");
  await expect(comparison.locator(".insp-diag-readout")).toContainText("at station");
  const stamp = await comparison.locator("small").innerText();
  await expect(comparison.locator("small")).not.toHaveText(stamp);
  await expect(chart).toBeFocused();
  expect(await mounted!.evaluate((node) => node.isConnected)).toBe(true);
  await expect(page.locator(".insp-result-status")).toHaveCount(0);
  await expect(section).toBeVisible();
  expect(
    await selected.evaluate(({ log, before }) => ({
      log,
      same: before === window.__gui!.app.currentModel().geometry,
    })),
  ).toEqual({ log: [1], same: true });
  expect(
    await page.evaluate(
      () =>
        window.__gui!.app.getState().run.capturePlan?.capture.preset ??
        window.__gui!.app.getState().fields.manifest.data?.capturePlan?.capture.preset,
    ),
  ).toBe("full");
  await page.evaluate(() => window.__gui!.app.setResultMode("envelope"));
  await expect(comparison).toContainText("Force envelope");
  await expect(comparison.locator(".insp-diag-value.is-seek").first()).toBeVisible();
});

test("ten displacement series keep their rows during a live refresh", async ({ page }) => {
  await frame(page);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(0);
  await page.evaluate(() => {
    const app = window.__gui!.app;
    app.setSelection([13, 14, 15, 16, 17].map((tag) => ({ kind: "node" as const, tag })));
    return app.runCommand("plots.plot-selection");
  });
  const rows = page.locator(".plots-row[data-id]");
  await expect(rows).toHaveCount(10);
  await expect(rows.first().locator(".plots-c-num").first()).toBeVisible();
  const row = await rows.first().elementHandle();
  const frameIndex = await page.evaluate(() => window.__gui!.app.getState().run.count);
  await expect
    .poll(() => page.evaluate(() => window.__gui!.app.getState().run.count))
    .toBeGreaterThan(frameIndex + 25);
  expect(await row!.evaluate((node) => node.isConnected)).toBe(true);
  await expect(rows).toHaveCount(10);
});

test("mode failure highlights the actual cause and shows elapsed time", async ({ page }) => {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/api/models/modes", async (route) => {
    await gate;
    await route.fulfill({
      status: 400,
      json: { error: "assembled\nABORT: /tmp/loader.mojo:44:2: singular mass matrix" },
    });
  });
  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await page.evaluate(() => {
    void window.__gui!.app.runCommand("modes.compute");
  });
  await expect(page.locator(".md-elapsed")).toContainText("elapsed");
  release();
  await expect(page.locator(".md-error")).toContainText("failed after");
  await expect(page.locator(".md-error")).toContainText("singular mass matrix");
});

test("storey chart stays mounted while the recorder advances", async ({ page }) => {
  await frame(page);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await page.evaluate(() => window.__gui!.app.runCommand("focus.storeys"));
  const chart = page.locator(".storeys-profiles canvas").first();
  await expect(chart).toBeVisible();
  const canvas = await chart.elementHandle();
  const start = await page.evaluate(() => window.__gui!.app.getState().run.count);
  await expect
    .poll(() => page.evaluate(() => window.__gui!.app.getState().run.count))
    .toBeGreaterThan(start + 36);
  expect(await canvas!.evaluate((c) => c.isConnected)).toBe(true);
  await expect(page.locator(".storeys-profiles")).toContainText("Storey shear");
  await expect(page.locator(".storeys-note")).toContainText("recorded step");
});

for (const renderer of ["webgl2", "canvas2d"]) {
  test(`Solid model changes the rendered frame and preserves selection in ${renderer}`, async ({ page }) => {
    await page.goto("/?api=mock&bench=1&renderer=" + renderer);
    await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
    const solids = page.getByRole("button", { name: "Solid model" });
    await expect(solids).toBeEnabled();
    await expect(solids).toHaveAttribute("aria-pressed", "true");
    expect(await page.evaluate(() => window.__gui!.renderer!.kind)).toBe(renderer);
    await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 13 }));
    await expect(page.locator(".insp-fibre-canvas")).toBeVisible();
    const canvas = page.locator(".vp-canvas");
    const solid = await canvas.screenshot();
    const opacity = page.getByRole("slider", { name: "Solid opacity" });
    for (let i = 0; i < 5; i++) await opacity.press("PageDown");
    await expect(opacity).toHaveAttribute("aria-valuetext", "50%");
    const glass = await canvas.screenshot();
    expect(glass.equals(solid)).toBe(false);
    await solids.click();
    await expect(opacity).toBeHidden();
    await expect(solids).toHaveAttribute("aria-pressed", "false");
    const line = await canvas.screenshot();
    expect(line.equals(solid)).toBe(false);
    expect(line.equals(glass)).toBe(false);
    await solids.click();
    await expect(solids).toHaveAttribute("aria-pressed", "true");
    await expect(opacity).toHaveAttribute("aria-valuetext", "50%");
    expect(await page.evaluate(() => window.__gui!.app.getState().selection.primary?.tag)).toBe(13);
  });
}
test("shell face shows the chosen resultant at four integration points", async ({ page }) => {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByRole("button", { name: /plate_mitc4.tcl/ }).click();
  await expect(page.getByRole("button", { name: "Solid model" })).toBeEnabled();
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 58 }));
  await page.getByRole("button", { name: "Run", exact: true }).click();
  const face = page.locator(".insp-diag.is-face");
  await expect(face.locator(".insp-face-outline")).toBeVisible({ timeout: 10000 });
  await face.getByRole("combobox").selectOption("Q1");
  await face.getByRole("button", { name: "Cells" }).click();
  await expect(face.locator(".insp-face-cell.is-quarter")).toHaveCount(4);
  await expect(face.locator(".insp-face-point")).toHaveCount(4);
  await expect(face.getByRole("combobox")).toHaveValue("Q1");
  await page.evaluate(() => window.__gui!.app.setResultMode("envelope"));
  await expect(face.getByRole("button", { name: "Peak" })).toBeVisible();
  await expect(face.getByRole("combobox")).toHaveValue("Q1");
  expect(await face.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1);
});

test("the model tree previews a fibre section without selecting a member", async ({ page }) => {
  await frame(page);
  await page.getByRole("treeitem", { name: /^Sections 3/ }).click();
  await page.getByRole("treeitem", { name: /1 · Fiber/ }).click();
  const drawing = page.locator(".browser-details .insp-fibre-canvas");
  await expect(drawing).toHaveAttribute("aria-label", /48 fibres/);
  await page.getByRole("treeitem", { name: /2 · Fiber/ }).click();
  await expect(drawing).toHaveAttribute("aria-label", /72 fibres/);
  await expect(page.locator(".browser-details .insp-fibre-key")).toHaveCount(2);
});

test("an isolated I-beam is pickable on its solid face", async ({ page }) => {
  await page.goto("/?api=mock&bench=1&renderer=webgl2");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByRole("button", { name: "Solid model" })).toBeEnabled();
  await page.evaluate(async () => {
    const { app, renderer } = window.__gui!;
    app.setSelection({ kind: "element", tag: 13 });
    await app.runCommand("viewport.isolateSelection");
    app.clearSelection();
    if (!renderer || !("setCamera" in renderer)) throw new Error("WebGL required");
    renderer.setCamera({ position: [3, -5, 3.5], target: [3, 0, 3.5], zoomFactor: 3 });
  });
  const viewport = page.locator(".vp-canvas");
  await expect
    .poll(() =>
      page.evaluate(() => {
        const renderer = window.__gui!.renderer!;
        return "setCamera" in renderer ? renderer.stats().visible?.solids : 0;
      }),
    )
    .toBe(1);
  const box = (await viewport.boundingBox())!;
  // Pick the web away from the centreline.
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2 + 8);
  await expect(page.locator(".panel-inspector")).toContainText("Element 13");
});

test("selection history restores groups and branches from a previous pick", async ({ page }) => {
  await frame(page);
  const back = page.getByRole("button", { name: /Previous selection/ });
  const next = page.getByRole("button", { name: /Next selection/ });
  await expect(back).toBeDisabled();
  await page.evaluate(() => {
    const app = window.__gui!.app;
    app.setSelection([
      { kind: "node", tag: 1 },
      { kind: "node", tag: 2 },
    ]);
    app.setSelection({ kind: "element", tag: 13 });
    app.setSelection({ kind: "element", tag: 13 });
  });
  await back.click();
  expect(await page.evaluate(() => [...window.__gui!.app.getState().selection.nodes])).toEqual([1, 2]);
  await next.click();
  expect(await page.evaluate(() => window.__gui!.app.getState().selection.primary)).toMatchObject({
    kind: "element",
    tag: 13,
  });
  await page.keyboard.press("Backspace");
  await expect(next).toBeEnabled();
  await page.keyboard.press("Shift+Backspace");
  await expect(next).toBeDisabled();
  await back.click();
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "node", tag: 3 }));
  await expect(next).toBeDisabled();
  await page.evaluate(() => window.__gui!.app.openScript("examples/shells/plate_mitc4.tcl"));
  await expect(back).toBeDisabled();
});

test("rewind reuses earlier storey profiles", async ({ page }) => {
  await frame(page);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(16);
  expect(
    await page.evaluate(async () => {
      const app = window.__gui!.app;
      await app.loadStoreyProfile(1);
      const first = app.storeyProfile(1)?.data;
      for (let i = 2; i <= 16; i++) await app.loadStoreyProfile(i);
      await app.loadStoreyProfile(1);
      return !!first && app.storeyProfile(1)?.data === first;
    }),
  ).toBe(true);
});

test("replaying a recorded interval keeps mean translation with the model", async ({ page }) => {
  await frame(page);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(48);
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.seekFrame(1);
    await app.runCommand("focus.storeys");
  });
  await expect(page.locator(".storeys-note")).toContainText("recorded step");
  const result = await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.setSpeed(1);
    app.play();
    const samples: number[] = [];
    const until = performance.now() + 4000;
    while (performance.now() < until) {
      await new Promise(requestAnimationFrame);
      const head = app.getPlayhead();
      const address = app.frameAddress(head.shownFrame);
      const note = document.querySelector(".storeys-note")?.textContent;
      const plotted = note?.match(/· F(\d+)/);
      if (plotted && address && head.shownFrame > 2) samples.push(address.frame - Number(plotted[1]));
      if (head.shownFrame >= 26) break;
    }
    app.pause();
    return samples;
  });
  expect(result.length).toBeGreaterThan(4);
  expect(result.filter((n) => n < 0)).toEqual([]);
  expect(result.filter((n) => n > 2).length).toBeLessThan(result.length / 4);
});

test("material response follows the selected fibre across integration points", async ({ page }) => {
  await frame(page);
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 1 }));
  await page.locator(".insp-chip").filter({ hasText: "Steel02" }).click();
  await expect(page.locator(".insp-matresp-mark")).toHaveCount(2);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  const recorded = page.locator(".insp-matresp-loop");
  await expect(recorded).toBeVisible({ timeout: 12000 });
  await expect(page.locator(".insp-matresp-ref")).toHaveCount(0);
  await page.getByLabel("Compare with reference").check();
  await expect(page.locator(".insp-matresp-ref")).toBeVisible();
  const fibre = page.getByRole("button", { name: /Recorded fibre/ });
  await fibre.click();
  await page.getByRole("option", { name: /IP 2/ }).first().click();
  await expect(page.locator(".insp-matresp-caption")).toContainText("Recorded · IP 2");
  await expect(recorded).toBeVisible();
});

test("zero frames do not pin the auto scale of profiles or time histories", async ({ page }) => {
  await frame(page);
  const bounds = await page.evaluate(async () => {
    const { createChart }: BrowserModules = await import("/__playwright_modules.js" as string);
    return Promise.all(
      [true, false].map(async (profile) => {
        const data = (v: number) => [{ x: profile ? [0, v] : [0, 1], y: profile ? [0, 1] : [0, v] }];
        const chart = createChart({
          holdKey: "live",
          ...(profile ? { mode: "profile" as const } : {}),
          series: data(0),
        });
        Object.assign(chart.el.style, { width: "360px", height: "200px", position: "fixed", top: "0" });
        document.body.append(chart.el);
        await new Promise(requestAnimationFrame);
        await new Promise(requestAnimationFrame);
        const range = (v: number) => {
          chart.setSeries(data(v));
          chart.redraw();
          const view = chart.view()!;
          return profile ? view.x1 - view.x0 : view.y1 - view.y0;
        };
        const ranges = [range(0), range(0.00002), range(0.0006), range(0)];
        chart.destroy();
        return ranges;
      }),
    );
  });
  for (const [zero, small, large, again] of bounds) {
    expect(zero).toBeGreaterThan(0);
    expect(small).toBeLessThan(0.0001);
    expect(large).toBeGreaterThanOrEqual(0.0006);
    expect(again).toBe(large);
  }
});

test("hidden result tabs release the previous model before their first paint", async ({ page }) => {
  await frame(page);
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.setSelection({ kind: "element", tag: 1 });
    await app.run({ capture: { preset: "full" } });
  });
  const panels = [
    ["focus.member", ".member-plots canvas"],
    ["response.global", ".response-detail canvas"],
    ["focus.storeys", ".storeys-profiles canvas"],
  ];
  for (const [command, selector] of panels) {
    await page.evaluate((id) => window.__gui!.app.runCommand(id), command);
    await expect(page.locator(selector).first()).toBeVisible();
  }
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    await app.runCommand("focus.console");
    await app.cancel();
  });
  await expect
    .poll(() => page.evaluate(() => window.__gui!.app.getState().run.status))
    .toMatch(/cancelled|completed/);
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    await app.openScript("examples/frames/portal2d_dynamic.tcl");
    await app.run({ capture: { preset: "full" } });
  });
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(0);
  // Check before reveal. Waiting for visibility would miss the stale frame before ResizeObserver fires.
  const charts = page.locator(panels.map(([, selector]) => selector).join(", "));
  expect(await charts.count()).toBe(0);
  await page.evaluate(() => window.__gui!.app.runCommand("focus.member"));
  await expect(page.locator(".member-detail")).toContainText("Pick a member");
  await page.evaluate(() => window.__gui!.app.runCommand("response.global"));
  await expect(page.locator(".response-detail canvas").first()).toBeVisible();
});
