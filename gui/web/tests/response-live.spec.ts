import { expect, test, type ElementHandle, type Locator, type Page } from "@playwright/test";

// Live regressions for the Response panel. The mock API streams a 10-step static call and then
// a 600-step transient call over about 20 s, so every test runs while results are still arriving.
// Each data refresh (manifest update) must update the shown charts, readout and peaks in place:
// open dropdowns stay open, choices stick, focus stays put and nothing blanks or remounts.

interface PanelStats {
  frames: number;
  blankFrames: number;
  placeholderFrames: number;
  removedCharts: number;
  removedControls: number;
  closedMenus: number;
}
interface ResponseProbe {
  refreshes: number;
  stats: PanelStats;
  reset(): void;
}
declare global {
  interface Window {
    __responseLive?: ResponseProbe;
  }
}

const panel = (page: Page) => page.locator(".response-detail");
const charts = (page: Page) => panel(page).locator(".response-plot .ui-chart-plot");
const readout = (page: Page) => panel(page).locator(".response-readout");
const control = (page: Page, name: string) =>
  panel(page).getByRole("button", { name: new RegExp("^" + name + ": ") });

async function startLive(page: Page) {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    const probe = { refreshes: 0 } as ResponseProbe;
    window.__responseLive = probe;
    app.select(
      (s) => s.fields.manifest.data,
      () => probe.refreshes++,
    );
    app.setSelection({ kind: "element", tag: 1 });
    await app.run({ capture: { preset: "full" } });
    await app.runCommand("focus.response");
  });
  // Work in the long transient call so later refreshes never change the analysis call.
  await expect
    .poll(() =>
      page.evaluate(() => {
        const app = window.__gui!.app;
        return app.frameAddress(app.getPlayhead().frame)?.call ?? 0;
      }),
    )
    .toBe(2);
}

/** Count DOM churn in the panel on every animation frame from now on. */
async function watchPanel(page: Page) {
  await page.evaluate(() => {
    const probe = window.__responseLive!;
    const root = document.querySelector(".response-detail")!;
    const fresh = (): PanelStats => ({
      frames: 0,
      blankFrames: 0,
      placeholderFrames: 0,
      removedCharts: 0,
      removedControls: 0,
      closedMenus: 0,
    });
    probe.stats = fresh();
    probe.reset = () => {
      probe.stats = fresh();
    };
    const count = (node: Element, selector: string) =>
      Number(node.matches(selector)) + node.querySelectorAll(selector).length;
    new MutationObserver((records) => {
      for (const record of records)
        for (const node of record.removedNodes)
          if (node instanceof Element) {
            probe.stats.removedCharts += count(node, ".ui-chart");
            probe.stats.removedControls += count(node, ".ui-select, input, .ui-btn--toggle");
          }
    }).observe(root, { childList: true, subtree: true });
    new MutationObserver((records) => {
      for (const record of records)
        for (const node of record.removedNodes)
          if (node instanceof Element && node.matches(".ui-menu")) probe.stats.closedMenus++;
    }).observe(document.body, { childList: true });
    const sample = () => {
      probe.stats.frames++;
      if (!root.querySelector(".response-plot .ui-chart")) probe.stats.blankFrames++;
      if (root.querySelector(".ui-empty") || /Loading response/.test(root.textContent ?? ""))
        probe.stats.placeholderFrames++;
      requestAnimationFrame(sample);
    };
    requestAnimationFrame(sample);
  });
}

async function stats(page: Page) {
  return page.evaluate(() => window.__responseLive!.stats);
}
async function resetStats(page: Page) {
  await page.evaluate(() => window.__responseLive!.reset());
}

/** Wait for at least n more live data refreshes while the run is still going. */
async function refreshes(page: Page, n = 3) {
  const start = await page.evaluate(() => window.__responseLive!.refreshes);
  await expect
    .poll(() => page.evaluate(() => window.__responseLive!.refreshes), { timeout: 15000 })
    .toBeGreaterThanOrEqual(start + n);
  expect(await page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("running");
}

async function connected(...handles: ElementHandle[]) {
  return Promise.all(handles.map((h) => h.evaluate((node) => node.isConnected)));
}

async function pick(page: Page, name: string, option: string) {
  await control(page, name).click();
  await page.getByRole("listbox").getByRole("option", { name: option, exact: true }).click();
  await expect(control(page, name)).toHaveAccessibleName(name + ": " + option);
}

async function chartPixels(chart: Locator) {
  return chart.evaluate((plot) => plot.querySelector<HTMLCanvasElement>(".ui-chart-base")!.toDataURL());
}

async function csvRows(page: Page) {
  const download = page.waitForEvent("download");
  await panel(page).getByRole("button", { name: "CSV", exact: true }).click();
  const file = await (await download).path();
  const { readFileSync } = await import("node:fs");
  return readFileSync(file, "utf8").trim().split(/\r?\n/);
}

/** The readout must describe the frame the model shows, not an older sample. */
async function expectReadoutAtPlayhead(page: Page) {
  await expect
    .poll(() =>
      page.evaluate(() => {
        const app = window.__gui!.app;
        const label = app.frameAddress(app.getPlayhead().shownFrame)?.label ?? "?";
        const text = document.querySelector(".response-readout")?.textContent ?? "";
        return text.startsWith(label + " ") ? "ok" : text + " ≠ " + label;
      }),
    )
    .toBe("ok");
}

const timeOf = (text: string) => Number(/· t (-?[\d.]+(?:e[-+]?\d+)?)/.exec(text)?.[1] ?? NaN);

test.describe("live Response panel", () => {
  test.describe.configure({ timeout: 60000 });

  test("structure Direction dropdown stays open and keeps Y across live refreshes", async ({ page }) => {
    await startLive(page);
    await pick(page, "Response source", "Structure · base shear");
    await expect(charts(page)).toHaveCount(1);
    await expect(charts(page)).toHaveAttribute("aria-label", /Base Fx against Ux/);
    await watchPanel(page);

    // The reported bug: an open Direction menu closed on every live refresh.
    const direction = control(page, "Direction");
    await direction.click();
    const listbox = page.getByRole("listbox");
    await expect(listbox).toBeVisible();
    const handles = [
      await direction.elementHandle(),
      await listbox.elementHandle(),
      await charts(page).elementHandle(),
      await readout(page).elementHandle(),
    ] as ElementHandle[];
    const before = await chartPixels(charts(page));
    await refreshes(page, 3);
    await expect(listbox).toBeVisible();
    await expect(direction).toHaveAttribute("aria-expanded", "true");
    await expect(listbox.getByRole("option", { name: "X", exact: true })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(await connected(...handles)).toEqual([true, true, true, true]);
    // The mounted chart redrew with the new samples instead of being replaced.
    expect(await chartPixels(charts(page))).not.toBe(before);

    // The pick made after several refreshes still lands and sticks.
    await listbox.getByRole("option", { name: "Y", exact: true }).click();
    await expect(listbox).toBeHidden();
    await expect(direction).toHaveAccessibleName("Direction: Y");
    await expect(charts(page)).toHaveAttribute("aria-label", /Base Fy against Uy/);
    await expect(readout(page)).toContainText("Base Fy");
    const rows = await csvRows(page);
    expect(rows.some((row) => row.includes("Base Fy"))).toBe(true);
    expect(rows.some((row) => row.includes("Base Fx"))).toBe(false);

    await resetStats(page);
    const chosen = [
      await direction.elementHandle(),
      await charts(page).elementHandle(),
      await readout(page).elementHandle(),
    ] as ElementHandle[];
    const text = await readout(page).innerText();
    await refreshes(page, 3);
    await expect(direction).toHaveAccessibleName("Direction: Y");
    await expect(charts(page)).toHaveAttribute("aria-label", /Base Fy against Uy/);
    await expect(readout(page)).not.toHaveText(text);
    await expect(readout(page)).toContainText("Base Fy");
    expect(await connected(...chosen)).toEqual([true, true, true]);
    // The CSV follows the same in-place data: more samples, same quantity.
    const later = await csvRows(page);
    expect(later.length).toBeGreaterThan(rows.length);
    expect(later.some((row) => row.includes("Base Fx"))).toBe(false);
    const churn = await stats(page);
    expect(churn.frames).toBeGreaterThan(10);
    expect(churn).toMatchObject({
      blankFrames: 0,
      placeholderFrames: 0,
      removedCharts: 0,
      removedControls: 0,
    });

    // The Direction menu also survives the run ending while it is open.
    await direction.click();
    await expect(listbox).toBeVisible();
    await page.evaluate(() => window.__gui!.app.cancel());
    await expect
      .poll(() => page.evaluate(() => window.__gui!.app.getState().run.status))
      .toMatch(/cancelled|completed/);
    await page.waitForTimeout(500);
    await expect(listbox).toBeVisible();
    await expect(direction).toHaveAccessibleName("Direction: Y");
    await page.keyboard.press("Escape");
    await expect(listbox).toBeHidden();
    await expect(charts(page)).toHaveAttribute("aria-label", /Base Fy against Uy/);
  });

  test("structure controls and chart never blank or remount during live refreshes", async ({ page }) => {
    await startLive(page);
    await pick(page, "Response source", "Structure · base shear");
    await expect(charts(page)).toHaveCount(1);
    await expect(readout(page)).toContainText("Base Fx");
    await watchPanel(page);
    const nodes = [
      await control(page, "Response source").elementHandle(),
      await control(page, "Direction").elementHandle(),
      await control(page, "Chart view").elementHandle(),
      await panel(page).getByRole("spinbutton", { name: "Displacement node" }).elementHandle(),
      await charts(page).elementHandle(),
      await readout(page).elementHandle(),
    ] as ElementHandle[];
    // Open and close another menu through a refresh: each open menu must survive it.
    await control(page, "Response source").click();
    await refreshes(page, 2);
    await expect(page.getByRole("listbox")).toBeVisible();
    await expect(page.getByRole("listbox").getByRole("option", { name: /Structure/ })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    await page.keyboard.press("Escape");
    await expect(page.getByRole("listbox")).toBeHidden();
    await resetStats(page);
    await refreshes(page, 3);
    expect(await connected(...nodes)).toEqual(nodes.map(() => true));
    const churn = await stats(page);
    expect(churn.frames).toBeGreaterThan(10);
    expect(churn).toEqual({
      frames: churn.frames,
      blankFrames: 0,
      placeholderFrames: 0,
      removedCharts: 0,
      removedControls: 0,
      closedMenus: 0,
    });
  });

  test("element Quantity pair and integration point persist across live refreshes", async ({ page }) => {
    await startLive(page);
    await expect(control(page, "Response source")).toHaveAccessibleName("Response source: Element 1");
    const pair = control(page, "Quantity pair");
    await expect(pair).toHaveAccessibleName("Quantity pair: Mz / curvatureZ");
    await expect(charts(page)).toHaveAttribute("aria-label", /Mz against curvatureZ/);
    await watchPanel(page);

    await pair.click();
    const listbox = page.getByRole("listbox");
    await expect(listbox).toBeVisible();
    const open = [
      await pair.elementHandle(),
      await listbox.elementHandle(),
      await charts(page).elementHandle(),
    ] as ElementHandle[];
    const before = await chartPixels(charts(page));
    await refreshes(page, 3);
    await expect(listbox).toBeVisible();
    await expect(pair).toHaveAttribute("aria-expanded", "true");
    expect(await connected(...open)).toEqual([true, true, true]);
    expect(await chartPixels(charts(page))).not.toBe(before);
    await listbox.getByRole("option", { name: "My / curvatureY", exact: true }).click();
    await expect(pair).toHaveAccessibleName("Quantity pair: My / curvatureY");
    await expect(charts(page)).toHaveAttribute("aria-label", /My against curvatureY/);

    // Move to the second integration point; both choices must survive later refreshes.
    const point = panel(page).getByRole("button", { name: "IP 2", exact: true });
    await point.click();
    await expect(point).toHaveAttribute("aria-pressed", "true");
    await expect(panel(page).locator(".response-strip .is-active")).toHaveAttribute(
      "title",
      "Integration point 2",
    );
    await expect(charts(page)).toHaveAttribute("aria-label", /against curvature/);
    const label = await control(page, "Quantity pair").getAttribute("aria-label");
    const axes = await charts(page).getAttribute("aria-label");

    await resetStats(page);
    const kept = [
      await control(page, "Quantity pair").elementHandle(),
      await point.elementHandle(),
      await charts(page).elementHandle(),
      await readout(page).elementHandle(),
    ] as ElementHandle[];
    const text = await readout(page).innerText();
    await refreshes(page, 3);
    await expect(control(page, "Quantity pair")).toHaveAttribute("aria-label", label!);
    await expect(point).toHaveAttribute("aria-pressed", "true");
    await expect(panel(page).getByRole("button", { name: "IP 1", exact: true })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
    await expect(charts(page)).toHaveAttribute("aria-label", axes!);
    await expect(readout(page)).not.toHaveText(text);
    expect(await connected(...kept)).toEqual([true, true, true, true]);
    expect(
      await page.evaluate(() => {
        const app = window.__gui!.app;
        return app.chosenResponsePair(1);
      }),
    ).toBeGreaterThan(0);
    const churn = await stats(page);
    expect(churn.frames).toBeGreaterThan(10);
    expect(churn).toMatchObject({
      blankFrames: 0,
      placeholderFrames: 0,
      removedCharts: 0,
      removedControls: 0,
      closedMenus: 0,
    });
  });

  for (const mode of ["structure", "element"] as const) {
    test(`${mode} samples advance smoothly with the playhead while data refreshes`, async ({ page }) => {
      await startLive(page);
      if (mode === "structure") await pick(page, "Response source", "Structure · base shear");
      await expect(charts(page)).toHaveCount(1);
      await expect
        .poll(() => page.evaluate(() => window.__gui!.app.getState().run.count), { timeout: 15000 })
        .toBeGreaterThan(60);
      await expect(readout(page)).toContainText("#2 transient");
      // Step back into recorded samples, then walk forward from the focused chart.
      await page.evaluate(() => {
        const app = window.__gui!.app;
        let frame = app.getPlayhead().frame;
        while (app.frameAddress(frame - 1)?.call === 2 && app.frameAddress(frame)!.step > 5) frame--;
        app.seekFrame(frame);
      });
      await expectReadoutAtPlayhead(page);
      await watchPanel(page);
      const chart = charts(page);
      await chart.focus();
      const kept = [await chart.elementHandle(), await readout(page).elementHandle()] as ElementHandle[];
      const frames: number[] = [];
      for (let i = 0; i < 8; i++) {
        const from = await page.evaluate(() => window.__gui!.app.getPlayhead().frame);
        await chart.press("ArrowRight");
        await expect
          .poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().frame))
          .toBeGreaterThan(from);
        await expectReadoutAtPlayhead(page);
        frames.push(await page.evaluate(() => window.__gui!.app.getPlayhead().frame));
        // Live data keeps arriving between key presses; focus and the stepping must survive it.
        if (i === 3) await refreshes(page, 2);
        await expect(chart).toBeFocused();
      }
      // Each press moves exactly one recorded sample.
      expect(frames.slice(1).map((f, i) => f - frames[i])).toEqual(frames.slice(1).map(() => 1));
      expect(await connected(...kept)).toEqual([true, true]);

      // Play the recorded samples: the readout tracks every shown frame without lagging behind.
      const trace = await page.evaluate(async () => {
        const app = window.__gui!.app;
        const samples: { readout: string; shown: string }[] = [];
        app.setSpeed(1);
        app.play();
        const until = performance.now() + 2000;
        while (performance.now() < until) {
          await new Promise(requestAnimationFrame);
          samples.push({
            readout: document.querySelector(".response-readout")?.textContent ?? "",
            shown: app.frameAddress(app.getPlayhead().shownFrame)?.label ?? "",
          });
        }
        app.pause();
        return samples;
      });
      const times = trace.map(({ readout }) => timeOf(readout));
      expect(times.every(Number.isFinite)).toBe(true);
      expect(new Set(times).size).toBeGreaterThan(10);
      expect(times.slice(1).filter((t, i) => t < times[i])).toEqual([]);
      const behind = trace.filter(({ readout, shown }) => !readout.startsWith(shown + " "));
      expect(behind.length).toBeLessThanOrEqual(trace.length / 10);
      expect(await connected(...kept)).toEqual([true, true]);
      const churn = await stats(page);
      expect(churn).toMatchObject({ blankFrames: 0, placeholderFrames: 0, removedCharts: 0 });
    });
  }

  test("time histories keep both charts and the Analysis call menu through live refreshes", async ({
    page,
  }) => {
    await startLive(page);
    await pick(page, "Response source", "Structure · base shear");
    await pick(page, "Chart view", "Time histories");
    await expect(charts(page)).toHaveCount(2);
    const call = control(page, "Analysis call");
    await expect(call).toHaveAccessibleName("Analysis call: Call 2 · transient");
    await expect(charts(page).first()).toHaveAttribute("aria-label", /Ux against Call 2 · Time/);
    await expect(charts(page).last()).toHaveAttribute("aria-label", /Base Fx against Call 2 · Time/);
    await watchPanel(page);

    await call.click();
    const listbox = page.getByRole("listbox");
    await expect(listbox.getByRole("option")).toHaveText(["Call 1 · static", "Call 2 · transient"]);
    const open = [
      await call.elementHandle(),
      await listbox.elementHandle(),
      await charts(page).first().elementHandle(),
      await charts(page).last().elementHandle(),
    ] as ElementHandle[];
    const before = await Promise.all([chartPixels(charts(page).first()), chartPixels(charts(page).last())]);
    await refreshes(page, 3);
    await expect(listbox).toBeVisible();
    await expect(call).toHaveAttribute("aria-expanded", "true");
    expect(await connected(...open)).toEqual([true, true, true, true]);
    const after = await Promise.all([chartPixels(charts(page).first()), chartPixels(charts(page).last())]);
    expect(after[0]).not.toBe(before[0]);
    expect(after[1]).not.toBe(before[1]);
    await expect(control(page, "Chart view")).toHaveAccessibleName("Chart view: Time histories");

    // Jump to the static call; the paused view stays there while the transient call grows.
    await listbox.getByRole("option", { name: "Call 1 · static", exact: true }).click();
    await expect(call).toHaveAccessibleName("Analysis call: Call 1 · static");
    await expect(charts(page)).toHaveCount(2);
    await expect(charts(page).first()).toHaveAttribute("aria-label", /Ux against Call 1 · t\* \(static\)/);
    await expect(readout(page)).toContainText("#1 static");
    await resetStats(page);
    const kept = [
      await call.elementHandle(),
      await control(page, "Chart view").elementHandle(),
      await charts(page).first().elementHandle(),
      await charts(page).last().elementHandle(),
      await readout(page).elementHandle(),
    ] as ElementHandle[];
    await refreshes(page, 3);
    await expect(call).toHaveAccessibleName("Analysis call: Call 1 · static");
    await expect(control(page, "Chart view")).toHaveAccessibleName("Chart view: Time histories");
    await expect(charts(page).first()).toHaveAttribute("aria-label", /Ux against Call 1 · t\* \(static\)/);
    await expect(readout(page)).toContainText("#1 static");
    expect(await connected(...kept)).toEqual([true, true, true, true, true]);
    const churn = await stats(page);
    expect(churn.frames).toBeGreaterThan(10);
    expect(churn).toMatchObject({
      blankFrames: 0,
      placeholderFrames: 0,
      removedCharts: 0,
      removedControls: 0,
    });

    // Returning to live follow brings the transient call back into the same mounted charts.
    await page.evaluate(() => window.__gui!.app.followLive());
    await expect(call).toHaveAccessibleName("Analysis call: Call 2 · transient");
    await expect(charts(page).first()).toHaveAttribute("aria-label", /Ux against Call 2 · Time/);
    await expect(readout(page)).toContainText("#2 transient");
  });
});
