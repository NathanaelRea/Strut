import { expect, test } from "@playwright/test";

test("member force diagram labels a held sample after End and catches up in place", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.setSelection({ kind: "element", tag: 1 });
    await app.run({ capture: { preset: "full" } });
  });
  const timeline = page.getByRole("slider", { name: "Run timeline" });
  const diagram = page.locator(".insp-results .is-member");
  const stamp = diagram.locator("small");
  await expect(diagram.locator("svg.insp-diag-svg")).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(30);

  await timeline.press("Home");
  await timeline.press("ArrowRight");
  const paused = await page.evaluate(() => {
    const app = window.__gui!.app;
    return app.frameAddress(app.getPlayhead().frame)!.label;
  });
  await expect(stamp).toHaveText("Sample · " + paused);
  const plot = await diagram.locator("svg.insp-diag-svg").elementHandle();

  // Gate only the force field after the seek, so geometry can reach the live edge first.
  await page.evaluate(() => {
    const app = window.__gui!.app;
    const cache = app.fieldCache;
    const get = cache.get;
    const ensure = cache.ensure;
    let release: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    cache.get = (name, frame) => (name === "memberForce" ? null : get(name, frame));
    cache.ensure = async (name, frame) => {
      if (name === "memberForce") await gate;
      return ensure(name, frame);
    };
    document.addEventListener(
      "release-force-field",
      () => {
        cache.get = get;
        cache.ensure = ensure;
        release();
      },
      { once: true },
    );
  });
  await timeline.press("End");
  await expect(stamp).toContainText("Sample held · " + paused + " · ");
  await expect(diagram).toHaveClass(/is-held/);
  expect(await plot!.evaluate((node) => node.isConnected)).toBe(true);
  const destination = await page.evaluate(() => window.__gui!.app.getPlayhead().frame);
  await page.evaluate(() => document.dispatchEvent(new Event("release-force-field")));
  await expect
    .poll(() =>
      page.evaluate((destination) => {
        const app = window.__gui!.app;
        const { frame, shownFrame } = app.getPlayhead();
        const text = document.querySelector(".insp-results .is-member small")?.textContent ?? "";
        if (app.getState().run.status !== "running" || app.getState().playback.mode !== "follow-live")
          return false;
        for (let at = destination; at <= shownFrame; at++) {
          const label = app.frameAddress(at)?.label;
          if (at === frame && at === shownFrame && text === "Sample · " + label) return true;
          if (text.startsWith("Sample held · " + label + " · ")) return true;
        }
        return false;
      }, destination),
    )
    .toBe(true);
  expect(await plot!.evaluate((node) => node.isConnected)).toBe(true);
});

test("a paused unsampled step labels the held force diagram as thinned", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.setSelection({ kind: "element", tag: 1 });
    await app.run({ capture: { preset: "full", quantities: { memberForce: { interval: 2 } } } });
  });
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(3);
  const timeline = page.getByRole("slider", { name: "Run timeline" });
  const diagram = page.locator(".insp-results .is-member");
  const stamp = diagram.locator("small");
  await timeline.press("Home");
  await expect(stamp).toHaveText(/^Sample · /);
  const first = await stamp.textContent();
  await timeline.press("ArrowRight");
  await expect(stamp).toHaveText(first!.replace("Sample", "Sample held") + " · thinned history");
  await expect(diagram.locator("svg.insp-diag-svg")).toBeVisible();
  await timeline.press("ArrowRight");
  await expect(stamp).toHaveText(/^Sample · /);
  await expect(stamp).not.toHaveText(first!);
});
