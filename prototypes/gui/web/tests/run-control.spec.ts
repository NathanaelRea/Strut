import { expect, test, type Page } from "@playwright/test";

async function start(page: Page, mock = true) {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/?renderer=canvas2d&bench=1" + (mock ? "&api=mock" : ""));
  if (mock) await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  else await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    await app.run({ capture: { preset: "full" } });
    await app.runCommand("focus.storeys");
  });
  await expect.poll(() => count(page)).toBeGreaterThan(15);
}
const count = (page: Page) => page.evaluate(() => window.__gui!.app.getState().run.count);
async function envelope(page: Page) {
  await expect
    .poll(() =>
      page.evaluate(() => {
        const app = window.__gui!.app,
          e = app.storeyEnvelope();
        return (
          e?.ready &&
          e?.total === app.getState().run.count &&
          e.data.rows.some((r) => r.max.displacement?.length)
        );
      }),
    )
    .toBe(true);
  await expect(page.locator(".storeys-note")).toContainText("min–max");
}
for (const mock of [true, false]) {
  test("cancel computes Storeys over all retained steps " + (mock ? "mock" : "service"), async ({ page }) => {
    // The manifest and the final run event come from independent requests.
    if (!mock)
      await page.route("**/api/runs/*/fields", async (route) => {
        const response = await route.fetch();
        await route.fulfill({ response, json: { ...(await response.json()), status: "running" } });
      });
    await start(page, mock);
    await page.evaluate(() => window.__gui!.app.cancel());
    await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("cancelled");
    await envelope(page);
    if (!mock) {
      // Fake engine roof motion is 0.1 exp(-t) sin(10t), sampled every
      // 0.05 s. Its governing values occur well before cancellation.
      const roof = await page.evaluate(() =>
        window.__gui!.app.storeyEnvelope().data.rows.find((row) => row.z === 6),
      );
      expect(roof.maxFrames.displacement[0]).toBe(2);
      expect(roof.minFrames.displacement[0]).toBe(8);
      expect(roof.max.displacement[0]).toBeCloseTo(0.1 * Math.exp(-0.15) * Math.sin(1.5), 7);
      expect(roof.min.displacement[0]).toBeCloseTo(0.1 * Math.exp(-0.45) * Math.sin(4.5), 7);
    }
    await expect(
      page
        .locator(".storeys-readout button")
        .filter({ hasText: /· F[0-9]/ })
        .first(),
    ).toBeVisible();
    await page.locator("#storeys").getByText("Show step", { exact: true }).click();
    await expect(page.locator(".storeys-readout button").filter({ hasText: /· F[0-9]/ })).toHaveCount(0);
  });
}
for (const renderer of ["webgl2", "canvas2d"]) {
  test("mouse side buttons navigate selection without grabbing the model " + renderer, async ({ page }) => {
    await page.goto("/?api=mock&renderer=" + renderer + "&bench=1");
    await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
    await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
    await page.evaluate(() => {
      const app = window.__gui!.app;
      for (const tag of [1, 2, 3]) app.setSelection({ kind: "node", tag });
    });
    for (const [button, tag] of [
      [3, 2],
      [4, 3],
    ]) {
      const result = await page.locator(".vp-canvas").evaluate((canvas, button) => {
        let grabbed = false;
        const capture = canvas.setPointerCapture;
        canvas.setPointerCapture = () => {
          grabbed = true;
        };
        const sent = ["pointerdown", "mousedown", "pointerup", "mouseup", "auxclick"].map((name) => {
          const EventType = name.startsWith("pointer") ? PointerEvent : MouseEvent;
          return canvas.dispatchEvent(new EventType(name, { button, bubbles: true, cancelable: true }));
        });
        canvas.setPointerCapture = capture;
        return { grabbed, sent, tag: window.__gui!.app.getState().selection.primary?.tag };
      }, button);
      expect(result).toEqual({ grabbed: false, sent: [false, false, false, false, false], tag });
    }

    // Exercise Chromium's native mouse dispatch as well as the renderer
    // listeners above. The side buttons must leave browser history alone.
    await page.evaluate(() => history.pushState(null, "", "#viewport"));
    const session = await page.context().newCDPSession(page);
    const box = (await page.locator(".vp-canvas").boundingBox())!;
    for (const [button, tag] of [
      ["back", 2],
      ["forward", 3],
    ] as const) {
      for (const type of ["mousePressed", "mouseReleased"] as const) {
        await session.send("Input.dispatchMouseEvent", {
          type,
          button,
          x: box.x + box.width / 2,
          y: box.y + box.height / 2,
          clickCount: 1,
        });
      }
      await expect
        .poll(() => page.evaluate(() => window.__gui!.app.getState().selection.primary?.tag))
        .toBe(tag);
      await expect(page).toHaveURL(/#viewport$/);
    }
  });
}
for (const mock of [true, false]) {
  test(
    "pause freezes analysis, resume continues the same run and replaces the partial envelope " +
      (mock ? "mock" : "service"),
    async ({ page }) => {
      await start(page, mock);
      const id = await page.evaluate(() => window.__gui!.app.getState().run.id);
      const pause = page.getByRole("button", { name: "Pause analysis", exact: true });
      const resume = page.getByRole("button", { name: "Resume analysis", exact: true });
      await pause.click();
      await expect(resume).toBeVisible();
      await envelope(page);
      const n = await count(page);
      await page.evaluate(() => window.__gui!.app.seekFrame(1));
      await expect.poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().shownFrame)).toBe(1);
      expect(await count(page)).toBe(n);
      await resume.click();
      await expect.poll(() => count(page)).toBeGreaterThan(n + 5);
      expect(await page.evaluate(() => window.__gui!.app.storeyEnvelope()?.ready)).toBeFalsy();
      await pause.click();
      await expect(resume).toBeVisible();
      await envelope(page);
      expect(await page.evaluate(() => window.__gui!.app.getState().run.id)).toBe(id);
      await page.locator(".run-cancel").click();
      await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("cancelled");
      await envelope(page);
      await expect(resume).toHaveCount(0);
    },
  );
}
test("a paused server run can be reopened after a browser reload", async ({ page }) => {
  await start(page, false);
  await page.getByRole("button", { name: "Pause analysis", exact: true }).click();
  await expect(page.getByRole("button", { name: "Resume analysis", exact: true })).toBeVisible();
  const id = await page.evaluate(() => window.__gui!.app.getState().run.id);
  await page.reload();
  await expect
    .poll(() =>
      page.evaluate(
        (id) => window.__gui?.app.getState().runHistory.data?.find((r) => r.runId === id)?.paused,
        id,
      ),
    )
    .toBe(true);
  await page.evaluate((id) => window.__gui!.app.displayRun(id), id);
  await expect.poll(() => count(page)).toBeGreaterThan(15);
  const n = await count(page);
  await page.getByRole("button", { name: "Resume analysis", exact: true }).click();
  await expect.poll(() => count(page)).toBeGreaterThan(n + 3);
  await page.locator(".run-cancel").click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("cancelled");
});
