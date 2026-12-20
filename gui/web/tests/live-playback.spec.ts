import { expect, test, type Page } from "@playwright/test";

const state = (page: Page) =>
  page.evaluate(() => {
    const app = window.__gui!.app,
      s = app.getState();
    return {
      status: s.run.status,
      count: s.run.count,
      mode: s.playback.mode,
      frame: app.getPlayhead().frame,
    };
  });

async function startLive(page: Page) {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/?renderer=canvas2d&bench=1&api=mock");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(async () => (await state(page)).count).toBeGreaterThan(20);
  const s = await state(page);
  expect(s.status).toBe("running");
  expect(s.mode).toBe("follow-live");
}

test("play button pauses and resumes a live run without rewinding", async ({ page }) => {
  await startLive(page);
  const transport = page.locator(".panel-transport");
  const pause = transport.getByRole("button", { name: "Pause", exact: true });
  const play = transport.getByRole("button", { name: "Play", exact: true });

  await pause.click();
  let s = await state(page);
  expect(s.mode).toBe("paused");
  expect(s.frame).toBeGreaterThan(10);
  await expect(play).toBeVisible();

  // Pause then Play at the live edge in one turn resumes following, never frame zero.
  const resumed = await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.followLive();
    const button = () =>
      document.querySelector<HTMLButtonElement>(
        ".panel-transport button[aria-label='Pause'], .panel-transport button[aria-label='Play']",
      )!;
    button().click();
    await new Promise((r) => requestAnimationFrame(r));
    button().click();
    return { mode: app.getState().playback.mode, frame: app.getPlayhead().frame };
  });
  expect(resumed.mode).toBe("follow-live");
  expect(resumed.frame).toBeGreaterThan(10);
  await expect(pause).toBeVisible();

  // Reverse playback still plays backwards from a paused live frame.
  await pause.click();
  const before = (await state(page)).frame;
  await page.evaluate(() => window.__gui!.app.setSpeed(-1));
  await play.click();
  expect((await state(page)).mode).toBe("playing");
  await expect(pause).toBeVisible();
  await expect.poll(async () => (await state(page)).frame).toBeLessThan(before);
  await pause.click();
  await page.evaluate(() => window.__gui!.app.setSpeed(1));

  // A completed run replays from the start, and loop keeps it playing.
  await expect.poll(async () => (await state(page)).status, { timeout: 30000 }).toBe("completed");
  await page.evaluate(() => {
    const app = window.__gui!.app;
    app.seekFrame(app.getState().run.count - 1);
  });
  await play.click();
  s = await state(page);
  expect(s.mode).toBe("playing");
  expect(s.frame).toBe(0);
  await pause.click();
  await page.evaluate(() => {
    const app = window.__gui!.app;
    app.setLoop(true);
    app.seekFrame(app.getState().run.count - 1);
  });
  await play.click();
  await expect.poll(async () => (await state(page)).frame).toBeLessThan(5);
  expect((await state(page)).mode).toBe("playing");

  // Space does nothing while a text field has focus.
  await page.getByRole("spinbutton", { name: "Deformation scale" }).first().focus();
  await page.keyboard.press("Space");
  expect((await state(page)).mode).toBe("playing");
});

test("envelope result mode says it covers the whole run", async ({ page }) => {
  await startLive(page);
  const mode = page.locator(".panel-transport").getByRole("button", { name: "Result mode" });
  await expect(mode).toHaveAttribute("data-tip", /whole run.*playhead/);
});

test("Δu subtracts the final static frame only during transient playback", async ({ page }) => {
  await startLive(page);
  const button = page.getByRole("button", { name: "Δu", exact: true });
  await page.evaluate(() => window.__gui!.app.pause());
  await expect(button).toBeEnabled();
  await expect(button).toHaveAttribute("data-tip", /Relative displacement/);
  await expect(button).toHaveAttribute("aria-pressed", "true");
  const difference = () =>
    page.evaluate(async () => {
      const app = window.__gui!.app;
      const index = app.getPlayhead().shownFrame;
      const raw = await app.frameCache.ensure(index);
      const base = await app.frameCache.ensure(9);
      const field = app.screenField();
      return {
        reference: field.gravityFrame,
        total: field.disp === raw,
        relative: field.disp.every((x, i) => x === Math.fround(raw[i] - base[i])),
      };
    });
  await expect.poll(difference).toEqual({ reference: 9, total: false, relative: true });
  await button.click();
  expect((await difference()).total).toBe(true);
  await button.click();
  await page.evaluate(() => window.__gui!.app.seekFrame(5));
  await expect(button).toBeDisabled();
  await expect.poll(difference).toMatchObject({ reference: null, total: true });
});
