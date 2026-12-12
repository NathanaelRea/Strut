import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});

test("keyboard moves the section cut slider and the cut", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
  await page.getByRole("button", { name: /Section cut/ }).click();

  const slider = page.getByRole("slider", { name: "Cut position" });
  await expect(slider).toBeVisible();
  const clip = () =>
    page.evaluate(() => {
      const c = window.__gui!.app.getState().view.clip;
      return { enabled: !!c.enabled, position: Number(c.position) };
    });
  const now = async () => Number(await slider.getAttribute("aria-valuenow"));
  const min = Number(await slider.getAttribute("aria-valuemin"));
  const max = Number(await slider.getAttribute("aria-valuemax"));
  expect(max).toBeGreaterThan(min);
  const start = await clip();
  expect(start.enabled).toBe(true);
  expect(await now()).toBeCloseTo(start.position, 9);

  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await expect.poll(async () => (await clip()).position).toBeGreaterThan(start.position);
  expect(await now()).toBeCloseTo((await clip()).position, 9);

  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("ArrowLeft");
  await expect.poll(async () => (await clip()).position).toBeLessThan(start.position);
  expect(await now()).toBeCloseTo((await clip()).position, 9);

  await page.keyboard.press("Home");
  await expect.poll(async () => (await clip()).position).toBeCloseTo(min, 9);
  await expect.poll(now).toBeCloseTo(min, 9);

  await page.keyboard.press("End");
  await expect.poll(async () => (await clip()).position).toBeCloseTo(max, 9);
  await expect.poll(now).toBeCloseTo(max, 9);

  await page.keyboard.press("PageDown");
  await expect.poll(async () => (await clip()).position).toBeLessThan(max);
  await expect(slider).toBeFocused();
});
