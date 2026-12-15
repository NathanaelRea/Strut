import { expect, test } from "@playwright/test";

test("History folds older empty cancellations without discarding them", async ({ page }) => {
  // Hold mock elapsed time at zero, even on a slow CI worker.
  await page.setViewportSize({ width: 1024, height: 600 });
  await page.clock.setFixedTime(new Date("2026-01-01T12:00:00Z"));
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByText("frame3d_pushover.tcl").click();
  const bar = page.getByRole("toolbar", { name: "Main" });
  for (let i = 0; i < 3; i++) {
    await bar.getByRole("button", { name: "Run", exact: true }).click();
    await bar.getByRole("button", { name: "Cancel", exact: true }).click();
    await expect.poll(() => page.evaluate(() => window.__gui.app.getState().run.status)).toBe("cancelled");
  }
  await page
    .getByRole("tab", { name: /^Console/ })
    .first()
    .click();
  await page.getByRole("radio", { name: /^History/ }).click();
  const history = page.locator(".con-history");
  const rows = history.getByRole("row").filter({ hasText: "Cancelled" });
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toBeInViewport();
  await history.getByRole("button", { name: /Show 2 older cancelled/ }).click();
  await expect(rows).toHaveCount(3);
  await history.getByRole("button", { name: /Hide 2 older cancelled/ }).click();
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toBeInViewport();
  expect(await page.evaluate(() => window.__gui.app.getState().runHistory.data.length)).toBe(3);
});
