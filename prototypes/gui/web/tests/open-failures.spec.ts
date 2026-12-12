import { test, expect } from "@playwright/test";

const mock = "/?api=mock&bench=1&renderer=canvas2d";
const BROKEN = "tests/fixtures/broken/missing_material.tcl";
const GOOD = "examples/frames/portal2d_dynamic.tcl";
const KEY = "mock.strut.gui.open-failures.v1";

test("failed opens persist across reloads and count repeats", async ({ page }) => {
  await page.goto(mock);
  await page.evaluate(async (path) => {
    const app = window.__gui!.app;
    await app.openScript(path);
    await app.openScript(path);
  }, BROKEN);
  await page.evaluate(() => window.__gui!.app.runCommand("console.failed-opens"));
  const row = page.locator(".con-fail-row");
  await expect(row).toHaveCount(1);
  await expect(row).toContainText("missing_material.tcl");
  await expect(row).toContainText('can\'t read "Fy": no such variable');
  await expect(row).toContainText(`${BROKEN}:5`);
  await expect(row).toContainText("2 attempts");
  // Mock and HTTP sessions keep separate lists.
  expect(await page.evaluate(() => localStorage.getItem("strut.gui.open-failures.v1"))).toBeNull();

  await page.reload();
  const saved = await page.evaluate(() => window.__gui!.app.getState().openFailures);
  expect(saved).toMatchObject([{ path: BROKEN, file: BROKEN, line: 5, repeats: 2, resolvedAt: null }]);
  await expect(page.locator(".shell-recent").filter({ hasText: "missing_material.tcl" })).toHaveCount(0);
  await page.getByRole("button", { name: "Failed opens", exact: true }).click();
  await expect(page.getByRole("radio", { name: /Failed opens 1/ })).toBeVisible();
  await expect(page.locator(".con-fail-row")).toContainText("2 attempts");
});

test("a successful retry resolves the entry and Clear forgets everything", async ({ page }) => {
  await page.addInitScript(
    ([key, path]) => {
      if (sessionStorage.getItem("seeded")) return;
      sessionStorage.setItem("seeded", "1");
      const at = Date.parse("2026-12-01T10:00:00Z");
      localStorage.setItem(
        key,
        JSON.stringify([
          { path, message: "network hiccup", firstAt: at, lastAt: at, repeats: 3, resolvedAt: null },
        ]),
      );
    },
    [KEY, GOOD],
  );
  await page.goto(mock);
  await page.evaluate(() => window.__gui!.app.runCommand("console.failed-opens"));
  const row = page.locator(".con-fail-row");
  await expect(row).toContainText("Failing");
  await row.getByRole("button", { name: "Retry" }).click();
  await expect(page.locator(".shell-crumb-name")).toHaveText("portal2d_dynamic.tcl");
  await page.evaluate(() => window.__gui!.app.runCommand("console.failed-opens"));
  await expect(row).toContainText("Opened");
  await expect(row).toContainText("network hiccup");

  await page.reload();
  expect(await page.evaluate(() => window.__gui!.app.getState().openFailures[0].resolvedAt)).toBeGreaterThan(
    0,
  );
  await page.evaluate(() => window.__gui!.app.runCommand("console.failed-opens"));
  await page.locator(".con-tools").getByRole("button", { name: "Clear" }).click();
  await expect(page.locator(".con-fail")).toContainText("No failed opens");
  await page.reload();
  expect(await page.evaluate(() => window.__gui!.app.getState().openFailures)).toEqual([]);
});

test("an open superseded by a newer one is not recorded", async ({ page }) => {
  await page.goto(mock);
  await page.evaluate(
    async ([broken, good]) => {
      const app = window.__gui!.app;
      await Promise.all([app.openScript(broken), app.openScript(good)]);
    },
    [BROKEN, GOOD],
  );
  await expect(page.locator(".shell-crumb-name")).toHaveText("portal2d_dynamic.tcl");
  expect(await page.evaluate(() => window.__gui!.app.getState().openFailures)).toEqual([]);
});

test("path errors before inspection keep only the last 20 distinct files", async ({ page }) => {
  await page.goto(mock);
  const paths = await page.evaluate(async () => {
    const app = window.__gui!.app;
    for (let i = 0; i < 21; ++i) await app.openScript(`missing-${i}.txt`);
    return app.getState().openFailures.map((f) => f.path);
  });
  expect(paths).toEqual(Array.from({ length: 20 }, (_, i) => `missing-${20 - i}.txt`));
  await page.getByRole("button", { name: "Failed opens", exact: true }).click();
  await page.getByRole("button", { name: "Forget missing-20.txt" }).click();
  await expect(page.locator(".con-fail-row")).toHaveCount(19);
  await expect(page.locator(".con-fail-row").first()).toContainText("missing-19.txt");
});
