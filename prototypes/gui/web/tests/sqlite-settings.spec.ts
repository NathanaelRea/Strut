import { expect, test } from "@playwright/test";

test("model settings and saved selections survive a fresh browser context", async ({ page, browser }) => {
  const url = "/?bench=1&renderer=canvas2d";
  await page.goto(url);
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".panel-browser")).toContainText("Nodes");
  const path = await page.evaluate(() => {
    const app = window.__gui!.app;
    app.setView({ units: { length: "cm" }, digits: 7 });
    const tag = app.currentModel().geometry!.nodeIds[0];
    app.setSelection({ kind: "node", tag });
    app.createGroup("SQLite selection");
    app.setSetting(
      "strut.gui.displayPresets.v1",
      JSON.stringify([{ name: "Database look", display: { nodes: true } }]),
    );
    return app.getState().script!.path;
  });
  await expect
    .poll(async () => (await (await page.request.get("/api/settings")).json())["strut.gui.displayPresets.v1"])
    .toContain("Database look");
  const other = await browser.newPage();
  try {
    await other.goto(page.url());
    await expect(other.locator(".shell-welcome-search")).toBeEnabled();
    await other.evaluate(async (path) => {
      const app = window.__gui!.app;
      await app.openScript(path);
    }, path);
    expect(
      await other.evaluate(() => {
        const app = window.__gui!.app;
        return [
          app.getState().view.units.length,
          app.getState().view.digits,
          app.groups().map((g) => g.name),
          app.getSetting("strut.gui.displayPresets.v1"),
        ];
      }),
    ).toEqual([
      "cm",
      7,
      expect.arrayContaining(["SQLite selection"]),
      expect.stringContaining("Database look"),
    ]);
  } finally {
    await other.close();
  }
});

test("legacy failed opens import once and display in the server history", async ({ page }) => {
  const path = "/missing/legacy-test.tcl";
  await page.addInitScript((path) => {
    localStorage.setItem(
      "strut.gui.open-failures.v1",
      JSON.stringify([{ path, message: "legacy message", firstAt: 100, lastAt: 140, repeats: 3 }]),
    );
  }, path);
  await page.goto("/?bench=1&renderer=canvas2d");
  await expect(page.locator(".shell-welcome-search")).toBeEnabled();
  await page.reload();
  await expect(page.locator(".shell-welcome-search")).toBeEnabled();
  const results = await (await page.request.get("/api/diagnostics?q=legacy-test")).json();
  expect(results.total).toBe(1);
  expect(results.items[0]).toMatchObject({ path, status: "failed", repeats: 3 });
  await page.getByRole("button", { name: "Diagnostics", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search diagnostics" }).fill("legacy-test");
  await expect(page.locator(".con-diag-detail")).toContainText("legacy message");
});
