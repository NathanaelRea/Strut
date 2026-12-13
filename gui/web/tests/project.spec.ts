import { expect, test } from "@playwright/test";

test("switching between retained runs uses their own units and downloads a project", async ({ page }) => {
  await page.goto("/?bench=1&renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".panel-browser")).toContainText("Nodes");
  const path = await page.evaluate(() => window.__gui!.app.getState().script!.path);
  const ids: string[] = [];
  for (const length of ["cm", "mm"]) {
    const response = await page.request.post("/api/runs", {
      data: { path, units: { length }, capture: { preset: "quick" } },
    });
    expect(response.ok()).toBeTruthy();
    const { runId } = await response.json();
    ids.push(runId);
    await expect
      .poll(async () => (await (await page.request.get("/api/runs/" + runId + "/frames/meta")).json()).count)
      .toBeGreaterThan(0);
    await page.request.post("/api/runs/" + runId + "/cancel", { data: {} });
    await expect
      .poll(async () => (await (await page.request.get("/api/runs/" + runId + "/events")).json()).status)
      .toBe("cancelled");
  }
  await page.evaluate(async () => {
    await window.__gui!.app.loadRuns();
  });
  for (const [i, id] of ids.entries()) {
    await page.evaluate((id) => window.__gui!.app.displayRun(id), id);
    await expect
      .poll(() => page.evaluate(() => window.__gui!.app.getState().view.units.length))
      .toBe(["cm", "mm"][i]);
  }
  const zip = await page.request.get("/api/runs/" + ids[0] + "/project");
  expect(zip.headers()["content-type"]).toBe("application/zip");
  expect((await zip.body()).subarray(0, 4).toString("hex")).toBe("504b0304");
  for (const id of ids) await page.request.post("/api/runs/" + id + "/delete", { data: {} });
});

test("response updates while the first long analyze is still running", async ({ page }) => {
  await page.goto("/?bench=1&renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".panel-browser")).toContainText("Nodes");
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    await app.run({ capture: { preset: "quick" } });
    app.runCommand("console.monitor");
  });
  const tile = page.locator(".con-mon-tile").filter({ hasText: "Peak displacement" });
  await expect(tile).toBeVisible();
  const before = await tile.locator(".con-mon-note").innerText();
  await expect(tile.locator(".con-mon-note")).not.toHaveText(before);
  expect(await page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("running");
  const id = await page.evaluate(() => window.__gui!.app.getState().run.id);
  await page.request.post("/api/runs/" + id + "/cancel", { data: {} });
});
