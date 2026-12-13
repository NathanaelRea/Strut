import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";
import { studyResponse } from "../src/shell/batch-results.js";

test("study displacement uses retained samples and a one-based frame within the run domain", () => {
  expect(
    studyResponse({
      firstFrame: 20,
      count: 24,
      next: 24,
      times: [0.1, 0.2, 0.3, 0.4],
      peaks: [1, 4, 4, 2],
    }),
  ).toEqual({ peak: 4, frame: 2, time: 0.2, final: 2, endTime: 0.4, frames: 4 });
  expect(studyResponse({ firstFrame: 20, count: 20, next: 20, times: [], peaks: [] })).toMatchObject({
    peak: undefined,
    frame: undefined,
    time: undefined,
    frames: 0,
  });
  expect(studyResponse({ firstFrame: 0, count: 1, next: 1, times: [0], peaks: [0] })).toMatchObject({
    peak: 0,
    frame: 1,
    time: 0,
    final: 0,
  });
});

test("a study sorts outcomes, plots fixed-parameter sensitivity, exports and opens results", async ({
  page,
}) => {
  const requests: { E: number; scale: number }[] = [];
  await page.route("**/api/scripts/source?*", async (route) => {
    const response = await route.fetch();
    const source = await response.json();
    await route.fulfill({ json: { ...source, text: source.text + "\n# {{E}} {{scale}}\n" } });
  });
  await page.route("**/api/runs", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    requests.push(route.request().postDataJSON().parameters);
    await route.fulfill({ json: { runId: "study-" + requests.length } });
  });
  await page.route(/\/api\/runs\/study-\d+\/events\?/, async (route) => {
    const n = Number(
      route
        .request()
        .url()
        .match(/study-(\d+)/)[1],
    );
    await route.fulfill({
      json: {
        status: "completed",
        next: 1,
        events: [
          {
            seq: 0,
            ms: 1,
            kind: "analyze",
            call: 1,
            command: "analyze",
            rc: n === 4 ? -1 : 0,
            time: 0.3,
            frames: 3,
          },
        ],
      },
    });
  });
  await page.route(/\/api\/runs\/study-\d+\/frames\/meta\?/, async (route) => {
    const n = Number(
      route
        .request()
        .url()
        .match(/study-(\d+)/)[1],
    );
    const { E, scale } = requests[n - 1];
    const peak = E * scale * 2;
    const since = Number(new URL(route.request().url()).searchParams.get("since"));
    const start = Math.max(0, since - 20);
    await route.fulfill({
      json: {
        firstFrame: 20,
        count: 23,
        next: 23,
        times: [0.1, 0.2, 0.3].slice(start),
        peaks: [0, peak, peak / 2].slice(start),
      },
    });
  });
  await page.route(/\/api\/runs\/study-\d+\/model-metadata$/, (route) =>
    route.fulfill({
      json: {
        units: { length: "mm", time: "s" },
        groups: [],
        levels: [],
        patterns: [],
        timeSeries: [],
        verticalAxis: 2,
        levelSource: "none",
      },
    }),
  );

  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  await page.evaluate(() => window.__gui.app.runCommand("batch.sweep"));
  const dialog = page.getByRole("dialog", { name: "Batch runs" });
  await dialog.getByRole("checkbox", { name: "Show each run as it starts" }).press("Space");
  await dialog.getByLabel("Values for E").fill("1, 2");
  await dialog.getByLabel("Values for scale").fill("1, 2");
  await dialog.getByRole("button", { name: "Queue 4 runs" }).click();
  await dialog.getByRole("radio", { name: "Study results" }).click();
  const study = dialog.getByRole("region", { name: "Study results" });
  const table = study.getByRole("table", { name: "Study outcomes" });
  const rows = table.locator("tbody tr");
  await expect(study).toContainText("4 of 4 cases finished · 1 failed");
  await expect(rows).toHaveCount(4);
  await expect(rows.nth(3)).toContainText("One or more analysis calls failed");
  await expect(rows.nth(3)).toHaveText(/Failed calls.*—/);
  await expect(rows.first().getByRole("cell").nth(4)).toHaveText(/2\s*mm/);
  await expect(rows.first().getByRole("cell").nth(5)).toHaveText("2");
  await expect(rows.first().getByRole("cell").nth(6)).toHaveText(/0.2\s*s/);

  const sort = table.getByRole("button", { name: "Peak displacement" });
  await sort.click();
  await sort.click();
  await expect(rows.first().getByRole("cell").first()).toHaveText("2");
  await expect(rows.last().getByRole("cell").first()).toHaveText("4");

  await expect(study.getByRole("img", { name: "Peak displacement vs E" })).toBeVisible();
  await study.getByLabel("Hold fixed").selectOption({ label: "scale=1" });
  await expect(study).toContainText("Average sensitivity 2 mm per unit of E (1 to 2)");
  await study.getByLabel("Hold fixed").selectOption({ label: "scale=2" });
  await expect(study).toContainText("Sensitivity requires two completed cases");
  await study.getByLabel("Hold fixed").selectOption({ label: "scale=1" });
  await study.getByLabel("Response", { exact: true }).selectOption("final");
  await expect(study).toContainText("Average sensitivity 1 mm per unit of E (1 to 2)");

  const download = page.waitForEvent("download");
  await study.getByRole("button", { name: "Export CSV" }).click();
  const exported = await download;
  expect(exported.suggestedFilename()).toBe("study-results.csv");
  const csv = await readFile(await exported.path(), "utf8");
  expect(csv).toContain("Case,E,scale,Outcome,Peak displacement,Peak frame,Peak time");
  expect(csv).toContain("1,1,1,completed,2,2,0.2,1,0.3,3,mm,s,");
  expect(csv).toContain("completed-with-failures,,,,,");
  expect(csv).toContain("One or more analysis calls failed");

  await rows.first().getByRole("button", { name: "Open run" }).click();
  await expect(dialog).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => window.__gui.app.getState().run.id)).toBe("study-2");

  await page.evaluate(() => window.__gui.app.runCommand("batch.study"));
  await table.locator("tbody tr").first().getByRole("button", { name: "Compare" }).click();
  await expect(dialog).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => window.__gui.app.getState().run.id)).toBe("study-1");
  await expect(page.getByRole("radio", { name: "Compare" })).toBeChecked();
  await expect(page.getByText("No baseline pinned", { exact: true })).toBeVisible();
});
