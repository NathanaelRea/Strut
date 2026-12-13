import { test, expect, type Page } from "@playwright/test";

// The catalog response is intercepted so the test does not depend on which parity cases are enabled.
const PARITY: Record<string, string> = {
  "frame_grid.tcl": "multi_batch_frame_grid",
  "plane_block.tcl": "multi_batch_plane_block",
};

async function load(page: Page, parity: Record<string, string>) {
  await page.route("**/api/scripts", async (route) => {
    const json = await (await route.fetch()).json();
    for (const row of json.scripts) {
      delete row.parityCase;
      if (row.group === "multi_batch" && parity[row.name]) row.parityCase = parity[row.name];
    }
    await route.fulfill({ json });
  });
  await page.goto("/?bench=1&renderer=canvas2d");
}

test("Parity examples narrows Quick Open and the Scripts panel without losing other scripts", async ({
  page,
}) => {
  await load(page, PARITY);
  await page.locator(".shell-welcome-search").click();
  const titles = page.locator(".ui-palette-title:visible");
  await expect(titles.first()).toBeVisible();
  expect(await titles.count()).toBeGreaterThan(2);

  const quickToggle = page.locator(".ui-palette-search").getByText("Parity examples");
  await expect(quickToggle).toBeVisible();
  await quickToggle.click();
  await expect(titles).toHaveCount(2);
  expect((await titles.allTextContents()).sort()).toEqual(["frame_grid.tcl", "plane_block.tcl"]);
  await expect(page.locator(".ui-palette-detail:visible").first()).toContainText("Parity");

  // A hidden match says which filter hides it.
  await page.keyboard.insertText("shell_wall");
  await expect(page.locator(".ui-palette-empty")).toContainText("Turn off Parity examples");
  await page.locator(".ui-palette-input").fill("frame_grid");
  await page.keyboard.press("Enter");
  await expect(page.locator(".shell-crumb-name")).toHaveText("frame_grid.tcl");

  // The filter is shared with the Scripts panel, which shows the same toggle checked.
  await page.evaluate(() => window.__gui!.app.runCommand("focus.scripts"));
  const panelToggle = page.locator(".scripts-parity input");
  await expect(panelToggle).toBeChecked();
  // Searching expands every folder so the leaves render.
  await page.locator(".scripts-head input").first().fill("multi_batch");
  const rows = page.locator(".scripts-tree .ui-tree-row:visible");
  await expect(rows.filter({ hasText: "plane_block.tcl" })).toContainText("Parity");
  await expect(rows.filter({ hasText: "shell_wall.tcl" })).toHaveCount(0);

  // Turning it off brings every script back, unmarked when it has no parity case.
  await page.locator(".scripts-parity").click();
  await expect(panelToggle).not.toBeChecked();
  await expect(rows.filter({ hasText: "shell_wall.tcl" })).toHaveCount(1);
  await expect(rows.filter({ hasText: "shell_wall.tcl" })).not.toContainText("Parity");
});

test("Parity examples stays hidden when the catalog reports no parity cases", async ({ page }) => {
  await load(page, {});
  await page.locator(".shell-welcome-search").click();
  await expect(page.locator(".ui-palette-title:visible").first()).toBeVisible();
  await expect(page.locator(".ui-palette-search").getByText("Show all files")).toBeVisible();
  await expect(page.locator(".ui-palette-search").getByText("Parity examples")).toBeHidden();
});
