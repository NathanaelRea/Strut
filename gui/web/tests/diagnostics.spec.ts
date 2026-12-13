import { test, expect, type Page } from "@playwright/test";

// The mock seeds 64 diagnostics events: 60 opens, inspections and runs of three scripts, then the
// broken fixture's inspection succeeding, failing twice (both regressions) and succeeding again.
const mock = "/?api=mock&bench=1&renderer=canvas2d";
const BROKEN = "tests/fixtures/broken/missing_material.tcl";
const BOOKMARKS = "mock.strut.gui.script-bookmarks.v1";

const tools = (page: Page) => page.locator(".con-diag-tools");
const rows = (page: Page) => page.locator(".con-diag .ui-grid-row:visible");
const detail = (page: Page) => page.locator(".con-diag-detail");

async function pick(page: Page, control: string, option: string) {
  await tools(page)
    .getByRole("button", { name: new RegExp(`^${control}:`) })
    .click();
  await page.getByRole("option", { name: option, exact: true }).click();
}

test("Welcome opens the diagnostics history, which pages through every event", async ({ page }) => {
  await page.goto(mock);
  await page.getByRole("button", { name: "Diagnostics", exact: true }).click();
  await expect(page.getByRole("radio", { name: "Diagnostics" })).toBeChecked();
  await expect(tools(page).locator(".con-diag-range")).toHaveText("1–50 of 64");
  await expect(tools(page).getByRole("button", { name: "Newer events" })).toBeDisabled();
  // Newest first: the broken fixture's resolving inspection leads, and is selected.
  await expect(rows(page).first()).toContainText("Succeeded");
  await expect(detail(page)).toContainText("missing_material.tcl");
  await expect(detail(page)).toContainText("Material 1 is defined but unused");

  await tools(page).getByRole("button", { name: "Older events" }).click();
  await expect(tools(page).locator(".con-diag-range")).toHaveText("51–64 of 64");
  await expect(tools(page).getByRole("button", { name: "Older events" })).toBeDisabled();
  await tools(page).getByRole("button", { name: "Newer events" }).click();
  await expect(tools(page).locator(".con-diag-range")).toHaveText("1–50 of 64");
});

test("filters by kind, status, regressions, resolved and search", async ({ page }) => {
  await page.goto(mock);
  await page.evaluate(() => window.__gui!.app.runCommand("console.diagnostics"));
  await expect(tools(page).locator(".con-diag-range")).toHaveText("1–50 of 64");

  await pick(page, "Status", "Regressions");
  await expect(tools(page).locator(".con-diag-range")).toHaveText("1–2 of 2");
  await expect(rows(page)).toHaveCount(2);
  await expect(rows(page).first()).toContainText("Failed · regression");
  await expect(detail(page)).toContainText('can\'t read "Fy": no such variable');
  await expect(detail(page)).toContainText(`${BROKEN}:5`);
  await expect(detail(page)).toContainText("mock 1.0.0");

  await pick(page, "Status", "Resolved");
  await expect(rows(page)).toHaveCount(2);
  await expect(rows(page).first()).toContainText("resolved");

  await pick(page, "Status", "Failed");
  await expect(rows(page)).toHaveCount(2);

  await pick(page, "Status", "Any status");
  await pick(page, "Kind", "Runs");
  await expect(tools(page).locator(".con-diag-range")).toHaveText("1–20 of 20");
  await rows(page).first().click();
  await expect(detail(page)).toContainText("Stages 2");
  await expect(detail(page)).toContainText("analysis");
  await expect(detail(page).getByRole("button", { name: "Show run" })).toBeHidden();

  await pick(page, "Kind", "All kinds");
  await tools(page).getByRole("searchbox", { name: "Search diagnostics" }).fill("missing_material");
  await expect(tools(page).locator(".con-diag-range")).toHaveText("1–4 of 4");
  await tools(page).getByRole("searchbox", { name: "Search diagnostics" }).fill("no-such-script-anywhere");
  await expect(page.locator(".con-diag")).toContainText("No events match");
});

test("opens a recorded model, copies an event and records new inspections", async ({ page }) => {
  await page.goto(mock);
  await page.evaluate(() => window.__gui!.app.runCommand("console.diagnostics"));
  await tools(page).getByRole("searchbox", { name: "Search diagnostics" }).fill("portal2d");
  await expect(detail(page)).toContainText("portal2d_dynamic.tcl");
  await expect(rows(page).first()).toContainText("portal2d_dynamic.tcl");

  await detail(page).getByRole("button", { name: "Copy" }).click();
  await expect(page.locator(".ui-toast")).toContainText("Copied diagnostics event");

  await detail(page).getByRole("button", { name: "Open model" }).click();
  await expect(page.locator(".shell-crumb-name")).toHaveText("portal2d_dynamic.tcl");

  // Opening the model inspected it; the refreshed history lists that inspection first.
  await page.evaluate(() => window.__gui!.app.runCommand("console.diagnostics"));
  await expect(tools(page).locator(".con-diag-range")).toHaveText(/of 2[2-9]$/);
  await expect(page.locator('.con-diag .ui-grid-row[aria-rowindex="2"]:visible')).toContainText("Inspection");
});

test("scripts can be bookmarked with a note that persists", async ({ page }) => {
  await page.goto(mock);
  await page.locator(".shell-recent").first().click();
  const name = await page.evaluate(() => window.__gui!.app.getState().script!.name);
  await page.evaluate(() => window.__gui!.app.runCommand("scripts.bookmark-note"));
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("textbox").fill("Check the roof drift");
  await dialog.getByRole("button", { name: "Save" }).click();

  await page.evaluate(() => window.__gui!.app.runCommand("focus.scripts"));
  const bookmarks = page.locator(".scripts-tree .ui-tree-row:visible").filter({ hasText: "Bookmarks" });
  await expect(bookmarks).toContainText("1");
  const row = page.locator(".scripts-tree .ui-tree-row:visible").filter({ hasText: "Check the roof drift" });
  await expect(row).toContainText(name);

  const saved = JSON.parse((await page.evaluate((key) => localStorage.getItem(key), BOOKMARKS)) ?? "[]");
  expect(saved).toMatchObject([{ note: "Check the roof drift" }]);

  // Search matches the note.
  await page.locator(".scripts-head input").first().fill("roof drift");
  await expect(row).toBeVisible();
  await page.locator(".scripts-head input").first().fill("");

  await page.reload();
  await page.locator(".shell-recent").first().click();
  await page.evaluate(() => window.__gui!.app.runCommand("focus.scripts"));
  await expect(row).toContainText(name);

  await row.click({ button: "right" });
  await page.getByRole("menuitem", { name: "Remove bookmark" }).click();
  await expect(bookmarks).toHaveCount(0);
});
