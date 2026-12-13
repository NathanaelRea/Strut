import { expect, test } from "@playwright/test";

const mock = "/?api=mock&renderer=canvas2d";
test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});

test("open a model, configure capture and finish a run", async ({ page }) => {
  await page.goto(mock);
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
  await page.getByRole("toolbar", { name: "Main" }).getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.locator(".shell-runstate")).toHaveText("Completed", { timeout: 35000 });
  await expect(page.locator(".panel-viewport canvas").first()).toBeVisible();
});

test("keyboard search opens Python scripts", async ({ page }) => {
  await page.goto(mock);
  await expect(page.locator(".shell-welcome-search")).toBeEnabled();
  await page.keyboard.press("Control+o");
  await page.keyboard.insertText("portal.py");
  await page.keyboard.press("Enter");
  await expect(page.locator(".shell-crumb-name")).toHaveText("portal.py");
});

test("a broken model offers recovery", async ({ page }) => {
  await page.goto(mock);
  await page.locator(".shell-welcome-search").click();
  await page.keyboard.insertText("missing_material.tcl");
  await page.keyboard.press("Enter");
  await expect(page.locator(".shell-failure")).toContainText("did not build a model");
  await page.getByRole("button", { name: "Open another script" }).click();
  await expect(page.getByPlaceholder(/Search .*scripts by name or folder, or paste/)).toBeVisible();
});

test("HTTP adapter loads the catalog and inspects a fixture", async ({ page }) => {
  await page.goto("/?renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toContainText(".tcl");
  await expect(page.locator(".panel-browser")).toContainText("Nodes");
});

test("welcome fits a narrow window and respects the theme override", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 760 });
  await page.goto(mock + "&theme=dark");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator(".shell-welcome-search")).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("WebGL draws the model and exposes a working camera", async ({ page }) => {
  await page.goto("/?api=mock&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-status")).toContainText("WebGL2");
  await expect.poll(() => page.evaluate(() => window.__gui?.renderer?.stats().drawCalls)).toBeGreaterThan(0);
  await page.keyboard.press("f");
  await expect(page.locator(".panel-viewport canvas").first()).toBeVisible();
});

test("mock examples stay out of the local script history", async ({ page }) => {
  await page.goto(mock);
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toHaveText("frame3d_pushover.tcl");
  await page.goto("/?renderer=canvas2d");
  await expect(page.locator(".shell-welcome-search")).toBeEnabled();
  await expect(page.locator(".shell-recents")).not.toContainText("frame3d_pushover.tcl");
});
