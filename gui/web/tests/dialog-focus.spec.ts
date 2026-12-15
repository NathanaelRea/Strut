import { expect, test, type Page } from "@playwright/test";

const focused = (page: Page) =>
  page.evaluate(() => {
    const a = document.activeElement as HTMLElement;
    return {
      inPalette: !!a.closest("dialog.ui-palette[open]"),
      input: a.classList.contains("ui-palette-input"),
      label: a.closest("label")?.textContent?.trim() ?? a.getAttribute("aria-label") ?? a.tagName,
    };
  });

test.beforeEach(async ({ page }) => {
  await page.goto("/?api=mock");
  await page.waitForSelector(".shell-welcome-search");
});

test("Tab and Shift+Tab stay inside the command palette", async ({ page }) => {
  await page.keyboard.press("Control+k");
  await page.waitForSelector("dialog.ui-palette[open]");
  for (const key of ["Tab", "Tab", "Shift+Tab", "Shift+Tab", "Shift+Tab"]) {
    await page.keyboard.press(key);
    expect(await focused(page), key).toMatchObject({ inPalette: true, input: true });
  }
  await page.keyboard.press("Escape");
  await expect(page.locator("dialog.ui-palette[open]")).toHaveCount(0);
});

test("Tab cycles through quick open filters and wraps back to the search field", async ({ page }) => {
  await page.keyboard.press("Control+o");
  await page.waitForSelector("dialog.ui-palette[open]");
  // The parity filter only shows when parity examples exist.
  const filters = await page
    .locator("dialog.ui-palette[open] .shell-quick-filters label:visible")
    .allTextContents();
  expect(filters).toContain("Show all files");
  const order = [];
  for (let i = 0; i <= filters.length; i++) {
    await page.keyboard.press("Tab");
    const f = await focused(page);
    expect(f.inPalette).toBe(true);
    order.push(f.input ? "search" : f.label);
  }
  expect(order).toEqual([...filters.map((f) => f.trim()), "search"]);
  await page.keyboard.press("Shift+Tab");
  expect(await focused(page)).toMatchObject({ inPalette: true, label: "Show all files" });
  // The accessory controls still work from the keyboard.
  const box = page.locator("dialog.ui-palette[open] input[type=checkbox]").last();
  const before = await box.isChecked();
  await page.keyboard.press("Space");
  await expect(box).toBeChecked({ checked: !before });
  expect(await focused(page)).toMatchObject({ inPalette: true, input: true });
});

test("the focused Preferences field stays visible when the window gets short", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 600 });
  await page.keyboard.press("Control+,");
  await page.waitForSelector("dialog.ui-dialog[open]");
  const field = page.locator('dialog[open] [aria-label="Significant digits"]');
  await field.focus();
  const visible = () =>
    page.evaluate(() => {
      const a = document.activeElement!.getBoundingClientRect();
      const body = document.querySelector("dialog.ui-dialog[open] .ui-dialog-body")!;
      const b = body.getBoundingClientRect();
      const top = b.top + body.clientTop;
      return a.top >= top - 0.5 && a.bottom <= top + body.clientHeight + 0.5;
    });
  for (const height of [380, 300, 600, 340]) {
    await page.setViewportSize({ width: 600, height });
    await expect.poll(visible, { message: `height ${height}` }).toBe(true);
  }
  await page.keyboard.press("Escape");
  await expect(page.locator("dialog.ui-dialog[open]")).toHaveCount(0);
  // Closed dialogs stop reacting to resizes; reopening restores the behavior.
  await page.setViewportSize({ width: 1024, height: 600 });
  await page.keyboard.press("Control+,");
  await field.focus();
  await page.setViewportSize({ width: 600, height: 360 });
  await expect.poll(visible).toBe(true);
});
