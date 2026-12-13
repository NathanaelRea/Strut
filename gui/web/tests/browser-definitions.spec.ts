import { expect, test } from "@playwright/test";

test("material definitions plot the cyclic test in sample order and hide raw data", async ({ page }) => {
  await page.route("**/api/models/*/properties", (route) =>
    route.fulfill({
      json: {
        materials: [
          {
            tag: "91",
            type: "Hysteretic",
            kind: "uniaxial",
            cyclicTest: [
              [0, 0],
              [0.02, 12],
              [-0.01, -9],
              [0.01, 2],
            ],
          },
          { tag: "92", type: "Steel02", kind: "uniaxial", Fy: 345, E0: 200000, b: 0.01 },
        ],
        sections: [],
        transforms: [],
      },
    }),
  );
  await page.goto("/?bench=1&renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  const browser = page.locator(".panel-browser");
  const details = browser.locator(".browser-details");
  await browser.getByRole("treeitem", { name: /^Materials 2/ }).click();
  await browser.getByRole("treeitem", { name: /91 · Hysteretic/ }).click();
  const plot = details.getByRole("img", { name: /Stress–strain.*cyclic test/i });
  await expect(plot).toBeVisible();
  const points = (await plot.locator("polyline").getAttribute("points"))!.split(" ").map(Number.parseFloat);
  expect(points).toHaveLength(4);
  expect(points[1]).toBeGreaterThan(points[0]);
  expect(points[2]).toBeLessThan(points[0]);
  expect(points[3]).toBeGreaterThan(points[0]);
  await expect(details.getByText('"cyclicTest"', { exact: false })).toBeHidden();
  await details.locator("summary").filter({ hasText: "Raw definition" }).click();
  await expect(details.getByText('"cyclicTest"', { exact: false })).toBeVisible();

  await browser.getByRole("treeitem", { name: /92 · Steel02/ }).click();
  await expect(details.getByRole("img", { name: /Stress–strain.*Schematic/ })).toBeVisible();
  await expect(details.getByText("Yield stress", { exact: true })).toBeVisible();
});

test("a section request cannot restore its preview after switching to a material", async ({ page }) => {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  const browser = page.locator(".panel-browser");
  const details = browser.locator(".browser-details");
  await browser.getByRole("treeitem", { name: /^Materials 3/ }).click();
  await browser.getByRole("treeitem", { name: /^Sections 3/ }).click();

  await page.evaluate(() => {
    const app = window.__gui!.app;
    const load = app.loadSection;
    app.loadSection = async (tag, force) => {
      await new Promise<void>((resolve) =>
        window.addEventListener("release-section-test", () => resolve(), { once: true }),
      );
      return load(tag, force);
    };
  });
  await browser.getByRole("treeitem", { name: /1 · Fiber/ }).click();
  await expect(details.getByText("Section 1", { exact: true })).toBeVisible();
  await browser.getByRole("treeitem", { name: /1 · Steel02/ }).click();
  await expect(details.getByText("Material 1", { exact: true })).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new Event("release-section-test")));
  await expect
    .poll(() => page.evaluate(() => window.__gui!.app.getState().model.sections.get("1")?.status))
    .toBe("ready");
  await expect(details.getByRole("img", { name: /Stress–strain/ })).toBeVisible();
  await expect(details.locator(".insp-fibre")).toHaveCount(0);
});

test("a preview is separate from the assignment until linked elements are selected", async ({ page }) => {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 1 }));
  const browser = page.locator(".panel-browser");
  await browser.getByRole("treeitem", { name: /^Elements 1 selected/ }).click();
  await browser.getByRole("treeitem", { name: /^Sections 3/ }).click();
  await browser.getByRole("treeitem", { name: /1 · Fiber/ }).click();
  await expect(browser.getByText("Definition preview")).toBeVisible();
  await expect(page.locator(".inspector .insp-chip.is-open")).toContainText("72 fibres");
  await browser.getByRole("button", { name: /Select .* linked element/ }).click();
  await expect(browser.locator(".browser-details-empty")).toBeVisible();
  await expect(page.locator(".inspector .insp-chip.is-open")).toContainText("48 fibres");
});
