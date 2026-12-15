import { expect, test, type Page } from "@playwright/test";

const mock = "/?api=mock&renderer=canvas2d";
test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});

async function openPortal(page: Page) {
  await page.goto(mock);
  await expect(page.locator(".shell-welcome-search")).toBeEnabled();
  await page.keyboard.press("Control+o");
  await page.keyboard.insertText("portal2d_moment.tcl");
  await page.keyboard.press("Enter");
  await expect(page.locator(".shell-crumb-name")).toHaveText("portal2d_moment.tcl");
}

/** Every visible control in the main toolbar, with its box. */
function toolbarLayout(page: Page) {
  return page.evaluate(() => {
    const bar = document.querySelector<HTMLElement>('[role="toolbar"][aria-label="Main"]')!;
    const box = bar.getBoundingClientRect();
    const name = document.querySelector(".shell-crumb-name")!;
    return {
      width: innerWidth,
      scroll: bar.scrollWidth - bar.clientWidth,
      bar: { top: box.top, bottom: box.bottom },
      name: name.getBoundingClientRect().width,
      items: [...bar.children]
        .map((node) => ({ node: node as HTMLElement, rect: node.getBoundingClientRect() }))
        .filter(({ rect }) => rect.width > 0)
        .map(({ node, rect }) => ({
          label: node.getAttribute("aria-label") || node.className,
          left: rect.left,
          right: rect.right,
          top: rect.top,
          bottom: rect.bottom,
        })),
    };
  });
}

for (const width of [800, 640, 480]) {
  test(`main toolbar keeps every control on one row at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width: 1024, height: 600 });
    await openPortal(page);
    await page.setViewportSize({ width, height: 480 });
    const bar = page.getByRole("toolbar", { name: "Main" });
    await expect(bar.getByRole("button", { name: "Settings" })).toBeInViewport({ ratio: 1 });

    const layout = await toolbarLayout(page);
    expect(layout.scroll).toBe(0);
    for (const item of layout.items) {
      expect(item.left, item.label).toBeGreaterThanOrEqual(0);
      expect(item.right, item.label).toBeLessThanOrEqual(layout.width);
      expect(item.top, item.label).toBeGreaterThanOrEqual(layout.bar.top);
      expect(item.bottom, item.label).toBeLessThanOrEqual(layout.bar.bottom);
    }
    // The file name stays readable, not collapsed to a sliver.
    expect(layout.name).toBeGreaterThanOrEqual(64);

    // Controls that left the bar stay reachable through More controls.
    const more = bar.getByRole("button", { name: "More controls" });
    if (await more.isVisible()) {
      await expect(more).toBeInViewport({ ratio: 1 });
      await more.click();
      const popup = page.getByRole("group", { name: "More controls" });
      await expect(popup).toBeVisible();
      await expect(popup).toBeInViewport({ ratio: 1 });
      await page.keyboard.press("Escape");
      await expect(popup).toBeHidden();
    }
  });
}

test("Cancel stays on screen during a run at 480px", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 600 });
  await openPortal(page);
  await page.setViewportSize({ width: 480, height: 480 });
  const bar = page.getByRole("toolbar", { name: "Main" });
  await bar.getByRole("button", { name: "Run", exact: true }).click();
  const cancel = bar.getByRole("button", { name: "Cancel" });
  await expect(cancel).toBeInViewport({ ratio: 1 });
  await expect(bar.getByRole("button", { name: "Settings" })).toBeInViewport({ ratio: 1 });
  expect((await toolbarLayout(page)).scroll).toBe(0);
  await cancel.click();
  await expect(cancel).toBeHidden({ timeout: 15000 });
});

test("viewport actions fit alongside the solid display controls", async ({ page }) => {
  await page.goto(mock);
  await page.getByText("frame3d_pushover.tcl").click();
  const bar = page.getByRole("toolbar", { name: "Viewport", exact: true });
  for (const width of [640, 480]) {
    await page.setViewportSize({ width, height: 480 });
    const more = bar.getByRole("button", { name: /^More viewport actions/ });
    await expect(more).toBeInViewport({ ratio: 1 });
    await expect(bar.getByRole("button", { name: "Solid model" })).toBeVisible();
    await expect.poll(() => bar.evaluate((el) => el.clientHeight)).toBeLessThanOrEqual(32);
    await more.click();
    await expect(page.getByRole("menu")).toBeVisible();
    await page.keyboard.press("Escape");
  }
});
