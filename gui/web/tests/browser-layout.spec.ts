import { expect, test, type Locator } from "@playwright/test";

async function modelTreeLayout(tree: Locator) {
  const viewport = tree.getByRole("tree", { name: "Model" });
  // Compare the same part of the virtualized tree after Playwright scrolls to a target.
  await viewport.evaluate(async (el) => {
    el.scrollTop = 0;
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
  });

  return tree.evaluate((host) => {
    const bounds = host.getBoundingClientRect();
    const viewport = host.querySelector<HTMLElement>('[role="tree"]')!;
    const viewportBounds = viewport.getBoundingClientRect();
    const round = Math.round;
    const roots = Array.from(
      host.querySelectorAll<HTMLElement>('[role="treeitem"][aria-level="1"]:not([hidden])'),
    )
      .flatMap((row) => {
        const rect = row.getBoundingClientRect();
        if (rect.bottom <= viewportBounds.top || rect.top >= viewportBounds.bottom) return [];
        return [{ id: row.dataset.id, top: round(rect.top) }];
      })
      .sort((a, b) => a.top - b.top);
    return {
      bounds: [bounds.x, bounds.y, bounds.width, bounds.height].map(round),
      roots,
    };
  });
}

for (const { name, height } of [
  { name: "desktop", height: 900 },
  { name: "short desktop", height: 640 },
]) {
  test(`Model browser layout stays stable at ${name} height`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height });
    await page.goto("/?api=mock&bench=1&renderer=canvas2d");
    await page.getByRole("button", { name: /frame3d_pushover\.tcl/ }).click();

    const browser = page.locator(".panel-browser");
    const tree = browser.locator(".browser-tree");
    const details = browser.locator(".browser-details");
    const emptyPrompt = details.getByText(/\b(select|pick|choose)\b.*\b(section|material|definition)\b/i);

    // Start with the 72-fibre assignment so the inspector confirms the
    // linked-element action selects a different assignment.
    await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 1 }));
    const elements = tree.getByRole("treeitem", { name: /^Elements 1 selected/ });
    if ((await elements.getAttribute("aria-expanded")) === "true") await elements.click();
    await tree.getByRole("treeitem", { name: /^Sections 3/ }).click();
    await tree.getByRole("treeitem", { name: /^Materials 3/ }).click();
    await expect(emptyPrompt).toBeVisible();
    await expect(details).toBeVisible();

    const baseline = await modelTreeLayout(tree);
    expect(baseline.roots.length).toBeGreaterThan(1);
    const expectStableLayout = async () => {
      await expect.poll(() => modelTreeLayout(tree)).toEqual(baseline);
      const treeBounds = (await tree.boundingBox())!;
      const detailsBounds = (await details.boundingBox())!;
      expect(detailsBounds.y).toBeGreaterThanOrEqual(treeBounds.y + treeBounds.height - 1);
    };
    await expectStableLayout();

    const material = tree.getByRole("treeitem", { name: /1 · Steel02/ });
    const section = tree.getByRole("treeitem", { name: /1 · Fiber/ });

    await material.click();
    await expect(details.getByRole("img", { name: /Stress–strain/ })).toBeVisible();
    await expectStableLayout();

    await section.click();
    await expect(details.locator(".insp-fibre-canvas")).toHaveAttribute("aria-label", /48 fibres/);
    await expectStableLayout();
    await expect
      .poll(async () => {
        const pane = (await details.boundingBox())!;
        const canvas = (await details.locator(".insp-fibre-canvas").boundingBox())!;
        return canvas.y + canvas.height <= pane.y + pane.height;
      })
      .toBe(true);

    await material.click();
    await expect(details.getByText("Material 1", { exact: true })).toBeVisible();
    await expectStableLayout();

    await details.getByRole("button", { name: /^(close|clear)( preview)?$/i }).click();
    await expect(emptyPrompt).toBeVisible();
    await expectStableLayout();

    await section.click();
    await details.getByRole("button", { name: /Select .* linked element/ }).click();
    await expect(page.locator(".inspector .insp-chip.is-open")).toContainText("48 fibres");
    await expect(emptyPrompt).toBeVisible();
    await expectStableLayout();
  });
}

test("Model views preserve the resized preview, tree scroll and finder shortcuts", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 640 });
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByRole("button", { name: /frame3d_pushover\.tcl/ }).click();
  const browser = page.locator(".panel-browser");
  const divider = browser.getByRole("separator", { name: "Resize definition preview" });
  const details = browser.locator(".browser-details");
  const before = (await details.boundingBox())!.height;
  await divider.press("ArrowDown");
  expect((await details.boundingBox())!.height).toBeLessThan(before);
  await browser.getByRole("treeitem", { name: /^Materials 3/ }).click();
  await browser.getByRole("treeitem", { name: /2 · Concrete02/ }).click();
  const viewport = browser.getByRole("tree");
  const scroll = () => viewport.evaluate((el) => el.scrollTop);
  await expect.poll(scroll).toBeGreaterThan(0);
  const offset = await scroll();
  const bounds = await details.boundingBox();
  await browser.getByRole("radio", { name: "Overview" }).click();
  await expect(browser.getByText("Model details", { exact: true })).toBeVisible();
  await browser.getByRole("radio", { name: "Health" }).click();
  await expect(browser.locator(".browser-health-summary")).toBeVisible();
  await page.evaluate(() => window.__gui!.app.runCommand("browser.find"));
  await expect(browser.locator(".browser-find input")).toBeFocused();
  await expect(details.getByText("Concrete02", { exact: true })).toBeVisible();
  await expect.poll(scroll).toBe(offset);
  await expect.poll(() => details.boundingBox()).toEqual(bounds);
});
