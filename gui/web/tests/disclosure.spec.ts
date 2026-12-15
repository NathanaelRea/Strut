import { expect, test } from "@playwright/test";

for (const [width, height] of [
  [1280, 800],
  [1100, 680],
]) {
  test(`results tabs stay put across resize, switching and run status at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto("/?api=mock&renderer=canvas2d");
    await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
    await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
    await expect(page.locator(".panel-transport")).toBeHidden();
    await expect(page.locator(".vp-results-toolbar")).toBeHidden();
    const dock = page.locator(".shell-dock-bottom");
    const response = dock.getByRole("tab", { name: "Response" });
    const initial = await response.boundingBox();
    await response.click();
    await expect(dock.getByText("Run the analysis", { exact: true })).toBeVisible();
    expect(await response.boundingBox()).toEqual(initial);
    const handle = page.getByRole("separator", { name: "Resize bottom dock" });
    const start = await dock.boundingBox();
    await handle.press("ArrowUp");
    const resized = await dock.boundingBox();
    expect(resized!.height).toBeGreaterThan(start!.height);
    for (const name of ["Console", "Member", "Storeys", "Plots", "Response"]) {
      const tab = dock.getByRole("tab", { name, exact: true });
      await tab.click();
      await expect(tab).toBeFocused();
      expect(await dock.boundingBox()).toEqual(resized);
      expect(await response.boundingBox()).toEqual(initial);
    }
    await dock.getByRole("button", { name: "Configure run" }).click();
    const dialog = page.getByRole("dialog", { name: "Run analysis" });
    const rows = dialog.locator(".capture-rows");
    await expect(rows).toBeHidden();
    await dialog.locator("summary").filter({ hasText: "Quantities" }).click();
    await expect(rows).toBeVisible();
    await dialog.getByRole("button", { name: "Start run" }).click();
    await expect(page.locator(".panel-transport")).toBeVisible();
    await expect(page.locator(".vp-results-toolbar")).toBeVisible();
    expect(await response.boundingBox()).toEqual(initial);
    await dock.getByRole("button", { name: "Hide bottom dock" }).click();
    expect(await response.boundingBox()).toEqual(initial);
    await response.press("Enter");
    await expect(handle).toBeVisible();
    expect(await dock.boundingBox()).toEqual(resized);
  });
}

test("model headings expand on click and selection respects a manually hidden Inspector", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1100, height: 680 });
  await page.goto("/?api=mock&renderer=canvas2d");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  const nodes = page.getByRole("treeitem", { name: /^Nodes 60/ });
  await expect(nodes).toHaveAttribute("aria-expanded", "false");
  await nodes.click();
  await expect(nodes).toHaveAttribute("aria-expanded", "true");
  const inspector = page.locator(".panel-inspector");
  await expect(inspector).toBeHidden();
  await page.getByRole("treeitem", { name: /^1 0,/ }).click();
  await expect(inspector).toBeVisible();
  await expect(inspector).toContainText("Node 1");
  await expect(inspector).not.toContainText("no results");
  const dock = page.locator(".shell-dock-bottom");
  const response = dock.getByRole("tab", { name: "Response" });
  const before = await response.boundingBox();
  await response.click();
  await expect(inspector).toBeVisible();
  expect(await response.boundingBox()).toEqual(before);
  await page.getByRole("button", { name: "Hide right dock" }).click();
  await page.getByRole("treeitem", { name: /^2 6/ }).click();
  await expect(inspector).toBeHidden();
});

test("Escape clears a tag search, returns to the tree, then clears selection", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  await page.getByText("frame3d_pushover.tcl").click();
  const tree = page.getByRole("tree", { name: "Model" });
  await expect(tree).toBeVisible();
  await page.keyboard.press("Control+f");
  const search = page.getByLabel("Find node or element by tag");
  await expect(search).toBeFocused();
  await search.fill("12");
  await search.press("Enter");
  await expect(tree.getByRole("treeitem", { selected: true })).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(search).toHaveValue("");
  await expect(search).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(tree).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(tree.getByRole("treeitem", { selected: true })).toHaveCount(0);
});

test("a new search closes only groups opened by the previous search", async ({ page }) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  await page.getByText("frame3d_pushover.tcl").click();
  const tree = page.getByRole("tree", { name: "Model" });
  const nodes = tree.getByRole("treeitem", { name: /^Nodes / });
  const search = page.getByLabel("Find node or element by tag");
  const find = async (query: string) => {
    await search.fill(query);
    await search.press("Enter");
  };
  await find("n 1");
  await expect(nodes).toHaveAttribute("aria-expanded", "true");
  await find("e 1");
  await expect(nodes).toHaveAttribute("aria-expanded", "false");
  await nodes.click();
  await find("n 1");
  await find("e 1");
  await tree.press("Home");
  await expect(nodes).toHaveAttribute("aria-expanded", "true");
});

test("a large element group closes the node group opened by Find", async ({ page }) => {
  await page.route("**/api/models/inspect", async (route) => {
    const response = await route.fetch();
    const model = await response.json();
    const g = model.geometry;
    g.elements = Array.from({ length: 201 }, (_, i) => ({ ...g.elements[0], id: i + 1 }));
    await route.fulfill({ json: model });
  });
  await page.goto("/?bench=1&renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  const nodes = page.getByRole("treeitem", { name: /^Nodes / });
  const search = page.getByLabel("Find node or element by tag");
  await expect(nodes).toBeVisible();
  const tag = await page.evaluate(() => window.__gui.app.getState().model.geometry.nodeIds[0]);
  await search.fill("n " + tag);
  await search.press("Enter");
  await expect(nodes).toHaveAttribute("aria-expanded", "true");
  await search.fill("e 1");
  await search.press("Enter");
  await page.getByRole("tree", { name: "Model" }).press("Home");
  await expect(nodes).toHaveAttribute("aria-expanded", "false");
});
