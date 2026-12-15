import { expect, test, type Page } from "@playwright/test";

async function openFrame(page: Page) {
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByText("frame3d_pushover.tcl").click();
  const tree = page.getByRole("tree", { name: "Model" });
  await expect(tree).toBeVisible();
  return {
    tree,
    find: page.getByLabel("Find node or element by tag"),
    hint: page.locator(".browser-find-hint"),
    count: page.locator(".browser-find .ui-search-count"),
  };
}

const primary = (page: Page) => page.evaluate(() => window.__gui!.app.getState().selection.primary);
const backDepth = (page: Page) => page.evaluate(() => window.__gui!.app.getState().navigation.back.length);

test("tag ranges accept spaces round the dash", async ({ page }) => {
  const { find, count } = await openFrame(page);
  await find.fill("n 1-5");
  await expect(count).toHaveText("5 nodes");
  for (const text of ["n 1 - 5", "n 1 -5", "n 1– 5", "n 1 , 3 - 4"]) {
    await find.fill(text);
    await expect(count).toHaveText(text.includes(",") ? "3 nodes" : "5 nodes");
  }
  await find.press("Enter");
  expect(await page.evaluate(() => [...window.__gui!.app.getState().selection.nodes])).toEqual([1, 3, 4]);
});

test("find hints and placeholder suggest tags from the open model", async ({ page }) => {
  const { find, hint } = await openFrame(page);
  const placeholder = await find.getAttribute("placeholder");
  expect(placeholder).toMatch(/tag/i);
  const tags = await page.evaluate(() => {
    const g = window.__gui!.app.getState().model.geometry!;
    return { node: g.nodeIds[0], element: g.elements[0].id };
  });
  expect(placeholder).toContain(String(tags.node));
  await find.fill("col");
  await expect(hint).toContainText("Type a tag or range");
  const text = await hint.innerText();
  const examples = text
    .replace(/^.*?:\s*/, "")
    .split(/,\s*|\s+or\s+/)
    .filter(Boolean);
  expect(examples).toContain(`e ${tags.element}`);
  for (const example of examples) {
    await find.fill(example);
    await expect(hint).not.toHaveClass(/is-error/);
    await expect(hint).not.toContainText("Type a tag");
  }
});

test("a committed query clears when its selection goes, edits in progress stay", async ({ page }) => {
  const errors: string[] = [];
  await page.addInitScript(() => {
    window.addEventListener("error", (event) => console.error(event.message));
  });
  page.on("console", (m) => {
    if (m.type() === "error" && m.text().includes("ResizeObserver")) errors.push(m.text());
  });
  const { find, hint } = await openFrame(page);
  await find.fill("e 12");
  await find.press("Enter");
  await expect(hint).toContainText("Element 12 selected");
  await page.evaluate(() => window.__gui!.app.clearSelection());
  await expect(find).toHaveValue("");
  await expect(hint).toHaveText("");

  // A different selection makes the committed query stale too.
  await find.fill("e 12");
  await find.press("Enter");
  await expect(hint).toContainText("Element 12 selected");
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "node", tag: 3 }));
  await expect(find).toHaveValue("");
  await expect(hint).toHaveText("");

  // Text typed after the commit is the user's: keep it and its preview.
  await find.fill("e 12");
  await find.press("Enter");
  await find.fill("e 99999");
  await expect(hint).toContainText("No element 99999");
  await page.evaluate(() => window.__gui!.app.clearSelection());
  await expect(find).toHaveValue("e 99999");
  expect(errors).toEqual([]);
  await expect(hint).toContainText("No element 99999");
});

test("arrow steps through the tree are one history entry", async ({ page }) => {
  const { tree, find } = await openFrame(page);
  const back = page.getByRole("button", { name: /Previous selection/ });
  const next = page.getByRole("button", { name: /Next selection/ });
  await find.fill("n 1");
  await find.press("Enter");
  expect(await primary(page)).toMatchObject({ kind: "node", tag: 1 });
  const before = await backDepth(page);

  await tree.focus();
  for (let i = 0; i < 6; i++) await page.keyboard.press("ArrowDown");
  const end = await primary(page);
  expect(end).not.toMatchObject({ kind: "node", tag: 1 });
  expect(await backDepth(page)).toBe(before + 1);

  await back.click();
  expect(await primary(page)).toMatchObject({ kind: "node", tag: 1 });
  expect(await backDepth(page)).toBe(before);
  await next.click();
  expect(await primary(page)).toEqual(end);

  // Leaving the tree ends the run: the next arrow step is a new entry.
  await tree.focus();
  await page.keyboard.press("ArrowDown");
  const second = await primary(page);
  await find.focus();
  await tree.focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await back.click();
  expect(await primary(page)).toEqual(second);

  // History navigation also ends the run, even while the tree keeps focus.
  const start = await primary(page);
  await tree.focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Backspace");
  expect(await primary(page)).toEqual(start);
  await page.keyboard.press("ArrowDown");
  await back.click();
  expect(await primary(page)).toEqual(start);
});

test("separate clicks in the tree each stay in history", async ({ page }) => {
  const { tree, find } = await openFrame(page);
  const back = page.getByRole("button", { name: /Previous selection/ });
  await find.fill("n 1");
  await find.press("Enter");
  const rows = tree.getByRole("treeitem", { level: 2 });
  const before = await backDepth(page);
  await rows.nth(4).click();
  const fifth = await primary(page);
  await rows.nth(6).click();
  await rows.nth(8).click();
  expect(await backDepth(page)).toBe(before + 3);
  await back.click();
  await back.click();
  expect(await primary(page)).toEqual(fifth);
  await back.click();
  expect(await primary(page)).toMatchObject({ kind: "node", tag: 1 });
});
