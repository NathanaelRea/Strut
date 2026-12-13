import { expect, test, type Page } from "@playwright/test";

async function openModel(page: Page) {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByRole("button", { name: /frame3d_pushover\.tcl/ }).click();
  return page.locator(".panel-browser");
}
async function expectLine(page: Page, line: string) {
  const editor = page.getByRole("textbox", { name: "Script source" });
  await expect(editor).toBeFocused();
  await expect
    .poll(() =>
      editor.evaluate((el: HTMLTextAreaElement) => el.value.slice(el.selectionStart).split("\n")[0]),
    )
    .toContain(line);
  return editor;
}

test("double-click opens the defining file and preserves unsaved edits across jumps", async ({ page }) => {
  const browser = await openModel(page);
  const row = (name: RegExp) => browser.getByRole("treeitem", { name });
  await row(/^Materials 3/).click();
  const steel = row(/1 · Steel02/);
  await steel.click();
  await expect(browser.locator(".browser-material-plot")).toBeVisible();
  await expect(page.locator(".ed-input")).toBeHidden();
  await steel.dblclick();
  const editor = await expectLine(page, "uniaxialMaterial Steel02 1");
  await editor.press("Control+Home");
  await editor.pressSequentially("# unsaved");
  await editor.press("Enter");
  await row(/^Sections 3/).click();
  await row(/2 · Fiber/).dblclick();
  await expectLine(page, "section Fiber 2");
  await row(/^Transformations 2/).click();
  const transform = row(/2 · PDelta/);
  await transform.click();
  await browser.getByRole("tree").press("Enter");
  await expectLine(page, "geomTransf PDelta 2");
  await row(/3 · ElasticIsotropic/).dblclick();
  await expectLine(page, "nDMaterial ElasticIsotropic 3");
  await expect(editor).toHaveValue(/^# unsaved/);
  expect(await page.evaluate(() => window.__gui!.app.getState().script.path)).toMatch(
    /frame3d_pushover\.tcl$/,
  );
});

test("late include loads cannot steal a newer definition jump", async ({ page }) => {
  const browser = await openModel(page);
  await page.evaluate(() => {
    const app = window.__gui!.app;
    const read = app.readFileSource;
    app.readFileSource = async (path) => {
      await new Promise<void>((resolve) =>
        window.addEventListener("release-include", () => resolve(), { once: true }),
      );
      const data = await read(path);
      document.body.dataset.includeRead = "done";
      return data;
    };
  });
  const row = (name: RegExp) => browser.getByRole("treeitem", { name });
  await row(/^Materials 3/).click();
  await row(/1 · Steel02/).dblclick();
  await row(/^Sections 3/).click();
  await row(/1 · Fiber/).dblclick();
  await expectLine(page, "section Fiber 1");
  await page.evaluate(() => window.dispatchEvent(new Event("release-include")));
  await expect(page.locator("body")).toHaveAttribute("data-include-read", "done");
  await expectLine(page, "section Fiber 1");
  await row(/2 · Concrete02/).dblclick();
  await expectLine(page, "uniaxialMaterial Concrete02 2");
});

test("a missing location keeps the preview open without guessing a script line", async ({ page }) => {
  await page.route("**/api/models/*/properties", (route) =>
    route.fulfill({
      json: {
        materials: [
          { tag: "1", kind: "uniaxial", type: "Elastic" },
          { tag: "1", kind: "nd", type: "ElasticIsotropic" },
        ],
        sections: [],
        transforms: [],
      },
    }),
  );
  await page.goto("/?bench=1&renderer=canvas2d");
  await page.locator(".shell-recent").first().click();
  const tree = page.locator(".panel-browser");
  await tree.getByRole("treeitem", { name: /^Materials 2/ }).click();
  await tree.getByRole("treeitem", { name: /1 · ElasticIsotropic/ }).dblclick();
  await expect(tree.locator(".browser-definition-heading")).toContainText("ElasticIsotropic");
  await expect(tree.getByRole("treeitem", { selected: true })).toHaveCount(1);
  await expect(
    page.locator(".ui-toast-title").filter({ hasText: "Source location unavailable" }),
  ).toBeVisible();
  await expect(page.locator(".ed-input")).toBeHidden();
});
