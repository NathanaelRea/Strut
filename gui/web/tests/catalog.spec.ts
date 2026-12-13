import { test, expect } from "@playwright/test";

test("Quick Open protects the filename from a long folder path", async ({ page }) => {
  const name = "Ex9e.build.RCSection.Rect3D.tcl";
  const group = "a-long-directory/".repeat(16) + "examples";
  await page.route("**/api/scripts", (route) =>
    route.fulfill({
      json: { scripts: [{ path: group + "/" + name, group, name, language: "tcl", role: "entry" }] },
    }),
  );
  await page.goto("/?renderer=canvas2d");
  await page.locator(".shell-welcome-search").click();
  const title = page.locator(".ui-palette-title").filter({ hasText: name }).first();
  await expect(title).toBeVisible();
  expect(await title.evaluate((el) => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
  const detail = page.locator(".ui-palette-detail").first();
  expect(await detail.evaluate((el) => el.scrollWidth > el.clientWidth)).toBe(true);
  await page.setViewportSize({ width: 390, height: 760 });
  expect(await title.evaluate((el) => el.clientWidth)).toBeGreaterThan(160);
});

test("model search filters fragments and failed recents while Show all files allows editing", async ({
  page,
}) => {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.locator(".shell-welcome-search").click();
  await page.keyboard.insertText("member_fragment.tcl");
  await expect(page.locator(".ui-palette-empty")).toContainText("Show all files");
  await page.keyboard.press("Escape");
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    await app.openScript("examples/frames/member_fragment.tcl", { inspectModel: false });
    const broken = app.getState().scripts.data!.find((s) => s.name === "missing_material.tcl")!;
    await app.openScript(broken.path);
  });
  await page.getByRole("button", { name: "Open another script" }).click();
  await expect(page.locator(".ui-palette-title").first()).toBeVisible();
  await expect(
    page.locator(".ui-palette-title").filter({ hasText: /member_fragment|missing_material/ }),
  ).toHaveCount(0);
  await page.keyboard.insertText("member_fragment.tcl");
  await page.locator(".ui-palette-search").getByText("Show all files").click();
  await expect(page.locator(".ui-palette-input")).toHaveValue("member_fragment.tcl");
  await expect(page.locator(".ui-palette-title:visible").first()).toHaveText("member_fragment.tcl");
  await page.keyboard.press("Enter");
  await page.getByRole("button", { name: "Open file for editing" }).click();
  await expect(page.locator(".shell-crumb-name")).toHaveText("member_fragment.tcl");
  expect(await page.evaluate(() => window.__gui!.app.getState().model.status)).toBe("idle");
  await expect(page.locator(".shell-failure")).toHaveCount(0);
});

test("the launcher opens its entry model without starting an analysis", async ({ page }) => {
  const { scripts } = await (await page.request.get("/api/scripts")).json();
  const entry = scripts.find((s: { name: string }) => s.name === "frame_grid.tcl");
  await page.route("**/api/meta", async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), entry: entry.path } });
  });
  const starts: string[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith("/api/runs")) starts.push(r.url());
  });
  await page.goto("/?renderer=canvas2d&bench=1");
  await expect(page.locator(".shell-crumb-name")).toHaveText(entry.name);
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().model.status)).toBe("ready");
  expect(starts).toEqual([]);
  await page.keyboard.press("Control+o");
  await expect(page.locator(".ui-palette-title:visible").filter({ hasText: entry.name })).toHaveCount(1);
});
