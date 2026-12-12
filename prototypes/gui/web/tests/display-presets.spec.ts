import { expect, test, type Page } from "@playwright/test";

async function open(page: Page) {
  await page.goto("/?api=mock&bench=1&renderer=webgl2");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.__gui?.renderer?.kind)).toBe("webgl2");
}
const viewMenu = (page: Page) =>
  page.getByRole("toolbar", { name: "Viewport" }).getByRole("button", { name: "View", exact: true });
const preset = (page: Page, name: string) => page.getByRole("menuitem", { name, exact: true });
const snapshot = (page: Page) =>
  page.evaluate(() => {
    const s = window.__gui!.app.getState();
    const c = window.__gui!.renderer!.camera();
    return {
      style: s.view.style,
      nodes: s.view.nodes,
      colorMode: s.view.colorMode,
      diagram: s.view.diagram.visible,
      resultMode: s.view.resultMode,
      selection: [...s.selection.elements],
      layout: JSON.stringify(s.layout),
      camera: { az: c.az, el: c.el, zoom: c.zoom },
    };
  });

test("display presets save, apply, survive a reload and delete", async ({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
  await open(page);
  await page.evaluate(() => {
    const { app, renderer } = window.__gui!;
    app.setSelection({ kind: "element", tag: 1 });
    app.setView({ style: "wireframe", nodes: true, colorMode: "group", diagram: { visible: true } });
    renderer!.view("top", { animate: false });
  });
  const saved = await snapshot(page);

  await viewMenu(page).click();
  await preset(page, "Save display preset…").click();
  await page.getByRole("textbox", { name: "Preset name" }).fill("Roof check");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("dialog")).toBeHidden();

  // A built-in changes the look but not the selection, result source or layout.
  await viewMenu(page).click();
  await preset(page, "Model check").click();
  await expect.poll(async () => (await snapshot(page)).colorMode).toBe("type");
  const checked = await snapshot(page);
  expect(checked).toMatchObject({
    style: "both",
    nodes: true,
    diagram: false,
    resultMode: saved.resultMode,
    selection: saved.selection,
    layout: saved.layout,
  });

  // Saved presets live outside the workspace and come back after a reload.
  await page.reload();
  await open(page);
  await viewMenu(page).click();
  await preset(page, "Roof check").click();
  await expect
    .poll(async () => {
      const { camera } = await snapshot(page);
      return Math.abs(camera.az - saved.camera.az) + Math.abs(camera.el - saved.camera.el);
    })
    .toBeLessThan(1e-3);
  const restored = await snapshot(page);
  expect(restored).toMatchObject({
    style: "wireframe",
    nodes: true,
    colorMode: "group",
    diagram: true,
    selection: [],
  });

  await viewMenu(page).click();
  await preset(page, "Delete display preset").click();
  await page.getByRole("menuitem", { name: "Roof check" }).last().click();
  await viewMenu(page).click();
  await expect(preset(page, "Roof check")).toHaveCount(0);
  await expect(preset(page, "Delete display preset")).toHaveAttribute("aria-disabled", "true");
});
