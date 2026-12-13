import { expect, test, type Page } from "@playwright/test";

const inspector = (page: Page) => page.locator(".insp-discovery");
const result = (page: Page, field: string) => inspector(page).locator(`[data-field="${field}"]`);
const run = (page: Page) => page.getByRole("button", { name: "Run", exact: true }).click();

async function open(page: Page, path: string) {
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.evaluate((path) => window.__gui!.app.openScript(path), path);
}

async function select(page: Page, kind: "node" | "element", tag: number) {
  await page.evaluate((pick) => window.__gui!.app.setSelection(pick), { kind, tag });
  const details = inspector(page);
  await expect(details).toBeVisible();
  if ((await details.getAttribute("open")) === null) await details.locator("summary").click();
}

async function selectElement(page: Page, type: string) {
  const tag = await page.evaluate(
    (type) =>
      window.__gui!.app.currentModel().geometry!.elements.find((element) => element.type === type)!.id,
    type,
  );
  await select(page, "element", tag);
  return tag;
}

test("node, truss and spring results offer the available components and next-run capture", async ({
  page,
}) => {
  await open(page, "examples/frames/portal2d_dynamic.tcl");
  await select(page, "node", 11);
  await page.evaluate(() =>
    window.__gui!.app.run({ capture: { preset: "full", quantities: { nodeAcceleration: false } } }),
  );

  const displacement = result(page, "nodeDisplacement");
  await expect(displacement).toHaveAttribute("data-status", "Recorded");
  await expect(result(page, "supportReaction")).toHaveAttribute("data-status", "Unsupported");
  await expect(result(page, "supportReaction").getByRole("button", { name: /Configure/ })).toBeHidden();

  const truss = await selectElement(page, "Truss");
  const axial = result(page, "axialForce");
  await expect(axial).toHaveAttribute("data-status", "Recorded");
  await expect(axial.getByRole("combobox")).toHaveValue("N");
  await axial.getByRole("button", { name: "Plot truss axial force" }).click();
  await expect(
    page.getByRole("button", { name: `Remove element ${truss} · Truss axial force · N` }),
  ).toBeVisible();

  await selectElement(page, "zeroLength");
  await expect(result(page, "springForce")).toHaveAttribute("data-status", "Recorded");
  await expect(result(page, "springDeformation").getByRole("combobox")).toHaveValue("1");

  await select(page, "node", 11);
  const acceleration = result(page, "nodeAcceleration");
  await expect(acceleration).toHaveAttribute("data-status", "Missing");
  await acceleration.getByRole("button", { name: "Configure node acceleration for next run" }).click();
  await expect(
    page.getByRole("dialog").locator('.capture-row[data-quantity="nodeAcceleration"][data-requested="yes"]'),
  ).toBeVisible();
  expect(
    await page.evaluate(() => {
      const capture = window.__gui!.app.getState().capture;
      return { request: capture.request, option: capture.options?.quantities?.nodeAcceleration };
    }),
  ).toMatchObject({
    request: { quantities: ["nodeAcceleration"], scope: {} },
    option: { history: true, envelope: true, interval: 1 },
  });
});

test("thinned beam coverage updates without replacing focused controls", async ({ page }) => {
  await open(page, "examples/frames/thinned_capture.tcl");
  await select(page, "element", 1);
  await run(page);
  const force = result(page, "elementForce");
  await expect(force).toHaveAttribute("data-status", "Recorded · thinned");
  const coverage = force.locator(".insp-discovery-coverage");
  await expect(coverage).toContainText(/History: \d+ of \d+ frames · every 4 frames/);
  const selectComponent = force.getByRole("combobox");
  await selectComponent.selectOption({ index: 1 });
  const component = await selectComponent.inputValue();
  const mounted = await selectComponent.elementHandle();
  await selectComponent.focus();
  const previous = await coverage.innerText();
  await expect(coverage).not.toHaveText(previous);
  await expect(selectComponent).toHaveValue(component);
  await expect(selectComponent).toBeFocused();
  expect(await mounted!.evaluate((el) => el.isConnected)).toBe(true);

  await page.evaluate(() => window.__gui!.app.setResultMode("envelope"));
  await expect(force.getByRole("button", { name: "Plot global element nodal forces" })).toBeEnabled();
});

test("shell results distinguish recorded samples from unsupported shell types", async ({ page }) => {
  await open(page, "examples/shells/plate_mitc4.tcl");
  await selectElement(page, "ShellMITC4");
  await run(page);
  const stress = result(page, "shellStress");
  await expect(stress).toHaveAttribute("data-status", "Recorded");
  await expect(stress.getByRole("combobox").locator("option")).toContainText(["1:N11", "2:N11"]);
  await selectElement(page, "ShellDKGT");
  await expect(stress).toHaveAttribute("data-status", "Unsupported");
  await expect(stress.getByRole("button", { name: /Configure/ })).toBeHidden();
});

test("partially retained beam history remains plottable and shows the disk guard limit", async ({ page }) => {
  await open(page, "examples/frames/capture_disk_guard.tcl");
  await select(page, "element", 1);
  await run(page);
  const fibre = result(page, "fiberStressStrain.1");
  await expect(fibre).toHaveAttribute("data-status", "Partial", { timeout: 15000 });
  await expect(fibre).toContainText(/History: \d+ of \d+ frames/);
  await expect(fibre).toContainText("disk guard stopped recording");
  await expect(fibre.getByRole("button", { name: /Plot/ })).toBeEnabled();
});
