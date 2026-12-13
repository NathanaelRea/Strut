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

test("plotting truss axial force pins one history when a manifest refresh supersedes the paint", async ({
  page,
}) => {
  await open(page, "examples/frames/portal2d_dynamic.tcl");
  const truss = await selectElement(page, "Truss");
  await run(page);
  const axial = result(page, "axialForce");
  await expect(axial).toHaveAttribute("data-status", "Recorded");
  // Stop the mock stream so the forced refresh below controls when the manifest changes.
  await page.evaluate(() => window.__gui!.app.cancel());
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("cancelled");
  await page.evaluate(() => window.__gui!.app.loadFields(true));

  const gates = await page.evaluateHandle((tag) => {
    const app = window.__gui!.app;
    const load = app.loadFieldHistory;
    const calls: Array<{ release: () => void; settled: ReturnType<typeof load> }> = [];
    app.loadFieldHistory = (field, entity, force) => {
      if (field !== "axialForce" || entity !== tag) return load(field, entity, force);
      let release!: () => void;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      const settled = gate.then(() => load(field, entity, force));
      calls.push({ release, settled });
      if (calls.length === 2) app.loadFieldHistory = load;
      return settled;
    };
    return calls;
  }, truss);

  await axial.getByRole("button", { name: "Plot truss axial force" }).click();
  await expect.poll(() => gates.evaluate((calls) => calls.length)).toBe(1);
  expect(
    await page.evaluate(async () => {
      const app = window.__gui!.app;
      const previous = app.getState().fields.manifest.data;
      await app.loadFields(true);
      return app.getState().fields.manifest.data !== previous;
    }),
  ).toBe(true);
  await expect.poll(() => gates.evaluate((calls) => calls.length)).toBe(2);

  const pinned = page.getByRole("button", {
    name: `Remove element ${truss} · Truss axial force · N`,
    exact: true,
    includeHidden: true,
  });
  await expect(pinned).toHaveCount(0);
  // Let the superseded paint finish before the replacement can provide samples.
  await gates.evaluate(async ([first]) => {
    first.release();
    await first.settled;
  });
  await expect(pinned).toHaveCount(0);
  await gates.evaluate(([, second]) => second.release());
  await expect(pinned).toHaveCount(1);
  await expect(pinned).toBeVisible();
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
