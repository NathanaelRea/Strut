import { expect, test, type Page } from "@playwright/test";

const state = (page: Page) =>
  page.evaluate(() => {
    const s = window.__gui!.app.getState();
    return { id: s.run.id, status: s.run.status, count: s.run.count, active: s.activeRun };
  });

async function open(page: Page) {
  await page.goto("/?api=mock&bench=1&renderer=canvas2d");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.locator(".shell-crumb-name").filter({ hasText: ".tcl" }).waitFor();
}

const runButton = (page: Page) => page.getByRole("button", { name: /^(Run|Running)$/, exact: true });
const cancelButton = (page: Page) => page.locator(".run-cancel");

test("Cancel gives immediate feedback, ignores repeats and keeps empty cancelled runs", async ({ page }) => {
  await open(page);
  await runButton(page).click();
  await expect(cancelButton(page)).toBeVisible();
  const feedback = await page.evaluate(() => {
    const button = document.querySelector<HTMLButtonElement>(".run-cancel")!;
    button.click();
    button.click();
    const app = window.__gui!.app;
    const command = app.getState().commands.get("app.cancel");
    return {
      label: button.textContent,
      disabled: button.disabled,
      command: command.enabled(app.getState()),
    };
  });
  // Repeated clicks and Mod+. have nothing left to send until the engine answers.
  expect(feedback).toEqual({ label: "Cancelling…", disabled: true, command: false });
  await expect.poll(async () => (await state(page)).status).toBe("cancelled");
  await expect(cancelButton(page)).toBeHidden();
  await expect(runButton(page)).toHaveAccessibleName("Run");
  expect((await state(page)).active).toBeNull();

  await page
    .getByRole("tab", { name: /^Console/ })
    .first()
    .click();
  await page
    .getByRole("radio", { name: /^History/ })
    .first()
    .click();
  const rows = page.locator(".con-history [role=row]").filter({ hasText: "Cancelled" });
  await expect(rows).toHaveCount(1);
  const frames = (await state(page)).count;
  await expect(rows.first()).toContainText(frames === 0 ? "No frames" : String(frames));
});

test("an older run on display keeps the live run visible, cancellable and counted", async ({ page }) => {
  await open(page);
  await runButton(page).click();
  await expect.poll(async () => (await state(page)).count).toBeGreaterThan(5);
  await cancelButton(page).click();
  await expect.poll(async () => (await state(page)).status).toBe("cancelled");
  const first = (await state(page)).id;

  await runButton(page).click();
  await expect.poll(async () => (await state(page)).id).not.toBe(first);
  await expect.poll(async () => (await state(page)).count).toBeGreaterThan(5);
  const live = (await state(page)).id;
  await page
    .getByRole("tab", { name: /^Console/ })
    .first()
    .click();
  await page
    .getByRole("radio", { name: /^History/ })
    .first()
    .click();
  await page.locator(".con-history [role=row]").filter({ hasText: first }).dblclick();
  await expect.poll(async () => (await state(page)).id).toBe(first);

  // The toolbar still names the live run and offers Cancel; Run cannot start a second one.
  const background = page.getByRole("button", { name: /Show live run/ });
  await expect(background).toBeVisible();
  await expect(cancelButton(page)).toBeVisible();
  await expect(cancelButton(page)).toBeEnabled();
  await expect(runButton(page)).toBeHidden();
  await page.setViewportSize({ width: 480, height: 600 });
  await expect(background).toBeInViewport({ ratio: 1 });
  await expect(cancelButton(page)).toBeInViewport({ ratio: 1 });
  await expect(page.getByRole("button", { name: "Settings", exact: true })).toBeInViewport({ ratio: 1 });
  await page.setViewportSize({ width: 1440, height: 900 });

  // Equivalent commands say why they do nothing.
  await page.evaluate(() => window.__gui!.app.runCommand("app.run"));
  await expect(page.getByText(/is still running/).first()).toBeVisible();

  // The live History row keeps counting frames and wall time in the background.
  const row = page.locator(".con-history [role=row]").filter({ hasText: live });
  const frames = async () => Number(await row.getByRole("gridcell").nth(7).innerText());
  const before = await frames();
  await expect.poll(frames).toBeGreaterThan(before);
  const counted = (await state(page)).active.count;
  expect(counted).toBeGreaterThan(5);

  await cancelButton(page).click();

  await expect.poll(async () => (await state(page)).active, { timeout: 15000 }).toBeNull();
  await expect(cancelButton(page)).toBeHidden();
  await expect(background).toBeHidden();
  await expect(runButton(page)).toHaveAccessibleName("Run");
  await expect(row).toContainText("Cancelled");
  expect((await state(page)).id).toBe(first);

  // The background run can be shown again with its frames intact.
  await row.dblclick();
  await expect.poll(async () => (await state(page)).count).toBeGreaterThanOrEqual(counted);
});
