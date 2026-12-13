import { test, expect } from "@playwright/test";
import { backbone } from "../src/state/material-curve.js";

test("Hysteretic uses the measured cycle or explicitly identified backbone in strain order", () => {
  const prop = {
    type: "HystereticMaterial",
    backboneNegative: [
      [-1, -5],
      [-2, -7],
    ],
    backbonePositive: [
      [1, 5],
      [2, 7],
    ],
  };
  expect(backbone(prop)?.points).toEqual([
    [-2, -7],
    [-1, -5],
    [0, 0],
    [1, 5],
    [2, 7],
  ]);
  const cyclicTest = [
    [0, 0],
    [1, 5],
    [-1, -4],
    [1, 4],
  ];
  expect(backbone({ ...prop, cyclicTest })).toEqual({
    points: cyclicTest,
    note: "Strut cyclic test · reversed loading",
  });
});

test("slow fibre reads never flash a reference, report missing capture or reset the chosen point", async ({
  page,
}) => {
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 1 }));
  const card = page.locator(".inspector .insp-design");
  const chip = (name: string) => card.locator("button.insp-chip").filter({ hasText: name });
  await chip("Steel02").click();
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(card.locator(".insp-matresp-loop")).toBeVisible({ timeout: 12000 });
  // Hold the network response until assertions have observed the intermediate state.
  await page.evaluate(() => {
    const app = window.__gui!.app;
    const load = app.loadPairHistory;
    const held = new Promise<void>((resolve) =>
      window.addEventListener("release-history", () => resolve(), { once: true }),
    );
    app.loadPairHistory = async (...args) => {
      await held;
      return load(...args);
    };
    const root = document.querySelector(".inspector .insp-design")!;
    const flashes: string[] = [];
    const observer = new MutationObserver((records) => {
      for (const record of records)
        for (const node of record.addedNodes) {
          if (
            node instanceof Element &&
            (node.matches(".insp-matresp-ref") || node.querySelector(".insp-matresp-ref"))
          )
            flashes.push("reference");
          if (/No recorded fibre|no retained sample|Configure recording/.test(node.textContent ?? ""))
            flashes.push("missing");
        }
    });
    observer.observe(root, { childList: true, subtree: true });
    Object.assign(window, { flashes });
  });
  const select = card.getByRole("button", { name: /Recorded fibre/ });
  await select.click();
  await page.getByRole("option", { name: /IP 2/ }).first().click();
  await expect(card.locator('[aria-busy="true"]')).toBeVisible();
  const caption = card.locator(".insp-matresp-caption");
  await expect(caption).toContainText(/IP 2 · y .*, z /);
  await chip("Concrete02").click();
  await expect(card.locator('[aria-busy="true"]')).toBeVisible();
  await expect(caption).toContainText("Concrete02");
  await chip("Steel02").click();
  await expect(chip("Steel02")).toBeFocused();
  await page.evaluate(() => window.dispatchEvent(new Event("release-history")));
  await expect(caption).toContainText("Recorded · IP 2");
  await expect(card.locator(".insp-matresp-loop")).toBeVisible();
  await chip("Section").click();
  await expect(card.locator(".insp-fibre-canvas")).toBeVisible();
  await chip("Steel02").click();
  await expect(caption).toContainText("Recorded · IP 2");
  await expect(select).toHaveAccessibleName(/IP 2/);
  const plot = await card.locator(".insp-matresp-svg").elementHandle();
  const previous = await caption.innerText();
  await select.click();
  await expect(caption).not.toHaveText(previous);
  await expect(page.getByRole("option", { name: /IP 2/ }).first()).toBeVisible();
  expect(await plot.evaluate((node) => node.isConnected)).toBe(true);
  expect(await page.evaluate(() => (window as unknown as { flashes: string[] }).flashes)).toEqual([]);
});

test("opening a material in a short Inspector brings the curve into view without moving focus", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1200, height: 640 });
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "element", tag: 1 }));
  const chip = page.locator(".inspector button.insp-chip").filter({ hasText: "Steel02" });
  await chip.click();
  await expect(chip).toBeFocused();
  await expect(page.locator(".inspector .insp-matresp-svg")).toBeInViewport({ ratio: 0.8 });
});
