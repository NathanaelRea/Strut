import { expect, test, type Page, type Locator } from "@playwright/test";
import { readFile } from "node:fs/promises";

// The service's analytical portal frame has a damped roof mode, independent
// of the GUI's series, unit formatting and frame indexing.
const roof = (t: number) => 0.1 * Math.exp(-t) * Math.sin(10 * t);
async function csv(page: Page, button: Locator) {
  const download = page.waitForEvent("download");
  await button.click();
  const lines = (await readFile(await (await download).path(), "utf8")).trim().split(/\r?\n/);
  const start = lines.findIndex((l) => l.startsWith("frame,"));
  expect(start).toBeGreaterThanOrEqual(0);
  const header = lines[start].split(",");
  return lines.slice(start + 1).map((l) => {
    const cells = l.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/);
    expect(cells).toHaveLength(header.length);
    return Object.fromEntries(header.map((key, i) => [key, cells[i]]));
  });
}
test("portal frame readouts and CSV match analytical motion, base reaction and governing steps", async ({
  page,
}) => {
  await page.goto("/?renderer=canvas2d&bench=1");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".panel-browser")).toContainText("Nodes");
  await page.evaluate(async () => {
    await window.__gui!.app.run({ capture: { preset: "full" } });
  });
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(14);
  await page.evaluate(() => window.__gui!.app.cancel());
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.status)).toBe("cancelled");
  await page.evaluate(() => {
    const a = window.__gui!.app;
    a.setView({ digits: 6 });
    a.seekFrame(2);
    a.runCommand("response.global");
  });
  const response = page.locator(".response-detail");
  const readout = response.locator(".response-readout");
  await expect(readout).toContainText("Base Fx");
  const label = await readout.innerText();
  expect(Number(/Ux\s+([\d.e+-]+)/.exec(label)?.[1])).toBeCloseTo(roof(0.15), 6);
  expect(Number(/Base Fx\s+([\d.e+-]+)/.exec(label.replaceAll("−", "-"))?.[1])).toBeCloseTo(
    -100 * roof(0.15),
    4,
  );
  const rows = await csv(page, response.getByRole("button", { name: "CSV", exact: true }));
  expect(rows.length).toBe(await page.evaluate(() => window.__gui!.app.getState().run.count));
  for (const [i, row] of rows.entries()) {
    const t = (i + 1) * 0.05;
    expect(+row.frame).toBe(i + 1);
    expect(+row.Time).toBeCloseTo(t, 7);
    expect(+row.X).toBeCloseTo(roof(t), 7);
    expect(+row.Y).toBeCloseTo(-100 * roof(t), 5);
  }
  await page.evaluate(() => window.__gui!.app.runCommand("focus.storeys"));
  const storeys = page.locator("#storeys");
  const bounds = await csv(page, storeys.getByRole("button", { name: "Envelope CSV", exact: true }));
  for (const [stat, frame] of [
    ["min", 9],
    ["max", 3],
  ] as const) {
    const row = bounds.find(
      (r) =>
        r.Quantity === "Mean level translation" &&
        +r.Elevation === 6 &&
        r.Component === "X" &&
        r.Statistic === stat,
    )!;
    expect(+row.frame).toBe(frame);
    expect(+row.Value).toBeCloseTo(roof(0.05 * frame), 7);
  }
});
