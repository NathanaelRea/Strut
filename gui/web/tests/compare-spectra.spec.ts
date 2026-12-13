import { expect, test, type Page } from "@playwright/test";
import {
  amplitudeSpectrum,
  defaultPeriods,
  fft,
  resampleUniform,
  responseSpectrum,
} from "../src/features/plots/spectral.js";
import {
  change,
  diffHunks,
  diffLines,
  diffStats,
  differenceSeries,
  displacementDifference,
  governingChanges,
  matchNodes,
  nodeEnvelopeChanges,
  unitMismatch,
} from "../src/features/plots/compare-math.js";

const sine = (amp: number, hz: number, dt: number, n: number) => {
  const t = Float64Array.from({ length: n }, (_, i) => i * dt);
  return { t, y: Float64Array.from(t, (x) => amp * Math.sin(2 * Math.PI * hz * x)) };
};

test("FFT matches a direct DFT", () => {
  const n = 16;
  const x = Array.from({ length: n }, (_, i) => Math.cos(i) + 0.3 * i);
  const re = Float64Array.from(x),
    im = new Float64Array(n);
  fft(re, im);
  for (let k = 0; k < n; k++) {
    let sr = 0,
      si = 0;
    for (let j = 0; j < n; j++) {
      sr += x[j] * Math.cos((-2 * Math.PI * k * j) / n);
      si += x[j] * Math.sin((-2 * Math.PI * k * j) / n);
    }
    expect(re[k]).toBeCloseTo(sr, 9);
    expect(im[k]).toBeCloseTo(si, 9);
  }
});

test("Fourier amplitude recovers a sine's frequency and amplitude", () => {
  const { t, y } = sine(2.5, 4, 0.01, 1024);
  const sp = amplitudeSpectrum(t, y)!;
  expect(sp.resampled).toBe(false);
  expect(sp.nyquist).toBeCloseTo(50, 9);
  expect(Math.abs(sp.dominant - 4)).toBeLessThan(sp.df);
  expect(Math.max(...sp.amp)).toBeGreaterThan(2.2);
  expect(Math.max(...sp.amp)).toBeLessThan(2.55);
});

test("non-uniform samples are resampled before the transform", () => {
  const t = [0, 0.1, 0.25, 0.3, 0.4, 0.5, 0.6];
  const u = resampleUniform(
    t,
    t.map((x) => 2 * x),
  )!;
  expect(u.resampled).toBe(true);
  expect(u.dt).toBeCloseTo(0.1, 12);
  expect(Array.from(u.y)).toEqual(Array.from({ length: 7 }, (_, i) => expect.closeTo(0.2 * i, 9)));
  expect(resampleUniform([0, 1, 2], [0, 1, 2])).toBeNull();
});

test("response spectrum: PGA at T = 0 and resonance build-up near 1/(2ζ)", () => {
  const { t, y } = sine(1, 1, 0.005, 12000); // 60 s of 1 Hz ground acceleration
  const periods = Float64Array.from([0, 0.2, 1, 3]);
  const rs = responseSpectrum(t, y, { damping: 0.05, periods })!;
  expect(rs.psa[0]).toBeCloseTo(1, 6);
  // Steady-state resonance: PSa = ag / (2ζ) = 10.
  expect(rs.psa[2]).toBeGreaterThan(9.5);
  expect(rs.psa[2]).toBeLessThan(10.5);
  // Stiff oscillator follows the ground; flexible one barely moves in acceleration.
  expect(rs.psa[1]).toBeGreaterThan(1);
  expect(rs.psa[1]).toBeLessThan(1.2);
  expect(rs.psa[3]).toBeLessThan(0.5);
  expect(rs.sd[2]).toBeCloseTo(rs.psa[2] / (2 * Math.PI) ** 2, 9);
  const zero = responseSpectrum(t, new Float64Array(t.length), { periods: defaultPeriods(2, 10) })!;
  expect(Math.max(...zero.psa)).toBe(0);
});

test("absolute and percentage changes, and difference histories", () => {
  expect(change(2, 3)).toEqual({ base: 2, current: 3, abs: 1, pct: 50 });
  expect(change(-4, -2).pct).toBe(50);
  expect(change(0, 1).pct).toBeNull();
  const diff = differenceSeries([0, 0.5, 1, 2], [1, 1, 1, 1], [0, 1], [0, 2]);
  expect(Array.from(diff.slice(0, 3))).toEqual([1, 0, -1]);
  expect(Number.isNaN(diff[3])).toBe(true);
});

test("displacement differences match nodes by tag and governing envelopes report moves", () => {
  const base = { nodeIds: [1, 2, 3], coords: [0, 0, 0, 1, 0, 0, 2, 0, 0] };
  const cur = { nodeIds: [3, 1, 9], coords: [2, 0, 0, 0, 0, 0, 5, 0, 0] };
  const map = matchNodes(base, cur);
  expect(Array.from(map)).toEqual([2, 0, -1]);
  expect(map.matched).toBe(2);
  const d = displacementDifference([3, 4, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0], map, 3, 3);
  expect(d[0]).toBeCloseTo(5);
  expect(d[1]).toBe(0);
  expect(Number.isNaN(d[2])).toBe(true);
  expect(d.max).toBeCloseTo(5);
  // Envelopes: 4 values per node (|ux|, |uy|, |uz|, |u|).
  const be = [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 4];
  const ce = [0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0, 0];
  const governing = governingChanges(be, base.nodeIds, ce, cur.nodeIds);
  const mag = governing.find((r) => r.component === "|u|")!;
  expect(mag).toMatchObject({ baseNode: 3, currentNode: 3, moved: false });
  expect(mag.change).toEqual({ base: 4, current: 5, abs: 1, pct: 25 });
  const nodes = nodeEnvelopeChanges(be, ce, cur.nodeIds, map, 3);
  expect(nodes.map((r) => r.node)).toEqual([3, 1]);
  expect(nodes[0].change).toEqual({ base: 4, current: 5, abs: 1, pct: 25 });
  expect(nodes[1].change.abs).toBe(0);
});

test("script diff finds the edited lines and groups them in hunks", () => {
  const a = Array.from({ length: 20 }, (_, i) => `line ${i}`).join("\n");
  const lines = a.split("\n");
  lines[3] = "changed 3";
  lines.splice(15, 1);
  lines.push("tail");
  const ops = diffLines(a, lines.join("\n"));
  expect(diffStats(ops)).toEqual({ added: 2, removed: 2 });
  const hunks = diffHunks(ops, 2);
  // The removal near the end and the appended line share their context, so they merge.
  expect(hunks).toHaveLength(2);
  expect(hunks[1].skippedBefore).toBe(7);
  expect(hunks[0].ops.find((op) => op.kind === "del")).toMatchObject({ a: 4, text: "line 3" });
  expect(hunks[0].ops.find((op) => op.kind === "add")).toMatchObject({ b: 4, text: "changed 3" });
  expect(diffLines("x\ny", "x\ny").every((op) => op.kind === "eq")).toBe(true);
});

test("unit mismatches ignore units a run did not report", () => {
  expect(unitMismatch({ force: "kN", length: "m" }, { force: "N", length: "m" })).toEqual(["force"]);
  expect(unitMismatch({ force: "kN" }, null)).toEqual([]);
  expect(unitMismatch({ force: "kN" }, { length: "mm" })).toEqual([]);
});

async function frame(page: Page) {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
}
// Mock runs last about 20 s; a cancelled run with a few hundred frames is enough to compare.
const shortRun = (page: Page) =>
  page.evaluate(async () => {
    const app = window.__gui!.app;
    await app.run({ capture: { preset: "quick" } });
    await new Promise<void>((resolve) => {
      const off = app.select(
        (s) => s.run.count > 150 || ["completed", "failed", "cancelled"].includes(s.run.status),
        (enough) => {
          if (!enough) return;
          queueMicrotask(() => off());
          resolve();
        },
      );
    });
    await app.cancel();
    await new Promise<void>((resolve) => {
      const off = app.select(
        (s) => ["completed", "failed", "cancelled"].includes(s.run.status),
        (done) => {
          if (!done) return;
          queueMicrotask(() => off());
          resolve();
        },
      );
    });
    return app.getState().run.id;
  });

test("comparison workspace pins a baseline and compares a second run", async ({ page }) => {
  await frame(page);
  const first = await shortRun(page);
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.setSelection([13, 14].map((tag) => ({ kind: "node" as const, tag })));
    await app.runCommand("plots.plot-selection");
  });
  await expect
    .poll(() =>
      page.evaluate(() =>
        [...window.__gui!.app.getState().plots.data.values()].every((v) => v.status === "ready"),
      ),
    )
    .toBe(true);
  await page.evaluate(() => window.__gui!.app.runCommand("plots.pin-baseline"));
  const panel = page.locator(".plots-compare");
  await expect(panel).toBeVisible();
  await expect(panel.locator(".cmp-card[data-role=baseline]")).toBeVisible({ timeout: 15000 });
  await expect(panel.locator(".cmp-warning")).toContainText("The displayed run is the baseline");

  const second = await shortRun(page);
  expect(second).not.toBe(first);
  await expect(panel.locator(".cmp-card[data-role=current]")).not.toContainText("No run");
  await expect(panel.locator(".cmp-warning")).toHaveCount(0);

  // Viewports: three synchronized canvases with drawn content.
  const canvases = panel.locator(".cmp-vp canvas");
  await expect(canvases).toHaveCount(3);
  await expect(panel.locator(".cmp-vp[data-role=difference] .cmp-vp-label")).toContainText("|Δu|");
  await expect(panel.locator(".cmp-legend-max")).toContainText("0 –");

  // Overlaid histories follow the baseline's series on the second run.
  await page.evaluate(() => {
    const app = window.__gui!.app;
    app.removeSeries(app.getState().plots.series[0].id);
  });
  await page.evaluate(() => window.__gui!.app.runCommand("plots.compare.histories"));
  await expect(panel.locator(".cmp-hist")).toHaveCount(4);
  await expect(panel.locator(".cmp-hist").first().locator(".cmp-stat")).toHaveCount(4);
  expect(await page.evaluate(() => window.__gui!.app.getState().plots.series.length)).toBe(3);

  // Envelope changes: governing rows for each component, with percentages.
  await page.evaluate(() => window.__gui!.app.runCommand("plots.compare.envelope"));
  await expect(panel.locator(".cmp-envelope .cmp-table").first().locator("tbody tr")).toHaveCount(4);
  await expect(panel.locator(".cmp-envelope")).toContainText("Δ %");

  // Script diff of identical scripts.
  await page.evaluate(() => window.__gui!.app.runCommand("plots.compare.script"));
  await expect(panel.locator(".cmp-script")).toContainText(/Scripts are identical|not retained|Provenance/);

  // Spectra of the first plotted series, with the baseline overlaid.
  await page.evaluate(() => window.__gui!.app.runCommand("plots.response-spectrum"));
  const spectra = page.locator(".plots-spectra");
  await expect(spectra).toBeVisible();
  await expect(spectra.locator(".spec-info")).toContainText("PSA");
  await page.evaluate(() => window.__gui!.app.runCommand("plots.spectra"));
  await expect(spectra.locator(".spec-info")).toContainText("dominant");
});

test("spectra reject discontinuous or invalid samples before allocating a uniform grid", () => {
  expect(resampleUniform([0, 1, 1, 2], [1, 2, 3, 4])).toBeNull();
  expect(resampleUniform([0, 1, 2, 3], [1, NaN, 3, 4])).toBeNull();
  expect(resampleUniform([0, 1e-8, 2e-8, 1000], [1, 2, 3, 4])).toBeNull();
});

test("response spectrum uses input motion without a plotted series", async ({ page }) => {
  await frame(page);
  await page.evaluate(() => {
    const app = window.__gui!.app;
    Object.assign(app, {
      inputMotions: () => [{ axis: 1, times: [0, 0.1, 0.2, 0.3, 0.4], acceleration: [0, 2, 0, -2, 0] }],
    });
    return app.runCommand("plots.response-spectrum");
  });
  await expect(page.locator(".plots-spectra .spec-info")).toContainText("Input acceleration · Y");
  await expect(page.locator(".plots-spectra .spec-info")).toContainText("PGA 2");
});
