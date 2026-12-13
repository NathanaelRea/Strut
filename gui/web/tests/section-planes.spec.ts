import { expect, test, type Page } from "@playwright/test";
import {
  classifyPlane,
  planeFromLine,
  planeOutline,
  sumEndForces,
  transferMoment,
  wallForces,
  wallFrame,
  wallPanels,
} from "../src/state/resultants.js";
import { averageRows, averagedValue, planAveraging } from "../src/features/viewport/shell-average.js";

const close = (a: ArrayLike<number>, b: number[], eps = 1e-9) =>
  b.forEach((v, i) => expect(Math.abs(a[i] - v)).toBeLessThan(eps));

// A column 0→4 on z, a beam at z = 4, and a two-quad wall in the x–z plane from z = 0 to 2.
const geometry = {
  nodeIds: [1, 2, 3, 4, 5, 6, 7, 8, 9],
  coords: [0, 0, 0, 0, 0, 4, 5, 0, 4, 10, 0, 0, 12, 0, 0, 14, 0, 0, 10, 0, 2, 12, 0, 2, 14, 0, 2],
  elements: [
    { id: 1, type: "elasticBeamColumn", nodes: [1, 2] },
    { id: 2, type: "elasticBeamColumn", nodes: [2, 3] },
    { id: 3, type: "ShellMITC4", nodes: [4, 5, 8, 7] },
    { id: 4, type: "ShellMITC4", nodes: [5, 6, 9, 8] },
  ],
};

test("classify a general plane: crossed members, end terms and rejected shell interiors", () => {
  const plane = { normal: [0, 0, 1], point: [0, 0, 1] };
  const c = classifyPlane(geometry, plane);
  expect(c.crossings.map((x) => x.element).sort()).toEqual([1, 3, 4]);
  const column = c.crossings.find((x) => x.element === 1)!;
  expect(column.member).toBe(true);
  expect(column.t).toBeCloseTo(0.25);
  close(column.point, [0, 0, 1]);
  expect(c.unsupported.map((x) => x.element).sort()).toEqual([3, 4]);
  // At the wall's top edge the shells end on the plane: nodal terms, no interior crossings.
  const top = classifyPlane(geometry, { normal: [0, 0, -1], point: [0, 0, 2] });
  expect(top.ends.sort()).toEqual([3, 4]);
  expect(top.nodes.sort()).toEqual([7, 8, 9]);
  expect(top.unsupported).toEqual([]);
});

test("a drawn line gives the plane edge-on to the view, keeping the right-hand side", () => {
  // Plan view (looking down −z, toward-eye +z): a stroke along +x keeps −y.
  const plane = planeFromLine([0, 0, 0], [1, 0, 0], [0, 0, 1])!;
  close(plane.normal, [0, -1, 0]);
  expect(planeFromLine([0, 0, 0], [0, 0, 1], [0, 0, 1])).toBeNull();
  const outline = planeOutline([0, 0, 0], [1, 1, 1], { normal: [0, 0, 1], point: [0, 0, 0.5] });
  expect(outline).toHaveLength(4);
  for (const p of outline) expect(p[2]).toBeCloseTo(0.5);
  expect(
    planeOutline([0, 0, 0], [1, 1, 1], { normal: [1, 1, 1], point: [1, 1, 1].map((v) => v / 2) }),
  ).toHaveLength(6);
});

test("moment transfer, end-force sums and wall resultants", () => {
  close(transferMoment([0, 0, 0], [0, 0, 10], [1, 0, 0], [0, 0, 0]), [0, -10, 0]);
  const layout = {
    byId: new Map([
      [3, { id: 3, offset: 0, components: ["0:Fx", "0:Fy", "0:Fz", "1:Fx", "1:Fy", "1:Fz"] }],
      [4, { id: 4, offset: 6, components: ["0:Fx", "0:Fy", "0:Fz", "1:Fx", "1:Fy", "1:Fz"] }],
    ]),
  };
  // Bottom of the wall: node 4 (x = 10) and 6 (x = 14) carry 5 up and 1 sideways each, node 5 3 up.
  const row = [1, 0, 5, 0, 0, 1.5, 0, 0, 1.5, 1, 0, 5];
  const r = sumEndForces(geometry, layout, row, [3, 4], new Set([4, 5, 6]), [12, 0, 0]);
  expect(r.terms).toBe(4);
  close(r.force, [2, 0, 13]);
  // Equal verticals at ±2 cancel about the centroid; the horizontals act at z = 0.
  close(r.moment, [0, 0, 0]);
  const frame = wallFrame(
    [
      [10, 0, 0],
      [12, 0, 0],
      [14, 0, 0],
    ],
    [0, 0, 1],
  )!;
  close(frame.length, [1, 0, 0]);
  close(frame.centroid, [12, 0, 0]);
  expect(frame.extent).toBeCloseTo(4);
  // Moments about the origin move to the centroid: N, V and in-plane M read directly.
  const forces = wallForces([2, 0, 13], [0, -156, 0], [0, 0, 0], frame);
  expect(forces.N).toBeCloseTo(13);
  expect(forces.V).toBeCloseTo(2);
  expect(forces.M).toBeCloseTo(0);
  expect(forces.Mo).toBeCloseTo(0);
});

test("nodal shell averaging only joins shells whose local axes agree", () => {
  const layout = {
    byId: new Map([
      [3, { id: 3, offset: 0, components: ["1:N11", "2:N11", "3:N11", "4:N11"] }],
      [4, { id: 4, offset: 4, components: ["1:N11", "2:N11", "3:N11", "4:N11"] }],
    ]),
  };
  const row = new Float32Array([1, 1, 1, 1, 3, 3, 3, 3]);
  const element = planAveraging(geometry, layout, "N11", "element")!;
  const means = averageRows(element, row) as Float32Array;
  expect([...means]).toEqual([1, 3]);
  const nodal = planAveraging(geometry, layout, "N11", "nodal")!;
  expect(nodal.smooth).toBe(true);
  const values = averageRows(nodal, row) as Float32Array;
  const at = (tag: number, node: number) => values[nodal.layout.byId.get(tag)!.nodeOffsets!.get(node)!];
  expect(at(3, 4)).toBe(1);
  expect(at(3, 5)).toBe(2);
  expect(at(4, 5)).toBe(2);
  expect(at(4, 6)).toBe(3);
  expect(averagedValue(nodal, values, 3)).toBeCloseTo(1.5);
  // Flip the second shell's node order: its local 1-axis reverses, so shared nodes stay apart.
  const flipped = {
    ...geometry,
    elements: [geometry.elements[2], { ...geometry.elements[3], nodes: [6, 5, 8, 9] }],
  };
  const apart = planAveraging(flipped, layout, "N11", "nodal")!;
  const split = averageRows(apart, row) as Float32Array;
  expect(split[apart.layout.byId.get(3)!.nodeOffsets!.get(5)!]).toBe(1);
  expect(split[apart.layout.byId.get(4)!.nodeOffsets!.get(5)!]).toBe(3);
});

async function frame(page: Page) {
  page.on("pageerror", (error) => {
    throw error;
  });
  await page.goto("/?api=mock&renderer=canvas2d&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await expect(page.getByText("Small space frame", { exact: true }).first()).toBeVisible();
}

test("selection resultant sums end forces at the playhead and saves a tracked cut", async ({ page }) => {
  await frame(page);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().run.count)).toBeGreaterThan(4);
  await page.evaluate(() => {
    const app = window.__gui!.app;
    const g = app.currentModel().geometry;
    app.setSelection(g.elements.slice(0, 4).map((e) => ({ kind: "element", tag: e.id })));
  });
  const card = page.locator(".insp-quick");
  await expect(card).toBeVisible();
  await expect(card).toContainText("Fx");
  await expect(card).toContainText("end terms at bottom nodes");
  await card.getByRole("button", { name: "Track over time" }).click();
  const cut = await page.evaluate(() => window.__gui!.app.getState().engineering.cuts.at(-1));
  expect(cut.definition.elements).toHaveLength(4);
  expect(cut.definition.reference.mode).toBe("point");
});

test("a general plane cut is described, drawn and keeps axis cuts unchanged", async ({ page }) => {
  await frame(page);
  const definition = await page.evaluate(() => {
    const app = window.__gui!.app;
    const cut = app.addCut("Skew", { plane: { normal: [1, 0, 1], point: [0, 0, 1.5] } });
    app.addCut("Axis", { axis: 2, coordinate: 0 });
    app.setView({ activeCutId: cut.id });
    return app.getState().engineering.cuts.map((c) => c.definition);
  });
  expect(definition[0].plane.normal).toEqual([1, 0, 1]);
  expect(definition[1]).toMatchObject({ axis: 2, coordinate: 0 });
  expect(definition[1].plane).toBeUndefined();
  await page.evaluate(() => window.__gui!.app.runCommand("storeys.cuts"));
  await expect(page.locator(".storeys-note")).toContainText("n (");
  expect(await page.evaluate(() => window.__gui!.app.getState().commands.has("viewport.drawCut"))).toBe(true);
});

test("mean stress recovery is explicit and folded panels keep separate local axes", () => {
  const g = {
    ...geometry,
    nodeIds: [...geometry.nodeIds, 10, 11],
    coords: [...geometry.coords, 14, 2, 0, 14, 2, 2],
    elements: [...geometry.elements, { id: 5, type: "ShellMITC4", nodes: [6, 10, 11, 9] }],
  };
  const plane = { normal: [0, 0, 1], point: [0, 0, 1], continuum: "mean" as const };
  expect(classifyPlane(g, plane).unsupported).toHaveLength(0);
  expect(wallPanels(g, [1, 3, 4, 5])).toEqual([[3, 4], [5]]);
  const face = classifyPlane(g, { ...plane, elements: [3, 4] });
  expect(face.points).toHaveLength(3);
  const section = classifyPlane(g, { ...plane, elements: [5] });
  expect(section.crossings.map((c) => c.element)).toEqual([5]);
  const panel = wallFrame(section.points, plane.normal)!;
  close(panel.centroid, [14, 1, 1]);
  close(panel.length, [0, 1, 0]);
  expect(panel.extent).toBeCloseTo(2);
});
