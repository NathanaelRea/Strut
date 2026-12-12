import { test, expect } from "@playwright/test";
import { prepareScene, buildVisibility } from "../src/viewport/scene.js";

test("surface and volume meshes have complete faces and only physical outline edges", () => {
  const cases: [string, number, number, number][] = [
    ["FourNodeQuad", 4, 2, 4],
    ["ShellMITC9", 9, 8, 8],
    ["NineFourNodeQuadUP", 9, 8, 8],
    ["SixNodeTri", 6, 4, 6],
    ["FourNodeTetrahedron", 4, 4, 6],
    ["TenNodeTetrahedron", 10, 16, 12],
    ["Brick", 8, 12, 12],
    ["TwentyEightNodeBrickUP", 20, 36, 24],
    ["PFEMElement2D", 6, 1, 3],
    ["PML2D_12", 5, 4, 4],
    ["Joint3D", 6, 8, 12],
  ];
  for (const [type, n, faces, edges] of cases) {
    const nodes = Array.from({ length: n }, (_, i) => i + 1);
    const scene = prepareScene({
      ndm: 3,
      nodeIds: nodes,
      coords: nodes.flatMap((i) => [i, i % 2, i % 3]),
      elements: [{ id: 7, type, nodes }],
      fixed: [],
    });
    const mesh = buildVisibility(scene);
    expect
      .soft([mesh.tris.length / 3, mesh.edges.length / 2, mesh.lines.length], type)
      .toEqual([faces, edges, 0]);
    expect
      .soft(
        [...mesh.tris].every((i) => i < n),
        type,
      )
      .toBeTruthy();
    if (type === "ShellMITC9") expect([...mesh.edges]).not.toContain(8);
    if (type === "PFEMElement2D") expect.soft([...mesh.tris]).toEqual([0, 2, 4]);
  }
});

for (const kind of ["webgl2", "canvas2d"]) {
  test(`${kind} draws and picks the inside of a slender quad and fits its depth`, async ({ page }) => {
    await page.goto("/?api=mock&bench=1&renderer=" + kind);
    await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
    await expect(page.locator(".vp-canvas")).toBeVisible();
    const result = await page.evaluate(async () => {
      const r = window.__gui!.renderer!;
      const geometry = {
        ndm: 2,
        nodeIds: [1, 2, 3, 4],
        coords: [0, 0, 0, 1, 0, 0, 1, 160, 0, 0, 160, 0],
        elements: [{ id: 58, type: "FourNodeQuad", nodes: [1, 2, 3, 4], thickness: 1, material: "1" }],
        fixed: [],
      };
      r.setGeometry(geometry);
      r.setOptions({ style: "both", solids: true });
      r.setStretch(32, 1);
      r.fit("front", { animate: false });
      const { width, height } = r.camera();
      const x = width / 2 + height * 0.055,
        y = height / 2;
      const pic = r.exportCanvas(),
        ctx = pic.getContext("2d")!;
      const pixel = (x: number, y: number) => Array.from(ctx.getImageData(x, y, 1, 1).data);
      const inside = await r.pickAt(x, y);
      r.setStretch(1, 1);
      r.exportCanvas();
      const outside = await r.pickAt(x, y);
      r.setGeometry({ ...geometry, coords: [0, 0, 0, 1, 0, 0, 1, 0.5, 0, 0, 0.5, 0] });
      r.fit("iso", { animate: false });
      const iso = r.exportCanvas().getContext("2d")!;
      return {
        kind: r.kind,
        inside,
        outside,
        filled: pixel(1, 1).join() !== pixel(x, y).join(),
        top: Array.from(iso.getImageData(width / 2, 1, 1, 1).data),
        bg: pixel(1, 1),
      };
    });
    expect(result.kind).toBe(kind);
    expect(result.inside).toMatchObject({ kind: "element", tag: 58 });
    expect(result.outside).toBeNull();
    expect(result.filled).toBe(true);
    expect(result.top).toEqual(result.bg);
  });
}
