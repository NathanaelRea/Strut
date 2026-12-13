import { expect, test } from "@playwright/test";
import type { Geometry } from "../src/contract.js";
import { modelHealth } from "../src/features/browser/health.js";

const geometry: Geometry = {
  ndm: 2,
  nodeIds: [1, 2],
  coords: [0, 0, 0, 1, 0, 0],
  elements: [{ id: 1, type: "truss", nodes: [1, 2] }],
  fixed: [{ node: 1, dofs: [1, 2] }],
  masses: { nodes: [2], values: [2, 2, 0] },
};
const reactions = { nodes: [1], times: [1], fx: [-4], fy: [0], fz: [0] };

test("a zero transient residual remains a partial balance", () => {
  const report = modelHealth(geometry, {
    reactions: {
      ...reactions,
      nodalBalance: {
        kind: "transient",
        status: "partial",
        frame: 4,
        time: 1,
        applied: [8, 0, 0],
        inertia: [4, 0, 0],
        reaction: [-4, 0, 0],
        residual: [0, 0, 0],
        relative: 0,
        reason: "Damping is unavailable. Equilibrium is unverified.",
      },
    },
    lengthUnit: "m",
  });
  expect(report.equilibrium).toBeNull();
  const findings = report.items.filter((item) => item.category === "equilibrium");
  expect(findings).toHaveLength(1);
  expect(findings[0]).toMatchObject({
    level: "info",
    title: expect.stringContaining("frame 4"),
    detail: expect.stringContaining("Equilibrium is unverified"),
  });
});

test("unavailable transient force terms stay visible without reaction samples", () => {
  const report = modelHealth(geometry, {
    reactions: {
      nodes: [],
      times: [],
      fx: [],
      fy: [],
      fz: [],
      nodalBalance: { kind: "transient", status: "unavailable", reason: "Missing acceleration." },
    },
  });
  expect(report.items.find((item) => item.id === "equilibrium:transient")).toMatchObject({
    level: "info",
    title: "Transient force balance unavailable",
    detail: "Missing acceleration. Equilibrium is unverified.",
  });
});
