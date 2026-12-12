import { expect, test } from "@playwright/test";
import {
  analysisStages,
  recommendPanels,
  stageAt,
  suggestPlots,
  suggestPreset,
  type AppState,
} from "../src/state/adaptive.js";
import type { Element, Geometry } from "../src/contract.js";

type Call = {
  call: number;
  kind: string;
  steps: number;
  stepsDone: number;
  rc: number | null;
  firstFrame: number;
  endFrame: number | null;
};

function geometry(ndm: 2 | 3, points: number[][], elements: [string, number, number][]): Geometry {
  return {
    ndm,
    nodeIds: points.map((_, i) => i + 1),
    coords: points.flatMap(([x, y, z = 0]) => [x, y, z]),
    elements: elements.map(([type, a, b], i): Element => ({ id: i + 1, type, nodes: [a, b] })),
    fixed: [],
  };
}

function state({
  geo = null as Geometry | null,
  calls = [] as Call[],
  modes = 0,
  count = 0,
  time = "",
  mass = false,
  active = null as number | null,
} = {}): AppState {
  return {
    model: { geometry: geo, summary: geo ? { totalMass: [mass ? 1 : 0] } : null },
    run: { geometry: null, firstFrame: 0, count, calls, path: null, reactions: { unsupported: false } },
    script: null,
    modes: {
      list: { data: modes ? Array.from({ length: modes }, (_, i) => ({ index: i + 1 })) : null },
      active,
    },
    organization: { metadata: { data: null } },
    view: { units: { time } },
    selection: { primary: null },
  } as unknown as AppState;
}

// A 3-storey, 2-bay frame: columns and beams on four elevations.
function building(): Geometry {
  const pts: number[][] = [];
  for (let z = 0; z <= 3; z++) for (let x = 0; x <= 2; x++) pts.push([x * 6, 0, z * 3.5]);
  const at = (x: number, z: number) => z * 3 + x + 1;
  const els: [string, number, number][] = [];
  for (let z = 0; z < 3; z++)
    for (let x = 0; x <= 2; x++) els.push(["forceBeamColumn", at(x, z), at(x, z + 1)]);
  for (let z = 1; z <= 3; z++)
    for (let x = 0; x < 2; x++) els.push(["elasticBeamColumn", at(x, z), at(x + 1, z)]);
  return geometry(3, pts, els);
}

// A long deck on piers with bearings.
function bridge(): Geometry {
  const pts: number[][] = [];
  for (let i = 0; i <= 8; i++) pts.push([i * 30, 0, 8]);
  for (let i = 0; i <= 8; i += 2) pts.push([i * 30, 0, 0]);
  const els: [string, number, number][] = [];
  for (let i = 1; i <= 8; i++) els.push(["elasticBeamColumn", i, i + 1]);
  [1, 3, 5, 7, 9].forEach((deck, k) => els.push(["elastomericBearingPlasticity", 10 + k, deck]));
  return geometry(3, pts, els);
}

const soil = () =>
  geometry(
    2,
    [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0, 2],
      [1, 2],
    ],
    [
      ["SSPquadUP", 1, 2],
      ["SSPquadUP", 4, 3],
      ["quadUP", 3, 6],
      ["quadUP", 4, 5],
      ["SSPquadUP", 5, 6],
    ],
  );

const single = () =>
  geometry(
    2,
    [
      [0, 0],
      [0, 0],
    ],
    [["zeroLength", 1, 2]],
  );

test("suggests a preset only on clear evidence", () => {
  expect(suggestPreset(state())).toBe("general");
  expect(suggestPreset(state({ geo: building() }))).toBe("building");
  expect(suggestPreset(state({ geo: bridge() }))).toBe("bridge");
  expect(suggestPreset(state({ geo: soil() }))).toBe("geotechnical");
  expect(suggestPreset(state({ geo: single() }))).toBe("component");
  const truss = geometry(
    2,
    [
      [0, 0],
      [4, 0],
      [2, 1],
      [6, 1],
      [8, 0],
      [10, 1],
    ],
    [
      ["truss", 1, 2],
      ["truss", 2, 3],
      ["truss", 3, 4],
      ["truss", 4, 5],
      ["truss", 5, 6],
    ],
  );
  expect(suggestPreset(state({ geo: truss }))).toBe("general");
});

test("recommends panels with data behind them and accepts any preset case", () => {
  const before = recommendPanels(state({ geo: building() }), "Building");
  expect(before).toContain("storeys");
  expect(before).toContain("member");
  expect(before).not.toContain("transport");
  expect(before).not.toContain("modes");

  const ran = state({
    geo: building(),
    count: 10,
    mass: true,
    modes: 3,
    calls: [{ call: 1, kind: "transient", steps: 10, stepsDone: 10, rc: 0, firstFrame: 0, endFrame: 10 }],
  });
  const panels = recommendPanels(ran, "building");
  for (const id of ["viewport", "transport", "modes", "response", "plots", "storeys"])
    expect(panels).toContain(id);
  expect(new Set(panels).size).toBe(panels.length);

  expect(recommendPanels(state({ geo: soil() }), "geotechnical")).not.toContain("member");
  expect(recommendPanels(state({ geo: soil() }), "unknown")).toEqual(
    recommendPanels(state({ geo: soil() }), "automatic"),
  );
});

test("automatic keeps every domain of a mixed model", () => {
  const mixed = soil();
  const frame = building();
  const offset = mixed.nodeIds.length;
  mixed.nodeIds.push(...frame.nodeIds.map((n) => n + offset));
  mixed.coords = [...mixed.coords, ...frame.coords];
  mixed.ndm = 3;
  mixed.elements.push(
    ...frame.elements.map((e) => ({ ...e, id: e.id + 100, nodes: e.nodes.map((n) => n + offset) })),
  );
  const s = state({ geo: mixed });
  expect(suggestPreset(s)).toBe("general");
  const panels = recommendPanels(s, "automatic");
  expect(panels).toContain("member");
  expect(panels).toContain("storeys");
  expect(panels).toContain("tables");
});

test("stages cover modal, static and transient without guessing units", () => {
  const calls: Call[] = [
    { call: 1, kind: "static", steps: 10, stepsDone: 10, rc: 0, firstFrame: 0, endFrame: 10 },
    { call: 2, kind: "transient", steps: 20, stepsDone: 5, rc: null, firstFrame: 10, endFrame: null },
  ];
  const s = state({ geo: building(), calls, modes: 2, count: 15 });
  const stages = analysisStages(s);
  expect(stages.map((x) => x.kind)).toEqual(["modal", "static", "transient"]);
  expect(stages.map((x) => x.unit)).toEqual(["", "", ""]);
  expect(stages[1]).toMatchObject({ key: "step", status: "ok", label: "#1 static · 10 steps" });
  expect(stages[2]).toMatchObject({ key: "t", status: "live", endFrame: 15 });
  expect(stageAt(s, 3)?.id).toBe("call:1");
  expect(stageAt(s, 12)?.id).toBe("call:2");

  const withUnit = analysisStages(state({ calls, time: "s" }));
  expect(withUnit.map((x) => x.unit)).toEqual(["", "s"]);
  expect(stageAt(state({ calls, modes: 1, active: 1 }), 12)?.kind).toBe("modal");
});

test("suggested plots follow the analyses that ran", () => {
  expect(suggestPlots(state({ geo: building() }))).toEqual([]);
  const staticOnly = suggestPlots(
    state({
      geo: building(),
      count: 4,
      calls: [{ call: 1, kind: "static", steps: 4, stepsDone: 4, rc: 0, firstFrame: 0, endFrame: 4 }],
    }),
  );
  expect(staticOnly.map((x) => x.label)).toContain("Base reactions vs step");
  expect(staticOnly.map((x) => x.label)).not.toContain("Base reactions vs time");
  const modal = suggestPlots(state({ geo: building(), modes: 3 }));
  expect(modal.map((x) => x.command)).toEqual(["focus.modes"]);
});

test("stage selection moves between a static and a transient call and suggests plots", async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1000 });
  await page.goto("/?api=mock&renderer=canvas2d&demo=1&bench=1");
  const stage = page.getByRole("button", { name: /Analysis stage/ });
  await expect(stage).toContainText("#2 transient", { timeout: 10000 });
  await stage.press("ArrowUp");
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().frame)).toBe(0);
  await expect(stage).toContainText("#1 static");
  await stage.press("ArrowDown");
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getPlayhead().frame)).toBe(10);
  await page.getByRole("tab", { name: "Plots", exact: true }).click();
  await page.getByRole("button", { name: "Suggested" }).click();
  await expect(page.getByText("Base reactions vs time", { exact: true })).toBeVisible();
});
