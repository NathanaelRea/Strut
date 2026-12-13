import { expect, test, type Page } from "@playwright/test";
import {
  applyNamed,
  arrangementFor,
  emptyArrangement,
  emptyWorkspace,
  movePanel,
  readWorkspace,
  reorderPanel,
  resetArrangement,
  resolveDocks,
  saveNamed,
  setModelScope,
  setPinned,
  setPreset,
  setShown,
  storeArrangement,
} from "../src/state/workspace.js";

const PANELS = [
  { id: "scripts", slot: "left" as const },
  { id: "browser", slot: "left" as const },
  { id: "inspector", slot: "right" as const },
  { id: "modes", slot: "right" as const },
  { id: "console", slot: "bottom" as const },
  { id: "plots", slot: "bottom" as const },
  { id: "storeys", slot: "bottom" as const },
];
const shownIn = (docks, slot) => docks[slot].filter((x) => x.shown).map((x) => x.id);
const ids = (docks, slot) => docks[slot].map((x) => x.id);

test("recommendations decide visibility until the user chooses, per preset", () => {
  const recommended = new Set(["scripts", "browser", "inspector", "console"]);
  let arr = setPreset(emptyArrangement(), "building");
  expect(shownIn(resolveDocks(PANELS, arr, recommended), "bottom")).toEqual(["console"]);
  arr = setShown(arr, "storeys", true);
  arr = setShown(arr, "console", false);
  expect(shownIn(resolveDocks(PANELS, arr, recommended), "bottom")).toEqual(["storeys"]);
  // Choices belong to the preset they were made in.
  const bridge = setPreset(arr, "bridge");
  expect(shownIn(resolveDocks(PANELS, bridge, recommended), "bottom")).toEqual(["console"]);
  expect(shownIn(resolveDocks(PANELS, setPreset(bridge, "building"), recommended), "bottom")).toEqual([
    "storeys",
  ]);
  // Without a recommendation every panel is shown.
  expect(shownIn(resolveDocks(PANELS, emptyArrangement(), null), "right")).toEqual(["inspector", "modes"]);
});

test("pinned panels show in every preset and hiding one unpins it", () => {
  const recommended = new Set<string>();
  let arr = setPinned(emptyArrangement("general"), "modes", true);
  for (const preset of ["general", "bridge", "component"] as const)
    expect(shownIn(resolveDocks(PANELS, setPreset(arr, preset), recommended), "right")).toEqual(["modes"]);
  arr = setShown(arr, "modes", false);
  expect(arr.pinned).toEqual([]);
  expect(shownIn(resolveDocks(PANELS, arr, recommended), "right")).toEqual([]);
});

test("panels move between docks and keep a stable order", () => {
  let arr = movePanel(emptyArrangement(), PANELS, "plots", "right", 0);
  let docks = resolveDocks(PANELS, arr, null);
  expect(ids(docks, "right")).toEqual(["plots", "inspector", "modes"]);
  expect(ids(docks, "bottom")).toEqual(["console", "storeys"]);
  arr = reorderPanel(arr, PANELS, "plots", 2);
  expect(ids(resolveDocks(PANELS, arr, null), "right")).toEqual(["inspector", "modes", "plots"]);
  arr = reorderPanel(arr, PANELS, "plots", 5);
  expect(ids(resolveDocks(PANELS, arr, null), "right")).toEqual(["inspector", "modes", "plots"]);
  // Back home: the override disappears and the panel goes where it is put.
  arr = movePanel(arr, PANELS, "plots", "bottom", 1);
  expect(arr.slots).toEqual({});
  docks = resolveDocks(PANELS, arr, null);
  expect(ids(docks, "bottom")).toEqual(["console", "plots", "storeys"]);
  // A panel added later keeps its default neighbourhood.
  const more = [...PANELS, { id: "tables", slot: "bottom" as const }];
  expect(ids(resolveDocks(more, arr, null), "bottom")).toEqual(["console", "plots", "storeys", "tables"]);
});

test("named and model workspaces store, apply and reset independently", () => {
  let ws = emptyWorkspace();
  ws = storeArrangement(ws, null, setShown(setPreset(ws.current, "bridge"), "console", false));
  ws = saveNamed(ws, "  Review ", ws.current, { sizes: { left: 300 } });
  expect(Object.keys(ws.saved)).toEqual(["Review"]);
  expect(ws.active).toBe("Review");
  ws = storeArrangement(ws, null, emptyArrangement("component"));
  expect(ws.active).toBeNull();

  // A model keeps its own arrangement; others use the shared one.
  ws = setModelScope(ws, "/m/a.tcl", true);
  ws = storeArrangement(ws, "/m/a.tcl", setPreset(arrangementFor(ws, "/m/a.tcl").arrangement, "building"));
  expect(arrangementFor(ws, "/m/a.tcl")).toMatchObject({
    scope: "model",
    arrangement: { preset: "building" },
  });
  expect(arrangementFor(ws, "/m/b.tcl")).toMatchObject({
    scope: "shared",
    arrangement: { preset: "component" },
  });

  ws = applyNamed(ws, "Review", "/m/a.tcl");
  expect(arrangementFor(ws, "/m/a.tcl").arrangement).toMatchObject({
    preset: "bridge",
    choices: { bridge: { console: false } },
  });
  expect(ws.current.preset).toBe("component");
  expect(ws.active).toBe("Review");

  ws = resetArrangement(ws, "/m/a.tcl");
  expect(arrangementFor(ws, "/m/a.tcl").arrangement).toEqual(emptyArrangement("bridge"));
  ws = setModelScope(ws, "/m/a.tcl", false);
  expect(arrangementFor(ws, "/m/a.tcl").scope).toBe("shared");
  expect(Object.keys(ws.saved)).toEqual(["Review"]);
});

test("persisted workspaces survive malformed storage", () => {
  const ws = readWorkspace({
    workspace: {
      current: {
        preset: "spaceship",
        choices: { bridge: { console: "yes", plots: true } },
        pinned: [1, "modes"],
      },
      saved: { A: { preset: "general", slots: { plots: "top", modes: "left" }, geometry: null } },
      models: { "/x.tcl": "nope" },
      active: "missing",
    },
  });
  expect(ws.current).toEqual({
    preset: "automatic",
    choices: { bridge: { plots: true } },
    pinned: ["modes"],
    slots: {},
    order: {},
  });
  expect(ws.saved.A).toMatchObject({ name: "A", preset: "general", slots: { modes: "left" } });
  expect(ws.models["/x.tcl"]).toEqual(emptyArrangement());
  expect(ws.active).toBeNull();
  expect(readWorkspace(null)).toEqual(emptyWorkspace());
});

// ---- In the window.
const mock = "/?api=mock&renderer=canvas2d";
test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});
const bottomTabs = (page: Page) =>
  page.getByRole("tablist").filter({ has: page.getByRole("tab", { name: "Console" }) });
async function openModel(page: Page) {
  await page.goto(mock);
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".shell-crumb-name")).toHaveText("frame3d_pushover.tcl");
}
async function openManager(page: Page) {
  await page.getByRole("button", { name: "Workspace" }).click();
  await page.getByRole("menuitem", { name: /Manage panels/ }).click();
  return page.getByRole("dialog", { name: "Panels and workspaces" });
}

test("the panel manager hides, moves and pins panels and the choice persists", async ({ page }) => {
  await openModel(page);
  const console = page.getByRole("tab", { name: "Console" });
  await expect(console).toBeVisible();
  const dialog = await openManager(page);
  await dialog.getByRole("checkbox", { name: "Console" }).press("Space");
  await expect(page.getByRole("tab", { name: "Console" })).toHaveCount(0);
  const search = dialog.getByRole("searchbox", { name: "Search panels" });
  await search.fill("inspec");
  await expect(dialog.getByRole("checkbox", { name: "Console" })).toBeHidden();
  await dialog.getByRole("button", { name: "Pin Inspector" }).click();
  await expect(dialog.getByRole("button", { name: "Unpin Inspector" })).toBeVisible();
  await dialog.getByRole("button", { name: "Done" }).click();

  // Tab context menu: move Plots to the right dock.
  await page.getByRole("tab", { name: "Plots" }).click({ button: "right" });
  await page.getByRole("menuitem", { name: "Move to" }).hover();
  await page.getByRole("menuitem", { name: "Right dock" }).click();
  await expect(page.locator(".shell-dock-right").getByRole("tab", { name: "Plots" })).toBeVisible();

  await openModel(page);
  await expect(page.locator(".shell-crumb-name")).toHaveText("frame3d_pushover.tcl");
  await expect(page.getByRole("tab", { name: "Console" })).toHaveCount(0);
  await expect(page.locator(".shell-dock-right").getByRole("tab", { name: "Plots" })).toBeVisible();

  // The palette reveals a hidden panel, and Reset panels restores the arrangement.
  await page.keyboard.press("Control+k");
  await page.keyboard.insertText("Show Console");
  await page.keyboard.press("Enter");
  await expect(bottomTabs(page).getByRole("tab", { name: "Console" })).toBeVisible();
  await page.keyboard.press("Control+k");
  await page.keyboard.insertText("Reset panels");
  await page.keyboard.press("Enter");
  await expect(page.locator(".shell-dock-bottom").getByRole("tab", { name: "Plots" })).toBeVisible();
});

test("presets and named workspaces switch the shown panels", async ({ page }) => {
  await openModel(page);
  const dialog = await openManager(page);
  await dialog.getByRole("checkbox", { name: "Console" }).press("Space");
  await dialog.getByRole("textbox", { name: "Workspace name" }).fill("Quiet");
  await dialog.getByRole("button", { name: "Save current" }).click();
  await expect(dialog.locator(".shell-panels-saved")).toContainText("Quiet");
  await dialog.getByRole("button", { name: "Done" }).click();
  await expect(page.locator(".shell-workspace-label")).toHaveText("Quiet");

  // A different preset has its own choices: Console comes back.
  await page.getByRole("button", { name: "Workspace" }).click();
  await page.getByRole("menuitemcheckbox", { name: /^General/ }).click();
  await expect(page.getByRole("tab", { name: "Console" })).toBeVisible();
  await expect(page.locator(".shell-workspace-label")).toHaveText("General");

  await page.keyboard.press("Control+k");
  await page.keyboard.insertText("Workspace: Quiet");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("tab", { name: "Console" })).toHaveCount(0);
  await expect(page.locator(".shell-workspace-label")).toHaveText("Quiet");
});

test("a model can keep its own arrangement", async ({ page }) => {
  await openModel(page);
  const dialog = await openManager(page);
  await dialog
    .getByRole("checkbox", { name: /Keep this arrangement for frame3d_pushover.tcl/ })
    .press("Space");
  await dialog.getByRole("checkbox", { name: "Console" }).press("Space");
  await dialog.getByRole("button", { name: "Done" }).click();
  await expect(page.locator(".shell-workspace-label")).toContainText("model");
  await expect(page.getByRole("tab", { name: "Console" })).toHaveCount(0);

  // Another script uses the shared arrangement.
  await page.keyboard.press("Control+o");
  await page.keyboard.insertText("portal.py");
  await page.keyboard.press("Enter");
  await expect(page.locator(".shell-crumb-name")).toHaveText("portal.py");
  await expect(page.getByRole("tab", { name: "Console" })).toBeVisible();
  await expect(page.locator(".shell-workspace-label")).not.toContainText("model");
});

test("a tool command restores a hidden panel in its chosen dock", async ({ page }) => {
  await page.goto(mock + "&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  await page.evaluate(() => {
    const app = window.__gui!.app;
    app.runCommand("layout.move.tables.right");
    app.runCommand("layout.toggle-panel.tables");
    app.runCommand("tables.nodes");
  });
  await expect(page.locator(".shell-dock-right .panel-tables")).toBeVisible();
});

test("desktop models start in Inspector and leave an explicit Modes choice alone until the next open", async ({
  page,
}) => {
  await page.goto(mock + "&bench=1");
  await page.getByRole("button", { name: /frame3d_pushover.tcl/ }).click();
  const inspector = page.locator(".shell-dock-right .panel-inspector");
  const modes = page.locator(".shell-dock-right .panel-modes");
  await expect(inspector).toBeVisible();
  await page.evaluate(() => window.__gui!.app.runCommand("focus.modes"));
  await expect(modes).toBeVisible();
  await page.evaluate(() => window.__gui!.app.setSelection({ kind: "node", tag: 1 }));
  await expect(modes).toBeVisible();
  await page.evaluate(() => window.__gui!.app.openScript("examples/frames/portal2d_dynamic.tcl"));
  await expect(inspector).toBeVisible();
  await expect(modes).toBeHidden();
});

test("a previous Modes tab does not take over Inspector on reload", async ({ page }) => {
  await page.goto(mock + "&bench=1");
  await page.locator(".shell-recent").first().click();
  await page.evaluate(() => window.__gui!.app.runCommand("focus.modes"));
  await expect(page.locator(".panel-modes")).toBeVisible();
  await page.reload();
  await page.locator(".shell-recent").first().click();
  await expect.poll(() => page.evaluate(() => window.__gui!.app.getState().model.status)).toBe("ready");
  await expect(page.locator(".panel-inspector")).toBeVisible();
  await page.goto(mock + "&tab=modes");
  await page.locator(".shell-recent").first().click();
  await expect(page.locator(".panel-modes")).toBeVisible();
});

test("a named workspace can explicitly keep Modes as its opening tab", async ({ page }) => {
  await page.goto(mock + "&bench=1");
  await page.locator(".shell-recent").first().click();
  await page.evaluate(() => window.__gui!.app.runCommand("focus.modes"));
  const dialog = await openManager(page);
  await dialog.getByRole("textbox", { name: "Workspace name" }).fill("Modal review");
  await dialog.getByRole("button", { name: "Save current" }).click();
  await dialog.getByRole("button", { name: "Done" }).click();
  await page.evaluate(() => window.__gui!.app.openScript("examples/frames/portal2d_dynamic.tcl"));
  await expect(page.locator(".shell-workspace-label")).toHaveText("Modal review");
  await expect(page.locator(".panel-modes")).toBeVisible();
});

test("opening a model respects a manually hidden Inspector", async ({ page }) => {
  await page.goto(mock + "&bench=1");
  await page.locator(".shell-recent").first().click();
  await page.evaluate(async () => {
    const app = window.__gui!.app;
    app.runCommand("focus.modes");
    app.runCommand("layout.toggle-panel.inspector");
    await app.openScript("examples/frames/portal2d_dynamic.tcl");
  });
  await expect(page.locator(".panel-modes")).toBeVisible();
  await expect(page.getByRole("tab", { name: "Inspector" })).toHaveCount(0);
});
