import type { createRenderer } from "./viewport/renderer.js";
// Composition root. Select concrete adapters and features here.
import { createSettings } from "./api/settings.js";
import { createHttpApi } from "./api/http.js";
import { createMockApi } from "./api/mock.js";
import { createApp } from "./state/app.js";
import { mountShell } from "./shell/index.js";
import { recommendPanels, suggestPreset } from "./state/adaptive.js";
import { composeFeatures } from "./features/registry.js";
import scripts from "./features/scripts/index.js";
import browser from "./features/browser/index.js";
import viewport from "./features/viewport/index.js";
import transport from "./features/transport/index.js";
import inspector from "./features/inspector/index.js";
import consoleFeature from "./features/console/index.js";
import editor from "./features/editor/index.js";
import plots from "./features/plots/index.js";
import tables from "./features/tables/index.js";
import modes from "./features/modes/index.js";
import member from "./features/member/index.js";
import response from "./features/response/index.js";
import storeys from "./features/storeys/index.js";
import debug from "./features/debug/index.js";

const params = new URLSearchParams(location.search);
const mock = params.get("api") === "mock" || (import.meta.env.DEV && !params.has("api"));
const api = mock ? createMockApi() : createHttpApi();
const app = createApp(api, {
  scheduler: { request: requestAnimationFrame.bind(window), cancel: cancelAnimationFrame.bind(window) },
  storage: await createSettings(mock),
});
const solo = params.get("solo");
const features = [
  scripts,
  browser,
  viewport,
  transport,
  inspector,
  consoleFeature,
  editor,
  plots,
  tables,
  member,
  response,
  storeys,
  modes,
  debug,
].filter((f) => (solo ? f.id === solo : f !== debug || params.get("debug") === "1"));
const registry = composeFeatures(features);
const root = document.getElementById("app");
if (!root) throw new Error("Missing #app mount point");
declare global {
  interface Window {
    __gui?: typeof bench;
  }
}
type ViewportRenderer = ReturnType<typeof createRenderer>["renderer"];
const bench: { app: typeof app; store: typeof app; renderer: ViewportRenderer | null } = {
  app,
  store: app,
  renderer: null,
};
if (params.get("bench") === "1") {
  window.__gui = bench;
  root.addEventListener("strut-renderer", (e) => {
    bench.renderer = (e as CustomEvent<ViewportRenderer>).detail;
  });
}
registry.registerCommands(app);
mountShell(root, app, registry.panels, {
  solo: !!solo,
  theme: params.get("theme"),
  mock,
  adapt: { recommendPanels, suggestPreset },
  api,
});
const ready = app.init();
// Only a script explicitly passed to the local launcher can trigger inspection on load.
if (!mock)
  void ready.then(() => {
    const { meta, script } = app.getState();
    if (meta?.entry && !script) return app.openScript(meta.entry);
  });
// ?tab= reveals a panel wherever the workspace keeps it, showing it if it is hidden.
function showRequestedTab() {
  const aliases = { script: "editor", outputs: "plots", selection: "inspector", model: "browser" };
  const requested = params.get("tab"),
    id = aliases[requested] ?? requested;
  const panel = registry.panels.find((p) => p.id === id || p.feature === id);
  if (panel && app.getState().commands.has("focus." + panel.id)) void app.runCommand("focus." + panel.id);
}
if (params.has("tab") && !solo) showRequestedTab();
if (mock && params.has("demo"))
  void ready.then(async () => {
    const text = params.get("demo");
    const rows = app.getState().scripts.data ?? [];
    const script = text === "1" ? rows[0] : rows.find((s) => s.path.includes(text));
    if (!script) return;
    await app.openScript(script.path);
    void app.run({});
    const g = app.currentModel().geometry;
    if (g?.nodeIds.length) app.setSelection({ kind: "node", tag: g.nodeIds.at(-1) });
    if (params.has("tab") && !solo) showRequestedTab();
  });
