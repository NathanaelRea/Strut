import type { Feature } from "../registry.js";
// Debug: a live, read-only view of the app state, the frame cache and the command registry.
import * as ui from "../../ui/index.js";

const summarise = (_, value) => {
  if ((ArrayBuffer.isView(value) && "length" in value) || (Array.isArray(value) && value.length > 8))
    return `[${value.constructor.name}(${value.length})]`;
  if (value instanceof Map || value instanceof Set) return `[${value.constructor.name}(${value.size})]`;
  if (typeof value === "function") return "[function]";
  if (typeof value === "string" && value.length > 200) return value.slice(0, 200) + "…";
  return value;
};

function mount(root, app) {
  let paused = false,
    pending = 0;
  const pre = ui.h("pre", { class: "debug-state" });
  const meta = ui.h("span", { class: "debug-meta" });
  const pause = ui.createToggleButton({
    icon: "pause",
    title: "Pause updates",
    size: "sm",
    onChange: (on) => {
      paused = on;
      if (!on) paint();
    },
  });
  const copy = ui.createIconButton({
    icon: "copy",
    label: "Copy state as JSON",
    size: "sm",
    onClick: () => ui.copyText(pre.textContent),
  });
  const head = ui.createPanelHeader({ title: "App state", icon: "bug", actions: [meta, pause, copy] });
  root.classList.add("debug");
  root.append(head.el, pre);
  function paint() {
    pending = 0;
    if (paused) return;
    const s = app.getState(),
      cache = app.frameCache.stats(),
      head = app.getPlayhead();
    meta.textContent = `${s.commands.size} commands · cache ${ui.formatBytes(cache.bytes)}, ${cache.frames} of ${cache.total} frames · playhead ${app.frameAddress(head.frame)?.frame ?? "–"}${head.buffering ? " (buffering)" : ""}`;
    meta.title = meta.textContent;
    pre.textContent = JSON.stringify({ ...s, commands: [...s.commands.keys()] }, summarise, 1);
  }
  const stop = app.select(
    (s) => s,
    () => {
      if (!pending) pending = requestAnimationFrame(paint);
    },
  );
  return () => {
    stop();
    cancelAnimationFrame(pending);
  };
}

export default { id: "debug", panels: [{ title: "Debug", slot: "debug", mount }] } satisfies Feature;
