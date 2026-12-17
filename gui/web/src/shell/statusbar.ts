import type { App } from "../panels.js";
import * as ui from "../ui/index.js";
import { isLive } from "../state/app.js";
import { watch, clock, eta, firstLine, unitSummary } from "./util.js";
import { BUFFER_SHOW_MS } from "../tuning.js";

// Status bar: engine, run progress, selection, cursor coordinates, frame cache and buffering, units,
// renderer, mock marker.
/** buildStatusBar(app, { mock, openUnits }) -> { el, setRenderer(renderer), destroy } */
export function buildStatusBar(app: App, { mock, openUnits }) {
  const cleanups = [];
  const bar = ui.createStatusBar({
    left: [
      { id: "engine", icon: "terminal", text: "Connecting…" },
      { id: "run", text: "", minWidth: 0 },
      { id: "sel", icon: "pointer", text: "", hidden: true },
    ],
    right: [
      { id: "pointer", icon: "target", text: "", hidden: true, title: "Model coordinates under the cursor" },
      {
        id: "buffer",
        tone: "running",
        text: "Buffering",
        hidden: true,
        title: "The playhead is waiting for frame data",
      },
      { id: "cache", icon: "history", text: "", hidden: true },
      {
        id: "max",
        icon: "restore",
        text: "Docks hidden",
        hidden: true,
        title: "Restore the docks",
        onClick: () => app.setLayout({ maximized: false }),
      },
      {
        id: "units",
        text: "Units: not set",
        onClick: openUnits,
        title: "Unit labels; values are never converted",
      },
      { id: "renderer", icon: "cube", text: "", hidden: true },
      {
        id: "mock",
        icon: "warning",
        tone: "warning",
        text: "Mock API",
        hidden: !mock,
        title: "Data comes from api/mock.js; no engine runs. Drop ?api=mock to use the backend.",
      },
    ],
  });
  bar.el.classList.add("shell-status");

  cleanups.push(
    watch(
      app,
      (s) => [s.meta, s.metaError, s.script?.path, s.layout.threads],
      (s) => {
        const e = s.meta?.engine;
        if (e) {
          const name = e.version.startsWith(e.name) ? e.version : `${e.name} ${e.version}`;
          const t = s.meta.threads;
          const py = s.meta.engines?.[".py"];
          const python = py
            ? py.available
              ? "Python · " + (py.version ?? py.name)
              : "No Python with Strut"
            : "";
          const interpreter = s.meta.pythonInterpreter ?? py?.binary;
          bar.set("engine", {
            text: py && s.script?.path.endsWith(".py") ? python : name,
            tone: undefined,
            icon: "terminal",
            title: [
              `Engine: ${name}`,
              python,
              interpreter && "Interpreter: " + interpreter,
              t &&
                (t.auto
                  ? s.layout.threads != null
                    ? `Threads: ${s.layout.threads} of ${t.max}`
                    : `Threads: auto (up to ${t.max})`
                  : t.max + " threads"),
              e.binary && `Binary: ${e.binary}`,
              s.meta.roots?.length && `Catalog roots: ${s.meta.roots.join(", ")}`,
            ]
              .filter(Boolean)
              .join("\n"),
          });
        } else if (s.metaError) {
          bar.set("engine", {
            text: "No backend",
            tone: "failed",
            icon: "error",
            title: `${s.metaError}\nStart it with: strut gui`,
          });
        }
      },
    ),
  );

  cleanups.push(
    watch(
      app,
      (s) => [s.run, s.script, s.model.status, s.model.error, s.model.geometry],
      (s) => {
        const r = s.run;
        let text = "",
          tone,
          title = "";
        if (isLive(s)) {
          tone = "running";
          const p = r.progress;
          if (r.status === "starting") text = "Starting run…";
          else if (p) {
            const steps =
              p.steps != null
                ? `step ${ui.formatInt(p.stepsDone)} / ${ui.formatInt(p.steps)}`
                : `step ${ui.formatInt(p.stepsDone)}`;
            text = [
              `analyze #${p.call}`,
              steps,
              p.rate > 0 && `${ui.formatNumber(p.rate, { digits: 3 })} steps/s`,
              r.etaSeconds != null && `${eta(r.etaSeconds)} left`,
            ]
              .filter(Boolean)
              .join(" · ");
            title = p.command;
          } else
            text = r.calls.length
              ? `Running · ${r.calls.length} analyze calls done`
              : "Running · building the model";
          text = "Running · " + text.replace(/^Running · /, "");
          const failed = r.calls.filter((c) => c.rc != null && c.rc !== 0).length;
          if (failed) {
            text += ` · ${failed} failed`;
          }
        } else if (r.status === "completed") {
          const failed = r.calls.filter((c) => c.rc != null && c.rc !== 0);
          tone = failed.length ? "warning" : "completed";
          text = `Completed · ${r.calls.length} analyze call${r.calls.length === 1 ? "" : "s"} · ${ui.formatInt(Math.max(0, r.count))} frames · ${clock(r.wallMs ?? r.elapsed)}`;
          if (failed.length)
            text = `Completed with failed calls · analyze #${failed.map((c) => c.call).join(", #")}`;
        } else if (r.status === "failed") {
          tone = "failed";
          text =
            "Failed" +
            (r.error ? " · " + firstLine(r.error) : r.exitCode != null ? ` · exit ${r.exitCode}` : "");
          title = r.error ?? "";
        } else if (r.status === "cancelled") {
          tone = "cancelled";
          text = `Cancelled · partial, ${ui.formatInt(Math.max(0, r.count))} frames`;
        } else if (!s.script) text = "No script open";
        else if (s.model.status === "loading") {
          tone = "running";
          text = "Building the model…";
        } else if (s.model.status === "error") {
          tone = "failed";
          text = "The model did not build";
          title = s.model.error ?? "";
        } else if (s.model.geometry) {
          const g = s.model.geometry;
          text = `Ready · ${ui.formatInt(g.nodeIds.length)} nodes · ${ui.formatInt(g.elements.length)} elements · not run`;
        } else text = "Not run";
        bar.set("run", {
          text,
          tone,
          title,
          onClick:
            r.outcome === "completed-with-failures" ? () => app.runCommand("console.calls") : undefined,
          icon:
            tone && tone !== "running"
              ? { completed: "success", failed: "error", cancelled: "cancelled", warning: "warning" }[tone]
              : undefined,
        });
      },
    ),
  );

  cleanups.push(
    watch(
      app,
      (s) => [s.selection.nodes, s.selection.elements],
      (s) => {
        const n = s.selection.nodes.size,
          e = s.selection.elements.size;
        const parts = [
          n && `${ui.formatInt(n)} node${n === 1 ? "" : "s"}`,
          e && `${ui.formatInt(e)} element${e === 1 ? "" : "s"}`,
        ].filter(Boolean);
        bar.set("sel", {
          hidden: !parts.length,
          text: parts.join(", ") + " selected",
          title: "Esc clears the selection",
        });
      },
    ),
  );

  cleanups.push(
    app.select(
      (s) => !!s.layout.maximized,
      (max) => bar.set("max", { hidden: !max }),
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.view.units],
      (s) => {
        const u = unitSummary(s.view.units);
        bar.set("units", { text: u ? `Units: ${u}` : "Units: not set" });
      },
    ),
  );

  // Model coordinates under the cursor, reported by the viewport. Formatted with the digits setting.
  let digits = app.getState().view.digits,
    lengthUnit = "",
    ndm = 3;
  cleanups.push(
    watch(
      app,
      (s) => [s.view.digits, s.view.units.length, (s.run.geometry ?? s.model.geometry)?.ndm],
      (s) => {
        digits = s.view.digits;
        lengthUnit = s.view.units.length?.trim() ?? "";
        ndm = (s.run.geometry ?? s.model.geometry)?.ndm ?? 3;
      },
    ),
  );
  let lastPointer = "";
  cleanups.push(
    app.subscribePointer((p) => {
      const text = p
        ? ["x", "y", "z"]
            .slice(0, Math.max(2, ndm))
            .map((k) => `${k} ${ui.formatNumber(p[k] ?? 0, { digits })}`)
            .join("  ") + (lengthUnit ? ` ${lengthUnit}` : "")
        : "";
      if (text === lastPointer) return;
      lastPointer = text;
      bar.set("pointer", { hidden: !text, text });
    }),
  );

  // Frame cache: repainted when the cache signals a change, at most once a frame.
  let lastCache = "";
  const poll = () => {
    const s = app.getState();
    const st = app.frameCache.stats();
    const has = s.run.id && s.run.count > 0 && st.capacity > 0 && st.bytes >= st.capacity * 0.9;
    const text = has ? `Cache ${Math.round((100 * st.bytes) / st.capacity)}%` : "";
    const key = text + st.pending;
    if (key === lastCache) return;
    lastCache = key;
    bar.set("cache", {
      hidden: !has,
      text,
      title: `Frame cache: ${ui.formatInt(st.frames)} frames held, ${ui.formatInt(st.pending)} being fetched.\nRun has ${ui.formatInt(st.total)} frames in this domain.`,
    });
  };
  let queued = false;
  cleanups.push(
    app.subscribeFrameCache(() => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        poll();
      });
    }),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.run.id, s.run.count],
      () => poll(),
    ),
  );
  let bufferTimer = 0,
    buffering = false;
  cleanups.push(() => clearTimeout(bufferTimer));
  cleanups.push(
    app.subscribePlayhead((head) => {
      if (!head.buffering) {
        clearTimeout(bufferTimer);
        bufferTimer = 0;
        if (buffering) bar.set("buffer", { hidden: true });
        buffering = false;
      } else if (!bufferTimer) {
        // Normal frame transfers last only milliseconds. Announce sustained stalls.
        bufferTimer = window.setTimeout(() => {
          buffering = true;
          bar.set("buffer", { hidden: false, text: "Buffering" });
        }, BUFFER_SHOW_MS);
      }
    }),
  );

  return {
    el: bar.el,
    setRenderer(renderer) {
      const kind = renderer?.kind;
      bar.set("renderer", {
        hidden: !kind,
        text: kind === "webgl2" ? "WebGL2" : kind === "canvas2d" ? "Canvas 2D" : (kind ?? ""),
        title:
          kind === "canvas2d"
            ? "Fallback renderer; add ?renderer=webgl2 or check WebGL2 support"
            : "Viewport renderer",
      });
    },
    destroy() {
      cleanups.forEach((fn) => fn());
      bar.destroy();
    },
  };
}
