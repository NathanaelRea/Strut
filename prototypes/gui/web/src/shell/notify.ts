import type { App } from "../panels.js";
import { dirty, confirmOpenEdits } from "./edits.js";
import * as ui from "../ui/index.js";
import { isLive } from "../state/app.js";
import { watch, clock, firstLine } from "./util.js";

// Run notifications, the document title, and the unsaved-edits guard.
/** buildNotify(app, { panelVisible, focusPanel }) -> { destroy } */
export function buildNotify(app: App, shell) {
  const cleanups = [];

  // A toast when a run ends while the console is out of sight or the page is in the background.
  let notice;
  let previous = app.getState().run;
  cleanups.push(
    app.select(
      (s) => s.run.status,
      (status, s) => {
        notice?.destroy();
        notice = null;
        const before = previous;
        previous = s.run;
        const ended =
          (before.status === "running" || before.status === "starting") &&
          before.id === s.run.id &&
          ["completed", "failed", "cancelled"].includes(status);
        if (!ended || (!document.hidden && shell.panelVisible("console"))) return;
        const away =
          document.hidden ||
          (!shell.panelVisible("console") &&
            !document.querySelector<HTMLElement>(".shell-status")?.offsetHeight);
        if (
          status === "failed" ||
          s.run.outcome === "completed-with-failures" ||
          s.run.calls.some((c) => c.rc != null && c.rc !== 0) ||
          (away && status !== "cancelled")
        )
          toast(status, s.run.id);
      },
    ),
  );
  function toast(status, id) {
    const s = app.getState();
    if (s.run.id !== id) return;
    const r = s.run,
      name = r.script?.name ?? s.script?.name ?? "The script";
    const show = { label: "Show console", onClick: () => shell.focusPanel("console") };
    if (status === "completed") {
      const failed = r.calls.filter((c) => c.rc != null && c.rc !== 0).length;
      notice = ui.showToast({
        timeout: 3000,
        tone: failed ? "warning" : "completed",
        title: `${name} completed`,
        message: `${ui.formatInt(r.count)} frames in ${clock(r.wallMs ?? r.elapsed)}${failed ? ` · ${failed} analyze call${failed === 1 ? "" : "s"} returned nonzero` : ""}`,
        action: show,
      });
    } else if (status === "failed") {
      notice = ui.showToast({
        timeout: 3000,
        tone: "failed",
        title: `${name} failed`,
        message: firstLine(r.error) || (r.exitCode != null ? `Exit code ${r.exitCode}` : "See the console"),
        action: show,
      });
    } else {
      ui.showToast({
        timeout: 3000,
        tone: "cancelled",
        title: `${name} cancelled`,
        message: `Partial results: ${ui.formatInt(r.count)} frames kept`,
        action: show,
      });
    }
  }

  // Document title: script, unsaved mark, run state.
  cleanups.push(
    watch(
      app,
      (s) => [
        s.script,
        dirty(s.edit),
        s.run.status,
        s.run.progress,
        s.run.script,
        s.run.outcome,
        s.model.status,
      ],
      (s) => {
        if (!s.script) {
          document.title = "Strut";
          return;
        }
        let state = "";
        const p = s.run.progress;
        if (isLive(s)) state = p?.steps ? `running ${Math.floor((100 * p.stepsDone) / p.steps)}%` : "running";
        else if (s.run.status === "failed") state = "failed";
        else if (s.run.status === "cancelled") state = "cancelled";
        else if (s.run.status === "completed")
          state = s.run.outcome === "completed-with-failures" ? "Completed with failed calls" : "completed";
        else if (s.model.status === "loading") state = "opening";
        else if (s.model.status === "error") state = "did not build";
        const identity =
          s.run.script && s.run.script.path !== s.script.path
            ? `${s.run.script.name} · Open: ${s.script.name}`
            : s.script.name;
        document.title = `${identity}${dirty(s.edit) ? " •" : ""}${state ? ` · ${state}` : ""} · Strut`;
      },
    ),
  );
  cleanups.push(() => {
    document.title = "Strut";
  });

  // Warn before leaving with unsaved edits.
  const beforeUnload = (e) => {
    if (!dirty(app.getState().edit)) return;
    e.preventDefault();
    e.returnValue = "";
  };
  addEventListener("beforeunload", beforeUnload);
  cleanups.push(() => removeEventListener("beforeunload", beforeUnload));

  // Warn before opening another script with unsaved edits. The state asks this guard before every open.
  let asking = null;
  app.setOpenGuard((path) => {
    const s = app.getState();
    if (!dirty(s.edit) || !s.script) return true;
    if (asking) return asking.then(() => false);
    asking = confirmOpenEdits(app, path).finally(() => {
      asking = null;
    });
    return asking;
  });
  cleanups.push(() => app.setOpenGuard(null));

  return {
    destroy() {
      cleanups.forEach((fn) => fn());
    },
  };
}
