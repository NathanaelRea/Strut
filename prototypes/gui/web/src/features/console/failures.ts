// Failed opens: recent model opens that failed, kept in this browser only. Retry, copy or clear.
import * as ui from "../../ui/index.js";
import type { OpenFailure } from "../../state/app.js";
import { scriptName } from "./util.js";

const when = (ms: number) => (ms ? new Date(ms).toLocaleString() : "unknown time");
const where = (f: OpenFailure) => (f.file ? `${f.file}${f.line != null ? `:${f.line}` : ""}` : null);

/** Plain-text report of the recorded failures for pasting into an issue or message. */
export function failureReport(list: OpenFailure[]) {
  return [
    "# Strut failed model opens (recorded in this browser)",
    ...list.flatMap((f) => [
      "",
      `path: ${f.path}`,
      `message: ${f.message}`,
      ...(where(f) ? [`location: ${where(f)}`] : []),
      `first: ${new Date(f.firstAt).toISOString()}`,
      `last: ${new Date(f.lastAt).toISOString()}`,
      `attempts: ${f.repeats}`,
      `status: ${f.resolvedAt ? `opened ${new Date(f.resolvedAt).toISOString()}` : "still failing"}`,
    ]),
    "",
  ].join("\n");
}

/** createFailures(app) -> { el, paint(snapshot) } */
export function createFailures(app) {
  const list = ui.h("ul", { class: "con-fail-list", "aria-label": "Failed opens" });
  const empty = ui.createEmptyState({
    compact: true,
    icon: "check",
    title: "No failed opens",
    help: "Scripts that fail to open are listed here, in this browser only, so you can retry them later.",
  });
  const el = ui.h("div", { class: "con-fail" }, list, empty.el);
  let shown: OpenFailure[] | null = null;
  const button = (label: string, icon: string, onClick: () => void) =>
    ui.createButton({ label, icon, size: "sm", onClick }).el;

  function row(f: OpenFailure) {
    const loc = where(f);
    const status = f.resolvedAt
      ? ui.createTag({ status: "completed", text: "Opened" }).el
      : ui.createTag({ status: "failed", text: "Failing" }).el;
    return ui.h(
      "li",
      { class: "con-fail-row" + (f.resolvedAt ? " is-resolved" : "") },
      ui.h(
        "div",
        { class: "con-fail-main" },
        ui.h(
          "div",
          { class: "con-fail-title" },
          status,
          ui.h("span", { class: "con-fail-name", title: f.path }, scriptName(f.path)),
          ui.h("span", { class: "con-fail-path" }, f.path),
        ),
        ui.h("div", { class: "con-fail-message" }, f.message),
        ui.h(
          "div",
          { class: "con-fail-meta" },
          [
            loc,
            `${when(f.lastAt)}`,
            f.repeats > 1 ? `${ui.formatInt(f.repeats)} attempts` : null,
            f.resolvedAt ? `opened ${when(f.resolvedAt)}` : null,
          ]
            .filter(Boolean)
            .join(" · "),
        ),
      ),
      ui.h(
        "div",
        { class: "con-fail-actions" },
        button("Retry", "rerun", () => void app.retryOpenFailure(f.path)),
        button("Copy", "copy", () => {
          ui.copyText(failureReport([f]));
          ui.showToast({ tone: "info", title: "Copied the failure report", timeout: 2500 });
        }),
        ui.createIconButton({
          icon: "x",
          label: `Forget ${scriptName(f.path)}`,
          size: "sm",
          onClick: () => app.clearOpenFailures(f.path),
        }).el,
      ),
    );
  }

  function paint(s) {
    if (s.openFailures === shown) return;
    shown = s.openFailures;
    list.replaceChildren(...shown.map(row));
    list.hidden = !shown.length;
    empty.el.hidden = !!shown.length;
  }
  return { el, paint };
}
