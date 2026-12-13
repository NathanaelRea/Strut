// Model health panel: a preflight summary at the top of the Model browser. Findings are grouped
// by category with a filter strip; each one that names nodes or elements selects and frames
// them on click. Tributary mass by level and an equilibrium check (after a run) sit below.
import type { Geometry } from "../../contract.js";
import * as ui from "../../ui/index.js";
import {
  modelHealth,
  CATEGORY_LABELS,
  type HealthReport,
  type HealthItem,
  type HealthCategory,
} from "./health.js";

const ICON = { error: "error", warn: "warning", info: "info", ok: "success" };
const WORD = { error: "Error", warn: "Warning", info: "Note", ok: "Passed" };

type Locate = (item: { nodes?: number[]; elements?: number[] }) => void;

/** Cached health report per input identity. Computing it is linear in the model. */
const reports = new WeakMap<Geometry, { key: unknown[]; report: HealthReport }>();
export function healthInputs(app, s, g: Geometry, engineChecks) {
  const levels = app.levels?.() ?? [];
  return {
    key: [
      engineChecks,
      s.model.properties?.data,
      levels,
      s.run.reactions?.data,
      s.view.units?.length,
      s.run.geometry === g ? s.run.summary?.ndf : s.model.summary?.ndf,
      s.organization?.metadata?.data?.verticalAxis,
    ],
    input: () => ({
      ndf: (s.run.geometry === g ? s.run.summary : s.model.summary)?.ndf ?? null,
      verticalAxis: s.organization?.metadata?.data?.verticalAxis ?? null,
      levels: levels.map((level) => ({
        id: level.id,
        name: level.name,
        z: level.z,
        nodes: Array.from(app.groupMembership(level).nodes as Iterable<number>),
      })),
      properties: s.model.properties?.status === "ready" ? s.model.properties.data : null,
      engineChecks,
      reactions: s.run.geometry === g && s.run.reactions?.status === "ready" ? s.run.reactions.data : null,
      lengthUnit: s.view.units?.length ?? null,
    }),
  };
}
/** The cached report, or null when the inputs changed since it was computed. */
export function cachedHealth(g: Geometry, key: unknown[]) {
  const hit = reports.get(g);
  return hit && hit.key.length === key.length && hit.key.every((v, i) => Object.is(v, key[i]))
    ? hit.report
    : null;
}
/** The latest report for a geometry, whatever its inputs; for the tab badge. */
export const latestHealth = (g: Geometry) => reports.get(g)?.report ?? null;
export function computeHealth(g: Geometry, key: unknown[], input) {
  const report = modelHealth(g, input);
  reports.set(g, { key, report });
  return report;
}

export function createHealthPanel(app, { locate }: { locate: Locate }) {
  let filter: HealthCategory | null = null,
    showPassed = false,
    report: HealthReport | null = null,
    sig = "";
  const summary = ui.h("summary", { class: "browser-health-summary" });
  const strip = ui.h("div", {
    class: "browser-health-strip",
    role: "toolbar",
    "aria-label": "Health categories",
  });
  const listEl = ui.h("div", { class: "browser-health-list", role: "list" });
  const extras = ui.h("div", { class: "browser-health-extras" });
  const body = ui.h("div", { class: "browser-health" }, strip, listEl, extras);

  const count = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
  function headline(r: HealthReport | null, pending: boolean) {
    const dot = ui.h("span", {
      class: ui.cx(
        "ui-dot",
        r
          ? `ui-dot--${r.counts.error ? "failed" : r.counts.warn ? "warning" : "completed"}`
          : "ui-dot--pending",
      ),
    });
    const text = !r
      ? pending
        ? "checking…"
        : "not checked"
      : r.counts.error + r.counts.warn
        ? [r.counts.error && count(r.counts.error, "error"), r.counts.warn && count(r.counts.warn, "warning")]
            .filter(Boolean)
            .join(", ")
        : "ready to run";
    summary.replaceChildren(
      dot,
      ui.h("span", null, "Model health"),
      ui.h("span", { class: "browser-health-head" }, text),
    );
  }

  function itemRow(item: HealthItem) {
    const n = (item.nodes?.length ?? 0) + (item.elements?.length ?? 0);
    const label = [
      item.nodes?.length ? count(item.nodes.length, "node") : null,
      item.elements?.length ? count(item.elements.length, "element") : null,
    ]
      .filter(Boolean)
      .join(", ");
    const row = ui.h(
      "div",
      {
        class: ui.cx("browser-check", "browser-health-item", n && "is-locatable"),
        role: "listitem",
        dataset: { level: item.level === "warn" ? "warn" : item.level, id: item.id },
        title: [item.title, item.detail, label].filter(Boolean).join("\n"),
        tabindex: n ? "0" : undefined,
      },
      ui.icon(ICON[item.level]),
      ui.h(
        "div",
        { class: "browser-health-text" },
        ui.h("span", { class: "browser-health-title" }, item.title),
        item.detail ? ui.h("small", null, item.detail) : null,
      ),
      n
        ? ui.createIconButton({
            icon: "target",
            size: "sm",
            label: `Select and frame ${label}`,
            onClick: (ev) => {
              ev?.stopPropagation?.();
              locate(item);
            },
          }).el
        : null,
    );
    if (n) {
      row.addEventListener("click", () => locate(item));
      row.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          locate(item);
        }
      });
    }
    return row;
  }

  function paintStrip(r: HealthReport) {
    strip.replaceChildren(
      ...r.categories.map((c) => {
        const btn = ui.h(
          "button",
          {
            type: "button",
            class: ui.cx("browser-health-cat", `is-${c.level}`, filter === c.id && "is-active"),
            "aria-pressed": String(filter === c.id),
            title: `${c.label}: ${WORD[c.level]}${c.count ? ` · ${c.count} to review` : ""}`,
          },
          ui.icon(ICON[c.level]),
          ui.h("span", null, c.label),
          c.count ? ui.h("b", null, String(c.count)) : null,
        );
        btn.addEventListener("click", () => {
          filter = filter === c.id ? null : c.id;
          sig = "";
          paint(report);
        });
        return btn;
      }),
    );
  }

  function paintExtras(r: HealthReport, s) {
    const parts: HTMLElement[] = [];
    if (r.tributary?.length && (!filter || filter === "mass")) {
      const max = Math.max(...r.tributary.map((t) => t.share), 1e-9);
      parts.push(
        ui.h(
          "section",
          { class: "browser-health-trib" },
          ui.h("h4", null, "Tributary mass by level"),
          ...[...r.tributary].reverse().map((t) => {
            const bar = ui.h("span", { class: "browser-health-bar" });
            bar.style.width = `${(100 * t.share) / max}%`;
            const row = ui.h(
              "div",
              {
                class: "browser-health-trow",
                title: `${t.name}: ${t.mass.map((m) => ui.formatNumber(m, { digits: 4 })).join(", ")}`,
              },
              ui.h("span", null, t.name),
              ui.h("span", { class: "browser-health-track" }, bar),
              ui.h("span", { class: "browser-health-num" }, `${(100 * t.share).toFixed(1)}%`),
            );
            return row;
          }),
          r.unassignedMass > 0.001
            ? ui.h("small", null, `${(100 * r.unassignedMass).toFixed(1)}% of the mass is on no level`)
            : null,
        ),
      );
    }
    if (!filter || filter === "equilibrium") {
      const reactions = s.run.reactions;
      const hasRun = s.run.count > s.run.firstFrame;
      if (!r.equilibrium && hasRun && reactions?.status !== "ready" && reactions?.status !== "error")
        parts.push(
          ui.h(
            "div",
            { class: "browser-health-eq" },
            ui.h("span", null, "Check the recorded forces at the final frame"),
            ui.createButton({
              label: reactions?.status === "loading" ? "Checking…" : "Check",
              size: "sm",
              disabled: reactions?.status === "loading" || !app.loadReactions,
              onClick: () => void app.loadReactions(),
            }).el,
          ),
        );
      else if (reactions?.status === "error" && hasRun)
        parts.push(ui.h("small", null, "Support reactions are not available for this run."));
    }
    extras.replaceChildren(...parts);
    extras.hidden = !parts.length;
  }

  let lastState = null;
  function paint(r: HealthReport | null, s = lastState, pending = false) {
    lastState = s;
    report = r;
    headline(r, pending);
    if (!r) {
      strip.replaceChildren();
      listEl.replaceChildren(
        ui.h("div", { class: "browser-check" }, ui.h("span", null, pending ? "Checking the model…" : "")),
      );
      extras.hidden = true;
      return;
    }
    const key = JSON.stringify([
      r.items.map((i) => [i.id, i.level, i.title, i.detail]),
      filter,
      showPassed,
      r.tributary?.length,
      s?.run.reactions?.status,
      s?.run.count > s?.run.firstFrame,
    ]);
    if (key === sig) return;
    sig = key;
    paintStrip(r);
    const shown = r.items.filter((i) => !filter || i.category === filter);
    const problems = shown.filter((i) => i.level !== "ok"),
      passed = shown.filter((i) => i.level === "ok");
    const rows: HTMLElement[] = [];
    let category = null;
    for (const item of problems) {
      if (!filter && item.category !== category) {
        category = item.category;
        rows.push(ui.h("div", { class: "browser-health-group" }, CATEGORY_LABELS[item.category]));
      }
      rows.push(itemRow(item));
    }
    if (!problems.length)
      rows.push(
        ui.h(
          "div",
          { class: "browser-check browser-health-item", dataset: { level: "ok" } },
          ui.icon("success"),
          ui.h(
            "span",
            null,
            filter ? `No problems in ${CATEGORY_LABELS[filter].toLowerCase()}` : "No problems found",
          ),
        ),
      );
    if (passed.length) {
      const toggle = ui.h(
        "button",
        { type: "button", class: "browser-health-passed", "aria-expanded": String(showPassed) },
        `${showPassed ? "Hide" : "Show"} ${count(passed.length, "passed check")}`,
      );
      toggle.addEventListener("click", () => {
        showPassed = !showPassed;
        sig = "";
        paint(report);
      });
      rows.push(toggle);
      if (showPassed) rows.push(...passed.map(itemRow));
    }
    listEl.replaceChildren(...rows);
    if (s) paintExtras(r, s);
  }

  return {
    summary,
    body,
    paint,
    report: () => report,
    /** Locatable problems in display order, for keyboard stepping. */
    locatable: () =>
      (report?.items ?? []).filter(
        (i) =>
          i.level !== "ok" && (i.nodes?.length || i.elements?.length) && (!filter || i.category === filter),
      ),
    rowFor: (id: string) => listEl.querySelector<HTMLElement>(`[data-id="${CSS.escape(id)}"]`),
    hasProblems: () => !!report && report.counts.error + report.counts.warn > 0,
  };
}
