import type { Api, FramesMeta } from "../contract.js";
import * as ui from "../ui/index.js";
import { fileName, formatParameters } from "./batch-plan.js";
import { isFinished, type JobState } from "./batch-queue.js";

export type StudyApi = Pick<Api, "framesMeta" | "runMetadata">;
type Response = {
  peak?: number;
  frame?: number;
  time?: number;
  final?: number;
  endTime?: number;
  frames: number;
};

export function studyResponse(meta: FramesMeta): Response {
  let governing = -1;
  for (let i = 0; i < meta.peaks.length; i++) {
    const peak = meta.peaks[i];
    if (Number.isFinite(peak) && (governing < 0 || peak > meta.peaks[governing])) governing = i;
  }
  const finite = (value?: number) => (Number.isFinite(value) ? value : undefined);
  return {
    peak: meta.peaks[governing],
    frame: governing < 0 ? undefined : governing + 1,
    time: finite(meta.times[governing]),
    final: finite(meta.peaks.at(-1)),
    endTime: finite(meta.times.at(-1)),
    frames: meta.count - meta.firstFrame,
  };
}

type Result = { response?: Response; units?: Record<string, string>; issue?: string };
type Row = { job: JobState; caseNumber: number; result?: Result };
type Metric = "peak" | "final";
const METRIC: Record<Metric, string> = { peak: "Peak displacement", final: "Final displacement" };

export function buildStudyResults(
  api: StudyApi,
  { show, compare }: { show: (id: string) => void; compare: (id: string) => void },
) {
  const table = ui.h("table", { class: "batch-study-table", "aria-label": "Study outcomes" });
  const summary = ui.h("div", { class: "batch-study-summary", role: "status" });
  const sensitivity = ui.h("div", { class: "batch-study-sensitivity", role: "status" });
  const chart = ui.createChart({ legend: false, yIncludeZero: false });
  const plot = ui.h("section", { class: "batch-study-plot", "aria-label": "Parameter response" });
  const plotNote = ui.h("div", { class: "batch-muted", role: "status" });
  const loading = new Set<string>();
  const cache = new Map<string, Result>();
  let studies = new Map<string, JobState[]>();
  let group = "";
  let parameter = "";
  let metric: Metric = "peak";
  let slice = "";
  let sortedBy = "case";
  let descending = false;
  let jobs: JobState[] = [];
  let visible = false;
  let destroyed = false;

  function control(label: string, onChange: (value: string) => void) {
    const select = ui.h("select", {
      class: "batch-input",
      "aria-label": label,
      onChange: (e: Event) => onChange((e.target as HTMLSelectElement).value),
    }) as HTMLSelectElement;
    return { select, el: ui.h("label", { class: "batch-study-control" }, label, select) };
  }

  const studyCtl = control("Sweep", (value) => {
    group = value;
    parameter = slice = "";
    sortedBy = "case";
    descending = false;
    render();
  });
  const xCtl = control("X parameter", (value) => {
    parameter = value;
    slice = "";
    chart.resetView();
    renderPlot(rows());
  });
  const yCtl = control("Response", (value) => {
    metric = value as Metric;
    chart.resetView();
    renderPlot(rows());
  });
  const sliceCtl = control("Hold fixed", (value) => {
    slice = value;
    chart.resetView();
    renderPlot(rows());
  });

  function options(select: HTMLSelectElement, values: [string, string][], selected: string) {
    const unchanged =
      select.options.length === values.length &&
      values.every(([key, text], i) => select.options[i].value === key && select.options[i].text === text);
    if (!unchanged)
      select.replaceChildren(...values.map(([value, label]) => ui.h("option", { value }, label)));
    if (select.value !== selected) select.value = selected;
  }

  options(yCtl.select, Object.entries(METRIC), metric);
  plot.append(
    ui.h("div", { class: "batch-row" }, xCtl.el, yCtl.el, sliceCtl.el),
    chart.el,
    plotNote,
    sensitivity,
  );
  const exportButton = ui.createButton({
    label: "Export CSV",
    icon: "download",
    size: "sm",
    onClick: exportCsv,
  });
  const content = ui.h(
    "div",
    { class: "batch-study-content" },
    plot,
    ui.h(
      "div",
      {
        class: "batch-study-scroll",
        tabindex: "0",
        role: "region",
        "aria-label": "Study outcomes table",
      },
      table,
    ),
  );
  const el = ui.h(
    "section",
    { class: "batch-study", "aria-label": "Study results" },
    ui.h("div", { class: "batch-row batch-study-toolbar" }, studyCtl.el, summary, exportButton.el),
    content,
  );

  const activeJobs = () => studies.get(group) ?? [];
  const rows = () =>
    activeJobs().map((job, index) => ({
      job,
      caseNumber: index + 1,
      result: job.runId ? cache.get(job.runId) : undefined,
    }));
  const parameters = () => Object.keys(activeJobs()[0]?.parameters ?? {});
  const hasResponse = (job: JobState) => job.status === "completed";
  const unit = (row: Row, kind: "length" | "time") => row.result?.units?.[kind]?.trim() || "";
  const format = (value?: number, units?: string) => ui.formatNumber(value, { unit: units, trim: true });

  function load() {
    for (const job of activeJobs()) {
      if (loading.size >= 4) break;
      const id = job.runId;
      if (!id || !hasResponse(job) || cache.has(id) || loading.has(id)) continue;
      loading.add(id);
      void Promise.allSettled([api.framesMeta(id), api.runMetadata(id)]).then(([frames, metadata]) => {
        loading.delete(id);
        if (destroyed) return;
        const response = frames.status === "fulfilled" ? studyResponse(frames.value) : undefined;
        const issue =
          frames.status === "rejected"
            ? `Response unavailable: ${(frames.reason as Error)?.message ?? String(frames.reason)}`
            : response?.peak == null
              ? "No retained displacement samples"
              : metadata.status === "rejected"
                ? "Run units unavailable"
                : undefined;
        if (jobs.some((job) => job.runId === id))
          cache.set(id, {
            response,
            issue,
            units: metadata.status === "fulfilled" ? metadata.value.units : undefined,
          });
        if (visible) render();
      });
    }
  }

  function renderPlot(data: Row[]) {
    const names = parameters();
    if (!names.includes(parameter)) parameter = names[0] ?? "";
    options(
      xCtl.select,
      names.map((name) => [name, name]),
      parameter,
    );
    const fixed = names.filter((name) => name !== parameter);
    const fixedKey = (row: Row) => JSON.stringify(fixed.map((name) => row.job.parameters?.[name]));
    const slices = new Map(
      data.map((row) => [
        fixedKey(row),
        formatParameters(Object.fromEntries(fixed.map((name) => [name, row.job.parameters?.[name]]))),
      ]),
    );
    if (!slices.has(slice)) slice = "";
    sliceCtl.el.hidden = !fixed.length;
    options(sliceCtl.select, [["", "All parameter sets"], ...slices], slice);

    const selected = data.filter((row) => !slice || fixedKey(row) === slice);
    const points = selected
      .flatMap((row) => {
        const x = row.job.parameters?.[parameter];
        const y = row.result?.response?.[metric];
        return x == null || y == null ? [] : [{ x, y, unit: unit(row, "length") }];
      })
      .sort((a, b) => a.x - b.x);
    const units = new Set(points.map((point) => point.unit));
    const compatible = units.size <= 1;
    const length = points[0]?.unit ?? "";
    const showPlot = compatible && points.length > 0;
    chart.el.hidden = !showPlot;
    chart.update({
      label: `${METRIC[metric]} vs ${parameter}`,
      xLabel: parameter,
      yLabel: METRIC[metric],
      yUnit: length || "model length",
      series: showPlot
        ? [
            {
              x: points.map(({ x }) => x),
              y: points.map(({ y }) => y),
              color: "transparent",
            },
          ]
        : [],
      markers: showPlot ? points.map(({ x, y }) => ({ x, y })) : [],
    });
    plotNote.textContent = !compatible
      ? "The selected responses use different length units. Choose a fixed parameter set to narrow the plot."
      : !points.length
        ? "Completed runs with recorded displacement appear here."
        : `${points.length} of ${selected.length} selected cases plotted${length ? "" : " · length units unspecified"}`;

    sensitivity.textContent = "";
    if (!compatible) return;
    if (fixed.length && !slice) {
      sensitivity.textContent = "Choose fixed parameter values to measure sensitivity.";
      return;
    }
    const low = points[0],
      high = points.at(-1);
    if (!low || high.x === low.x) {
      sensitivity.textContent = "Sensitivity requires two completed cases with different parameter values.";
      return;
    }
    if (points[1].x === low.x || points.at(-2).x === high.x) {
      sensitivity.textContent = "Sensitivity is ambiguous because an endpoint has repeated runs.";
      return;
    }
    const slope = (high.y - low.y) / (high.x - low.x);
    sensitivity.textContent = `Average sensitivity ${format(slope)} ${length || "model length"} per unit of ${parameter} (${format(low.x)} to ${format(high.x)})`;
  }

  function note({ job, result }: Row) {
    if (job.error) return job.error;
    if (job.status === "completed-with-failures") return "One or more analysis calls failed";
    if (!hasResponse(job)) return "";
    if (!result) return job.runId ? "Loading response…" : "Run ID unavailable";
    return result.issue ?? "";
  }

  function columns() {
    return [
      { key: "case", title: "Case", get: (row: Row) => row.caseNumber },
      ...parameters().map((name) => ({
        key: `parameter:${name}`,
        title: name,
        get: (row: Row) => row.job.parameters?.[name],
      })),
      { key: "status", title: "Outcome", get: (row: Row) => row.job.status },
      {
        key: "peak",
        title: METRIC.peak,
        get: (row: Row) => row.result?.response?.peak,
        unit: "length" as const,
      },
      { key: "frame", title: "Peak frame", get: (row: Row) => row.result?.response?.frame },
      {
        key: "time",
        title: "Peak time",
        get: (row: Row) => row.result?.response?.time,
        unit: "time" as const,
      },
      {
        key: "final",
        title: METRIC.final,
        get: (row: Row) => row.result?.response?.final,
        unit: "length" as const,
      },
      {
        key: "endTime",
        title: "Final time",
        get: (row: Row) => row.result?.response?.endTime,
        unit: "time" as const,
      },
      {
        key: "frames",
        title: "Frames",
        get: (row: Row) =>
          row.result?.response?.frames ?? (isFinished(row.job.status) ? row.job.frames : undefined),
      },
    ];
  }

  function sorted(data: Row[], cols = columns()) {
    const get = (cols.find((col) => col.key === sortedBy) ?? cols[0]).get;
    return [...data].sort((left, right) => {
      const a = get(left),
        b = get(right);
      if (a == null) return b == null ? 0 : 1;
      if (b == null) return -1;
      const order =
        typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b));
      return descending ? -order : order;
    });
  }

  function exportCsv() {
    const cols = columns();
    ui.download(
      "study-results.csv",
      ui.toCSV(sorted(rows(), cols), [
        ...cols,
        { title: "Length unit", get: (row) => unit(row, "length") },
        { title: "Time unit", get: (row) => unit(row, "time") },
        { title: "Script", get: (row) => row.job.path },
        { title: "Run ID", get: (row) => row.job.runId },
        { title: "Details", get: note },
      ]),
    );
  }

  const outcomes: Record<JobState["status"], [string, string]> = {
    pending: ["pending", "Queued"],
    starting: ["pending", "Starting"],
    running: ["running", "Running"],
    completed: ["completed", "Completed"],
    "completed-with-failures": ["warning", "Failed calls"],
    failed: ["failed", "Failed"],
    cancelled: ["cancelled", "Cancelled"],
    skipped: ["cancelled", "Skipped"],
  };

  function renderTable(data: Row[], focusSort = false) {
    const active = document.activeElement as HTMLElement | null;
    const focus = focusSort ? `sort:${sortedBy}` : active?.dataset.studyFocus;
    const cols = columns();
    const head = ui.h(
      "thead",
      null,
      ui.h(
        "tr",
        null,
        cols.map((col) =>
          ui.h(
            "th",
            {
              scope: "col",
              "aria-sort": sortedBy === col.key ? (descending ? "descending" : "ascending") : null,
            },
            ui.h(
              "button",
              {
                type: "button",
                "data-sort": col.key,
                "data-study-focus": `sort:${col.key}`,
                onClick: () => {
                  descending = col.key === sortedBy ? !descending : false;
                  sortedBy = col.key;
                  renderTable(rows(), true);
                },
              },
              col.title,
              sortedBy === col.key && ui.h("span", { "aria-hidden": "true" }, descending ? " ↓" : " ↑"),
            ),
          ),
        ),
        ui.h("th", { scope: "col" }, "Run"),
      ),
    );
    const body = ui.h(
      "tbody",
      null,
      sorted(data, cols).map((row) => {
        const { job } = row;
        const detail = note(row);
        const [status, text] = outcomes[job.status];
        const actions = job.runId
          ? (
              [
                ["Open run", show],
                ["Compare", compare],
              ] as const
            ).map(([label, action]) => {
              const button = ui.createButton({ label, size: "sm", onClick: () => action(job.runId) }).el;
              button.dataset.studyFocus = `${job.key}:${label}`;
              return button;
            })
          : [];
        return ui.h(
          "tr",
          null,
          cols.map((col) => {
            if (col.key === "status")
              return ui.h(
                "td",
                null,
                ui.createTag({ status, text }).el,
                detail && ui.h("div", { class: "batch-study-detail", title: detail }, detail),
              );
            const value = col.get(row);
            return ui.h(
              "td",
              null,
              typeof value === "number"
                ? col.unit
                  ? format(value, unit(row, col.unit) || "model " + col.unit)
                  : col.key.startsWith("parameter:")
                    ? String(value)
                    : ui.formatInt(value)
                : ui.notRecorded(),
            );
          }),
          ui.h("td", null, actions.length > 0 && ui.h("div", { class: "batch-study-actions" }, actions)),
        );
      }),
    );
    table.replaceChildren(head, body);
    if (focus)
      [...table.querySelectorAll<HTMLButtonElement>("button[data-study-focus]")]
        .find((button) => button.dataset.studyFocus === focus)
        ?.focus({ preventScroll: true });
  }

  function render() {
    load();
    const data = rows();
    studyCtl.el.hidden = !studies.size;
    content.hidden = !data.length;
    exportButton.el.hidden = !data.length;
    options(
      studyCtl.select,
      [...studies].map(([id, cases]) => [id, `Sweep ${id} · ${fileName(cases[0].path)}`]),
      group,
    );
    const done = data.filter(({ job }) => isFinished(job.status)).length;
    const failed = data.filter(
      ({ job }) => job.status === "failed" || job.status === "completed-with-failures",
    ).length;
    summary.textContent = data.length
      ? `${done} of ${data.length} cases finished${failed ? ` · ${failed} failed` : ""}`
      : "Queue a parameter sweep to see study results.";
    if (!data.length) return;
    exportButton.update({
      disabled: data.some(({ job, result }) => job.runId && hasResponse(job) && !result),
    });
    renderTable(data);
    renderPlot(data);
  }

  return {
    el,
    paint(next: JobState[], show: boolean) {
      const opening = show && !visible;
      visible = show;
      el.hidden = !show;
      jobs = next;
      const retained = new Set(jobs.map((job) => job.runId));
      for (const id of cache.keys()) if (!retained.has(id)) cache.delete(id);
      if (!visible) return;
      const previous = studies.get(group);
      const updated = new Map<string, JobState[]>();
      for (const job of jobs) {
        if (!job.study || !job.parameters) continue;
        const list = updated.get(job.study) ?? [];
        list.push(job);
        updated.set(job.study, list);
      }
      studies = updated;
      if (!studies.has(group)) {
        group = [...studies.keys()].at(-1) ?? "";
        parameter = slice = "";
        sortedBy = "case";
        descending = false;
      }
      const signature = (cases?: JobState[]) =>
        JSON.stringify(cases?.map((job) => [job.key, job.status, job.runId, job.error]));
      if (signature(previous) !== signature(studies.get(group)) || opening || !previous) render();
      else
        options(
          studyCtl.select,
          [...studies].map(([id, cases]) => [id, `Sweep ${id} · ${fileName(cases[0].path)}`]),
          group,
        );
    },
    destroy() {
      destroyed = true;
      chart.destroy();
    },
  };
}
