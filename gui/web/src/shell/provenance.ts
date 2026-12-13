// Run provenance viewer: what produced a retained run (script hash, engine, dependency hashes,
// capture, parameters, units, parent run) and the portable project archive download.
import type { App } from "../panels.js";
import type { RunInfo } from "../contract.js";
import * as ui from "../ui/index.js";
import type { DomChild } from "../ui/dom.js";
import { fileName } from "./batch-plan.js";

// Rows stored before provenance existed lack it, and older servers may omit any field.
export type RunProvenance = Partial<NonNullable<RunInfo["provenance"]>>;
export type ProvenanceRow = RunInfo;
/** projectUrl(runId) -> href of the portable project archive; absent when the server has none. */
export type ProjectUrl = ((runId: string) => string) | null | undefined;

export type Fact = { label: string; value: string; mono?: boolean; copy?: string };

const shortHash = (h?: string | null) => (h ? (h.length > 16 ? h.slice(0, 12) + "…" : h) : "");
const engineText = (e: RunProvenance["engine"] | RunInfo["engine"]) =>
  !e ? "" : typeof e === "string" ? e : [e.name, e.version].filter(Boolean).join(" ");

/** Flatten a run row into labelled facts. Pure, so tests can check it without a DOM. */
export function provenanceFacts(row: ProvenanceRow) {
  const p: RunProvenance = row.provenance ?? {};
  const run: Fact[] = [
    { label: "Run", value: row.runId, mono: true, copy: row.runId },
    { label: "Script", value: row.path, mono: true, copy: row.path },
    { label: "Status", value: row.outcome ?? row.status },
    { label: "Started", value: row.startedAt ? new Date(row.startedAt).toLocaleString() : "" },
    { label: "Wall time", value: row.wallMs != null ? ui.formatDuration(row.wallMs) : "" },
    { label: "Engine", value: engineText(p.engine) || engineText(row.engine) },
    { label: "Threads", value: row.threads != null ? String(row.threads) : "" },
    {
      label: "Script SHA-256",
      value: shortHash(p.scriptHash),
      mono: true,
      copy: p.scriptHash ?? undefined,
    },
  ].filter((f) => f.value);
  const units = Object.entries(row.units ?? {})
    .filter(([, v]) => v)
    .map(([k, v]) => ({ label: k[0].toUpperCase() + k.slice(1), value: v }));
  const parameters = Object.entries(p.parameters ?? {}).map(([k, v]) => ({
    label: k,
    value: String(v),
    mono: true,
  }));
  const dependencies = (p.dependencies ?? []).map((d) => ({
    label: d.path,
    value: shortHash(d.sha256),
    mono: true,
    copy: d.sha256,
  }));
  const omitted = p.omitted ?? [];
  const lineage: Fact[] = [];
  if (row.parentRunId) lineage.push({ label: "Parent run", value: row.parentRunId, mono: true });
  if (row.domainIndex != null) lineage.push({ label: "Domain", value: "#" + (row.domainIndex + 1) });
  const capture = p.capture == null ? "" : JSON.stringify(p.capture, null, 2);
  return { run, units, parameters, dependencies, omitted, lineage, capture, known: !!row.provenance };
}

/** Start a browser download of the run's portable project archive. */
export function downloadProject(projectUrl: ProjectUrl, row: Pick<RunInfo, "runId" | "path">) {
  if (!projectUrl) return false;
  const a = ui.h("a", {
    href: projectUrl(row.runId),
    download: `${fileName(row.path ?? "run").replace(/\.[^.]+$/, "")}-${row.runId}.zip`,
    hidden: true,
  });
  document.body.append(a);
  a.click();
  a.remove();
  return true;
}

function factList(facts: Fact[]) {
  return ui.h(
    "dl",
    { class: "prov-facts" },
    facts.flatMap((f) => [
      ui.h("dt", null, f.label),
      ui.h(
        "dd",
        { class: f.mono ? "is-mono" : "", title: f.copy ?? f.value },
        ui.h("span", null, f.value),
        f.copy
          ? ui.createIconButton({
              icon: "copy",
              label: "Copy " + f.label,
              size: "sm",
              onClick: () => void ui.copyText(f.copy),
            }).el
          : null,
      ),
    ]),
  );
}

function section(title: string, ...body: DomChild[]) {
  return ui.h("section", { class: "prov-section" }, ui.h("h3", null, title), ...body);
}

/** Open the provenance dialog for one run history row. */
export function openProvenance(
  app: App,
  row: ProvenanceRow,
  { projectUrl }: { projectUrl?: ProjectUrl } = {},
) {
  const f = provenanceFacts(row);
  const parent = row.parentRunId
    ? (app.getState().runHistory.data ?? []).find((r) => r.runId === row.parentRunId)
    : null;
  const body = ui.h(
    "div",
    { class: "prov-body" },
    !f.known &&
      ui.createBanner({
        tone: "info",
        title: "No provenance recorded",
        message: "This run was stored before provenance was recorded, so only the run summary is shown.",
      }).el,
    section("Run", factList(f.run)),
    f.parameters.length > 0 && section("Parameters", factList(f.parameters)),
    f.units.length > 0 && section("Units", factList(f.units)),
    f.lineage.length > 0 &&
      section(
        "Lineage",
        factList(f.lineage),
        row.parentRunId &&
          ui.createButton({
            label: parent ? "Show parent run" : "Parent run not retained",
            icon: "history",
            size: "sm",
            disabled: !parent,
            onClick: () => {
              dialog.close();
              app.displayRun(row.parentRunId);
            },
          }).el,
      ),
    section(
      `Dependencies (${f.dependencies.length})`,
      f.dependencies.length
        ? factList(f.dependencies)
        : ui.h(
            "p",
            { class: "prov-muted" },
            f.known ? "No additional inputs were captured." : "Not recorded.",
          ),
    ),
    f.omitted.length > 0 &&
      section(
        `Not in the archive (${f.omitted.length})`,
        ui.h("p", { class: "prov-muted" }, "These files were referenced but not hashed or packaged."),
        ui.h(
          "ul",
          { class: "prov-omitted" },
          f.omitted.map((path) => ui.h("li", null, path)),
        ),
      ),
    f.capture && section("Capture", ui.h("pre", { class: "prov-json" }, f.capture)),
  );
  const dialog = ui.createDialog({
    title: "Provenance · " + fileName(row.path ?? row.runId),
    width: 640,
    body,
    actions: [
      {
        label: "Copy as JSON",
        icon: "copy",
        onClick: () => {
          void ui.copyText(JSON.stringify(provenanceJson(row), null, 2));
          ui.showToast({ title: "Copied provenance" });
        },
      },
      ...(projectUrl && (parent ?? row).status !== "running" && (!row.parentRunId || parent)
        ? [
            {
              label: "Download project",
              icon: "download",
              title: "Download a portable archive of the script, its dependencies and these settings",
              onClick: () => {
                downloadProject(projectUrl, parent ?? row);
              },
            },
          ]
        : []),
      {
        label: "Show results",
        icon: "eye",
        variant: "primary",
        onClick: (close) => {
          close();
          app.displayRun(row.runId);
        },
      },
    ],
    onClose: () => dialog.destroy(),
  });
  dialog.open();
  return dialog;
}

export function provenanceJson(row: ProvenanceRow) {
  return {
    runId: row.runId,
    path: row.path,
    status: row.outcome ?? row.status,
    startedAt: row.startedAt,
    units: row.units ?? null,
    parentRunId: row.parentRunId ?? null,
    domainIndex: row.domainIndex ?? null,
    ...(row.provenance ?? {}),
  };
}
