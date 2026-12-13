// "Plot recorder column" dialog: pick one of the script's recorder files, its time column and up
// to the free number of value columns. Files can have tens of thousands of columns, so both the
// file and column lists are virtual, and nothing is read here: series read two columns each
// through app.readOutput with a row limit.
import * as ui from "../../ui/index.js";

const QUANTITIES = [
  { value: "disp", label: "Displacement" },
  { value: "force", label: "Force" },
  { value: "other", label: "Other" },
];

/**
 * openRecorderDialog(app, { free?, onAdd(specs) }) · free limits the picks (default: no limit)
 * specs: [{ name, timeColumn, column, quantity }]
 */
export function openRecorderDialog(app, { free = Infinity, onAdd, target }) {
  const limited = Number.isFinite(free);
  let file = null,
    timeColumn = 0,
    quantity = "other",
    picked = new Set<number>(),
    stopList;
  const d = ui.disposer();
  const fileList = ui.createVirtualList({
    rowHeight: 24,
    className: "plots-rec-files",
    role: "listbox",
    label: "Recorder files",
    renderRow: (row, i) => paintFile(row, i),
  });
  const colList = ui.createVirtualList({
    rowHeight: 22,
    className: "plots-rec-cols",
    role: "listbox",
    label: "Columns",
    renderRow: (row, i) => paintColumn(row, i),
  });
  const filesState = ui.h("div", { class: "plots-rec-state" });
  const colsHead = ui.h("div", { class: "plots-rec-colhead" });
  const colsState = ui.h("div", { class: "plots-rec-state" });
  const axisInfo = ui.h("span", { class: "plots-rec-label" });
  const axisChoice = ui.createSelect({
    label: "Recorder x axis",
    value: "time",
    options: [
      { value: "time", label: "Time column" },
      { value: "row", label: "Frame / row index" },
    ],
    onChange: (mode) => {
      timeColumn = mode === "time" ? 0 : null;
      timeField.el.hidden = timeColumn === null;
      timeField.update({ value: timeColumn ?? 0 });
      axisInfo.textContent =
        timeColumn === null ? "x: frame when rows align; otherwise row index" : "x: column 0 (time)";
      if (timeColumn !== null) picked.delete(timeColumn);
      colList.refresh();
      paintFoot();
    },
  });
  const timeField = ui.createNumberField({
    value: 0,
    min: 0,
    step: 1,
    prefix: "X column",
    width: 150,
    onChange: (v) => {
      timeColumn = clampCol(Math.round(v));
      axisInfo.textContent = "x: column " + timeColumn + " (time)";
      timeField.update({ value: timeColumn });
      picked.delete(timeColumn);
      colList.refresh();
      paintFoot();
    },
  });
  const find = ui.createTextField({
    placeholder: "Go to column",
    icon: "search",
    width: 140,
    label: "Go to column",
    onInput: (t) => {
      const v = Number(t);
      if (file && t.trim() && Number.isFinite(v)) colList.scrollToIndex(clampCol(Math.round(v)), "start");
    },
  });
  const quantitySeg = ui.createSegmented({
    size: "sm",
    options: QUANTITIES,
    value: quantity,
    label: "Quantity",
    onChange: (v) => {
      quantity = v;
    },
  });
  const foot = ui.h("span", { class: "plots-rec-foot" });
  let outputs = [];

  const body = ui.h(
    "div",
    { class: "plots-rec" },
    ui.h(
      "div",
      { class: "plots-rec-pane" },
      ui.h("div", { class: "plots-rec-title" }, "Files"),
      fileList.el,
      filesState,
    ),
    ui.h(
      "div",
      { class: "plots-rec-pane plots-rec-pane--cols" },
      colsHead,
      ui.h("div", { class: "plots-rec-controls" }, axisChoice.el, axisInfo, timeField.el, find.el),
      ui.h(
        "div",
        { class: "plots-rec-controls" },
        ui.h("span", { class: "plots-rec-label" }, "Plot on"),
        quantitySeg.el,
      ),
      colList.el,
      colsState,
    ),
  );
  const dialog = ui.createDialog({
    title: "Plot recorder columns",
    width: 680,
    body,
    footer: foot,
    actions: [
      { label: "Cancel" },
      {
        label: "Add series",
        variant: "primary",
        autofocus: true,
        onClick: (close) => {
          if (!file || !picked.size) {
            foot.textContent = "Pick one or more value columns first.";
            foot.classList.add("is-warn");
            return;
          }
          onAdd(
            [...picked]
              .sort((a, b) => a - b)
              .map((column) => ({ name: file.name, timeColumn, column, quantity })),
          );
          close();
        },
      },
    ],
    onClose: () => {
      stopList?.();
      d.run();
      setTimeout(() => dialog.destroy(), 0);
    },
  });

  const isEmpty = (o) => o.rows === 0 || o.bytes === 0 || !o.cols;
  const clampCol = (i) => Math.max(0, Math.min((file?.cols ?? 1) - 1, i || 0));
  function paintFile(row, i) {
    const o = outputs[i];
    const empty = isEmpty(o);
    row.className = ui.cx("plots-rec-row", { "is-on": file?.name === o.name, "is-disabled": empty });
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", file?.name === o.name ? "true" : "false");
    ui.clear(
      row,
      ui.h("span", { class: "plots-rec-name", title: o.name }, o.name),
      ui.h(
        "span",
        { class: "plots-rec-meta" },
        empty
          ? "empty"
          : `${ui.formatInt(o.cols)} col${o.rows == null ? "" : ` · ${ui.formatInt(o.rows)} rows`} · ${ui.formatBytes(o.bytes)}`,
      ),
    );
  }
  function paintColumn(row, i) {
    const isTime = i === timeColumn,
      on = picked.has(i);
    row.className = ui.cx("plots-rec-row", "plots-rec-col", { "is-on": on, "is-time": isTime });
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", on ? "true" : "false");
    ui.clear(
      row,
      ui.h("span", { class: "plots-rec-check" }, on ? ui.icon("check") : null),
      ui.h("span", { class: "plots-rec-name" }, `Column ${i}`),
      ui.h("span", { class: "plots-rec-meta" }, isTime ? "time (x axis)" : ""),
    );
  }
  function paintFoot() {
    foot.classList.remove("is-warn");
    foot.textContent = !file
      ? limited
        ? `${free} series free`
        : "Pick a recorder file"
      : `${ui.formatInt(picked.size)} picked${limited ? ` · ${free - picked.size} left` : ""} · at most 4,000 rows per series`;
  }
  function chooseFile(o) {
    if (isEmpty(o)) return;
    file = o;
    picked = new Set<number>();
    const native = app.getState().fields.manifest.data?.nativeRecorders?.find((item) => item.name === o.name);
    const metadata = Object.hasOwn(o, "timeColumn")
      ? o.timeColumn
      : o.columns && Object.hasOwn(o.columns, "time")
        ? o.columns.time
        : Object.hasOwn(o, "time")
          ? o.time === true
            ? 0
            : o.time === false
              ? null
              : o.time
          : native?.timeColumn;
    timeColumn = metadata === undefined ? 0 : metadata;
    axisInfo.textContent =
      timeColumn === null
        ? "x: frame when rows align; otherwise row index"
        : metadata === undefined
          ? "x: column 0, assumed time"
          : "x: column " + timeColumn + " (time)";
    axisChoice.el.hidden = metadata !== undefined;
    axisChoice.update({ value: timeColumn === null ? "row" : "time" });
    timeField.el.hidden = timeColumn === null;
    if (timeColumn === null)
      void app
        .alignOutput(o.name, null)
        .then((aligned) => {
          if (file === o && timeColumn === null)
            axisInfo.textContent = aligned.frames
              ? "x: frame · one row per analysis frame"
              : "x: row index · no frame alignment";
        })
        .catch(() => {});
    timeField.update({ value: timeColumn ?? 0, max: o.cols - 1 });
    find.update({ value: "" });
    const firstValue = timeColumn === 0 ? 1 : 0;
    if (firstValue < o.cols) picked.add(firstValue);
    colsHead.textContent = `${o.name} · columns are 0-based as in the file`;
    colsState.hidden = true;
    colList.setCount(o.cols);
    fileList.refresh();
    paintFoot();
  }
  d.on(fileList.el, "click", (e) => {
    const row = (e.target as Element).closest(".plots-rec-row");
    const i = row ? fileList.indexOf(row) : -1;
    if (i >= 0) chooseFile(outputs[i]);
  });
  d.on(colList.el, "click", (e) => {
    const row = (e.target as Element).closest(".plots-rec-row");
    const i = row ? colList.indexOf(row) : -1;
    if (i < 0 || i === timeColumn) return;
    if (picked.has(i)) picked.delete(i);
    else if (e.shiftKey && picked.size) {
      const last = [...picked].at(-1);
      for (let k = Math.min(last, i); k <= Math.max(last, i) && picked.size < free; k++)
        if (k !== timeColumn) picked.add(k);
    } else if (picked.size < free) picked.add(i);
    else {
      foot.textContent = `${free} series free.`;
      foot.classList.add("is-warn");
      colList.refresh();
      return;
    }
    colList.refresh();
    paintFoot();
  });

  function showList(list) {
    filesState.hidden = list.status === "ready" && (list.data?.length ?? 0) > 0;
    ui.clear(
      filesState,
      list.unsupported
        ? ui.createEmptyState({
            compact: true,
            tone: "unavailable",
            icon: "unavailable",
            title: "Not available with this engine",
            help: "This backend cannot list recorder files.",
          }).el
        : list.status === "error"
          ? ui.createEmptyState({
              compact: true,
              tone: "failed",
              icon: "error",
              title: "Could not list recorder files",
              help: list.error,
            }).el
          : list.status !== "ready"
            ? ui.createSkeleton({ rows: 4, columns: [0.6, 0.3] }).el
            : ui.createEmptyState({
                compact: true,
                icon: "file",
                title: "No recorder files",
                help: "The script wrote no recorder output in this run.",
              }).el,
    );
    outputs = list.data ?? [];
    fileList.setCount(outputs.length);
    if (target && list.status === "ready") {
      const match = outputs.find((o) => o.name === target);
      if (match && !isEmpty(match)) {
        chooseFile(match);
        requestAnimationFrame(() => {
          fileList.scrollToIndex(outputs.indexOf(match), "nearest");
          find.focus();
        });
      } else {
        ui.showToast({
          tone: "warning",
          title: match ? "Recorder file is empty" : "Recorder file not found",
          message: target,
        });
      }
      target = null;
    }
    if (!file) {
      const first = outputs.find((o) => !isEmpty(o));
      if (first) chooseFile(first);
    } else {
      file = outputs.find((o) => o.name === file.name) ?? file;
    }
  }
  colsHead.textContent = "Columns";
  ui.clear(
    colsState,
    ui.createEmptyState({
      compact: true,
      icon: "table",
      title: "Pick a file",
      help: "Its columns are listed here.",
    }).el,
  );
  stopList = app.select((s) => s.outputs.list, showList);
  void app.loadOutputs();
  paintFoot();
  dialog.open();
  fileList.refresh();
  colList.refresh();
  return dialog;
}
