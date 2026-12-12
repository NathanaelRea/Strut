import { dirty } from "./edits.js";
import * as ui from "../ui/index.js";
import { isLive } from "../state/app.js";
import { watch, clock, splitPath } from "./util.js";

// Top toolbar: product mark, open script, run controls, threads, run status, command search, settings.
const STATUS_TEXT = { running: "Running", completed: "Completed", failed: "Failed", cancelled: "Cancelled · partial" };

/** buildToolbar(app, shell) -> { el, destroy } where shell has openQuick, openPalette, settingsItems, runSelected. */
export function buildToolbar(app, shell) {
  const cleanups = [];
  const brand = ui.h("div", { class: "shell-brand" }, ui.h("span", { class: "shell-brand-mark", "aria-hidden": "true" }, "S"), "Strut");
  const crumbFolder = ui.h("span", { class: "shell-crumb-folder" });
  const crumbName = ui.h("b", { class: "shell-crumb-name" });
  const crumbSep = ui.h("span", { class: "shell-crumb-sep" }, "/");
  const crumb = ui.h("button", { type: "button", class: "shell-crumb", onClick: () => shell.openQuick() },
    ui.icon("file-code"), crumbFolder, crumbSep, crumbName);
  const openBtn = ui.createIconButton({ icon: "folder-open", label: "Open script", shortcut: "Mod+O", onClick: () => shell.openQuick() });

  const runBtn = ui.createButton({ label: "Run", icon: "play", variant: "primary", shortcut: "Mod+Enter", title: "Run the script",
    onClick: () => app.runCommand("app.run") });
  const cancelBtn = ui.createButton({ label: "Cancel", icon: "stop", shortcut: "Mod+.", title: "Cancel the run; frames so far are kept",
    onClick: () => app.runCommand("app.cancel") });
  const rerunBtn = ui.createIconButton({ icon: "rerun", label: "Run with last settings", shortcut: "Mod+Shift+Enter",
    onClick: () => app.runCommand("app.rerun") });
  const threads = ui.createSelect({ options: [], width: 112, label: "Threads", onChange: (v) => app.setLayout({ threads: Number(v) }) });
  threads.el.classList.add("shell-threads");
  ui.setTip(threads.el, "Solver threads for the next run");

  const statusTag = ui.h("span", { class: "shell-runstate" });
  const elapsed = ui.h("span", { class: "shell-elapsed" });
  const partial = ui.h("span",{class:"shell-partial",hidden:true,role:"status"});
  let partialRun, lastSequence=-1;
  const stopped = new Map();
  cleanups.push(app.select(s=>s.run.lines,(lines,s)=>{
    if(s.run.id!==partialRun){partialRun=s.run.id;lastSequence=-1;stopped.clear();}
    for(let i=lines.length-1;i>=0 && lines[i].seq>lastSequence;i--){
      const e=lines[i];
      if(e.kind==="capture-stopped"){
        const label=app.fieldLabel(e.field)+(e.historyOnly?" history":"");
        stopped.set(label,e.reason);
        ui.showToast({timeout:3000,tone:"warning",title:"Partial capture · "+label,message:e.reason});
      }
    }
    lastSequence=lines.at(-1)?.seq ?? -1;
    partial.hidden=!stopped.size;
    partial.textContent=stopped.size?"Partial · "+[...stopped.keys()].join(", "):"";
    partial.title=[...stopped.values()].join("\n");
  }));
  const runState = ui.h("div", { class: "shell-runinfo" }, statusTag, elapsed);

  const search = ui.h("button", { type: "button", class: "shell-cmdbtn", onClick: () => shell.openPalette() },
    ui.icon("search"), ui.h("span", null, "Search commands"), ui.createKbd({ keys: "Mod+K" }).el);
  const settingsBtn = ui.createIconButton({ icon: "settings", label: "Settings", onClick: () => {
    menu.update({ items: shell.settingsItems() });
    menu.open(settingsBtn.el, "bottom-end");
  } });
  const menu = ui.createMenu({ label: "Settings", minWidth: 240, anchorEl: settingsBtn.el, onSelect: (item) => item.run?.() });

  const bar = ui.createToolbar({ size: "lg", label: "Main", items: [
    brand, { type: "separator" }, crumb, { node: openBtn, priority: 2 }, { type: "separator" },
    runBtn, cancelBtn, { node: rerunBtn, priority: 1 }, { node: threads, priority: 3 }, runState, partial,
    { type: "spacer" }, { node: search, priority: 0 }, settingsBtn,
  ] });
  bar.el.classList.add("shell-toolbar");

  cleanups.push(watch(app, (s) => [s.script, dirty(s.edit), s.run.script, s.run.number], (s) => {
    const { folder, name } = splitPath(s.run.script ?? s.script);
    const other = s.run.script && s.run.script.path !== s.script?.path;
    crumbFolder.textContent = s.run.number != null ? `Run ${s.run.number}` : folder;
    crumbSep.hidden = !crumbFolder.textContent;
    crumbName.textContent = s.script ? name + (other ? " · Open: " + s.script.name : "") + (dirty(s.edit) ? " •" : "") : "No script open";
    openBtn.el.hidden = !s.script;
    crumb.disabled = !s.script || !!s.metaError;
    crumb.classList.toggle("is-empty", !s.script);
    ui.setTip(crumb, s.script ? `${s.run.script ? "Results: " + s.run.script.path + "\nOpen: " : ""}${s.script.path}${s.edit.dirty ? " (unsaved edits)" : ""}` : "Open a script", "Mod+O");
  }));

  cleanups.push(app.select((s) => !!s.metaError, (offline) => {
    openBtn.update({ disabled: offline });
    crumb.disabled = offline || !app.getState().script;
  }));

  cleanups.push(watch(app, (s) => [s.meta, s.layout.threads], (s) => {
    const t = s.meta?.threads;
    threads.el.hidden = !t;
    if (!t) return;
    const counts = new Set([1, 2, 4, 8, 16, 32, 64, 128].filter((n) => n <= t.max));
    counts.add(t.default).add(t.max);
    if(s.layout.threads>=1 && s.layout.threads<=t.max) counts.add(s.layout.threads);
    const value = counts.has(s.layout.threads) ? s.layout.threads : t.default;
    threads.update({ value, options: [...counts].sort((a, b) => a - b).map((n) => ({ value: n,
      label: `${n} thread${n === 1 ? "" : "s"}`, detail: n === t.default ? "default" : n === t.max ? "max" : undefined })) });
  }));

  let timer = 0;
  const tick = () => { elapsed.textContent = clock(app.elapsed()); };
  let lastTag = "";
  cleanups.push(watch(app, (s) => [s.run.status, s.run.exitCode, s.run.outcome, s.script, s.model.status], (s) => {
    const live = isLive(s), status = s.run.status;
    runBtn.update({ busy: live, label: live ? "Running" : "Run", disabled: !s.script });
    cancelBtn.el.hidden = !live;
    rerunBtn.update({ disabled: !s.script, label:live ? "Cancel and run with last settings" : "Run with last settings" });
    let tag = null;
    // While live the busy Run button already says "Running"; only the clock shows here.
    if (live) tag = null;
    else if (status === "failed") tag = { status: "failed", text: s.run.exitCode != null ? `Failed (exit ${s.run.exitCode})` : "Failed" };
    else if (s.run.outcome === "completed-with-failures") tag = { status: "warning", text: "Completed with failed calls" };
    else if (STATUS_TEXT[status]) tag = { status, text: STATUS_TEXT[status] };
    else if (s.model.status === "loading") tag = { status: "pending", text: "Building model" };
    const key = JSON.stringify(tag);
    if (key !== lastTag) {
      lastTag = key;
      statusTag.replaceChildren(tag?.status === "warning" ? ui.createButton({ label: tag.text, icon: "warning", onClick: () => app.runCommand("console.calls") }).el : tag ? ui.createTag(tag).el : "");
    }
    runState.hidden = !tag && !live;
    if (live && !timer) timer = setInterval(tick, 100);
    if (!live && timer) { clearInterval(timer); timer = 0; }
    if (status === "idle") elapsed.textContent = "";
    else tick();
  }));
  cleanups.push(() => clearInterval(timer));

  return { el: bar.el, destroy() { cleanups.forEach((fn) => fn()); menu.destroy(); bar.destroy(); } };
}
