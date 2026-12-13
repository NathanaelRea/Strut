import type { Feature } from "../registry.js";
// Script editor: a transparent native textarea (undo, selection, IME) over a highlighted layer that
// renders only the visible lines. Find, go to line, save, revert, save-and-run, engine errors in the
// gutter. Past LARGE_CHARS or LARGE_LINES the script opens read-only without highlighting.
import * as ui from "../../ui/index.js";
import { editorFiles } from "./files.js";
import { isLive } from "../../state/app.js";
const TERMINAL = ["completed", "failed", "cancelled"];
import { highlightLine, highlightPython, escapeHtml } from "./tcl.js";
import { errorRef, samePath, watch, guessLine, firstError } from "./errors.js";

const LH = 18,
  PAD_Y = 4,
  PAD_X = 10,
  OVERSCAN = 12;
export const LARGE_CHARS = 1024 * 1024,
  LARGE_LINES = 20_000;
const MAX_MATCHES = 20_000;

function mount(root, shared) {
  const files = editorFiles(shared),
    app = files.app;
  files.onReveal((line) => requestAnimationFrame(() => gotoLine(line)));
  root.classList.add("ed");
  const cleanups = [() => files.destroy()];
  const listen = <K extends keyof HTMLElementEventMap>(
    target: HTMLElement,
    type: K,
    fn: (event: HTMLElementEventMap[K]) => void,
    opts?: AddEventListenerOptions,
  ) => {
    target.addEventListener(type, fn, opts);
    cleanups.push(() => target.removeEventListener(type, fn, opts));
  };

  // ---- Model of the buffer.
  let text = "",
    lines = [""],
    starts = new Int32Array(1),
    version = 0,
    large = false,
    indentUnit = "    ";
  let loadedPath = null,
    sourceRef = null,
    python = false;
  let errors = new Map(); // line -> { message, from }
  let errorsKey = "",
    revealedKey = "",
    visible = false;
  const find = { open: false, query: "", caseSensitive: false, matches: [], current: -1 };
  let painted = { first: -1, last: -1, version: -1, findKey: "", errKey: "" };
  let caretLine = 0,
    caretCol = 0,
    escapeTab = false;
  const htmlCache = new Map();

  // ---- DOM.
  const nameEl = ui.h("span", { class: "ed-name" });
  const pathEl = ui.h("span", { class: "ed-path" });
  const dirtyTag = ui.createTag({ status: "warning", text: "Unsaved" });
  const roTag = ui.createTag({ status: "info", text: "Read-only" });
  const posEl = ui.h("span", { class: "ed-pos" });
  const findBtn = ui.createIconButton({
    icon: "search",
    label: "Find in script",
    shortcut: "Mod+F",
    size: "sm",
    onClick: () => openFind(),
  });
  const gotoBtn = ui.createIconButton({
    icon: "arrow-down",
    label: "Go to line",
    shortcut: "Mod+G",
    size: "sm",
    onClick: () => openGoto(),
  });
  const revertBtn = ui.createButton({
    label: "Revert",
    icon: "history",
    size: "sm",
    title: "Discard edits and go back to the saved file (undo with Ctrl+Z)",
    onClick: () => revert(),
  });
  const saveBtn = ui.createButton({
    label: "Save",
    icon: "save",
    size: "sm",
    shortcut: "Mod+S",
    onClick: () => void save(),
  });
  const saveRunBtn = ui.createButton({
    label: "Save and run",
    icon: "play",
    size: "sm",
    variant: "primary",
    onClick: () => void saveAndRun(),
  });
  const bar = ui.h(
    "div",
    { class: "ed-bar" },
    ui.h("span", { class: "ed-file" }, ui.icon("file-code"), nameEl, pathEl),
    dirtyTag.el,
    roTag.el,
    ui.h("span", { class: "ed-spacer" }),
    posEl,
    findBtn.el,
    gotoBtn.el,
    ui.h("span", { class: "ed-sep" }),
    revertBtn.el,
    saveBtn.el,
    saveRunBtn.el,
  );

  const strip = ui.h("div", { class: "ed-strip" });

  const findField = ui.createSearchField({
    placeholder: "Find",
    size: "sm",
    width: 240,
    onInput: (v) => {
      find.query = v;
      computeMatches(true);
    },
    onNext: () => stepMatch(1),
    onPrev: () => stepMatch(-1),
  });
  const caseBtn = ui.createToggleButton({
    label: "Aa",
    title: "Match case",
    size: "sm",
    pressed: false,
    onChange: (on) => {
      find.caseSensitive = on;
      computeMatches(true);
    },
  });
  const prevBtn = ui.createIconButton({
    icon: "chevron-up",
    label: "Previous match",
    shortcut: "Shift+Enter",
    size: "sm",
    onClick: () => stepMatch(-1),
  });
  const nextBtn = ui.createIconButton({
    icon: "chevron-down",
    label: "Next match",
    shortcut: "Enter",
    size: "sm",
    onClick: () => stepMatch(1),
  });
  const closeFind = ui.createIconButton({
    icon: "x",
    label: "Close find",
    shortcut: "Escape",
    size: "sm",
    onClick: () => closeBars(),
  });
  const gotoField = ui.createTextField({
    placeholder: "Line",
    size: "sm",
    width: 90,
    mono: true,
    label: "Go to line",
    onKeyDown: (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        gotoLine(Number(gotoField.value()));
      }
    },
  });
  const gotoHint = ui.h("span", { class: "ed-hint" });
  const findBar = ui.h(
    "div",
    { class: "ed-find" },
    findField.el,
    caseBtn.el,
    prevBtn.el,
    nextBtn.el,
    ui.h("span", { class: "ed-spacer" }),
    closeFind.el,
  );
  const gotoBar = ui.h(
    "div",
    { class: "ed-find" },
    ui.h("span", { class: "ed-hint" }, "Go to line"),
    gotoField.el,
    gotoHint,
    ui.h("span", { class: "ed-spacer" }),
    ui.createIconButton({ icon: "x", label: "Close", size: "sm", onClick: () => closeBars() }).el,
  );

  const gutterInner = ui.h("div", { class: "ed-gutter-inner" });
  const gutter = ui.h("div", { class: "ed-gutter", "aria-hidden": "true" }, gutterInner);
  const bands = ui.h("div", { class: "ed-layer ed-bands" });
  const marks = ui.h("div", { class: "ed-layer ed-marks", "aria-hidden": "true" });
  const layer = ui.h("div", { class: "ed-layer ed-text", "aria-hidden": "true" });
  const ta = ui.h("textarea", {
    class: "ed-input",
    wrap: "off",
    spellcheck: "false",
    autocomplete: "off",
    autocapitalize: "off",
    autocorrect: "off",
    "aria-label": "Script source",
    "aria-multiline": "true",
  });
  const probe = ui.h("span", { class: "ed-probe", "aria-hidden": "true" }, "0".repeat(64));
  const view = ui.h("div", { class: "ed-view" }, bands, marks, layer, ta, probe);
  const body = ui.h("div", { class: "ed-body" }, files.el, gutter, view);
  const emptySlot = ui.h("div", { class: "ed-empty" });
  root.append(bar, strip, findBar, gotoBar, body, emptySlot);
  findBar.hidden = gotoBar.hidden = true;

  // ---- Buffer helpers.
  function setBuffer(value) {
    text = value;
    lines = text.split("\n");
    starts = new Int32Array(lines.length);
    for (let i = 1, at = 0; i < lines.length; i++) starts[i] = at += lines[i - 1].length + 1;
    version++;
    root.style.setProperty("--ed-digits", String(Math.max(3, String(lines.length).length)));
    if (find.open && find.query) computeMatches(false);
  }
  const lineOf = (offset) => {
    let a = 0,
      b = starts.length - 1;
    while (a < b) {
      const m = (a + b + 1) >> 1;
      if (starts[m] <= offset) a = m;
      else b = m - 1;
    }
    return a;
  };
  function lineHtml(s) {
    if (large) return escapeHtml(s);
    let v = htmlCache.get(s);
    if (v === undefined) {
      if (htmlCache.size > 6000) htmlCache.clear();
      htmlCache.set(s, (v = python ? highlightPython(s) : highlightLine(s)));
    }
    return v;
  }
  let charW = 0;
  const charWidth = () => (charW ||= probe.getBoundingClientRect().width / 64 || 7.2);
  const columnX = (line, col) => {
    let x = 0;
    const s = lines[line] ?? "";
    for (let i = 0; i < col && i < s.length; i++) x = s[i] === "\t" ? (Math.floor(x / 4) + 1) * 4 : x + 1;
    return x * charWidth();
  };

  // ---- Painting the visible window.
  function paint(force = false) {
    if (!visible || body.hidden) return;
    const top = ta.scrollTop,
      left = ta.scrollLeft,
      height = ta.clientHeight;
    const first = Math.max(0, Math.floor((top - PAD_Y) / LH) - OVERSCAN);
    const last = Math.min(lines.length - 1, Math.ceil((top + height) / LH) + OVERSCAN);
    const findKey = find.open
      ? `${find.query}|${find.caseSensitive}|${find.current}|${find.matches.length}`
      : "";
    const errKey = errorsKey;
    if (
      force ||
      first !== painted.first ||
      last !== painted.last ||
      version !== painted.version ||
      findKey !== painted.findKey ||
      errKey !== painted.errKey
    ) {
      painted = { first, last, version, findKey, errKey };
      let html = "",
        gut = "",
        mk = "";
      const anyMarks = find.open && find.matches.length;
      let m = anyMarks ? firstMatchFrom(starts[first]) : -1;
      for (let i = first; i <= last; i++) {
        const err = errors.get(i + 1);
        html += `<div class="ed-line">${lineHtml(lines[i])}${err ? `<span class="ed-lens${err.guess ? " is-guess" : ""}">${escapeHtml(err.guess ? `${err.message} (estimated line: ${err.guess})` : err.message)}</span>` : ""}</div>`;
        const tip =
          err &&
          `Line ${i + 1}${err.guess ? ` (estimated: the engine named no line; ${err.guess})` : ""}: ${err.message}`;
        gut += `<div class="ed-ln${err ? " is-error" : ""}${err?.guess ? " is-guess" : ""}${i === caretLine ? " is-current" : ""}"${err ? ` data-tip="${escapeHtml(tip)}"` : ""} data-line="${i}">${err ? '<span class="ed-dot"></span>' : ""}${i + 1}</div>`;
        if (anyMarks) {
          const s = lines[i],
            lineStart = starts[i],
            lineEnd = lineStart + s.length;
          let row = "",
            at = 0;
          const len = find.query.length;
          while (m >= 0 && m < find.matches.length && find.matches[m] < lineEnd + 1) {
            const off = find.matches[m] - lineStart;
            if (off >= 0 && off <= s.length) {
              row +=
                escapeHtml(s.slice(at, off)) +
                `<mark${m === find.current ? ' class="is-current"' : ""}>${escapeHtml(s.slice(off, off + len)) || " "}</mark>`;
              at = Math.min(s.length, off + len);
            }
            m++;
          }
          mk += `<div class="ed-line">${row}${escapeHtml(s.slice(at))}</div>`;
        }
      }
      layer.innerHTML = html;
      gutterInner.innerHTML = gut;
      marks.innerHTML = mk;
      paintBands();
    }
    // The browser snaps scroll offsets to device pixels; snap the layers the same way so the
    // highlighted text sits exactly under the textarea's glyphs at fractional zoom levels.
    const dpr = window.devicePixelRatio || 1;
    const sy = Math.round(top * dpr) / dpr,
      sx = Math.round(left * dpr) / dpr;
    const y = PAD_Y + first * LH - sy;
    layer.style.transform = marks.style.transform = `translate(${PAD_X - sx}px, ${y}px)`;
    gutterInner.style.transform = `translateY(${y}px)`;
    bands.style.transform = `translateY(${PAD_Y - sy}px)`;
  }
  function paintBands() {
    let html = `<div class="ed-band is-current" style="top:${caretLine * LH}px"></div>`;
    for (const [line] of errors)
      if (line - 1 >= painted.first && line - 1 <= painted.last)
        html += `<div class="ed-band is-error" style="top:${(line - 1) * LH}px"></div>`;
    bands.innerHTML = html;
  }
  function firstMatchFrom(offset) {
    let a = 0,
      b = find.matches.length;
    while (a < b) {
      const mid = (a + b) >> 1;
      if (find.matches[mid] < offset) a = mid + 1;
      else b = mid;
    }
    return a;
  }

  // ---- Caret.
  function updateCaret() {
    const at = ta.selectionDirection === "backward" ? ta.selectionStart : ta.selectionEnd;
    const line = lineOf(at);
    const col = at - starts[line];
    if (line !== caretLine) {
      const old = gutterInner.querySelector(".ed-ln.is-current");
      old?.classList.remove("is-current");
      gutterInner.querySelector(`.ed-ln[data-line="${line}"]`)?.classList.add("is-current");
      caretLine = line;
      paintBands();
    }
    caretCol = col;
    paintPos();
  }
  function paintPos() {
    const sel = Math.abs(ta.selectionEnd - ta.selectionStart);
    posEl.textContent = `Ln ${ui.formatInt(caretLine + 1)}, Col ${caretCol + 1}${sel ? ` (${ui.formatInt(sel)} selected)` : ""} · ${ui.formatInt(lines.length)} lines`;
  }
  /** Scroll so a line is in view; centre it when it is off screen. */
  function revealLine(line, col = 0, center = true) {
    const y = PAD_Y + line * LH,
      h = ta.clientHeight;
    if (center || y < ta.scrollTop || y + LH > ta.scrollTop + h) ta.scrollTop = Math.max(0, y - (h - LH) / 2);
    const x = PAD_X + columnX(line, col),
      w = ta.clientWidth;
    if (x < ta.scrollLeft + PAD_X) ta.scrollLeft = Math.max(0, x - PAD_X - 40);
    else if (x > ta.scrollLeft + w - 40) ta.scrollLeft = x - w + 80;
    paint();
  }
  function selectRange(a, b, focus = true) {
    if (focus) ta.focus({ preventScroll: true });
    ta.setSelectionRange(a, b);
    updateCaret();
    revealLine(lineOf(a), a - starts[lineOf(a)], false);
  }
  function gotoLine(n) {
    if (!Number.isFinite(n) || n < 1) {
      gotoHint.textContent = `Enter 1 to ${ui.formatInt(lines.length)}`;
      return;
    }
    const line = Math.min(lines.length, Math.floor(n)) - 1;
    closeBars();
    ta.focus({ preventScroll: true });
    ta.setSelectionRange(starts[line], starts[line]);
    updateCaret();
    revealLine(line, 0, true);
  }

  // ---- Find.
  function computeMatches(jump) {
    const q = find.query;
    find.matches = [];
    if (q) {
      const hay = find.caseSensitive ? text : text.toLowerCase(),
        needle = find.caseSensitive ? q : q.toLowerCase();
      for (
        let k = hay.indexOf(needle);
        k >= 0 && find.matches.length < MAX_MATCHES;
        k = hay.indexOf(needle, k + needle.length)
      )
        find.matches.push(k);
    }
    if (jump) {
      find.current = find.matches.length
        ? firstMatchFrom(Math.min(ta.selectionStart, ta.selectionEnd)) % find.matches.length
        : -1;
      if (find.current >= 0) showMatch(false);
    } else if (find.current >= find.matches.length) find.current = find.matches.length - 1;
    paintFindCount();
    paint();
  }
  function paintFindCount() {
    const n = find.matches.length;
    findField.update({
      count: !find.query
        ? null
        : n
          ? `${ui.formatInt(find.current + 1)} of ${ui.formatInt(n)}${n >= MAX_MATCHES ? "+" : ""}`
          : "No results",
    });
    prevBtn.update({ disabled: !n });
    nextBtn.update({ disabled: !n });
  }
  function stepMatch(dir) {
    const n = find.matches.length;
    if (!n) return;
    find.current = find.current < 0 ? (dir > 0 ? 0 : n - 1) : (find.current + dir + n) % n;
    showMatch(false);
    paintFindCount();
  }
  function showMatch(focus) {
    const a = find.matches[find.current];
    selectRange(a, a + find.query.length, focus);
    revealLine(lineOf(a), a - starts[lineOf(a)], true);
  }
  function openFind() {
    if (!canEdit()) return;
    gotoBar.hidden = true;
    findBar.hidden = false;
    find.open = true;
    const sel = text.slice(ta.selectionStart, ta.selectionEnd);
    if (sel && !sel.includes("\n") && sel.length < 200) {
      findField.update({ value: sel });
      find.query = sel;
    }
    findField.focus();
    findField.input.select();
    computeMatches(false);
    layoutChanged();
  }
  function openGoto() {
    if (!canEdit()) return;
    findBar.hidden = true;
    find.open = false;
    gotoBar.hidden = false;
    gotoHint.textContent = `1 to ${ui.formatInt(lines.length)}`;
    gotoField.update({ value: String(caretLine + 1) });
    gotoField.focus();
    gotoField.select();
    layoutChanged();
  }
  function closeBars() {
    const wasOpen = !findBar.hidden || !gotoBar.hidden;
    findBar.hidden = gotoBar.hidden = true;
    find.open = false;
    layoutChanged();
    if (wasOpen) ta.focus({ preventScroll: true });
  }
  const canEdit = () => !body.hidden;

  // ---- Errors from the engine.
  function computeErrors(s) {
    const next = new Map();
    const path = s.script?.path;
    if (path && path === files.root() && s.model.status === "error") {
      const ref = errorRef(
        [{ kind: "log", level: "error", text: [s.model.error, s.model.log].filter(Boolean).join("\n") }],
        path,
      );
      if (ref && samePath(ref.path, path)) next.set(ref.line, { message: ref.message, from: "model" });
    }
    if (path && samePath(s.run.path, files.root()) && TERMINAL.includes(s.run.status)) {
      // The engine's structured error event names the line; older engines only print it in the trace.
      const loc = s.run.errorLocation;
      for (const frame of loc?.frames ?? [])
        if (samePath(frame.file, path)) next.set(frame.line, { message: loc.message, from: "run" });
      const ref = loc?.line
        ? { path: loc.file ?? path, line: loc.line, message: loc.message }
        : errorRef(s.run.lines, path);
      if (ref && samePath(ref.path, path) && !next.has(ref.line))
        next.set(ref.line, { message: ref.message, from: "run" });
      else if (!ref && path === files.root() && s.run.status === "failed") {
        // The engine named no line: estimate one from the message, and say so.
        const message = firstError(s.run.lines) ?? s.run.error;
        const guess = guessLine(s.source.data?.text, message);
        if (guess && !next.has(guess.line)) next.set(guess.line, { message, from: "run", guess: guess.why });
      }
    }
    if (path && path === files.root() && s.model.status === "error" && !next.size) {
      const message = s.model.error;
      const guess = guessLine(s.source.data?.text, message);
      if (guess) next.set(guess.line, { message, from: "model", guess: guess.why });
    }
    const key = JSON.stringify([...next]);
    if (key === errorsKey) return;
    errors = next;
    errorsKey = key;
    savedAtErrors = s.source.data?.text ?? null;
    paint(true);
    paintStrip(s);
    maybeReveal();
  }
  let savedAtErrors = null;
  function maybeReveal() {
    if (!visible || !errors.size || revealedKey === errorsKey || body.hidden) return;
    revealedKey = errorsKey;
    const line = Math.min(...errors.keys()) - 1;
    if (line >= lines.length) return;
    ta.setSelectionRange(starts[line], starts[line]);
    updateCaret();
    revealLine(line, 0, true);
    body.classList.remove("is-flash");
    void body.offsetWidth;
    body.classList.add("is-flash");
  }

  // ---- Strip: errors, unsaved edits, save problems, read-only.
  let stripSig = null;
  function paintStrip(s) {
    const items = [];
    if (errors.size) {
      const [line, e] = [...errors].sort((a, b) => a[0] - b[0])[0];
      const stale = s.edit.dirty || (savedAtErrors != null && s.source.data?.text !== savedAtErrors);
      items.push(
        ui.h(
          "div",
          { class: "ed-note is-error" },
          ui.icon("error"),
          ui.h(
            "span",
            { class: "ed-note-text" },
            ui.h("b", null, e.guess ? `Line ${line} (estimated): ` : `Line ${line}: `),
            e.message,
            ui.h(
              "span",
              { class: "ed-note-muted" },
              e.guess ? ` · the engine named no line; this is the ${e.guess}` : "",
              e.from === "model" ? " · while building the model" : " · from the last run",
              stale ? " · the script changed since" : "",
            ),
          ),
          ui.createButton({
            label: `Go to line ${line}`,
            size: "sm",
            variant: "quiet",
            onClick: () => gotoLine(line),
          }).el,
        ),
      );
    }
    if (large) {
      items.push(
        ui.h(
          "div",
          { class: "ed-note" },
          ui.icon("info"),
          ui.h(
            "span",
            { class: "ed-note-text" },
            `This script is ${ui.formatBytes(text.length)} and ${ui.formatInt(lines.length)} lines, so it opens read-only without highlighting (the limit is ${ui.formatBytes(LARGE_CHARS)} or ${ui.formatInt(LARGE_LINES)} lines).`,
          ),
        ),
      );
    }
    if (s.edit.unsupported) {
      items.push(
        ui.h(
          "div",
          { class: "ed-note is-warning" },
          ui.icon("warning"),
          ui.h(
            "span",
            { class: "ed-note-text" },
            ui.h("b", null, "This engine cannot save scripts. "),
            "Your edits stay in this tab until you open another script, but Run uses the file on disk.",
          ),
          ui.createButton({
            label: "Copy script",
            icon: "copy",
            size: "sm",
            variant: "quiet",
            onClick: () => ui.copyText(ta.value),
          }).el,
        ),
      );
    } else if (s.edit.error) {
      items.push(
        ui.h(
          "div",
          { class: "ed-note is-error" },
          ui.icon("error"),
          ui.h("span", { class: "ed-note-text" }, ui.h("b", null, "Could not save: "), s.edit.error),
        ),
      );
    } else if (s.edit.dirty) {
      items.push(
        ui.h(
          "div",
          { class: "ed-note is-warning" },
          ui.icon("warning"),
          ui.h(
            "span",
            { class: "ed-note-text" },
            isLive(s)
              ? "Unsaved edits. The running analysis uses the file as it was saved."
              : "Run (Ctrl+Enter) saves your edits before starting the analysis.",
          ),
        ),
      );
    }
    const sig = items.map((x) => x.textContent).join("|");
    if (sig === stripSig) return;
    stripSig = sig;
    strip.replaceChildren(...items);
    strip.hidden = !items.length;
    layoutChanged();
  }

  // ---- Actions.
  async function save() {
    const s = app.getState();
    if (!s.script || !s.edit.dirty || s.edit.saving) return !s.edit.dirty;
    await app.saveSource();
    return !app.getState().edit.dirty;
  }
  async function saveAndRun() {
    if (!(await save())) return;
    const s = app.getState();
    const id = isLive(s) ? "app.rerun" : "app.run";
    if (s.commands.has(id)) app.runCommand(id);
    else if (!isLive(s)) app.run();
  }
  function revert() {
    const original = app.getState().source.data?.text;
    if (original == null || original === ta.value) return;
    const top = ta.scrollTop,
      caret = ta.selectionStart;
    ta.focus({ preventScroll: true });
    ta.select();
    // insertText keeps the native undo stack, so Ctrl+Z brings the edits back.
    if (!document.execCommand("insertText", false, original)) {
      ta.value = original;
      onInput();
    }
    const at = Math.min(caret, original.length);
    ta.setSelectionRange(at, at);
    ta.scrollTop = top;
    updateCaret();
    paint();
  }
  function insert(str) {
    if (!document.execCommand("insertText", false, str))
      (ta.setRangeText(str, ta.selectionStart, ta.selectionEnd, "end"), onInput());
  }
  function showEditor() {
    app.runCommand("focus.editor");
  }

  // ---- Events.
  function onInput() {
    setBuffer(ta.value);
    app.editSource(text);
    updateCaret();
    paint();
  }
  listen(ta, "input", onInput);
  listen(ta, "scroll", () => paint());
  listen(ta, "keyup", updateCaret);
  listen(ta, "mouseup", updateCaret);
  listen(ta, "focus", updateCaret);
  listen(ta, "select", updateCaret);
  const onSelectionChange = () => {
    if (document.activeElement === ta) updateCaret();
  };
  document.addEventListener("selectionchange", onSelectionChange);
  cleanups.push(() => document.removeEventListener("selectionchange", onSelectionChange));
  listen(ta, "keydown", (e) => {
    if (e.isComposing || ta.readOnly) return;
    if (e.key === "Tab" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (escapeTab) {
        escapeTab = false;
        return;
      }
      e.preventDefault();
      if (e.shiftKey) return outdent();
      insert(indentUnit);
    } else if (e.key === "Enter" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey) {
      const line = lines[lineOf(ta.selectionStart)] ?? "";
      const indent = /^[ \t]*/.exec(line)[0];
      if (!indent) return;
      e.preventDefault();
      insert("\n" + indent);
    } else if (e.key === "Escape") {
      escapeTab = true;
    } else escapeTab = false;
  });
  function outdent() {
    const line = lineOf(ta.selectionStart),
      s = lines[line];
    const cut = s.startsWith("\t") ? 1 : (/^ {1,4}/.exec(s)?.[0].length ?? 0);
    if (!cut) return;
    const caret = ta.selectionStart;
    ta.setSelectionRange(starts[line], starts[line] + cut);
    insert("");
    const at = Math.max(starts[line], caret - cut);
    ta.setSelectionRange(at, at);
  }
  listen(
    gutter,
    "wheel",
    (e) => {
      ta.scrollTop += e.deltaY;
      ta.scrollLeft += e.deltaX;
      e.preventDefault();
    },
    { passive: false },
  );
  listen(gutter, "mousedown", (e) => {
    const ln = (e.target as Element).closest<HTMLElement>(".ed-ln");
    if (!ln) return;
    e.preventDefault();
    const line = Number(ln.dataset.line);
    selectRange(starts[line], line + 1 < lines.length ? starts[line + 1] : text.length);
  });
  // Shortcuts local to the editor panel (the shell owns the global ones).
  listen(root, "keydown", (e) => {
    if (ui.matchShortcut(e, "Mod+F")) {
      e.preventDefault();
      e.stopPropagation();
      openFind();
    } else if (ui.matchShortcut(e, "Mod+G")) {
      e.preventDefault();
      e.stopPropagation();
      openGoto();
    } else if (e.key === "F8" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      e.stopPropagation();
      nextError(e.shiftKey ? -1 : 1);
    } else if (e.key === "Escape" && (!findBar.hidden || !gotoBar.hidden) && e.target !== ta) {
      e.preventDefault();
      e.stopPropagation();
      closeBars();
    }
  });
  function nextError(dir = 1) {
    const list = [...errors.keys()].sort((a, b) => a - b);
    if (!list.length) return;
    const cur = caretLine + 1;
    const target =
      dir > 0
        ? (list.find((l) => l > cur) ?? list[0])
        : ([...list].reverse().find((l) => l < cur) ?? list.at(-1));
    gotoLine(target);
  }

  // Visibility: the dock hides inactive tabs; reveal engine errors when the editor is shown.
  let layoutQueued = false;
  function layoutChanged() {
    if (layoutQueued) return;
    layoutQueued = true;
    requestAnimationFrame(() => {
      layoutQueued = false;
      paint(true);
    });
  }
  const ro = new ResizeObserver(() => {
    const now = root.clientHeight > 0 && root.clientWidth > 0;
    const shown = now && !visible;
    visible = now;
    charW = 0;
    if (visible) paint(true);
    if (shown) maybeReveal();
  });
  ro.observe(root);
  cleanups.push(() => ro.disconnect());

  // ---- State.
  function paintChrome(s) {
    const script = s.script,
      src = s.source;
    nameEl.textContent = script?.name ?? "No script";
    pathEl.replaceChildren(ui.h("bdi", null, script?.group ? script.group + "/" : ""));
    pathEl.title = script?.path ?? "";
    dirtyTag.el.hidden = !s.edit.dirty;
    roTag.el.hidden = !large || src.status !== "ready";
    const ready = !!script && src.status === "ready";
    for (const b of [findBtn, gotoBtn]) b.update({ disabled: !ready });
    revertBtn.update({ disabled: !!s.metaError || !ready || !s.edit.dirty });
    saveBtn.update({
      disabled: !!s.metaError || !ready || !s.edit.dirty || s.edit.unsupported,
      busy: s.edit.saving,
      title: s.edit.unsupported ? "This engine cannot save scripts" : "Save the script to disk",
    });
    saveRunBtn.update({
      disabled: !!s.metaError || !ready || !s.edit.dirty || s.edit.unsupported || s.edit.saving,
      label: isLive(s) ? "Save and rerun" : "Save and run",
    });
    saveRunBtn.el.hidden = (!s.edit.dirty && !s.edit.saving) || s.edit.unsupported;
    posEl.hidden = !ready;
    let empty = null;
    if (!script)
      empty = {
        icon: "file-code",
        title: "No script open",
        help: "Open a Tcl or Python script to read and edit it here.",
        action: s.metaError
          ? undefined
          : {
              label: "Open script…",
              icon: "folder-open",
              shortcut: "Mod+O",
              onClick: () => app.runCommand("app.open"),
            },
      };
    else if (src.status === "error" && src.unsupported)
      empty = {
        icon: "unavailable",
        tone: "unavailable",
        title: "Reading scripts is not available with this engine",
        help: src.error,
      };
    else if (src.status === "error")
      empty = {
        icon: "error",
        tone: "failed",
        title: `Could not read ${script.name}`,
        help: src.error,
        action: s.metaError
          ? undefined
          : { label: "Try again", icon: "rerun", onClick: () => app.openScript(script.path) },
      };
    else if (src.status !== "ready") empty = "loading";
    emptySlot.replaceChildren(
      empty === "loading"
        ? ui.createSkeleton({ rows: 8, columns: [0.06, 0.5, 0.2], rowHeight: LH }).el
        : empty
          ? ui.createEmptyState({ compact: true, ...empty }).el
          : "",
    );
    emptySlot.hidden = !empty;
    emptySlot.classList.toggle("is-loading", empty === "loading");
    body.hidden = !!empty;
    if (empty && !findBar.hidden) closeBars();
  }

  cleanups.push(
    watch(
      app,
      (s) => [s.script, s.source, s.edit],
      (s) => {
        const src = s.source;
        paintChrome(s);
        if (src.status === "ready" && (src.data !== sourceRef || s.edit.text !== ta.value)) {
          const fresh = s.script?.path !== loadedPath;
          if (s.edit.text !== ta.value) {
            // A new file, or a change made outside the textarea.
            large =
              s.edit.text.length > LARGE_CHARS ||
              s.edit.text.split("\n", LARGE_LINES + 1).length > LARGE_LINES;
            ta.readOnly = large;
            ta.value = s.edit.text;
            setBuffer(s.edit.text);
            const tabs = (s.edit.text.match(/^\t/gm) ?? []).length,
              spaces = (s.edit.text.match(/^ {2,}/gm) ?? []).length;
            indentUnit =
              tabs > spaces
                ? "\t"
                : /^ {2}(?! )/m.test(s.edit.text) && !/^ {4}/m.test(s.edit.text)
                  ? "  "
                  : "    ";
            if (fresh) {
              ta.scrollTop = 0;
              ta.scrollLeft = 0;
              ta.setSelectionRange(0, 0);
              caretLine = -1;
            }
          }
          python = s.script?.language === "python" || /\.py$/i.test(s.script?.path);
          if (fresh) htmlCache.clear();
          loadedPath = s.script?.path ?? null;
          sourceRef = src.data;
          updateCaret();
          paint(true);
        }
        if (src.status !== "ready") {
          loadedPath = null;
          sourceRef = null;
        }
        paintChrome(s);
        paintStrip(s);
      },
    ),
  );
  // Requests belong to the entry script even while the editor shows an included file.
  // Wait for the requested buffer, and discard jumps superseded during a file read.
  const initialReveal = shared.getState().edit.reveal;
  let pendingReveal = null;
  function revealWhenReady() {
    const target = pendingReveal;
    if (!target) return;
    const s = app.getState();
    if (s.script?.path !== target.path) {
      pendingReveal = null;
      return;
    }
    if (s.source.status === "loading") return;
    pendingReveal = null;
    if (s.source.status !== "ready") return;
    requestAnimationFrame(() => {
      if (shared.getState().edit.reveal !== target.request || loadedPath !== target.path || body.hidden)
        return;
      const { line: savedLine, column } = target.request;
      let line = savedLine;
      if (target.request.path) {
        // A local edit may have moved the definition. Only follow an unambiguous match.
        const original = s.source.data.text.split("\n")[savedLine - 1];
        if (original === undefined || lines[savedLine - 1] !== original) {
          const match = original?.trim() ? lines.indexOf(original) : -1;
          if (match < 0 || lines.lastIndexOf(original) !== match) {
            ui.showToast({
              tone: "info",
              title: "Definition line has changed",
              message: "The model refers to line " + savedLine + " of the saved file.",
            });
            return;
          }
          line = match + 1;
        }
      }
      gotoLine(line);
      if (column > 0) {
        const offset = starts[Math.min(lines.length, line) - 1] + column - 1;
        ta.setSelectionRange(offset, offset);
        updateCaret();
      }
    });
  }
  cleanups.push(
    app.select((s) => s.source, revealWhenReady),
    shared.select(
      (s) => s.edit.reveal,
      (request, state) => {
        pendingReveal = null;
        if (!request || request === initialReveal || !state.script) return;
        showEditor();
        const path = request.path ?? state.script.path;
        pendingReveal = { path, request };
        void files.open(path);
        revealWhenReady();
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [
        s.run.lines,
        s.run.status,
        s.run.path,
        s.run.errorLocation,
        s.model.status,
        s.model.error,
        s.script,
        s.source.status,
      ],
      (s) => {
        if (isLive(s)) return;
        computeErrors(s);
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [isLive(s), s.metaError],
      (s) => {
        paintChrome(s);
        paintStrip(s);
      },
    ),
  );

  // ---- Commands.
  const editorShown = (fn) => () => {
    showEditor();
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        ta.focus();
        fn();
      }),
    );
  };
  const ready = (s) => !!s.script && s.source.status === "ready";
  const commands = [
    {
      id: "editor.show-run-error",
      title: "Show the script error in its source file",
      group: "Editor",
      enabled: (s) => !s.metaError && !!s.run.errorLocation,
      run: () => {
        showEditor();
        return files.revealError();
      },
    },
    { id: "editor.save-includes", title: "Save edited include files", group: "Editor", run: files.saveAll },
    {
      id: "editor.discard-includes",
      title: "Discard edited include files",
      group: "Editor",
      run: files.discard,
    },
    {
      id: "editor.save",
      title: "Save script",
      group: "Editor",
      shortcut: "Mod+S",
      enabled: (s) => !s.metaError && !!s.script,
      run: editorShown(save),
    },
    {
      id: "editor.save-and-run",
      title: "Save script and run",
      group: "Editor",
      enabled: (s) => !s.metaError && ready(s) && s.edit.dirty,
      run: editorShown(saveAndRun),
    },
    {
      id: "editor.revert",
      title: "Revert script to the saved file",
      group: "Editor",
      enabled: (s) => !s.metaError && ready(s) && s.edit.dirty,
      run: editorShown(revert),
    },
    {
      id: "editor.find",
      title: "Find in script",
      group: "Editor",
      enabled: ready,
      run: editorShown(openFind),
    },
    {
      id: "editor.goto-line",
      title: "Go to line in script…",
      group: "Editor",
      enabled: ready,
      run: editorShown(openGoto),
    },
    {
      id: "editor.next-error",
      title: "Go to the next engine error in the script",
      group: "Editor",
      shortcut: "F8",
      enabled: () => errors.size > 0,
      run: editorShown(() => nextError(1)),
    },
  ];
  for (const c of commands) cleanups.push(app.registerCommand(c));

  return () => {
    cleanups.forEach((fn) => fn());
    root.replaceChildren();
  };
}

/** Script tab: a dot while the buffer has unsaved edits. */
const badge = (s) => (s.edit.dirty || s.edit.dirtyFiles?.length ? { tone: "info" } : null);

export default {
  id: "editor",
  panels: [{ title: "Script", slot: "bottom", mount, badge }],
} satisfies Feature;
