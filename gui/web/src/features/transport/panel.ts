// Transport panel: the control row and the run timeline under the viewport.
// Structure (segments, ticks, buffered ranges, enabled states) repaints on run and view
// changes. The playhead path only moves the handle and rewrites two text nodes.

import * as ui from "../../ui/index.js";
import { isLive } from "../../state/app.js";
import { analysisStages, stageAt } from "../../state/adaptive.js";
import { buildAxis, frameAt, bufferedRanges, FALLBACK_FPS } from "./axis.js";
import { SPEEDS, COMPONENTS, hasFrames, togglePlay, goEnd, isAdvancing } from "./actions.js";
import { BUFFER_HIDE_MS, PLAYHEAD_BUFFER_SHOW_MS } from "../../tuning.js";

const speedOptions = SPEEDS.map((v) => ({
  value: v,
  label: `${v}×`,
  detail: v === 1 ? "real time" : undefined,
}));

/** Subscribe to a tuple of values; repaint when any member changes (Object.is). */
function watch(app, select, paint) {
  let prev;
  return app.select(
    (s) => {
      const next = select(s);
      if (!prev || next.length !== prev.length || next.some((v, i) => !Object.is(v, prev[i]))) prev = next;
      return prev;
    },
    (_, s) => paint(s),
  );
}

export function mountTransport(root, app) {
  const d = ui.disposer();
  root.classList.add("tr");

  // ── Controls ────────────────────────────────────────────────────────────────────────
  const first = ui.createIconButton({
    icon: "skip-start",
    label: "First frame",
    shortcut: "Home",
    onClick: () => app.runCommand("playback.first"),
  });
  const prev = ui.createIconButton({
    icon: "step-back",
    label: "Previous frame (Shift: 10)",
    shortcut: "ArrowLeft",
    onClick: (e) => app.step(e.shiftKey ? -10 : -1),
  });
  const play = ui.createIconButton({
    icon: "play",
    label: "Play",
    shortcut: "Space",
    onClick: () => togglePlay(app),
  });
  const next = ui.createIconButton({
    icon: "step-forward",
    label: "Next frame (Shift: 10)",
    shortcut: "ArrowRight",
    onClick: (e) => app.step(e.shiftKey ? 10 : 1),
  });
  const last = ui.createIconButton({
    icon: "skip-end",
    label: "Last frame",
    shortcut: "End",
    onClick: () => goEnd(app),
  });
  const loop = ui.createIconButton({
    icon: "loop",
    label: "Loop playback",
    shortcut: "L",
    pressed: false,
    onClick: () => app.setLoop(!app.getState().playback.loop),
  });

  const tKey = ui.h("span", { class: "tr-key" }, "t");
  const tVal = ui.h("b", { class: "tr-val" }, "–");
  const tUnit = ui.h("span", { class: "tr-unit" });
  const fVal = ui.h("b", { class: "tr-val" }, "–");
  const fTotal = ui.h("span", { class: "tr-unit" });
  const spin = ui.h(
    "span",
    { class: "tr-buffering", "aria-hidden": "true" },
    ui.createSpinner({ size: 12 }).el,
  );
  const timeOut = ui.h("span", { class: "tr-readout tr-readout--time" }, tKey, tVal, tUnit);
  const frameOut = ui.h(
    "span",
    { class: "tr-readout tr-readout--frame" },
    ui.h("span", { class: "tr-key" }, "frame"),
    fVal,
    fTotal,
    spin,
  );

  ui.setTip(frameOut, "Frame shown, of the frames computed so far");

  const speed = ui.createSelect({
    options: speedOptions,
    value: 1,
    width: 64,
    size: "md",
    label: "Playback speed",
    title: `Playback speed as a multiple of analysis time. Where time does not advance (static steps), frames play at ${FALLBACK_FPS} per second × speed.`,
    onChange: (v) => app.setSpeed(v),
  });
  const follow = ui.createSwitch({
    label: "Follow live",
    title: "Keep showing the newest frame while the run computes",
    onChange: (on) => (on ? app.followLive() : app.pause()),
  });
  const modeChip = ui.createButton({
    label: "Mode",
    icon: "x",
    variant: "quiet",
    size: "md",
    title: "A mode shape is shown instead of run results. Click to go back to the run.",
    onClick: () => app.setActiveMode(null),
  });

  // Analysis stages: modal results and each analyze call. Picking one jumps to its start.
  const stage = ui.createSelect({
    options: [],
    value: "",
    width: 150,
    size: "md",
    label: "Analysis stage",
    title: "Jump to an analysis stage: modal shapes or an analyze call",
    onChange: (id) => selectStage(id),
  });
  stage.el.dataset.stagePicker = "";
  function selectStage(id) {
    const target = analysisStages(app.getState()).find((x) => x.id === id);
    if (!target) return;
    if (target.kind === "modal") {
      if (app.getState().modes.active == null) app.setActiveMode(1);
      return;
    }
    if (app.getState().modes.active != null) app.setActiveMode(null);
    if (
      target.firstFrame != null &&
      target.firstFrame >= app.getState().run.firstFrame &&
      target.firstFrame < app.getState().run.count &&
      target.endFrame > target.firstFrame
    )
      app.seekFrame(target.firstFrame);
  }

  const component = ui.createSelect({
    options: COMPONENTS.map((c) => (c.type ? c : { value: c.value, label: c.label, detail: c.detail })),
    value: "magnitude",
    width: 88,
    label: "Result component",
    title: "Result component to colour by",
    onChange: (v) =>
      app.setView({
        rotationComponent: /^r[xyz]$/.test(v) ? v : null,
        colorBy: /^r/.test(v) ? "magnitude" : v,
        colorMode: "result",
        viewportScalar: null,
      }),
  });
  const resultMode = ui.createSelect({
    label: "Result mode",
    title:
      "Step shows results at the playhead frame. Envelope shows each value's peak over the whole run, so the playhead does not change it.",
    value: "step",
    width: 90,
    options: [
      { value: "step", label: "Step", detail: "at playhead" },
      { value: "envelope", label: "Envelope", detail: "whole run" },
    ],
    onChange: (mode) => app.setResultMode(mode),
  });
  const scale = ui.createNumberField({
    value: 1,
    min: 0,
    step: 0.1,
    prefix: "Scale",
    width: 104,
    label: "Deformation scale",
    format: (v) => ui.formatNumber(v, { digits: app.getState().view.digits }),
    onInput: (v) => app.setView({ deformation: { mode: "custom", value: v } }),
    onChange: (v) => {
      app.setView({ deformation: { mode: "custom", value: v } });
      scale.update({ step: stepFor(v) });
    },
  });
  ui.setTip(scale.el, "Deformation scale: type a value or drag sideways to scrub");
  const scaleMenu = ui.createMenu({ onSelect: (it) => app.runCommand(it.id) });
  const scaleMore = ui.createIconButton({
    icon: "chevron-down",
    label: "Deformation scale presets",
    size: "md",
    onClick: () => {
      const mode = app.getState().view.deformation.mode;
      scaleMenu.update({
        items: [
          {
            id: "view.scale.auto",
            label: "Auto",
            checked: mode === "auto",
            detail: "7% of the model size at the peak",
          },
          { id: "view.scale.true", label: "True scale", checked: mode === "true", detail: "×1" },
          { type: "separator" },
          { id: "view.scale.double", label: "Double", detail: "×2" },
          { id: "view.scale.half", label: "Halve", detail: "÷2" },
        ],
      });
      scaleMenu.open(scaleMore.el, "bottom-end");
    },
  });
  const gravity = ui.createToggleButton({
    label: "Δu",
    pressed: true,
    title:
      "Relative displacement. Subtract the final static displacement to show movement during the transient analysis.",
    onChange: (subtractGravity) => app.setView({ deformation: { subtractGravity } }),
  });
  let displayedScale: number | undefined;
  function paintScale(field, mode) {
    if (document.activeElement === scale.input || scale.el.classList.contains("is-scrubbing")) return;
    const value = mode === "custom" ? app.getState().view.deformation.value : field.scale;
    scale.update({ value, unit: mode === "auto" ? "auto" : undefined, step: stepFor(value) });
    displayedScale = value;
  }
  function paintGravity(field) {
    const disabled = field.gravityFrame == null;
    if (gravity.el.disabled !== disabled) gravity.update({ disabled });
  }
  const rangeOptions = (narrow) => [
    { value: "frame", label: narrow ? "Frame" : "Range: frame", detail: "this frame's peak" },
    { value: "run", label: narrow ? "Run" : "Range: run", detail: "peak over the run" },
    { value: "custom", label: narrow ? "Typed" : "Range: typed", detail: "a value you type" },
  ];
  const range = ui.createSelect({
    options: rangeOptions(false),
    value: "frame",
    width: 112,
    label: "Legend range",
    title: "Colour legend range: this frame's peak, the run's peak, or a typed maximum",
    onChange: (v) => setRange(v),
  });
  const rangeValue = ui.createNumberField({
    value: 1,
    min: 0,
    step: 0.001,
    prefix: "max",
    width: 96,
    label: "Legend maximum",
    format: (v) => ui.formatNumber(v, { digits: app.getState().view.digits }),
    onChange: (v) => app.setView({ legendRange: { mode: "custom", value: v } }),
  });

  const optional = (node, priority) => ({ node, priority });
  const bar = ui.createToolbar({
    label: "Transport",
    items: [
      optional(first, 1),
      optional(prev, 6),
      play,
      optional(next, 6),
      optional(last, 1),
      optional(loop, 1),
      timeOut,
      frameOut,
      optional(speed, 1),
      optional(follow, 4),
      optional(modeChip, 4),
      optional(stage, 5),
      { type: "spacer" },
      optional(resultMode, 7),
      optional(component, 8),
      optional(ui.h("span", { class: "tr-group" }, scale.el, scaleMore.el, gravity.el), 6),
      optional(ui.h("span", { class: "tr-group" }, range.el, rangeValue.el), 2),
    ],
  });
  bar.el.classList.add("ui-toolbar--flat", "tr-bar");
  first.el.classList.add("tr-edge");
  last.el.classList.add("tr-edge");

  // ── Timeline ────────────────────────────────────────────────────────────────────────
  let axis = buildAxis(app.getState().run, {});
  let width = 0;
  // The axis is this feature's: each analyze call has its own time origin, so the ticks are
  // per segment (buildAxis) and handed to the kit's timeline as custom ticks.
  const timeline = ui.createTimeline({
    start: 0,
    end: 1,
    value: 0,
    label: "Run timeline",
    ticks: [],
    format: (u) => hoverText(u),
    onInput: (u) => scrub(u),
    onChange: (u) => scrub(u),
    onKeyDown: (e) => onTimelineKey(e),
  });
  const emptyText = ui.h("span");
  const empty = ui.h("div", { class: "tr-empty" }, emptyText);
  const tl = ui.h("div", { class: "tr-timeline" }, timeline.el, empty);
  root.append(bar.el, tl);

  function scrub(u) {
    const k = frameAt(axis, u);
    if (k < 0) return;
    if (k !== app.getPlayhead().frame || app.getState().playback.mode !== "paused") app.seekFrame(k);
    if (Number.isFinite(axis.uOf[k])) timeline.setValue(axis.uOf[k]);
  }

  // Keyboard on the focused timeline: frame steps, not axis steps; Space still plays.
  function onTimelineKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return false;
    const s = app.getState();
    let handled = true;
    if (e.key === " ") togglePlay(app);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") app.step(e.shiftKey ? -10 : -1);
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") app.step(e.shiftKey ? 10 : 1);
    else if (e.key === "PageDown") app.step(-10);
    else if (e.key === "PageUp") app.step(10);
    else if (e.key === "Home") {
      if (hasFrames(s)) app.seekFrame(s.run.firstFrame);
    } else if (e.key === "End") goEnd(app);
    else handled = false;
    if (handled) e.stopPropagation();
    return handled;
  }

  // ── Formatting ──────────────────────────────────────────────────────────────────────
  function hoverText(u) {
    if (axis.empty) return "";
    const g = axis.groups.find((x) => u >= x.u0 && u <= x.u1) ?? axis.groups.at(-1);
    if (g.earlier) return "Earlier model: frames not kept";
    if (g.calls.at(-1).status !== "ok" && u > g.uDone + 1e-9 && g.restTitle) {
      const call = g.calls.at(-1);
      return call.status === "live" ? `#${call.call} not computed yet` : `#${call.call} not reached`;
    }
    const k = frameAt(axis, u);
    if (k < 0) return "";
    const address = app.frameAddress(k);
    return address ? `${coordinate(address)} · frame ${address.frame}` : "";
  }

  function coordinate(address) {
    return [
      address?.label ?? "–",
      ...Object.entries(address?.patternFactors ?? {}).map(
        ([id, factor]) =>
          `pattern ${id} λ = ${ui.formatNumber(factor, { digits: app.getState().view.digits })}`,
      ),
    ].join(" · ");
  }

  // ── Playhead: the per-frame path ────────────────────────────────────────────────────
  // During live follow and replay the transport tracks the displayed frame. A paused
  // seek follows the user's target immediately, even while its picture is loading.
  let shownK = -2,
    bufferTimer = null,
    buffering = false,
    spinning = false,
    widthKey = "";
  function displayed(head) {
    const s = app.getState();
    return s.playback.mode !== "paused" && head.buffering && head.shownFrame >= s.run.firstFrame
      ? head.shownFrame
      : head.frame;
  }
  // The coordinate text changes length from frame to frame (step numbers, time digits). Let the
  // readouts only widen within a run, so the controls after them do not shift on every frame.
  function holdWidth(el, key) {
    if (key !== widthKey) {
      widthKey = key;
      tVal.style.minWidth = fVal.style.minWidth = fTotal.style.minWidth = "";
    }
    for (const node of el) {
      const w = node.getBoundingClientRect().width;
      if (w > (parseFloat(node.style.minWidth) || 0)) node.style.minWidth = w + "px";
    }
  }
  function onHead(head) {
    const field = app.screenField();
    paintGravity(field);
    if (field.scale !== displayedScale && app.getState().view.deformation.mode === "auto")
      paintScale(field, "auto");
    const k = displayed(head);
    if (k !== shownK) {
      shownK = k;
      const u = k >= 0 ? axis.uOf[k] : NaN;
      if (Number.isFinite(u)) timeline.setValue(u);
      if (k < 0) {
        tVal.textContent = "–";
        fVal.textContent = "–";
        fTotal.textContent = "";
      } else {
        const address = app.frameAddress(k);
        const current = stageAt(app.getState(), k);
        tKey.textContent = "";
        // Only a unit the user chose; static pseudo-time and step counts have none.
        tUnit.textContent = current?.kind === "transient" && current.unit ? current.unit : "";
        root.dataset.stage = current?.kind ?? "";
        if (current && stage.el.dataset.value !== current.id) {
          stage.el.dataset.value = current.id;
          stage.update({ value: current.id });
        }
        timeOut.title = tVal.textContent = coordinate(address);
        fVal.textContent = address ? ui.formatInt(address.frame) : "–";
        fTotal.textContent = address ? "/ " + ui.formatInt(address.count) : "";
        const s = app.getState();
        holdWidth([tVal, fVal, fTotal], `${s.run.id}|${s.run.firstFrame}|${s.view.digits}|${address?.kind}`);
      }
    }
    // Show the spinner once a frame has been loading for a moment, and keep it a moment after, so
    // playback that keeps buffering shows it steadily instead of flashing it on every frame.
    const waiting = head.buffering || field.bufferingGravity;
    if (waiting !== buffering) {
      buffering = waiting;
      clearTimeout(bufferTimer);
      if (buffering !== spinning)
        bufferTimer = setTimeout(
          () => frameOut.classList.toggle("is-buffering", (spinning = buffering)),
          buffering ? PLAYHEAD_BUFFER_SHOW_MS : BUFFER_HIDE_MS,
        );
    }
  }

  // ── Structure ───────────────────────────────────────────────────────────────────────
  function trackWidth() {
    return Math.max(1, timeline.el.clientWidth - 16);
  }
  function rebuild(s) {
    const live = isLive(s);
    axis = buildAxis(s.run, { live, width: width || trackWidth(), timeUnit: s.view.units.time });

    const segments = [],
      markers = [];
    for (const g of axis.groups) {
      if (g.earlier) {
        segments.push({ start: g.u0, end: g.u1, label: g.label, title: g.title });
        continue;
      }
      const doneW = g.uDone - g.u0,
        restW = g.u1 - g.uDone;
      const status = g.calls.at(-1).status;
      const split = status !== "ok" && restW > 1e-6;
      const labelOnRest = split && restW > doneW * 1.5;
      if (doneW > 1e-6 || !split)
        segments.push({
          start: g.u0,
          end: split ? g.uDone : g.u1,
          tone: g.tone,
          label: labelOnRest ? "" : g.label,
          title: g.title,
        });
      if (split)
        segments.push({
          start: g.uDone,
          end: g.u1,
          label: labelOnRest ? g.label : "",
          title: `${g.restTitle}\n\n${g.title}`,
        });
      if (status === "failed" || status === "stopped")
        markers.push({ at: g.uDone, tone: "failed", label: g.label });
      if (status === "cancelled") markers.push({ at: g.uDone, label: g.label });
    }
    const ticks = [];
    for (const g of axis.groups)
      for (const t of g.ticks) ticks.push({ at: t.u, label: t.label, major: t.major });
    timeline.update({ segments, markers, ticks, liveAt: axis.liveU, buffered: buffered(true) });
    tl.classList.toggle(
      "is-earlier",
      axis.groups.some((g) => g.earlier),
    );
    shownK = -2;

    onHead(app.getPlayhead());
  }
  // Which frames are resident in the cache. frameCache.has reads membership without touching
  // the LRU order; the cache signals changes through subscribeFrameCache (coalesced).
  let cacheKey = "";
  function buffered(force) {
    const stats = app.frameCache.stats();
    const key = `${stats.frames}:${stats.bytes}:${axis.count}:${axis.firstFrame}`;
    if (!force && key === cacheKey) return null;
    cacheKey = key;
    if (axis.empty) return [];
    return bufferedRanges(axis, (k) => app.frameCache.has(k), 2 / (width || trackWidth()));
  }
  let cacheQueued = false;
  d.add(
    app.subscribeFrameCache(() => {
      if (cacheQueued) return;
      cacheQueued = true;
      requestAnimationFrame(() => {
        cacheQueued = false;
        if (axis.empty) return;
        const ranges = buffered(false);
        if (ranges) timeline.update({ buffered: ranges });
      });
    }),
  );

  const ro = new ResizeObserver(() => {
    const w = trackWidth();
    if (Math.abs(w - width) < 1) return;
    const groupsBefore = axis.groups.length;
    width = w;
    if (groupsBefore) rebuild(app.getState());
    const narrow = root.clientWidth < 900;
    if (narrow !== root.classList.contains("is-narrow")) {
      follow.update({ label: narrow ? "Follow" : "Follow live" });
      component.update({ width: narrow ? 76 : 88 });
      scale.update({ prefix: narrow ? "×" : "Scale", width: narrow ? 88 : 104 });
      range.update({ options: rangeOptions(narrow), width: narrow ? 76 : 112 });
    }
    root.classList.toggle("is-narrow", narrow);
    root.classList.toggle("is-tight", root.clientWidth < 720);
  });
  ro.observe(root);
  d.add(() => ro.disconnect());

  // ── Subscriptions ───────────────────────────────────────────────────────────────────
  d.add(
    watch(
      app,
      (s) => [s.run.calls, s.run.count, s.run.firstFrame, s.run.status, s.view.units.time, s.view.digits],
      (s) => {
        rebuild(s);
        paintState(s);
      },
    ),
  );
  d.add(
    watch(
      app,
      (s) => [
        s.script,
        s.run.status,
        s.run.count,
        s.run.firstFrame,
        s.run.calls.length,
        s.playback.mode,
        s.playback.loop,
        s.playback.speed,
        s.modes.active,
        s.modes.list,
        s.view.units.time,
      ],
      paintState,
    ),
  );
  d.add(
    watch(
      app,
      (s) => [
        s.view.resultMode,
        s.view.colorBy,
        s.view.rotationComponent,
        s.fields.manifest,
        s.fields.layouts,
        s.view.deformation,
        s.view.legendRange,
        s.run.peak,
        s.modes.active,
        s.modes.shapes,
        s.run.envelope,
        s.view.units.length,
        s.run.geometry,
        s.model.geometry,
        s.run.count > s.run.firstFrame,
      ],
      paintView,
    ),
  );
  d.add(app.subscribePlayhead(onHead));

  function paintState(s) {
    timeOut.hidden = frameOut.hidden = s.modes.active != null;
    const live = isLive(s),
      frames = s.run.count - s.run.firstFrame;
    const any = frames > 0,
      many = frames > 1;
    first.update({ disabled: !many });
    prev.update({ disabled: !many });
    next.update({ disabled: !many });
    last.update({ disabled: !many });
    const playing = isAdvancing(s);
    play.update({ disabled: !many, icon: playing ? "pause" : "play", label: playing ? "Pause" : "Play" });
    loop.update({ pressed: s.playback.loop, disabled: !many });
    speed.update({
      value: s.playback.speed,
      disabled: !many,
      options: SPEEDS.includes(s.playback.speed)
        ? speedOptions
        : [...speedOptions, { value: s.playback.speed, label: `${s.playback.speed}×` }],
    });
    follow.update({ checked: live && s.playback.mode === "follow-live", disabled: !live });
    if (follow.el.hidden !== !live) follow.el.hidden = !live;
    timeOut.classList.toggle("is-disabled", !any);
    frameOut.classList.toggle("is-disabled", !any);
    const mode = s.modes.active;
    if (modeChip.el.hidden !== (mode == null)) modeChip.el.hidden = mode == null;
    if (mode != null)
      modeChip.update({
        label: `Mode ${mode}`,
        title: `Mode ${mode} is shown instead of the run results. Click to show the run again.`,
      });
    root.classList.toggle("is-mode", mode != null);
    paintStages(s);
    onHead(app.getPlayhead()); // following or not changes which frame the readouts name

    let message = null,
      busy = false;
    if (axis.empty) {
      const st = s.run.status;
      if (!s.script) message = "Open a script, then run it to play its response here.";
      else if (st === "idle")
        message = [
          "No results yet. Run the script to play its response here",
          ui.createKbd({ keys: "Mod+Enter" }).el,
        ];
      else if (st === "starting") {
        message = "Starting the run…";
        busy = true;
      } else if (st === "running") {
        message = "Building the model. The timeline appears with the first analyze call.";
        busy = true;
      } else if (st === "failed")
        message = "The run failed before its first analyze step. The console has the engine's message.";
      else if (st === "cancelled") message = "The run was cancelled before its first analyze step.";
      else message = "The run finished without an analyze call, so there is nothing to play.";
    }
    tl.classList.toggle("is-empty", message != null);
    if (message != null) {
      ui.clear(
        emptyText,
        busy ? ui.createSpinner({ size: 12 }).el : null,
        ...(Array.isArray(message) ? message : [message]),
      );
      empty.classList.toggle("is-failed", s.run.status === "failed");
    }
  }

  function paintStages(s) {
    const stages = analysisStages(s);
    stage.el.hidden = stages.length < 2;
    const active =
      s.modes.active != null ? stages.find((x) => x.kind === "modal") : stageAt(s, app.getPlayhead().frame);
    const kinds = new Set(stages.map((x) => x.kind));
    stage.update({
      options: stages.map((x) => ({
        value: x.id,
        label: x.label,
        detail: x.status === "failed" ? "failed" : x.status === "live" ? "running" : undefined,
        disabled:
          x.kind !== "modal" &&
          (x.firstFrame == null ||
            x.firstFrame < s.run.firstFrame ||
            x.firstFrame >= s.run.count ||
            x.endFrame <= x.firstFrame),
      })),
      value: active?.id ?? stages[0]?.id ?? "",
    });
    stage.el.dataset.value = active?.id ?? "";
    // Speed means analysis time only for transient calls; elsewhere it scales the frame rate.
    const timed = kinds.has("transient");
    speed.update({
      title: timed
        ? `Playback speed as a multiple of analysis time. Where time does not advance (static steps), frames play at ${FALLBACK_FPS} per second × speed.`
        : `Static and modal stages have no analysis time, so frames play at ${FALLBACK_FPS} per second × speed.`,
    });
    root.classList.toggle("is-static-only", !timed && kinds.has("static"));
  }

  function paintView(s) {
    const { view } = s;
    const ndm = (s.run.geometry ?? s.model.geometry)?.ndm ?? 3;
    resultMode.update({ value: view.resultMode, disabled: s.modes.active != null });
    const recorded = s.fields.manifest.data?.fields.find((f) => f.id === "nodeRotation");
    const rotations =
      recorded?.option?.[view.resultMode === "envelope" ? "envelope" : "history"] && s.modes.active == null
        ? (s.fields.layouts.get("nodeRotation")?.data?.entities?.[0]?.components ??
          (ndm === 2 ? ["rz"] : ["rx", "ry", "rz"]))
        : [];
    component.update({
      value: rotations.includes(view.rotationComponent) ? view.rotationComponent : view.colorBy,
      options: [
        ...COMPONENTS,
        ...rotations.map((value) => ({ value, label: value, detail: "rad", type: undefined })),
      ].map((c) =>
        c.type
          ? c
          : {
              value: c.value,
              label:
                s.modes.active != null
                  ? c.label.replace("u", "φ")
                  : view.resultMode === "envelope" && c.value !== "magnitude" && !c.value.startsWith("r")
                    ? `|${c.label}|`
                    : c.label,
              detail: c.detail,
              disabled: c.value === "uz" && ndm < 3,
            },
      ),
    });
    const field = app.screenField();
    const mode = view.deformation.mode;
    paintScale(field, mode);
    const shown = s.run.count > s.run.firstFrame || s.modes.active != null;
    scale.update({ disabled: !shown });
    scaleMore.update({ disabled: !shown });
    gravity.update({ pressed: view.deformation.subtractGravity, disabled: field.gravityFrame == null });
    scale.el.classList.toggle("is-auto", mode !== "custom");
    range.update({ value: view.legendRange.mode });
    if (rangeValue.el.hidden !== (view.legendRange.mode !== "custom"))
      rangeValue.el.hidden = view.legendRange.mode !== "custom";
    rangeValue.update({ unit: field.source === "mode" ? undefined : view.units.length || undefined });
    if (view.legendRange.mode === "custom" && document.activeElement !== rangeValue.input)
      rangeValue.update({ value: view.legendRange.value });
  }
  function focusField(field) {
    requestAnimationFrame(() => {
      const popup = field.el.closest(".ui-toolbar-overflow");
      if (popup?.hidden)
        bar.el.querySelector<HTMLButtonElement>('button[aria-label="More controls"]')?.click();
      field.focus();
    });
  }
  function setRange(mode) {
    if (mode === "custom") {
      const current = app.screenField().colorMax;
      app.setView({ legendRange: { mode, value: Number.isFinite(current) && current > 0 ? current : 1 } });
      focusField(rangeValue);
    } else app.setView({ legendRange: { mode } });
  }

  // Commands that need this panel's fields.
  const unregister = [
    app.registerCommand({
      id: "view.scale.type",
      title: "Type a deformation scale…",
      group: "View",
      run: () => focusField(scale),
    }),
    app.registerCommand({
      id: "view.range.type",
      title: "Type the legend range…",
      group: "View",
      run: () => setRange("custom"),
    }),
  ];
  d.add(() => unregister.forEach((fn) => fn()));

  return () => {
    clearTimeout(bufferTimer);
    d.run();
    bar.destroy();
    timeline.destroy();
    scaleMenu.destroy();
    root.replaceChildren();
    root.classList.remove("tr", "is-narrow", "is-tight", "is-mode", "is-static-only");
    delete root.dataset.stage;
  };
}

function stepFor(v) {
  if (!(v > 0)) return 0.1;
  return 10 ** (Math.floor(Math.log10(v)) - 1);
}
