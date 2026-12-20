import type { Feature } from "../registry.js";
// Viewport feature: the model, its response and every way to look at it.
// The renderer (src/viewport/) draws and picks; this module connects it to the
// app state, and owns the toolbar, legend, status line, tooltip and menus.
import { mountEngineering } from "./engineering.js";
import { mountDrawCut } from "./draw-cut.js";
import * as ui from "../../ui/index.js";
import { createRenderer } from "../../viewport/renderer.js";
import { displayGeometry, isLive } from "../../state/app.js";
import { bounds, nodeElements, meshProfile } from "../../state/derived.js";
import { createViewportToolbar } from "./toolbar.js";
import { createDisplayPresets } from "./presets.js";
import { createLegend, createTooltip, statusText, quantityName } from "./readouts.js";
import { BUFFER_HIDE_MS, BUFFER_SHOW_MS } from "../../tuning.js";

const COMPONENT = { magnitude: "magnitude", x: "x", y: "y", z: "z", ux: "x", uy: "y", uz: "z" };
const STYLES = ["wireframe", "shaded", "both"];
const envelopeScalars = new WeakMap();

function mount(root, app) {
  const params = new URLSearchParams(location.search);
  root.classList.add("vp");
  const initialCanvas = ui.h("canvas", { class: "vp-canvas" });
  const stage = ui.h("div", { class: "vp-stage" }, initialCanvas);
  const local = { boxTool: false, animate: true };
  const cleanups = [];
  let rotationRangeKey = "",
    rotationPeak = 0,
    lastRotationEnvelope,
    lastRotationRow;
  let rotationRequest = null,
    rotationCache = null;
  const run = (id) => app.runCommand(id);
  let lastKey = null,
    pointer = null,
    labelNote = null,
    statusKey = "";
  const TAGS = {
    running: ["running", "Live"],
    cancelled: ["cancelled", "Partial · cancelled"],
    failed: ["failed", "Failed run"],
    pending: ["pending", "Buffering"],
  };

  let presets: ReturnType<typeof createDisplayPresets> | null = null;
  const toolbar = createViewportToolbar(app, {
    run,
    local,
    clipDefault,
    presets: () => presets?.menuItems() ?? [],
  });
  root.append(toolbar.el, stage);

  const legend = createLegend(jumpExtreme);
  const status = ui.h("div", { class: "vp-status", "aria-live": "polite" });
  const empty = ui.h("div", { class: "vp-empty", hidden: true });
  stage.append(legend.el, status, empty);
  const tip = createTooltip(stage);
  // a short viewport gets a shorter legend so it never covers much of the model
  const sizeObserver = new ResizeObserver(() => {
    const short = stage.clientHeight < 460;
    if (short !== stage.classList.contains("is-short"))
      (stage.classList.toggle("is-short", short), paintLegend());
  });
  sizeObserver.observe(stage);

  // ---- renderer ---------------------------------------------------------------
  let fieldStats = null,
    engineering = null;
  const { renderer, canvas } = createRenderer(
    initialCanvas,
    {
      onAnchors(points) {
        for (const el of stage.querySelectorAll<HTMLElement>(
          ".vp-legend:not([hidden]),.vp-eng-legend:not([hidden])",
        )) {
          const w = el.offsetWidth,
            h = el.offsetHeight,
            W = stage.clientWidth,
            H = stage.clientHeight;
          const right = el.classList.contains("vp-legend");
          const corners: [boolean, boolean][] = [
            [right, false],
            [!right, false],
            [right, true],
            [!right, true],
          ];
          const clear = ([r, b], margin) => {
            const left = r ? W - w - 8 : 8,
              top = b ? H - h - 8 : 8;
            return points.every(
              (p) =>
                p.x < left - margin ||
                p.x > left + w + margin ||
                p.y < top - margin ||
                p.y > top + h + margin,
            );
          };
          // Hysteresis: a legend leaves its corner only when a marker reaches it, and moves to a
          // corner only with room to spare, so extremes that wander from frame to frame near an edge
          // do not bounce it between corners. It returns to its home corner the same way.
          const current = corners.find((c) => c.join(",") === el.dataset.corner);
          const home = corners[0];
          const corner =
            current && current !== home && clear(home, 24)
              ? home
              : current && clear(current, 0)
                ? current
                : (corners.find((c) => clear(c, 12)) ?? current ?? home);
          const which = corner.join(",");
          if (el.dataset.corner === which) continue;
          el.dataset.corner = which;
          const [r, b] = corner;
          Object.assign(el.style, {
            right: r ? "8px" : "auto",
            left: r ? "auto" : "8px",
            bottom: b ? "8px" : "auto",
            top: b ? "auto" : "8px",
          });
          overlays.unobserve(el);
          overlays.observe(el);
        }
      },
      onDiagramStats: (d) => engineering?.report(d),
      onScalarStats: (t) => engineering?.scalarReport(t),
      onPick: (pick, mode) =>
        pick ? app.setSelection(pick, mode) : mode === "replace" && app.clearSelection(),
      onExtreme: jumpExtreme,
      onBoxSelect: (picks, mode) =>
        picks.length || mode !== "replace" ? app.setSelection(picks, mode) : app.clearSelection(),
      onHover: (pick) => {
        app.setHover(pick);
        paintTip();
      },
      onPointer: (point) => app.setPointer(point),
      onContextMenu: (pick, event) => contextMenu(pick, event),
      onLabels: (l) => {
        labelNote = l?.tooMany ? ui.formatInt(l.count) + " tags · zoom to read" : null;
        paintStatus(app.getPlayhead());
      },
      onFieldStats: (s) => {
        fieldStats = s;
        paintLegend();
      },
    },
    { prefer: params.get("renderer") },
  );

  // Consume the full side-button gesture before either renderer captures
  // the pointer. Only pointerdown navigates, once per physical press.
  function historyButton(e: MouseEvent) {
    if (e.button !== 3 && e.button !== 4) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (e.type === "pointerdown") app.navigateSelection(e.button === 3 ? "back" : "forward");
  }
  for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup", "auxclick"] as const) {
    stage.addEventListener(type, historyButton, true);
    cleanups.push(() => stage.removeEventListener(type, historyButton, true));
  }

  engineering = mountEngineering(root, stage, app, renderer);
  const drawCut = mountDrawCut(app, stage, canvas, renderer);
  cleanups.push(() => drawCut.destroy());
  presets = createDisplayPresets(app, renderer, clipDefault);
  cleanups.push(
    presets.onChange(() => syncToolbar()),
    () => presets.destroy(),
  );
  const floating = stage.querySelectorAll(".vp-legend, .vp-eng-legend, .vp-cube, .vp-status");
  const overlays = new ResizeObserver(() => {
    const base = stage.getBoundingClientRect();
    const occupied = Array.from<Element, DOMRect>(floating, (el) => el.getBoundingClientRect())
      .filter((r) => r.width && r.height)
      .map((r) => ({ x: r.left - base.left - 3, y: r.top - base.top - 3, w: r.width + 6, h: r.height + 6 }));
    renderer.setOptions({ occupied });
  });
  overlays.observe(stage);
  for (const el of floating) overlays.observe(el);
  cleanups.push(() => overlays.disconnect());
  cleanups.push(() => engineering.destroy());

  // The picture on screen is one coherent frame: its displacements, its colours and the scale and
  // range they were drawn with. While the next frame's data is in flight, the last coherent picture
  // stays up instead of mixing frames or dropping to an uncoloured model. A change of view settings
  // applies at once. `held` says the picture lags the playhead.
  let applied = null, // { settings, disp, at, scalar } of the last picture sent to the renderer
    held = false;
  // Rotation rows load per frame. rotationReady is the loaded frame nearest the playhead, so a live
  // run or playback that outpaces the loads still advances (to that frame) instead of starving.
  const rotationPending = new Set<string>(),
    rotationTried = new Set<string>();
  let rotationReady = null, // { base, at }
    rotationManifest = null;

  // ---- state into the renderer ------------------------------------------------
  let hasSolids = false;
  const solidsBlocked = (v) => {
    if (!hasSolids) return "This model has no section outlines or wall thicknesses.";
    if ("solidLimitExceeded" in renderer && renderer.solidLimitExceeded())
      return "This model needs WebGL 2 to show solid sections. Try hiding element types to reduce detail.";
    if (v.diagram.visible || (v.viewportScalar && v.colorMode === "result"))
      return "Turn off the member diagram and element contours to show solid sections.";
    return "";
  };
  const showSolids = (v, g) =>
    !solidsBlocked(v) && v.style !== "wireframe" && (v.solids ?? g?.elements.length <= 10000);
  const profile = ui.createToggleButton({ onChange: (expandProfile) => app.setView({ expandProfile }) });
  profile.el.hidden = true;
  stage.append(profile.el);
  let profileNote = "";
  function syncProfile(g) {
    const { axis, factor } = g ? meshProfile(g) : { axis: 0, factor: 1 };
    const on = app.getState().view.expandProfile && factor > 1;
    const label = (axis === 0 ? "X" : "Y") + " ×" + factor;
    profileNote = on ? "Axis magnification: " + label : "";
    profile.el.hidden = factor === 1;
    profile.update({
      pressed: on,
      label: on ? label + " · Reset to 1:1" : "Expand " + label,
      title: on
        ? "Axis magnified for inspection. Restore true proportions."
        : "Magnify the narrow axis for inspection",
    });
    profile.el.classList.add("vp-profile");
    renderer.setStretch(on && axis === 0 ? factor : 1, on && axis === 1 ? factor : 1);
  }
  cleanups.push(
    app.select(
      (s) => s.view.expandProfile,
      () => syncProfile(displayGeometry(app.getState())),
    ),
  );
  const geometryInfo = () => {
    const g = displayGeometry(app.getState());
    return { geometry: g, ndf: app.currentModel().summary?.ndf };
  };
  cleanups.push(
    app.select(displayGeometry, () => {
      const { geometry, ndf } = geometryInfo();
      hasSolids = !!geometry?.elements.some(
        (e) =>
          (e.thickness > 0 && [3, 4].includes(e.nodes.length)) ||
          geometry.profiles?.[e.profile]?.loops.length,
      );
      renderer.setGeometry(geometry, { ndf });
      syncProfile(geometry);
      renderer.setOptions({ solids: showSolids(app.getState().view, geometry) });
      syncToolbar();
      paintEmpty();
      paintStatus(app.getPlayhead());
    }),
  );
  cleanups.push(
    app.select(
      (s) => s.view,
      (view) => {
        renderer.setOptions({
          style: view.style,

          nodes: view.nodes,
          nodeLabels: view.nodeLabels,
          elementLabels: view.elementLabels,
          supports: view.supports,
          masses: view.masses,
          constraints: view.constraints,
          undeformed: view.undeformed,
          cube: view.triad,
          markers: view.legend,
          projection: view.projection,
          clip: view.clip,
          hiddenTypes: view.hiddenTypes,
          hiddenElements: view.hiddenElements,
          isolatedElements: view.isolatedElements,
          solidOpacity: view.solidOpacity ?? 1,
          boxTool: local.boxTool,
          format: (v) => ui.formatNumber(v, { digits: view.digits }),
        });
        renderer.setOptions({ solids: showSolids(view, displayGeometry(app.getState())) });
        syncToolbar();
        updateField();
        paintLegend();
      },
    ),
  );
  cleanups.push(
    app.select(
      (s) => s.selection,
      (sel) => {
        renderer.setOptions({
          selection: { nodes: sel.nodes, elements: sel.elements, primary: sel.primary },
          hover: sel.hover,
        });
        syncToolbar();
      },
    ),
  );
  cleanups.push(
    app.select(
      (s) => s.layout.theme,
      () => refreshTheme(),
    ),
  );
  cleanups.push(ui.onThemeChange(() => refreshTheme()));
  function refreshTheme() {
    renderer.refreshTheme();
  }

  // ---- the displayed field: frame, envelope or mode -----------------------------
  function requestRotation(base, at, envelope = false) {
    const key = base + "/" + (envelope ? "envelope" : at);
    if (!(at >= 0) || rotationPending.has(key) || rotationTried.has(key)) return;
    if (!envelope && app.fieldCache.get("nodeRotation", at)) return;
    const requestedManifest = rotationManifest;
    rotationPending.add(key);
    void app
      .prepareField("nodeRotation", at)
      .then((row) => {
        if (!row) {
          // A newer manifest may already cover a previously unsampled frame.
          if (requestedManifest !== rotationManifest || rotationRequest !== base) return;
          if (rotationTried.size > 4096) rotationTried.clear();
          rotationTried.add(key);
        } else if (!envelope && rotationRequest === base) {
          // Keep the loaded frame nearest the playhead, so out-of-order arrivals never step back.
          const head = app.getPlayhead().frame;
          if (rotationReady?.base !== base || Math.abs(at - head) <= Math.abs(rotationReady.at - head))
            rotationReady = { base, at };
        }
      })
      .catch(() => {})
      .finally(() => {
        rotationPending.delete(key);
        if (rotationRequest === base) updateField();
      });
  }
  function rotationValues(g, row, key, at, rotation) {
    if (rotationCache?.key !== key || rotationCache.row !== row)
      rotationCache = {
        key,
        row,
        values: Float32Array.from(g.nodeIds, (tag) => app.nodeRotation(tag, at)?.[rotation] ?? NaN),
      };
    return rotationCache.values;
  }
  function setHeld(value) {
    if (held === value) return;
    held = value;
    paintHeld();
  }
  function updateField() {
    const s = app.getState();
    const f = app.screenField();
    const head = app.getPlayhead();
    const view = s.view;
    const source = f.source;
    let component =
      source === "envelope" && view.colorBy === "magnitude"
        ? "scalar"
        : (COMPONENT[view.colorBy] ?? "magnitude");
    let scalar = null;
    if (component === "scalar" && s.run.envelope.data) scalar = envelopeMagnitudes(s.run.envelope.data);
    if (component === "scalar" && !scalar) component = "magnitude";
    const rotation =
      source !== "mode" &&
      s.fields.manifest.data?.fields.some(
        (item) =>
          item.id === "nodeRotation" && item.option[view.resultMode === "envelope" ? "envelope" : "history"],
      ) &&
      view.rotationComponent;
    const settings = [
      s.run.id,
      s.run.firstFrame,
      source,
      view.resultMode,
      view.colorBy,
      rotation,
      view.legendRange.mode,
      view.legendRange.value,
      view.deformation.mode,
      view.deformation.value,
      view.deformation.subtractGravity,
      view.expandProfile,
      view.diagram.visible,
      local.animate,
    ].join("|");
    const same = applied?.settings === settings;
    const base = rotation ? [s.run.id, s.run.firstFrame, rotation].join("/") : null;
    if (base !== rotationRequest) {
      rotationRequest = base;
      rotationReady = null;
      rotationTried.clear();
    }
    // A live manifest grows: a frame with no sample yet may have one now.
    if (s.fields.manifest.data !== rotationManifest) {
      rotationManifest = s.fields.manifest.data;
      rotationTried.clear();
    }
    // Ask for the playhead's rotations now, so they load alongside its displacements.
    if (rotation && view.resultMode !== "envelope") requestRotation(base, head.frame);
    // The playhead moved to a frame whose displacements are still loading, and the renderer keeps
    // the frame it has. Hold that frame's scale and range too, so it is never redrawn with the next
    // frame's (or the grown run's) presentation. The arriving frame brings everything at once.
    if (source === "frame" && head.buffering && same && f.disp && f.disp === applied.disp)
      return setHeld(true);
    let disp = f.disp,
      at = head.frame;
    if (rotation) {
      const g = displayGeometry(s),
        layout = s.fields.layouts.get("nodeRotation")?.data;
      if (view.resultMode === "envelope") {
        const row = s.fields.envelopes.get("nodeRotation")?.data;
        if (!row) requestRotation(base, head.frame, true);
        scalar = row && layout && g ? rotationValues(g, row, base + "/envelope", head.frame, rotation) : null;
      } else {
        // Colour the displacements on screen: the shown frame, not one still buffering.
        if (head.shownFrame >= s.run.firstFrame) at = head.shownFrame;
        requestRotation(base, at);
        const row = app.fieldCache.get("nodeRotation", at);
        if (row && layout && g) scalar = rotationValues(g, row, base + "/" + at, at, rotation);
        else if (layout && g) {
          // No rotations at this frame yet (or none sampled). While a load is pending or playback
          // moves on, show the newest frame whose rotations and displacements are both resident, or
          // keep the picture. Paused on a frame without a sample, the model says so: no colours.
          const waiting =
            rotationPending.size > 0 ||
            s.playback.mode === "playing" ||
            (s.playback.mode === "follow-live" && isLive(s));
          const k = rotationReady?.base === base ? rotationReady.at : -1;
          const kRow = waiting && k >= 0 && k !== at ? app.fieldCache.get("nodeRotation", k) : null;
          const kDisp = kRow ? app.frameCache.displayed(k) : null;
          const nearer = !same || Math.abs(k - head.frame) < Math.abs(applied.at - head.frame);
          if (kDisp && nearer) {
            disp = kDisp;
            at = k;
            scalar = rotationValues(g, kRow, base + "/" + k, k, rotation);
          } else if (waiting && same && applied.scalar) return setHeld(true);
        }
      }
      component = "scalar";
    }
    setHeld(disp !== f.disp);
    const signed = source !== "envelope" && ["x", "y", "z"].includes(component);
    // The run range grows with recorded extrema. A history-only recorder can
    // still use a stable running bound across the frames actually displayed.
    if (rotation && view.legendRange.mode === "run") {
      const envelope = s.fields.envelopes.get("nodeRotation")?.data;
      const layout = s.fields.layouts.get("nodeRotation")?.data;
      if (rotationRangeKey !== base) {
        rotationRangeKey = base;
        rotationPeak = 0;
        lastRotationEnvelope = lastRotationRow = null;
      }
      if (envelope && layout && envelope !== lastRotationEnvelope) {
        lastRotationEnvelope = envelope;
        for (const entity of layout.entities) {
          const componentIndex = entity.components.indexOf(rotation);
          if (componentIndex < 0) continue;
          const offset = entity.offset + componentIndex;
          const peak = Math.max(Math.abs(envelope.min[offset]), Math.abs(envelope.max[offset]));
          if (Number.isFinite(peak)) rotationPeak = Math.max(rotationPeak, peak);
        }
      }
      if (scalar && scalar !== lastRotationRow) {
        lastRotationRow = scalar;
        for (const value of scalar)
          if (Number.isFinite(value)) rotationPeak = Math.max(rotationPeak, Math.abs(value));
      }
    }
    const range: [number, number] | null = rotation
      ? view.legendRange.mode === "custom"
        ? [-view.legendRange.value, view.legendRange.value]
        : view.legendRange.mode === "run" && rotationPeak > 0
          ? [-rotationPeak, rotationPeak]
          : null
      : view.legendRange.mode === "frame" && signed
        ? null
        : signed
          ? [-f.colorMax, f.colorMax]
          : [0, f.colorMax];
    const diagramVisible = source !== "mode" && view.diagram.visible;
    const animate = source === "mode" && local.animate;
    applied = { settings, disp: f.disp, at, scalar };
    const key = [f, disp, view.diagram.visible, component, scalar, range?.join(), animate].map((x) =>
      typeof x === "object" && x ? x : String(x),
    );
    if (lastKey && key.every((v, i) => v === lastKey[i])) return;
    lastKey = key;
    renderer.setFrame({
      disp: diagramVisible ? null : disp,
      scale: source === "envelope" || diagramVisible ? 0 : f.scale,
      colorMax: f.colorMax,
      component,
      signedScalar: !!rotation,
      range,
      scalar: diagramVisible ? null : scalar,
      source,
      animate,
    });
  }
  cleanups.push(
    app.subscribePlayhead((head) => {
      updateField();
      paintStatus(head);
    }),
  );
  cleanups.push(
    app.select(
      (s) =>
        `${s.modes.active}|${s.modes.shapes.get(s.modes.active)?.status}|${s.run.envelope.status}|${s.view.colorBy}|` +
        `${s.view.legendRange.mode}|${s.view.legendRange.value}|${s.view.deformation.mode}|${s.view.deformation.value}`,
      () => {
        updateField();
        paintStatus(app.getPlayhead());
        syncToolbar();
      },
    ),
  );
  cleanups.push(
    app.select(
      (s) =>
        `${s.run.status}|${s.model.stale}|${s.run.stale}|${s.playback.mode}|${s.run.count}|${s.view.digits}|${s.view.units.time}`,
      () => paintStatus(app.getPlayhead()),
    ),
  );
  cleanups.push(app.select((s) => s.run.status, paintLegend));
  cleanups.push(
    app.select(
      (s) => s.fields.manifest.data,
      () => {
        if (app.getState().view.rotationComponent) updateField();
      },
    ),
  );
  cleanups.push(
    app.select(
      (s) => s.fields.envelopes.get("nodeRotation")?.data,
      () => {
        if (app.getState().view.rotationComponent) updateField();
      },
    ),
  );
  cleanups.push(() => app.setPointer(null));

  // ---- legend, status, tooltip, empty states -------------------------------------
  // A held picture lags the playhead. The legend shows a quiet bar after a short delay (CSS), so
  // loads that keep up never show it and a run that keeps outpacing them shows it steadily.
  function paintHeld() {
    legend.el.classList.toggle("is-held", held);
  }
  function paintLegend() {
    const s = app.getState();
    if (
      !fieldStats ||
      !s.view.legend ||
      (app.screenField().source !== "mode" &&
        (s.view.colorMode !== "result" || s.view.viewportScalar || s.view.diagram.visible))
    )
      return legend.update(null);
    const f = app.screenField();
    const comp = fieldStats.component === "scalar" ? "scalar" : fieldStats.component;
    const rotation = f.source !== "mode" && s.view.rotationComponent;
    const unit = rotation ? "rad" : f.source === "mode" ? "" : ui.formatUnit("length", s.view.units);
    const rangeLabel =
      f.source === "mode"
        ? "dimensionless"
        : {
            frame: "this frame",
            run: s.run.status === "running" ? "run so far" : "whole run",
            custom: "custom range",
          }[s.view.legendRange.mode];
    const period = s.modes.list.data?.find((m) => m.index === s.modes.active)?.period;
    const modePeriod =
      f.source === "mode" && period != null
        ? ` · T ${ui.formatNumber(period, { digits: s.view.digits })} ${s.view.units.time}`
        : "";
    legend.update({
      ...fieldStats,
      name: rotation || quantityName(comp, f.source, modeNumber(s)),
      unit,
      digits: s.view.digits,
      rangeLabel: rotation
        ? f.source === "envelope"
          ? "signed envelope"
          : s.view.legendRange.mode === "run" && !s.fields.envelopes.get("nodeRotation")?.data
            ? "displayed frames"
            : rangeLabel
        : rangeLabel + modePeriod,
    });
  }
  let peakRequest = 0;
  async function jumpExtreme(tag, side) {
    const request = ++peakRequest;
    const { run, view } = app.getState();
    app.setSelection({ kind: "node", tag });
    if (!run.id || app.screenField().source === "mode") return;
    if (view.rotationComponent) {
      if (view.resultMode === "envelope") {
        const data = app.getState().fields.envelopes.get("nodeRotation")?.data;
        const entity = app.getState().fields.layouts.get("nodeRotation")?.data?.byId.get(tag);
        const i = entity?.components.indexOf(view.rotationComponent);
        if (data && i >= 0) {
          const offset = entity.offset + i;
          app.seekFrame(
            (Math.abs(data.min[offset]) > Math.abs(data.max[offset]) ? data.minFrames : data.maxFrames)[
              offset
            ],
          );
        }
      }
      return;
    }
    const history = (await app.loadNodeHistory(tag)).data;
    const current = app.getState();
    if (
      !history ||
      request !== peakRequest ||
      current.run.id !== run.id ||
      current.run.firstFrame !== run.firstFrame ||
      current.selection.primary?.tag !== tag ||
      current.view.colorBy !== view.colorBy
    )
      return;
    let best = -Infinity,
      index = -1;
    for (let i = 0; i < history.times.length; i++) {
      const v =
        view.colorBy === "magnitude"
          ? Math.hypot(history.ux[i], history.uy[i], history.uz[i])
          : history[view.colorBy]?.[i];
      const score = view.resultMode === "envelope" ? Math.abs(v) : side === "min" ? -v : v;
      if (score > best) {
        best = score;
        index = i;
      }
    }
    if (index >= 0) app.seekFrame(run.firstFrame + index);
  }
  // "Buffering" appears only once a frame has been loading for a moment, and stays a moment after,
  // so frames that keep up never flash it and steady buffering shows it steadily.
  let pendingOn = false,
    pendingShow = 0,
    pendingHide = 0;
  function stickyPending(buffering) {
    const repaint = () => paintStatus(app.getPlayhead());
    if (buffering) {
      clearTimeout(pendingHide);
      pendingHide = 0;
      if (!pendingOn && !pendingShow)
        pendingShow = window.setTimeout(
          () => ((pendingShow = 0), (pendingOn = true), repaint()),
          BUFFER_SHOW_MS,
        );
    } else {
      clearTimeout(pendingShow);
      pendingShow = 0;
      if (pendingOn && !pendingHide)
        pendingHide = window.setTimeout(
          () => ((pendingHide = 0), (pendingOn = false), repaint()),
          BUFFER_HIDE_MS,
        );
    }
    return pendingOn;
  }
  cleanups.push(() => (clearTimeout(pendingShow), clearTimeout(pendingHide)));
  // The transport under the viewport shows frame, time and scale; the line over the model says only
  // what it cannot: live, partial or failed results, a mode shape or the envelope, unreadable tags.
  function paintStatus(head) {
    const s = app.getState();
    if (!displayGeometry(s)) {
      statusKey = "";
      return void (status.hidden = true);
    }
    const text = statusText(s, head, app.screenField(), s.modes);
    const parts = text.parts;
    let tone = text.tone;
    const pending = stickyPending(tone === "pending");
    if (tone === "pending" && !pending)
      tone = isLive(s) && s.playback.mode === "follow-live" ? "running" : null;
    else if (pending && (tone == null || tone === "running")) tone = "pending";
    const source = app.screenField().source;
    const shown =
      source === "envelope" && s.view.diagram.visible
        ? []
        : source === "mode" || source === "envelope"
          ? parts
          : [];
    if (source !== "mode" && (s.run.geometry ? s.run.stale : s.model.stale))
      shown.push("From previous revision");
    if (s.run.status === "running" && s.playback.mode !== "follow-live" && source !== "mode") {
      const address = app.frameAddress(head.frame);
      shown.push(
        `Live run · viewing ${address?.kind === "transient" ? "t " + ui.formatNumber(address.time, { digits: s.view.digits }) : (address?.label ?? "model")} · End to follow`,
      );
    }
    const key = `${tone}|${shown.join("|")}|${labelNote}`;
    if (key === statusKey) return;
    statusKey = key;
    status.title = shown.join(" · ");
    const mark = TAGS[tone] ? ui.createTag({ status: TAGS[tone][0], text: TAGS[tone][1] }).el : null;
    status.hidden = !mark && !shown.length && !labelNote;
    ui.clear(
      status,
      mark,
      shown.length ? ui.h("span", null, shown.join(" · ")) : null,
      labelNote ? ui.h("span", { class: "vp-status-note" }, labelNote) : null,
    );
  }
  stage.addEventListener("pointermove", (e) => {
    const r = stage.getBoundingClientRect();
    pointer = [e.clientX - r.left, e.clientY - r.top];
    if (e.buttons) tip.hide();
    else if (!tip.el.hidden) paintTip();
  });
  stage.addEventListener("pointerleave", () => tip.hide());
  function paintTip() {
    const s = app.getState();
    const pick = s.selection.hover;
    if (!pick || !pointer) return tip.hide();
    const info = renderer.describe(pick);
    if (!info) return tip.hide();
    const fmt = (v) => ui.formatNumber(v, { digits: s.view.digits });
    const unit = s.view.units.length ? " " + s.view.units.length : "";
    const lines = [];
    if (pick.kind === "node") {
      lines.push([`Node ${pick.tag}`, info.fixity ? info.fixity : null, "is-head"]);
      const v = renderer.valueAt(pick.tag);
      if (v != null && fieldStats)
        lines.push([
          (app.screenField().source !== "mode" && s.view.rotationComponent) ||
            quantityName(fieldStats.component, app.screenField().source, modeNumber(s)),
          fmt(v) + (app.screenField().source === "mode" ? "" : s.view.rotationComponent ? " rad" : unit),
        ]);
      if (s.view.reactions.visible) {
        const data = app.supportReactions(),
          entry = data?.layout.byId.get(pick.tag);
        if (entry)
          entry.components.forEach((component, i) => {
            const off = entry.offset + i;
            const value = data.values
              ? fmt(data.values[off])
              : fmt(data.envelope.min[off]) + " … " + fmt(data.envelope.max[off]);
            const unit = component.startsWith("M")
              ? [s.view.units.force, s.view.units.length].filter(Boolean).join("·")
              : s.view.units.force;
            lines.push([component, [value, unit].filter(Boolean).join(" ")]);
          });
      }
      lines.push(["xyz", info.coords.map(fmt).join("  ")]);
    } else {
      lines.push([`Element ${pick.tag}`, info.type, "is-head"]);
      if (s.view.viewportScalar && s.view.colorMode === "result") {
        const shown = engineering?.hoverScalar(pick.tag);
        const scalar = app.elementScalar(),
          raw = shown ? shown.value : scalar?.value(pick.tag);
        if (raw != null)
          lines.push([
            shown?.label ?? scalar.component,
            fmt(s.view.viewportScalar === "moment" ? Math.abs(raw) : raw),
          ]);
      }
      lines.push([
        "nodes",
        info.nodes.length > 4 ? `${info.nodes.slice(0, 4).join(" ")} …` : info.nodes.join(" "),
      ]);
    }
    tip.show(lines, pointer[0], pointer[1]);
  }
  function paintEmpty() {
    const s = app.getState();
    const g = displayGeometry(s);
    let node = null;
    if (!g && s.script) {
      if (s.model.status === "loading")
        node = ui.h(
          "div",
          { class: "vp-loading" },
          ui.createSpinner({ size: 16 }).el,
          ui.h("div", { class: "vp-loading-title" }, "Building the model"),
          ui.h("div", { class: "vp-loading-help" }, s.script.path),
        );
      // The shell covers the window with the build failure while nothing runs; during a run that has
      // no geometry yet, the run's own state applies.
      else if (s.model.status === "error" && s.run.status === "idle") node = null;
      else if (s.model.status === "error")
        node = ui.createEmptyState({
          icon: "cube",
          title: "No model to draw",
          help: "The script did not build a model when it was opened, and the run has not reported one. The console shows the engine's output.",
        }).el;
      else if (s.run.status !== "idle" && s.run.firstFrame > 0)
        node = ui.h(
          "div",
          { class: "vp-loading" },
          ui.createSpinner({ size: 16 }).el,
          ui.h("div", { class: "vp-loading-title" }, "Waiting for the next domain"),
          ui.h(
            "div",
            { class: "vp-loading-help" },
            "The script called wipe; the new model appears at its first analyze.",
          ),
        );
      else
        node = ui.createEmptyState({
          icon: "cube",
          title: "Nothing to draw",
          help: "The script defined no nodes before its first analyze.",
        }).el;
    }
    empty.hidden = !node;
    ui.clear(empty, node);
    canvas.classList.toggle("is-empty", !g);
  }
  cleanups.push(
    app.select(
      (s) => `${s.script?.path}|${s.model.status}|${s.model.error}|${s.run.status}|${s.run.firstFrame}`,
      paintEmpty,
    ),
  );

  // ---- toolbar sync ------------------------------------------------------------------
  function syncToolbar() {
    const s = app.getState();
    const g = displayGeometry(s);
    const v = s.view;
    toolbar.el.inert = !g;
    toolbar.sync(v, {
      solidsBlocked: solidsBlocked(v),
      solids: showSolids(v, g),
      ndm: g?.ndm ?? 0,
      bounds: g ? bounds(g) : null,
      hasMasses: !!g?.masses?.nodes?.length,
      hasConstraints: !!g?.constraints?.length,
      mode: app.screenField().source === "mode",
      selection: s.selection.nodes.size + s.selection.elements.size > 0,
      filtered:
        v.hiddenElements.size > 0 || v.isolatedElements.size > 0 || Object.keys(v.hiddenTypes).length > 0,
    });
  }
  function clipDefault(axis?: string) {
    const s = app.getState();
    const g = displayGeometry(s);
    const a = axis ?? s.view.clip.axis ?? "z";
    if (!g) return { axis: a, position: 0 };
    const b = bounds(g),
      k = { x: 0, y: 1, z: 2 }[a];
    return { axis: a, position: (b.min[k] + b.max[k]) / 2 };
  }

  // ---- hide, isolate, context menu --------------------------------------------------
  function elementsOf(picks) {
    const g = displayGeometry(app.getState());
    const out = new Set();
    if (!g) return out;
    const adj = nodeElements(g);
    for (const p of picks) {
      if (p.kind === "element") out.add(p.tag);
      else for (const e of adj.get(p.tag) ?? []) out.add(e);
    }
    return out;
  }
  const selectionPicks = () => {
    const sel = app.getState().selection;
    return [
      ...[...sel.nodes].map((tag) => ({ kind: "node", tag })),
      ...[...sel.elements].map((tag) => ({ kind: "element", tag })),
    ];
  };
  function hide(picks) {
    const elems = elementsOf(picks);
    if (!elems.size) return;
    const view = app.getState().view;
    app.setView({ hiddenElements: new Set([...view.hiddenElements, ...elems]) });
  }
  function isolate(picks) {
    const elems = elementsOf(picks);
    if (elems.size) app.setView({ isolatedElements: elems, hiddenElements: new Set(), hiddenTypes: {} });
  }
  const showAll = () => {
    for (const id of app.getState().organization.hidden) app.setGroupVisible(id, true);
    if (app.getState().organization.isolated) app.isolateGroup(null);
    app.setView({ hiddenElements: new Set(), isolatedElements: new Set(), hiddenTypes: {} });
  };
  function plotHistory(tag) {
    const g = displayGeometry(app.getState());
    const comps = g?.ndm === 2 ? ["ux", "uy"] : ["ux", "uy", "uz"];
    for (const component of comps)
      void app.addSeries({ id: `node:${tag}:${component}`, kind: "node", tag, component });
  }
  function contextMenu(pick, event) {
    const s = app.getState();
    const hasSel = s.selection.nodes.size + s.selection.elements.size > 0;
    const filtered =
      s.view.hiddenElements.size + s.view.isolatedElements.size + Object.keys(s.view.hiddenTypes).length > 0;
    const items = [];
    if (pick) {
      const info = renderer.describe(pick);
      const name =
        pick.kind === "node"
          ? `Node ${pick.tag}`
          : `Element ${pick.tag}${info?.type ? " · " + info.type : ""}`;
      items.push(
        { type: "heading", label: name },
        { id: "select", label: "Select", icon: "pointer", run: () => app.setSelection(pick) },
        {
          id: "add",
          label: "Add to selection",
          detail: "Shift+click",
          run: () => app.setSelection(pick, "add"),
        },
        {
          id: "hide",
          label: pick.kind === "node" ? "Hide its elements" : "Hide",
          icon: "eye-off",
          run: () => hide([pick]),
        },
        {
          id: "isolate",
          label: pick.kind === "node" ? "Isolate its elements" : "Isolate",
          icon: "isolate",
          run: () => isolate([pick]),
        },
        {
          id: "fit",
          label: "Fit to this",
          icon: "fit",
          run: () =>
            renderer.fitTags(pick.kind === "node" ? { nodes: [pick.tag] } : { elements: [pick.tag] }),
        },
      );
      if (pick.kind === "node")
        items.push({
          id: "plot",
          label: "Plot displacement history",
          icon: "chart",
          disabled: !s.run.id,
          detail: s.run.id ? null : "run first",
          run: () => plotHistory(pick.tag),
        });
      items.push(
        { id: "copy", label: "Copy tag", icon: "copy", run: () => ui.copyText(String(pick.tag)) },
        { type: "separator" },
      );
    }
    if (hasSel)
      items.push(
        {
          id: "hideSel",
          label: "Hide selection",
          shortcut: "H",
          icon: "eye-off",
          run: () => run("viewport.hideSelection"),
        },
        {
          id: "isoSel",
          label: "Isolate selection",
          shortcut: "I",
          icon: "isolate",
          run: () => run("viewport.isolateSelection"),
        },
        { id: "fitSel", label: "Fit selection", shortcut: "F", icon: "fit", run: () => run("viewport.fit") },
        {
          id: "clear",
          label: "Clear selection",
          shortcut: "Escape",
          icon: "x",
          run: () => app.clearSelection(),
        },
      );
    items.push(
      {
        id: "showAll",
        label: "Show everything",
        shortcut: "Alt+H",
        icon: "eye",
        disabled: !filtered,
        run: showAll,
      },
      { id: "fitAll", label: "Fit everything", shortcut: "Shift+F", icon: "fit", run: () => renderer.fit() },
    );
    tip.hide();
    ui.showContextMenu(event, items, (item) => item.run?.());
  }

  // ---- PNG export ---------------------------------------------------------------------
  function exportPNG() {
    const c = renderer.exportCanvas();
    const dpr = window.devicePixelRatio || 1;
    const ctx = c.getContext("2d");
    const sr = stage.getBoundingClientRect(),
      lr = legend.el.getBoundingClientRect();
    const cs = getComputedStyle(stage);
    const theme = {
      bg: cs.getPropertyValue("--vp-bg").trim() || "#fff",
      line: cs.getPropertyValue("--line").trim() || "#ccc",
    };
    if (!legend.el.hidden) legend.paint(ctx, lr.left - sr.left, lr.top - sr.top, dpr, theme);
    engineering.paintExport(ctx, dpr, theme);
    const s = app.getState(),
      head = app.getPlayhead(),
      field = app.screenField();
    const index =
      field.source === "frame" && !s.view.diagram.visible && !s.view.viewportScalar
        ? head.shownFrame
        : head.frame;
    const modal = field.source === "mode";
    const address = modal ? null : app.frameAddress(index),
      columns = modal ? {} : app.exportColumns(index);
    const callStep = address?.call != null ? `call ${address.call} · step ${address.step}` : null;
    const fields = new Set();
    if (s.view.diagram.visible) fields.add("memberForce");
    else if (s.view.viewportScalar) fields.add(s.view.elementScalar.field);
    else if (field.source === "frame" || field.source === "envelope")
      fields.add(s.view.rotationComponent ? "nodeRotation" : "nodeDisplacement");
    if (s.view.reactions.visible) fields.add("supportReaction");
    const { parts, tone } = statusText(s, head, field, s.modes);
    const shape = s.view.diagram.visible ? ["Undeformed geometry"] : parts;
    const location = modal
      ? parts
      : [
          address && `frame ${address.frame}`,
          address?.label,
          columns.kind === "transient" && `step ${columns.step}`,
          TAGS[tone]?.[1],
          ...shape,
        ].filter(Boolean);
    const header = app.exportHeader({ fields: modal ? [] : [...fields] }).map((line) => line.slice(2));
    const st = getComputedStyle(status);
    const font = `${st.fontWeight} ${st.fontSize} ${st.fontFamily}`;
    ctx.font = font;
    const lines = [];
    let line = "";
    if (profileNote) header.unshift(profileNote);
    for (const part of [...location, ...header]) {
      const next = line ? line + "  ·  " + part : part;
      if (ctx.measureText(next).width <= sr.width - 24) {
        line = next;
        continue;
      }
      if (line) lines.push(line);
      line = "";
      for (const word of part.split(" ")) {
        const value = line ? line + " " + word : word;
        if (ctx.measureText(value).width <= sr.width - 24) {
          line = value;
          continue;
        }
        if (line) lines.push(line);
        line = "";
        // Keep a long script path readable even in a narrow viewport.
        for (const ch of word) {
          if (line && ctx.measureText(line + ch).width > sr.width - 24) {
            lines.push(line);
            line = "";
          }
          line += ch;
        }
      }
    }
    if (line) lines.push(line);
    const output = document.createElement("canvas");
    output.width = c.width;
    output.height = c.height + Math.ceil(dpr * (16 * lines.length + 14));
    const out = output.getContext("2d");
    out.fillStyle = theme.bg;
    out.fillRect(0, 0, output.width, output.height);
    out.drawImage(c, 0, 0);
    out.scale(dpr, dpr);
    out.font = font;
    out.fillStyle = st.color;
    lines.forEach((value, i) => out.fillText(value, 12, c.height / dpr + 17 + 16 * i));
    const suffix = modal
      ? [`mode-${modeNumber(s)}`]
      : [
          s.run.id,
          s.view.resultMode === "envelope" && "envelope",
          address && `frame${columns.frame}`,
          callStep && `call${columns.call}-${columns.kind}-step${columns.step}`,
          columns.loadFactor != null && `lambda${columns.loadFactor}`,
          columns.time !== "" && `t${columns.time}`,
        ];
    const stem = suffix
      .filter(Boolean)
      .join("-")
      .replace(/[^\w.-]+/g, "_");
    const name = modal
      ? [s.script?.name?.replace(/\.[^.]+$/, ""), stem].filter(Boolean).join("-")
      : app.exportStem(stem);
    output.toBlob((blob) => blob && ui.download(name + ".png", blob, "image/png"), "image/png");
  }

  // ---- commands ---------------------------------------------------------------------------
  const hasModel = (s) => !!displayGeometry(s);
  const hasSelection = (s) => s.selection.nodes.size + s.selection.elements.size > 0;
  const view = (name, title, shortcut?: string) => ({
    id: "viewport.view." + name,
    title,
    group: "Viewport",
    shortcut,
    icon: "cube",
    enabled: hasModel,
    run: () => renderer.view(name),
  });
  const toggleView = (id, key, title, shortcut, icon) => ({
    id,
    title,
    group: "Viewport",
    shortcut,
    icon,
    enabled: hasModel,
    run: () => app.setView({ [key]: !app.getState().view[key] }),
  });
  const commands = [
    {
      id: "viewport.fit",
      title: "Fit selection (or everything)",
      group: "Viewport",
      shortcut: "F",
      icon: "fit",
      enabled: hasModel,
      // Fit the selection as the state has it now: a panel may select and fit in one go, before
      // the renderer has seen the new selection.
      run: () => {
        const sel = app.getState().selection;
        if (sel.nodes.size + sel.elements.size)
          renderer.fitTags({ nodes: sel.nodes, elements: sel.elements, primary: sel.primary });
        else renderer.fit();
      },
    },
    {
      id: "viewport.fitAll",
      title: "Fit everything",
      group: "Viewport",
      shortcut: "Shift+F",
      icon: "fit",
      enabled: hasModel,
      run: () => renderer.fit(),
    },
    view("front", "View: front", "1"),
    view("back", "View: back", "2"),
    view("left", "View: left", "3"),
    view("right", "View: right", "4"),
    view("top", "View: top", "5"),
    view("iso", "View: isometric", "6"),
    view("bottom", "View: bottom"),
    {
      id: "viewport.projection",
      title: "Toggle perspective and orthographic",
      group: "Viewport",
      shortcut: "P",
      icon: "cube",
      enabled: hasModel,
      run: () =>
        app.setView({
          projection: app.getState().view.projection === "orthographic" ? "perspective" : "orthographic",
        }),
    },
    {
      id: "viewport.style",
      title: "Cycle display style (wire, shaded, both)",
      group: "Viewport",
      shortcut: "W",
      icon: "cube-solid",
      enabled: hasModel,
      run: () => app.setView({ style: STYLES[(STYLES.indexOf(app.getState().view.style) + 1) % 3] }),
    },
    ...STYLES.map((st) => ({
      id: "viewport.style." + st,
      title: `Display style: ${st}`,
      group: "Viewport",
      icon: "cube-solid",
      enabled: hasModel,
      run: () => app.setView({ style: st }),
    })),
    toggleView("viewport.toggle.nodes", "nodes", "Show or hide node dots", undefined, "node"),
    toggleView("viewport.toggle.nodeLabels", "nodeLabels", "Show or hide node tags", "N", "labels"),
    toggleView(
      "viewport.toggle.elementLabels",
      "elementLabels",
      "Show or hide element tags",
      "Shift+N",
      "tag",
    ),
    toggleView("viewport.toggle.supports", "supports", "Show or hide supports", undefined, "support"),
    toggleView("viewport.toggle.masses", "masses", "Show or hide masses", undefined, "mass"),
    toggleView(
      "viewport.toggle.constraints",
      "constraints",
      "Show or hide constraints",
      undefined,
      "constraint",
    ),
    toggleView(
      "viewport.toggle.undeformed",
      "undeformed",
      "Show or hide the undeformed shape",
      "U",
      "deform",
    ),
    toggleView("viewport.toggle.legend", "legend", "Show or hide the legend", undefined, "contour"),
    toggleView("viewport.toggle.triad", "triad", "Show or hide the view cube", undefined, "axes"),
    {
      id: "viewport.section",
      title: "Section cut on or off",
      group: "Viewport",
      shortcut: "X",
      icon: "section",
      enabled: hasModel,
      run: () => {
        const on = !app.getState().view.clip.enabled;
        app.setView({ clip: { enabled: on, ...(on && clipDefault()) } });
      },
    },
    {
      id: "viewport.hideSelection",
      title: "Hide selection",
      group: "Viewport",
      shortcut: "H",
      icon: "eye-off",
      enabled: hasSelection,
      run: () => hide(selectionPicks()),
    },
    {
      id: "viewport.isolateSelection",
      title: "Isolate selection",
      group: "Viewport",
      shortcut: "I",
      icon: "isolate",
      enabled: hasSelection,
      run: () => isolate(selectionPicks()),
    },
    {
      id: "viewport.showAll",
      title: "Show everything (clear hidden and isolated)",
      group: "Viewport",
      shortcut: "Alt+H",
      icon: "eye",
      enabled: hasModel,
      run: showAll,
    },
    {
      id: "viewport.boxSelect",
      title: "Box select tool on or off",
      group: "Viewport",
      shortcut: "B",
      icon: "box-select",
      enabled: hasModel,
      run: () => {
        local.boxTool = !local.boxTool;
        renderer.setOptions({ boxTool: local.boxTool });
        canvas.classList.toggle("is-box", local.boxTool);
        syncToolbar();
      },
    },
    {
      id: "viewport.modeAnimation",
      title: "Animate the mode shape on or off",
      group: "Viewport",
      shortcut: "M",
      icon: "modes",
      run: () => {
        local.animate = !local.animate;
        updateField();
        syncToolbar();
      },
    },
    {
      id: "viewport.preset.save",
      title: "Save display preset…",
      group: "Viewport",
      icon: "camera",
      enabled: hasModel,
      run: () => presets.save(),
    },
    {
      id: "viewport.exportPNG",
      title: "Export the viewport as PNG",
      group: "Viewport",
      icon: "camera",
      enabled: hasModel,
      run: exportPNG,
    },
  ];
  cleanups.push(...commands.map((c) => app.registerCommand(c)));

  paintEmpty();
  paintStatus(app.getPlayhead());
  root.dispatchEvent(new CustomEvent("strut-renderer", { detail: renderer, bubbles: true }));
  return () => {
    cleanups.reverse().forEach((fn) => fn());
    sizeObserver.disconnect();
    tip.el.remove();
    toolbar.destroy();
    renderer.destroy();
  };
}

/** 1-based position of the active mode in the computed list. */
function modeNumber(s) {
  const i = s.modes.list.data?.findIndex((m) => m.index === s.modes.active) ?? -1;
  return i >= 0 ? i + 1 : s.modes.active;
}

/** Per-node max |u| from a four-component envelope (computed once per envelope). */
function envelopeMagnitudes(data) {
  let out = envelopeScalars.get(data);
  if (!out) {
    out = new Float32Array(data.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = data[4 * i + 3];
    envelopeScalars.set(data, out);
  }
  return out;
}

export default { id: "viewport", panels: [{ title: "Viewport", slot: "centre", mount }] } satisfies Feature;
