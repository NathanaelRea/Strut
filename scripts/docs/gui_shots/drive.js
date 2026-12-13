(async (scene, path, saved, solveOnly = false) => {
  const paint = () => new Promise(resolve => requestAnimationFrame(resolve));
  async function wait(label, check, seconds = 45) {
    const end = performance.now() + seconds * 1000;
    while (performance.now() < end) {
      const value = check();
      if (value) return value;
      await paint();
    }
    throw new Error("Timed out waiting for " + label + " in " + scene.id);
  }
  async function idle() {
    quiet = 0;
    await paint();
    await document.fonts.ready;
    await wait("requests and two quiet animation frames", () => {
      if (window.shotRequests || app.frameCache.stats().pending) { quiet = 0; return false; }
      return ++quiet >= 3;
    });
  }
  let quiet = 0;
  const { app, renderer } = await wait("GUI and viewport", () =>
    window.__gui?.renderer && window.__gui);
  const state = () => app.getState();
  const ready = (resource, label) => {
    if (resource?.status !== "ready") throw new Error(label + ": " + (resource?.error ?? resource?.status));
    return resource.data;
  };
  if (renderer.kind !== "webgl2") throw new Error("Expected a WebGL2 renderer");
  await wait("engine metadata", () => state().meta || state().metaError);
  if (state().metaError) throw new Error(state().metaError);
  await app.openScript(path, {inspectModel: !saved});
  if (!saved && !scene.expectFailure && !app.currentModel().geometry) {
    throw new Error("Model did not build: " + (state().openError ?? state().model.error));
  }
  app.clearSelection();
  let runId;
  if (scene.run) {
    if (saved) {
      await app.loadRuns();
      app.displayRun(saved);
      runId = saved;
    } else {
      runId = await app.run(scene.run);
    }
    if (!runId) throw new Error("Run did not start: " + state().run.error);
    await wait("terminal analysis status", () =>
      ["completed", "completed-with-failures", "failed", "cancelled"].includes(state().run.status),
      scene.runTimeout ?? 900);
    if (state().run.status !== (scene.expectFailure ? "failed" : "completed")) {
      throw new Error("Analysis " + state().run.status + ": " + state().run.lines.slice(-7).map(line => line.text).join("\n"));
    }
    await wait("run streams to drain", () => state().playback.mode === "paused");
    if (!scene.expectFailure) {
      await wait("run geometry and frame metadata", () => state().run.geometry && state().run.count);
      const run = state().run;
      const frame = scene.frame === "last" ? run.count - 1 : scene.frame === "peak" || scene.frame == null
        ? run.peakFrame : scene.frame;
      await wait("peak metadata", () => frame >= 0);
      if (frame < run.firstFrame || frame >= run.count) throw new Error("Frame outside displayed domain: " + frame);
      app.seekFrame(frame);
      // Stabilize the visible cache count for the small retained runs in this set.
      const frameBytes = run.geometry.coords.length * 4;
      if (!solveOnly && run.count - run.firstFrame <= 256 && frameBytes * run.count <= 128 * 1024 ** 2) {
        for (let first = run.firstFrame; first < run.count; first += 8) {
          const indices = Array.from({length: Math.min(8, run.count - first)}, (_, i) => first + i);
          const loaded = await Promise.all(indices.map(i => app.frameCache.ensure(i)));
          if (loaded.some(value => !value)) throw new Error("Could not load retained frames at " + first);
        }
      }
      await wait("displayed frame " + frame, () => app.getPlayhead().shownFrame === frame && !app.getPlayhead().buffering);
      ready(await app.loadEnvelope(), "displacement envelope");
      ready(await app.loadFields(), "field manifest");
    }
    if (!saved && scene.engine !== "mock") {
      const pinned = await app.pinRun(runId, true);
      if (!pinned?.saved) throw new Error("Run was not saved: " + JSON.stringify(pinned));
    }
    if (solveOnly) return {runId};
  }
  if (scene.mode) {
    ready(await app.requestModes(scene.mode.count), "mode list");
    ready(await app.setActiveMode(scene.mode.index), "mode shape");
    app.runCommand("viewport.modeAnimation");
  }
  if (app.currentModel().geometry) ready(await app.loadModelMetadata(), "model metadata");
  if (scene.units) app.setView({units: scene.units});
  // A paused playhead does not need a compositor layer. Chromium sometimes
  // clips the left edge of the cap while promoting that layer on resize.
  const staticPlayhead = document.createElement("style");
  staticPlayhead.textContent = ".ui-tl-playhead { will-change: auto; }";
  document.head.append(staticPlayhead);
  for (const spec of scene.series ?? []) {
    app.addSeries(spec);
    ready(await app.loadSeries(spec.id), "plot series " + spec.id);
  }
  const layout = scene.layout ?? {};
  app.setLayout({
    threads: scene.run?.threads ?? 4,
    tabs: layout.tabs ?? {},
    sizes: layout.sizes ?? {},
    collapsed: {left: false, right: true, bottom: true, ...layout.collapsed},
  });
  const groupByName = (items, name) => {
    const found = items.find(item => item.id === name || item.name === name);
    if (!found) throw new Error("Unknown group or level: " + name);
    return found;
  };
  const isolated = scene.visibility?.isolatedGroups?.map(name => groupByName(app.groups(), name));
  if (scene.groupColors) {
    const groups = app.groups();
    for (const group of groups) {
      const color = scene.groupColors[group.parent ?? group.id];
      if (color) app.setGroupColor(group.id, color);
    }
  }
  app.setView({
    supports: false, undeformed: false,
    ...scene.view,
    hiddenTypes: Object.fromEntries((scene.visibility?.hiddenTypes ?? []).map(type => [type, true])),
    isolatedElements: new Set(isolated?.flatMap(group => [...app.groupMembership(group.id).elements])),
    ...(scene.camera?.projection ? {projection: scene.camera.projection} : {}),
  });
  if (scene.selection) {
    const {kind, tag} = scene.selection;
    if (kind === "group") app.selectGroup(groupByName(app.groups(), tag).id);
    else if (kind === "level") {
      const level = groupByName(app.levels(), tag);
      app.setSelection([...app.groupMembership(level).nodes].map(tag => ({kind: "node", tag})));
    } else {
      if (!renderer.describe({kind, tag})) throw new Error("Unknown " + kind + " " + tag);
      app.setSelection({kind, tag});
    }
  }
  if (scene.fiberPair != null || scene.responsePair) {
    const tag = scene.selection.tag;
    const pairs = ready(await app.loadResponsePairs(tag), "recorded response pairs").pairs;
    const index = pairs.findIndex(pair => scene.responsePair
      ? Object.entries(scene.responsePair).every(([key, value]) =>
          key === "fiberY" ? pair.fiber?.[0] === value : pair[key] === value)
      : pair.fiber?.[0] === scene.fiberPair);
    if (index < 0) throw new Error("No matching response pair: " + JSON.stringify(pairs.slice(0, 12)));
    app.chooseResponsePair(index, tag);
    ready(await app.loadPairHistory(tag, index), "fibre history");
    await wait("fibre response chart", () => document.querySelector(".response-plot canvas"));
  }
  if (scene.cut) {
    const {name, elevation, ...plane} = scene.cut;
    const level = elevation == null ? null : app.levels().find(item => item.z === elevation);
    if (elevation != null && !level) throw new Error("No level at elevation " + elevation);
    const {id} = app.addCut(name, level ? {level: level.id} : plane);
    app.setView({activeCutId: id});
    if (scene.cutPanel) app.runCommand("storeys.cuts");
  }
  if (scene.view?.diagram?.visible) {
    await app.prepareMemberForces();
    await wait("member moment diagrams", () => app.memberDiagramField(scene.view.diagram.component)?.peak);
  }
  if (scene.view?.reactions?.visible) {
    await app.prepareField("supportReaction");
    await wait("support reaction results", () => app.supportReactions());
  }
  if (scene.view?.viewportScalar) {
    await app.prepareField(scene.view.elementScalar.field);
    await wait("element contour results", () => app.elementScalar());
  }
  if (scene.planSteps) ready(await app.setCaptureSteps(scene.planSteps), "capture plan");
  if (scene.command) await app.runCommand(scene.command);
  if (scene.editorLine) app.revealSource({line: scene.editorLine, column: 1});
  const visible = element => element?.getClientRects().length && element.checkVisibility();
  const find = (selector, text) => {
    const candidates = Array.from(document.querySelectorAll(selector)).filter(visible);
    if (!text) return candidates[0];
    return candidates.find(el => el.textContent.trim() === text) ??
      candidates.find(el => el.textContent.includes(text));
  };
  if (scene.click) {
    for (const selector of scene.click) {
      const element = await wait(selector, () => find(selector), 15);
      if (element.matches("[data-twisty], .ui-tree-row")) {
        element.dispatchEvent(new PointerEvent("pointerdown", {bubbles: true, button: 0}));
        document.activeElement?.blur();
      } else element.click();
    }
  }
  for (const {selector, text} of scene.clickText ?? []) {
    const element = await wait(text, () => find(selector, text), 15);
    element.click();
  }
  if (scene.waitSelector) await wait(scene.waitSelector, () => find(scene.waitSelector), 20);
  if (scene.series?.length) await wait("visible history chart", () => document.querySelector(".plots-chart canvas")?.offsetWidth);
  if (scene.waitFor) await wait(scene.waitFor, () => document.body.innerText.toLowerCase().includes(scene.waitFor.toLowerCase()), 20);
  if (scene.command || scene.editorLine) document.activeElement?.blur();
  await wait("run notifications to clear", () => !document.querySelector(".ui-toast"));
  await idle();
  const camera = scene.camera ?? {};
  if (camera.view) renderer.view(camera.view, {animate: false});
  if (camera.position || camera.target || camera.zoom || camera.zoomFactor) renderer.setCamera(camera);
  await idle();
  if (scene.reveal) {
    const el = await wait(scene.reveal, () => find(scene.reveal), 15);
    el.scrollIntoView({block: "center", behavior: "instant"});
    await idle();
  }
  // Capture the final dock sizes, after lazy font loads and panel transitions.
  await Promise.allSettled(document.getAnimations().filter(a =>
    a.effect?.getComputedTiming().iterations === 1).map(a => a.finished));
  await idle();
  let crop = scene.crop;
  if (typeof crop === "string") {
    const rect = find(crop)?.getBoundingClientRect();
    if (!rect?.width || !rect?.height) throw new Error("No visible crop target: " + crop);
    crop = {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
  }
  if (crop && (crop.x < 0 || crop.y < 0 || crop.x + crop.width > innerWidth + 1 ||
      crop.y + crop.height > innerHeight + 1)) throw new Error("Crop outside viewport: " + JSON.stringify(crop));
  if (!Array.from(document.fonts).some(font =>
    font.family.replace(/["']/g, "") === "IBM Plex Sans Variable" && font.status === "loaded"))
    throw new Error("UI font not ready");
  // Sample the renderer at fixed phases, independent of GPU and screenshot latency.
  if (scene.motion === "mode") {
    const field = app.screenField();
    if (field.source !== "mode" || !field.scale) throw new Error("No mode shape for animation");
    window.shotFrame = async (index, count) => {
      renderer.setFrame({disp: field.disp, scale: field.scale * Math.cos(2 * Math.PI * index / count)});
      await paint();
      await paint();
    };
  } else if (scene.motion === "playback") {
    window.shotFrame = async index => {
      const at = state().run.firstFrame + index;
      app.seekFrame(at);
      await wait("displayed frame " + at, () => app.getPlayhead().shownFrame === at);
      await idle();
    };
  }
  const frameCount = scene.motion === "mode" ? 48 : state().run.count - state().run.firstFrame;
  return { runId, crop, frameCount, body: document.body.innerText };
})
