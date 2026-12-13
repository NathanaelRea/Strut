import { isLive, resultDomainKey } from "../../state/app.js";
import type { Feature } from "../registry.js";
import type { FieldAvailability, Fiber, NativeRecorder } from "../../contract.js";
import { stem, writeCSV, writePNG, frameKeys, frameValues } from "./export.js";
import * as ui from "../../ui/index.js";
import { elementIndex, nodeIndex } from "../../state/derived.js";
import { createLoop } from "./loop.js";
import {
  pointOf,
  pairName,
  exact,
  extremes,
  quantityUnit,
  globalHistory,
  axialPairs,
  chosenHistory,
} from "./history.js";

function mount(el, app) {
  const h = ui.h,
    root = h("div", { class: "response-detail" });
  // Each sync builds its view into fresh, detached containers and swaps them in once it has
  // something final to show, so refreshes during live runs and scrubbing never blank the panel.
  const containers = () => ({
    bar: h("div", { class: "response-tools" }),
    side: h("div", { class: "response-side" }),
    plot: h("div", { class: "response-plot" }),
    readout: h("div", { class: "response-readout" }),
  });
  let { bar, side, plot, readout } = containers();
  const body = h("div", { class: "response-body" }, side, plot);
  root.append(bar, body, readout);
  el.append(root);
  const fmt = (v) => ui.formatNumber(v, { digits: app.getState().view.digits });
  const btn = (label, onClick, title?) =>
    ui.createButton({ label, onClick, title, variant: "quiet", size: "sm" }).el;
  const disposers = [],
    pins = [];
  let lastNodeSelection, afterReveal;
  let charts = [],
    menus = [],
    shown = { bar, side, plot, readout, charts, menus, content: false, current: null },
    staged = null,
    requestedCall,
    current,
    mode = "loop",
    global = false,
    axis = "x",
    node = null,
    tag,
    index,
    pairs = [],
    serial = 0,
    raf,
    section,
    element;
  const color = (i) =>
    getComputedStyle(root)
      .getPropertyValue("--plot-" + (i + 1))
      .trim();
  const unitOf = (field, label, units) => {
    const rotational =
      Number(label) === 3 &&
      element?.type?.toLowerCase() === "twonodelink" &&
      app.currentModel().geometry?.ndm === 2;
    return quantityUnit(field, label, units, rotational);
  };
  const frameLabel = (f) => app.frameAddress(f)?.frame ?? "–";
  const choose = (i) => {
    app.chooseResponsePair(i, tag);
    queue();
  };
  function select(label, options, value, onChange) {
    const menu = ui.createSelect({ label, options, value, onChange, size: "sm" });
    menus.push(menu);
    return menu.el;
  }
  function discard(view) {
    for (const c of view.charts) c.destroy();
    for (const m of view.menus) m.destroy();
  }
  /** Start a new detached view; the shown one stays until commit(). */
  function reset() {
    if (staged) discard(staged);
    ({ bar, side, plot, readout } = containers());
    charts = [];
    menus = [];
    staged = { bar, side, plot, readout, charts, menus, content: false, current: null };
    current = null;
    pairs = [];
  }
  /** Swap the staged view in place of the shown one. */
  function commit(content) {
    if (!staged) return;
    staged.content = content;
    staged.current = content ? current : null;
    requestedCall = undefined;
    for (const key of ["bar", "side", "plot", "readout"]) shown[key].replaceWith(staged[key]);
    discard(shown);
    shown = staged;
    staged = null;
  }
  function responseGroup() {
    if (global) return "reaction";
    if (/truss/i.test(element?.type)) return "axial";
    if (/spring|link|zerolength/i.test(element?.type)) return "spring";
    return "section";
  }
  function missingResponse(group, fields) {
    const required =
      fields ??
      {
        reaction: ["supportReaction", "nodeDisplacement"],
        axial: ["axialForce", "axialDeformation"],
        spring: ["springForce", "springDeformation"],
        section: ["sectionForce", "sectionDeformation"],
      }[group];
    const missing = required
      .map((id) => app.fieldAvailability(id, global ? undefined : tag))
      .filter((a) => !["captured", "thinned"].includes(a.status));
    const availability = missing.find((a) => !a.fix) ?? missing[0];
    const recorders = [
      ...new Map<string, NativeRecorder>(
        missing.flatMap((a) => a.nativeRecorders ?? []).map((r) => [r.name, r]),
      ).values(),
    ];
    const fix = availability?.fix && {
      ...availability.fix,
      quantities: [...new Set(missing.flatMap((a) => a.fix?.quantities ?? []))],
    };
    const unsupported = group === "section" && missing.some((a) => a.status === "unsupported-type");
    const help = unsupported
      ? "Automatic capture does not cover section responses for " +
        (element?.type ?? "this element type") +
        "."
      : [...new Set(missing.map((a) => a.reason))].join(" ");
    return { help, fix, recorders };
  }
  function empty(title, help, capture?: boolean) {
    if (!title.startsWith("Loading")) afterReveal = null;
    const group = responseGroup();
    const issue: { help?: string; fix?: FieldAvailability["fix"]; recorders?: NativeRecorder[] } =
      capture && app.getState().run.id
        ? missingResponse(
            group,
            pairs[index] && !global ? [pairs[index].xField, pairs[index].yField] : undefined,
          )
        : {};
    const loading = title.startsWith("Loading");
    plot.replaceChildren(
      ui.createEmptyState({
        title: issue.help ? "Response unavailable" : title,
        help: issue.help || help,
        icon: "chart",
        compact: true,
        action:
          capture && !app.getState().run.id
            ? { label: "Configure run", onClick: () => app.runCommand("app.configureRun") }
            : issue.fix
              ? { label: "Configure recording…", onClick: () => app.requestCapture(issue.fix) }
              : null,
      }).el,
    );
    if (issue.recorders?.length) {
      const list = h("div", { class: "response-recorders" }, h("strong", {}, "Script recorder files"));
      for (const { name, response, columns } of issue.recorders) {
        const range = columns.from == null ? "" : " · columns " + columns.from + "–" + (columns.to - 1);
        list.append(
          btn(
            "Open " + name + " in Plots",
            () => {
              app.setLayout({ plots: { ...app.getState().layout.plots, recorderTarget: name } });
              app.runCommand("plots.recorder");
            },
            response + range,
          ),
        );
      }
      plot.append(list);
    }
    // A loading notice replaces only an empty view; a shown chart stays until its update is ready.
    if (!loading || !shown.content) commit(false);
  }
  function name(c) {
    return c.global
      ? "Node " + c.tag + " · base"
      : "E" +
          c.tag +
          (pointOf(c.h) ? " · IP " + pointOf(c.h) : "") +
          (c.h.fiber ? " · (" + c.h.fiber.map(fmt).join(", ") + ")" : "");
  }
  function compatible(c) {
    return (
      current && c.h.xLabel === current.h.xLabel && c.h.yLabel === current.h.yLabel && c.key !== current.key
    );
  }
  const curves = () => (current ? [current, ...pins.filter(compatible)].slice(0, 4) : []);
  const filename = () => stem(app, "response", app.getState().view.resultMode === "envelope");
  const extra = () => ({
    fields: [...new Set(curves().flatMap((c) => [c.h.xField, c.h.yField]))],
    series: curves().map((c) => ({
      name: name(c),
      first: frameLabel(c.h.frames[0]),
      last: frameLabel(c.h.frames.at(-1)),
      samples: c.h.frames.length,
    })),
    "chart view": mode === "time" ? "Call " + current.call + " time histories" : "X–Y loop",
  });
  function csv() {
    if (!current) return;
    const rows = [[...frameKeys, "Series", "X quantity", "X unit", "X", "Y quantity", "Y unit", "Y"]],
      u = app.getState().view.units;
    for (const c of curves()) {
      const d = c.h;
      d.frames.forEach((f, i) =>
        rows.push([
          ...frameValues(app, f),
          name(c),
          d.xLabel,
          unitOf(d.xField, d.xLabel, u),
          d.x[i],
          d.yLabel,
          unitOf(d.yField, d.yLabel, u),
          d.y[i],
        ]),
      );
    }
    writeCSV(app, filename(), { ...extra(), scope: "Full retained histories across all calls" }, rows);
  }
  async function png() {
    const { charts } = shown;
    if (!charts.length) return;
    const file = filename(),
      header = app.exportHeader(extra());
    const imgs = await Promise.all(charts.map(async (c) => createImageBitmap(await c.toPNG({ scale: 2 }))));
    const out = document.createElement("canvas");
    out.width = Math.max(...imgs.map((x) => x.width));
    out.height = imgs.reduce((s, x) => s + x.height, 0);
    let y = 0;
    for (const img of imgs) {
      out.getContext("2d").drawImage(img, 0, y);
      y += img.height;
      img.close();
    }
    writePNG(out, file, header);
  }
  function pin() {
    if (!current) return;
    const i = pins.findIndex((c) => c.key === current.key);
    if (i >= 0) pins.splice(i, 1);
    else if (pins.length < 3) pins.push(current);
    else
      ui.showToast({
        title: "Three comparison curves are pinned",
        message: "Unpin a curve or clear pins before adding another.",
      });
    queue();
  }
  // The playhead drives the shown view, even while a newer one is being built.
  function tick() {
    const { current, charts, readout } = shown;
    if (!current || !el.offsetWidth) return;
    // Mark the frame actually on screen (shownFrame), not the one still buffering, so the cursor
    // and the incremental X–Y trace stay locked to the model during playback and scrubbing.
    const head = app.getPlayhead(),
      first = app.getState().run.firstFrame,
      d = current.h,
      f = head.shownFrame >= first ? head.shownFrame : head.frame,
      i = exact(d.frames, f);
    const call = app.frameAddress(f)?.call;
    if (mode === "time" && current.call !== call) {
      // Rebuild once per call change; repeated ticks while it loads must not restart it.
      if (requestedCall !== call) {
        requestedCall = call;
        queue();
      }
      return;
    }
    for (const ch of charts) ch.setFrame(f);
    const u = app.getState().view.units;
    if (i < 0) {
      const issue = missingResponse(responseGroup(), [d.xField, d.yField]);
      readout.textContent = issue.help || "No common response sample at this frame";
      if (issue.fix) readout.append(btn("Configure recording…", () => app.requestCapture(issue.fix)));
      return;
    }
    readout.textContent =
      app.frameAddress(f)?.label +
      "   ·   " +
      d.xLabel +
      " " +
      fmt(d.x[i]) +
      " " +
      unitOf(d.xField, d.xLabel, u) +
      "   ·   " +
      d.yLabel +
      " " +
      fmt(d.y[i]) +
      " " +
      unitOf(d.yField, d.yLabel, u);
  }
  function integrationStrip(points, active) {
    const strip = h("div", {
      class: "response-strip",
      title: "Integration points in recorded order (schematic)",
    });
    const line = h("div", { class: "response-strip-line" });
    for (const point of points.filter(Boolean)) {
      const marker = h("span", { class: point === active ? "is-active" : "" });
      marker.title = "Integration point " + point;
      line.append(marker);
    }
    strip.append(h("span", null, String(element.nodes[0])), line, h("span", null, String(element.nodes[1])));
    return strip;
  }
  function fiberMap(k) {
    const fibers = pairs.map((p, i) => ({ p, i })).filter(({ p }) => pointOf(p) === k && p.fiber);
    if (!fibers.length) {
      const availability = app.fieldAvailability("fiberStressStrain." + k, tag);
      side.append(h("small", null, availability.reason));
      if (availability.fix)
        side.append(btn("Configure recording…", () => app.requestCapture(availability.fix)));
      return;
    }
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 150 90");
    svg.setAttribute("aria-label", "Section fibres · local y and z");
    const coords = fibers.map(({ p }) => p.fiber),
      ys = coords.map((p) => p[0]),
      zs = coords.map((p) => p[1]);
    const extent = (a) => a.reduce(([l, r], v) => [Math.min(l, v), Math.max(r, v)], [Infinity, -Infinity]);
    const [y0, y1] = extent(ys),
      [z0, z1] = extent(zs),
      scale = Math.min(125 / (y1 - y0 || 1e-8), 65 / (z1 - z0 || 1e-8));
    const positionKey = (y, z) => [y, z].map((v) => Number(v.toPrecision(7))).join(",");
    const geom = new Map<string, Fiber>((section?.fibers ?? []).map((f) => [positionKey(f.y, f.z), f]));
    const mats = new Map();
    const coincident = new Map();
    for (const { p, i } of fibers) {
      const [y, z] = p.fiber,
        key = positionKey(y, z),
        f = geom.get(key),
        material = f?.material;
      if (!mats.has(material)) mats.set(material, mats.size % 8);
      if (!coincident.has(key)) coincident.set(key, []);
      coincident.get(key).push(i);
    }
    for (const [key, indices] of coincident) {
      const [y, z] = pairs[indices[0]].fiber,
        f = geom.get(key),
        chosen = indices.includes(index);
      const r = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      const radius = f?.area > 0 ? Math.max(2, Math.min(12, Math.sqrt(f.area / Math.PI) * scale)) : 5;
      for (const [a, v] of Object.entries({
        cx: 75 + (y - (y1 + y0) / 2) * scale,
        cy: 45 - (z - (z1 + z0) / 2) * scale,
        r: radius,
        fill: f?.material != null ? color(mats.get(f.material)) : "var(--muted)",
        stroke: chosen ? "var(--fg)" : "var(--panel)",
        "stroke-width": chosen ? 3 : 1,
        tabindex: 0,
        role: "button",
        "aria-label": "Fibre " + key,
      }))
        r.setAttribute(a, String(v));
      const title = document.createElementNS(svg.namespaceURI, "title");
      title.textContent =
        "y, z: " +
        key +
        (f ? " · material " + f.material + " · area " + fmt(f.area) : "") +
        " · " +
        indices.length +
        " recorded";
      r.append(title);
      const pick = () => choose(indices[(indices.indexOf(index) + 1) % indices.length]);
      r.onclick = pick;
      r.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          pick();
        }
      };
      svg.append(r);
    }
    const legend = h("div", { class: "response-materials" });
    for (const [material, slot] of mats) {
      const item = h("span", null, material == null ? "Position only" : "Mat " + material);
      item.style.borderColor = material == null ? "var(--muted)" : color(slot);
      legend.append(item);
    }
    side.append(svg, legend);
  }
  function show() {
    const d = current.h,
      u = app.getState().view.units,
      all = curves(),
      peaks = extremes(d);
    if (!d.frames.length) {
      empty("No common recorded steps", "The two quantities need overlapping frame samples.", true);
      current = null;
      return;
    }
    plot.replaceChildren();
    const legend = h("div", { class: "response-legend" });
    all.forEach((c, i) => {
      const item = h("span", null, name(c));
      item.style.borderColor = color(i);
      legend.append(item);
    });
    plot.append(legend);
    const call = app.frameAddress(app.getPlayhead().frame)?.call;
    current.call = call;
    if (mode === "time") {
      const starts = new Map();
      d.frames.forEach((f) => {
        const address = app.frameAddress(f);
        if (address && !starts.has(address.call)) starts.set(address.call, { frame: f, kind: address.kind });
      });
      bar.append(
        select(
          "Analysis call",
          [...starts].map(([id, { kind }]) => ({ value: id, label: "Call " + id + " · " + kind })),
          call,
          (id) => app.seekFrame(starts.get(id).frame),
        ),
      );
    }
    for (const key of mode === "loop" ? ["loop"] : ["x", "y"]) {
      const xy = key === "loop",
        yl = xy ? d.yLabel : d[key + "Label"];
      const series = all
        .map((c, n) => {
          const indices = Array.from<number>(c.h.frames.keys()).filter(
            (i) => xy || app.frameAddress(c.h.frames[i])?.call === call,
          );
          return {
            id: c.key,
            name: name(c),
            frames: indices.map((i) => c.h.frames[i]),
            x: indices.map((i) => (xy ? c.h.x[i] : c.h.times[i])),
            y: indices.map((i) => (xy ? c.h.y[i] : c.h[key][i])),
            color: color(n),
          };
        })
        .filter((c) => c.frames.length);
      if (!series.length) continue;
      const transient = app.frameAddress(series[0].frames[0])?.kind === "transient";
      const xl = xy ? d.xLabel : "Call " + call + " · " + (transient ? "Time" : "t* (static)");
      const chart = createLoop({
        mode: "xy",
        envelope: app.getState().view.resultMode === "envelope",
        legend: false,
        series,
        xLabel: xl,
        yLabel: yl,
        xUnit: xy ? unitOf(d.xField, d.xLabel, u) : transient ? u.time : "",
        yUnit: unitOf(xy ? d.yField : d[key + "Field"], yl, u),
        digits: app.getState().view.digits,
        markers: peaks
          .filter((p) => xy || (p.key === key && app.frameAddress(d.frames[p.index])?.call === call))
          .map((p) => ({
            x: xy ? d.x[p.index] : d.times[p.index],
            y: xy ? d.y[p.index] : d[key][p.index],
            label: "F" + frameLabel(d.frames[p.index]),
          })),
        onCursor: (i) => app.seekFrame(series[0].frames[i]),
      });
      charts.push(chart);
      plot.append(chart.el);
    }
    const scale = { x: 0, y: 0 };
    for (const { key, index } of peaks) scale[key] = Math.max(scale[key], Math.abs(d[key][index]));
    const peakButtons = peaks.map(({ key, index, type }) => {
      const value = d[key][index],
        frame = d.frames[index];
      const display = ui.formatNumber(value, { digits: app.getState().view.digits, ref: scale[key] });
      return btn(
        d[key + "Label"] + " " + type + " " + display + " · F" + frameLabel(frame),
        () => app.seekFrame(frame),
        String(value),
      );
    });
    side.append(h("div", { class: "response-peaks" }, ...peakButtons));
    if (staged) commit(true);
    else Object.assign(shown, { content: true, current });
    tick();
    if (afterReveal) {
      const action = afterReveal;
      afterReveal = null;
      requestAnimationFrame(action);
    }
  }
  async function sync() {
    const token = ++serial;
    if (!el.offsetWidth) return;
    const s = app.getState(),
      g = app.currentModel().geometry,
      primary = s.selection.primary;
    reset();
    tag = primary?.kind === "element" ? primary.tag : null;
    element = g && tag != null ? g.elements[elementIndex(g).get(tag)] : null;
    if (primary?.kind === "node" && primary !== lastNodeSelection) node = primary.tag;
    lastNodeSelection = primary;
    if (node == null && g?.nodeIds.length) node = g.nodeIds.at(-1);
    bar.append(
      select(
        "Response source",
        [
          { value: "element", label: tag == null ? "Element response" : "Element " + tag },
          { value: "global", label: "Structure · base shear" },
        ],
        global ? "global" : "element",
        (v) => {
          global = v === "global";
          queue();
        },
      ),
    );
    if (app.resultSuspension())
      return empty("Response histories suspended", "Return to the analysis run to inspect responses.");
    if (!s.run.count && isLive(s))
      return empty("Waiting for the first frame", "Response histories will appear as results arrive.");
    if (s.run.id && !s.run.count)
      return empty("No frames recorded", "Check the Console for details about this run.");
    if (!s.run.id)
      return empty(
        "Run the analysis",
        "Capture section, fibre or element histories to plot a response.",
        true,
      );
    if (!global && !element)
      return empty("Pick an element", "Click a beam, truss or spring, or choose Structure for base shear.");
    if (!global && element.nodes.length !== 2)
      return empty("Select a line element", "Section, fibre, spring and truss responses are available here.");
    try {
      empty("Loading response", "Reading recorded quantities.");
      let result;
      if (global) {
        const input = ui.createNumberField({
          value: node,
          label: "Displacement node",
          min: 0,
          onChange: (v) => {
            if (g && nodeIndex(g).has(v)) {
              node = v;
              queue();
            }
          },
        });
        bar.append(
          h("span", null, "Node"),
          input.el,
          select(
            "Direction",
            ["x", "y", "z"].map((v) => ({ value: v, label: v.toUpperCase() })),
            axis,
            (v) => {
              axis = v;
              queue();
            },
          ),
        );
        result = await globalHistory(app, node, axis);
      } else {
        const r = await app.loadResponsePairs(tag);
        if (token !== serial) return;
        if (!r?.data)
          return empty(
            "Element responses unavailable",
            r?.unsupported ? "Not available with this engine." : "No recorded response pairs.",
            !r?.unsupported,
          );
        const base = r.data.pairs,
          extras = await axialPairs(app, tag, base);
        if (token !== serial) return;
        pairs = [...base, ...extras];
        index = app.chosenResponsePair(tag);
        if (!pairs[index]) index = 0;
        if (!pairs.length)
          return empty(
            {
              axial: "Truss force and elongation",
              spring: "Spring force and deformation",
              section: "Section force and deformation",
            }[responseGroup()] + " histories were not captured for this element.",
            "",
            true,
          );
        const p = pairs[index],
          k = pointOf(p),
          points = [...new Set(pairs.map(pointOf))].sort((a, b) => a - b);
        if (points.length > 1 || k)
          side.append(
            integrationStrip(points, k),
            h(
              "div",
              { class: "response-points" },
              ...points.map(
                (n) =>
                  ui.createToggleButton({
                    label: n ? "IP " + n : "Ends",
                    size: "sm",
                    pressed: n === k,
                    onChange: () => choose(pairs.findIndex((q) => pointOf(q) === n)),
                  }).el,
              ),
            ),
          );
        const opts = pairs.map((q, i) => ({ q, i })).filter(({ q }) => pointOf(q) === k);
        const firstFiber = opts.find(({ q }) => q.fiber);
        const options: { value: number | "fiber"; label: string }[] = opts
          .filter(({ q }) => !q.fiber)
          .map(({ q, i }) => ({ value: i, label: pairName(q) }));
        if (firstFiber) options.push({ value: "fiber", label: "Fibre stress / strain" });
        bar.append(
          select("Quantity pair", options, p.fiber ? "fiber" : index, (v) =>
            choose(v === "fiber" ? firstFiber.i : v),
          ),
        );
        if (k) {
          const props = firstFiber ? (await app.loadElement(tag))?.data?.props : null;
          const sectionTag = props?.sections?.[k - 1] ?? element.section;
          section = sectionTag != null && firstFiber ? (await app.loadSection(sectionTag))?.data : null;
          if (token !== serial) return;
          fiberMap(k);
        }
        result = await chosenHistory(app, tag, index, p);
      }
      if (token !== serial) return;
      current = {
        h: result,
        global,
        tag: global ? node : tag,
        key: global ? "node-" + node + "-" + axis : tag + "-" + index,
      };
      bar.append(
        select(
          "Chart view",
          [
            { value: "loop", label: "X–Y loop" },
            { value: "time", label: "Time histories" },
          ],
          mode,
          (v) => {
            mode = v;
            queue();
          },
        ),
        btn(
          pins.some((c) => c.key === current.key) ? "Unpin" : "Pin",
          pin,
          "Pin this curve for comparison with the same quantities",
        ),
        ...(pins.length
          ? [
              btn("Clear pins", () => {
                pins.length = 0;
                queue();
              }),
            ]
          : []),
        h("span", { class: "response-spacer" }),
        btn("CSV", csv),
        btn("PNG", png),
      );
      show();
    } catch (e) {
      if (token === serial)
        empty("Response history unavailable", "No retained pair overlaps this frame.", true);
    }
  }
  function queue() {
    serial++;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(sync);
  }
  let visible = false;
  const observer = new ResizeObserver(() => {
    const next = !!el.offsetWidth;
    if (next && !visible) queue();
    visible = next;
  });
  observer.observe(el);
  disposers.push(() => observer.disconnect());
  disposers.push(
    app.select(resultDomainKey, () => {
      // Staging can preserve a chart during a live refresh, never across runs.
      pins.length = 0;
      node = lastNodeSelection = afterReveal = null;
      reset();
      commit(false);
      queue();
    }),
    app.select((s) => s.selection, queue),
    app.select((s) => s.modes, queue),
    app.select((s) => s.fields.manifest.data, queue),
    app.select((s) => [s.run.count > 0, s.run.status, s.view.digits, s.view.resultMode].join("|"), queue),
    app.select((s) => s.view.units, queue),
    app.select((s) => s.engineering.chosenPairs, queue),
    app.subscribePlayhead(tick),
  );
  for (const [id, title, action] of [
    [
      "global",
      "Plot base shear against displacement",
      () => {
        global = true;
        queue();
      },
    ],
    [
      "element",
      "Choose element response",
      () => {
        global = false;
        queue();
      },
    ],
    [
      "view",
      "Switch loop and time histories",
      () => {
        mode = mode === "loop" ? "time" : "loop";
        queue();
      },
    ],
    ["pin", "Pin response for comparison", pin],
    ["csv", "Export response CSV", csv],
    ["png", "Export response PNG", png],
  ] as const)
    disposers.push(
      app.registerCommand({
        id: "response." + id,
        title,
        group: "Response",
        run: () => {
          const waitForData = !el.offsetWidth && ["csv", "png", "pin"].includes(id);
          app.runCommand("focus.response");
          if (waitForData) {
            afterReveal = action;
            queue();
          } else action();
        },
      }),
    );
  return () => {
    serial++;
    cancelAnimationFrame(raf);
    disposers.forEach((d) => d());
    if (staged) discard(staged);
    discard(shown);
    el.replaceChildren();
  };
}
export default { id: "response", panels: [{ title: "Response", slot: "bottom", mount }] } satisfies Feature;
