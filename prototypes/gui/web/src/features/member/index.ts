import { resultDomainKey } from "../../state/app.js";
import type { Feature } from "../registry.js";
import { writeCSV, writePNG, frameKeys, frameValues } from "./export.js";
import * as ui from "../../ui/index.js";
import { DIAGRAM_COMPONENTS, DIAGRAM_SIGN } from "../../state/engineering.js";
import { orderedMembers } from "./data.js";
import { loadMember } from "../../state/member.js";

function mount(el, app) {
  const h = ui.h,
    fmt = (v) => ui.formatNumber(v, { digits: app.getState().view.digits });
  const button = (label, onClick, title?) =>
    ui.createButton({ label, onClick, title, size: "sm", variant: "quiet" }).el;
  const root = h("div", { class: "member-detail" }),
    bar = h("div", { class: "member-tools" });
  const plots = h("div", { class: "member-plots" }),
    aside = h("div", { class: "member-aside" });
  const footer = h("div", { class: "member-note" }),
    caption = h("div", { class: "member-caption" });
  const nodes = h("div", { class: "member-nodes" });
  const body = h("div", { class: "member-body" }, h("div", { class: "member-left" }, nodes, plots), aside);
  type Station = ReturnType<typeof stationRows>[number] | ReturnType<typeof criticalStations>[number];
  type Extreme = { r: Station; f: number; v: number };
  type MemberChart = ReturnType<typeof ui.createChart> & { extremes: (Extreme & { ordinate: number })[] };
  const selected = new Set(["N", "Vy", "Mz"]),
    charts = new Map<string, MemberChart>(),
    cleanup = [];
  let scales = [],
    generation = 0,
    chain = [],
    rows = [],
    diagrams = [],
    x = 0,
    lastKey,
    raf,
    grid,
    gridKey,
    extremaHost,
    alive = true;
  let afterReveal,
    active = "Mz",
    capacity = 1,
    showNumbers = false,
    holdKey;
  // Ordinate ranges held per component so diagrams keep one scale while scrubbing frames.
  const holds = new Map<string, [number, number]>(),
    zoomed = new Set<string>();
  const summary = h("span");
  const details = button("Details", () => {
    const dialog = ui.createDialog({
      title: "Member diagram details",
      body: h("div", {}, h("p", {}, footer.title), h("p", {}, caption.textContent)),
      onClose: () => dialog.destroy(),
    });
    dialog.open();
  });
  footer.append(summary, details);
  const componentValue = (v, j) =>
    !Number.isFinite(v) ? "—" : ui.formatNumber(v, { digits: app.getState().view.digits, ref: scales[j] });
  const unit = (c) => {
    const { force, length } = app.getState().view.units;
    return c === "T" || c.startsWith("M") ? ui.formatUnit("moment", { force, length }) : force;
  };
  const label = (c) => [c, unit(c)].filter(Boolean).join(" ");
  const address = (frame) => app.frameAddress(frame)?.frame ?? "–";
  const clearCharts = () => {
    charts.forEach((c) => c.destroy());
    charts.clear();
    zoomed.clear();
    grid?.destroy();
    grid = null;
    gridKey = null;
  };
  function state(title, help, capture?) {
    if (!title.startsWith("Loading")) afterReveal = null;
    clearCharts();
    diagrams = [];
    rows = [];
    const available = capture && app.fieldAvailability("memberForce", chain[0]?.id);
    root.replaceChildren(
      ui.createEmptyState({
        icon: "chart",
        title,
        help: available && available.status !== "captured" ? available.reason : help,
        action: available?.fix
          ? { label: "Configure recording…", onClick: () => app.requestCapture(available.fix) }
          : null,
      }).el,
    );
  }
  function cursor(value, scroll = false, station?: Station) {
    if (!rows.length || !Number.isFinite(value)) return;
    x = Math.max(0, Math.min(rows.at(-1).s, value));
    charts.forEach((chart) => chart.setCursor(x));
    if (!station)
      station = [...charts.values()]
        .flatMap((chart) => chart.extremes ?? [])
        .find((e) => e.r.critical && e.r.s === x)?.r;
    if (station?.critical) {
      const { component, value, bound } = station;
      caption.textContent =
        label(component) +
        " " +
        bound +
        " " +
        componentValue(value, diagrams[0].components.indexOf(component)) +
        " · x " +
        fmt(x) +
        " " +
        app.getState().view.units.length +
        " · F" +
        address(station.frame);
      return;
    }
    const i = station ? rows.indexOf(station) : rows.findIndex((r) => r.s >= x);
    if (i < 0) return;
    const b = rows[i],
      a = rows[Math.max(0, i - 1)];
    if ((b.restricted || a.restricted) && x !== b.s && x !== a.s) {
      caption.textContent =
        "Member loading is unknown. Interior values are available only at recorded stations.";
      return;
    }
    if (!station && x !== b.s) {
      let near = b.s - x < x - a.s ? b : a;
      for (const chart of charts.values())
        for (const { r } of chart.extremes ?? []) {
          if (r.critical && Math.abs(r.s - x) < Math.abs(near.s - x)) near = r;
        }
      return cursor(near.s, scroll, near);
    }
    const components = diagrams[0].components;
    caption.title = components.some((_, j) => !Number.isFinite((b.min ?? b.values)[j]))
      ? "— · not recorded at this station"
      : "";
    const at = (key, j) => b[key][j];
    const values = components.map(
      (c, j) =>
        label(c) +
        " " +
        (!Number.isFinite((b.min ?? b.values)[j])
          ? "—"
          : b.min
            ? componentValue(at("min", j), j) + "…" + componentValue(at("max", j), j)
            : componentValue(at("values", j), j)),
    );
    caption.textContent =
      "Station " +
      (b.i + 1) +
      " · x " +
      fmt(x) +
      " " +
      app.getState().view.units.length +
      "   ·   " +
      values.join("   ");
    grid?.select([i], { scroll, cursor: i });
  }
  function stationRows(diagrams) {
    const components = diagrams[0].components;
    let offset = 0;
    const rows: {
      restricted: boolean;
      discontinuity: boolean;
      s: number;
      i: number;
      tag: number;
      frame: number;
      values?: number[];
      min?: number[];
      max?: number[];
      minFrames?: number[];
      maxFrames?: number[];
      critical?: false;
    }[] = [];
    for (const d of diagrams) {
      const restricted = (d.interior ?? "interpolated") === "interpolated" && d.memberLoads !== false;
      d.stations.forEach((s, i) => {
        const ends = i === 0 || i === d.stations.length - 1;
        const known = ends ? components : (d.recordedComponents?.[i] ?? []);
        if (restricted && !known.length) return;
        const keep = (values?: ArrayLike<number>) =>
          values &&
          Array.from(values, (v, j) =>
            Number.isFinite(v) &&
            ((!restricted && d.interior !== "recorded") || known.includes(components[j]))
              ? v
              : NaN,
          );
        rows.push({
          restricted,
          discontinuity: (d.discontinuities ?? []).includes(s),
          s: s + offset,
          i,
          tag: d.tag,
          frame: d.frame,
          values: keep(d.values?.[i]),
          min: keep(d.min?.[i]),
          max: keep(d.max?.[i]),
          minFrames: d.minFrames?.[i],
          maxFrames: d.maxFrames?.[i],
        });
      });
      offset += d.stations.at(-1);
    }
    return rows;
  }
  function criticalStations(source, component) {
    const points: {
      critical: true;
      tag: number;
      component: string;
      bound: string;
      s: number;
      value: number;
      frame: number;
    }[] = [];
    let offset = 0;
    for (const d of source) {
      const i = d.components.indexOf(component);
      for (const [boundIndex, point] of (d.criticalExtrema?.[i] ?? []).entries()) {
        if (point)
          points.push({
            ...point,
            critical: true,
            tag: d.tag,
            component,
            bound: boundIndex ? "max" : "min",
            s: point.station + offset,
          });
      }
      offset += d.stations.at(-1);
    }
    return points;
  }
  let envelopeKey,
    envelopeData,
    envelopeDone = 0,
    envelopeError = false;
  const stepExport = button("Step CSV", () => csv(false));
  const envExport = button("Envelope CSV", () => csv(true));
  function updateExports() {
    const ready = !!envelopeData;
    envExport.disabled = !ready;
    envExport.title = ready
      ? "Export member envelope"
      : envelopeError
        ? "Envelope unavailable"
        : "Computing " + envelopeDone + " of " + chain.length + " members";
    envExport.setAttribute("aria-label", ready ? "Envelope CSV" : envExport.title);
    envExport.querySelector(".ui-btn-label").textContent =
      ready || envelopeError ? "Envelope CSV" : "Envelope CSV · " + envExport.title.toLowerCase();
  }
  async function prepareExport() {
    const s = app.getState(),
      key = JSON.stringify([
        s.run.id,
        s.run.status,
        s.run.firstFrame,
        s.fields.manifest.data?.fields.find((f) => f.id === "memberForce")?.count,
        chain.map((e) => e.id),
      ]);
    if (key === envelopeKey) return;
    envelopeKey = key;
    envelopeData = null;
    envelopeError = false;
    envelopeDone = 0;
    updateExports();
    if (["idle", "running", "starting"].includes(s.run.status)) return;
    const data = [];
    for (const e of chain) {
      const r = await loadMember(app, e, app.getPlayhead().frame, true);
      if (!alive || key !== envelopeKey) return;
      if (!r?.min) {
        envelopeError = true;
        updateExports();
        return;
      }
      data.push(r);
      envelopeDone++;
      updateExports();
    }
    envelopeData = data;
    updateExports();
    draw();
  }
  async function csv(env = app.getState().view.resultMode === "envelope") {
    if (!rows.length || !chain.length) return;
    const at = app.getPlayhead().frame,
      run = app.getState().run.id;
    const dataSource = env
      ? envelopeData
      : diagrams.every((d) => d.frame === at && !d.min)
        ? diagrams
        : await Promise.all(chain.map((e) => loadMember(app, e, at, false)));
    if (!dataSource?.length || dataSource.some((d) => !d || !!d.min !== env) || app.getState().run.id !== run)
      return;
    const stations = stationRows(dataSource);
    const data = [
      [
        ...frameKeys,
        "Element",
        "Station",
        "Distance " + app.getState().view.units.length,
        "Component",
        "Statistic",
        "Value",
        "Unit",
        "Station components",
      ],
    ];
    for (const r of stations)
      for (const [i, c] of dataSource[0].components.entries()) {
        for (const stat of env ? ["min", "max"] : ["step"]) {
          const value = (env ? r[stat] : r.values)[i];
          if (Number.isFinite(value))
            data.push([
              ...frameValues(app, env ? r[stat + "Frames"][i] : r.frame),
              r.tag,
              r.i + 1,
              r.s,
              c,
              stat,
              value,
              unit(c),
              dataSource[0].components.filter((_, j) => Number.isFinite((r.min ?? r.values)[j])).join(" "),
            ]);
        }
      }
    if (env)
      for (const c of dataSource[0].components)
        for (const point of criticalStations(dataSource, c)) {
          if (!stations.some((row) => row.tag === point.tag && row.s === point.s))
            data.push([
              ...frameValues(app, point.frame),
              point.tag,
              "Analytic",
              point.s,
              c,
              point.bound,
              point.value,
              unit(c),
              c,
            ]);
        }
    writeCSV(
      app,
      filename(env, at),
      { ...extra(dataSource), "result mode": env ? "envelope" : "step" },
      data,
    );
  }
  const filename = (env = !!rows[0]?.min, at = app.getPlayhead().frame) =>
    app.exportStem(
      "member-" + chain.map((e) => e.id).join("-") + "-" + (env ? "envelope" : "F" + address(at)),
    );
  const extra = (source = diagrams) => ({
    fields: [
      "memberForce",
      ...app
        .getState()
        .fields.manifest.data.fields.filter((f) => f.id.startsWith("sectionForce."))
        .map((f) => f.id),
    ],
    member: chain.map((e) => e.id),
    "stations per member": source.map((d) => d.stations.length),
    interior: source.map((d) => d.interior ?? "interpolated"),
  });
  async function png() {
    if (!charts.size) return;
    const file = filename(!!rows[0]?.min, diagrams[0]?.frame),
      header = app.exportHeader(extra());
    const images = await Promise.all(
      [...charts.values()].map(async (c) => createImageBitmap(await c.toPNG({ scale: 2 }))),
    );
    const out = document.createElement("canvas");
    out.width = Math.max(...images.map((i) => i.width));
    out.height = images.reduce((sum, i) => sum + i.height, 0);
    let y = 0;
    for (const image of images) {
      out.getContext("2d").drawImage(image, 0, y);
      y += image.height;
      image.close();
    }
    writePNG(out, file, header);
  }
  function toggle(c) {
    if (capacity === 1) {
      active = c;
      selected.add(c);
    } else if (charts.has(c)) selected.delete(c);
    else {
      selected.add(c);
      active = c;
    }
    lastKey = null;
    draw();
  }
  function holdRanges(components) {
    const s = app.getState(),
      k = JSON.stringify([
        s.run.id,
        s.run.firstFrame,
        s.view.resultMode,
        s.view.units,
        chain.map((e) => e.id),
        components,
      ]);
    if (k !== holdKey) {
      holdKey = k;
      holds.clear();
    }
    const extend = (c, v) => {
      if (!Number.isFinite(v)) return;
      const y = (c.startsWith("M") ? -1 : 1) * v,
        r = holds.get(c);
      holds.set(c, r ? [Math.min(r[0], y), Math.max(r[1], y)] : [Math.min(0, y), Math.max(0, y)]);
    };
    // The envelope bounds every frame, so once it is ready the scale stops changing.
    const sources = [diagrams];
    if (
      envelopeData?.length === chain.length &&
      envelopeData.every((d) => d.components.join() === components.join())
    )
      sources.unshift(envelopeData);
    for (const source of sources) {
      const stations = stationRows(source);
      components.forEach((c, j) => {
        for (const r of stations) {
          extend(c, (r.min ?? r.values)[j]);
          extend(c, (r.max ?? r.values)[j]);
        }
        for (const point of criticalStations(source, c)) extend(c, point.value);
      });
    }
  }
  function applyRange(c) {
    const chart = charts.get(c),
      r = holds.get(c);
    if (!chart || !r || zoomed.has(c) || !rows.length) return;
    const span = r[1] - r[0] || Math.abs(r[0]) || 1,
      pad = span * 0.15;
    chart.setView({ x0: rows[0].s, x1: rows.at(-1).s, y0: r[0] - pad, y1: r[1] + pad });
  }
  function draw() {
    if (!diagrams.length || !el.offsetWidth) return;
    const components = diagrams[0].components;
    if (diagrams.some((d) => d.components.join() !== components.join()))
      return state("Incompatible member components", "Choose members with matching local force components.");
    rows = stationRows(diagrams);
    scales = components.map((_, j) =>
      rows.reduce(
        (max, r) =>
          Math.max(max, Math.abs((r.min ?? r.values)[j]) || 0, Math.abs((r.max ?? r.values)[j]) || 0),
        0,
      ),
    );
    if (
      diagrams.length > 1 &&
      diagrams.some(
        (d) =>
          !d.axes ||
          !diagrams[0].axes ||
          d.axes.some((axis, i) => axis.some((v, j) => Math.abs(v - diagrams[0].axes[i][j]) > 1e-5)),
      )
    )
      return state(
        "Matching local axes required",
        "Capture local member axes and choose a line with matching orientation.",
      );
    const env = !!rows[0].min,
      available = components.filter((c) => selected.has(c)),
      visible =
        capacity === 1
          ? [components.includes(active) ? active : components[0]]
          : [active, ...available.filter((c) => c !== active)]
              .filter((c) => available.includes(c))
              .slice(0, capacity),
      key = [chain.map((e) => e.id), components, visible, env, rows.some((r) => r.restricted)].join("|");
    if (!body.isConnected || lastKey !== key) {
      clearCharts();
      lastKey = key;
      root.replaceChildren(bar, body, caption, footer);
      body.classList.toggle("is-compact", !showNumbers);
      plots.replaceChildren();
      aside.replaceChildren();
      nodes.replaceChildren(
        h("span", null, "i · Node " + chain[0].nodes[0]),
        h("span", null, "Node " + chain.at(-1).nodes[1] + " · j"),
      );
      bar.replaceChildren(
        h("strong", null, chain.length === 1 ? "Member " + chain[0].id : chain.length + " members"),
        ...components.map(
          (c) =>
            ui.createToggleButton({
              label: c,
              size: "sm",
              pressed: visible.includes(c),
              onChange: () => toggle(c),
            }).el,
        ),
        h("span", { class: "member-spacer" }),
        ui.createToggleButton({
          label: "Numbers",
          size: "sm",
          pressed: showNumbers,
          onChange: () => {
            showNumbers = !showNumbers;
            body.classList.toggle("is-compact", !showNumbers);
            grid?.destroy();
            grid = null;
            draw();
          },
        }).el,
        stepExport,
        envExport,
        button("PNG", png),
      );
      for (const c of visible) {
        const chart = ui.createChart({
          mode: "diagram",
          legend: false,
          yLabel: label(c),
          xTickLabels: c === visible.at(-1),
          minLeft: 68,
          onHover: (v) => cursor(v, true),
          onCursor: (v) => cursor(v, true),
          onView: (v) => {
            if (v) zoomed.add(c);
            else {
              zoomed.delete(c);
              applyRange(c);
            }
          },
        });
        const area = chart.el.querySelector<HTMLElement>(".ui-chart-plot");
        const memberChart = Object.assign(chart, { extremes: [] as MemberChart["extremes"] });
        area.addEventListener(
          "pointerdown",
          (event) => {
            if (event.button !== 0 || event.altKey || event.shiftKey) return;
            const v = chart.view(),
              m = chart.margins(),
              box = area.getBoundingClientRect();
            if (!v) return;
            for (const e of memberChart.extremes) {
              const px = box.left + m.l + ((e.r.s - v.x0) / (v.x1 - v.x0)) * (box.width - m.l - m.r);
              const py = box.top + m.t + ((v.y1 - e.ordinate) / (v.y1 - v.y0)) * (box.height - m.t - m.b);
              if (Math.hypot(px - event.clientX, py - event.clientY) > 8) continue;
              event.preventDefault();
              event.stopImmediatePropagation();
              cursor(e.r.s, true, e.r);
              app.seekFrame(e.f);
              break;
            }
          },
          true,
        );
        charts.set(c, memberChart);
        plots.append(chart.el);
      }
      if (!visible.length) plots.textContent = "Choose a force component above.";
    }
    const extrema = [];
    holdRanges(components);
    for (const [c, chart] of charts) {
      const j = components.indexOf(c),
        series = [],
        sign = c.startsWith("M") ? -1 : 1;
      let min = null,
        max = null;
      for (const r of rows) {
        const low = (r.min ?? r.values)[j],
          high = (r.max ?? r.values)[j];
        if (Number.isFinite(low) && (!min || low < min.v))
          min = { r, v: low, f: r.minFrames?.[j] ?? r.frame };
        if (Number.isFinite(high) && (!max || high > max.v))
          max = { r, v: high, f: r.maxFrames?.[j] ?? r.frame };
      }
      for (const r of criticalStations(diagrams, c)) {
        const item = { r, v: r.value, f: r.frame };
        if (r.bound === "min" && (!min || item.v < min.v)) min = item;
        if (r.bound === "max" && (!max || item.v > max.v)) max = item;
      }
      // Moment ordinates show the tension side downward. Preserve signed numbers in the grid.
      const line: { id: string; name: string; x: number[]; y: number[]; min?: number[]; max?: number[] } = {
        id: c,
        name: c,
        x: rows.map((r) => r.s),
        y: rows.map((r) => sign * (r.max ?? r.values)[j]),
      };
      if (env) {
        line.min = rows.map((r) => sign * (sign > 0 ? r.min : r.max)[j]);
        line.max = rows.map((r) => sign * (sign > 0 ? r.max : r.min)[j]);
      }
      const markers = [],
        markedBreaks = new Set();
      for (const r of rows.filter((r) => r.restricted || r.discontinuity)) {
        for (const value of env ? [r.min[j], r.max[j]] : [r.values[j]]) {
          if (!Number.isFinite(value)) continue;
          const label =
            r.discontinuity && !markedBreaks.has(r.s)
              ? "Load at " + fmt(r.s) + " " + app.getState().view.units.length
              : "";
          markers.push({ x: r.s, y: sign * value, label });
          if (r.discontinuity) markedBreaks.add(r.s);
        }
      }
      if (rows.some((r) => r.restricted)) {
        const expand = (vals, gap) => vals.flatMap((v, k) => (rows[k].restricted ? [v, gap] : [v]));
        line.x = line.x.flatMap((v, k) => (rows[k].restricted ? [v, v] : [v]));
        line.y = expand(line.y, NaN);
        if (env) {
          line.min = expand(line.min, NaN);
          line.max = expand(line.max, NaN);
        }
      }
      series.push(line);
      const governing = rows.some((r) => r.restricted) ? [] : [min, max].filter(Boolean);
      chart.extremes = governing.map((e) => ({ ...e, ordinate: sign * e.v }));
      // End values at i and j, labelled unless a governing mark already names the same point.
      const ends = [];
      for (const [end, r] of [
        ["i", rows[0]],
        ["j", rows.at(-1)],
      ] as const)
        for (const v of env ? [r.min[j], r.max[j]] : [r.values[j]]) {
          if (!Number.isFinite(v) || governing.some((e) => e.r.s === r.s && e.v === v)) continue;
          if (ends.some((m) => m.x === r.s && m.y === sign * v)) continue;
          ends.push({
            x: r.s,
            y: sign * v,
            dir: sign * v < 0 ? "down" : "up",
            label: end + " " + componentValue(v, j),
          });
        }
      chart.update({
        series,
        yLabel: sign < 0 ? "−" + label(c) : label(c),
        digits: app.getState().view.digits,
        markers: [
          ...markers,
          ...ends,
          ...governing.map((e) => ({
            x: e.r.s,
            y: sign * e.v,
            dir: sign * e.v < 0 ? "down" : "up",
            label: componentValue(e.v, j),
          })),
        ],
      });
      applyRange(c);
      if (!governing.length) continue;
      for (const [name, e] of [
        ["min", min],
        ["max", max],
      ])
        if (e)
          extrema.push({
            text: c + " " + name + " " + componentValue(e.v, j) + " @ " + fmt(e.r.s) + " · F" + address(e.f),
            ...e,
          });
    }
    const columns = [
      ...(chain.length > 1 ? [{ key: "tag", title: "Element", width: 64, get: (r) => String(r.tag) }] : []),
      {
        key: "i",
        title: "Stn",
        tip: "Station number along the member",
        width: 42,
        get: (r) => String(r.i + 1),
      },
      { key: "s", title: "Distance", width: 77, numeric: true, format: fmt },
      ...[...visible, ...components.filter((c) => !visible.includes(c))].map((c) => {
        const j = components.indexOf(c);
        return {
          key: c,
          title: c,
          unit: unit(c),
          tip: label(c) + " · local member axis",
          width: env ? 140 : 85,
          numeric: true,
          get: (r) =>
            !Number.isFinite((r.min ?? r.values)[j])
              ? "—"
              : env
                ? componentValue(r.min[j], j) + "…" + componentValue(r.max[j], j)
                : componentValue(r.values[j], j),
        };
      }),
    ];
    if (!showNumbers) {
      grid?.destroy();
      grid = null;
      aside.replaceChildren();
    } else if (!grid || gridKey !== key || extremaHost.children.length !== extrema.length) {
      grid?.destroy();
      gridKey = key;
      grid = ui.createDataGrid({
        rows,
        columns,
        rowHeight: 20,
        onSelect: (_, r) => r && cursor(r.s, false, r),
        onHover: (r) => r && cursor(r.s, false, r),
        label: "Member stations",
      });
      grid.el.addEventListener("pointerover", (event) => {
        const cell = event.target.closest('[role="gridcell"]');
        if (cell) cell.title = cell.textContent === "—" ? "not recorded at this station" : cell.textContent;
      });
      extremaHost = h("div", { class: "member-extrema" });
      aside.replaceChildren(grid.el, extremaHost);
      for (const e of extrema) {
        const b = Object.assign(
          button(e.text, () => {
            const item = b.extreme;
            cursor(item.r.s, true, item.r);
            app.seekFrame(item.f);
          }),
          { extreme: e },
        );
        extremaHost.append(b);
      }
    } else grid.update({ rows });
    if (showNumbers)
      extrema.forEach((e, i) => {
        const b = extremaHost.children[i] as HTMLButtonElement & { extreme: Extreme };
        b.extreme = e;
        b.firstElementChild.textContent = e.text;
      });
    const d = diagrams[0],
      axes = d.axes?.map((a, i) => "xyz"[i] + " (" + Array.from(a, fmt).join(", ") + ")").join(" · ");
    summary.textContent =
      "Local x i → j · +M below · " +
      (d.source === "end-force-envelope"
        ? "End-force envelope"
        : d.source === "section-forces"
          ? "Section records + end-force interpolation"
          : "Interpolated between end forces");
    if (rows.some((r) => r.restricted))
      summary.textContent =
        (d.interiorReason ?? "Unknown member loading.") + " Only recorded stations are shown.";
    else if (d.interior === "equilibrium")
      summary.textContent = "Local x i → j · +M below · equilibrium with factored member loads";
    const recorded = d.interior === "recorded" ? d.recordedComponents?.slice(1, -1) : null;
    const provenance = recorded?.length
      ? " · Interior station records: " +
        recorded
          .map((c, i) => fmt(d.stations[i + 1]) + " [" + (c.join(", ") || "interpolated") + "]")
          .join("; ")
      : "";
    footer.title =
      (axes ?? "Local axis vectors unavailable") +
      " · " +
      DIAGRAM_SIGN +
      " · Positive moments are drawn below on the tension side. " +
      (d.source === "end-force-envelope" ? "The band connects endpoint bounds only." : summary.textContent) +
      provenance;
    cursor(x);
    if (afterReveal) {
      const action = afterReveal;
      afterReveal = null;
      requestAnimationFrame(action);
    }
  }
  async function sync() {
    const token = ++generation;
    if (!el.offsetWidth) return;
    const s = app.getState(),
      g = app.currentModel().geometry;
    if (app.resultSuspension())
      return state("Member forces suspended", "Return to the analysis run to inspect member forces.");
    if (!g || !s.selection.elements.size)
      return state(
        s.selection.primary ? "Select a line element" : "Pick a member",
        "Click a beam or column in the viewport or model tree.",
      );
    chain = orderedMembers(g, s.selection.elements);
    if (!chain.length)
      return state(
        "Select a continuous member line",
        "Pick a beam or column, or a straight chain of members sharing i → j orientation.",
      );
    if (!s.run.id || !s.run.count)
      return state("Run the analysis", "Capture local member forces to inspect a diagram.", true);
    if (!body.isConnected || chain.map((e) => e.id).join() !== diagrams.map((d) => d.tag).join())
      state("Loading member forces", "Reading member stations.");
    // Track the frame actually on screen (shownFrame), not the one still buffering, so the
    // diagram stays locked to the model; then warm the steps just ahead so playback does not
    // stall one server round trip behind on every frame.
    const head = app.getPlayhead(),
      at = head.shownFrame >= s.run.firstFrame ? head.shownFrame : head.frame,
      envelope = s.view.resultMode === "envelope";
    if (!envelope) {
      const dir = s.playback.mode === "playing" ? Math.sign(s.playback.speed) : 0;
      for (let k = 1; dir && k <= 3; k++) {
        const f = at + dir * k;
        if (f < s.run.firstFrame || f >= s.run.count) break;
        for (const e of chain) void app.loadMemberDiagram(e.id, f, false);
      }
    }
    try {
      const sources = await Promise.all(chain.map((e) => loadMember(app, e, at, envelope)));
      if (token !== generation || !alive) return;
      if (sources.some((d) => !d))
        return state("Member result unavailable", "No retained sample at this frame.", true);
      diagrams = sources;
      void prepareExport();
      draw();
    } catch (e) {
      if (token === generation)
        state("Member result unavailable", "The member diagram could not be read.", true);
    }
  }
  function queue() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(sync);
  }
  el.append(root);
  let visible = false;
  const observer = new ResizeObserver(() => {
    const next = !!el.offsetWidth;
    const count = Math.max(1, Math.floor((el.clientHeight - 72) / 105));
    if (next && !visible) queue();
    else if (next && count !== capacity) {
      capacity = count;
      draw();
    }
    capacity = count;
    visible = next;
  });
  observer.observe(el);
  cleanup.push(() => observer.disconnect());
  cleanup.push(
    app.select(resultDomainKey, () => {
      generation++;
      envelopeKey = null;
      envelopeData = null;
      afterReveal = null;
      clearCharts();
      chain = [];
      diagrams = [];
      rows = [];
      root.replaceChildren();
      queue();
    }),
    app.select((s) => s.selection, queue),
    app.select((s) => s.modes, queue),
    app.select((s) => [s.run.count > 0, s.run.outcome, s.view.resultMode].join("|"), queue),
    app.select((s) => s.fields.manifest.data, queue),
    app.select(
      (s) => s.view.units,
      () => {
        lastKey = null;
        draw();
      },
    ),
    app.select((s) => s.view.digits, draw),
    app.subscribePlayhead(() => {
      if (app.getState().view.resultMode === "step") queue();
    }),
  );
  for (const [id, title, run] of [
    ...DIAGRAM_COMPONENTS.map((c) => ["toggle-" + c, "Toggle " + c, () => toggle(c)] as const),
    ["csv", "Export stations as CSV", csv],
    ["csv-step", "Export current member step CSV", () => csv(false)],
    ["csv-envelope", "Export member envelope CSV", () => csv(true)],
    ["png", "Export diagrams as PNG", png],
  ] as const)
    cleanup.push(
      app.registerCommand({
        id: "member." + id,
        title,
        group: "Member",
        run: () => {
          const waitForData = !el.offsetWidth && (id.startsWith("csv") || id === "png");
          app.runCommand("focus.member");
          if (waitForData) {
            afterReveal = run;
            queue();
          } else run();
        },
      }),
    );
  return () => {
    alive = false;
    generation++;
    cancelAnimationFrame(raf);
    cleanup.forEach((f) => f());
    clearCharts();
    el.replaceChildren();
  };
}
export default { id: "member", panels: [{ title: "Member", slot: "bottom", mount }] } satisfies Feature;
