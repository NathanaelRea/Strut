type ProfileBounds = {
  min: Record<string, number[]>;
  max: Record<string, number[]>;
  minFrames: Record<string, number[]>;
  maxFrames: Record<string, number[]>;
  localDriftMinNodes?: number[][];
  localDriftMaxNodes?: number[][];
};

import { motionAxisLabel } from "../../state/monitor.js";
import type { Level } from "../../contract.js";
import * as ui from "../../ui/index.js";

import { displacementProfiles } from "./displacements.js";
import {
  coverageLabel,
  button,
  address,
  axes,
  h,
  modal,
  number,
  option,
  select,
  selectLevel,
  units,
} from "./common.js";
import { frameKeys, frameValues, stem, writeCSV, writePNG } from "./export.js";
import { editDatum, datumLabel } from "./common.js";

const quantities = [
  ["shear", "Storey shear", "force"],
  ["overturningMoment", "Overturning moment", "moment"],
  ["localDrift", "Governing local drift", ""],
  ["displacement", "Mean level translation", "length"],
];

export function profiles(app, host, controls, refresh, hasForces) {
  const meta = app.getState().organization.metadata.data,
    levels = app.levels(),
    byId = new Map<string, Level>(levels.map((l) => [l.id, l]));
  const meanDrift = ["drift", "Drift of mean translation", ""];
  const forceKey = (key) => key === "shear" || key === "overturningMoment";
  function coverage(key, data?) {
    const force = forceKey(key);
    const c = force ? data?.coverage : data?.displacementCoverage;
    return coverageLabel(app, force ? "elementForce" : "nodeDisplacement", c);
  }
  let motionProfiles;
  const directions = meta.verticalAxis === 1 ? [0] : [0, 1];
  let choice = directions.length > 1 && host.parentElement.clientWidth >= 860 ? "both" : "0";
  let lastProfile, lastEnvelope, lastMode, lastFrame, lastUnits;
  // The last profile with data and its frame. While the playhead's profile loads, the charts
  // keep showing it so scrubbing and live runs never blank the tiles.
  let shown = null,
    disposed = false;
  // Fixed value axes for the current direction, mode and units; the band or live growth only
  // widens them.
  const holdKey = () =>
    [choice, app.getState().view.resultMode, JSON.stringify(app.getState().view.units)].join("|");
  const direction = select(
    [
      ...directions.map((i) => option(String(i), axes[i])),
      ...(directions.length > 1 ? [option("both", "X + Y")] : []),
    ],
    choice,
    (v) => {
      choice = v;
      lastFrame = null;
      update();
    },
    "Horizontal direction",
  );
  const level = select(
    levels.map((l) => option(l.id, l.name || l.id)),
    null,
    (id) => selectLevel(app, byId.get(id)),
    "Select level",
  );
  level.update({ placeholder: "Select level" });
  controls.append(direction.el, level.el);
  function resolvedDatum() {
    const ref = app.storeyDatum();
    const point =
      app.storeyProfile()?.data?.about ??
      app.storeyEnvelope()?.data?.about ??
      (ref.mode === "centroid" ? null : ref.point);
    return { mode: ref.mode, point };
  }
  const datum = () => {
    const ref = resolvedDatum();
    return ref.point ? datumLabel(ref) : "about model centroid";
  };
  function momentAxis(dir) {
    const series = (app.storeyProfile()?.data ?? app.storeyEnvelope()?.data)?.momentSeries;
    return (
      series?.find((item) => item.response === axes[dir])?.axis ??
      (meta.verticalAxis === 1 ? "Mz" : dir === 0 ? "My" : "Mx")
    );
  }
  const componentName = (key, dir) =>
    key === "overturningMoment" ? momentAxis(dir) + " (" + axes[dir] + " response)" : axes[dir];
  const componentIndex = (key, dir) =>
    key === "overturningMoment" ? "xyz".indexOf(momentAxis(dir)[1]) : dir;
  const datumButton = button(datum(), () => editDatum(app.storeyDatum(), (ref) => app.setStoreyDatum(ref)));
  const stepExport = button("Step CSV", () => exportCSV(false));
  const envExport = button("Envelope CSV", () => exportCSV(true));
  // On partial runs show governing values and their frame numbers alongside
  // the recorded line without changing the result mode of the whole model.
  let showStep = false;
  const partialView = button("Show step", () => {
    showStep = !showStep;
    update();
  });
  controls.append(datumButton, partialView, stepExport, envExport);
  const charts = [],
    grid = h("div", { class: "storeys-profiles" });

  const progressBar = ui.createProgressBar({ size: "sm", label: "Storey envelope" });
  const note = h("span"),
    foot = h("div", { class: "storeys-note" }, note, progressBar.el);
  host.append(grid, foot);
  function tile(title, props) {
    const chart = ui.createChart({ legend: false, ...props });
    const head = h("strong", {}, title),
      readout = h("div", { class: "storeys-readout" });
    const section = h("section", {}, head, chart.el, readout);
    grid.append(section);
    return { chart, head, readout, section };
  }
  for (const [key, label] of quantities) {
    if (!hasForces && ["shear", "overturningMoment"].includes(key)) {
      const manifest = app.getState().fields.manifest;
      const availability = app.fieldAvailability("elementForce");
      const message =
        availability.reason ||
        (manifest.unsupported
          ? "Global element forces are unavailable with this engine."
          : manifest.error || "Global element forces were not captured.");
      grid.append(
        h(
          "section",
          {},
          h("strong", {}, label),
          h(
            "div",
            { class: "storeys-missing" },
            h("span", {}, message),
            h("small", {}, coverage(key)),
            availability.fix && button("Configure recording…", () => app.requestCapture(availability.fix)),
          ),
        ),
      );
      charts.push(null);
      continue;
    }
    charts.push(
      tile(label, {
        mode: "profile",
        yLabel: "Height",
        yUnit: units(app).length,
        onCursor: (z) => {
          const l = levels.find((l) => l.z === z);
          if (l) {
            level.update({ value: l.id });
            selectLevel(app, l);
          }
        },
      }),
    );
  }
  // Label a shared elevation scale. Keep enough space between labels for a tower.
  const axisRail = h("aside", { class: "storeys-levels", "aria-label": "Level elevations" });
  grid.prepend(axisRail);
  let labelKey;
  function labelAxis() {
    const visible = charts.find((tile) => tile && !tile.chart.el.hidden);
    if (!visible) {
      axisRail.replaceChildren();
      labelKey = null;
      return;
    }
    const chart = visible.chart,
      bounds = chart.view(),
      plot = chart.el.querySelector("canvas"),
      margins = chart.margins();
    if (!bounds || !plot) return;
    const area = plot.getBoundingClientRect(),
      top = area.top - axisRail.getBoundingClientRect().top + margins.t;
    const height = area.height - margins.t - margins.b;
    if (height <= 0 || bounds.y1 <= bounds.y0) return;
    const key = [top, height, bounds.y0, bounds.y1].join();
    if (labelKey === key) return;
    labelKey = key;
    axisRail.replaceChildren();
    const count = Math.min(levels.length, Math.max(2, Math.floor(height / 22)));
    for (let k = 0; k < count; k++) {
      const l = levels[Math.round((k * (levels.length - 1)) / (count - 1))];
      const y = top + (height * (bounds.y1 - l.z)) / (bounds.y1 - bounds.y0);
      if (y < top - 1 || y > top + height + 1) continue;
      const b = ui.createButton({
        size: "sm",
        variant: "ghost",
        label: l.name || l.id,
        onClick: () => selectLevel(app, l),
      }).el;
      b.title = (l.name || l.id) + " · " + number(app, l.z) + " " + units(app).length;
      b.style.top = y + "px";
      axisRail.append(b);
    }
  }
  const observer = new ResizeObserver(() => requestAnimationFrame(labelAxis));
  observer.observe(grid);
  let motionAxis = null;
  let motion = null;
  let motionOptions = "";
  let motionTimeUnit = "";
  const motionSelect = select(
    [],
    null,
    (value) => {
      motionAxis = value;
      update();
    },
    "Storey motion channel",
  );
  controls.append(motionSelect.el);
  const input = tile("Input motion", {
    series: [],
    onCursor: (t) => app.seekTime(t),
  });
  function paintMotion() {
    const motions = app.inputMotions();
    const next = motions.find((item) => String(item.axis) === motionAxis) ?? motions[0] ?? null;
    const timeUnit = units(app).time;
    const key = JSON.stringify([next?.axis, motions.map((item) => item.axis)]);
    motionSelect.el.hidden = motions.length < 2;
    if (key !== motionOptions) {
      motionOptions = key;
      motionSelect.update({
        value: next ? String(next.axis) : null,
        options: motions.map((item) => option(String(item.axis), motionAxisLabel(item.axis))),
      });
    }
    input.section.style.display = next ? "" : "none";
    input.chart.setCursor(app.getPlayhead().time);
    if (next === motion && timeUnit === motionTimeUnit) return;
    if (!!motion !== !!next) lastFrame = null;
    motion = next;
    motionTimeUnit = timeUnit;
    if (!motion) return;
    input.head.textContent = "Input motion · " + motionAxisLabel(motion.axis);
    input.chart.update({
      series: [{ id: "input", name: "Acceleration", x: motion.times, y: motion.acceleration }],
      yUnit: motion.units,
      xUnit: timeUnit,
      holdKey: motion.axis,
    });
  }
  const stopMotion = app.select(
    () => app.inputMotions(),
    () => update(),
  );
  function method() {
    const errors = (app.storeyProfile()?.data?.rows ?? []).filter((row) => row.error);
    modal(
      "Storey response definitions",
      h(
        "div",
        {},
        errors.length > 0 &&
          h(
            "p",
            {},
            errors.map((row) => (byId.get(row.level)?.name || row.level) + " · " + row.error).join(". "),
          ),
        h(
          "p",
          {},
          meta.levelSource === "sidecar"
            ? "Level names and elevations come from the model sidecar."
            : "Levels group distinct node elevations rounded to six decimal places on global " +
                axes[meta.verticalAxis] +
                ".",
        ),
        h(
          "p",
          {},
          "At each level, global end forces are summed at nodes on the plane for elements extending above it. Overturning moment for X loading is My, and for Y loading is Mx (Mz in 2D), about " +
            datum() +
            ". Signs follow global axes.",
        ),
        h(
          "p",
          {},
          "Mean level translation averages all level nodes. Drift of mean translation divides the change between adjacent level means by storey height. Governing local drift is the signed drift of the node pair with the largest absolute drift in the selected direction. The band spans the minimum and maximum at each level across the retained frames used for the profile.",
        ),
      ),
    );
  }
  // Warm adjacent profiles in playback order. Publish only samples that the
  // displayed frame has reached, even when transfers finish out of order.
  const PREFETCH = 3;
  function requestProfile(frame) {
    if (frame < app.getState().run.firstFrame || app.storeyProfile(frame)) return;
    void app.loadStoreyProfile(frame).then((result) => {
      if (disposed) return;
      // Publish a finished frame only while the one on screen still has nothing, so a late
      // prefetch never yanks the charts backward off the current step.
      const head = app.getPlayhead(),
        s = app.getState();
      const target = head.shownFrame >= s.run.firstFrame ? head.shownFrame : head.frame;
      const dir = s.playback.mode === "playing" ? Math.sign(s.playback.speed) : 1;
      if (
        result?.data &&
        s.playback.mode !== "paused" &&
        !app.storeyProfile(target)?.data &&
        (target - frame) * dir >= 0 &&
        (!shown || (frame - shown.frame) * dir > 0 || (shown.frame - target) * dir > 0)
      )
        shown = { p: result, frame };
      refresh();
    });
  }
  function warm(frame, request) {
    const { playback, run } = app.getState();
    const dir = playback.mode === "playing" ? Math.sign(playback.speed) : 0;
    if (!dir) return;
    for (let k = 1; k <= PREFETCH; k++) {
      const f = frame + dir * k;
      if (f < run.firstFrame || f >= run.count) break;
      request(f);
    }
  }
  function update() {
    paintMotion();
    const head = app.getPlayhead(),
      s = app.getState();

    const field = s.fields.manifest.data?.fields.find((f) => f.id === "elementForce");
    const following = s.playback.mode === "follow-live" && s.run.status === "running";
    const target = head.shownFrame >= s.run.firstFrame ? head.shownFrame : head.frame;
    // Recorder data can trail displacements. During live playback ask only for
    // samples known to exist, keeping one transfer in flight per panel.
    const at =
      following && field?.count && field.option.history && !field.historyStopped
        ? s.run.firstFrame +
          Math.min(field.count - 1, Math.floor((target - s.run.firstFrame) / field.option.interval)) *
            field.option.interval
        : target;
    if (at < s.run.firstFrame) return;
    const forceProfile = app.storeyProfile(at);
    let p = forceProfile;
    if (forceProfile?.error || forceProfile?.unsupported) {
      motionProfiles ??= displacementProfiles(app, levels, meta.verticalAxis, refresh);
      p = motionProfiles.get(at);
      if (!p) void motionProfiles.load(at);
      warm(at, (f) => {
        if (!motionProfiles.get(f)) void motionProfiles.load(f);
      });
    } else {
      requestProfile(at);
      warm(at, requestProfile);
    }
    if (p?.data) shown = { p, frame: at };
    else if (shown && !p?.error && !p?.unsupported) p = shown.p;
    else shown = null;
    const profileFrame = shown?.frame ?? at;
    // The envelope endpoint reads retained frames directly. A stale field
    // manifest must not leave a stopped analysis waiting for another step.
    const complete = !["running", "starting"].includes(s.run.status);
    let e = app.storeyEnvelope();
    if (complete && !e?.status && s.run.count > s.run.firstFrame) {
      void app.loadStoreyEnvelope();
      e = app.storeyEnvelope();
    }
    const ready = !!e?.ready;
    const partial = s.run.status === "cancelled" || s.run.status === "failed";
    if (!partial) showStep = false;
    const peaks = ready && partial && s.view.resultMode === "step";
    partialView.hidden = !peaks;
    partialView.querySelector(".ui-btn-label").textContent = showStep ? "Show peaks" : "Show step";
    const mode = peaks && !showStep ? "envelope" : s.view.resultMode;
    const computing = !complete
      ? "Available after the run ends"
      : "Computing " + (e?.done ?? 0) + " of " + (e?.total ?? field?.count ?? s.run.count);
    progressBar.el.hidden = !complete || ready || e?.status === "error";
    progressBar.update({ value: (e?.done ?? 0) / (e?.total || field?.count || 1) });
    envExport.disabled = !ready;
    const envelopeError = e?.status === "error" ? "The storey envelope could not be read." : "";
    const thinned = (e?.data?.coverage ?? app.fieldCoverage("elementForce")).interval > 1;
    envExport.title = ready ? "Export envelope · " + coverage("shear", e?.data) : envelopeError || computing;
    envExport.querySelector(".ui-btn-label").textContent =
      ready && thinned
        ? "Thinned envelope CSV"
        : ready || envelopeError
          ? "Envelope CSV"
          : "Envelope CSV · " + computing.toLowerCase();
    envExport.setAttribute(
      "aria-label",
      ready ? envExport.textContent.trim() : "Envelope CSV · " + envExport.title,
    );
    stepExport.disabled = !p?.data;
    datumButton.querySelector(".ui-btn-label")?.replaceChildren(datum());
    datumButton.title = datum();
    if (
      lastProfile === p &&
      lastEnvelope === e &&
      lastMode === mode &&
      lastFrame === at &&
      lastUnits === s.view.units
    )
      return;
    lastProfile = p;
    lastEnvelope = e;
    lastMode = mode;
    lastFrame = at;
    lastUnits = s.view.units;
    const env = new Map<string, ProfileBounds>(
      ready && e?.data?.rows ? e.data.rows.map((r) => [r.level, r]) : [],
    );
    const active = choice === "both" ? directions : [+choice];
    const rows = p?.data?.rows ?? (ready ? e?.data?.rows : []) ?? [];
    charts.forEach((tile, j) => {
      if (!tile) return;
      const { chart, head, readout } = tile;
      const [key, title, u] = quantities[j],
        unit = units(app)[u];
      head.textContent =
        title +
        (key === "overturningMoment"
          ? " · " + active.map((dir) => componentName(key, dir)).join(" / ") + " · " + datum()
          : "") +
        (unit ? " · " + unit : "");
      let peak;
      const seriesKeys = key === "localDrift" ? [key, "drift"] : [key];
      const series = seriesKeys.flatMap((seriesKey) =>
        active.map((dir) => {
          const i = componentIndex(key, dir);
          const x = [],
            y = [],
            min = [],
            max = [];
          for (const row of rows) {
            const b = env.get(row.level),
              current = row[seriesKey]?.[i],
              lo = b?.min[seriesKey]?.[i],
              hi = b?.max[seriesKey]?.[i];
            x.push(current ?? NaN);
            y.push(row.z);
            min.push(lo ?? NaN);
            max.push(hi ?? NaN);
            const candidates =
              mode === "envelope"
                ? [
                    [lo, b?.minFrames[seriesKey]?.[i]],
                    [hi, b?.maxFrames[seriesKey]?.[i]],
                  ]
                : [[current, profileFrame]];
            for (const [value, frame] of candidates)
              if (
                seriesKey === key &&
                Number.isFinite(value) &&
                (!peak || Math.abs(value) > Math.abs(peak.value))
              )
                peak = {
                  value,
                  frame,
                  level: row.level,
                  z: row.z,
                  dir,
                  pair:
                    mode === "envelope"
                      ? (value === lo ? b.localDriftMinNodes : b.localDriftMaxNodes)?.[i]
                      : row.localDriftNodes?.[i],
                };
          }
          const name =
            seriesKeys.length > 1
              ? (seriesKey === "drift" ? "Mean " : "Local ") + axes[dir]
              : componentName(key, dir);
          return { id: name, name, x, y, ...(ready ? { min, max } : {}) };
        }),
      );
      if (key === "localDrift") {
        chart.el.onpointermove = (event) => {
          const canvas = chart.el.querySelector("canvas"),
            view = chart.view();
          if (!canvas || !view) return;
          const rect = canvas.getBoundingClientRect(),
            margins = chart.margins();
          const z =
            view.y1 -
            ((event.clientY - rect.top - margins.t) * (view.y1 - view.y0)) /
              (rect.height - margins.t - margins.b);
          const row = rows.reduce(
            (best, r) => (!best || Math.abs(r.z - z) < Math.abs(best.z - z) ? r : best),
            null,
          );
          if (!row) return;
          const bound = env.get(row.level);
          chart.el.title = active
            .flatMap((i) => {
              const label = axes[i] + " · " + (byId.get(row.level)?.name ?? row.level);
              const pairs =
                mode === "envelope"
                  ? [
                      ["min", bound?.localDriftMinNodes?.[i]],
                      ["max", bound?.localDriftMaxNodes?.[i]],
                    ]
                  : [["step", row.localDriftNodes?.[i]]];
              return pairs
                .filter(([, pair]) => pair)
                .map(([stat, pair]) => label + " " + stat + " · nodes " + pair.join(" → "));
            })
            .join("\n");
        };
      }
      // Hide a tile only when it has nothing to show at all; while data is pending keep it laid out.
      const hasValues =
        !!peak ||
        series.some((item) => [item.x, item.min, item.max].some((values) => values?.some(Number.isFinite)));
      if (!hasValues && (p?.data || p?.error || ready)) chart.el.hidden = true;
      else if (hasValues) chart.el.hidden = false;
      const markers: { x: number; y: number; color?: string }[] = peak ? [{ x: peak.value, y: peak.z }] : [];
      if (key === "localDrift") {
        series.forEach((item, j) => {
          const finite = item.x.filter(Number.isFinite);
          if (finite.length !== 1) return;
          const i = item.x.indexOf(finite[0]);
          markers.push({
            x: item.x[i],
            y: item.y[i],
            color: getComputedStyle(host)
              .getPropertyValue("--plot-" + (j + 1))
              .trim(),
          });
        });
      }
      chart.update({
        series,
        legend: key === "localDrift",
        xLabel:
          key === "overturningMoment" ? active.map((dir) => componentName(key, dir)).join(" / ") : title,
        xUnit: unit,
        digits: s.view.digits,
        markers,
        holdKey: holdKey(),
      });
      readout.replaceChildren();
      if (peak) {
        const l = byId.get(peak.level),
          a = app.frameAddress(peak.frame);
        const jump = ui.createButton({
          size: "sm",
          variant: "ghost",
          label:
            componentName(key, peak.dir) +
            " " +
            number(app, peak.value) +
            " · " +
            (l?.name || peak.level) +
            (mode === "envelope" ? " · F" + a?.frame : ""),
          onClick: () => {
            selectLevel(app, l);
            app.seekFrame(peak.frame);
          },
        });
        jump.el.title =
          address(app, peak.frame) +
          (peak.pair ? " · nodes " + peak.pair.join(" → ") : "") +
          (key === "overturningMoment" ? " · " + datum() : "");
        readout.append(jump.el);
        if (key === "overturningMoment") readout.append(h("small", {}, datum()));
      } else if (mode === "envelope" && !ready) readout.textContent = envelopeError || computing;
      else if (key === "localDrift" && rows.length) {
        readout.textContent = "No governing node pair at these levels";
      } else {
        const field = key === "shear" || key === "overturningMoment" ? "elementForce" : "nodeDisplacement";
        const availability = app.fieldAvailability(field);
        readout.textContent =
          availability.status === "captured" ? "No retained sample at this level" : availability.reason;
        if (availability.fix)
          readout.append(button("Configure recording…", () => app.requestCapture(availability.fix)));
      }
      const bandCoverage = coverage(key, e?.data);
      const basis = forceKey(key) ? e?.data?.coverage : e?.data?.displacementCoverage;
      const band =
        basis?.interval > 1
          ? "Thinned envelope"
          : basis?.total > 0 && basis.frames === basis.total
            ? "All-step envelope"
            : "Envelope";
      const historyCoverage = coverage(key);
      const text = ready
        ? band +
          " · " +
          bandCoverage +
          (historyCoverage !== bandCoverage ? " · History · " + historyCoverage : "")
        : historyCoverage;
      readout.append(h("small", { title: text }, text));
    });
    requestAnimationFrame(labelAxis);
    const progress =
      e?.status === "loading"
        ? computing
        : e?.data
          ? thinned
            ? "Force band from thinned history"
            : "Band · min–max"
          : !hasForces && mode === "step"
            ? ""
            : "Envelope pending";
    note.textContent = [
      s.run.outcome !== "completed" && s.run.status,
      address(app, profileFrame),
      choice === "both" && "X blue · Y orange",
      forceProfile?.unsupported
        ? "Force profile unavailable with this engine"
        : forceProfile?.error || p?.error || (p?.data ? "Line · recorded step" : "Reading profile…"),
      p?.data?.rows.some((row) => row.error) && "Some level cuts unavailable · see Details",
      envelopeError || progress,
      peaks && !showStep && "Peaks over retained steps",
      !motion &&
        s.run.calls.some((call) => call.kind === "transient") &&
        "Input motion unavailable for this run",
    ]
      .filter(Boolean)
      .join("   ·   ");
  }
  function exportCSV(envelope = false) {
    const at = shown?.frame ?? app.getPlayhead().frame,
      e = app.storeyEnvelope();
    if (envelope && !e?.ready) return;
    const profile = envelope ? e.data : (app.storeyProfile(at)?.data ?? motionProfiles?.get(at)?.data);
    if (!profile) return;
    const rows = [
      [
        ...frameKeys,
        "Level",
        "Elevation",
        "Quantity",
        "Component",
        "Unit",
        "Datum",
        "About X",
        "About Y",
        "About Z",
        "Statistic",
        "Value",
        "Governing node pair",
        "Coverage",
      ],
    ];
    for (const row of profile.rows)
      for (const [key, title, unit] of [...quantities, meanDrift])
        for (const dir of directions) {
          const i = componentIndex(key, dir);
          for (const stat of envelope ? ["min", "max"] : ["step"]) {
            const val = (envelope ? row[stat]?.[key] : row[key])?.[i];
            if (!Number.isFinite(val)) continue;
            rows.push([
              ...frameValues(app, envelope ? row[stat + "Frames"][key][i] : at),
              byId.get(row.level)?.name ?? row.level,
              row.z,
              title,
              componentName(key, dir),
              units(app)[unit],
              key === "overturningMoment" ? datum() : "",
              ...(key === "overturningMoment" ? (resolvedDatum().point ?? ["", "", ""]) : ["", "", ""]),
              stat,
              Number(val.toPrecision(7)),
              key === "localDrift"
                ? (envelope
                    ? row[stat === "min" ? "localDriftMinNodes" : "localDriftMaxNodes"]
                    : row.localDriftNodes)?.[i]?.join(" → ")
                : "",
              coverage(key, profile),
            ]);
          }
        }
    const thinned = envelope && profile.coverage?.interval > 1;
    writeCSV(
      app,
      stem(app, thinned ? "storeys-thinned" : "storeys", envelope),
      {
        fields: ["elementForce", "nodeDisplacement"],
        datum: datum(),
        "force history": coverage("shear"),
        "displacement history": coverage("displacement"),
        "force result":
          !envelope && !profile.rows.some((r) => r.shear)
            ? "No force or moment recorded at this frame"
            : coverage("shear", profile),
        "result mode": thinned ? "envelope · thinned force history" : envelope ? "envelope" : "step",
      },
      rows,
    );
  }
  async function png() {
    const envelope = lastMode === "envelope";
    if (envelope && !app.storeyEnvelope()?.ready) return;
    const file = stem(app, "storeys", envelope),
      header = app.exportHeader({ fields: ["elementForce", "nodeDisplacement"], datum: datum() });
    const items = [...charts.filter((t) => t && !t.chart.el.hidden), ...(motion ? [input] : [])],
      bitmaps = await Promise.all(
        items.map(async (t) => createImageBitmap(await t.chart.toPNG({ scale: 2 }))),
      );
    if (!items.length) return;
    const c = document.createElement("canvas");
    c.width = bitmaps.reduce((n, b) => n + b.width, 0);
    c.height = Math.max(...bitmaps.map((b) => b.height)) + 72;
    const ctx = c.getContext("2d");
    ctx.fillStyle = getComputedStyle(host).getPropertyValue("--panel");
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = getComputedStyle(host).color;
    ctx.font = "20px system-ui";
    let x = 0;
    items.forEach((t, i) => {
      ctx.fillText(t.head.textContent, x + 8, 24);
      ctx.drawImage(bitmaps[i], x, 32);
      ctx.fillText(t.readout.textContent, x + 8, c.height - 8);
      x += bitmaps[i].width;
      bitmaps[i].close();
    });
    writePNG(c, file, header);
  }
  function chooseDirection() {
    choice = directions.length === 1 ? "0" : { "0": "1", "1": "both", both: "0" }[choice];
    direction.update({ value: choice });
    lastFrame = null;
    update();
  }
  return {
    update,
    method,
    direction: chooseDirection,
    level: () => level.el.click(),
    csv: () => exportCSV(lastMode === "envelope"),
    stepCSV: () => exportCSV(false),
    envelopeCSV: () => exportCSV(true),
    datum: () => datumButton.click(),
    separateExports: true,
    pngUnavailable: () => (lastMode === "envelope" && envExport.disabled ? envExport.title : undefined),
    png,
    destroy() {
      disposed = true;
      observer.disconnect();
      stopMotion();
      motionSelect.destroy();
      direction.destroy();
      level.destroy();
      progressBar.destroy();
      [...charts, input].filter(Boolean).forEach((t) => t.chart.destroy());
    },
  };
}
