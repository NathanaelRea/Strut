// Material response: the real recorded stress-strain path for a selected element's material,
// drawn against the idealized backbone so the two can be compared at a glance. Trusses record one
// material (materialStressStrain); fibre sections record one series per fibre (fiberStressStrain.P),
// so the fibre whose position carries the open material is matched and offered for picking. The
// plot is built only when its inputs change; the playhead moves a single cursor dot, so live runs
// and scrubbing never rebuild it. When nothing was recorded the card still shows the backbone and
// offers to capture the quantity on the next run. Everything here reads the app's public APIs only.
import { backbone, engineeringPoints } from "../../state/material-curve.js";
import * as ui from "../../ui/index.js";

import { onWidth, px, svg } from "./diagram-common.js";
import { MATERIAL_LIVE_POLL_MS } from "../../tuning.js";

type Pt = { strain: number; stress: number };
type Series = {
  key: string;
  field: string;
  label: string;
  location: string;
  pair: number;
  radius: number;
};
export type MaterialContext = {
  elementTag: number;
  elementType: string;
  materialTag: string;
  materialType: string;
  materialProp: Record<string, unknown> | null | undefined;
  sectionTags: string[];
  // Fibre positions already loaded for this element's sections, with the material at each.
  sectionFibres: { y: number; z: number; material: string }[];
};

const W_MIN = 220,
  H = 168,
  L = 46,
  R = 12,
  T = 20,
  B = 34;

const positionKey = (y: number, z: number) => [y, z].map((v) => Number(v.toPrecision(7))).join(",");

export function createMaterialResponse(app) {
  const el = ui.h("div", { class: "insp-matresp", hidden: true });
  const host = ui.h("div", { class: "insp-matresp-plot" });
  const caption = ui.h("div", { class: "insp-matresp-caption" });
  const compare = ui.h("input", { type: "checkbox" }) as HTMLInputElement;
  const reference = ui.h(
    "label",
    { class: "insp-reference", hidden: true },
    compare,
    "Compare with reference",
  );
  compare.onchange = () => {
    render();
    tick(app.getPlayhead());
  };
  const controls = ui.h("div", { class: "insp-matresp-controls" });
  const status = ui.h("div", { class: "insp-matresp-status", hidden: true });
  el.append(
    ui.h(
      "div",
      { class: "insp-matresp-head" },
      ui.h("span", { class: "insp-matresp-title" }, "Stress–strain response"),
      controls,
    ),
    host,
    reference,
    caption,
    status,
  );

  let ctx: MaterialContext | null = null;
  let identity = "";
  let series: Series[] = [];
  let chosen = 0;
  let history: { frames: Uint32Array; x: Float32Array; y: Float32Array } | null = null;
  let token = 0;
  let geom: { x: (v: number) => number; y: (v: number) => number } | null = null;
  let cursor: SVGElement | null = null;
  let mapPending = false;
  let loading = false;
  let failure = "";
  // Remember the physical fibre rather than a position in the response list.
  const choices = new Map<string, string>();
  let domain = "";
  const choiceKey = () => JSON.stringify([ctx.elementTag, ctx.materialTag]);

  const unitsNow = () => app.getState().view.units;
  const digitsNow = () => app.getState().view.digits;

  function reset() {
    token++;
    clearTimeout(timer);
    timer = undefined;
    series = [];
    chosen = 0;
    history = null;
    geom = null;
    cursor = null;
    mapPending = false;
    loading = false;
    failure = "";
  }

  // Which recorded series carry the open material. Trusses expose their one material directly;
  // fibre series are matched to the material by the recorded fibre's position in the section. When
  // the section geometry has not loaded yet the match is left pending rather than guessed.
  function buildSeries(pairs): Series[] {
    const out: Series[] = [];
    const material = ctx.materialTag;
    const byPosition = new Map<string, string>();
    for (const f of ctx.sectionFibres) byPosition.set(positionKey(f.y, f.z), String(f.material));
    const fibreCandidates: Series[] = [];
    let sawFibre = false;
    for (const [pair, p] of pairs.entries()) {
      if (p.xField !== p.yField) continue;
      if (p.xField === "materialStressStrain") {
        // One material per truss; the open chip is that material.
        if (/truss/i.test(ctx.elementType))
          out.push({
            key: p.xField,
            field: p.xField,
            label: "Truss material",
            location: "whole section",
            pair,
            radius: 0,
          });
        continue;
      }
      if (p.xField.startsWith("fiberStressStrain") && Array.isArray(p.fiber)) {
        sawFibre = true;
        const [y, z] = p.fiber;
        const mat = byPosition.get(positionKey(y, z));
        if (mat !== material) continue;
        const point = p.xField.split(".")[1];
        fibreCandidates.push({
          key: p.xField + ":" + y + "," + z,
          field: p.xField,
          label: "IP " + point,
          location: "y " + ui.formatNumber(y, { digits: 3 }) + ", z " + ui.formatNumber(z, { digits: 3 }),
          pair,
          radius: Math.hypot(y, z),
        });
      }
    }
    // Hold off on fibre series until the section geometry resolves, rather than attributing a
    // material to a fibre by position we cannot yet verify.
    mapPending = sawFibre && byPosition.size === 0 && ctx.sectionTags.length > 0;
    if (!mapPending) out.push(...fibreCandidates);
    // Fibre series: the point most likely to yield (furthest from the centroid) leads the list.
    out.sort((a, b) => b.radius - a.radius);
    return out;
  }
  async function loadSeries(my: number) {
    if (!ctx) return;
    const fibre = !/truss/i.test(ctx.elementType);
    // Ensure the section fibres are loaded so fibre series can be matched to their material.
    if (fibre && !ctx.sectionFibres.length && ctx.sectionTags.length) {
      const sections = await Promise.all(ctx.sectionTags.map((tag) => app.loadSection(tag)));
      if (my !== token || !ctx) return;
      // Populated sections trigger a fresh context through the Inspector.
      // A failed or unsupported request must not leave a perpetual spinner.
      if (!sections.some((section) => section?.data?.fibers?.length)) {
        loading = false;
        failure = "Fibre geometry unavailable. Recorded fibres cannot be matched to this material.";
        render();
        return;
      }
    }
    const cached = app.responsePairs(ctx.elementTag)?.data?.pairs;
    const available = cached?.some((p) =>
      fibre ? p.xField.startsWith("fiberStressStrain.") : p.xField === "materialStressStrain",
    );
    const pairs = available ? cached : (await app.loadResponsePairs(ctx.elementTag, true))?.data?.pairs;
    if (my !== token || !ctx) return;
    series = pairs ? buildSeries(pairs) : [];
    if (!series.length) {
      loading = false;
      if (!pairs) failure = "Could not load recorded response channels.";
      render();
      return;
    }
    const key = choices.get(choiceKey());
    chosen = Math.max(
      0,
      series.findIndex((item) => item.key === key),
    );
    await loadChosen(my);
  }

  async function loadChosen(my: number) {
    const sr = series[chosen];
    if (!sr || !ctx) return;
    // The state cache is scoped to this run and domain. Paint a matching
    // history immediately, even while a longer live history is being read.
    const cached = app.responseHistory(ctx.elementTag, sr.pair)?.data;
    if (!history && cached?.frames.length) {
      history = cached;
      loading = false;
      render();
      tick(app.getPlayhead());
    }
    const manifest = app.getState().fields.manifest.data;
    const count = manifest?.fields.find((field) => field.id === sr.field)?.count;
    if (history && count === history.frames.length && app.getState().run.status !== "running") return;
    const res = await app.loadPairHistory(ctx.elementTag, sr.pair, true);
    if (my !== token || !ctx || series[chosen] !== sr) return;
    loading = false;
    failure = res?.status === "error" ? "Could not refresh the recorded history." : "";
    if (res?.data?.frames.length) history = res.data;
    render();
    tick(app.getPlayhead());
  }

  function location(sr: Series) {
    const length = unitsNow().length;
    return sr.location + (length && sr.field.startsWith("fiber") ? " " + length : "");
  }

  function samples(): Pt[] {
    if (!history) return [];
    const { frames, x, y } = history;
    return Array.from(frames, (_, i) => ({ strain: x[i], stress: y[i] }));
  }

  function render() {
    renderControls();
    if (!ctx) return;
    const waiting = !history && (loading || mapPending) && app.getState().view.resultMode !== "envelope";
    host.setAttribute("aria-busy", String(waiting));
    if (waiting) {
      // A reference test has different axes and amplitudes. Never show it
      // as an intermediate frame while a recorded loop is being resolved.
      cursor = geom = null;
      reference.hidden = status.hidden = true;
      status.replaceChildren();
      const sr = series[chosen];
      caption.textContent =
        ctx.materialType + " · tag " + ctx.materialTag + (sr ? " · " + sr.label + " · " + location(sr) : "");
      host.textContent = mapPending ? "Matching recorded fibres…" : "Loading recorded response…";
      return;
    }
    const base = backbone(ctx.materialProp);
    const recorded = samples();
    const envelope = app.getState().view.resultMode === "envelope";
    reference.hidden = !(base && recorded.length && !envelope);
    const curve = reference.hidden || compare.checked ? base : null;
    const markers = curve ? engineeringPoints(ctx.materialProp) : [];
    if (!curve && !recorded.length) {
      host.replaceChildren();
      caption.textContent = "";
      geom = null;
      cursor = null;
      renderStatus();
      return;
    }
    const strains: number[] = [0],
      stresses: number[] = [0];
    const add = (p: Pt) => {
      if (Number.isFinite(p.strain)) strains.push(p.strain);
      if (Number.isFinite(p.stress)) stresses.push(p.stress);
    };
    curve?.points.forEach(([x, y]) => add({ strain: x, stress: y }));
    markers.forEach(add);
    recorded.forEach(add);
    const width = Math.max(W_MIN, Math.round(host.clientWidth) || W_MIN);
    const sx = span(strains),
      sy = span(stresses);
    const x = (v: number) => L + ((v - sx.lo) / (sx.hi - sx.lo)) * (width - L - R);
    const y = (v: number) => H - B - ((v - sy.lo) / (sy.hi - sy.lo)) * (H - T - B);
    geom = { x, y };
    const u = unitsNow(),
      digits = digitsNow();
    const stressUnit = ui.formatUnit("stress", u);

    const g = svg("g");
    // Quadrant axes through the origin.
    g.append(
      svg("line", { class: "insp-matresp-axis", x1: px(L), y1: px(y(0)), x2: px(width - R), y2: px(y(0)) }),
      svg("line", { class: "insp-matresp-axis", x1: px(x(0)), y1: px(T), x2: px(x(0)), y2: px(H - B) }),
    );
    for (const v of ui.niceTicks(sx.lo, sx.hi, 4).ticks)
      if (v !== 0)
        g.append(
          svg(
            "text",
            { class: "insp-matresp-tick", x: px(x(v)), y: px(H - B + 12), "text-anchor": "middle" },
            ui.formatNumber(v, { digits: 2, trim: true }),
          ),
        );
    for (const v of ui.niceTicks(sy.lo, sy.hi, 4).ticks)
      if (v !== 0)
        g.append(
          svg(
            "text",
            { class: "insp-matresp-tick", x: px(L - 4), y: px(y(v) + 3), "text-anchor": "end" },
            ui.formatNumber(v, { digits: 2, trim: true, ref: sy.hi }),
          ),
        );

    // Reference backbone: dashed and muted, clearly the idealized curve.
    if (curve)
      g.append(
        svg("polyline", {
          class: recorded.length && !envelope ? "insp-matresp-ref" : "insp-matresp-ref is-primary",
          points: curve.points.map(([a, b]) => px(x(a)) + "," + px(y(b))).join(" "),
        }),
      );
    // Engineering points pinned by the material parameters.
    for (const mk of markers)
      g.append(
        svg("circle", {
          class: "insp-matresp-mark is-" + mk.tone,
          cx: px(x(mk.strain)),
          cy: px(y(mk.stress)),
          r: 3,
        }),
        svg(
          "text",
          { class: "insp-matresp-mark-label", x: px(x(mk.strain) + 4), y: px(y(mk.stress) - 4) },
          mk.label,
        ),
      );
    // Recorded path: solid and accented, traced in the order the samples were recorded.
    const points = recorded
      .filter((p) => Number.isFinite(p.strain) && Number.isFinite(p.stress))
      .map((p) => px(x(p.strain)) + "," + px(y(p.stress)));
    if (points.length && !envelope) {
      g.append(svg("polyline", { class: "insp-matresp-loop", points: points.join(" ") }));
      cursor = svg("circle", { class: "insp-matresp-cursor", r: 4, visibility: "hidden" });
      g.append(cursor);
    } else cursor = null;

    const plot =
      host.querySelector("svg") ?? svg("svg", { class: "insp-matresp-svg", height: H, role: "img" });
    plot.setAttribute("width", String(width));
    plot.setAttribute("viewBox", `0 0 ${width} ${H}`);
    plot.setAttribute("aria-label", ariaLabel(curve, recorded.length, stressUnit));
    plot.replaceChildren(
      svg(
        "text",
        {
          class: "insp-matresp-axis-label",
          x: px((L + width - R) / 2),
          y: px(H - 2),
          "text-anchor": "middle",
        },
        "strain ε",
      ),
      svg(
        "text",
        {
          class: "insp-matresp-axis-label",
          x: px(12),
          y: px((T + H - B) / 2),
          "text-anchor": "middle",
          transform: `rotate(-90 12 ${px((T + H - B) / 2)})`,
        },
        "stress" + (stressUnit ? " (" + stressUnit + ")" : ""),
      ),
      g,
    );
    if (plot.parentNode !== host) host.replaceChildren(plot);
    renderCaption(curve, recorded.length, envelope, digits, stressUnit);
    renderStatus();
  }

  function ariaLabel(curve, recordedCount: number, stressUnit: string) {
    const parts = ["Stress–strain for material " + ctx.materialTag];
    if (curve) parts.push(curve.note);
    parts.push(
      recordedCount
        ? recordedCount + " recorded samples in " + (stressUnit || "stress units")
        : "no recorded samples",
    );
    return parts.join("; ");
  }

  function renderCaption(
    curve,
    recordedCount: number,
    envelope: boolean,
    digits: number,
    stressUnit: string,
  ) {
    const sr = series[chosen];
    const bits: string[] = [];
    bits.push(ctx.materialType + " · tag " + ctx.materialTag);
    if (curve) bits.push("Reference · " + curve.note);
    if (envelope) bits.push("envelope view · switch to step view to trace the recorded loop");
    else if (recordedCount && sr)
      bits.push("Recorded · " + sr.label + " · " + location(sr) + " · " + recordedCount + " samples");
    caption.textContent = bits.join("  ·  ");
    caption.title = stressUnit ? "Stress axis in " + stressUnit + "; strain is dimensionless." : "";
  }

  let renderedSeries: Series[] | null = null;
  let destroySelect: (() => void) | undefined;
  function renderControls() {
    if (renderedSeries === series) return;
    renderedSeries = series;
    destroySelect?.();
    destroySelect = undefined;
    controls.replaceChildren();
    if (series.length > 1) {
      const select = ui.createSelect({
        label: "Recorded fibre",
        size: "sm",
        value: String(chosen),
        options: series.map((sr, i) => ({ value: String(i), label: sr.label + " " + location(sr) })),
        onChange: (v) => {
          chosen = Number(v);
          choices.set(choiceKey(), series[chosen].key);
          history = null;
          failure = "";
          loading = true;
          clearTimeout(timer);
          timer = undefined;
          void loadChosen(++token);
          if (!history) render();
        },
      });
      destroySelect = select.destroy;
      controls.append(select.el);
    }
  }

  // Capture offers and gaps, using the engine's own availability report. Distinct classes from the
  // Response panel's status so inspector tests that count ".insp-result-status" are unaffected.
  function renderStatus(): void {
    status.replaceChildren();
    if (!ctx) {
      status.hidden = true;
      return;
    }
    if (failure) {
      status.hidden = false;
      status.textContent = failure;
      return;
    }
    const recorded = history?.frames.length;
    if (recorded && app.getState().view.resultMode !== "envelope") {
      status.hidden = true;
      return;
    }
    const fibre = !/truss/i.test(ctx.elementType);
    const field = series[chosen]?.field ?? (fibre ? "fiberStressStrain.1" : "materialStressStrain");
    const run = app.getState().run;
    if (!run.id) {
      status.hidden = false;
      status.append(
        ui.h("span", null, "Run the analysis to record the actual stress–strain path."),
        app.getState().commands.has("app.configureRun")
          ? ui.createButton({
              label: "Configure run…",
              size: "sm",
              variant: "quiet",
              onClick: () => app.runCommand("app.configureRun"),
            }).el
          : null,
      );
      return;
    }
    if (mapPending) {
      status.hidden = false;
      status.append(ui.h("span", null, "Matching recorded fibres to this material…"));
      return;
    }
    const a = app.fieldAvailability(field, ctx.elementTag);
    const captured = ["captured", "thinned"].includes(a.status);
    if (captured && series.length) {
      status.hidden = true;
      return;
    }
    status.hidden = false;
    // Captured but no series carries this material (a fibre section with other materials only).
    status.append(
      ui.h(
        "span",
        null,
        captured && fibre ? "No recorded fibre at this section uses this material." : a.reason,
      ),
    );
    if (a.fix)
      status.append(
        ui.createButton({
          label: "Configure recording…",
          size: "sm",
          variant: "quiet",
          disabled: !!app.getState().metaError,
          onClick: () => app.requestCapture(a.fix),
        }).el,
      );
  }

  function tick(head) {
    if (!cursor || !geom || !history || !series[chosen]) return;
    const frame = head.shownFrame >= 0 ? head.shownFrame : head.frame;
    const i = indexOf(history.frames, frame);
    if (i < 0) return cursor.setAttribute("visibility", "hidden");
    const strain = history.x[i],
      stress = history.y[i];
    if (!Number.isFinite(strain) || !Number.isFinite(stress))
      return cursor.setAttribute("visibility", "hidden");
    cursor.setAttribute("cx", px(geom.x(strain)));
    cursor.setAttribute("cy", px(geom.y(stress)));
    cursor.setAttribute("visibility", "visible");
  }

  const stopWidth = onWidth(host, () => {
    if (!el.hidden) {
      render();
      tick(app.getPlayhead());
    }
  });
  const stopHead = app.subscribePlayhead((head) => tick(head));

  function update(next: MaterialContext | null) {
    if (!next || !next.materialTag) {
      ctx = null;
      identity = "";
      reset();
      host.replaceChildren();
      controls.replaceChildren();
      status.replaceChildren();
      status.hidden = true;
      caption.textContent = "";
      el.hidden = true;
      return;
    }
    el.hidden = false;
    const s = app.getState(),
      run = s.run;
    const id = [run.id, run.firstFrame, next.elementTag, next.materialTag, next.sectionFibres.length].join(
      "/",
    );
    ctx = next;
    if (id !== identity) {
      identity = id;
      reset();
      const nextDomain = JSON.stringify([run.id, run.firstFrame, s.model.modelId]);
      if (domain !== nextDomain) {
        domain = nextDomain;
        choices.clear();
      }
      refresh();
    } else {
      render();
      tick(app.getPlayhead());
    }
  }

  // A material may already be open when the run starts. Load after the first
  // actual sample, and refresh at a bounded cadence and once at completion.
  let timer: ReturnType<typeof setTimeout> | undefined;
  function refresh() {
    if (!ctx) return;
    const s = app.getState();
    const id = [s.run.id, s.run.firstFrame, ctx.elementTag, ctx.materialTag, ctx.sectionFibres.length].join(
      "/",
    );
    if (id !== identity) {
      update(ctx);
      return;
    }
    const manifest = s.fields.manifest;
    const truss = /truss/i.test(ctx.elementType);
    const hasSamples = manifest.data?.fields.some(
      (f) => f.count && (truss ? f.id === "materialStressStrain" : f.id.startsWith("fiberStressStrain.")),
    );
    if (!s.run.id || !hasSamples) {
      loading = !!s.run.id && !manifest.data && manifest.status !== "error" && s.run.count > s.run.firstFrame;
      render();
      tick(app.getPlayhead());
      return;
    }
    const my = token;
    const read = () => {
      if (!ctx || my !== token) return;
      loading = !history;
      failure = "";
      void (series.length ? loadChosen(my) : loadSeries(my));
      if (loading) render();
    };
    if (history && s.run.status === "running") {
      timer ??= setTimeout(() => {
        timer = undefined;
        read();
      }, MATERIAL_LIVE_POLL_MS);
    } else {
      clearTimeout(timer);
      timer = undefined;
      read();
    }
  }
  const stopRun = app.select(
    (s) =>
      [
        s.run.id,
        s.run.firstFrame,
        s.run.status,
        s.fields.manifest.status,
        s.fields.manifest.data?.status,
        s.fields.manifest.data?.fields
          .filter((f) => /^(fiberStressStrain\.|materialStressStrain)/.test(f.id))
          .map((f) => f.count)
          .join(","),
      ].join("/"),
    refresh,
  );
  const stopMode = app.select(
    (s) => s.view.resultMode,
    () => {
      if (ctx) {
        render();
        tick(app.getPlayhead());
      }
    },
  );
  return {
    el,
    update,
    tick,
    destroy() {
      token++;
      clearTimeout(timer);
      destroySelect?.();
      stopRun();
      stopMode();
      stopWidth();
      stopHead();
      el.remove();
    },
  };
}

/** A symmetric-ish span that always contains the origin and never collapses to a point. */
function span(values: number[]) {
  let lo = 0,
    hi = 0;
  for (const v of values)
    if (Number.isFinite(v)) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  if (hi - lo <= 0) {
    hi = 1;
    lo = -1;
  }
  const pad = (hi - lo) * 0.08;
  return { lo: lo - pad, hi: hi + pad };
}

/** Exact index of a global frame in an ascending typed array, or -1. */
function indexOf(frames: ArrayLike<number>, frame: number) {
  let lo = 0,
    hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid] < frame) lo = mid + 1;
    else hi = mid;
  }
  return frames[lo] === frame ? lo : -1;
}
