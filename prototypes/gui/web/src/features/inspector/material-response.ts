// Material response: the real recorded stress-strain path for a selected element's material,
// drawn against the idealized backbone so the two can be compared at a glance. Trusses record one
// material (materialStressStrain); fibre sections record one series per fibre (fiberStressStrain.P),
// so the fibre whose position carries the open material is matched and offered for picking. The
// plot is built only when its inputs change; the playhead moves a single cursor dot, so live runs
// and scrubbing never rebuild it. When nothing was recorded the card still shows the backbone and
// offers to capture the quantity on the next run. Everything here reads the app's public APIs only.
import * as ui from "../../ui/index.js";

import { onWidth, px, svg } from "./diagram-common.js";

type Pt = { strain: number; stress: number };
type Marker = Pt & { label: string; tone: "yield" | "peak" | "crush" | "tension" };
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

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}
const positionKey = (y: number, z: number) => [y, z].map((v) => Number(v.toPrecision(7))).join(",");

/** Engineering points the material's own parameters pin down. No value is invented; a point is
 * emitted only when every parameter it needs was reported, so the markers never guess. */
function backbone(m): { points: [number, number][]; note: string } | null {
  if (!m) return null;
  if (m.cyclicTest?.length) {
    return {
      points: m.cyclicTest,
      note: String(m.type).startsWith("Steel")
        ? "Strut cyclic test · ±1, 2, 4 × yield strain"
        : "Strut cyclic test · compression and unloading",
    };
  }
  const t = String(m.type ?? "");
  if (/^Steel0[12]$/.test(t)) {
    const E = num(m.E ?? m.E0),
      fy = num(m.fy ?? m.Fy),
      b = num(m.b) ?? 0;
    if (!E || !fy) return null;
    const ey = fy / E,
      e = 5 * ey,
      f = fy + b * E * (e - ey);
    return {
      points: [
        [-e, -f],
        [-ey, -fy],
        [ey, fy],
        [e, f],
      ],
      note: "Bilinear backbone",
    };
  }
  if (/^Concrete0[12]$/.test(t)) {
    const fc = num(m.fc ?? m.fpc),
      ec = num(m.epsc ?? m.epsc0),
      fcu = num(m.fcu ?? m.fpcu),
      ecu = num(m.epscu ?? m.epsU);
    if (fc == null || !ec) return null;
    const pts: [number, number][] = [];
    // Hognestad parabola to the peak, then straight to crushing (compression negative).
    for (let i = 0; i <= 16; i++) {
      const e = (ec * i) / 16,
        r = e / ec;
      pts.push([e, fc * (2 * r - r * r)]);
    }
    if (fcu != null && ecu && Math.abs(ecu) > Math.abs(ec)) pts.push([ecu, fcu]);
    const ft = num(m.ft),
      Ets = num(m.Ets);
    if (ft && Ets) {
      const Ec = num(m.Ec) ?? (2 * fc) / ec,
        et = ft / Ec;
      pts.push([et, ft], [et + ft / Ets, 0]);
    }
    pts.sort((a, b) => a[0] - b[0]);
    return { points: pts, note: ft ? "Envelope with tension softening" : "Compression envelope" };
  }
  if (/^Elastic(Material)?$/.test(t)) {
    const Ep = num(m.Epos ?? m.E),
      En = num(m.Eneg) ?? Ep;
    if (!Ep) return null;
    return {
      points: [
        [-1, -En],
        [0, 0],
        [1, Ep],
      ],
      note: Ep === En ? "Linear elastic" : "Bilinear elastic",
    };
  }
  return null;
}

function engineeringPoints(m): Marker[] {
  const t = String(m?.type ?? "");
  const out: Marker[] = [];
  if (/^Steel0[12]$/.test(t)) {
    const E = num(m.E ?? m.E0),
      fy = num(m.fy ?? m.Fy);
    if (E && fy) {
      const ey = fy / E;
      out.push(
        { strain: ey, stress: fy, label: "fy", tone: "yield" },
        { strain: -ey, stress: -fy, label: "fy", tone: "yield" },
      );
    }
    return out;
  }
  if (/^Concrete0[12]$/.test(t)) {
    const fc = num(m.fc ?? m.fpc),
      ec = num(m.epsc ?? m.epsc0);
    if (fc != null && ec) out.push({ strain: ec, stress: fc, label: "fc", tone: "peak" });
    const fcu = num(m.fcu ?? m.fpcu),
      ecu = num(m.epscu ?? m.epsU);
    if (fcu != null && ecu) out.push({ strain: ecu, stress: fcu, label: "fcu", tone: "crush" });
    const ft = num(m.ft);
    if (ft != null && fc != null && ec) {
      const Ec = num(m.Ec) ?? (2 * fc) / ec;
      if (Ec) out.push({ strain: ft / Ec, stress: ft, label: "ft", tone: "tension" });
    }
    return out;
  }
  return out;
}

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
  const sectionsAsked = new Set<string>();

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
    sectionsAsked.clear();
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
          location: "(" + ui.formatNumber(y, { digits: 3 }) + ", " + ui.formatNumber(z, { digits: 3 }) + ")",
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
    if (fibre && !ctx.sectionFibres.length)
      for (const tag of ctx.sectionTags)
        if (!sectionsAsked.has(tag)) {
          sectionsAsked.add(tag);
          void app.loadSection(tag); // re-renders the card through the inspector's own subscription
        }
    const pairs = (await app.loadResponsePairs(ctx.elementTag, true))?.data?.pairs;
    if (my !== token || !ctx) return;
    if (!pairs) {
      renderStatus();
      return;
    }
    series = buildSeries(pairs);
    if (!series.length) {
      renderStatus();
      renderControls();
      return;
    }
    if (chosen >= series.length) chosen = 0;
    await loadChosen(my);
  }
  async function loadChosen(my: number) {
    const sr = series[chosen];
    if (!sr || !ctx) return;
    const res = await app.loadPairHistory(ctx.elementTag, sr.pair, true);
    if (my !== token || !ctx || series[chosen] !== sr) return;
    history = res?.data?.frames.length ? res.data : null;
    render();
    tick(app.getPlayhead());
  }

  function samples(): Pt[] {
    if (!history) return [];
    const { frames, x, y } = history;
    return Array.from(frames, (_, i) => ({ strain: x[i], stress: y[i] }));
  }

  function render() {
    renderControls();
    if (!ctx) return;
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

    const plot = svg(
      "svg",
      {
        class: "insp-matresp-svg",
        viewBox: `0 0 ${width} ${H}`,
        width: String(width),
        height: String(H),
        role: "img",
        "aria-label": ariaLabel(curve, recorded.length, stressUnit),
      },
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
    host.replaceChildren(plot);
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
      bits.push("Recorded · " + sr.label + " · " + sr.location + " · " + recordedCount + " samples");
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
        options: series.map((sr, i) => ({ value: String(i), label: sr.label + " " + sr.location })),
        onChange: (v) => {
          chosen = Number(v);
          history = null;
          render();
          void loadChosen(++token);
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
    const recorded = history?.frames.length;
    if (recorded && app.getState().view.resultMode !== "envelope") {
      status.hidden = true;
      return;
    }
    const fibre = !/truss/i.test(ctx.elementType);
    const field = fibre ? "fiberStressStrain.1" : "materialStressStrain";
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
      render();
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
    const count = s.fields.manifest.data?.fields.find((f) =>
      /^(fiberStressStrain\.|materialStressStrain)/.test(f.id),
    )?.count;
    if (!s.run.id || !count) {
      renderStatus();
      return;
    }
    const my = token;
    const read = () => {
      if (ctx && my === token) void (series.length ? loadChosen(my) : loadSeries(my));
    };
    if (history && s.run.status === "running") {
      timer ??= setTimeout(() => {
        timer = undefined;
        read();
      }, 250);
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
