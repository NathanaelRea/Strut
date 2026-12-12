import { loadMember } from "../../state/member.js";
import { DIAGRAM_SIGN } from "../../state/engineering.js";
import { nodeIndex } from "../../state/derived.js";
import * as ui from "../../ui/index.js";
import { diagramHead, onWidth, px, quantityPicker, stampText, svg } from "./diagram-common.js";

type Station = {
  s: number;
  disc: boolean;
  values?: number[];
  min?: number[];
  max?: number[];
  minFrames?: ArrayLike<number>;
  maxFrames?: ArrayLike<number>;
};
type Model = {
  stations: Station[];
  components: string[];
  restricted: boolean;
  envelope: boolean;
  length: number;
  provenance: string;
  gaps: boolean;
};
export type LiveRow = { component: string; sign: number; offset: number; format: (v: number) => string };

const H = 168,
  TOP = 32,
  BOTTOM = 34,
  SIDE = 16;
let clipSeq = 0;

function lengthOf(g, element) {
  const nodes = nodeIndex(g);
  const [a, b] = element.nodes.map((tag) => 3 * nodes.get(tag));
  return Math.hypot(...[0, 1, 2].map((i) => g.coords[b + i] - g.coords[a + i]));
}

/** Station rows with the same visibility rules as the Member panel: unknown loading shows recorded stations only. */
function prepare(d, length: number): Model {
  const components: string[] = d.components;
  const restricted = (d.interior ?? "interpolated") === "interpolated" && d.memberLoads !== false;
  const envelope = !!d.min;
  let gaps = false;
  const stations: Station[] = [];
  d.stations.forEach((s: number, i: number) => {
    const ends = i === 0 || i === d.stations.length - 1;
    const known: string[] = ends ? components : (d.recordedComponents?.[i] ?? []);
    if (restricted && !known.length) return;
    const keep = (values?: ArrayLike<number>) =>
      values &&
      Array.from(values, (v, j) => {
        const ok =
          Number.isFinite(v) && ((!restricted && d.interior !== "recorded") || known.includes(components[j]));
        if (!ok) gaps = true;
        return ok ? v : NaN;
      });
    stations.push({
      s,
      disc: (d.discontinuities ?? []).includes(s),
      values: keep(d.values?.[i]),
      min: keep(d.min?.[i]),
      max: keep(d.max?.[i]),
      minFrames: d.minFrames?.[i],
      maxFrames: d.maxFrames?.[i],
    });
  });
  const provenance = restricted
    ? (d.interiorReason ?? "Member loading unknown.") + " Only recorded stations are shown."
    : d.interior === "equilibrium"
      ? d.memberLoads
        ? "Equilibrium with member loads"
        : "Equilibrium · no member loads"
      : d.source === "end-force-envelope"
        ? "End-force envelope · band joins the end bounds only"
        : d.source === "section-forces" || d.interior === "recorded"
          ? "Section records + end-force interpolation"
          : "Linear between end forces · no member loads";
  return {
    stations,
    components,
    restricted,
    envelope,
    length: d.stations.at(-1) || length,
    provenance,
    gaps,
  };
}

/** End forces only: the interior is unknown, so draw the two recorded ends without joining them. */
function fromEnds(rows: LiveRow[], data: ArrayLike<number>, length: number): Model {
  const components = [...new Set(rows.map((r) => r.component.split(":")[1]))];
  const end = (e: string) =>
    components.map((c) => {
      const r = rows.find((row) => row.component === e + ":" + c);
      return r ? r.sign * data[r.offset] : NaN;
    });
  return {
    stations: [
      { s: 0, disc: false, values: end("i") },
      { s: length, disc: false, values: end("j") },
    ],
    components,
    restricted: true,
    envelope: false,
    length,
    provenance: "End forces only · interior not recorded",
    gaps: false,
  };
}

/** Interactive force diagram along one member, drawn on its own local axis. */
export function memberDiagram({ app, g, element, rows, envelope, held, picked }) {
  const length = lengthOf(g, element);
  const names = [...new Set<string>(rows.map((r: LiveRow) => r.component.split(":")[1]))];
  const preferred = picked.get("memberForce") ?? (names.includes("Mz") ? "Mz" : names[0]);
  const picker = quantityPicker("Member force component", names, preferred);
  const stamp = ui.h("small", null, envelope ? "Loading envelope…" : "Waiting for sample");
  const host = ui.h("div", { class: "insp-diag-plot" });
  const readout = ui.h("div", { class: "insp-diag-readout", "aria-live": "polite" });
  const caption = ui.h("div", { class: "insp-diag-caption", title: DIAGRAM_SIGN });
  const root = ui.h(
    "div",
    { class: "insp-comparison insp-diag is-member" },
    diagramHead(envelope ? "Force envelope" : "Force diagram", picker),
    host,
    readout,
    caption,
    stamp,
  );
  let model: Model | null = null,
    width = 0,
    cursorS: number | null = null,
    dead = false,
    inflight = false,
    missing = false,
    shownAt = -1,
    wanted: { data: ArrayLike<number>; at: number } | null = null;
  let geom: {
    x: (s: number) => number;
    y: (v: number) => number;
    base: number;
    dir: number;
    j: number;
  } | null = null;
  let cursorLine: SVGElement, cursorDot: SVGElement, cursorDot2: SVGElement;

  const units = () => app.getState().view.units;
  const fmtLen = (v: number) =>
    ui.formatNumber(v, { digits: app.getState().view.digits, unit: ui.formatUnit("length", units()) });
  const formatFor = (c: string) =>
    (rows.find((r: LiveRow) => r.component.endsWith(":" + c)) as LiveRow | undefined)?.format ??
    ((v: number) => ui.formatNumber(v));

  picker.onchange = () => {
    picked.set("memberForce", picker.value);
    render();
  };

  /** Value at s by linear interpolation between neighbouring finite stations of one series. */
  function valueAt(series: (st: Station) => number[] | undefined, s: number) {
    const j = model.components.indexOf(picker.value);
    const pts = model.stations
      .map((st) => ({ s: st.s, v: series(st)?.[j] }))
      .filter((p) => Number.isFinite(p.v));
    if (!pts.length) return null;
    const tol = model.length * 0.015;
    let near = pts[0];
    for (const p of pts) if (Math.abs(p.s - s) < Math.abs(near.s - s)) near = p;
    if (Math.abs(near.s - s) <= tol) return { s: near.s, v: near.v, kind: "station" as const };
    if (model.restricted) return { s, v: NaN, kind: "unknown" as const };
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i],
        b = pts[i + 1];
      if (s >= a.s && s <= b.s && b.s > a.s) {
        const t = (s - a.s) / (b.s - a.s);
        return { s, v: a.v + t * (b.v - a.v), kind: "interpolated" as const };
      }
    }
    return { s, v: NaN, kind: "unknown" as const };
  }

  function summary() {
    if (!model) return "";
    const c = picker.value,
      j = model.components.indexOf(c),
      f = formatFor(c);
    let lo = null as null | { v: number; s: number },
      hi = null as null | { v: number; s: number };
    for (const st of model.stations) {
      const a = (st.min ?? st.values)?.[j],
        b = (st.max ?? st.values)?.[j];
      if (Number.isFinite(a) && (!lo || a < lo.v)) lo = { v: a, s: st.s };
      if (Number.isFinite(b) && (!hi || b > hi.v)) hi = { v: b, s: st.s };
    }
    if (!lo || !hi) return c + " not recorded";
    return `${c} max ${f(hi.v)} at ${fmtLen(hi.s)} · min ${f(lo.v)} at ${fmtLen(lo.s)}`;
  }

  function showCursor(s: number | null) {
    cursorS = s;
    if (!geom || !model || s == null) {
      cursorLine?.setAttribute("visibility", "hidden");
      cursorDot?.setAttribute("visibility", "hidden");
      cursorDot2?.setAttribute("visibility", "hidden");
      readout.textContent = summary();
      readout.classList.remove("is-cursor");
      return;
    }
    const c = picker.value,
      f = formatFor(c);
    const x = geom.x(s);
    cursorLine.setAttribute("x1", px(x));
    cursorLine.setAttribute("x2", px(x));
    cursorLine.setAttribute("visibility", "visible");
    const place = (dot: SVGElement, hit) => {
      if (hit && Number.isFinite(hit.v)) {
        dot.setAttribute("cx", px(geom.x(hit.s)));
        dot.setAttribute("cy", px(geom.y(hit.v)));
        dot.setAttribute("visibility", "visible");
      } else dot.setAttribute("visibility", "hidden");
    };
    const tag = (hit) =>
      hit.kind === "station" ? "at station" : hit.kind === "interpolated" ? "≈ between stations" : "";
    let text: string;
    if (model.envelope) {
      const lo = valueAt((st) => st.min, s),
        hi = valueAt((st) => st.max, s);
      place(cursorDot, hi);
      place(cursorDot2, lo);
      text =
        !lo || !Number.isFinite(lo.v)
          ? `x ${fmtLen(s)} · ${c} interior not recorded`
          : `x ${fmtLen(lo.s)} · ${c} ${f(lo.v)} … ${f(hi.v)} · ${tag(lo)}`;
    } else {
      const hit = valueAt((st) => st.values, s);
      place(cursorDot, hit);
      cursorDot2.setAttribute("visibility", "hidden");
      text =
        !hit || !Number.isFinite(hit.v)
          ? `x ${fmtLen(s)} · ${c} interior not recorded`
          : `x ${fmtLen(hit.s)} · ${c} ${f(hit.v)} · ${tag(hit)}`;
    }
    readout.textContent = text;
    readout.classList.add("is-cursor");
  }

  // Keep the focus and pointer target mounted as new stations arrive.
  const plot = svg("svg", { class: "insp-diag-svg", height: H, role: "group", tabindex: 0 });
  const toS = (clientX: number) => {
    const box = plot.getBoundingClientRect();
    const t = (clientX - box.left - SIDE) / (box.width - 2 * SIDE);
    return Math.max(0, Math.min(1, t)) * model.length;
  };
  plot.addEventListener("pointermove", (e) => showCursor(toS(e.clientX)));
  plot.addEventListener("pointerleave", () => showCursor(null));
  plot.addEventListener("keydown", (e) => {
    const list = model.stations.map((st) => st.s);
    const at = cursorS ?? -1;
    let next: number | null = null;
    if (e.key === "ArrowRight") next = list.find((s) => s > at + 1e-9) ?? list.at(-1);
    else if (e.key === "ArrowLeft") next = [...list].reverse().find((s) => s < at - 1e-9) ?? list[0];
    else if (e.key === "Home") next = list[0];
    else if (e.key === "End") next = list.at(-1);
    else if (e.key === "Escape") return showCursor(null);
    else return;
    e.preventDefault();
    showCursor(next);
  });
  plot.addEventListener("blur", () => showCursor(null));

  function render() {
    if (dead) return;
    width = host.clientWidth || width || 260;
    if (!model) return;
    const c = picker.value,
      j = model.components.indexOf(c),
      f = formatFor(c);
    if (j < 0) {
      host.replaceChildren(ui.h("div", { class: "insp-diag-empty" }, c + " is not part of this diagram."));
      return;
    }
    const dir = /^M/.test(c) ? -1 : 1; // Moments drawn on the tension side: positive below.
    const series = model.envelope
      ? [model.stations.map((st) => st.max?.[j]), model.stations.map((st) => st.min?.[j])]
      : [model.stations.map((st) => st.values?.[j])];
    let lo = 0,
      hi = 0;
    for (const list of series)
      for (const v of list)
        if (Number.isFinite(v)) {
          lo = Math.min(lo, dir * v);
          hi = Math.max(hi, dir * v);
        }
    // Hold the widest range seen while stepping so the diagram does not rescale every frame.
    if (!model.envelope) {
      const key = "member:" + element.id + ":" + c;
      const prev = held.get(key);
      if (prev) {
        lo = Math.min(lo, prev[0]);
        hi = Math.max(hi, prev[1]);
      }
      held.set(key, [lo, hi]);
    }
    if (hi - lo <= 0) {
      hi = 1;
      lo = -1;
    }
    const plotH = H - TOP - BOTTOM;
    const k = plotH / (hi - lo);
    const base = TOP + hi * k;
    const x0 = SIDE,
      x1 = width - SIDE;
    const x = (s: number) => x0 + (model.length ? s / model.length : 0) * (x1 - x0);
    const y = (v: number) => base - dir * v * k;
    geom = { x, y, base, dir, j };

    const id = "insp-diag-clip-" + ++clipSeq;
    const defs = svg(
      "defs",
      {},
      svg("clipPath", { id: id + "-a" }, svg("rect", { x: 0, y: 0, width, height: base })),
      svg("clipPath", { id: id + "-b" }, svg("rect", { x: 0, y: base, width, height: H - base })),
    );
    // Above the axis the drawn value has the sign of dir.
    const upClass = dir > 0 ? "is-pos" : "is-neg",
      downClass = dir > 0 ? "is-neg" : "is-pos";
    const layer = svg("g", { class: "insp-diag-layer" });
    const segments = (list: number[]) => {
      const out: { s: number; v: number }[][] = [];
      let cur: { s: number; v: number }[] = [];
      model.stations.forEach((st, i) => {
        const v = list[i];
        if (Number.isFinite(v)) cur.push({ s: st.s, v });
        else if (cur.length) {
          out.push(cur);
          cur = [];
        }
      });
      if (cur.length) out.push(cur);
      return out;
    };

    for (const [n, list] of series.entries()) {
      const segs = segments(list);
      if (!model.restricted) {
        for (const seg of segs) {
          if (seg.length < 2) continue;
          const d =
            `M${px(x(seg[0].s))},${px(base)}` +
            seg.map((p) => `L${px(x(p.s))},${px(y(p.v))}`).join("") +
            `L${px(x(seg.at(-1).s))},${px(base)}Z`;
          const cls = model.envelope ? " is-band" : "";
          layer.append(
            svg("path", { d, class: "insp-diag-area " + upClass + cls, "clip-path": `url(#${id}-a)` }),
            svg("path", { d, class: "insp-diag-area " + downClass + cls, "clip-path": `url(#${id}-b)` }),
          );
          layer.append(
            svg("polyline", {
              points: seg.map((p) => px(x(p.s)) + "," + px(y(p.v))).join(" "),
              class: "insp-diag-curve" + (model.envelope ? (n ? " is-min" : " is-max") : ""),
            }),
          );
        }
        // Components missing at some stations: join the recorded neighbours with a dashed approximation.
        for (let i = 0; i + 1 < segs.length; i++) {
          const a = segs[i].at(-1),
            b = segs[i + 1][0];
          layer.append(
            svg("line", {
              x1: px(x(a.s)),
              y1: px(y(a.v)),
              x2: px(x(b.s)),
              y2: px(y(b.v)),
              class: "insp-diag-approx",
            }),
          );
        }
      }
      // Ordinate stems and station marks at every real station.
      for (const seg of segs)
        for (const p of seg) {
          layer.append(
            svg("line", {
              x1: px(x(p.s)),
              x2: px(x(p.s)),
              y1: px(base),
              y2: px(y(p.v)),
              class: "insp-diag-stem" + (model.restricted ? " is-strong" : ""),
            }),
            svg("circle", {
              cx: px(x(p.s)),
              cy: px(y(p.v)),
              r: model.restricted ? 3 : 1.6,
              class: "insp-diag-station" + (model.restricted ? " is-known" : ""),
            }),
          );
        }
    }

    // Discontinuities from concentrated member loads.
    for (const st of model.stations)
      if (st.disc)
        layer.append(
          svg("line", {
            x1: px(x(st.s)),
            x2: px(x(st.s)),
            y1: TOP - 6,
            y2: H - BOTTOM + 6,
            class: "insp-diag-disc",
          }),
        );

    // Member axis, nodes and end labels.
    const [ni, nj] = element.nodes;
    const axis = svg(
      "g",
      { class: "insp-diag-member" },
      svg("line", { x1: px(x0), x2: px(x1), y1: px(base), y2: px(base), class: "insp-diag-axis" }),
      svg("circle", { cx: px(x0), cy: px(base), r: 3.2, class: "insp-diag-node" }),
      svg("circle", { cx: px(x1), cy: px(base), r: 3.2, class: "insp-diag-node" }),
      svg("text", { x: px(x0), y: H - 8, class: "insp-diag-end" }, "i · N" + ni),
      svg("text", { x: px(x1), y: H - 8, class: "insp-diag-end", "text-anchor": "end" }, "N" + nj + " · j"),
      svg(
        "text",
        { x: px((x0 + x1) / 2), y: H - 8, class: "insp-diag-len", "text-anchor": "middle" },
        "L " + fmtLen(model.length),
      ),
    );

    // Value labels: the two ends and the governing peaks.
    const labels = svg("g", { class: "insp-diag-labels" });
    const placed: { x: number; y: number }[] = [];
    const label = (
      s: number,
      v: number,
      text: string,
      anchor: string,
      extra?: { frame?: number; peak?: boolean },
    ) => {
      const lx = x(s),
        ly = y(v);
      const above = dir * v >= 0;
      let ty = above ? ly - 5 : ly + 12;
      ty = Math.max(10, Math.min(H - BOTTOM + 10, ty));
      if (placed.some((p) => Math.abs(p.x - lx) < 46 && Math.abs(p.y - ty) < 11)) ty += above ? -11 : 11;
      if (ty < 22 || ty > H - 20) return;
      placed.push({ x: lx, y: ty });
      const t = svg(
        "text",
        {
          x: px(Math.max(4, Math.min(width - 4, lx))),
          y: px(ty),
          "text-anchor": anchor,
          class:
            "insp-diag-value" + (extra?.peak ? " is-peak" : "") + (extra?.frame != null ? " is-seek" : ""),
        },
        text,
      );
      if (extra?.frame != null) {
        const frame = extra.frame;
        t.append(svg("title", {}, "Go to " + (app.frameAddress(frame)?.label ?? "frame " + frame)));
        t.setAttribute("role", "button");
        t.setAttribute("tabindex", "0");
        t.addEventListener("click", () => app.seekFrame(frame));
        t.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            app.seekFrame(frame);
          }
        });
      }
      labels.append(t);
      if (extra?.peak)
        labels.append(svg("circle", { cx: px(lx), cy: px(ly), r: 3.4, class: "insp-diag-peak" }));
    };
    const first = model.stations[0],
      last = model.stations.at(-1);
    const pick = (st: Station, n: number) => (model.envelope ? (n ? st.min : st.max) : st.values)?.[j];
    for (let n = 0; n < series.length; n++) {
      const a = pick(first, n),
        b = pick(last, n);
      const endInfo = (st) => ({
        frame: model.envelope ? (n ? st.minFrames : st.maxFrames)?.[j] : undefined,
      });
      if (Number.isFinite(a)) label(first.s, a, f(a), "start", endInfo(first));
      if (Number.isFinite(b) && last !== first) label(last.s, b, f(b), "end", endInfo(last));
      // Interior peak by magnitude for this series (max for the upper bound, min for the lower).
      let best: Station | null = null;
      for (const st of model.stations.slice(1, -1)) {
        const v = pick(st, n);
        if (!Number.isFinite(v)) continue;
        const b = best ? pick(best, n) : NaN;
        const better = !best || (model.envelope ? (n ? v < b : v > b) : Math.abs(v) > Math.abs(b));
        if (better) best = st;
      }
      if (best) {
        const v = pick(best, n);
        const ends = [pick(first, n), pick(last, n)].filter(Number.isFinite);
        const governs = model.envelope
          ? n
            ? v < Math.min(...ends)
            : v > Math.max(...ends)
          : Math.abs(v) > Math.max(0, ...ends.map(Math.abs)) * 1.02;
        if (governs) {
          const frames = n ? best.minFrames : best.maxFrames;
          label(best.s, v, f(v), "middle", { peak: true, frame: model.envelope ? frames?.[j] : undefined });
        }
      }
    }

    cursorLine = svg("line", {
      y1: TOP - 8,
      y2: H - BOTTOM + 4,
      class: "insp-diag-cursor",
      visibility: "hidden",
    });
    cursorDot = svg("circle", { r: 3.6, class: "insp-diag-cursor-dot", visibility: "hidden" });
    cursorDot2 = svg("circle", { r: 3.6, class: "insp-diag-cursor-dot", visibility: "hidden" });
    const sideNote = svg(
      "text",
      { x: px(x1), y: 11, class: "insp-diag-note", "text-anchor": "end" },
      dir < 0 ? "+" + c + " drawn below" : "+" + c + " drawn above",
    );
    plot.setAttribute("width", String(width));
    plot.setAttribute("viewBox", `0 0 ${width} ${H}`);
    plot.setAttribute("aria-label", `${c} along member ${element.id}. ${summary()}`);
    plot.replaceChildren(defs, layer, axis, labels, sideNote, cursorLine, cursorDot, cursorDot2);
    if (plot.parentNode !== host) host.replaceChildren(plot);
    caption.textContent =
      model.provenance +
      (model.gaps && !model.restricted ? " · dashed: joined across unrecorded stations" : "");
    root.classList.toggle("is-restricted", model.restricted);
    showCursor(cursorS);
  }

  async function pump() {
    inflight = true;
    while (wanted && !dead) {
      const { data, at } = wanted;
      wanted = null;
      let d = null;
      try {
        d = await loadMember(app, element, at, false);
      } catch {
        d = null;
      }
      if (dead) return;
      if (missing) continue;
      shownAt = at;
      model = d && !d.min ? prepare(d, length) : fromEnds(rows, data, length);
      root.classList.remove("is-held");
      stamp.textContent = stampText(app, at);
      render();
    }
    inflight = false;
  }

  const stopWidth = onWidth(host, (w) => {
    if (w !== width) render();
  });

  if (envelope) {
    void loadMember(app, element, app.getPlayhead().frame, true)
      .then((d) => {
        if (dead) return;
        if (!d?.min) {
          stamp.textContent = "Envelope unavailable for this member";
          return;
        }
        model = prepare(d, length);
        stamp.textContent = "Envelope · select a value to go to its step";
        render();
      })
      .catch(() => {
        if (!dead) stamp.textContent = "Envelope unavailable for this member";
      });
  }

  return {
    el: root,
    update(data: ArrayLike<number> | null, at: number) {
      if (envelope || dead) return;
      missing = !data;
      if (!data) {
        wanted = null;
        // Hold the last consistent diagram rather than blanking it.
        if (model) {
          root.classList.add("is-held");
          stamp.textContent = stampText(app, shownAt, "Sample held") + " · no sample at this step";
        } else stamp.textContent = "No sample at this step";
        return;
      }
      wanted = { data, at };
      if (!inflight) void pump();
    },
    destroy() {
      dead = true;
      stopWidth();
    },
  };
}
