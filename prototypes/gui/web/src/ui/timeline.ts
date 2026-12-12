interface TimelineSegment {
  start: number;
  end: number;
  label?: string;
  tone?: string;
  title?: string;
}
interface TimelineMarker {
  at: number;
  label?: string;
  tone?: string;
}
interface TimelineTick {
  at: number;
  label?: string;
  major?: boolean;
}

export interface TimelineProps {
  start?: number;
  end?: number;
  value?: number;
  buffered?: readonly (readonly number[])[];
  segments?: TimelineSegment[];
  markers?: TimelineMarker[];
  liveAt?: number;
  format?: (time: number) => string;
  unit?: string;
  step?: number;
  label?: string;
  ticks?: TimelineTick[] | false;
  onKeyDown?: (e: KeyboardEvent) => boolean | void;
  onInput?: (time: number) => void;
  onChange?: (time: number) => void;
  onHover?: (time: number) => void;
}

// Timeline primitive: a time axis with nice ticks, a scrub track with a playhead,
// loaded (buffered) ranges, labelled segments, markers, a live edge and a hover readout.
// It knows nothing about runs or frames; the transport feature maps those onto it.

import { h, cx, clear, clamp, drag, disposer } from "./dom.js";
import { niceTicks, tickFormatter, formatNumber } from "./format.js";

/**
 * createTimeline({ start = 0, end = 1, value, buffered: [[t0, t1], ...],
 *                  segments: [{ start, end, label, tone?: "running"|"completed"|"failed"|"cancelled", title? }],
 *                  markers: [{ at, label?, tone? }], liveAt (time of the live edge, or null),
 *                  format(t) -> string (readout), unit, step (keyboard step), label,
 *                  ticks: [{ at, label?, major? }] | null | false,
 *                  onKeyDown(event) -> true when handled (replaces the built-in arrow, Home, End keys),
 *                  onInput(t) (while scrubbing), onChange(t) (scrub end, keys), onHover(t | null) })
 *   -> { el, setValue(t), update, destroy }
 * ticks: null (default) draws nice ticks over [start, end]; an array draws those ticks instead
 * (a major tick is a full-height line with its label to the right, for an origin or a boundary);
 * false draws no axis and drops the space it takes.
 * setValue is the per-frame fast path: it moves the playhead and nothing else.
 */
export function createTimeline(props: TimelineProps = {}) {
  const p = { start: 0, end: 1, value: 0, buffered: [], segments: [], markers: [], ...props };
  const axis = h("div", { class: "ui-tl-axis", "aria-hidden": "true" });
  const bufEl = h("div", { class: "ui-tl-buffered" });
  const segEl = h("div", { class: "ui-tl-segments" });
  const markEl = h("div", { class: "ui-tl-markers" });
  const liveEl = h("div", { class: "ui-tl-live", "aria-hidden": "true" });
  const hoverLine = h("div", { class: "ui-tl-hover", "aria-hidden": "true" });
  const readout = h("div", { class: "ui-tl-readout", "aria-hidden": "true" });
  const head = h(
    "div",
    { class: "ui-tl-playhead", "aria-hidden": "true" },
    h("div", { class: "ui-tl-playhead-cap" }),
  );
  const track = h(
    "div",
    { class: "ui-tl-track", role: "slider", tabindex: "0" },
    bufEl,
    segEl,
    markEl,
    liveEl,
  );
  const inner = h("div", { class: "ui-tl-inner" }, axis, track, hoverLine, head, readout);
  const el = h("div", { class: "ui-timeline" }, inner);
  const d = disposer();
  let width = 0;

  const span = () => p.end - p.start || 1;
  const frac = (t) => (t - p.start) / span();
  const pct = (t) => `${clamp(frac(t), 0, 1) * 100}%`;
  const timeAt = (clientX) => {
    const r = track.getBoundingClientRect();
    return p.start + clamp((clientX - r.left) / r.width, 0, 1) * span();
  };
  const fmt = (t) => (p.format ? p.format(t) : formatNumber(t, { digits: 4 }) + (p.unit ? ` ${p.unit}` : ""));

  function setValue(t) {
    p.value = t;
    head.style.left = pct(t);
    track.setAttribute("aria-valuenow", t);
    track.setAttribute("aria-valuetext", fmt(t));
  }

  function renderAxis() {
    width = track.clientWidth;
    el.classList.toggle("is-axisless", p.ticks === false);
    if (p.ticks === false) return clear(axis);
    if (Array.isArray(p.ticks)) return renderTicks(p.ticks);
    if (!width) return;
    const { ticks, step } = niceTicks(p.start, p.end, Math.max(2, Math.floor(width / 90)));
    const tf = tickFormatter(step, Math.max(Math.abs(p.start), Math.abs(p.end)));
    clear(
      axis,
      ticks
        .filter((t) => t >= p.start - 1e-12 && t <= p.end + 1e-12)
        .map((t) =>
          h(
            "span",
            { class: "ui-tl-tick", style: { left: pct(t) } },
            h("span", { class: "ui-tl-ticklabel" }, tf(t)),
          ),
        ),
    );
  }

  function renderTicks(list) {
    const nodes = list.map((t) =>
      h(
        "span",
        { class: cx("ui-tl-tick", t.major && "is-major"), style: { left: pct(t.at) } },
        t.label ? h("span", { class: "ui-tl-ticklabel" }, t.label) : null,
      ),
    );
    clear(axis, nodes);
    if (!width) return;
    // Keep labels inside the track at both ends.
    for (const n of axis.querySelectorAll(".ui-tl-tick:not(.is-major) > .ui-tl-ticklabel")) {
      const x = (parseFloat(n.parentElement.style.left) / 100) * width;
      n.classList.toggle("is-start", x < 12);
      n.classList.toggle("is-end", width - x < 16);
    }
    // Drop labels that would overlap: major labels first, then the others where they fit.
    const placed = [];
    const labels = [...axis.querySelectorAll<HTMLElement>(".ui-tl-ticklabel")];
    const rects = labels.map((n) => n.getBoundingClientRect());
    for (const major of [true, false]) {
      labels.forEach((n, i) => {
        if (n.parentElement.classList.contains("is-major") !== major) return;
        const r = rects[i];
        const clash = placed.some((q) => r.left < q.right + 4 && r.right > q.left - 4);
        n.style.visibility = clash ? "hidden" : "";
        if (!clash) placed.push(r);
      });
    }
  }

  function render() {
    el.classList.toggle("has-segments", p.segments.length > 0);
    track.setAttribute("aria-label", p.label ?? "Time");
    track.setAttribute("aria-valuemin", String(p.start));
    track.setAttribute("aria-valuemax", String(p.end));
    clear(
      bufEl,
      p.buffered.map(([a, b]) =>
        h("span", {
          class: "ui-tl-buf",
          style: { left: pct(a), width: `${Math.max(0, frac(b) - frac(a)) * 100}%` },
        }),
      ),
    );
    clear(
      segEl,
      p.segments.map((s) => {
        const seg = h(
          "span",
          {
            class: cx("ui-tl-seg", s.tone && `is-${s.tone}`),
            style: {
              left: pct(s.start),
              width: `${Math.max(0, clamp(frac(s.end), 0, 1) - clamp(frac(s.start), 0, 1)) * 100}%`,
            },
            title: s.title ?? s.label ?? "",
          },
          s.label && h("span", { class: "ui-tl-seg-label" }, s.label),
        );
        return seg;
      }),
    );
    clear(
      markEl,
      p.markers.map((m) =>
        h("span", {
          class: cx("ui-tl-mark", m.tone && `is-${m.tone}`),
          style: { left: pct(m.at) },
          title: m.label ?? "",
        }),
      ),
    );
    liveEl.hidden = p.liveAt == null;
    if (p.liveAt != null) liveEl.style.left = pct(p.liveAt);
    renderAxis();
    setValue(p.value);
  }

  // Scrub with the pointer anywhere on the axis or track.
  d.on(inner, "pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    track.focus({ preventScroll: true });
    el.classList.add("is-scrubbing");
    const go = (x) => {
      const t = timeAt(x);
      setValue(t);
      showHover(x);
      p.onInput?.(t);
    };
    go(e.clientX);
    drag(e, {
      onMove: (dx, dy, ev) => go(ev.clientX),
      onEnd: () => {
        el.classList.remove("is-scrubbing");
        p.onChange?.(p.value);
      },
    });
  });
  function showHover(x) {
    const t = timeAt(x);
    const r = inner.getBoundingClientRect();
    const tr = track.getBoundingClientRect();
    const px = clamp(x, tr.left, tr.right) - r.left;
    hoverLine.style.left = `${px}px`;
    readout.textContent = fmt(t);
    const w = readout.offsetWidth;
    readout.style.left = `${clamp(px - w / 2, 0, r.width - w)}px`;
    el.classList.add("is-hovering");
    p.onHover?.(t);
  }
  d.on(inner, "pointermove", (e) => showHover(e.clientX));
  d.on(inner, "pointerleave", () => {
    if (el.classList.contains("is-scrubbing")) return;
    el.classList.remove("is-hovering");
    p.onHover?.(null);
  });
  d.on(track, "keydown", (e) => {
    if (p.onKeyDown?.(e)) {
      e.preventDefault();
      return;
    }
    const step = p.step ?? span() / 100;
    let t = null;
    if (e.key === "ArrowRight") t = p.value + step * (e.shiftKey ? 10 : 1);
    else if (e.key === "ArrowLeft") t = p.value - step * (e.shiftKey ? 10 : 1);
    else if (e.key === "Home") t = p.start;
    else if (e.key === "End") t = p.liveAt ?? p.end;
    if (t == null) return;
    e.preventDefault();
    t = clamp(t, p.start, p.end);
    setValue(t);
    p.onChange?.(t);
  });
  const ro = new ResizeObserver(() => {
    if (track.clientWidth !== width) renderAxis();
  });
  ro.observe(track);
  d.add(() => ro.disconnect());
  render();
  return {
    el,
    setValue,
    update(patch: TimelineProps) {
      const keys = Object.keys(patch);
      Object.assign(p, patch);
      if (keys.length === 1 && keys[0] === "value") setValue(p.value);
      else render();
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}
