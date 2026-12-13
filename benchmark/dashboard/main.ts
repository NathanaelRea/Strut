import * as B from "./data";
import type { HistoryRow, Point } from "./data";

interface Chart {
  id: number;
  box: HTMLElement;
  points: Point[];
  height: number;
  title: string;
  domain: number[];
  plot?: {
    svg: SVGSVGElement;
    cross: SVGLineElement;
    hdot: SVGCircleElement;
    x: (index: number) => number;
    y: (value: number) => number;
  };
}

const { fmtPct, SIMD_LABEL } = B;
const REPO = "https://github.com/NathanaelRea/Strut";
const NS = "http://www.w3.org/2000/svg";
const $ = (id: string) => document.getElementById(id)!;
const short = (sha: string) => (sha || "").slice(0, 7);
const day = (d: string) => (d || "").slice(0, 10);
let allRows: HistoryRow[],
  data: ReturnType<typeof B.shape>,
  charts: Chart[] = [],
  hover: number | null = null;

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  parent: Element,
  text?: string,
) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, String(attrs[k]));
  if (text !== undefined) n.textContent = text;
  if (parent) parent.appendChild(n);
  return n;
}

function html<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function fail(message: string) {
  const s = $("status");
  s.hidden = false;
  s.textContent = message;
  $("content").hidden = true;
}

function drawChart(chart: Chart) {
  const { box, points, height, title, domain } = chart;
  const { commits, anchorChanges } = data;
  const W = Math.max(box.clientWidth, 240);
  const small = W < 480;
  const m = { l: 44, r: 12, t: anchorChanges.length ? 16 : 8, b: 34 };
  const pw = W - m.l - m.r,
    ph = height - m.t - m.b;
  const n = commits.length;
  const x = (i: number) => m.l + (n === 1 ? pw / 2 : (i * pw) / (n - 1));
  const [y0, y1] = domain;
  const y = (v: number) => m.t + ph - ((v - y0) / (y1 - y0)) * ph;
  box.textContent = "";
  const svg = el(
    "svg",
    {
      viewBox: `0 0 ${W} ${height}`,
      height,
      tabindex: 0,
      role: "img",
      "aria-label": `${title}: % change vs anchor per commit. Arrow keys step through commits.`,
    },
    box,
  );

  for (const t of B.niceTicks(y0, y1, Math.max(2, Math.round(ph / 40)))) {
    if (t === 0) continue;
    el("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, svg);
    el(
      "text",
      { class: "tick", x: m.l - 6, y: y(t) + 4, "text-anchor": "end" },
      svg,
      fmtPct(t, t % 1 ? 1 : 0),
    );
  }
  el("line", { class: "zero", x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) }, svg);
  el("text", { class: "tick", x: m.l - 6, y: y(0) + 4, "text-anchor": "end" }, svg, "0%");

  for (const i of anchorChanges) {
    const ax = (x(i - 1) + x(i)) / 2;
    el("line", { class: "anchor-rule", x1: ax, x2: ax, y1: m.t - 4, y2: m.t + ph }, svg);
    const right = ax > m.l + pw / 2;
    el(
      "text",
      {
        class: "anchor-label",
        x: right ? ax - 4 : ax + 4,
        y: m.t - 6,
        "text-anchor": right ? "end" : "start",
      },
      svg,
      `new anchor ${short(commits[i].anchor)}`,
    );
  }

  // x labels: date + short sha as commit links, thinned to fit.
  const every = Math.max(1, Math.ceil(n / Math.max(1, Math.floor(pw / (small ? 70 : 80)))));
  for (let i = 0; i < n; i++) {
    if ((n - 1 - i) % every) continue;
    const a = el("a", { href: `${REPO}/commit/${commits[i].sha}`, target: "_blank" }, svg);
    const anchor = n === 1 ? "middle" : i === 0 ? "start" : i === n - 1 ? "end" : "middle";
    const t = el(
      "text",
      { class: "tick-x", x: x(i), y: m.t + ph + 14, "text-anchor": anchor },
      a,
      day(commits[i].date).slice(5),
    );
    el("tspan", { x: x(i), dy: 12 }, t, short(commits[i].sha));
  }

  const clipId = `clip${chart.id}`;
  el("rect", { x: 0, y: m.t, width: W, height: ph }, el("clipPath", { id: clipId }, el("defs", {}, svg)));
  const bands = el("g", { "clip-path": `url(#${clipId})` }, svg);
  const hasCi = (p: Point) => p !== null && p.lo !== null;
  for (const seg of B.segments(commits, points, hasCi)) {
    if (seg.length === 1) {
      const i = seg[0];
      el(
        "rect",
        {
          class: "band",
          x: x(i) - 3,
          width: 6,
          y: y(points[i]!.hi!),
          height: Math.max(1, y(points[i]!.lo!) - y(points[i]!.hi!)),
          rx: 2,
        },
        bands,
      );
    } else {
      const up = seg.map((i) => `${x(i)},${y(points[i]!.hi!)}`);
      const down = seg
        .slice()
        .reverse()
        .map((i) => `${x(i)},${y(points[i]!.lo!)}`);
      el("path", { class: "band", d: `M${up.join("L")}L${down.join("L")}Z` }, bands);
    }
  }
  const r = small ? 3.5 : 4;
  for (const seg of B.segments(commits, points, Boolean)) {
    if (seg.length > 1)
      el("path", { class: "line", d: "M" + seg.map((i) => `${x(i)},${y(points[i]!.v)}`).join("L") }, svg);
  }
  points.forEach((p, i) => {
    if (p) el("circle", { class: `dot ${commits[i].simd}`, cx: x(i), cy: y(p.v), r }, svg);
  });

  const cross = el("line", { class: "cross", y1: m.t, y2: m.t + ph, visibility: "hidden" }, svg);
  const hdot = el("circle", { class: "hdot", r: r + 3, visibility: "hidden" }, svg);
  chart.plot = { svg, x, y, cross, hdot };

  const indexAt = (evt: MouseEvent) => {
    const rect = svg.getBoundingClientRect();
    const px = ((evt.clientX - rect.left) / rect.width) * W;
    return n === 1 ? 0 : Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / pw) * (n - 1))));
  };
  svg.addEventListener("pointermove", (e) => setHover(indexAt(e), chart));
  svg.addEventListener("pointerleave", () => setHover(null));
  svg.addEventListener("blur", () => setHover(null));
  svg.addEventListener("click", (e) => {
    if (e.target instanceof Element && e.target.closest("a")) return;
    window.open(`${REPO}/commit/${commits[indexAt(e)].sha}`, "_blank");
  });
  svg.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1, Home: -n, End: n }[e.key];
    if (d === undefined) return;
    e.preventDefault();
    const base = hover === null ? (d < 0 ? n : -1) : hover;
    setHover(Math.max(0, Math.min(n - 1, base + d)), chart);
  });
}

function setHover(i: number | null, source?: Chart) {
  hover = i;
  const tip = $("tip");
  for (const c of charts) {
    if (!c.plot) continue;
    const { cross, hdot, x, y } = c.plot;
    const p = i === null ? null : c.points[i];
    cross.setAttribute("visibility", i === null ? "hidden" : "visible");
    if (i !== null) {
      cross.setAttribute("x1", String(x(i!)));
      cross.setAttribute("x2", String(x(i!)));
    }
    hdot.setAttribute("visibility", p ? "visible" : "hidden");
    if (p) {
      hdot.setAttribute("cx", String(x(i!)));
      hdot.setAttribute("cy", String(y(p.v)));
    }
  }
  if (i === null || !source?.plot) {
    tip.hidden = true;
    return;
  }
  const p = source.points[i],
    cm = data.commits[i];
  tip.textContent = "";
  tip.append(html("div", "t", source.title), html("div", "v", p ? fmtPct(p.v, 2) : "no data"));
  if (p && p.lo !== null) tip.appendChild(html("div", "ci", `CI ${fmtPct(p.lo, 2)} to ${fmtPct(p.hi, 2)}`));
  tip.appendChild(html("div", "m", `${day(cm.date)} · ${short(cm.sha)} · anchor ${short(cm.anchor)}`));
  const cpu = html("div", "m cpu");
  cpu.append(html("i", cm.simd), `${cm.cpu || "unknown CPU"} · ${SIMD_LABEL[cm.simd]}`);
  tip.appendChild(cpu);
  tip.hidden = false;
  const rect = source.plot.svg.getBoundingClientRect();
  const px = rect.left + (source.plot.x(i) / source.plot.svg.viewBox.baseVal.width) * rect.width;
  const tw = tip.offsetWidth,
    th = tip.offsetHeight;
  let left = px + 12;
  if (left + tw > window.innerWidth - 8) left = px - tw - 12;
  tip.style.left = Math.max(8, left) + "px";
  tip.style.top = Math.max(8, Math.min(window.innerHeight - th - 8, rect.top + 8)) + "px";
}

function buildTable() {
  const t = $("table") as HTMLTableElement;
  t.textContent = "";
  const head = t.createTHead().insertRow();
  for (const h of ["Date", "Commit", "Anchor", "CPU", "Geomean", ...data.cases.map((c) => c.name)])
    head.appendChild(html("th", "", h));
  const body = t.createTBody();
  const cell = (p: Point) =>
    p ? fmtPct(p.v) + (p.lo !== null ? ` [${fmtPct(p.lo)}, ${fmtPct(p.hi)}]` : "") : "—";
  for (let i = data.commits.length - 1; i >= 0; i--) {
    const cm = data.commits[i],
      tr = body.insertRow();
    tr.insertCell().textContent = day(cm.date);
    const a = html("a", "", short(cm.sha));
    a.href = `${REPO}/commit/${cm.sha}`;
    tr.insertCell().appendChild(a);
    tr.insertCell().textContent = short(cm.anchor);
    tr.insertCell().textContent = `${cm.cpu || "unknown"} (${SIMD_LABEL[cm.simd]})`;
    tr.insertCell().textContent = cell(data.geomean[i]);
    for (const c of data.cases) tr.insertCell().textContent = cell(c.points[i]);
  }
}

function render() {
  const key = ($("cpu") as HTMLSelectElement).value;
  data = B.shape(B.filterRows(allRows, key));
  setHover(null);
  const shared = ($("shared") as HTMLInputElement).checked;
  const grid = $("cases");
  grid.textContent = "";
  charts = [
    {
      id: 0,
      box: $("geomean"),
      points: data.geomean,
      height: 280,
      title: "Geomean",
      domain: B.extent([data.geomean]),
    },
  ];
  const sharedDomain = B.extent(data.cases.map((c) => c.points));
  for (const c of data.cases) {
    if (c.points.every((p) => !p)) continue;
    const card = html("div", "card");
    const lp = c.points[c.points.length - 1];
    const box = html("div");
    card.append(
      html("h3", "", c.name),
      html("div", "latest", lp ? `Latest ${fmtPct(lp.v)}` : "No data in latest run"),
      box,
    );
    grid.appendChild(card);
    charts.push({
      id: charts.length,
      box,
      points: c.points,
      height: 170,
      title: c.name,
      domain: shared ? sharedDomain : B.extent([c.points]),
    });
  }
  for (const c of charts) drawChart(c);
  buildTable();
}

function buildControls() {
  const o = B.cpuOptions(allRows);
  const sel = $("cpu") as HTMLSelectElement;
  const opt = (key: string, label: string, parent: HTMLElement) => {
    const e = html("option", "", label);
    e.value = key;
    parent.appendChild(e);
  };
  opt("all", `All CPUs (${o.all})`, sel);
  const g1 = html("optgroup");
  g1.label = "Instruction set";
  for (const s of o.simd) opt(s.key, `${s.label} (${s.count})`, g1);
  const g2 = html("optgroup");
  g2.label = "CPU model";
  for (const mdl of o.models) opt(mdl.key, `${mdl.label} (${mdl.count})`, g2);
  sel.append(g1, g2);
  sel.value = B.filterFromHash(location.hash, allRows);
  sel.addEventListener("change", () => {
    history.replaceState(
      null,
      "",
      sel.value === "all" ? location.pathname + location.search : `#cpu=${encodeURIComponent(sel.value)}`,
    );
    render();
  });
  window.addEventListener("hashchange", () => {
    sel.value = B.filterFromHash(location.hash, allRows);
    render();
  });
  ($("shared") as HTMLInputElement).addEventListener("change", render);

  const legend = $("legend");
  for (const s of o.simd) {
    const span = html("span");
    span.append(html("i", s.simd), s.label);
    legend.appendChild(span);
  }

  const last = allRows[allRows.length - 1];
  const meta = $("meta");
  const item = (label: string, value: string, href?: string) => {
    const span = html("span", "", label + " ");
    const b = html(href ? "a" : "b", "", value);
    if (href) b.setAttribute("href", href);
    span.appendChild(b);
    meta.appendChild(span);
  };
  item("Current anchor", short(last.anchor_sha), `${REPO}/commit/${last.anchor_sha}`);
  item("Runs", String(o.all));
  item("CPUs", `${o.models.length} models · ` + o.simd.map((s) => `${s.count} ${s.label}`).join(" · "));
  item("Last run", day(last.date));
}

function show(rows: HistoryRow[]) {
  allRows = rows;
  $("status").hidden = true;
  $("content").hidden = false;
  buildControls();
  render();
  let w = window.innerWidth;
  new ResizeObserver(() => {
    if (window.innerWidth !== w) {
      w = window.innerWidth;
      render();
    }
  }).observe(document.body);
}

fetch("history.jsonl", { cache: "no-store" })
  .then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.text();
  })
  .then((text) => {
    let rows;
    try {
      rows = B.parseHistory(text);
    } catch (e) {
      return fail(`history.jsonl is not valid JSON Lines: ${String(e)}`);
    }
    if (!rows.length) return fail("No benchmark rows recorded yet. CI appends one per main commit.");
    show(rows);
  })
  .catch((e) =>
    fail(
      `Could not load history.jsonl (${e.message}). Serve this page over HTTP next to history.jsonl; file:// URLs can't fetch it.`,
    ),
  );
