// Height profile for buildings: per floor level, the peak horizontal displacement from the
// envelope and the displacement at the playhead; per storey, the interstory drift ratio at the
// playhead and, on request, its peak over the run from one node history per level.
// Per playhead tick the work is O(levels): 16 sampled nodes per level and a canvas redraw.
import * as ui from "../../ui/index.js";
import { isLive, displayGeometry } from "../../state/app.js";
import { detectLevels, envelopeProfile, frameProfile, driftsFrom, LEVEL_RULE } from "./levels.js";

const { h } = ui;
const DIRS = ["x", "y", "z"];
const MAX_HISTORY_LEVELS = 400;

export function createProfile(app, { prefs, savePrefs }) {
  const d = ui.disposer();
  let active = false,
    levelsInfo = null,
    geometry = null,
    env = null,
    envState = null;
  let now = null,
    nowDrift = null,
    nowFrame = -1,
    peakDrift = null,
    peakState = "idle",
    peakNote = null;
  let hoverLevel = null,
    drawQueued = false,
    panels = [],
    head = null,
    peakEpoch = 0;
  let source = prefs.driftSource === "peak" ? "peak" : "playhead";

  const canvas = h("canvas", { class: "plots-profile-canvas", role: "img" });
  const plotEl = h("div", { class: "plots-profile-plot", tabindex: "0" }, canvas);
  const ruleEl = h("div", { class: "plots-profile-rule" });
  const readEl = h("div", { class: "plots-profile-read" });
  const side = h("div", { class: "plots-side plots-profile-side" }, readEl, ruleEl);
  const body = h("div", { class: "plots-profile-body" }, side, plotEl);
  const stateEl = h("div", { class: "plots-state", hidden: true });
  const el = h("div", { class: "plots-profile" }, body, stateEl);

  const sourceSeg = ui.createSegmented({
    size: "sm",
    label: "Drift",
    value: source,
    options: [
      { value: "playhead", label: "Drift at playhead", title: "Interstory drift ratio at the current frame" },
      {
        value: "peak",
        label: "Peak drift",
        title: "Peak interstory drift ratio over the run, from one node history per level",
      },
    ],
    onChange: (v) => app.setResultMode(v === "peak" ? "envelope" : "step"),
  });
  const tools = [sourceSeg];
  ui.setTip(ruleEl, LEVEL_RULE);

  // ---- data
  function onGeometry(s) {
    const g = displayGeometry(s);
    if (g === geometry) return;
    geometry = g;
    levelsInfo = g ? detectLevels(g) : null;
    env = null;
    now = null;
    nowDrift = null;
    peakDrift = null;
    peakState = "idle";
    peakNote = null;
    peakEpoch++;
    hoverLevel = null;
    if (levelsInfo?.ok && source === "peak") loadPeak();
  }
  function onEnvelope(s) {
    envState = s.run.envelope;
    env = envState.data && levelsInfo?.ok ? envelopeProfile(levelsInfo, envState.data) : null;
  }
  function frameUpdate() {
    if (!active || !levelsInfo?.ok || !head) return;
    const frame = head.shownFrame;
    if (frame === nowFrame && now) return;
    const disp = frame >= 0 ? app.frameCache.get(frame) : null;
    if (!disp || disp.length !== geometry.coords.length) return;
    nowFrame = frame;
    now = frameProfile(levelsInfo, disp);
    nowDrift = driftsFrom(levelsInfo, now);
    queueDraw();
    paintRead();
  }
  async function loadPeak() {
    const s = app.getState();
    if (!levelsInfo?.ok || !s.run.id || s.run.count <= s.run.firstFrame) {
      peakState = "idle";
      peakNote = "Run the script first.";
      return;
    }
    if (isLive(s)) {
      peakState = "idle";
      peakNote = "Peak drift is computed when the run ends.";
      return;
    }
    if (levelsInfo.levels.length > MAX_HISTORY_LEVELS) {
      peakState = "idle";
      peakNote = `Too many levels (${levelsInfo.levels.length}) to load one history each.`;
      return;
    }
    const epoch = ++peakEpoch;
    peakState = "loading";
    peakNote = null;
    paintAll();
    const tags = levelsInfo.levels.map((lv) => geometry.nodeIds[lv.rep]);
    const results = await Promise.all(tags.map((t) => app.loadNodeHistory(t)));
    if (epoch !== peakEpoch) return;
    const bad = results.find((r) => r.status !== "ready");
    if (bad) {
      peakState = bad.unsupported ? "unsupported" : "error";
      peakNote = bad.unsupported
        ? "Node histories are not available with this engine."
        : (bad.error ?? "Could not load the level histories.");
      paintAll();
      return;
    }
    const comps = levelsInfo.horiz.map((k) => ["ux", "uy", "uz"][k]);
    const peak = [];
    for (let k = 1; k < tags.length; k++) {
      const hgt = levelsInfo.levels[k].z - levelsInfo.levels[k - 1].z;
      const a = results[k - 1].data,
        b = results[k].data;
      const n = Math.min(a.times.length, b.times.length);
      peak.push(
        comps.map((c) => {
          let m = 0,
            at = 0;
          for (let i = 0; i < n; i++) {
            const v = (b[c][i] - a[c][i]) / hgt;
            if (Math.abs(v) > Math.abs(m)) {
              m = v;
              at = i;
            }
          }
          return { value: Math.abs(m), frame: s.run.firstFrame + at };
        }),
      );
    }
    peakDrift = peak;
    peakState = "ready";
    paintAll();
  }

  // ---- drawing
  function queueDraw() {
    if (drawQueued || !active) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      draw();
    });
  }
  function theme() {
    const v = (n) => ui.cssVar(n, el);
    return {
      bg: v("--plot-bg"),
      grid: v("--plot-grid"),
      strong: v("--plot-grid-strong"),
      axis: v("--plot-axis"),
      text: v("--plot-text"),
      cursor: v("--plot-cursor"),
      hover: v("--plot-hover"),
      font: v("--font"),
      c: [v("--plot-1"), v("--plot-2")],
      mark: v("--plot-8"),
    };
  }
  function draw() {
    const r = plotEl.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1,
      W = Math.max(1, Math.floor(r.width)),
      H = Math.max(1, Math.floor(r.height));
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      canvas.style.width = `${W}px`;
      canvas.style.height = `${H}px`;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const t = theme();
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, W, H);
    if (!levelsInfo?.ok) return;
    const units = app.getState().view.units;
    const L = levelsInfo.levels,
      dirs = levelsInfo.horiz.map((k) => DIRS[k]);
    const z0 = L[0].z,
      z1 = L[L.length - 1].z;
    ctx.font = `10px ${t.font}`;
    const zT = ui.niceTicks(z0, z1, Math.max(2, Math.floor((H - 40) / 28)));
    const zf = ui.tickFormatter(zT.step, Math.max(Math.abs(z0), Math.abs(z1)));
    let lw = 0;
    for (const z of zT.ticks) if (z >= z0 && z <= z1) lw = Math.max(lw, ctx.measureText(zf(z)).width);
    const top = 22,
      bottom = 22,
      left = Math.ceil(lw) + 26,
      gap = 18;
    const pw = (W - left - 12 - gap) / 2;
    const py = (z) => top + (1 - (z - z0) / (z1 - z0 || 1)) * (H - top - bottom);
    const dispSeries = [],
      driftSeries = [];
    dirs.forEach((dir, q) => {
      if (env)
        dispSeries.push({
          color: t.c[q],
          dash: [],
          values: env.map((u) => u[q]),
          dots: true,
          label: `peak |u${dir}|`,
        });
      if (now)
        dispSeries.push({ color: t.c[q], dash: [3, 3], values: now.map((u) => u[q]), label: `u${dir} now` });
      if (nowDrift && (source === "playhead" || !peakDrift))
        driftSeries.push({
          color: t.c[q],
          dash: source === "peak" ? [3, 3] : [],
          storey: true,
          values: nowDrift.map((dd) => dd[q] * 100),
          label: `${dir} now`,
        });
      if (peakDrift && source === "peak")
        driftSeries.push({
          color: t.c[q],
          dash: [],
          storey: true,
          values: peakDrift.map((dd) => dd[q].value * 100),
          label: `peak |${dir}|`,
        });
    });
    const max = maxDrift();
    panels = [
      panel(ctx, t, {
        x: left,
        w: pw,
        H,
        top,
        bottom,
        py,
        z0,
        z1,
        zT,
        zf,
        axis: true,
        title: `Displacement${units.length ? ` (${units.length})` : ""}`,
        series: dispSeries,
      }),
      panel(ctx, t, {
        x: left + pw + gap,
        w: pw,
        H,
        top,
        bottom,
        py,
        z0,
        z1,
        zT,
        zf,
        axis: false,
        title: "Interstory drift ratio (%)",
        series: driftSeries,
        mark: max,
      }),
    ];
    // Level ticks on the height axis.
    ctx.strokeStyle = t.axis;
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (L.length <= 60)
      for (const lv of L) {
        const y = Math.round(py(lv.z)) + 0.5;
        ctx.moveTo(left - 3, y);
        ctx.lineTo(left, y);
      }
    ctx.stroke();
    ctx.save();
    ctx.translate(10, top);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillStyle = t.text;
    ctx.fillText(`Elevation${units.length ? ` (${units.length})` : ""}`, 0, 0);
    ctx.restore();
    if (hoverLevel != null) {
      const y = Math.round(py(L[hoverLevel].z)) + 0.5;
      ctx.strokeStyle = t.hover;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(W - 12, y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    canvas.setAttribute("aria-label", `Height profile over ${L.length} levels`);
  }
  function panel(ctx, t, o) {
    const vals = o.series.flatMap((s) => s.values).filter(Number.isFinite);
    let a = Math.min(0, ...vals),
      b = Math.max(0, ...vals);
    if (!(b > a)) {
      a = -1;
      b = 1;
    }
    const pad = (b - a) * 0.08;
    a -= a < 0 ? pad : 0;
    b += pad;
    const xT = ui.niceTicks(a, b, Math.max(2, Math.floor(o.w / 70)));
    const xf = ui.tickFormatter(xT.step, Math.max(Math.abs(a), Math.abs(b)));
    const px = (v) => o.x + ((v - a) / (b - a)) * o.w;
    const ybot = o.H - o.bottom;
    ctx.lineWidth = 1;
    ctx.strokeStyle = t.grid;
    ctx.beginPath();
    for (const z of o.zT.ticks)
      if (z >= o.z0 && z <= o.z1) {
        const y = Math.round(o.py(z)) + 0.5;
        ctx.moveTo(o.x, y);
        ctx.lineTo(o.x + o.w, y);
      }
    for (const v of xT.ticks)
      if (v >= a && v <= b) {
        const x = Math.round(px(v)) + 0.5;
        ctx.moveTo(x, o.top);
        ctx.lineTo(x, ybot);
      }
    ctx.stroke();
    if (a < 0 && b > 0) {
      ctx.strokeStyle = t.strong;
      ctx.beginPath();
      const x = Math.round(px(0)) + 0.5;
      ctx.moveTo(x, o.top);
      ctx.lineTo(x, ybot);
      ctx.stroke();
    }
    ctx.strokeStyle = t.axis;
    ctx.beginPath();
    ctx.moveTo(o.x + 0.5, o.top);
    ctx.lineTo(o.x + 0.5, ybot + 0.5);
    ctx.lineTo(o.x + o.w, ybot + 0.5);
    ctx.stroke();
    ctx.fillStyle = t.text;
    ctx.textBaseline = "middle";
    if (o.axis) {
      ctx.textAlign = "right";
      for (const z of o.zT.ticks)
        if (z >= o.z0 && z <= o.z1) ctx.fillText(o.zf(z), o.x - 6, Math.round(o.py(z)));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    let last = -Infinity;
    for (const v of xT.ticks) {
      if (v < a || v > b) continue;
      const s = xf(v),
        x = px(v),
        w = ctx.measureText(s).width;
      if (x - w / 2 < last + 6) continue;
      ctx.fillText(s, Math.min(Math.max(x, o.x + w / 2), o.x + o.w - w / 2), ybot + 5);
      last = x + w / 2;
    }
    // Title and legend on one line above the plot.
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillStyle = t.text;
    ctx.font = `600 10px ${t.font}`;
    ctx.fillText(o.title, o.x, 10);
    let lx = o.x + ctx.measureText(o.title).width + 12;
    ctx.font = `10px ${t.font}`;
    for (const s of o.series) {
      const w = ctx.measureText(s.label).width + 22;
      if (lx + w > o.x + o.w) break;
      ctx.strokeStyle = s.color;
      ctx.setLineDash(s.dash);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lx, 10.5);
      ctx.lineTo(lx + 14, 10.5);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = t.text;
      ctx.fillText(s.label, lx + 18, 10);
      lx += w;
    }
    // Series.
    const L = levelsInfo.levels;
    ctx.save();
    ctx.beginPath();
    ctx.rect(o.x, o.top - 4, o.w + 4, ybot - o.top + 8);
    ctx.clip();
    for (const s of o.series) {
      ctx.strokeStyle = s.color;
      ctx.setLineDash(s.dash);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      if (s.storey) {
        s.values.forEach((v, k) => {
          const x = px(v),
            ya = o.py(L[k].z),
            yb = o.py(L[k + 1].z);
          if (k === 0) ctx.moveTo(x, ya);
          else ctx.lineTo(x, ya);
          ctx.lineTo(x, yb);
        });
      } else
        s.values.forEach((v, k) => (k ? ctx.lineTo(px(v), o.py(L[k].z)) : ctx.moveTo(px(v), o.py(L[k].z))));
      ctx.stroke();
      ctx.setLineDash([]);
      if (s.dots && L.length <= 60) {
        ctx.fillStyle = s.color;
        s.values.forEach((v, k) => {
          ctx.beginPath();
          ctx.arc(px(v), o.py(L[k].z), 2, 0, Math.PI * 2);
          ctx.fill();
        });
      }
    }
    ctx.restore();
    if (o.mark) {
      const { k, q, value } = o.mark;
      const v = value * 100;
      const x = px(v),
        y = (o.py(L[k].z) + o.py(L[k + 1].z)) / 2;
      ctx.fillStyle = t.mark;
      ctx.strokeStyle = t.bg;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      const text = `peak ${ui.formatNumber(v, { digits: 3 })} % ${DIRS[levelsInfo.horiz[q]]}`;
      const tw = ctx.measureText(text).width;
      const tx = x + 8 + tw > o.x + o.w ? x - 8 - tw : x + 8;
      const ty = Math.min(y, ybot - 10);
      ctx.fillStyle = t.bg;
      ctx.fillRect(tx - 2, ty - 7, tw + 4, 14);
      ctx.fillStyle = t.mark;
      ctx.textBaseline = "middle";
      ctx.fillText(text, tx, ty);
    }
    return { x: o.x, w: o.w, a, b, px };
  }
  function maxDrift() {
    const list = source === "peak" && peakDrift ? peakDrift.map((r) => r.map((c) => c.value)) : nowDrift;
    if (!list) return null;
    let best = null;
    list.forEach((row, k) =>
      row.forEach((v, q) => {
        if (!best || Math.abs(v) > Math.abs(best.value)) best = { k, q, value: v };
      }),
    );
    if (best && source === "peak" && peakDrift) best.frame = peakDrift[best.k][best.q].frame;
    return best;
  }

  // ---- side readout
  function paintRead() {
    if (!levelsInfo?.ok) return;
    const s = app.getState();
    const L = levelsInfo.levels,
      u = s.view.units.length,
      dirs = levelsInfo.horiz.map((k) => DIRS[k]);
    const f = (v) => (v == null || !Number.isFinite(v) ? "–" : ui.formatNumber(v, { digits: s.view.digits }));
    const pct = (v) =>
      v == null || !Number.isFinite(v) ? "–" : `${ui.formatNumber(v * 100, { digits: 3 })} %`;
    const k = hoverLevel ?? L.length - 1;
    const lines = [];
    lines.push(
      row(
        hoverLevel == null ? "Roof" : "Level",
        `${k} of ${L.length - 1}`,
        `z ${f(L[k].z)}${u ? ` ${u}` : ""}`,
      ),
    );
    dirs.forEach((dir, q) =>
      lines.push(
        row(`Peak |u${dir}|`, env ? f(env[k][q]) : envState?.status === "loading" ? "loading" : "–", u),
      ),
    );
    dirs.forEach((dir, q) => lines.push(row(`u${dir} now`, now ? f(now[k][q]) : "–", u)));
    if (k > 0) {
      const src = source === "peak" && peakDrift ? peakDrift[k - 1].map((c) => c.value) : nowDrift?.[k - 1];
      dirs.forEach((dir, q) =>
        lines.push(
          row(
            `Drift ${dir} ${k - 1}–${k}`,
            src ? pct(src[q]) : "–",
            source === "peak" && peakDrift ? "peak" : "now",
          ),
        ),
      );
    }
    const max = maxDrift();
    const maxLine = max
      ? h(
          "button",
          {
            type: "button",
            class: "plots-profile-max",
            onClick: () => {
              if (max.frame != null) app.seekFrame(max.frame);
            },
          },
          `Max drift ${pct(max.value)} in ${DIRS[levelsInfo.horiz[max.q]]}, storey ${max.k}–${max.k + 1} (z ${f(L[max.k].z)}–${f(L[max.k + 1].z)}${u ? ` ${u}` : ""})` +
            (max.frame != null
              ? ` at frame ${ui.formatInt(max.frame - s.run.firstFrame + 1)}`
              : " at the playhead"),
        )
      : null;
    const status =
      source === "peak" && peakState !== "ready"
        ? h(
            "div",
            { class: ui.cx("plots-profile-note", { "is-error": peakState === "error" }) },
            peakState === "loading"
              ? [ui.createSpinner({ size: 10 }).el, ` Loading ${L.length} level histories…`]
              : (peakNote ?? ""),
          )
        : null;
    ui.clear(readEl, lines, maxLine, status);
    if (maxLine && max.frame != null) ui.setTip(maxLine, "Move the playhead to this frame");
  }
  function row(label, value, unit) {
    return h(
      "div",
      { class: "plots-profile-line" },
      h("span", { class: "plots-profile-k" }, label),
      h("span", { class: "plots-num plots-profile-v" }, value),
      h("span", { class: "plots-profile-u" }, unit ?? ""),
    );
  }

  // ---- states
  function paintState(s) {
    let state = null;
    const g = displayGeometry(s);
    if (!g && !s.script)
      state = {
        icon: "chart",
        title: "No script open",
        help: "Open a script to see its floors and, after a run, the response up the height.",
        action: s.metaError
          ? undefined
          : { label: "Open script…", icon: "folder-open", onClick: () => app.runCommand("app.open") },
      };
    else if (!g)
      state = {
        icon: "chart",
        title: "No model",
        help: "The script has not built a model yet. Its floors appear once it has.",
      };
    else if (!levelsInfo?.ok)
      state = {
        icon: "unavailable",
        tone: "unavailable",
        title: "Not a building-like model",
        help: levelsInfo?.reason ?? "",
      };
    else if (!s.run.id)
      state = {
        icon: "chart",
        title: `${levelsInfo.levels.length - 1} storeys found`,
        help: "Run the script to plot peak displacement and interstory drift up the height.",
        action: s.metaError
          ? undefined
          : {
              label: "Run",
              icon: "play",
              shortcut: "Mod+Enter",
              onClick: () => void app.runCommand("app.run"),
            },
      };
    else if (s.run.envelope.unsupported)
      state = {
        icon: "unavailable",
        tone: "unavailable",
        title: "Not available with this engine",
        help: "This backend does not serve the displacement envelope.",
      };
    else if (s.run.envelope.status === "error")
      state = {
        icon: "error",
        tone: "failed",
        title: "Could not load the envelope",
        help: s.run.envelope.error,
      };
    else if (s.run.count <= s.run.firstFrame)
      state = {
        icon: "chart",
        title: isLive(s) ? "Waiting for the first frame" : "No frames in this run",
        help: isLive(s)
          ? "The profile appears as soon as results stream in."
          : (s.run.error ?? "The run recorded no results."),
      };
    body.hidden = !!state;
    stateEl.hidden = !state;
    sourceSeg.el.hidden = !!state;
    if (state) ui.clear(stateEl, ui.createEmptyState({ ...state, compact: true }).el);
    if (!state && levelsInfo?.ok) {
      const nodes = levelsInfo.levels.reduce((a, lv) => a + lv.nodes.length, 0);
      ruleEl.textContent =
        `${levelsInfo.levels.length - 1} storeys · ${ui.formatInt(nodes)} nodes on ${levelsInfo.levels.length} levels. ` +
        "A level is an elevation with beams joining 3 or more nodes (2 in 2D), or the supports. " +
        "Drift: mean of up to 16 nodes per level; peak drift: the node nearest each level's centre.";
    }
  }
  function paintAll() {
    if (!active) return;
    const s = app.getState();
    onGeometry(s);
    paintState(s);
    paintRead();
    queueDraw();
  }

  // ---- interaction
  d.on(plotEl, "pointermove", (e) => {
    if (!levelsInfo?.ok) return;
    const r = plotEl.getBoundingClientRect(),
      y = e.clientY - r.top;
    const L = levelsInfo.levels,
      H = r.height,
      z0 = L[0].z,
      z1 = L[L.length - 1].z;
    const z = z0 + (1 - (y - 22) / (H - 44)) * (z1 - z0);
    let best = 0;
    for (let k = 1; k < L.length; k++) if (Math.abs(L[k].z - z) < Math.abs(L[best].z - z)) best = k;
    if (best !== hoverLevel) {
      hoverLevel = best;
      paintRead();
      queueDraw();
    }
  });
  d.on(plotEl, "pointerleave", () => {
    hoverLevel = null;
    paintRead();
    queueDraw();
  });
  d.on(plotEl, "click", () => {
    if (hoverLevel == null || !levelsInfo?.ok) return;
    const lv = levelsInfo.levels[hoverLevel];
    app.setSelection([{ kind: "node", tag: geometry.nodeIds[lv.rep] }]);
  });
  ui.setTip(plotEl, "Hover for values at a level; click to select the level's centre node");

  // ---- subscriptions
  d.add(
    app.select(
      (s) => displayGeometry(s),
      (_, s) => {
        onGeometry(s);
        onEnvelope(s);
        paintAll();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.envelope,
      (_, s) => {
        onEnvelope(s);
        paintAll();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.id,
      () => {
        peakDrift = null;
        peakState = "idle";
        peakEpoch++;
        now = null;
        nowDrift = null;
        nowFrame = -1;
        paintAll();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.status,
      (_, s) => {
        if (
          !isLive(s) &&
          source === "peak" &&
          levelsInfo?.ok &&
          peakState !== "ready" &&
          s.run.count > s.run.firstFrame
        )
          loadPeak();
        if (active && s.run.count > s.run.firstFrame) void app.loadEnvelope(!isLive(s));
        paintAll();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.run.count > s.run.firstFrame,
      (has) => {
        if (has && active) void app.loadEnvelope();
        paintAll();
      },
    ),
  );
  d.add(
    app.select(
      (s) => s.view.units,
      () => paintAll(),
    ),
  );
  d.add(
    app.select(
      (s) => s.metaError,
      (_, s) => paintState(s),
    ),
  );
  d.add(
    app.select(
      (s) => s.view.resultMode,
      (mode) => {
        source = mode === "envelope" ? "peak" : "playhead";
        sourceSeg.update({ value: source });
        if (source === "peak" && active) loadPeak();
        paintAll();
      },
    ),
  );
  d.add(
    app.subscribePlayhead((hd) => {
      head = hd;
      frameUpdate();
    }),
  );
  // Once requested, the state refreshes the envelope by itself while a run is live.
  const ro = new ResizeObserver(() => queueDraw());
  ro.observe(plotEl);
  d.add(() => ro.disconnect());
  d.add(ui.onThemeChange(() => requestAnimationFrame(() => queueDraw())));

  // ---- export
  function csv() {
    if (!levelsInfo?.ok) return null;
    const s = app.getState();
    const u = s.view.units.length,
      uu = u ? ` (${u})` : "";
    const dirs = levelsInfo.horiz.map((k) => DIRS[k]);
    const address = app.frameAddress(nowFrame);
    const nowLabel = address?.frame ?? "unavailable";
    const head = [
      ...Object.keys(app.exportColumns(null)),
      "level",
      `elevation${uu}`,
      "nodes",
      ...dirs.map((x) => `peak |u${x}|${uu}`),
      ...dirs.map((x) => `u${x} at frame ${nowLabel}${uu}`),
      ...dirs.map((x) => `drift ratio ${x} at frame ${nowLabel} (storey below)`),
      ...(peakDrift ? dirs.map((x) => `peak |drift ratio ${x}| (storey below)`) : []),
    ];
    const rows = [head];
    const f32 = (v) => (v == null || !Number.isFinite(v) ? v : Number(v.toPrecision(9)));
    levelsInfo.levels.forEach((lv, k) =>
      rows.push([
        ...Object.values(app.exportColumns(nowFrame)),
        k,
        lv.z,
        lv.nodes.length,
        ...dirs.map((_, q) => f32(env?.[k][q])),
        ...dirs.map((_, q) => f32(now?.[k][q])),
        ...dirs.map((_, q) => (k ? f32(nowDrift?.[k - 1][q]) : null)),
        ...(peakDrift ? dirs.map((_, q) => (k ? peakDrift[k - 1][q].value : null)) : []),
      ]),
    );
    return [...app.exportHeader({ fields: ["nodeDisplacement"] }), ui.toCSV(rows)].join("\n");
  }

  return {
    el,
    tools,
    setActive(on) {
      active = on;
      if (!on) return;
      const s = app.getState();
      if (s.run.count > s.run.firstFrame) void app.loadEnvelope();
      nowFrame = -1;
      paintAll();
      frameUpdate();
    },
    exportCSV() {
      const text = csv();
      if (!text) {
        ui.showToast({ tone: "info", title: "Nothing to export", message: "The model has no floor levels." });
        return;
      }
      const name = app.exportStem("height-profile-frame" + app.exportColumns(nowFrame).frame);
      ui.download(`${name}.csv`, text);
    },
    async exportPNG() {
      const name = app.exportStem();
      draw();
      const blob = await new Promise<Blob | null>((res) => canvas.toBlob(res, "image/png"));
      ui.download(`${name}-height-profile.png`, blob);
    },
    destroy() {
      d.run();
      el.remove();
    },
  };
}
