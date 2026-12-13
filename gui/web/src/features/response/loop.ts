import { createChart } from "../../ui/index.js";

// The kit draws the whole loop and cursor. Keep a separate incremental trace for
// completed steps so ordinary forward playback paints only the newly traversed segment.
export function createLoop(props) {
  let pending,
    last = -1,
    frame = -1,
    transform = "";
  const positions = new Map();
  const schedule = () => {
    if (pending == null)
      pending = requestAnimationFrame(() => {
        pending = null;
        paint();
      });
  };
  const background = (series) => series.map((s) => ({ ...s, color: s.color + "55" }));
  const chart = createChart({
    ...props,
    series: background(props.series),
    onView: schedule,
    onLayout: schedule,
  });
  const host = chart.el.querySelector(".ui-chart-plot"),
    canvas = document.createElement("canvas");
  host.insertBefore(canvas, host.querySelector(".ui-chart-over"));
  canvas.style.pointerEvents = "none";
  const marker = document.createElement("canvas");
  marker.style.pointerEvents = "none";
  host.insertBefore(marker, host.querySelector(".ui-chart-over"));
  const observer = new ResizeObserver(schedule);
  observer.observe(host);
  const stepSample = (event) => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    const frames = props.series[0].frames;
    let lo = 0,
      hi = frames.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (frames[mid] < frame) lo = mid + 1;
      else hi = mid;
    }
    const next = event.key === "ArrowLeft" ? lo - 1 : lo + Number(frames[lo] === frame);
    event.preventDefault();
    event.stopImmediatePropagation();
    props.onCursor(Math.max(0, Math.min(frames.length - 1, next)));
  };
  host.addEventListener("keydown", stepSample, true);
  function paint() {
    const v = chart.view(),
      m = chart.margins(),
      w = host.clientWidth,
      h = host.clientHeight,
      dpr = devicePixelRatio || 1;
    if (!v || !w || !h) return;
    const key = [w, h, dpr, v.x0, v.x1, v.y0, v.y1, m.l, m.r, m.t, m.b].join("|");
    const ctx = canvas.getContext("2d");
    if (key !== transform || frame < last) {
      transform = key;
      last = -1;
      positions.clear();
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      } else {
        ctx.resetTransform();
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
      canvas.style.width = w + "px";
      canvas.style.height = h + "px";
    }
    if (marker.width !== canvas.width || marker.height !== canvas.height || !marker.style.width) {
      marker.width = canvas.width;
      marker.height = canvas.height;
      marker.style.width = canvas.style.width;
      marker.style.height = canvas.style.height;
    }
    if (last === frame) return;
    const dots = marker.getContext("2d");
    dots.setTransform(dpr, 0, 0, dpr, 0, 0);
    dots.clearRect(0, 0, w, h);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t, Math.max(0, w - m.r - m.l), Math.max(0, h - m.b - m.t));
    ctx.clip();
    for (const series of props.series) {
      ctx.beginPath();
      let lo = 0,
        hi = series.frames.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (series.frames[mid] <= frame) lo = mid + 1;
        else hi = mid;
      }
      const sample = lo - 1,
        until = props.envelope ? series.frames.length - 1 : sample;
      let start = true;
      for (let i = Math.max(0, positions.get(series) ?? 0); i <= until; i++) {
        const x = m.l + ((series.x[i] - v.x0) / (v.x1 - v.x0)) * (w - m.l - m.r);
        const y = m.t + ((v.y1 - series.y[i]) / (v.y1 - v.y0)) * (h - m.t - m.b);
        if (!Number.isFinite(x + y)) {
          start = true;
          continue;
        }
        if (start) {
          ctx.moveTo(x, y);
          start = false;
        } else ctx.lineTo(x, y);
      }
      positions.set(series, until);
      if (series.frames[sample] === frame) {
        const x = m.l + ((series.x[sample] - v.x0) / (v.x1 - v.x0)) * (w - m.l - m.r);
        const y = m.t + ((v.y1 - series.y[sample]) / (v.y1 - v.y0)) * (h - m.t - m.b);
        if (x >= m.l && x <= w - m.r && y >= m.t && y <= h - m.b) {
          dots.beginPath();
          dots.arc(x, y, 4, 0, 2 * Math.PI);
          dots.fillStyle = series.color;
          dots.fill();
        }
      }
      ctx.strokeStyle = series.color;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
    last = frame;
  }
  return {
    ...chart,
    updateData(next) {
      const changedCall = props.xLabel !== next.xLabel;
      props = next;
      // Keep the mounted chart and zoom. Repaint the trace against the new
      // data even if the playhead hasn't moved since the previous snapshot.
      transform = "";
      chart.update({ ...next, series: background(next.series) });
      if (changedCall) chart.resetView();
      schedule();
    },
    setFrame(value) {
      frame = value;
      chart.setCursor(null);
      schedule();
    },
    async toPNG({ scale }) {
      paint();
      const img = await createImageBitmap(await chart.toPNG({ scale }));
      const out = document.createElement("canvas");
      out.width = img.width;
      out.height = img.height;
      const ctx = out.getContext("2d");
      ctx.drawImage(img, 0, 0);
      img.close();
      const top = out.height - host.clientHeight * scale;
      for (const layer of [canvas, marker, host.querySelector<HTMLCanvasElement>(".ui-chart-over")])
        ctx.drawImage(layer, 0, top, out.width, out.height - top);
      return new Promise((resolve) => out.toBlob(resolve, "image/png"));
    },
    destroy() {
      host.removeEventListener("keydown", stepSample, true);
      observer.disconnect();
      cancelAnimationFrame(pending);
      chart.destroy();
    },
  };
}
