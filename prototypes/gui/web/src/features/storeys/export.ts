import { download, toCSV } from "../../ui/index.js";

export const frameKeys = [
  "frame",
  "call",
  "kind",
  "step",
  "t* (static)",
  "Load factor",
  "Time",
  "Pattern factors by tag",
];
export function frameValues(app, frame) {
  const cols = app.exportColumns(frame);
  return [
    cols.frame,
    cols.call,
    cols.kind,
    cols.step,
    cols.pseudoTime ?? "",
    cols.loadFactor ?? "",
    cols.time ?? "",
    cols.patternFactors ? JSON.stringify(cols.patternFactors) : "",
  ];
}
export function stem(app, label, envelope = false) {
  return app.exportStem(
    label + "-" + (envelope ? "envelope" : "F" + app.frameAddress(app.getPlayhead().frame)?.frame),
  );
}
export function writeCSV(app, filename, extra, rows) {
  download(
    filename + ".csv",
    app
      .exportHeader({
        "stored precision": "float32 fields · 7 significant digits for result values",
        ...extra,
      })
      .join("\r\n") +
      "\r\n" +
      toCSV(rows),
  );
}
export function writePNG(canvas, filename, header) {
  const out = document.createElement("canvas"),
    ctx = out.getContext("2d");
  out.width = Math.max(canvas.width, 600);
  const lines = [filename, ...header];
  out.height = canvas.height + lines.length * 23 + 16;
  ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--panel");
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(canvas, 0, 0);
  ctx.fillStyle = getComputedStyle(document.body).color;
  ctx.font = "16px system-ui";
  lines.forEach((line, i) => ctx.fillText(line, 8, canvas.height + 22 + i * 23, out.width - 16));
  out.toBlob((blob) => blob && download(filename + ".png", blob));
}
