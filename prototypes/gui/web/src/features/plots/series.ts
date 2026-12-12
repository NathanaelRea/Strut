// Plot series specs: ids, names, quantity groups and the add actions shared by the panel and
// the commands. Specs go into the shared state with app.addSeries; extra fields (quantity) ride
// along on the spec object.
import type { RawSamples } from "./axis.js";
import * as ui from "../../ui/index.js";
import { displayGeometry, outputKey } from "../../state/app.js";

/** Colour slots before dash patterns repeat them; one per --plot-N token. */
export const PALETTE_SIZE = 8;
const DASHES: number[][] = [[], [6, 3], [2, 2], [8, 3, 2, 3]];
/** Line style for a series slot: palette colour index plus a dash once the palette wraps. */
export const slotStyle = (slot: number) => ({
  color: slot % PALETTE_SIZE,
  dash: DASHES[Math.floor(slot / PALETTE_SIZE) % DASHES.length],
  cycle: Math.floor(slot / PALETTE_SIZE) % DASHES.length,
});
const OUTPUT_ROWS = 4000;

export const nodeSpec = (tag, component) => ({ id: `n:${tag}:${component}`, kind: "node", tag, component });
export const reactionSpec = (component) => ({ id: `r:${component}`, kind: "reaction", component });
export const outputSpec = ({ name, timeColumn = 0, column, quantity = "other" }) => ({
  id: `o:${name}:${timeColumn}:${column}`,
  kind: "output",
  name,
  timeColumn,
  column,
  maxRows: OUTPUT_ROWS,
  quantity,
});

export function seriesName(spec) {
  if (spec.kind === "captured") return spec.name;
  if (spec.kind === "node") return `N${spec.tag} ${spec.component}`;
  if (spec.kind === "reaction") return `Base F${spec.component.slice(1)}`;
  return `${spec.name.replace(/\.(out|txt|dat)$/i, "")} c${spec.column}`;
}
export const groupOf = (spec) =>
  spec.kind === "node" ? "disp" : spec.kind === "reaction" ? "force" : (spec.quantity ?? "other");
export const GROUPS = [
  { id: "disp", title: "Disp.", unit: (u) => ui.formatUnit("length", u) },
  { id: "force", title: "Force", unit: (u) => ui.formatUnit("force", u) },
  { id: "moment", title: "Moment", unit: (u) => ui.formatUnit("moment", u) },
  { id: "rotation", title: "Rotation", unit: (u) => ui.formatUnit("rotation", u) },
  { id: "stress", title: "Stress", unit: (u) => ui.formatUnit("stress", u) },
  { id: "curvature", title: "Curvature", unit: (u) => ui.formatUnit("curvature", u) },
  { id: "lineForce", title: "Resultant", unit: (u) => ui.formatUnit("forcePerLength", u) },
  { id: "velocity", title: "Velocity", unit: (u) => ui.formatUnit("velocity", u) },
  { id: "acceleration", title: "Acceleration", unit: (u) => ui.formatUnit("acceleration", u) },
  { id: "other", title: "Value", unit: () => "" },
];

/** Horizontal displacement components for a geometry (vertical axis left out). */
export function horizontalComponents(g) {
  if (!g || g.ndm === 1) return ["ux"];
  if (g.ndm === 2) return ["ux"];
  return ["ux", "uy"];
}
export const reactionComponents = (g) => (g?.ndm === 3 ? ["fx", "fy", "fz"] : ["fx", "fy"]);

/** Add the specs not plotted yet. Returns the number added. */
export function addSpecs(app, specs) {
  const s = app.getState();
  const have = new Set(s.plots.series.map((x) => x.id));
  const fresh = specs.filter((x) => !have.has(x.id));
  for (const spec of fresh) void app.addSeries(spec);
  if (!fresh.length && specs.length)
    ui.showToast({ tone: "info", title: "Already plotted", message: specs.map(seriesName).join(", ") });
  return fresh.length;
}

/** Plot the selected nodes' displacement components (default: horizontal ones). */
export function plotSelection(app, components?) {
  const s = app.getState();
  const g = displayGeometry(s);
  const tags = [...s.selection.nodes];
  if (!tags.length) {
    ui.showToast({
      tone: "info",
      title: "No nodes selected",
      message: "Select nodes in the viewport, the model tree or the node table.",
    });
    return 0;
  }
  const comps = components ?? horizontalComponents(g);
  const specs = [];
  const primary = s.selection.primary?.kind === "node" ? s.selection.primary.tag : null;
  const ordered = primary != null ? [primary, ...tags.filter((t) => t !== primary)] : tags;
  for (const tag of ordered) for (const c of comps) specs.push(nodeSpec(tag, c));
  return addSpecs(app, specs);
}

export function plotReactions(app, components?) {
  const g = displayGeometry(app.getState());
  const comps = components ?? (g?.ndm === 3 ? ["fx", "fy"] : ["fx"]);
  return addSpecs(app, comps.map(reactionSpec));
}

/**
 * Raw samples of a ready series in the current domain: { times, y, frames }. Node and reaction
 * histories cover frames firstFrame.. in order. Recorder series retain their own times. Only the state's alignment can associate rows with frames.
 */
export function rawSamples(spec, data, s, alignment): RawSamples {
  const { firstFrame } = s.run;
  if (spec.kind !== "output") {
    const n = Math.min(data.y.length, data.x.length);
    const frames = new Int32Array(n);
    for (let i = 0; i < n; i++) frames[i] = firstFrame + i;
    return withFrameX({ times: data.x, y: data.y, frames }, firstFrame);
  }
  if (spec.timeColumn === null) {
    const read = s.outputs.reads.get(
      outputKey(spec.name, { cols: [spec.column], maxRows: spec.maxRows }),
    )?.data;
    const stride = read?.stride ?? data.stride ?? alignment?.stride ?? 1;
    const rowIndices = Float64Array.from(data.y, (_, i) => 1 + i * stride);
    const frames = data.xKind === "frame" ? Int32Array.from(data.x, (f) => firstFrame + f - 1) : null;
    const times = frames ? Float64Array.from(frames, (f) => s.run.times[f]) : rowIndices;
    return withFrameX(
      {
        times,
        frames,
        y: data.y,
        rowIndices,
        stride,
        reason: data.reason ?? "Recorder rows align one to one with analysis frames",
      },
      firstFrame,
    );
  }
  const read = s.outputs.reads.get(
    outputKey(spec.name, { cols: [spec.timeColumn ?? 0, spec.column], maxRows: spec.maxRows }),
  )?.data;
  const n = data.y.length;
  const stride = read?.stride ?? 1;
  const indices = alignment?.frames;
  const matched = indices?.length === n && alignment.times.every((t, i) => t === data.x[i]);
  const frames = matched ? Int32Array.from(indices, (frame) => firstFrame + frame - 1) : null;
  return withFrameX(
    { times: data.x, y: data.y, frames, stride, reason: alignment?.reason ?? "Checking recorder alignment" },
    firstFrame,
  );
}

/** Frames are shown 1-based within the current domain, as the transport and viewport show them. */
export const shownFrame = (frame, firstFrame) => frame - firstFrame + 1;
function withFrameX(raw: RawSamples, firstFrame: number) {
  if (raw.frames) raw.frameX = Float64Array.from(raw.frames, (f) => shownFrame(f, firstFrame));
  return raw;
}
