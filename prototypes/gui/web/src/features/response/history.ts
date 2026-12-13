import { formatUnit } from "../../ui/index.js";
export const pointOf = (p) => Number(p?.xField?.split(".")[1]) || 0;
export const pairName = (p) =>
  p.yField === "springForce"
    ? "Force " + p.yLabel + " / deformation " + p.xLabel
    : p.yLabel + " / " + p.xLabel;
export function quantityUnit(field, label, units, rotational = false) {
  const { force, length } = units;
  if (/^spring/.test(field) && (rotational || Number(label) > 3)) {
    return field === "springForce" ? formatUnit("moment", units) : formatUnit("rotation", units);
  }
  if (/curvature/i.test(label)) return formatUnit("curvature", units);
  if (/strain/i.test(label)) return "";
  if (/stress/i.test(label)) return formatUnit("stress", units);
  if (/^M[xyz]$/.test(label)) return formatUnit("moment", units);
  if (/force|reaction/i.test(field)) return force;
  if (/deformation|displacement/i.test(field)) return length;
  return "";
}
export function exact(frames, frame) {
  let lo = 0,
    hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid] < frame) lo = mid + 1;
    else hi = mid;
  }
  return frames[lo] === frame ? lo : -1;
}
export function extremes(h) {
  const result = [];
  for (const key of ["x", "y"]) {
    let min = 0,
      max = 0;
    for (let i = 1; i < h.frames.length; i++) {
      if (h[key][i] < h[key][min]) min = i;
      if (h[key][i] > h[key][max]) max = i;
    }
    result.push({ key, index: min, type: "min" }, { key, index: max, type: "max" });
  }
  return result;
}
export async function globalHistory(app, tag, axis) {
  const [node, base] = await Promise.all([app.loadNodeHistory(tag), app.loadReactions()]);
  if (!node?.data || !base?.data)
    throw Error(node?.error || base?.error || "Displacement and summed reactions must both be captured.");
  const a = node.data,
    b = base.data,
    first = app.getState().run.firstFrame;
  // The two endpoints may snapshot different steps of the same live run.
  // Only pair the shared prefix, and still reject a mismatched time grid.
  const count = Math.min(a.times.length, b.times.length);
  for (let i = 0; i < count; i++)
    if (a.times[i] !== b.times[i]) throw Error("The two histories need matching recorded frames.");
  const prefix = (values) =>
    values.length === count ? values : (values.subarray?.(0, count) ?? values.slice(0, count));
  return {
    tag,
    xField: "nodeDisplacement",
    yField: "supportReaction",
    xLabel: "U" + axis,
    yLabel: "Base F" + axis,
    frames: Uint32Array.from({ length: count }, (_, i) => i + first),
    times: prefix(a.times),
    x: prefix(a["u" + axis]),
    y: prefix(b["f" + axis]),
  };
}
export async function axialPairs(app, tag, pairs) {
  const points = [...new Set(pairs.filter((p) => p.xField.startsWith("sectionDeformation.")).map(pointOf))];
  const extras = await Promise.all(
    points.map(async (k) => {
      const xField = "sectionDeformation." + k,
        yField = "sectionForce." + k;
      const [a, b] = await Promise.all([app.loadFieldLayout(xField), app.loadFieldLayout(yField)]);
      const xc = a?.data?.byId.get(tag)?.components ?? [],
        yc = b?.data?.byId.get(tag)?.components ?? [];
      const xComponent = xc.findIndex((c) => /^(axialStrain|strain|eps|epsilon)$/i.test(c)),
        yComponent = yc.findIndex((c) => c === "P" || c === "N");
      return xComponent < 0 || yComponent < 0
        ? null
        : {
            tag,
            xField,
            yField,
            xLabel: xc[xComponent],
            yLabel: yc[yComponent],
            xComponent,
            yComponent,
            derived: true,
          };
    }),
  );
  return extras.filter(Boolean);
}
const historyVersions = new WeakMap();
export async function chosenHistory(app, tag, index, p) {
  const state = app.getState(),
    fields = state.fields.manifest.data?.fields ?? [];
  const counts = [p.xField, p.yField].map((id) => fields.find((f) => f.id === id)?.count ?? 0).join("|");
  if (!p.derived) {
    const old = app.responseHistory(tag, index)?.data;
    const r = await app.loadPairHistory(
      tag,
      index,
      old && historyVersions.has(old) && historyVersions.get(old) !== counts,
    );
    if (!r?.data) throw Error(r?.error || "Response history unavailable with this engine.");
    historyVersions.set(r.data, counts);
    return r.data;
  }
  const [a, b] = await Promise.all(
    [p.xField, p.yField].map((f) =>
      app
        .loadFieldHistory(
          f,
          tag,
          (state.fields.histories.get(JSON.stringify([f, tag]))?.data?.frames.length ?? Infinity) <
            (fields.find((item) => item.id === f)?.count ?? 0),
        )
        .then((r) => r?.data),
    ),
  );
  if (!a || !b) throw Error("Section force and strain histories are required.");
  const frames = [],
    times = [],
    x = [],
    y = [];
  a.frames.forEach((f, i) => {
    const j = exact(b.frames, f);
    if (j >= 0) {
      frames.push(f);
      times.push(a.times[i]);
      x.push(a.values[i * a.width + p.xComponent]);
      y.push(b.values[j * b.width + p.yComponent]);
    }
  });
  return { ...p, frames, times, x, y };
}
