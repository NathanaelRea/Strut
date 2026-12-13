import type { Property } from "../../contract.js";
import { backbone } from "../../state/material-curve.js";
import * as ui from "../../ui/index.js";

export type DefinitionGroup = "materials" | "sections" | "transforms";
type Units = NonNullable<Parameters<typeof ui.formatUnit>[1]>;
type Field = [label: string, keys: string[], quantity?: string];

const materialFields: Field[] = [
  ["Elastic modulus", ["E", "E0", "Ec", "Epos"], "stress"],
  ["Compression modulus", ["Eneg"], "stress"],
  ["Yield stress", ["fy", "Fy"], "stress"],
  ["Hardening ratio", ["b"]],
  ["Peak compressive stress", ["fc", "fpc"], "stress"],
  ["Strain at peak compression", ["epsc", "epsc0"]],
  ["Crushing stress", ["fcu", "fpcu"], "stress"],
  ["Crushing strain", ["epscu", "epsU"]],
  ["Tensile strength", ["ft"], "stress"],
  ["Poisson’s ratio", ["nu", "v"]],
  ["Positive yield stress", ["s1p"], "stress"],
  ["Negative yield stress", ["s1n"], "stress"],
];
const sectionFields: Field[] = [
  ["Fibres", ["fiberCount"]],
  ["Base section", ["baseSection"]],
  ["Material", ["material", "matTag"]],
  ["Thickness", ["thickness", "h"], "length"],
  ["Area", ["A", "area"], "area"],
  ["Second moment about y", ["Iy"], "inertia"],
  ["Second moment about z", ["Iz", "I"], "inertia"],
  ["Torsion constant", ["J"], "inertia"],
  ["Torsional rigidity", ["GJ"], "rigidity"],
  ["Elastic modulus", ["E"], "stress"],
];
function plotElement(name: string, attributes: Record<string, string | number>, text?: string) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, String(value));
  if (text) el.textContent = text;
  return el;
}

function materialPlot(prop: Property, stressUnit: string) {
  const curve = backbone(prop);
  const points = curve?.points.filter(
    ([strain, stress]) => Number.isFinite(strain) && Number.isFinite(stress),
  );
  if (!points || points.length < 2) return null;
  const cyclic = !!prop.cyclicTest?.length;
  const caption = cyclic ? curve.note : `Schematic · ${curve.note}`;
  const stressLabel = `Stress (${stressUnit})`;
  const plot = plotElement("svg", {
    viewBox: "0 0 260 132",
    role: "img",
    "aria-label": `Stress–strain for material ${prop.tag}. ${caption}. ${stressLabel}. Strain is dimensionless.`,
  });

  let xmin = 0,
    xmax = 0,
    ymin = 0,
    ymax = 0;
  for (const [strain, stress] of points) {
    xmin = Math.min(xmin, strain);
    xmax = Math.max(xmax, strain);
    ymin = Math.min(ymin, stress);
    ymax = Math.max(ymax, stress);
  }
  const left = 46,
    right = 237,
    top = 22,
    bottom = 92;
  const x = (v: number) =>
    xmin === xmax ? (left + right) / 2 : left + ((right - left) * (v - xmin)) / (xmax - xmin);
  const y = (v: number) =>
    ymin === ymax ? (top + bottom) / 2 : bottom - ((bottom - top) * (v - ymin)) / (ymax - ymin);
  plot.append(
    plotElement("line", { x1: left, y1: y(0), x2: right, y2: y(0) }),
    plotElement("line", { x1: x(0), y1: top, x2: x(0), y2: bottom }),
    plotElement("text", { x: left, y: 12 }, stressLabel),
    plotElement("text", { x: (left + right) / 2, y: 127, "text-anchor": "middle" }, "Strain ε (unitless)"),
  );
  const tick = (v: number) => ui.formatNumber(v, { digits: 3, trim: true });
  for (const v of new Set([xmin, xmax]))
    plot.append(plotElement("text", { x: x(v), y: bottom + 15, "text-anchor": "middle" }, tick(v)));
  for (const v of new Set([ymin, ymax]))
    plot.append(plotElement("text", { x: left - 5, y: y(v) + 3, "text-anchor": "end" }, tick(v)));
  plot.append(
    plotElement("polyline", {
      class: cyclic ? "is-cyclic" : "is-schematic",
      points: points.map(([strain, stress]) => `${x(strain).toFixed(2)},${y(stress).toFixed(2)}`).join(" "),
    }),
  );
  return ui.h("figure", { class: "browser-material-plot" }, plot, ui.h("figcaption", null, caption));
}

export function definitionSummary(group: DefinitionGroup, prop: Property, units: Units, digits: number) {
  const length = ui.formatUnit("length", units);
  const stress = ui.formatUnit("stress", units);
  const quantityUnits = {
    length,
    stress,
    area: length + "²",
    inertia: length + "⁴",
    rigidity: ui.formatUnit("force", units) + "·" + length + "²",
  };
  const number = (value: number, unit?: string) => ui.formatNumber(value, { digits, trim: true, unit });
  const fields = group === "materials" ? materialFields : group === "sections" ? sectionFields : [];
  const rows: [string, string][] = [];
  if (group === "materials" && prop.kind) {
    rows.push([
      "Formulation",
      prop.kind === "nd" ? "Multidimensional" : prop.kind === "uniaxial" ? "Uniaxial" : prop.kind,
    ]);
  }
  if (group === "materials" && /^Hysteretic(Material)?$/.test(prop.type)) {
    for (const [label, points] of [
      ["Positive peak", prop.backbonePositive],
      ["Negative peak", prop.backboneNegative],
    ] as const) {
      if (!Array.isArray(points)) continue;
      const valid = points.filter((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite));
      if (!valid.length) continue;
      const [strain, value] = valid.reduce((a, b) => (Math.abs(b[1]) > Math.abs(a[1]) ? b : a));
      rows.push([label, number(value, stress) + " at ε " + number(strain)]);
    }
    if (typeof prop.pinchX === "number" && typeof prop.pinchY === "number")
      rows.push(["Pinching (X, Y)", number(prop.pinchX) + ", " + number(prop.pinchY)]);
  }
  for (const [label, aliases, quantity] of fields) {
    const value = aliases
      .map((key) => prop[key])
      .find((v) => (typeof v === "number" && Number.isFinite(v)) || typeof v === "string");
    if (typeof value === "number")
      rows.push([label, label === "Fibres" ? ui.formatInt(value) : number(value, quantityUnits[quantity])]);
    else if (typeof value === "string") rows.push([label, value]);
  }
  if (group === "sections" && Array.isArray(prop.layers))
    rows.push(["Layers", ui.formatInt(prop.layers.length)]);
  if (group === "transforms") {
    if (prop.type.startsWith("Linear")) rows.push(["Geometry", "Linear geometry"]);
    else if (prop.type.startsWith("PDelta")) rows.push(["Geometry", "Includes P–Δ effects"]);
    else if (prop.type.startsWith("Corot")) rows.push(["Geometry", "Follows member rotation"]);
    const vectors = [
      ["Local x–z plane vector", prop.vecInLocXZPlane ?? prop.vecxz, undefined],
      ["End I offset", prop.iOffset, length],
      ["End J offset", prop.jOffset, length],
    ] as const;
    for (const [label, vector, unit] of vectors) {
      if (Array.isArray(vector) && vector.length >= 2 && vector.length <= 3 && vector.every(Number.isFinite))
        rows.push([label, vector.map((v) => number(v)).join(", ") + (unit ? ` ${unit}` : "")]);
    }
  }

  return ui.h(
    "div",
    { class: "browser-definition-summary" },
    ui.h("h3", null, prop.type),
    group === "materials" ? materialPlot(prop, stress) : null,
    rows.length
      ? ui.h(
          "dl",
          null,
          ...rows.flatMap(([label, value]) => [ui.h("dt", null, label), ui.h("dd", null, value)]),
        )
      : null,
  );
}
