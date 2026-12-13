// Fields for a general cut plane (normal and point), its label, and the wall-resultant notes.
import * as ui from "../../ui/index.js";
import { flipPlane, planeAxis, validPlane, type CutPlane } from "../../state/resultants.js";
import { axes, button, h } from "./common.js";

/** Shown wherever wall N, V, M appear. They rest on assumptions the engineer must accept. */
export const WALL_NOTE =
  "Wall N, V, M project the cut resultant onto axes taken from the cut points: N along the cut " +
  "normal, V along their principal direction, M about normal × V-axis, with moments moved to the " +
  "centroid of the cut points. Signs follow recorded element end forces. Split intersecting " +
  "or curved walls into straight segments to read local components.";
export const MEAN_NOTE =
  "Estimated from element-average stresses and couples. Stress gradients within an element are unresolved. Check against a mesh-edge cut.";
export const PLANE_NOTE =
  "Beam and truss cuts use resisting forces on the original chord. Distributed inertia, damping and joint offsets are excluded.";

const parse = (text: string) => {
  const parts = text.trim().split(/[,\s]+/),
    values = parts.map(Number);
  return parts.length === 3 && values.every(Number.isFinite) ? values : null;
};
const fmt = (v: number) => String(+v.toPrecision(6));

/** "n (0.71, 0.71, 0) through (1, 2, 0)", or "X-normal plane through …" when axis-aligned. */
export function planeLabel(plane: CutPlane, format: (v: number) => string = fmt) {
  const p = validPlane(plane);
  if (!p) return "Invalid plane";
  const axis = planeAxis(p);
  const through = "through (" + p.point.map(format).join(", ") + ")";
  return (
    (axis >= 0 ? "+" + axes[axis] + " normal " : "n (" + p.normal.map(format).join(", ") + ") ") + through
  );
}

/**
 * Normal and point entry with a flip action. `draw` (optional) starts drawing the plane as a
 * line in the viewport, for which the form closes.
 */
export function planeFields(initial: CutPlane, onChange: () => void, draw?: () => void) {
  const normal = ui.createTextField({ value: initial.normal.map(fmt).join(", ") }),
    point = ui.createTextField({ value: initial.point.map(fmt).join(", ") });
  normal.el.setAttribute("aria-label", "Plane normal");
  point.el.setAttribute("aria-label", "Point on plane");
  normal.input.addEventListener("input", onChange);
  point.input.addEventListener("input", onChange);
  const mean = h("input", { type: "checkbox", checked: initial.continuum === "mean" });
  mean.addEventListener("change", onChange);
  const value = (): CutPlane | null => {
    const n = parse(normal.value()),
      p = parse(point.value());
    const plane = n && p ? validPlane({ normal: n, point: p }) : null;
    if (plane && mean.checked) plane.continuum = "mean";
    return plane;
  };
  const flip = button("Flip side", () => {
    const v = value();
    if (!v) return;
    normal.update({ value: flipPlane(v).normal.map(fmt).join(", ") });
    onChange();
  });
  const row = (label, field) => h("p", {}, h("label", {}, label, " ", field));
  const el = h(
    "div",
    { class: "storeys-plane" },
    row("Normal", normal.el),
    row("Point", point.el),
    h("p", {}, flip, draw ? button("Draw line in viewport", draw, { icon: "ruler" }) : null),
    h("p", { class: "storeys-disclaimer" }, PLANE_NOTE),
    h("label", {}, mean, " Estimate shell and solid interior cuts"),
    h("p", { class: "storeys-disclaimer" }, MEAN_NOTE),
  );
  return { el, value };
}
