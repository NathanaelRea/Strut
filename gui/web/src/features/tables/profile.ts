import type { Geometry } from "../../contract.js";
import * as ui from "../../ui/index.js";

// A frozen table snapshot. Repeated coordinates define a range, never a
// fictitious connecting path through different nodes at the same station.
export function displacementProfile(
  geometry: Geometry,
  rows: ArrayLike<number>,
  values: ArrayLike<number>,
  caption: string,
  unit: string,
  digits: number,
  vertical: number,
  initialAxis: number,
) {
  const axes = ["X", "Y", "Z"].slice(0, geometry.ndm);
  const indices = Array.from(rows);
  const options = axes.map((label, i) => ({ label, value: String(i) }));
  let axis = initialAxis,
    component = vertical;
  const chart = ui.createChart({ label: "Displacement profile", digits, xUnit: unit, yUnit: unit });
  chart.el.style.height = "min(48vh, 420px)";
  const note = ui.h("p");
  const png = ui.createButton({
    label: "Export PNG",
    onClick: () => void chart.exportPNG("displacement-profile.png"),
  });
  function update() {
    const bins = new Map<number, [number, number]>();
    let count = 0;
    for (const i of indices) {
      const x = geometry.coords[3 * i + axis],
        y = values[3 * i + component];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const [lo, hi] = bins.get(x) ?? [y, y];
      bins.set(x, [Math.min(lo, y), Math.max(hi, y)]);
      count++;
    }
    const x = Array.from(bins.keys()).sort((a, b) => a - b);
    note.textContent =
      caption +
      " · " +
      count +
      " of " +
      indices.length +
      " nodes · " +
      x.length +
      " distinct " +
      axes[axis] +
      " coordinates" +
      (x.length < 2 ? ". Choose another axis or widen the node filter." : "");
    chart.el.hidden = x.length < 2;
    png.update({ disabled: chart.el.hidden });
    chart.update({
      xLabel: axes[axis] + " coordinate",
      yLabel: "U" + axes[component],
      series: ["Minimum", "Maximum"].map((name, k) => ({
        id: name,
        name,
        x,
        y: x.map((v) => bins.get(v)![k]),
      })),
    });
    chart.resetView();
  }
  const coordinate = ui.createSegmented({
    label: "Coordinate axis",
    options,
    value: String(axis),
    onChange: (v) => {
      axis = Number(v);
      update();
    },
  });
  const displacement = ui.createSegmented({
    label: "Displacement component",
    options: options.map((o) => ({ ...o, label: "U" + o.label })),
    value: String(component),
    onChange: (v) => {
      component = Number(v);
      update();
    },
  });
  const toolbar = ui.createToolbar({
    label: "Profile axes",
    items: [coordinate, displacement, { type: "spacer" }, png],
  });
  const dialog = ui.createDialog({
    title: "Displacement profile",
    width: 840,
    body: ui.h("div", {}, toolbar.el, note, chart.el),
    onClose: () => {
      chart.destroy();
      toolbar.destroy();
      dialog.destroy();
    },
  });
  dialog.open();
  update();
}
