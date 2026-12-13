interface SwatchItem {
  id: string | number;
  label: string;
  color: string;
  visible?: boolean;
}

export interface SwatchLegendProps {
  items?: SwatchItem[];
  onVisibility?: (id: string | number, visible: boolean) => void;
}

import { clear, h } from "./dom.js";

export function createSwatchLegend(props: SwatchLegendProps = {}) {
  const el = h("div", { class: "ui-chart-legend", "aria-label": "Colour legend" });
  function render() {
    clear(
      el,
      (props.items ?? []).map((item) =>
        h(
          "button",
          {
            type: "button",
            class: "ui-chart-litem" + (item.visible === false ? " is-off" : ""),
            "aria-pressed": String(item.visible !== false),
            onClick: () => {
              const visible = item.visible === false;
              props.items = props.items.map((x) => (x.id === item.id ? { ...x, visible } : x));
              render();
              props.onVisibility?.(item.id, visible);
            },
          },
          h("span", { class: "ui-chart-swatch", style: { background: item.color } }),
          item.label,
        ),
      ),
    );
  }
  render();
  return {
    el,
    update(patch: SwatchLegendProps) {
      Object.assign(props, patch);
      render();
    },
    destroy() {
      el.remove();
    },
  };
}
