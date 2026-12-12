// Strut icon set: 16 px grid, 1 px strokes on half-pixel coordinates so they are crisp
// at 1x and 2x, round caps, currentColor. Filled glyphs are reserved for transport
// controls and status marks. Drawn for this project; add new ones on the same grid.

const F = 'fill="currentColor" stroke="none"';
const dot = (x, y, r = 0.9) => `<circle cx="${x}" cy="${y}" r="${r}" ${F}/>`;

export const ICONS = {
  // Transport
  play: `<path d="M5 3.2v9.6L12.6 8z" ${F}/>`,
  pause: `<rect x="4" y="3" width="2.8" height="10" rx=".6" ${F}/><rect x="9.2" y="3" width="2.8" height="10" rx=".6" ${F}/>`,
  stop: `<rect x="4" y="4" width="8" height="8" rx="1" ${F}/>`,
  "step-forward": `<path d="M4 3.5v9L10 8z" ${F}/><rect x="10.6" y="3.5" width="1.6" height="9" rx=".5" ${F}/>`,
  "step-back": `<path d="M12 3.5v9L6 8z" ${F}/><rect x="3.8" y="3.5" width="1.6" height="9" rx=".5" ${F}/>`,
  "skip-start": `<rect x="2.6" y="3.5" width="1.6" height="9" rx=".5" ${F}/><path d="M9 3.5v9L4.6 8zM14 3.5v9L9.6 8z" ${F}/>`,
  "skip-end": `<rect x="11.8" y="3.5" width="1.6" height="9" rx=".5" ${F}/><path d="M7 3.5v9L11.4 8zM2 3.5v9L6.4 8z" ${F}/>`,
  loop: `<path d="M2.5 8.5v-2a2 2 0 0 1 2-2h8.5M10.5 2l2.5 2.5-2.5 2.5M13.5 7.5v2a2 2 0 0 1-2 2H3M5.5 14 3 11.5 5.5 9"/>`,
  live: `${dot(8, 8, 2.5)}<path d="M4.6 4.6a4.8 4.8 0 0 0 0 6.8M11.4 4.6a4.8 4.8 0 0 1 0 6.8"/>`,
  // Generic
  x: `<path d="M4 4l8 8M12 4l-8 8"/>`,
  plus: `<path d="M8 3v10M3 8h10"/>`,
  minus: `<path d="M3 8h10"/>`,
  check: `<path d="M3 8.5l3.2 3L13 4.5"/>`,
  "chevron-right": `<path d="M6 3.5 10.5 8 6 12.5"/>`,
  "chevron-left": `<path d="M10 3.5 5.5 8l4.5 4.5"/>`,
  "chevron-down": `<path d="M3.5 6 8 10.5 12.5 6"/>`,
  "chevron-up": `<path d="M3.5 10 8 5.5l4.5 4.5"/>`,
  "caret-right": `<path d="M6 4.5v7L10 8z" ${F}/>`,
  "caret-down": `<path d="M4.5 6h7L8 10z" ${F}/>`,
  "arrow-up": `<path d="M8 13V3.5M4.5 7 8 3.5 11.5 7"/>`,
  "arrow-down": `<path d="M8 3v9.5M4.5 9 8 12.5 11.5 9"/>`,
  more: `${dot(3.5, 8, 1.1)}${dot(8, 8, 1.1)}${dot(12.5, 8, 1.1)}`,
  menu: `<path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/>`,
  grip: `${dot(6, 4)}${dot(10, 4)}${dot(6, 8)}${dot(10, 8)}${dot(6, 12)}${dot(10, 12)}`,
  search: `<circle cx="7" cy="7" r="4.5"/><path d="M10.3 10.3 13.5 13.5"/>`,
  filter: `<path d="M2.5 3.5h11l-4.3 5v4.2l-2.4 1V8.5z"/>`,
  copy: `<rect x="5.5" y="5.5" width="8" height="8" rx="1"/><path d="M3.5 10.5h-.5a.5.5 0 0 1-.5-.5V3a.5.5 0 0 1 .5-.5h7a.5.5 0 0 1 .5.5v.5"/>`,
  external: `<path d="M9.5 2.5h4v4M13.5 2.5 8 8M11.5 9.5v3.5a.5.5 0 0 1-.5.5H3a.5.5 0 0 1-.5-.5V5a.5.5 0 0 1 .5-.5h3.5"/>`,
  pin: `<path d="M6 2.5h4M7 2.5v4L4.5 9h7L9 6.5v-4M8 9v4.5"/>`,
  lock: `<rect x="3.5" y="7.5" width="9" height="6" rx="1"/><path d="M5.5 7.5V5.5a2.5 2.5 0 0 1 5 0v2"/>`,
  unlock: `<rect x="3.5" y="7.5" width="9" height="6" rx="1"/><path d="M5.5 7.5V5.5a2.5 2.5 0 0 1 4.8-1"/>`,
  // Files and runs
  folder: `<path d="M1.5 3.5a1 1 0 0 1 1-1h3.3l1.5 1.5h6.2a1 1 0 0 1 1 1v7.5a1 1 0 0 1-1 1h-11a1 1 0 0 1-1-1z"/>`,
  "folder-open": `<path d="M1.5 12.5v-9a1 1 0 0 1 1-1h3.3l1.5 1.5h5.2a1 1 0 0 1 1 1v1.5M1.5 12.5l2-5.5h11l-2 5.5z"/>`,
  file: `<path d="M3.5 2.5a1 1 0 0 1 1-1h5l3 3v9a1 1 0 0 1-1 1h-7a1 1 0 0 1-1-1zM9.5 1.5v3h3"/>`,
  "file-code": `<path d="M3.5 2.5a1 1 0 0 1 1-1h5l3 3v9a1 1 0 0 1-1 1h-7a1 1 0 0 1-1-1zM9.5 1.5v3h3M6.5 7.5 5 9.25 6.5 11M9.5 7.5 11 9.25 9.5 11"/>`,
  save: `<path d="M2.5 3.5a1 1 0 0 1 1-1h7.5l2.5 2.5v7.5a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1zM5.5 2.5v3h5v-3M5 13.5v-4h6v4"/>`,
  download: `<path d="M8 2.5v7.5M5 7l3 3 3-3M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2"/>`,
  upload: `<path d="M8 10V2.5M5 5.5l3-3 3 3M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2"/>`,
  history: `<path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v2.5H5"/><path d="M8 5v3.2l2.2 1.6"/>`,
  rerun: `<path d="M13 8a5 5 0 1 1-1.6-3.7M11.8 1.8v2.8H9"/><path d="M6.8 6v4L10 8z" ${F}/>`,
  clock: `<circle cx="8" cy="8" r="5.5"/><path d="M8 5v3.2l2.2 1.6"/>`,
  terminal: `<rect x="1.5" y="2.5" width="13" height="11" rx="1"/><path d="M4.5 6 6.5 8l-2 2M8 10.5h3.5"/>`,
  code: `<path d="M5.5 4.5 2 8l3.5 3.5M10.5 4.5 14 8l-3.5 3.5"/>`,
  command: `<path d="M3.5 4.5 7 8l-3.5 3.5M8.5 12h4.5"/>`,
  keyboard: `<rect x="1.5" y="4" width="13" height="8.5" rx="1"/><path d="M4 6.8h.01M6.7 6.8h.01M9.3 6.8h.01M12 6.8h.01M5 9.8h6" stroke-width="1.3"/>`,
  bug: `<rect x="5" y="5" width="6" height="8.5" rx="3"/><path d="M6 5V4a2 2 0 0 1 4 0v1M5 8.5H2.5M13.5 8.5H11M5 11.5l-2 1.5M11 11.5l2 1.5M5 6.2 3 5M11 6.2 13 5M8 7.5v6"/>`,
  help: `<circle cx="8" cy="8" r="5.5"/><path d="M6.3 6.4a1.8 1.8 0 1 1 2.4 1.7c-.5.2-.7.6-.7 1.1v.3"/>${dot(8, 11.3, 0.75)}`,
  settings: `<path d="M2.5 4.5h2M7.5 4.5h6M2.5 11.5h7M12.5 11.5h1"/><circle cx="6" cy="4.5" r="1.5"/><circle cx="11" cy="11.5" r="1.5"/>`,
  sun: `<circle cx="8" cy="8" r="2.8"/><path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1 1M11.6 11.6l1 1M3.4 12.6l1-1M11.6 4.4l1-1"/>`,
  moon: `<path d="M13 9.6A5.5 5.5 0 1 1 6.4 3a4.4 4.4 0 0 0 6.6 6.6z"/>`,
  contrast: `<circle cx="8" cy="8" r="5.5"/><path d="M8 2.5a5.5 5.5 0 0 1 0 11z" ${F}/>`,
  // Status
  info: `<circle cx="8" cy="8" r="5.5"/><path d="M8 7.3v4"/>${dot(8, 5.1, 0.8)}`,
  warning: `<path d="M7.1 2.6a1 1 0 0 1 1.8 0l5.4 9.6a1 1 0 0 1-.9 1.5H2.6a1 1 0 0 1-.9-1.5z"/><path d="M8 6.2v3.3"/>${dot(8, 11.5, 0.8)}`,
  error: `<circle cx="8" cy="8" r="5.5"/><path d="M6 6l4 4M10 6l-4 4"/>`,
  success: `<circle cx="8" cy="8" r="5.5"/><path d="M5.6 8.2 7.3 9.9l3.2-3.6"/>`,
  cancelled: `<circle cx="8" cy="8" r="5.5"/><rect x="6" y="6" width="4" height="4" rx=".5" ${F}/>`,
  running: `<circle cx="8" cy="8" r="5.5" stroke-dasharray="2 2.32"/><path d="M6.8 5.8v4.4L10.3 8z" ${F}/>`,
  pending: `<circle cx="8" cy="8" r="5.5" stroke-dasharray="1.5 2"/>`,
  unavailable: `<circle cx="8" cy="8" r="5.5"/><path d="M4.1 11.9l7.8-7.8"/>`,
  // Model and view
  node: `<circle cx="8" cy="8" r="4.5"/>${dot(8, 8, 1.8)}`,
  element: `<path d="M4.5 11.5l7-7"/>${dot(4, 12, 1.8)}${dot(12, 4, 1.8)}`,
  beam: `<path d="M1.5 6.5h13v3h-13z"/><path d="M4 9.5v4M12 9.5v4"/>`,
  shell: `<path d="M2.5 5.5 9 2.5l4.5 3.5-6.5 3z" /><path d="M2.5 5.5v5L7 14v-5M13.5 6v5L7 14"/>`,
  truss: `<path d="M1.5 12.5h13M1.5 12.5 5 4.5h6l3.5 8M5 4.5l3 8 3-8"/>`,
  section: `<path d="M3.5 2.5h9M3.5 13.5h9M8 2.5v11"/><path d="M3.5 2.5v2h9v-2M3.5 13.5v-2h9v2"/>`,
  material: `<path d="M2.5 1.5v12h12"/><path d="M2.5 13.5C4 8 5.5 6 7.5 5.2c1.8-.7 4-.7 6.5-.7"/>`,
  transform: `<path d="M2.5 13.5V6M2.5 13.5H10M2.5 13.5l3-3"/><path d="M8 2.5l5.5 3M8 2.5v6l5.5 3v-6" opacity=".9"/>`,
  constraint: `<circle cx="4" cy="8" r="2.2"/><circle cx="12" cy="8" r="2.2"/><path d="M6.2 8h3.6"/>`,
  support: `<path d="M8 3.5 4.5 9.5h7z"/><path d="M2.5 11.5h11M4.5 11.5l-1.5 2M8 11.5l-1.5 2M11.5 11.5l-1.5 2"/>`,
  mass: `<path d="M4.7 6.5h6.6l1.7 7H3z"/><circle cx="8" cy="4" r="1.5"/>`,
  load: `<path d="M8 1.5v8.5M5.5 7.5 8 10l2.5-2.5M2 12.5h12"/>`,
  ruler: `<path d="M2 10.5 10.5 2l3.5 3.5L5.5 14z"/><path d="M5 7.5l1.3 1.3M7 5.5l1.3 1.3M9 3.5l1.3 1.3"/>`,
  tag: `<path d="M2.5 3.5a1 1 0 0 1 1-1h4.3l6 6-5.3 5.3-6-6z"/>${dot(5.5, 5.5, 1)}`,
  eye: `<path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/>`,
  "eye-off": `<path d="M6 3.8A6.6 6.6 0 0 1 8 3.5c4 0 6.5 4.5 6.5 4.5a11 11 0 0 1-1.8 2.3M10.2 11.9A6 6 0 0 1 8 12.5C4 12.5 1.5 8 1.5 8a11 11 0 0 1 2.6-3M2.5 2.5l11 11M6.6 6.7a2 2 0 0 0 2.7 2.7"/>`,
  isolate: `<circle cx="8" cy="8" r="5.5"/><circle cx="8" cy="8" r="2" ${F}/>`,
  target: `<circle cx="8" cy="8" r="4.5"/><path d="M8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3"/>`,
  pointer: `<path d="M3.5 2.5l9 4.4-3.9 1.2-1.6 4.4z"/>`,
  "box-select": `<path d="M2.5 2.5h11v11h-11z" stroke-dasharray="2 1.66"/>`,
  move: `<path d="M8 1.5v13M1.5 8h13M6 3.5l2-2 2 2M6 12.5l2 2 2-2M3.5 6l-2 2 2 2M12.5 6l2 2-2 2"/>`,
  fit: `<path d="M2.5 5.5v-3h3M10.5 2.5h3v3M13.5 10.5v3h-3M5.5 13.5h-3v-3"/><rect x="5.5" y="5.5" width="5" height="5" rx=".5"/>`,
  "zoom-in": `<circle cx="7" cy="7" r="4.5"/><path d="M10.3 10.3 13.5 13.5M5 7h4M7 5v4"/>`,
  "zoom-out": `<circle cx="7" cy="7" r="4.5"/><path d="M10.3 10.3 13.5 13.5M5 7h4"/>`,
  cube: `<path d="M8 1.5l5.5 3v7L8 14.5l-5.5-3v-7zM2.5 4.5 8 7.5l5.5-3M8 7.5v7"/>`,
  "cube-solid": `<path d="M2.5 4.5 8 7.5v7l-5.5-3z" ${F} opacity=".35"/><path d="M8 1.5l5.5 3v7L8 14.5l-5.5-3v-7zM2.5 4.5 8 7.5l5.5-3M8 7.5v7"/>`,
  "view-front": `<rect x="3.5" y="3.5" width="9" height="9" rx=".5"/><path d="M3.5 12.5h9" stroke-width="2"/>`,
  "view-top": `<rect x="3.5" y="3.5" width="9" height="9" rx=".5"/><path d="M3.5 3.5h9" stroke-width="2"/>`,
  "view-side": `<rect x="3.5" y="3.5" width="9" height="9" rx=".5"/><path d="M12.5 3.5v9" stroke-width="2"/>`,
  axes: `<path d="M4.5 11.5v-9M4.5 11.5h9M4.5 11.5l-3 3"/><path d="M3 4 4.5 2.5 6 4M12 10l1.5 1.5L12 13"/>`,
  camera: `<path d="M2 5.5a1 1 0 0 1 1-1h1.8l1.2-2h4l1.2 2H13a1 1 0 0 1 1 1v7a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1z"/><circle cx="8" cy="8.8" r="2.4"/>`,
  labels: `<path d="M3 12.5 6.2 3.5h.6l3.2 9M4.1 9.5h4.8M11 7.5v5M11 9c.4-1 1.2-1.5 2.5-1.5"/>`,
  deform: `<path d="M2 14h5"/><path d="M4.5 14V2" stroke-dasharray="1.5 1.5" opacity=".7"/><path d="M4.5 14c0-5 1.5-9 7.5-12"/>${dot(12, 2.2, 1.2)}`,
  contour: `<rect x="5.5" y="1.5" width="5" height="13" rx=".5"/><path d="M5.5 4.75h5M5.5 8h5M5.5 11.25h5"/>`,
  modes: `<path d="M1.5 8c1.1-3.4 2.2-3.4 3.25 0s2.2 3.4 3.25 0 2.2-3.4 3.25 0 2.2 3.4 3.25 0"/>`,
  envelope: `<path d="M1.5 12.5c3-1 4-7 6.5-7s3.5 6 6.5 7"/><path d="M1.5 12.5h13" opacity=".5"/>`,
  // Panels and data
  "panel-left": `<rect x="1.5" y="2.5" width="13" height="11" rx="1"/><path d="M5.5 2.5v11"/>`,
  "panel-right": `<rect x="1.5" y="2.5" width="13" height="11" rx="1"/><path d="M10.5 2.5v11"/>`,
  "panel-bottom": `<rect x="1.5" y="2.5" width="13" height="11" rx="1"/><path d="M1.5 9.5h13"/>`,
  maximize: `<rect x="2.5" y="2.5" width="11" height="11" rx="1"/>`,
  restore: `<rect x="2.5" y="5.5" width="8" height="8" rx="1"/><path d="M5.5 5.5v-2a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1h-2"/>`,
  chart: `<path d="M2.5 2.5v11h11"/><path d="M4.5 10.5l3-4 2.5 2.5 3.5-5"/>`,
  table: `<rect x="1.5" y="2.5" width="13" height="11" rx="1"/><path d="M1.5 6.5h13M1.5 10h13M6 6.5v7"/>`,
  tree: `<path d="M3.5 2.5v9h3M3.5 5h3"/><rect x="7.5" y="3.5" width="6" height="3" rx=".5"/><rect x="7.5" y="10" width="6" height="3" rx=".5"/>`,
  list: `<path d="M5.5 4.5h8M5.5 8h8M5.5 11.5h8"/>${dot(2.8, 4.5, 0.8)}${dot(2.8, 8, 0.8)}${dot(2.8, 11.5, 0.8)}`,
  inspector: `<rect x="2.5" y="1.5" width="11" height="13" rx="1"/><path d="M5 5h2M9 5h2M5 8h2M9 8h2M5 11h2M9 11h2"/>`,
};

const cache = new Map();

/** icon("play") -> <svg class="ui-icon"> (16 px, currentColor). Unknown names render an empty box. */
export function icon(
  name: string,
  { size = 16, title, className }: { size?: number; title?: string; className?: string } = {},
) {
  let tpl = cache.get(name);
  if (!tpl) {
    tpl = document.createElement("template");
    tpl.innerHTML = `<svg class="ui-icon" viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${ICONS[name] ?? '<rect x="2.5" y="2.5" width="11" height="11" stroke-dasharray="2 2"/>'}</svg>`;
    cache.set(name, tpl);
  }
  const svg = tpl.content.firstChild.cloneNode(true);
  if (size !== 16) {
    svg.setAttribute("width", size);
    svg.setAttribute("height", size);
  }
  if (className) svg.classList.add(...className.split(" "));
  if (title) {
    svg.removeAttribute("aria-hidden");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", title);
  }
  svg.dataset.icon = name;
  return svg;
}

export const iconNames = () => Object.keys(ICONS);
