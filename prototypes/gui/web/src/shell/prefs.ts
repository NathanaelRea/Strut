import type { App } from "../panels.js";
import * as ui from "../ui/index.js";

// Preferences dialog: theme, unit labels and significant digits. Values live in app state.
const UNIT_PRESETS = [
  { value: "none", label: "None", units: { length: "", force: "", time: "", mass: "" } },
  { value: "N-m-s", label: "N, m, s", units: { length: "m", force: "N", time: "s", mass: "kg" } },
  { value: "kN-m-s", label: "kN, m, s", units: { length: "m", force: "kN", time: "s", mass: "t" } },
  {
    value: "kip-in-s",
    label: "kip, in, s",
    units: { length: "in", force: "kip", time: "s", mass: "kip·s²/in" },
  },
  {
    value: "kip-ft-s",
    label: "kip, ft, s",
    units: { length: "ft", force: "kip", time: "s", mass: "kip·s²/ft" },
  },
];
const FIELDS = [
  ["length", "Length"],
  ["force", "Force"],
  ["time", "Time"],
  ["mass", "Mass"],
];

const presetOf = (units) =>
  UNIT_PRESETS.find((p) => FIELDS.every(([k]) => (units[k] ?? "") === p.units[k]))?.value ?? "custom";

/** buildPreferences(app, { themeOverride }) -> { open(section?), destroy } */
export function buildPreferences(app: App, { themeOverride }) {
  const theme = ui.createSegmented({
    label: "Theme",
    value: "auto",
    options: [
      { value: "auto", label: "System", icon: "contrast" },
      { value: "light", label: "Light", icon: "sun" },
      { value: "dark", label: "Dark", icon: "moon" },
    ],
    onChange: (v) => app.setLayout({ theme: v }),
  });
  const themeNote = ui.h("p", { class: "shell-pref-note" });

  const preset = ui.createSelect({
    label: "Unit preset",
    width: 160,
    options: [
      ...UNIT_PRESETS.map((p) => ({
        value: p.value,
        label: p.label,
        detail: p.value === "none" ? "no labels" : undefined,
      })),
      { type: "separator" },
      { value: "custom", label: "Custom", disabled: true },
    ],
    onChange: (v) => {
      const p = UNIT_PRESETS.find((x) => x.value === v);
      if (p) {
        app.setView({ units: p.units });
        sync();
      }
    },
  });
  const unitFields = FIELDS.map(([key, label]) => {
    const f = ui.createTextField({
      placeholder: "none",
      width: 120,
      label: `${label} unit`,
      onInput: (v) => {
        app.setView({ units: { [key]: v.trim() } });
        preset.update({ value: presetOf(app.getState().view.units) });
      },
    });
    return { key, label, f };
  });

  const preview = ui.h("span", { class: "shell-pref-preview" });
  const digits = ui.createNumberField({
    min: 2,
    max: 10,
    step: 1,
    width: 72,
    digits: 2,
    label: "Significant digits",
    scrub: false,
    format: (v) => String(Math.round(v)),
    parse: (t) => Math.round(Number(t)),
    onChange: (v) => {
      if (Number.isFinite(v)) {
        app.setView({ digits: ui.clamp(Math.round(v), 2, 10) });
        sync();
      }
    },
  });

  const row = (label, control, note?: string | HTMLElement) =>
    ui.h(
      "div",
      { class: "shell-pref-row" },
      ui.h("label", { class: "shell-pref-label" }, label),
      ui.h("div", { class: "shell-pref-control" }, control, note),
    );
  const sections = {
    appearance: ui.h(
      "section",
      { class: "shell-pref-section" },
      ui.h("h3", null, "Appearance"),
      row("Theme", theme.el, themeNote),
    ),
    units: ui.h(
      "section",
      { class: "shell-pref-section" },
      ui.h("h3", null, "Unit labels"),
      ui.h(
        "p",
        { class: "shell-pref-help" },
        "Scripts are unitless. These labels are shown next to values and are never used to convert them. Leave a field blank to show no unit.",
      ),
      row("Preset", preset.el),
      ui.h(
        "div",
        { class: "shell-pref-units" },
        unitFields.map(({ label, f }) =>
          ui.h("label", { class: "shell-pref-unit" }, ui.h("span", null, label), f.el),
        ),
      ),
    ),
    numbers: ui.h(
      "section",
      { class: "shell-pref-section" },
      ui.h("h3", null, "Numbers"),
      row("Significant digits", digits.el, preview),
    ),
  };
  const body = ui.h("div", { class: "shell-prefs" }, sections.appearance, sections.units, sections.numbers);
  const dialog = ui.createDialog({
    title: "Preferences",
    width: 520,
    body,
    actions: [{ label: "Done", variant: "primary", autofocus: true }],
  });

  function sync() {
    const s = app.getState();
    theme.update({ value: s.layout.theme ?? "auto" });
    themeNote.textContent = themeOverride
      ? `This page was opened with ?theme=${themeOverride}, which overrides this setting until you drop it from the URL.`
      : "";
    themeNote.hidden = !themeOverride;
    preset.update({ value: presetOf(s.view.units) });
    for (const { key, f } of unitFields)
      if (f.value() !== (s.view.units[key] ?? "")) f.update({ value: s.view.units[key] ?? "" });
    digits.update({ value: s.view.digits });
    preview.textContent = `0.0198974 shows as ${ui.formatNumber(0.0198974, { digits: s.view.digits })} · 12345.678 as ${ui.formatNumber(12345.678, { digits: s.view.digits })}`;
  }

  return {
    open(section?: string) {
      sync();
      dialog.open();
      if (section === "units") requestAnimationFrame(() => unitFields[0].f.focus());
    },
    destroy: () => dialog.destroy(),
  };
}
