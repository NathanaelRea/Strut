import type { App } from "../panels.js";
// Helpers shared by the shell modules.
import * as ui from "../ui/index.js";
import { LAYOUT_DEFAULTS } from "../state/app.js";

/** Subscribe to a tuple of values; paint(snapshot) runs when any element changes by Object.is. */
export function watch(app: App, select, paint) {
  let previous;
  return app.select(
    (s) => {
      const next = select(s);
      if (!previous || next.length !== previous.length || next.some((v, i) => !Object.is(v, previous[i])))
        previous = next;
      return previous;
    },
    (_, snapshot) => paint(snapshot),
  );
}

export const SLOTS = ["left", "right", "bottom"];

/**
 * Default dock size for this window. The state's defaults are sized for a 1600 x 1000 window;
 * larger windows scale them up (to 1.6x) so a 2560-wide screen does not get a sliver of a dock.
 * A size the user has never changed is still the state default and is shown scaled.
 */
export function defaultSize(slot, width = innerWidth, height = innerHeight) {
  const base = LAYOUT_DEFAULTS.sizes[slot];
  const ratio = slot === "bottom" ? height / 1000 : width / 1600;
  const min = { left: 220, right: 220, bottom: 120 }[slot];
  return Math.round(ui.clamp(base * ratio, min, base * 1.6));
}
/** The size to show for a saved size: the scaled default while it is still the state default. */
export const shownSize = (slot, saved) =>
  saved == null || saved === LAYOUT_DEFAULTS.sizes[slot] ? defaultSize(slot) : saved;

/** Elapsed run time in the kit's duration format, the same as the console's: "3.32 s", "2 min 14 s". */
export function clock(ms) {
  if (!Number.isFinite(ms) || ms < 0) return "";
  return ui.formatDuration(ms);
}

/** Seconds left, rounded up, the same as the console's: "15 s", "3 min 5 s". */
export function eta(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return "";
  const s = Math.max(0, Math.ceil(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m} min ${s % 60} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** First non-empty line of a message. */
export const firstLine = (text) =>
  String(text ?? "")
    .split("\n")
    .map((l) => l.trim())
    .find(Boolean) ?? "";

/** Unit labels joined for display, or "" when none are set. */
export function unitSummary(units) {
  return ["force", "length", "time", "mass"]
    .map((k) => units?.[k]?.trim())
    .filter(Boolean)
    .join(", ");
}

/** Script path split into folder and file name. */
export function splitPath(script) {
  if (!script) return { folder: "", name: "" };
  return { folder: script.group && script.group !== "." ? script.group : "", name: script.name };
}
