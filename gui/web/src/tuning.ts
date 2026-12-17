// Rendering and interaction thresholds, polling intervals and delays for the browser GUI.
// Plain constants only: this module imports nothing, and every layer may import it.
// Durations are milliseconds; sizes are CSS pixels unless named otherwise.

/* ---------------------------------------------------------------- viewport: WebGL2 */

/** Search radius around the cursor when picking from the ID buffer. */
export const PICK_RADIUS_PX = 6;
/** Camera view transitions (fit, preset views). */
export const VIEW_TRANSITION_MS = 260;
/** One cycle of mode-shape animation. */
export const MODE_PERIOD_MS = 1600;
/** Most automatic node and element labels drawn at once. */
export const LABEL_CAP = 300;
/** Quiet time after a camera change before labels are placed. */
export const LABEL_SETTLE_MS = 180;
/** Delay before labels are placed again after the frame changes. */
export const LABEL_REFRESH_MS = 400;
/** Label candidates scale with canvas area (one per LABEL_AREA_PX square px), clamped. */
export const LABEL_LIMIT_MIN = 12;
export const LABEL_LIMIT_MAX = 90;
export const LABEL_AREA_PX = 5200;
/** Selections drawn with more line indices than this get a cheaper halo and core. */
export const SELECTION_SIMPLIFY_LINES = 40000;
/** Wheel zoom: delta is clamped to this, then scaled by the rate. */
export const WHEEL_DELTA_CAP = 240;
export const WHEEL_ZOOM_RATE = 0.0016;
/** Asynchronous pick readback: fence polls, polls that yield without waiting, wait per later poll. */
export const PICK_READBACK_POLLS = 200;
export const PICK_READBACK_SPIN = 4;
export const PICK_READBACK_WAIT_MS = 2;
/** GPU timer query polls during frame profiling and the wait between them. */
export const GPU_TIMER_POLLS = 100;
export const GPU_TIMER_WAIT_MS = 1;

/* -------------------------------------------------------------- viewport: Canvas 2D */

/** Pick radius around the cursor. */
export const CANVAS_PICK_PX = 7;
/** Painter's-algorithm solids get too slow past this many triangles; lines are drawn instead. */
export const CANVAS_SOLID_TRI_CAP = 60000;
/** Past this many faces, faces are filled translucent by colour bucket without depth sorting. */
export const CANVAS_FACE_SORT_CAP = 120000;

/* ------------------------------------------------------------------------- polling */

/** Run stream: wait before polling again when nothing changed, and after a failed request. */
export const STREAM_IDLE_MS = 120;
export const STREAM_RETRY_MS = 500;
/** Toolbar run clock while a run is live. */
export const RUN_CLOCK_MS = 100;
/** Console head and calls refresh while a run is live. */
export const CONSOLE_TICK_MS = 500;
/** Elapsed-seconds clocks (mode computation, run history). */
export const CLOCK_TICK_MS = 1000;
/** Captured histories and output series refresh during a live run. */
export const LIVE_SERIES_POLL_MS = 2000;
/** Material response history refresh during a live run. */
export const MATERIAL_LIVE_POLL_MS = 250;
/** Wait between progress polls while the domain ingests a model. */
export const DOMAIN_INGEST_POLL_MS = 180;

/* -------------------------------------------------------------------------- delays */

/** Console progress counts as stalled after this long without progress. */
export const STALL_MS = 5000;
/** Diagnostics search debounce. */
export const DIAGNOSTICS_SEARCH_MS = 200;
/** Diagnostics reload after the script, model or run changes. */
export const DIAGNOSTICS_RELOAD_MS = 300;
/** Table filter debounce. */
export const TABLE_FILTER_MS = 120;
/** Model health recompute debounce, and the deferral of basic checks. */
export const HEALTH_DEBOUNCE_MS = 30;
export const BASIC_CHECKS_DEFER_MS = 30;
/** Capture plan estimate debounce (background plans run at once). */
export const CAPTURE_PLAN_MS = 100;
/** Spectra recompute and comparison history rebuild coalescing. */
export const SPECTRA_RECOMPUTE_MS = 80;
export const COMPARE_REBUILD_MS = 50;
/** Frame buffering indicators: show after a sustained stall, hide after recovery. */
export const BUFFER_SHOW_MS = 250;
export const PLAYHEAD_BUFFER_SHOW_MS = 150;
export const BUFFER_HIDE_MS = 400;
/** Dim inspector results while a rebuild takes longer than this. */
export const STALE_DIM_MS = 250;
/** Tooltips: hover and keyboard-focus delays; shown at once within the warm window of the last. */
export const TOOLTIP_HOVER_MS = 450;
export const TOOLTIP_FOCUS_MS = 250;
export const TOOLTIP_WARM_MS = 400;
/** Menus: submenu open/close delay and type-ahead buffer reset. */
export const SUBMENU_DELAY_MS = 160;
export const TYPEAHEAD_RESET_MS = 600;
