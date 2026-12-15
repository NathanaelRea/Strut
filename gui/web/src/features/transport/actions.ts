// Playback and display actions shared by the panel and the command registry.
import { isLive } from "../../state/app.js";

export const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20];
export const COMPONENTS: { value: string; label: string; title?: string; detail?: string; type?: string }[] =
  [
    { value: "magnitude", label: "|u|", title: "Displacement magnitude", detail: "magnitude" },
    { value: "ux", label: "ux", title: "Displacement X", detail: "X" },
    { value: "uy", label: "uy", title: "Displacement Y", detail: "Y" },
    { value: "uz", label: "uz", title: "Displacement Z", detail: "Z" },
  ];

/** At least one frame in the displayed domain. */
export const hasFrames = (s) => s.run.count > s.run.firstFrame;
/** At least two frames, so stepping and playing mean something. */
export const canPlay = (s) => s.run.count - s.run.firstFrame > 1;

/** Following a live run forward counts as playing: the play button offers Pause. */
export const isAdvancing = (s) =>
  s.playback.mode === "playing" || (s.playback.mode === "follow-live" && isLive(s));

/**
 * Play or pause. Pausing while following live holds the frame; playing forward from
 * the live edge resumes following. Otherwise playing from the last frame restarts at the first.
 */
export function togglePlay(app) {
  const s = app.getState();
  const { run, playback } = s;
  if (!canPlay(s)) return;
  if (isAdvancing(s)) return app.pause();
  const head = app.getPlayhead();
  if (playback.speed > 0 && head.frame >= run.count - 1 && !playback.loop) {
    if (isLive(s)) return app.followLive();
    app.seekFrame(run.firstFrame);
  } else if (playback.speed < 0 && head.frame <= run.firstFrame) app.seekFrame(run.count - 1);
  app.play();
}

/** Last frame; while the run is live, follow it. */
export function goEnd(app) {
  const s = app.getState();
  if (!hasFrames(s)) return;
  if (isLive(s)) app.followLive();
  else app.seekFrame(s.run.count - 1);
}

/** Next or previous preset speed. */
export function nudgeSpeed(app, direction) {
  const speed = app.getState().playback.speed;
  const sign = Math.sign(speed) || 1,
    magnitude = Math.abs(speed);
  const list = direction > 0 ? SPEEDS : [...SPEEDS].reverse();
  const nextSpeed = list.find((v) => (direction > 0 ? v > magnitude + 1e-9 : v < magnitude - 1e-9));
  if (nextSpeed) app.setSpeed(sign * nextSpeed);
}

/** Multiply the effective deformation scale and switch to a typed value. */
export function scaleBy(app, factor) {
  const s = app.getState();
  const current = s.view.deformation.mode === "custom" ? s.view.deformation.value : app.screenField().scale;
  const value = +((current || 1) * factor).toPrecision(4);
  app.setView({ deformation: { mode: "custom", value } });
}
