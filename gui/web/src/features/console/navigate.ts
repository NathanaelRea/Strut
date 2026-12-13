// Where the playhead goes for an analyze call. A successful call shows its first frame. A failed
// call shows the last state it committed, or the state it started from when it committed nothing,
// so a failure is never reported as "no frames yet" once the run has ended.
import * as ui from "../../ui/index.js";

type Call = {
  call: number;
  rc: number | null;
  firstFrame: number;
  endFrame: number | null;
};
type Run = { status: string; firstFrame: number; count: number; calls: Call[] };

export type CallTarget =
  { frame: number; note: string | null } | { frame: null; title: string; message: string };

export function callTarget(run: Run, c: Call): CallTarget {
  if (c.firstFrame < run.firstFrame)
    return {
      frame: null,
      title: `analyze #${c.call} ran in an earlier model`,
      message: "The script called wipe after it, so only the last model's frames can be shown.",
    };
  const failed = c.rc != null && c.rc !== 0;
  const end = Math.min(c.endFrame ?? run.count, run.count);
  if (failed) {
    if (end > c.firstFrame) return { frame: end - 1, note: `Last step analyze #${c.call} committed` };
    if (c.firstFrame - 1 >= run.firstFrame && c.firstFrame - 1 < run.count)
      return {
        frame: c.firstFrame - 1,
        note: `analyze #${c.call} committed no step; showing the state it started from`,
      };
    return {
      frame: null,
      title: `analyze #${c.call} failed before any frame was recorded`,
      message: "It failed on its first step and no earlier frame exists in this model.",
    };
  }
  if (c.firstFrame >= run.count)
    return {
      frame: null,
      title: c.rc == null ? `analyze #${c.call} has no frames yet` : `analyze #${c.call} recorded no frames`,
      message:
        c.rc == null
          ? "The playhead moves once its first step is recorded."
          : "Capture may have stopped, or the call ran zero steps.",
    };
  return { frame: c.firstFrame, note: null };
}

/** Seek to a call's frame, or explain why there is none. Returns whether the playhead moved. */
export function seekCall(app, run: Run, c: Call) {
  const target = callTarget(run, c);
  if ("title" in target) {
    ui.showToast({ tone: "info", title: target.title, message: target.message });
    return false;
  }
  app.seekFrame(target.frame);
  if (target.note) ui.showToast({ tone: "info", title: target.note, timeout: 2500 });
  return true;
}

/** The failed call after (or before, with step -1) the given call number, wrapping around. */
export function nextFailed(calls: Call[], from: number | null, step: 1 | -1 = 1) {
  const failed = calls.filter((c) => c.rc != null && c.rc !== 0);
  if (!failed.length) return null;
  if (from == null) return step > 0 ? failed[0] : failed.at(-1);
  const found =
    step > 0 ? failed.find((c) => c.call > from) : [...failed].reverse().find((c) => c.call < from);
  return found ?? (step > 0 ? failed[0] : failed.at(-1));
}
