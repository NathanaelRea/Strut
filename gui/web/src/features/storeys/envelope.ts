// Read one retained frame per task so drawing, input, and playback can run between reads.
// The state owns the frame resources. Keep only running extrema and resume when the
// storey view becomes visible again. An incomplete envelope is never published.
const scans = new WeakMap();
export function envelopeScan(app, field, host, notify, load) {
  const { id, firstFrame } = app.getState().run;
  const key = JSON.stringify([id, firstFrame, field.id, field.count, field.option.interval]);
  let scan = scans.get(app);
  if (scan?.key !== key) {
    scan = { key, count: field.count, done: 0, extrema: new Map(), resource: { status: "loading" } };
    scans.set(app, scan);
  }
  async function next() {
    if (scan.busy || scan.resource.status !== "loading" || !host.isConnected || !host.offsetWidth) return;
    scan.busy = true;
    try {
      while (scan.done < scan.count && scans.get(app) === scan && host.isConnected && host.offsetWidth) {
        const frame = firstFrame + scan.done * field.option.interval;
        const existing = app.storeyProfile(frame);
        const profile = load
          ? await load(frame)
          : existing?.data
            ? existing
            : await app.loadStoreyProfile(frame, undefined, existing?.status === "error");
        if (app.getState().run.id !== id || app.getState().run.firstFrame !== firstFrame) return;
        if (!profile?.data) {
          scan.resource = {
            status: "error",
            error: profile?.error || "Profile read failed",
            unsupported: profile?.unsupported,
          };
          break;
        }
        for (const row of profile.data.rows) {
          if (!scan.extrema.has(row.level))
            scan.extrema.set(row.level, {
              level: row.level,
              z: row.z,
              min: {},
              max: {},
              minFrames: {},
              maxFrames: {},
            });
          const out = scan.extrema.get(row.level);
          for (const key of ["shear", "overturningMoment", "displacement", "drift"]) {
            if (!row[key]) continue;
            for (const bound of ["min", "max"]) {
              const frames = out[bound + "Frames"];
              const values = (out[bound][key] ??= []);
              frames[key] ??= [];
              row[key].forEach((v, i) => {
                if (
                  Number.isFinite(v) &&
                  (values[i] == null || (bound === "min" ? v < values[i] : v > values[i]))
                ) {
                  values[i] = v;
                  frames[key][i] = frame;
                }
              });
            }
          }
        }
        scan.done++;
        if (scan.done === scan.count)
          scan.resource = { status: "ready", data: { rows: [...scan.extrema.values()] } };
        notify();
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    } finally {
      scan.busy = false;
      notify();
    }
  }
  if (field.count) void next();
  return scan;
}
