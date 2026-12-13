// Aggregate each retained displacement frame once, using the same level means as the force profile.
export function displacementProfiles(app, levels, vertical, refresh) {
  const geometry = app.currentModel().geometry;
  const offsets = new Map<number, number>(Array.from(geometry.nodeIds, (tag: number, i) => [tag, i * 3]));
  const groups = levels.map((level) =>
    Array.from<number, number>(app.groupMembership(level).nodes, (tag) => offsets.get(tag)).filter(
      Number.isInteger,
    ),
  );
  const levelByOffset = new Map<number, number>(
    groups.flatMap((nodes, i) => nodes.map((offset) => [offset, i])),
  );
  const pairs = levels.map(() => []);
  for (const element of geometry.elements) {
    if (element.nodes.length !== 2) continue;
    const tags = element.nodes
      .slice()
      .sort(
        (a, b) => geometry.coords[offsets.get(a) + vertical] - geometry.coords[offsets.get(b) + vertical],
      );
    const [lower, upper] = tags.map((tag) => offsets.get(tag));
    const index = levelByOffset.get(upper);
    if (!(index > 0) || levelByOffset.get(lower) !== index - 1) continue;
    if (
      [0, 1, 2].some(
        (axis) =>
          axis !== vertical && Math.abs(geometry.coords[lower + axis] - geometry.coords[upper + axis]) > 1e-6,
      )
    )
      continue;
    pairs[index].push({ tags, lower, upper });
  }
  const frames = new Map(),
    reads = new Map();
  async function load(frame) {
    if (reads.has(frame)) return reads.get(frame);
    if (frames.has(frame)) return frames.get(frame);
    const read = (async () => {
      try {
        const values = await app.frameCache.ensure(frame);
        if (!values) throw Error("Displacement frame unavailable.");
        let previous;
        const rows = levels.map(({ id, z }, i) => {
          const nodes = groups[i];
          const displacement = nodes.length
            ? [0, 1, 2].map(
                (axis) => nodes.reduce((sum, offset) => sum + values[offset + axis], 0) / nodes.length,
              )
            : null;
          const drift =
            displacement && previous?.displacement && z > previous.z
              ? displacement.map((v, axis) =>
                  axis === vertical ? 0 : (v - previous.displacement[axis]) / (z - previous.z),
                )
              : null;
          const localDrift = [],
            localDriftNodes = [];
          for (const { tags, lower, upper } of pairs[i]) {
            for (const axis of [0, 1, 2]) {
              if (axis === vertical) continue;
              const value = (values[upper + axis] - values[lower + axis]) / (z - previous.z);
              if (localDriftNodes[axis] && Math.abs(value) <= Math.abs(localDrift[axis])) continue;
              localDrift[axis] = value;
              localDriftNodes[axis] = tags;
            }
          }
          return (previous = { level: id, z, displacement, drift, localDrift, localDriftNodes });
        });
        frames.set(frame, { data: { rows } });
      } catch (error) {
        frames.set(frame, { error: error.message });
      }
      if (frames.size > 32) frames.delete(frames.keys().next().value);
      reads.delete(frame);
      refresh();
      return frames.get(frame);
    })();
    reads.set(frame, read);
    return read;
  }
  return { load, get: (frame) => frames.get(frame) };
}
