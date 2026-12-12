// Draw arrows in projected global directions, with an arc around the axis for
// moments. Envelope arrows show both signed bounds, which need not coincide.
const prepared = new WeakMap();
function prepareArrows(scene, vis, data, clip) {
  const cached = prepared.get(data);
  if (cached?.scene === scene && cached.vis === vis && cached.clip.every((v, i) => v === clip[i]))
    return cached;
  const arrows = [],
    max = [0, 0];
  for (const entry of data.layout.entities) {
    const n = scene.look(entry.id);
    if (n < 0 || !vis.nodeOn[n]) continue;
    const p = scene.pos.subarray(3 * n, 3 * n + 3);
    if (p[0] * clip[0] + p[1] * clip[1] + p[2] * clip[2] > clip[3]) continue;
    entry.components.forEach((name, k) => {
      const axis = "xyz".indexOf(name.slice(-1).toLowerCase()),
        moment = name.startsWith("M");
      if (axis < 0) return;
      const off = entry.offset + k;
      const values = data.envelope ? [data.envelope.min[off], data.envelope.max[off]] : [data.values[off]];
      for (const value of new Set(values))
        if (Number.isFinite(value) && value !== 0) {
          max[+moment] = Math.max(max[+moment], Math.abs(value));
          const at = data.envelope?.[value === data.envelope?.min[off] ? "minFrames" : "maxFrames"][off];
          arrows.push({ p, axis, value, moment, name, tag: entry.id, at });
        }
    });
  }
  const strength = (a) => Math.abs(a.value) / max[+a.moment];
  arrows.sort((a, b) => strength(b) - strength(a));
  const byTag = new Map();
  for (const arrow of arrows) {
    if (!byTag.has(arrow.tag)) byTag.set(arrow.tag, []);
    byTag.get(arrow.tag).push(arrow);
  }
  const result = { scene, vis, clip, max, arrows, byTag };
  prepared.set(data, result);
  return result;
}

export function drawReactions(
  ctx,
  scene,
  vis,
  data,
  vp,
  clip,
  items,
  format,
  W,
  H,
  units,
  firstFrame,
  focus,
  allLabels,
  momentUnit,
  showPeak,
) {
  if (!data) return;
  const { arrows, max, byTag } = prepareArrows(scene, vis, data, clip);
  const governing = new Set();
  const focusValues = new Set((byTag.get(focus) ?? []).map((a) => a.name + ":" + format(a.value)));
  ctx.save();
  ctx.lineWidth = 1.7;
  const a = [],
    b = [];
  // Screen length of one segLen along each global axis, at the model centre: an axis whose
  // projection is short relative to the longest points mostly along the view.
  const origin = [],
    reach = [0, 1, 2].map((k) => {
      const tip = [0, 0, 0],
        out = [];
      tip[k] = scene.segLen;
      vp.project(0, 0, 0, origin);
      vp.project(...tip, out);
      return Math.hypot(out[0] - origin[0], out[1] - origin[1]);
    });
  const longest = Math.max(...reach, 1e-9);
  const head = (x, y, angle) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-6, -3);
    ctx.lineTo(-6, 3);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  };
  for (const { p, axis, value, moment, name, tag, at } of arrows) {
    vp.project(...p, a);
    if (a[0] < 0 || a[0] > W || a[1] < 0 || a[1] > H) continue;
    const q = Array.from(p);
    q[axis] += scene.segLen;
    vp.project(...q, b);
    // How much of the axis lies in the screen plane (1 = in plane, 0 = along the view).
    const inPlane = Math.min(1, Math.hypot(b[0] - a[0], b[1] - a[1]) / longest);
    // +axis toward the eye when its tip is nearer (projected depth grows toward the eye).
    const toward = b[2] > a[2] === value > 0;
    let angle = Math.atan2(b[1] - a[1], b[0] - a[0]) + (value < 0 ? Math.PI : 0);
    const size = 8 + (26 * Math.abs(value)) / max[+moment];
    ctx.strokeStyle = ctx.fillStyle = ["#bd5740", "#359169", "#477fc9"][axis];
    let x = a[0] + Math.cos(angle) * size,
      y = a[1] + Math.sin(angle) * size;
    if (!moment && inPlane < 0.3) {
      // A force along the view: the vector symbol, a dot when it points at the viewer and a
      // cross when it points away, sized by magnitude, instead of an arrow in an arbitrary
      // screen direction.
      const r = 3 + size / 5;
      ctx.beginPath();
      ctx.arc(a[0], a[1], r, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.beginPath();
      if (toward) {
        ctx.arc(a[0], a[1], Math.max(1.5, r / 3), 0, 2 * Math.PI);
        ctx.fill();
      } else {
        const k = r * 0.7;
        ctx.moveTo(a[0] - k, a[1] - k);
        ctx.lineTo(a[0] + k, a[1] + k);
        ctx.moveTo(a[0] + k, a[1] - k);
        ctx.lineTo(a[0] - k, a[1] + k);
        ctx.stroke();
      }
      x = a[0] + r;
      y = a[1] - r;
    } else if (moment && inPlane > 0.6) {
      // A moment about an axis in the screen plane: its arc would collapse to a line, so draw
      // the double-headed moment vector along the axis instead (right-hand rule).
      const length = Math.max(10, size * inPlane);
      x = a[0] + Math.cos(angle) * length;
      y = a[1] + Math.sin(angle) * length;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(x, y);
      ctx.stroke();
      head(x, y, angle);
      head(x - Math.cos(angle) * 6, y - Math.sin(angle) * 6, angle);
    } else {
      ctx.beginPath();
      if (moment) {
        // The arc sweeps in the plane normal to the moment axis. Its direction
        // follows the right-hand rule even when the engineer orbits the model.
        const u = (axis + 1) % 3,
          v = (axis + 2) % 3,
          pu = Array.from(p),
          pv = Array.from(p);
        pu[u] += scene.segLen;
        pv[v] += scene.segLen;
        const su = [],
          sv = [];
        vp.project(...pu, su);
        vp.project(...pv, sv);
        const ux = su[0] - a[0],
          uy = su[1] - a[1],
          vx = sv[0] - a[0],
          vy = sv[1] - a[1];
        const radius = (size * 0.55) / Math.max(1, Math.hypot(ux, uy), Math.hypot(vx, vy));
        for (let j = 0; j <= 14; j++) {
          const t = Math.sign(value) * (Math.PI * 0.16 + (j * Math.PI * 1.5) / 14);
          const nx = a[0] + radius * (Math.cos(t) * ux + Math.sin(t) * vx);
          const ny = a[1] + radius * (Math.cos(t) * uy + Math.sin(t) * vy);
          if (j) {
            ctx.lineTo(nx, ny);
            angle = Math.atan2(ny - y, nx - x);
          } else ctx.moveTo(nx, ny);
          x = nx;
          y = ny;
        }
      } else {
        // Foreshorten oblique forces so their length reads as their in-plane component.
        const length = Math.max(8, size * inPlane);
        x = a[0] + Math.cos(angle) * length;
        y = a[1] + Math.sin(angle) * length;
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(x, y);
      }
      ctx.stroke();
      head(x, y, angle);
    }
    const direction = name + ":" + Math.sign(value);
    const distinct = name + ":" + format(value);
    const peak = !governing.has(direction);
    governing.add(direction);
    if (
      allLabels ||
      tag === focus ||
      (showPeak &&
        peak &&
        governing.size === 1 &&
        !items.some((item) => item.prio >= 1) &&
        !focusValues.has(distinct))
    ) {
      items.push({
        x,
        y,
        text: `N${tag} ${name} ${format(value)} ${moment ? momentUnit : units.force || "force"}${at == null ? "" : " · frame " + (at - firstFrame + 1)}`,
        prio: tag === focus ? 2 : 1,
        subdued: tag !== focus,
      });
    }
  }
  ctx.restore();
}
