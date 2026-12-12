// The 2D layer over the GL canvas: tag labels, min and max markers, and the
// box-select rectangle. Repainted with the GL frame; costs O(labels), not O(model).

const fonts = new WeakMap();

/** A full-size, click-through 2D canvas over the viewport. */
export function createOverlay(parent) {
  const el = document.createElement("canvas");
  el.className = "vp-overlay";
  el.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none";
  parent.append(el);
  // On a DOM canvas, resolving text metrics can flush the whole application
  // layout during a seek. The transferred surface uses its own font context.
  const surface = el.transferControlToOffscreen?.() ?? el;
  const ctx = surface.getContext("2d");
  let W = 1,
    H = 1,
    dpr = 1;
  return {
    surface,
    ctx,
    resize(w, h, d) {
      W = w;
      H = h;
      dpr = d;
      surface.width = Math.round(w * d);
      surface.height = Math.round(h * d);
      fonts.delete(ctx);
    },
    begin() {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      return ctx;
    },
    size: () => [W, H],
    destroy: () => el.remove(),
  };
}

/**
 * Place labels greedily without overlap. items: [{ x, y, text, prio }], higher prio first.
 * Returns the placed subset with box rects. Uses a coarse grid of occupied rects.
 */
export function placeLabels(ctx, items, { font, max = 300, pad = 2, W, H, occupied = [] }) {
  if (fonts.get(ctx) !== font) {
    ctx.font = font;
    fonts.set(ctx, font);
  }
  const placed = [];
  const cell = 64,
    grid = new Map();
  const keyOf = (cx, cy) => (cx * 73856093) ^ (cy * 19349663);
  items.sort((a, b) => (b.prio ?? 0) - (a.prio ?? 0));
  for (const it of items) {
    if (placed.length >= max) break;
    const w = ctx.measureText(it.text).width + 2 * pad + 2,
      h = 13;
    // prefer up-right of the point, then the other quadrants
    const spots = [
      [4, -h - 3],
      [-w - 4, -h - 3],
      [4, 3],
      [-w - 4, 3],
    ];
    if (it.prio > 0) {
      // An anchor may itself lie behind a docked legend. Try its four edges
      // before giving up, keeping the leader attached to the model point.
      const edges = [];
      for (const r of occupied) {
        if (it.x < r.x - w || it.x > r.x + r.w + w || it.y < r.y - 2 * h || it.y > r.y + r.h + 2 * h)
          continue;
        const x = Math.max(0, Math.min(W - w, it.x - w / 2));
        const y = Math.max(0, Math.min(H - h, it.y - h / 2));
        edges.push(
          [r.x - w - 3 - it.x, y - it.y],
          [r.x + r.w + 3 - it.x, y - it.y],
          [x - it.x, r.y - h - 3 - it.y],
          [x - it.x, r.y + r.h + 3 - it.y],
        );
      }
      for (const dy of [-2 * h - 5, h + 6, -3 * h - 7, 2 * h + 8]) spots.push([4, dy], [-w - 4, dy]);
      spots.push(...edges.sort((a, b) => Math.hypot(...a) - Math.hypot(...b)));
    }
    for (const [ox, oy] of spots) {
      const r = { x: it.x + ox, y: it.y + oy, w, h };
      if (r.x < 0 || r.y < 0 || r.x + w > W || r.y + h > H) continue;
      if (occupied.some((o) => r.x < o.x + o.w && r.x + w > o.x && r.y < o.y + o.h && r.y + h > o.y))
        continue;
      const c0 = Math.floor(r.x / cell),
        c1 = Math.floor((r.x + w) / cell);
      const d0 = Math.floor(r.y / cell),
        d1 = Math.floor((r.y + h) / cell);
      let clash = false;
      for (let cx = c0; cx <= c1 && !clash; cx++)
        for (let cy = d0; cy <= d1 && !clash; cy++)
          for (const o of grid.get(keyOf(cx, cy)) ?? [])
            if (r.x < o.x + o.w && o.x < r.x + w && r.y < o.y + o.h && o.y < r.y + h) {
              clash = true;
              break;
            }
      if (clash) continue;
      for (let cx = c0; cx <= c1; cx++)
        for (let cy = d0; cy <= d1; cy++) {
          const k = keyOf(cx, cy);
          if (!grid.has(k)) grid.set(k, []);
          grid.get(k).push(r);
        }
      placed.push({ ...it, rect: r });
      break;
    }
  }
  return placed;
}

/** A small label chip: background, optional accent border, text. */
export function drawChip(ctx, r, text, { bg, fg, border = null, pad = 2 }) {
  ctx.fillStyle = bg;
  ctx.fillRect(r.x, r.y, r.w, r.h);
  if (border) {
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
  }
  ctx.fillStyle = fg;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(text, r.x + pad + 1, r.y + r.h / 2 + 0.5);
}
