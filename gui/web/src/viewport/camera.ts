// Orbit camera, Z up, orthographic or perspective. Pure math, no DOM.
//
// azimuth 0, elevation 0 looks along +Y (screen right = +X, up = +Z).
// elevation 90 looks down -Z (screen right = +X, up = +Y): the 2D view.
// `zoom` is pixels per world unit at the target plane in both projections, so a
// projection switch keeps the model the same size where the target is.

const RAD = Math.PI / 180;
export const FOV = 30 * RAD;
const TAN = Math.tan(FOV / 2);

/** Standard views as [azimuth, elevation] in degrees. */
export const PRESETS = {
  front: [0, 0],
  back: [180, 0],
  right: [90, 0],
  left: [-90, 0],
  top: [0, 90],
  bottom: [0, -90],
  iso: [40, 30],
  // legacy names
  xy: [0, 90],
  xz: [0, 0],
  yz: [90, 0],
};

export function createCamera() {
  return {
    az: PRESETS.iso[0] * RAD,
    el: PRESETS.iso[1] * RAD,
    target: [0, 0, 0],
    zoom: 1,
    persp: false,
    stretch: [1, 1, 1],
  };
}

/** Screen basis: right, up, and towards-the-eye unit vectors in world coordinates. */
export function basis(cam) {
  const ca = Math.cos(cam.az),
    sa = Math.sin(cam.az);
  const ce = Math.cos(cam.el),
    se = Math.sin(cam.el);
  const d = [ce * sa, -ce * ca, se];
  const r = [ca, sa, 0];
  const u = [d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0]];
  return { r, u, d };
}

// A slender planar mesh can be inspected with one model axis magnified.
// Project with the forward transform and unproject with its inverse. The
// solver coordinates, result values and section-plane positions stay in model units.
function projectionBasis(cam) {
  const { r, u, d } = basis(cam);
  if (!cam.stretch) return { r, u, d };
  const scale = (v: number[]) => v.map((x, i) => x * cam.stretch[i]);
  return { r: scale(r), u: scale(u), d: scale(d) };
}
export function inverseBasis(cam) {
  const { r, u, d } = basis(cam);
  if (!cam.stretch) return { r, u, d };
  const invert = (v: number[]) => v.map((x, i) => x / cam.stretch[i]);
  return { r: invert(r), u: invert(u), d: invert(d) };
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Eye distance from the target in perspective, for a viewport of height H px. */
export const eyeDistance = (cam, H) => H / 2 / (cam.zoom * TAN);

/**
 * Clip matrix (column-major) for coordinates relative to `origin`, plus a CPU
 * projector to CSS pixels. `radius` bounds the scene around `origin` for depth range.
 */
export function viewProjection(cam, W, H, origin, radius) {
  const { r, u, d } = projectionBasis(cam);
  const t = [cam.target[0] - origin[0], cam.target[1] - origin[1], cam.target[2] - origin[2]];
  const tr = dot(t, r),
    tu = dot(t, u),
    td = dot(t, d);
  const span = Math.abs(td) + radius;
  let m,
    near = 0,
    far = 0;
  if (!cam.persp) {
    const sx = (2 * cam.zoom) / W,
      sy = (2 * cam.zoom) / H,
      R = span || 1;
    m = [
      sx * r[0],
      sy * u[0],
      -d[0] / R,
      0,
      sx * r[1],
      sy * u[1],
      -d[1] / R,
      0,
      sx * r[2],
      sy * u[2],
      -d[2] / R,
      0,
      -sx * tr,
      -sy * tu,
      td / R,
      1,
    ];
  } else {
    const D = eyeDistance(cam, H);
    // eye-space depth of p = D - dot(p - t, d); clip w = depth
    far = D + span;
    near = Math.max(D - span, far * 0.002);
    const A = (far + near) / (far - near),
      B = (-2 * far * near) / (far - near);
    const kx = (2 * cam.zoom * D) / W,
      ky = (2 * cam.zoom * D) / H;
    // depth(p) = -dot(p, d) + (D + td)
    const c = D + td;
    m = [
      kx * r[0],
      ky * u[0],
      -A * d[0],
      -d[0],
      kx * r[1],
      ky * u[1],
      -A * d[1],
      -d[1],
      kx * r[2],
      ky * u[2],
      -A * d[2],
      -d[2],
      -kx * tr,
      -ky * tu,
      A * c + B,
      c,
    ];
  }
  const mvp = new Float32Array(m);
  const view = new Float32Array([r[0], u[0], d[0], r[1], u[1], d[1], r[2], u[2], d[2]]);
  /** Model-local point to [x px, y px, depth toward the eye (larger = nearer)]. */
  const D = cam.persp ? eyeDistance(cam, H) : 0;
  function project(x, y, z, out) {
    const px = x - t[0],
      py = y - t[1],
      pz = z - t[2];
    const a = px * r[0] + py * r[1] + pz * r[2],
      b = px * u[0] + py * u[1] + pz * u[2],
      c = px * d[0] + py * d[1] + pz * d[2];
    const k = cam.persp ? D / Math.max(1e-9, D - c) : 1;
    out[0] = W / 2 + cam.zoom * a * k;
    out[1] = H / 2 - cam.zoom * b * k;
    out[2] = cam.persp && D - c <= 0 ? -Infinity : c;
    return out;
  }
  /** Ray through a pixel: { o, dir } in model-local coordinates. */
  function ray(sx, sy) {
    const { r, u, d } = inverseBasis(cam);
    const a = (sx - W / 2) / cam.zoom,
      b = (H / 2 - sy) / cam.zoom;
    if (!cam.persp) {
      const o = [0, 1, 2].map((k) => t[k] + a * r[k] + b * u[k] + d[k] * span * 2);
      return { o, dir: [-d[0], -d[1], -d[2]] };
    }
    const eye = [0, 1, 2].map((k) => t[k] + d[k] * D);
    const p = [0, 1, 2].map((k) => t[k] + a * r[k] + b * u[k]);
    const v = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]],
      l = Math.hypot(...v);
    return { o: eye, dir: v.map((x) => x / l) };
  }
  return { mvp, view, project, ray, near, far };
}

/** Rotate by pixel deltas about a world pivot that stays fixed on screen. */
export function orbit(cam, dxPx, dyPx, pivot = cam.target) {
  pivot = [...pivot];
  const before = projectionBasis(cam);
  const o = [cam.target[0] - pivot[0], cam.target[1] - pivot[1], cam.target[2] - pivot[2]];
  const a = dot(o, before.r),
    b = dot(o, before.u),
    c = dot(o, before.d);
  cam.az -= dxPx * 0.008;
  cam.el = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, cam.el + dyPx * 0.008));
  const { r, u, d } = inverseBasis(cam);
  for (let k = 0; k < 3; k++) cam.target[k] = pivot[k] + a * r[k] + b * u[k] + c * d[k];
}

/**
 * Pan so that a grabbed point follows the cursor. `depthFactor` is the grabbed
 * point's distance from the eye over the target's (1 in orthographic).
 */
export function pan(cam, dxPx, dyPx, depthFactor = 1) {
  const { r, u } = inverseBasis(cam);
  const k = depthFactor / cam.zoom;
  for (let i = 0; i < 3; i++) cam.target[i] += (-dxPx * r[i] + dyPx * u[i]) * k;
}

/** Scale the camera about a world point by `factor` (> 1 zooms in); the point stays put on screen. */
export function zoomAbout(cam, factor, point) {
  for (let k = 0; k < 3; k++) cam.target[k] = point[k] + (cam.target[k] - point[k]) / factor;
  cam.zoom *= factor;
}

export function setPreset(cam, name) {
  const [az, el] = PRESETS[name];
  cam.az = az * RAD;
  cam.el = el * RAD;
}

/** Centre a box and zoom so it fills `fill` of the viewport; returns nothing, mutates cam. */
export function fit(cam, min, max, W, H, fill = 0.85) {
  const { r, u, d } = projectionBasis(cam);
  cam.target = [0, 1, 2].map((k) => (min[k] + max[k]) / 2);
  let ex = 0,
    ey = 0,
    ez = 0;
  for (let c = 0; c < 8; c++) {
    const p = [0, 1, 2].map((k) => ((c >> k) & 1 ? max[k] : min[k]) - cam.target[k]);
    ex = Math.max(ex, Math.abs(dot(p, r)));
    ey = Math.max(ey, Math.abs(dot(p, u)));
    ez = Math.max(ez, Math.abs(dot(p, d)));
  }
  const zx = ex > 0 ? (W * fill) / (2 * ex) : Infinity;
  const zy = ey > 0 ? (H * fill) / (2 * ey) : Infinity;
  let z = Math.min(zx, zy);
  if (!Number.isFinite(z)) z = Math.min(W, H) / (2 * (Math.hypot(...max.map((v, k) => v - min[k])) || 1));
  if (!Number.isFinite(z) || z <= 0) z = 1;
  cam.zoom = z;
  if (cam.persp) {
    // nearer parts look bigger in perspective: shrink until the nearest face fits
    for (let i = 0; i < 4; i++) {
      const D = eyeDistance(cam, H);
      cam.zoom = z * Math.max(0.2, (D - ez) / D);
    }
  }
}

/** Shortest signed angle from a to b. */
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const ease = (t) => 1 - Math.pow(1 - t, 3);

/** Interpolate between two camera states for an eased transition, t in [0, 1]. */
export function blend(from, to, t) {
  const k = ease(Math.min(1, Math.max(0, t)));
  const daz = wrap(to.az - from.az);
  return {
    az: from.az + daz * k,
    el: from.el + (to.el - from.el) * k,
    target: [0, 1, 2].map((i) => from.target[i] + (to.target[i] - from.target[i]) * k),
    // zoom interpolates geometrically so scale changes feel even
    zoom: from.zoom * Math.pow(to.zoom / from.zoom, k),
    persp: to.persp,
    stretch: to.stretch,
  };
}

// ---- orthographic helpers kept for the canvas2d fallback ------------------

/** Project 3N coords (plus scale * disp) orthographically to 2N CSS pixels. */
export function project(cam, w, h, coords, disp, scale, out) {
  const { r, u } = projectionBasis(cam);
  const [tx, ty, tz] = cam.target;
  const z = cam.zoom,
    cx = w / 2,
    cy = h / 2;
  const n = coords.length / 3;
  for (let i = 0; i < n; i++) {
    let x = coords[3 * i] - tx,
      y = coords[3 * i + 1] - ty,
      q = coords[3 * i + 2] - tz;
    if (disp) {
      x += scale * disp[3 * i];
      y += scale * disp[3 * i + 1];
      q += scale * disp[3 * i + 2];
    }
    out[2 * i] = cx + z * (x * r[0] + y * r[1] + q * r[2]);
    out[2 * i + 1] = cy - z * (x * u[0] + y * u[1] + q * u[2]);
  }
  return out;
}

/** Orthographic zoom keeping the target-plane point under (px, py) fixed. */
export function zoomAt(cam, factor, px, py, w, h) {
  const { r, u } = inverseBasis(cam);
  const a = (px - w / 2) / cam.zoom,
    b = (h / 2 - py) / cam.zoom;
  const p = [0, 1, 2].map((k) => cam.target[k] + a * r[k] + b * u[k]);
  zoomAbout(cam, factor, p);
}

export const copy = (c) => ({
  az: c.az,
  el: c.el,
  target: [...c.target],
  zoom: c.zoom,
  persp: c.persp,
  stretch: c.stretch,
});
export { RAD };
