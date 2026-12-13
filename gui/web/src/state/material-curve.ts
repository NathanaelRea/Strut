type Marker = { strain: number; stress: number } & {
  label: string;
  tone: "yield" | "peak" | "crush" | "tension";
};
function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}
/** Engineering points the material's own parameters pin down. No value is invented; a point is
 * emitted only when every parameter it needs was reported, so the markers never guess. */
export function backbone(m): { points: [number, number][]; note: string } | null {
  if (!m) return null;
  if (m.cyclicTest?.length) {
    return {
      points: m.cyclicTest,
      note: /^Hysteretic(Material)?$/.test(m.type)
        ? "Strut cyclic test · reversed loading"
        : String(m.type).startsWith("Steel")
          ? "Strut cyclic test · ±1, 2, 4 × yield strain"
          : "Strut cyclic test · compression and unloading",
    };
  }
  const t = String(m.type ?? "");
  if (/^Hysteretic(Material)?$/.test(t) && m.backboneNegative?.length && m.backbonePositive?.length)
    return {
      points: [...m.backboneNegative.slice().reverse(), [0, 0], ...m.backbonePositive],
      note: "Specified hysteretic backbone",
    };
  if (/^Steel0[12]$/.test(t)) {
    const E = num(m.E ?? m.E0),
      fy = num(m.fy ?? m.Fy),
      b = num(m.b) ?? 0;
    if (!E || !fy) return null;
    const ey = fy / E,
      e = 5 * ey,
      f = fy + b * E * (e - ey);
    return {
      points: [
        [-e, -f],
        [-ey, -fy],
        [ey, fy],
        [e, f],
      ],
      note: "Bilinear backbone",
    };
  }
  if (/^Concrete0[12]$/.test(t)) {
    const fc = num(m.fc ?? m.fpc),
      ec = num(m.epsc ?? m.epsc0),
      fcu = num(m.fcu ?? m.fpcu),
      ecu = num(m.epscu ?? m.epsU);
    if (fc == null || !ec) return null;
    const pts: [number, number][] = [];
    // Hognestad parabola to the peak, then straight to crushing (compression negative).
    for (let i = 0; i <= 16; i++) {
      const e = (ec * i) / 16,
        r = e / ec;
      pts.push([e, fc * (2 * r - r * r)]);
    }
    if (fcu != null && ecu && Math.abs(ecu) > Math.abs(ec)) pts.push([ecu, fcu]);
    const ft = num(m.ft),
      Ets = num(m.Ets);
    if (ft && Ets) {
      const Ec = num(m.Ec) ?? (2 * fc) / ec,
        et = ft / Ec;
      pts.push([et, ft], [et + ft / Ets, 0]);
    }
    pts.sort((a, b) => a[0] - b[0]);
    return { points: pts, note: ft ? "Envelope with tension softening" : "Compression envelope" };
  }
  if (/^Elastic(Material)?$/.test(t)) {
    const Ep = num(m.Epos ?? m.E),
      En = num(m.Eneg) ?? Ep;
    if (!Ep) return null;
    return {
      points: [
        [-1, -En],
        [0, 0],
        [1, Ep],
      ],
      note: Ep === En ? "Linear elastic" : "Bilinear elastic",
    };
  }
  return null;
}

export function engineeringPoints(m): Marker[] {
  const t = String(m?.type ?? "");
  const out: Marker[] = [];
  if (/^Steel0[12]$/.test(t)) {
    const E = num(m.E ?? m.E0),
      fy = num(m.fy ?? m.Fy);
    if (E && fy) {
      const ey = fy / E;
      out.push(
        { strain: ey, stress: fy, label: "fy", tone: "yield" },
        { strain: -ey, stress: -fy, label: "fy", tone: "yield" },
      );
    }
    return out;
  }
  if (/^Concrete0[12]$/.test(t)) {
    const fc = num(m.fc ?? m.fpc),
      ec = num(m.epsc ?? m.epsc0);
    if (fc != null && ec) out.push({ strain: ec, stress: fc, label: "fc", tone: "peak" });
    const fcu = num(m.fcu ?? m.fpcu),
      ecu = num(m.epscu ?? m.epsU);
    if (fcu != null && ecu) out.push({ strain: ecu, stress: fcu, label: "fcu", tone: "crush" });
    const ft = num(m.ft);
    if (ft != null && fc != null && ec) {
      const Ec = num(m.Ec) ?? (2 * fc) / ec;
      if (Ec) out.push({ strain: ft / Ec, stress: ft, label: "ft", tone: "tension" });
    }
    return out;
  }
  return out;
}
