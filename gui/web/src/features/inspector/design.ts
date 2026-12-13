// Element design card: what the element is built from, shown visually. Section, material and
// transformation tags become chips; clicking one opens its detail below the chips: the fibre
// section drawn to scale (when the engine reports fibres), a stress-strain sketch for materials
// the engine describes fully, and a few key values as tiles. Everything else the engine reported
// stays behind "All engine fields". The card is rebuilt only when its inputs change, so live
// analysis and scrubbing never touch it.
import * as ui from "../../ui/index.js";
import { elementIndex } from "../../state/derived.js";
import { cleanProfile, createFibreView, fibreStats, profileArea, type Profile } from "../../ui/fibre.js";
import { createMaterialResponse, type MaterialContext } from "./material-response.js";

type Ref = { group: "sections" | "materials" | "transforms"; tag: string; count: number };
type Tile = { label: string; value: unknown; unit?: string; title?: string };

const SKIP = new Set(["cyclicTest", "tag", "name", "type", "kind", "fibers", "fiberCount", "nodes"]);
const GROUP_LABEL = { sections: "Section", materials: "Material", transforms: "Transformation" };
const ELEMENT_KEYS = ["E", "G", "A", "Iz", "Iy", "Jx", "J", "Avy", "Avz", "massperlength"];

/** The section, material and transformation tags an element's engine fields reference. */
function references(props: Record<string, unknown>): Ref[] {
  const out = new Map<string, Ref>();
  for (const [key, value] of Object.entries(props ?? {})) {
    const group = /transf|geom/i.test(key)
      ? "transforms"
      : /section/i.test(key)
        ? "sections"
        : /^mat|material/i.test(key)
          ? "materials"
          : null;
    if (!group) continue;
    const tags = Array.isArray(value) ? value : [value];
    for (const t of tags) {
      if (t == null || typeof t === "object") continue;
      const id = group + ":" + t;
      const ref = out.get(id) ?? { group, tag: String(t), count: 0 };
      ref.count++;
      out.set(id, ref);
    }
  }
  return [...out.values()];
}

/** Units of a property by its OpenSees JSON key. */
function unitOf(key: string, u) {
  const L = u.length;
  if (/^(E|E0|Epos|Eneg|Ec|Ets|G|fy|Fy|fc|fcu|ft|fpc|fpcu|sigini)$/.test(key))
    return ui.formatUnit("stress", u);
  if (/^(A|Avy|Avz)$/.test(key)) return L ? L + "²" : undefined;
  if (/^(I[yz]|Jx?|J)$/.test(key)) return L ? L + "⁴" : undefined;
  if (/^(h|thickness|d|t)$/.test(key)) return L || undefined;
  return undefined;
}

const NAMES = {
  E: "Elastic modulus",
  E0: "Elastic modulus",
  Epos: "Modulus (tension)",
  Eneg: "Modulus (compression)",
  Ec: "Initial modulus",
  G: "Shear modulus",
  A: "Area",
  Iz: "Second moment about z",
  Iy: "Second moment about y",
  Jx: "Torsion constant",
  J: "Torsion constant",
  fy: "Yield stress",
  Fy: "Yield stress",
  b: "Strain-hardening ratio",
  fc: "Compressive strength",
  epsc: "Strain at peak",
  fcu: "Crushing strength",
  epscu: "Strain at crushing",
  ft: "Tensile strength",
  massperlength: "Mass per length",
};

const profiles = new WeakMap<object, Profile | null>();
/** The selected element's section outline from the model geometry, when the model has one. */
function selectedProfile(app, s): Profile | null {
  const primary = s.selection?.primary;
  if (primary?.kind !== "element") return null;
  const g = app.currentModel?.()?.geometry;
  const raw = g?.profiles;
  if (!raw || typeof raw !== "object" || !Array.isArray(g.elements)) return null;
  const e = g.elements[elementIndex(g).get(Number(primary.tag))];
  const entry = e?.profile != null ? raw[e.profile] : null;
  if (!entry || typeof entry !== "object") return null;
  if (!profiles.has(entry)) profiles.set(entry, cleanProfile(entry));
  return profiles.get(entry);
}

export function createDesignCard(app) {
  const el = ui.h("div", { class: "insp-design" });
  const response = createMaterialResponse(app);
  let key: unknown[] | null = null;
  let open: string | null = null; // "sections:3"; persists while browsing similar elements
  let userOpened = false;
  let openedFor: number | undefined;
  let fibre = null,
    fibreData = null, // the section tag the canvas shows
    fibreSection = null; // its last fibre data, shown while a reload is in flight
  let rawOpen = false;

  function dropFibre() {
    fibre?.destroy();
    fibre = null;
    fibreData = null;
    fibreSection = null;
  }

  const tile = (t: Tile, digits) =>
    ui.h(
      "div",
      { class: "insp-tile", title: t.title ?? null },
      ui.h("span", { class: "insp-tile-label" }, t.label),
      ui.h(
        "span",
        { class: "insp-tile-value" },
        typeof t.value === "number" ? ui.formatNumber(t.value, { digits }) : String(t.value ?? "–"),
        t.unit ? ui.h("small", null, " " + t.unit) : null,
      ),
    );
  const tiles = (list: Tile[], digits) =>
    list.length
      ? ui.h(
          "div",
          { class: "insp-tiles" },
          list.map((t) => tile(t, digits)),
        )
      : null;

  /** Numeric (and short text) params of a property row as tiles, the first few shown. */
  function paramTiles(row, u, digits, limit = 4) {
    const entries = Object.entries(row ?? {}).filter(
      ([k, v]) => !SKIP.has(k) && (typeof v === "number" || (typeof v === "string" && v.length < 16)),
    );
    const list = entries.map(([k, v]) => ({
      label: k,
      value: v,
      unit: unitOf(k, u),
      title: NAMES[k] ?? k,
    }));
    const shown = list.slice(0, limit),
      rest = list.slice(limit);
    const extra = Object.entries(row ?? {}).filter(
      ([k, v]) => !SKIP.has(k) && v != null && typeof v === "object",
    );
    return ui.h(
      "div",
      null,
      tiles(shown, digits),
      rest.length || extra.length
        ? ui.h(
            "details",
            { class: "insp-more" },
            ui.h("summary", null, `${rest.length + extra.length} more`),
            tiles(rest, digits),
            extra.map(([k, v]) =>
              ui.h("div", { class: "insp-more-line" }, k + ": " + JSON.stringify(v).slice(0, 120)),
            ),
          )
        : null,
    );
  }

  function sectionDetail(s, ref: Ref, prop) {
    const u = s.view.units,
      digits = s.view.digits;
    const fibrous = prop?.fiberCount != null || /^FiberSection/i.test(prop?.type ?? "");
    const wrap = ui.h("div", { class: "insp-detail" });
    const profile = selectedProfile(app, s);
    const materials = s.model.properties.data?.materials ?? [];
    const materialName = (m) => {
      const p = materials.find((x) => String(x.tag) === String(m));
      return p ? `${p.type} · ${p.tag}` : `Material ${m}`;
    };
    const L = u.length;
    /** The section canvas, kept across rebuilds so it does not blank. */
    const view = (data) => {
      const next = { section: data, profile, materialName, digits, lengthUnit: L };
      if (fibre && fibreData === ref.tag) fibre.update(next);
      else {
        dropFibre();
        fibre = createFibreView(next);
        fibreData = ref.tag;
      }
      fibreSection = data;
      return fibre.el;
    };
    if (
      prop?.layers?.length &&
      prop.layers.every((layer) => Number.isFinite(layer.thickness) && layer.thickness >= 0)
    ) {
      dropFibre();
      const palette = new Map<string, number>();
      const total = prop.layers.reduce((sum, layer) => sum + layer.thickness, 0);
      const format = (value) => ui.formatNumber(value, { digits, unit: u.length });
      const bands = prop.layers.map(({ material, thickness }, i) => {
        const id = String(material);
        if (!palette.has(id)) palette.set(id, (palette.size % 8) + 1);
        // Thin layers keep a visible sliver; thick ones carry their thickness as a label.
        return ui.h(
          "span",
          {
            title: "Layer " + (i + 1) + " · " + materialName(id) + " · " + format(thickness),
            style: {
              flexGrow: String(thickness),
              background: "var(--plot-" + palette.get(id) + ")",
            },
          },
          total > 0 && thickness / total >= 0.14 ? ui.h("small", null, format(thickness)) : null,
        );
      });
      wrap.append(
        ui.h(
          "div",
          { class: "insp-layered" },
          ui.h(
            "div",
            {
              class: "insp-layer-stack",
              role: "img",
              "aria-label": prop.layers.length + " layers, thickness " + format(total),
            },
            bands,
          ),
          ui.h(
            "div",
            { class: "insp-layer-legend" },
            ui.h("strong", null, prop.layers.length + " layers · " + format(total) + " thick"),
            [...palette].map(([tag, color]) =>
              ui.h(
                "div",
                { class: "insp-fibre-key" },
                ui.h("span", {
                  class: "insp-fibre-swatch",
                  style: { background: "var(--plot-" + color + ")" },
                }),
                ui.h("span", { class: "insp-fibre-name" }, materialName(tag)),
              ),
            ),
          ),
        ),
      );
      return wrap;
    }
    if (!fibrous) {
      // A model outline is real geometry: draw it. Without one, do not guess a shape.
      if (profile) wrap.append(view(null));
      else dropFibre();
      if (profile)
        wrap.append(
          tiles(
            [
              {
                label: "A",
                value: profileArea(profile),
                unit: L ? L + "²" : undefined,
                title: "Approximate area summed over the section patches",
              },
            ],
            Math.min(digits, 4),
          ),
        );
      wrap.append(
        prop ? paramTiles(prop, u, digits) : ui.h("div", { class: "insp-muted" }, "No details reported."),
      );
      return wrap;
    }
    const res = s.model.sections.get(ref.tag);
    if (!res) void app.loadSection(ref.tag);
    const note = (cls: string, text: string, title?: string) => {
      if (profile) wrap.append(view(null));
      else dropFibre();
      wrap.append(ui.h("div", { class: cls, title: title ?? null }, text));
      return wrap;
    };
    if (res?.unsupported) return note("insp-muted", "The fibre drawing is not available with this engine.");
    if (res?.status === "error" && !res.data)
      return note("insp-muted is-failed", "The section failed to load.", res.error);
    const data = res?.data ?? (fibreData === ref.tag ? fibreSection : null);
    const fibres = data?.fibers ?? [];
    if (!data) {
      if (profile) return note("insp-muted", "Loading fibres…");
      dropFibre();
      wrap.append(ui.h("div", { class: "insp-fibre-placeholder" }, "Loading section…"));
      return wrap;
    }
    if (!fibres.length) return note("insp-muted", "This section has no fibres to draw.");
    const st = fibreStats(fibres);
    wrap.append(
      view(data),
      tiles(
        [
          { label: "A", value: st.A, unit: L ? L + "²" : undefined, title: "Fibre area" },
          { label: "Iz", value: st.Iz, unit: L ? L + "⁴" : undefined, title: "About the centroidal z axis" },
          { label: "Iy", value: st.Iy, unit: L ? L + "⁴" : undefined, title: "About the centroidal y axis" },
        ],
        Math.min(digits, 4),
      ),
    );
    return wrap;
  }

  /** The element, section and loaded fibres the recorded stress-strain plot needs for a material. */
  function materialContext(s, ref: Ref, prop, detail): MaterialContext | null {
    const primary = s.selection?.primary;
    if (primary?.kind !== "element") return null;
    const elementTag = Number(primary.tag);
    const g = app.currentModel?.()?.geometry;
    const e = g?.elements[elementIndex(g).get(elementTag)];
    const sectionTags = new Set<string>();
    const addSection = (v) => {
      if (v != null && typeof v !== "object") sectionTags.add(String(v));
    };
    addSection(e?.profile);
    addSection(e?.section);
    addSection(detail?.section);
    for (const [key, value] of Object.entries(detail?.props ?? {}))
      if (/section/i.test(key)) (Array.isArray(value) ? value : [value]).forEach(addSection);
    const sectionFibres: MaterialContext["sectionFibres"] = [];
    for (const tag of sectionTags)
      for (const f of s.model.sections.get(tag)?.data?.fibers ?? [])
        if (Number.isFinite(f.y) && Number.isFinite(f.z))
          sectionFibres.push({ y: f.y, z: f.z, material: String(f.material) });
    return {
      elementTag,
      elementType: String(e?.type ?? ""),
      materialTag: ref.tag,
      materialType: String(prop?.type ?? "Material"),
      materialProp: prop,
      sectionTags: [...sectionTags],
      sectionFibres,
    };
  }

  function materialDetail(s, ref: Ref, prop, detail) {
    const wrap = ui.h("div", { class: "insp-detail" });
    if (!prop) {
      response.update(null);
      return (wrap.append(ui.h("div", { class: "insp-muted" }, "No details reported.")), wrap);
    }
    response.update(materialContext(s, ref, prop, detail));
    wrap.append(response.el, paramTiles(prop, s.view.units, s.view.digits));
    return wrap;
  }

  function chip(ref: Ref, prop, selected: boolean, onClick) {
    const meta =
      ref.group === "sections" && prop?.fiberCount != null
        ? ui.formatInt(prop.fiberCount) + " fibres"
        : ref.count > 1
          ? "×" + ref.count
          : null;
    const b = ui.h(
      onClick ? "button" : "span",
      onClick
        ? {
            type: "button",
            class: "insp-chip",
            onClick,
          }
        : { class: "insp-chip is-static" },
      ui.h("span", { class: "insp-chip-kind" }, GROUP_LABEL[ref.group]),
      ui.h("span", { class: "insp-chip-id" }, ref.tag),
      prop?.type ? ui.h("span", { class: "insp-chip-type" }, prop.type) : null,
      meta ? ui.h("span", { class: "insp-chip-meta" }, meta) : null,
    );
    const label =
      `${GROUP_LABEL[ref.group]} ${ref.tag}${prop?.type ? " · " + prop.type : ""}` +
      (ref.count > 1 ? ` · used at ${ref.count} integration points` : "");
    function setOpen(active: boolean) {
      if (onClick) {
        b.classList.toggle("is-open", active);
        b.setAttribute("aria-expanded", String(active));
      }
      ui.setTip(b, label + (!onClick ? "" : active ? " · click to hide" : " · click for details"));
    }
    setOpen(selected);
    return { el: b, setOpen };
  }

  function build(s, detail, raw: HTMLElement | null) {
    const props = detail?.props ?? {};
    const refs = references(props);
    for (const group of ["sections", "materials"] as const) {
      const tag = group === "sections" ? detail?.section : detail?.material;
      if (tag != null && !refs.some((r) => r.group === group))
        refs.push({ group, tag: String(tag), count: 1 });
    }
    const lookup = s.model.properties.data ?? {};
    const find = (r: Ref) => lookup[r.group]?.find((x) => String(x.tag) === r.tag);
    // Aggregators refer to a separate base section that owns the fibre geometry.
    for (const r of refs.filter((x) => x.group === "sections")) {
      const base = find(r)?.baseSection;
      if (base != null && !refs.some((x) => x.group === "sections" && x.tag === String(base)))
        refs.push({ group: "sections", tag: String(base), count: 1 });
    }
    // Materials a fibre section uses are part of the element too.
    for (const r of refs.filter((x) => x.group === "sections")) {
      const fibres = find(r)?.layers ?? s.model.sections.get(r.tag)?.data?.fibers ?? [];
      const seen = new Set(refs.filter((x) => x.group === "materials").map((x) => x.tag));
      for (const f of fibres) {
        const tag = String(f.material);
        if (seen.has(tag)) continue;
        seen.add(tag);
        refs.push({ group: "materials", tag, count: 1 });
      }
    }
    const profile = selectedProfile(app, s);
    if (profile?.materials)
      for (const m of profile.materials) {
        if (m == null || refs.some((x) => x.group === "materials" && x.tag === m)) continue;
        if (lookup.materials?.some((x) => String(x.tag) === m))
          refs.push({ group: "materials", tag: m, count: 1 });
      }
    const openable = refs.filter((r) => r.group !== "transforms");
    if (!userOpened || (open && !openable.some((r) => r.group + ":" + r.tag === open))) {
      // Default: the first section with fibres, else the first section, else the first material.
      const fib = openable.find((r) => r.group === "sections" && find(r)?.fiberCount != null);
      const pick = fib ?? openable.find((r) => r.group === "sections") ?? openable[0];
      open = pick ? pick.group + ":" + pick.tag : null;
      userOpened = false;
    }
    const parts = [];
    const facts: Tile[] = [];
    const integ = props.integration as { type?: string; points?: unknown[] } | undefined;
    if (integ && typeof integ === "object" && integ.type)
      facts.push({
        label: "Integration",
        value: integ.type + (Array.isArray(integ.points) ? " · " + integ.points.length : ""),
      });
    for (const k of ELEMENT_KEYS)
      if (typeof props[k] === "number")
        facts.push({ label: k, value: props[k], unit: unitOf(k, s.view.units), title: NAMES[k] ?? k });
    function detailView() {
      const r = openable.find((x) => x.group + ":" + x.tag === open);
      if (r?.group !== "materials") response.update(null);
      if (r?.group !== "sections") dropFibre();
      if (!r) return null;
      const current = app.getState();
      return r.group === "sections"
        ? sectionDetail(current, r, find(r))
        : materialDetail(current, r, find(r), detail);
    }
    if (refs.length) {
      // Swap only the requested detail. The trigger keeps focus, and the
      // scroll position stays anchored to the same row of controls.
      const chips = ui.h("div", { class: "insp-chips" });
      const buttons = refs.map((r) => {
        const id = r.group + ":" + r.tag;
        const action = r.group === "transforms" ? undefined : () => switchDetail(id);
        return { id, ...chip(r, find(r), id === open, action) };
      });
      function switchDetail(id: string) {
        open = open === id ? null : id;
        userOpened = true;
        for (const button of buttons) button.setOpen(button.id === open);
        const old = el.querySelector(":scope > .insp-detail");
        const next = detailView();
        if (!next) {
          old?.remove();
          return;
        }
        if (old) old.replaceWith(next);
        else chips.after(next);
        const body = el.closest<HTMLElement>(".insp-body");
        if (body) {
          const top = chips.getBoundingClientRect().top - body.getBoundingClientRect().top;
          const chart = next.querySelector(".insp-matresp-plot, .insp-fibre-canvas, .insp-fibre-placeholder");
          const bottom = (chart ?? next).getBoundingClientRect().bottom;
          if (bottom > body.getBoundingClientRect().bottom) body.scrollTop += Math.max(0, top - 4);
        }
      }
      chips.append(...buttons.map((b) => b.el));
      parts.push(chips);
    }
    parts.push(detailView());
    if (facts.length) parts.push(tiles(facts.slice(0, 6), s.view.digits));
    if (raw) {
      const d = ui.h(
        "details",
        { class: "insp-raw", open: rawOpen || null },
        ui.h("summary", null, "All engine fields"),
        raw,
      );
      d.addEventListener("toggle", () => {
        rawOpen = (d as HTMLDetailsElement).open;
      });
      parts.push(d);
    }
    return parts;
  }

  function update(s, detail, raw: HTMLElement | null) {
    const next = [
      detail,
      s.model.properties.data,
      s.model.sections,
      s.view.digits,
      s.view.units,
      raw ? raw.textContent : null,
    ];
    if (key && next.every((v, i) => v === key[i])) return;
    if (openedFor !== s.selection.primary?.tag) userOpened = false;
    openedFor = s.selection.primary?.tag;
    key = next;
    if (!detail) {
      response.update(null);
      dropFibre();
      el.replaceChildren();
      el.hidden = true;
      return;
    }
    el.hidden = false;
    // Keep the fibre canvas in the document while the card rebuilds, so it does not blank.
    const parts = build(s, detail, raw);
    el.replaceChildren(...parts.filter(Boolean));
  }

  return {
    el,
    update,
    setStale(stale: boolean) {
      el.classList.toggle("is-stale", stale);
    },
    destroy() {
      dropFibre();
      response.destroy();
      el.remove();
    },
  };
}
