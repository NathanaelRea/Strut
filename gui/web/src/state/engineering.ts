import type { Api, Cut, Diagram, Reference } from "../contract.js";
import { elementIndex, nodeIndex } from "./derived.js";
import { DOMAIN_INGEST_POLL_MS } from "../tuning.js";

/** Canonical local member diagram components and positive-face sign convention. */
export const DIAGRAM_COMPONENTS = ["N", "Vy", "Vz", "T", "My", "Mz"];
export const DIAGRAM_SIGN =
  "Positive-face section forces in local axes. The recorded i-end vector is negated.";

const AXES = [1, 2, 3].map((i) => `memberAxes.${i}`);
const EMPTY = [];
const forceForLive = (status) => status === "running";
const originReference: Reference = { mode: "origin", point: [0, 0, 0] };
const momentSeries = (axis) =>
  axis === 1
    ? [{ axis: "Mz", response: "X" }]
    : [
        { axis: "My", response: "X" },
        { axis: "Mx", response: "Y" },
      ];
const cutReference = (reference: Reference = { mode: "centroid", point: [0, 0, 0] }) => {
  const { mode, point } = reference;
  if (!["centroid", "origin", "point"].includes(mode) || point?.length !== 3 || !point.every(Number.isFinite))
    throw new TypeError("A reference needs a mode and three finite coordinates");
  return { mode, point: mode === "origin" ? [0, 0, 0] : [...point] };
};
const pickExtreme = (min, max) => (Math.abs(min) > Math.abs(max) ? min : max);
const memo = () => {
  let previous, value;
  return (keys, compute) => {
    if (!previous || previous.length !== keys.length || keys.some((key, i) => previous[i] !== key)) {
      previous = keys;
      value = compute();
    }
    return value;
  };
};

/** Optional engineering result resources. Cuts survive switching runs during the session. */
export const engineeringResources = () => ({
  interiors: new Map(),
  diagrams: new Map(),
  pairs: new Map(),
  pairHistories: new Map(),
  chosenPairs: new Map(),
  cuts: [],
  cutHistories: new Map(),
  storeys: new Map(),
  storeyEnvelopes: new Map(),
  storeyReference: undefined as Reference | undefined,
});

/** Engineering result selectors and explicit resource loaders. */
export function createEngineeringState(api: Api, { app, get, patch, read, geometry }, cache) {
  const run = (bucket, key, loader, force, version?, guard?) =>
    read("engineering", bucket, key, loader, force, undefined, version, guard);
  const selected = () => (get().selection.primary?.kind === "element" ? get().selection.primary.tag : null);
  const layout = (id) => get().fields.layouts.get(id)?.data;
  const envelope = (id) => get().fields.envelopes.get(id)?.data;
  const frame = () => app.getPlayhead().frame;
  const row = (id, at) => cache.get(id, at);
  const keyOf = (...values) => JSON.stringify(values);
  const memberMemo = memo(),
    scalarMemo = memo(),
    reactionMemo = memo(),
    detailMemo = memo();
  const envelopeResult = new WeakMap();
  // Frame counts and the force manifest can finish updating after cancellation.
  const storeySnapshot = () => {
    const { run, fields } = get();
    const forces = fields.manifest.data?.fields.find((f) => f.id === "elementForce");
    return keyOf(run.status, run.count, forces?.count);
  };
  const nodeOffsets = new WeakMap();
  const axesAt = (tag, layouts, rows) => {
    const axes = rows.map((data, i) => {
      const entity = layouts[i]?.byId.get(tag);
      return data && entity ? data.subarray(entity.offset, entity.offset + 3) : null;
    });
    return axes.every(Boolean) ? axes : null;
  };
  function resultField(id, at, compute) {
    const mode = get().view.resultMode,
      entities = layout(id);
    const data = mode === "envelope" ? envelope(id) : row(id, at);
    return compute(mode, entities, data);
  }
  function memberLength(g, tag) {
    const element = g.elements[elementIndex(g).get(tag)];
    if (element?.nodes.length !== 2) return 0;
    const indices = nodeIndex(g);
    const a = indices.get(element.nodes[0]) * 3,
      b = indices.get(element.nodes[1]) * 3;
    return Math.hypot(...[0, 1, 2].map((i) => g.coords[b + i] - g.coords[a + i]));
  }
  function endpointEnvelope(g, tag, ends) {
    const entity = ends?.layout.byId.get(tag);
    if (!entity || !ends.envelope) return null;
    const length = memberLength(g, tag),
      width = entity.width / 2;
    if (!length) return null;
    const { min, max, minFrames, maxFrames } = ends.envelope;
    const a = entity.offset,
      b = a + width;
    const components = entity.components.slice(0, width).map((name) => name.split(":").at(-1));
    return {
      tag,
      source: "end-force-envelope",
      coverage: ends.coverage,
      stations: [0, length],
      components,
      axes: ends.axes(tag),
      recordedComponents: [components, components],
      min: [Array.from(max.subarray(a, b), (v) => -v), Array.from(min.subarray(b, b + width))],
      max: [Array.from(min.subarray(a, b), (v) => -v), Array.from(max.subarray(b, b + width))],
      minFrames: [maxFrames.subarray(a, b), minFrames.subarray(b, b + width)],
      maxFrames: [minFrames.subarray(a, b), maxFrames.subarray(b, b + width)],
    };
  }
  function extrema(diagram) {
    const values = diagram.max ?? diagram.values;
    return diagram.components.map((component, index) => {
      let station = 0;
      for (let i = 1; i < values.length; i++) if (values[i][index] > values[station][index]) station = i;
      const critical = diagram.criticalExtrema?.[index]?.[1];
      if (critical && critical.value > values[station][index]) return { component, ...critical };
      return {
        component,
        station: diagram.stations[station],
        value: values[station][index],
        frame: diagram.maxFrames?.[station][index] ?? diagram.frame,
      };
    });
  }
  const diagramMemo = memo(),
    memberIndexMemo = memo();
  const interiorKey = (at) => (get().view.resultMode === "envelope" ? "envelope" : at);
  const suspended = () => app.screenField().source === "mode";

  function diagramExtreme(diagram, position, visit) {
    const arrays = diagram.values
      ? [["values", null]]
      : [
          ["min", "minFrames"],
          ["max", "maxFrames"],
        ];
    for (const [name, frames] of arrays) {
      diagram[name].forEach((values, i) =>
        visit(diagram.stations[i], values[position], diagram[frames]?.[i][position] ?? diagram.frame),
      );
    }
    for (const point of diagram.criticalExtrema?.[position] ?? []) {
      if (point) visit(point.station, point.value, point.frame);
    }
  }

  function diagramSamples(diagram, component, samples, output, lower, upper) {
    const { stations, min, max, values } = diagram;
    const length = stations.at(-1);
    let j = 0;
    for (let i = 0; i < samples; i++) {
      const x = (i * length) / (samples - 1);
      while (j + 1 < stations.length - 1 && stations[j + 1] <= x) j++;
      const t = (x - stations[j]) / (stations[j + 1] - stations[j]);
      const within = (rows) => rows[j][component] + t * (rows[j + 1][component] - rows[j][component]);
      if (values) output[i] = within(values);
      else {
        const lo = within(min),
          hi = within(max);
        lower[i] = lo;
        upper[i] = hi;
        output[i] = pickExtreme(lo, hi);
      }
    }
  }

  let cutId = 0;
  const actions = {
    /** Load layouts and exact rows (or all-step envelopes) needed by a viewport result. */
    async prepareField(id, at = frame()) {
      await app.loadFields();
      const [, data] = await Promise.all([
        app.loadFieldLayout(id),
        get().view.resultMode === "envelope" ? app.loadFieldEnvelope(id) : cache.ensure(id, at),
      ]);
      return data;
    },
    /** Prepare member force and local axes for the viewport. */
    async prepareMemberForces(at = frame()) {
      await app.loadFields();
      const names = AXES.filter((id) => get().fields.manifest.data?.fields.some((item) => item.id === id));
      const key = interiorKey(at);
      const envelope = key === "envelope";
      const interiors =
        api.memberInteriors &&
        run(
          "interiors",
          key,
          async (id) => {
            const data = await api.memberInteriors(id, at, envelope);
            return data;
          },
          envelope && forceForLive(get().run.status),
        );
      await Promise.all([
        interiors,
        actions.prepareField("memberForce", at),
        ...names.map(async (id) => {
          await app.loadFieldLayout(id);
          await cache.ensure(id, get().view.resultMode === "envelope" ? get().run.firstFrame : at);
        }),
      ]);
    },
    /** Stable local nodal end vectors and axes for visible line diagram rendering. Use layout offsets. */
    memberEndForces(at = frame()) {
      if (suspended()) return null;
      const mode = get().view.resultMode,
        axisFrame = mode === "envelope" ? get().run.firstFrame : at;
      const axisRows = AXES.map((id) => row(id, axisFrame)),
        axisLayouts = AXES.map(layout);
      return resultField("memberForce", at, (kind, entities, data) =>
        memberMemo([kind, entities, data, ...axisRows, ...axisLayouts], () =>
          entities && data
            ? {
                mode: kind,
                layout: entities,
                values: kind === "step" ? data : null,
                envelope: kind === "envelope" ? data : null,
                components: DIAGRAM_COMPONENTS,
                axes: (tag) => axesAt(tag, axisLayouts, axisRows),
                coverage: app.fieldCoverage("memberForce", kind === "envelope"),
                signConvention: DIAGRAM_SIGN,
              }
            : null,
        ),
      );
    },
    /** End vectors and sparse sampled interiors for visible line members. */
    memberDiagramField(component, at = frame()) {
      if (suspended()) return null;
      const ends = actions.memberEndForces(at),
        g = geometry();
      if (!ends || !g) return null;
      const prepared = get().engineering.interiors.get(interiorKey(at));
      if (api.memberInteriors && (!prepared || prepared.status === "loading")) return null;
      const details = prepared?.data;
      const { hiddenElements, hiddenTypes, isolatedElements } = get().view;
      const index = memberIndexMemo(
        [g, ends.layout, component, hiddenElements, hiddenTypes, isolatedElements],
        () => {
          const offsets = [],
            rights = [],
            tags = [],
            lengths = [];
          for (const item of g.elements) {
            const tag = item.id,
              entity = ends.layout.byId.get(tag);
            if (
              !entity ||
              item.nodes.length !== 2 ||
              hiddenElements.has(tag) ||
              hiddenTypes[item.type] ||
              (isolatedElements.size && !isolatedElements.has(tag))
            )
              continue;
            const slot = entity.components.indexOf(`i:${component}`);
            if (slot < 0) continue;
            tags.push(tag);
            lengths.push(memberLength(g, tag));
            offsets.push(entity.offset + slot);
            rights.push(entity.offset + slot + entity.width / 2);
          }
          return {
            tags: Int32Array.from(tags),
            lengths: Float64Array.from(lengths),
            offsets: Int32Array.from(offsets),
            rights: Int32Array.from(rights),
            byTag: new Set(tags),
          };
        },
      );
      return diagramMemo([ends, details, index, at], () => {
        let peak = null;
        const members = [],
          samples = 21,
          sampled = [];
        const fallback = details?._defaultInterior ?? "interpolated";
        const interiors = Object.create(null);
        const interior = new Proxy(interiors, {
          get: (target, tag) =>
            target[tag] ?? (typeof tag === "string" && index.byTag.has(Number(tag)) ? fallback : undefined),
        });
        const { tags, lengths, offsets, rights, byTag } = index;
        const { values, envelope } = ends;
        let peakValue = -1,
          peakTag,
          peakStation,
          peakFrame;
        for (let i = 0; i < tags.length; i++) {
          const a = offsets[i],
            b = rights[i];
          if (values) {
            if (Math.abs(values[a]) > peakValue) {
              peakValue = Math.abs(values[a]);
              peakTag = tags[i];
              peakStation = 0;
              peakFrame = at;
              peak = -values[a];
            }
            if (Math.abs(values[b]) > peakValue) {
              peakValue = Math.abs(values[b]);
              peakTag = tags[i];
              peakStation = lengths[i];
              peakFrame = at;
              peak = values[b];
            }
          } else {
            const leftMax = Math.abs(envelope.max[a]) >= Math.abs(envelope.min[a]);
            const rightMax = Math.abs(envelope.max[b]) >= Math.abs(envelope.min[b]);
            const left = -(leftMax ? envelope.max[a] : envelope.min[a]);
            const right = rightMax ? envelope.max[b] : envelope.min[b];
            if (Math.abs(left) > peakValue) {
              peakValue = Math.abs(left);
              peakTag = tags[i];
              peakStation = 0;
              peakFrame = (leftMax ? envelope.maxFrames : envelope.minFrames)[a];
              peak = left;
            }
            if (Math.abs(right) > peakValue) {
              peakValue = Math.abs(right);
              peakTag = tags[i];
              peakStation = lengths[i];
              peakFrame = (rightMax ? envelope.maxFrames : envelope.minFrames)[b];
              peak = right;
            }
          }
        }
        for (const [id, diagram] of Object.entries<Diagram | string>(details ?? {})) {
          const tag = Number(id);
          if (!byTag.has(tag) || !diagram || typeof diagram === "string") continue;
          const i = diagram.components.indexOf(component);
          if (i < 0) continue;
          interiors[tag] = diagram.interior;
          diagramExtreme(diagram, i, (station, value, frame) => {
            if (Math.abs(value) > peakValue) {
              peakValue = Math.abs(value);
              peakTag = tag;
              peakStation = station;
              peakFrame = frame;
              peak = value;
            }
          });
          if (diagram.stations.length < 3) continue;
          if (
            diagram.interior === "recorded" &&
            !diagram.recordedComponents.slice(1, -1).some((names) => names.includes(component))
          )
            continue;
          const values = new Float32Array(samples);
          const min = envelope ? new Float32Array(samples) : null,
            max = envelope ? new Float32Array(samples) : null;
          diagramSamples(diagram, i, samples, values, min, max);
          const a = values[0],
            b = values[samples - 1],
            tolerance = 1e-6 * Math.max(1, Math.abs(a), Math.abs(b));
          function chord(row) {
            const a = row[0],
              b = row[samples - 1];
            return row.every((value, j) => Math.abs(value - a - ((b - a) * j) / (samples - 1)) <= tolerance);
          }
          if (envelope ? chord(min) && chord(max) : chord(values)) continue;
          members.push(tag);
          sampled.push({ values, min, max });
        }
        const valuesOut = new Float32Array(members.length * samples);
        const curved: {
          members: Int32Array;
          samples: number;
          values: Float32Array;
          min?: Float32Array;
          max?: Float32Array;
        } = { members: Int32Array.from(members), samples, values: valuesOut };
        if (envelope) {
          curved.min = new Float32Array(valuesOut.length);
          curved.max = new Float32Array(valuesOut.length);
        }
        sampled.forEach(({ values, min, max }, i) => {
          const start = i * samples;
          valuesOut.set(values, start);
          if (envelope) {
            curved.min.set(min, start);
            curved.max.set(max, start);
          }
        });
        return {
          ends,
          coverage:
            ends.mode === "envelope" && members.length
              ? app.fieldCoverage("memberForce", false)
              : ends.coverage,
          curved,
          interior,
          interiorFor: (tag) => interior[tag] ?? "interpolated",
          peak:
            peak == null ? null : { member: peakTag, station: peakStation, value: peak, frame: peakFrame },
        };
      });
    },
    /** Stable per-support force/moment data in layout order for the chosen result mode. */
    supportReactions(at = frame()) {
      if (suspended()) return null;
      return resultField("supportReaction", at, (mode, entities, data) =>
        reactionMemo([mode, entities, data], () =>
          entities && data
            ? {
                mode,
                layout: entities,
                values: mode === "step" ? data : null,
                envelope: mode === "envelope" ? data : null,
                coverage: app.fieldCoverage("supportReaction", mode === "envelope"),
              }
            : null,
        ),
      );
    },
    /** Set the captured field and component used for element contouring. */
    setElementScalar(field, component) {
      app.setView({ elementScalar: { field, component } });
    },
    /** Stable indexed scalar view. Read by element tag without copying the full result row. */
    elementScalar(at = frame()) {
      if (suspended()) return null;
      const { field, component } = get().view.elementScalar;
      return resultField(field, at, (mode, entities, data) =>
        scalarMemo([mode, entities, data, field, component], () => {
          if (!entities || !data) return null;
          function value(tag) {
            const entity = entities.byId.get(tag);
            if (!entity) return null;
            const index = typeof component === "number" ? component : entity.components.indexOf(component);
            if (index < 0 || index >= entity.width) return null;
            const offset = entity.offset + index;
            return mode === "step" ? data[offset] : pickExtreme(data.min[offset], data.max[offset]);
          }
          return {
            field,
            component,
            mode,
            layout: entities,
            value,
            coverage: app.fieldCoverage(field, mode === "envelope"),
          };
        }),
      );
    },
    /** Prepare cached end, section, integration-point, and axis rows for a member diagram. */
    async prepareMemberDetail(at = frame()) {
      await app.loadFields();
      const names =
        get()
          .fields.manifest.data?.fields.map(({ id }) => id)
          .filter(
            (id) =>
              id === "memberForce" ||
              id === "integrationPoints" ||
              AXES.includes(id) ||
              id.startsWith("sectionForce."),
          ) ?? EMPTY;
      if (get().view.resultMode === "envelope") {
        const result = await actions.loadMemberDiagram(selected(), at, true);
        if (!result?.data) await actions.prepareMemberForces(at);
        return result;
      }
      void actions.loadMemberDiagram(selected(), at, false, forceForLive(get().run.status));
      await Promise.all(
        names.map(async (id) => {
          await app.loadFieldLayout(id);
          await cache.ensure(id, at);
          cache.prefetch(id, at);
        }),
      );
    },
    /** Load a member diagram fallback or history envelope into engineering.diagrams. */
    loadMemberDiagram(
      tag = selected(),
      at = frame(),
      isEnvelope = get().view.resultMode === "envelope",
      force?: boolean,
    ) {
      if (tag == null) return;
      return run(
        "diagrams",
        keyOf(tag, isEnvelope ? "envelope" : at),
        (id) => api.memberDiagram(id, tag, at, isEnvelope),
        force,
      );
    },
    /** Selected member diagram in current mode, with stations, axes, sign and component maxima. */
    memberDetail(at = frame()) {
      if (suspended()) return null;
      const tag = selected(),
        g = geometry(),
        mode = get().view.resultMode;
      if (tag == null || !g) return null;
      const prepared = get().engineering.interiors.get(interiorKey(at))?.data;
      const shared = prepared?.[tag];
      const knownUnloaded = !shared && prepared?._defaultInterior === "equilibrium";
      const fallback =
        shared ?? get().engineering.diagrams.get(keyOf(tag, mode === "envelope" ? "envelope" : at))?.data;
      const ends = actions.memberEndForces(at);
      if (mode === "envelope")
        return detailMemo([mode, fallback, ends, g, tag, knownUnloaded], () => {
          const diagram = fallback ?? endpointEnvelope(g, tag, ends);
          return diagram
            ? {
                tag,
                interior: knownUnloaded ? "equilibrium" : "interpolated",
                memberLoads: knownUnloaded ? false : null,
                ...diagram,
                maxima: extrema(diagram),
                signConvention: DIAGRAM_SIGN,
              }
            : null;
        });
      const entity = ends?.layout.byId.get(tag);
      const points = layout("integrationPoints")?.byId.get(tag),
        distances = points ? row("integrationPoints", at) : null;
      const sections = [];
      if (distances)
        for (let point = 1; point <= points.width; point++) {
          const name = `sectionForce.${point}`,
            entry = layout(name)?.byId.get(tag);
          if (entry) sections.push([entry, row(name, at)]);
        }
      return detailMemo([mode, tag, g, fallback, ends, distances, knownUnloaded, ...sections.flat()], () => {
        if (fallback)
          return {
            tag,
            interior: "interpolated",
            memberLoads: null,
            ...fallback,
            maxima: extrema(fallback),
            signConvention: DIAGRAM_SIGN,
          };
        if (!entity) return null;
        const length = memberLength(g, tag),
          width = entity.width / 2;
        if (!length) return null;
        const components = entity.components.slice(0, width).map((name) => name.split(":").at(-1));
        const left = Array.from(
          (ends.values as Float32Array).subarray(entity.offset, entity.offset + width),
          (value) => -value,
        );
        const right = Array.from(
          (ends.values as Float32Array).subarray(entity.offset + width, entity.offset + 2 * width),
        );
        const stations = [0],
          values = [left],
          recordedComponents = [components];
        const interior = sections
          .map(([entry, data]) => ({ entry, data, station: distances[points.offset + entry.point - 1] }))
          .filter(({ data, station }) => data && station > 1e-6 && station < length - 1e-6)
          .sort((a, b) => a.station - b.station);
        for (const { entry, data, station } of interior) {
          const sectionIndex = (component) =>
            entry.components.indexOf(component === "N" && entry.components.includes("P") ? "P" : component);
          const recorded = components.filter((component) => sectionIndex(component) >= 0);
          stations.push(station);
          values.push(
            components.map((component, i) => {
              const index = sectionIndex(component);
              return index >= 0
                ? data[entry.offset + index]
                : left[i] + ((right[i] - left[i]) * station) / length;
            }),
          );
          recordedComponents.push(recorded);
        }
        stations.push(length);
        values.push(right);
        recordedComponents.push(components);
        const diagram = {
          tag,
          interior: stations.length > 2 ? "recorded" : knownUnloaded ? "equilibrium" : "interpolated",
          memberLoads: knownUnloaded ? false : null,
          source: stations.length > 2 ? "section-forces" : "linear-end-forces",
          stations,
          values,
          recordedComponents,
          components,
          coverage: ends.coverage,
          axes: ends.axes(tag),
          frame: at,
          signConvention: DIAGRAM_SIGN,
        };
        return { ...diagram, maxima: extrema(diagram) };
      });
    },
    /** Load available section, fibre, spring and truss pairs for the chosen element. */
    loadResponsePairs(tag = selected(), force?: boolean) {
      if (tag != null) return run("pairs", tag, (id) => api.responsePairs(id, tag), force);
    },
    /** Read the selected element's pair list resource. */
    responsePairs: (tag = selected()) => (suspended() ? null : get().engineering.pairs.get(tag)),
    /** Store the chosen zero-based response pair index for this element. */
    chooseResponsePair(index, tag = selected()) {
      if (tag != null)
        patch("engineering", { chosenPairs: new Map(get().engineering.chosenPairs).set(tag, index) });
    },
    /** Return the chosen pair index, defaulting to the first available pair. */
    chosenResponsePair: (tag = selected()) => get().engineering.chosenPairs.get(tag) ?? 0,
    /** Load the complete pair history into typed arrays keyed by element and pair index. */
    loadPairHistory(tag = selected(), index = actions.chosenResponsePair(tag), force?: boolean) {
      if (tag == null) return;
      return run(
        "pairHistories",
        keyOf(tag, index),
        async (id, firstFrame) => {
          const pages = [];
          let from = firstFrame,
            total = 0;
          for (;;) {
            const page = await api.pairHistory(id, tag, index, from, 10000);
            pages.push(page);
            total += page.frames.length;
            if (page.frames.length < 10000 || page.next <= from) break;
            from = page.next;
          }
          const values = {
            ...pages[0],
            frames: new Uint32Array(total),
            times: new Float64Array(total),
            x: new Float32Array(total),
            y: new Float32Array(total),
          };
          let offset = 0;
          for (const page of pages) {
            for (const name of ["frames", "times", "x", "y"]) values[name].set(page[name], offset);
            offset += page.frames.length;
            values.next = page.next;
          }
          return values;
        },
        force,
      );
    },
    /** Read the chosen X-Y history resource. Locate its cursor by global frame via responseCursor. */
    responseHistory: (tag = selected(), index = actions.chosenResponsePair(tag)) =>
      suspended() ? null : get().engineering.pairHistories.get(keyOf(tag, index)),
    /** Binary-search the exact sample index for the playhead, or return -1 if unsampled. */
    responseCursor(at = frame()) {
      if (suspended()) return null;
      const frames = actions.responseHistory()?.data?.frames;
      let lo = 0,
        hi = frames?.length ?? 0;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (frames[mid] < at) lo = mid + 1;
        else hi = mid;
      }
      return frames?.[lo] === at ? lo : -1;
    },
    /** Fibre positions at a captured section. Load fiberStressStrain.P layout first. */
    elementFibers: (point = 1, tag = selected()) =>
      suspended() ? null : (layout(`fiberStressStrain.${point}`)?.byId.get(tag)?.fibers ?? EMPTY),
    /** Save a cut for the current script using the transport definition or {level,group}. */
    addCut(name: string, definition: Cut) {
      const id = `cut-${++cutId}`;
      const cut = {
        id,
        name: name?.trim() || `Cut ${cutId}`,
        definition: {
          ...definition,
          reference: cutReference(
            definition.reference ??
              (definition.about ? { mode: "point", point: definition.about } : undefined),
          ),
        },
        path: get().run.path ?? get().script?.path,
      };
      patch("engineering", { cuts: [...get().engineering.cuts, cut] });
      return cut;
    },
    /** Save the selected elements' resultant. An existing node selection limits the summation. */
    addCutFromSelection(name?: string) {
      const { elements, nodes } = get().selection;
      if (!elements.size) return null;
      const connectivity = nodes.size
        ? nodes
        : new Set(
            (geometry()?.elements ?? EMPTY)
              .filter((item) => elements.has(item.id))
              .flatMap((item) => item.nodes),
          );
      return actions.addCut(name ?? "Selected element forces", {
        elements: [...elements],
        nodes: [...connectivity],
      });
    },
    /** Rename a saved cut. */
    renameCut(id, name) {
      if (name?.trim())
        patch("engineering", {
          cuts: get().engineering.cuts.map((cut) => (cut.id === id ? { ...cut, name: name.trim() } : cut)),
        });
    },
    /** Remove a saved cut and its loaded history. */
    removeCut(id) {
      const histories = new Map(get().engineering.cutHistories);
      histories.delete(id);
      patch("engineering", {
        cuts: get().engineering.cuts.filter((cut) => cut.id !== id),
        cutHistories: histories,
      });
    },
    /** Change the datum and invalidate any evaluated history. */
    setCutReference(id, reference) {
      const cutHistories = new Map(get().engineering.cutHistories);
      cutHistories.delete(id);
      patch("engineering", {
        cutHistories,
        cuts: get().engineering.cuts.map((cut) =>
          cut.id === id
            ? {
                ...cut,
                definition: { ...cut.definition, reference: cutReference(reference) },
                datumRevision: (cut.datumRevision ?? 0) + 1,
              }
            : cut,
        ),
      });
      return actions.loadCut(id, true);
    },
    /** Shared cut history, indexed frame samples and component extremes. */
    cutResultant(id) {
      if (suspended()) return null;
      const cut = get().engineering.cuts.find((item) => item.id === id);
      const result = get().engineering.cutHistories.get(id);
      return cut
        ? {
            ...result,
            ...result?.data,
            reference: result?.data?.reference ?? cut.definition.reference,
            value: result?.data?.valueAt(frame()) ?? null,
          }
        : null;
    },
    /** Read or update the profile datum. */
    storeyDatum: () => get().engineering.storeyReference ?? originReference,
    setStoreyDatum(reference) {
      patch("engineering", {
        storeyReference: cutReference(reference),
        storeys: new Map(),
        storeyEnvelopes: new Map(),
      });
    },
    /** Load and page a saved cut. Rows retain global frames even when analysis time reverses. */
    loadCut(id: string, force?: boolean) {
      const cut = get().engineering.cuts.find((item) => item.id === id);
      if (!cut || cut.path !== get().run.path) return;
      const current = () =>
        get().engineering.cuts.find((item) => item.id === id)?.datumRevision === cut.datumRevision &&
        get().engineering.cuts.some((item) => item.id === id);
      return run(
        "cutHistories",
        id,
        async (runId) => {
          const { level, ...definition } = cut.definition;
          if (level != null) {
            definition.coordinate = app.levels().find((item) => item.id === level)?.z;
            definition.axis = get().organization.metadata.data?.verticalAxis;
            if (definition.coordinate == null) throw new Error("Cut level is unavailable");
          }
          const group = app.groups().find((item) => item.id === definition.group);
          if (group?.kind === "session" && definition.plane) {
            const scope = app.groupMembership(group).elementSet;
            const elements = definition.plane.elements?.filter((tag) => scope.has(tag)) ?? [...scope];
            if (!elements.length) throw new Error("The selected group contains no elements");
            delete definition.group;
            definition.plane = { ...definition.plane, elements };
          } else if (group?.kind === "session") {
            const g = geometry(),
              membership = app.groupMembership(group),
              axis = definition.axis ?? get().organization.metadata.data?.verticalAxis ?? 2;
            const tolerance = definition.tolerance ?? 1e-6,
              z = definition.coordinate;
            if (!g || !Number.isFinite(z)) throw new Error("Cut plane is unavailable");
            if (!nodeOffsets.has(g)) nodeOffsets.set(g, new Map(g.nodeIds.map((tag, i) => [tag, 3 * i])));
            const offsets = nodeOffsets.get(g),
              nodes = new Set(),
              elements = [];
            for (const item of g.elements) {
              if (!membership.elementSet.has(item.id)) continue;
              const heights = item.nodes.map((tag) => g.coords[offsets.get(tag) + axis]);
              if (Math.max(...heights) <= z + tolerance || Math.min(...heights) > z + tolerance) continue;
              if (Math.min(...heights) < z - tolerance)
                throw new Error(`Plane cuts through the interior of element ${item.id}`);
              elements.push(item.id);
              item.nodes.forEach((tag, i) => {
                if (Math.abs(heights[i] - z) <= tolerance) nodes.add(tag);
              });
            }
            delete definition.group;
            definition.elements = elements;
            definition.nodes = [...nodes];
          }
          let from = 0,
            result;
          const rows = [];
          for (;;) {
            result = await api.sectionCut(runId, { ...definition, from, count: 10000 });
            rows.push(...result.rows);
            if (result.rows.length < 10000 || result.next <= from) break;
            from = result.next;
          }
          const reference = result.reference ?? { ...definition.reference, point: result.about };
          const byFrame = new Map(rows.map((item) => [item.frame, item]));
          const extremes = Object.fromEntries(
            ["Fx", "Fy", "Fz", "Mx", "My", "Mz"].map((key, i) => {
              const field = i < 3 ? "force" : "moment",
                axis = i % 3;
              let min = null,
                max = null;
              for (const item of rows) {
                const value = item[field][axis];
                if (!min || value < min.value) min = { value, frame: item.frame };
                if (!max || value > max.value) max = { value, frame: item.frame };
              }
              return [key, { min, max }];
            }),
          );
          return {
            ...result,
            dependencies: result.dependencies ?? ["elementForce"],
            reference,
            datum: reference,
            rows,
            history: rows,
            extremes,
            valueAt: (index) => byFrame.get(index) ?? null,
          };
        },
        force,
        cut.datumRevision,
        current,
      ).then((result) => {
        const reference = result.data?.reference;
        if (
          reference?.mode === "centroid" &&
          current() &&
          get().engineering.cutHistories.get(id) === result &&
          cut.definition.reference.point.some((value, i) => value !== reference.point[i])
        ) {
          patch("engineering", {
            cuts: get().engineering.cuts.map((item) =>
              item.id === id ? { ...item, definition: { ...item.definition, reference } } : item,
            ),
          });
        }
        return result;
      });
    },
    /** Load one storey profile or all-frame extrema for this group. */
    loadStoreyProfile(at = frame(), group?: string, force?: boolean) {
      const reference = actions.storeyDatum();
      return run(
        "storeys",
        keyOf(at, group, reference),
        async (id) => {
          const result = await api.storeyProfile(id, at, group, reference);
          return enrichStoreys(result, at, app, get, geometry());
        },
        force,
      );
    },
    /** Storey profile resource for an explicitly loaded frame and optional group. */
    storeyProfile: (at = frame(), group?: string) =>
      suspended() ? null : get().engineering.storeys.get(keyOf(at, group, actions.storeyDatum())),
    /** Load per-level retained-history min/max values and their global frames. */
    async loadStoreyEnvelope(group?: string, force?: boolean) {
      const reference = actions.storeyDatum(),
        snapshot = storeySnapshot(),
        current = () => storeySnapshot() === snapshot,
        key = keyOf(group, reference, snapshot);
      const loaded = await run(
        "storeyEnvelopes",
        key,
        async (id, firstFrame) => {
          const domain = () =>
            current() &&
            get().run.id === id &&
            get().run.firstFrame === firstFrame &&
            actions.storeyDatum() === reference;
          for (;;) {
            const progress = await api.storeyEnvelope(id, group, reference);
            if (progress.error) throw new Error(progress.error);
            if (progress.ready || !domain())
              return {
                ...progress,
                momentSeries: momentSeries(
                  progress.verticalAxis ?? get().organization.metadata.data?.verticalAxis,
                ),
              };
            const pending = get().engineering.storeyEnvelopes.get(key);
            patch("engineering", {
              storeyEnvelopes: new Map(get().engineering.storeyEnvelopes).set(key, {
                ...pending,
                data: progress,
                ready: false,
                done: progress.done,
                total: progress.total,
              }),
            });
            await new Promise((resolve) => setTimeout(resolve, DOMAIN_INGEST_POLL_MS));
            if (!domain()) return progress;
          }
        },
        force,
        snapshot,
        current,
      );
      return loaded;
    },
    /** Read the storey envelope resource for a group and its readiness. */
    storeyEnvelope(group?: string) {
      if (suspended()) return null;
      const result = get().engineering.storeyEnvelopes.get(
        keyOf(group, actions.storeyDatum(), storeySnapshot()),
      );
      if (!result) return result;
      if (!envelopeResult.has(result))
        envelopeResult.set(result, {
          ...result,
          ready: result.data?.ready ?? false,
          done: result.data?.done ?? 0,
          total: result.data?.total ?? 0,
          availability: result.data?.availability,
        });
      return envelopeResult.get(result);
    },
    /** Read current step or envelope profile according to view.resultMode. */
    storeyResult(at = frame(), group?: string) {
      if (suspended()) return null;
      return get().view.resultMode === "envelope"
        ? actions.storeyEnvelope(group)
        : actions.storeyProfile(at, group);
    },
    /** Input motion when the run metadata carries it. */
    inputMotion: () => (suspended() ? null : (get().organization.metadata.data?.inputMotion ?? null)),
  };
  return actions;
}

const levelIndices = new WeakMap();

async function enrichStoreys(profile, frame, app, get, geometry) {
  const levels = app.levels(),
    axis = get().organization.metadata.data?.verticalAxis ?? profile.verticalAxis ?? 2;
  const moment = momentSeries(axis);
  if (profile.rows.every((row) => Object.hasOwn(row, "displacement") && Object.hasOwn(row, "localDrift")))
    return { ...profile, momentSeries: moment };
  if (!geometry || !levels.length) return { ...profile, momentSeries: moment };
  const data = await app.frameCache.ensure(frame);
  if (!data) return { ...profile, momentSeries: moment };
  let indexed = levelIndices.get(geometry);
  if (indexed?.levels !== levels || indexed?.axis !== axis) {
    const offsets = nodeIndex(geometry);
    const ordered = [...levels].sort((a, b) => a.z - b.z);
    const membership = new Map(),
      indices = new Map(),
      pairs = new Map();
    for (const [i, level] of ordered.entries()) {
      const nodes = [];
      for (const tag of app.groupMembership(level).nodes) {
        const offset = 3 * offsets.get(tag);
        if (!Number.isInteger(offset)) continue;
        membership.set(tag, i);
        nodes.push(offset);
      }
      indices.set(level.id, nodes);
    }
    for (const member of geometry.elements) {
      if (member.nodes.length !== 2) continue;
      let [lo, hi] = member.nodes;
      if (membership.get(lo) > membership.get(hi)) [lo, hi] = [hi, lo];
      const floor = membership.get(hi);
      if (!Number.isInteger(floor) || floor !== membership.get(lo) + 1) continue;
      const a = 3 * offsets.get(lo),
        b = 3 * offsets.get(hi);
      if (
        [0, 1, 2].some((i) => i !== axis && Math.abs(geometry.coords[a + i] - geometry.coords[b + i]) > 1e-6)
      )
        continue;
      const key = ordered[floor].id;
      const group = pairs.get(key) ?? [];
      group.push({ a, b, nodes: [lo, hi] });
      pairs.set(key, group);
    }
    indexed = { levels, axis, indices, pairs };
    levelIndices.set(geometry, indexed);
  }
  let previous;
  const rows = profile.rows.map((row) => {
    const nodes = indexed.indices.get(row.level) ?? EMPTY;
    const displacement =
      row.displacement ??
      (nodes.length
        ? [0, 1, 2].map((i) => nodes.reduce((sum, offset) => sum + data[offset + i], 0) / nodes.length)
        : null);
    const height = previous ? row.z - previous.z : 0;
    const meanDrift =
      row.meanDrift ??
      row.drift ??
      (displacement && previous?.displacement && height > 0
        ? displacement.map((value, i) => (i === axis ? 0 : (value - previous.displacement[i]) / height))
        : null);
    const pairs = indexed.pairs.get(row.level);
    let { localDrift = null, localDriftNodes = null } = row;
    if (!Object.hasOwn(row, "localDrift") && height > 0 && pairs?.length) {
      localDrift = [0, 0, 0];
      localDriftNodes = [null, null, null];
      for (const { a, b, nodes } of pairs)
        for (let i = 0; i < 3; i++) {
          if (i === axis) continue;
          const value = (data[b + i] - data[a + i]) / height;
          if (localDriftNodes[i] && Math.abs(value) <= Math.abs(localDrift[i])) continue;
          localDrift[i] = value;
          localDriftNodes[i] = nodes;
        }
    }
    return (previous = {
      ...row,
      shear: row.shear ?? row.force,
      overturningMoment: row.overturningMoment ?? row.moment,
      displacement,
      drift: meanDrift,
      meanDrift,
      localDrift,
      localDriftNodes,
    });
  });
  return {
    ...profile,
    momentSeries: moment,
    rows,
    driftDefinition: "Drift of mean level displacement",
    localDriftDefinition:
      "Largest absolute horizontal drift between vertical member end nodes, signed per axis",
    verticalAxis: axis,
  };
}
