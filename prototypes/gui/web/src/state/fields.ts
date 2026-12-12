import type {
  Api,
  CaptureOption,
  Coverage,
  Entity,
  FieldAvailability,
  FieldEnvelope,
  FrameData,
} from "../contract.js";
import type { Resource, ResourceFactory } from "./app.js";
import { elementIndex } from "./derived.js";

const labels = {
  nodeDisplacement: "Node displacement",
  nodeRotation: "Node rotation",
  nodeVelocity: "Node velocity",
  nodeAcceleration: "Node acceleration",
  supportReaction: "Support reactions",
  elementForce: "Global element nodal forces",
  memberForce: "Local member end forces",
  memberAxes: "Member axes",
  integrationPoints: "Integration point locations",
  sectionForce: "Section forces",
  sectionDeformation: "Section deformations",
  fiberStressStrain: "Fibre stress and strain",
  axialForce: "Truss axial force",
  axialDeformation: "Truss elongation",
  materialStressStrain: "Truss material stress and strain",
  springForce: "Spring basic force",
  springDeformation: "Spring deformation",
  shellStress: "Shell stress resultants",
  shellStrain: "Shell generalized strains",
  quadStress: "Quad stresses",
  quadStrain: "Quad strains",
};

/** Run-domain resources and bounded LRU of typed result rows. Ordinals never escape as frame addresses. */
export function createFieldState(api: Api, context, budget: number) {
  const { get, patch, read, resource } = context;
  budget = Math.max(0, budget);
  const frames = new Map<string, FrameData>(),
    pending = new Map<string, Promise<FrameData | null>>(),
    listeners = new Set<() => void>();
  let bytes = 0,
    generation = 0;
  const notify = () => {
    for (const listener of listeners) listener();
  };
  const key = (field, frame) => JSON.stringify([field, frame]);
  const field = (name) => get().fields.manifest.data?.fields.find(({ id }) => id === name);
  const load = (bucket, id, loader, force) => read("fields", bucket, id, loader, force);
  const cache = {
    /** Resident byte cap. A row larger than the cap can be read without being retained. */
    budget,
    /** Return the cached Float32Array for this field and global frame, or null. */
    get(name: string, frame: number) {
      if (context.app.resultSuspension()) return null;
      const address = key(name, frame),
        row = frames.get(address);
      if (!row) return null;
      frames.delete(address);
      frames.set(address, row);
      return row;
    },
    /** Fetch an exact global frame. Unsampled or discarded frames resolve to null. */
    async ensure(name: string, frame: number) {
      if (context.app.resultSuspension()) return null;
      const address = key(name, frame);
      const cached = cache.get(name, frame);
      if (cached) return cached;
      if (pending.has(address)) return pending.get(address);
      const { run, fields } = get(),
        info = field(name),
        epoch = generation;
      if (!run.id || !info || fields.manifest.data.firstFrame !== run.firstFrame) return null;
      const step = frame - run.firstFrame,
        interval = info.option.interval;
      const ordinal = step / interval;
      if (step < 0 || !Number.isInteger(ordinal) || ordinal >= info.count) return null;
      const task = Promise.all([
        api.fieldIndex(run.id, name, ordinal, 1),
        api.fieldData(run.id, name, ordinal, 1),
      ])
        .then(
          ([index, data]) => {
            if (epoch !== generation || index.steps[0] !== step || !data.count) return null;
            if (data.byteLength <= budget) {
              while (bytes + data.byteLength > budget) {
                const oldest = frames.keys().next().value;
                bytes -= frames.get(oldest).byteLength;
                frames.delete(oldest);
              }
              frames.set(address, data);
              bytes += data.byteLength;
              notify();
            }
            return data;
          },
          () => null,
        )
        .finally(() => {
          if (pending.get(address) === task) pending.delete(address);
        });
      pending.set(address, task);
      return task;
    },
    /** Warm the current sampled frame and its neighbor in the requested direction. */
    prefetch(name: string, frame: number, direction = 1) {
      const interval = field(name)?.option.interval;
      if (!interval) return;
      const first = get().run.firstFrame;
      const nearest = first + Math.floor((frame - first) / interval) * interval;
      void cache.ensure(name, nearest);
      void cache.ensure(name, nearest + direction * interval);
    },
    /** Return bytes retained by the cache. */
    bytes: () => bytes,
    /** Subscribe to row arrival and domain invalidation. */
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  const actions = {
    /** Human name of a field, including its integration point or axis. */
    fieldLabel(id: string) {
      const [quantity, point] = id.split(".");
      return (
        (labels[quantity] ?? quantity) +
        (point == null ? "" : ` (${quantity === "memberAxes" ? "axis" : "point"} ${point})`)
      );
    },
    /** Number of retained history rows or ingested envelope rows against the domain frame count. */
    fieldCoverage(id: string, envelope = false): Coverage {
      const { run } = get(),
        info = field(id);
      const total = run.count - run.firstFrame;
      if (!info) return { frames: 0, total, interval: 1 };
      return envelope
        ? (info.envelopeCoverage ?? {
            frames: info.option.envelope ? (info.samples ?? info.count) : 0,
            total,
            interval: 1,
          })
        : (info.coverage ?? { frames: info.count, total, interval: info.option.interval });
    },
    /** Explain whether the current result can be read and how to obtain it. */
    fieldAvailability(id: string, tag?: number): FieldAvailability {
      const { run, fields, capture, script } = get();
      const quantity = id.split(".")[0],
        label = actions.fieldLabel(id);
      const manifest = fields.manifest.data;
      const plan = manifest?.capturePlan ?? run.capturePlan ?? capture.plan.data;
      const planned = plan?.quantities?.find((item) => item.id === quantity);
      const draft =
        !capture.planStale && run.path === script?.path
          ? capture.plan.data?.quantities?.find((item) => item.id === quantity)
          : null;
      const refusal = planned?.refusal ?? draft?.refusal;
      const info =
        field(id) ?? (id === quantity ? manifest?.fields.find((item) => item.quantity === quantity) : null);
      const coverage = actions.fieldCoverage(info?.id ?? id, get().view.resultMode === "envelope");
      const history = actions.fieldCoverage(info?.id ?? id);
      if (context.app.resultSuspension())
        return {
          status: "suspended",
          reason: "Run results are suspended in mode view.",
          suspendedBy: "mode",
          coverage,
          nativeRecorders: [],
          fix: null,
        };
      const entities = info && fields.layouts.get(info.id)?.data;
      const support = manifest?.supported?.[quantity];
      const inRanges = (ranges) => ranges?.some(([lo, hi]) => lo <= tag && tag <= hi);
      const geometry = tag == null ? null : context.app.currentModel().geometry;
      const type = geometry?.elements[elementIndex(geometry).get(tag)]?.type;
      const groups =
        tag == null
          ? []
          : context.app.groups().filter((item) => item.kind !== "session" && inRanges(item.elements));
      const group = groups.reduce((smallest, item) => {
        const size = item.elements.reduce((n, [lo, hi]) => n + hi - lo + 1, 0);
        return !smallest || size < smallest.size ? { item, size } : smallest;
      }, null)?.item;
      const scoped = info?.option.elements?.length || info?.option.groups?.length;
      const excluded =
        tag != null &&
        (entities
          ? !entities.byId.has(tag)
          : scoped &&
            !inRanges(info.option.elements) &&
            !groups.some((item) => info.option.groups?.includes(item.id)));
      const scope: CaptureOption =
        tag == null ? {} : refusal || !group ? { elements: [[tag, tag]] } : { groups: [group.id] };
      const fix = { quantities: quantity === "memberForce" ? [quantity, "memberAxes"] : [quantity], scope };
      const point = Number(id.split(".")[1]);
      const nativeRecorders = (manifest?.nativeRecorders ?? [])
        .filter(
          (recorder) =>
            recorder.quantity === quantity &&
            (!point || point === recorder.point) &&
            (tag == null || recorder.elements.includes(tag)),
        )
        .map((recorder) => {
          const range = recorder.columnRanges[tag] ?? null;
          return {
            name: recorder.name,
            response: recorder.response,
            elements: recorder.elements,
            columns: { from: range?.[0] ?? null, to: range?.[1] ?? null, time: recorder.timeColumn },
          };
        });
      const nativeReason = nativeRecorders.length
        ? ` Script recorder files: ${nativeRecorders.map((recorder) => recorder.name).join(", ")}.`
        : "";
      if (planned?.available === false || (support && tag != null && !inRanges(support)))
        return {
          status: "unsupported-type",
          coverage,
          nativeRecorders,
          reason: `Automatic capture does not cover ${label.toLowerCase()} for ${type ?? (tag == null ? "this model" : `element ${tag}`)}.${nativeReason}`,
          fix: null,
        };
      if (refusal && (!info || excluded))
        return { status: "over-budget", coverage, nativeRecorders, reason: refusal, fix };
      if (!info || excluded)
        return {
          status: "not-captured",
          coverage,
          nativeRecorders,
          reason:
            (info
              ? `The capture scope for ${label} excluded element ${tag}.`
              : `${label} was not included in automatic capture for this run.`) + nativeReason,
          fix,
        };
      const at = context.app.getPlayhead().frame;
      const last =
        info.lastFrame ?? (info.count ? run.firstFrame + (info.count - 1) * info.option.interval : null);
      if (info.historyStopped || info.error)
        return {
          status: "partial",
          coverage,
          nativeRecorders,
          reason:
            info.error ||
            `The disk guard stopped recording ${label}${last == null ? " before the first frame" : ` after frame ${last - run.firstFrame + 1}`}.`,
          fix,
        };
      if (
        get().view.resultMode === "step" &&
        at >= run.firstFrame &&
        (!info.option.history || last == null || at > last || (at - run.firstFrame) % info.option.interval)
      )
        return {
          status: "frame-missing",
          coverage,
          nativeRecorders,
          reason:
            `${label} has no retained sample at this frame.` +
            (history.interval > 1
              ? ` Its thinned history contains ${history.frames} of ${history.total} frames.`
              : ""),
          fix,
        };
      if (info.option.history && history.interval > 1)
        return {
          status: "thinned",
          coverage,
          nativeRecorders,
          reason: `${label} history is thinned (from ${history.frames} of ${history.total} frames).`,
          fix: null,
        };
      return {
        status: "captured",
        coverage,
        nativeRecorders,
        reason: `${label} is captured in this run.`,
        fix: null,
      };
    },
    /** Read field manifest into state.fields.manifest. */
    loadFields(force?: boolean) {
      return load("manifest", null, api.fields, force);
    },
    /** Read all layout pages into state.fields.layouts. Each value indexes entities by tag. */
    loadFieldLayout(name: string, force?: boolean) {
      return load(
        "layouts",
        name,
        async (id) => {
          const entities: Entity[] = [],
            byId = new Map<number, Entity>();
          let next = 0,
            total;
          do {
            const page = await api.fieldLayout(id, name, next, 1000);
            for (const entity of page.entities) {
              entities.push(entity);
              byId.set(entity.id, entity);
            }
            total = page.total;
            if (page.next <= next) break;
            next = page.next;
          } while (next < total);
          return { id: name, total, entities, byId };
        },
        force,
      );
    },
    /** Read min/max and global extreme frames into state.fields.envelopes. */
    loadFieldEnvelope(name: string, force?: boolean) {
      return load("envelopes", name, (id) => api.fieldEnvelope(id, name), force);
    },
    /** Read an entity's retained samples, with typed frames, times and interleaved values. */
    loadFieldHistory(name: string, tag: number, force?: boolean) {
      return load(
        "histories",
        JSON.stringify([name, tag]),
        async (id, firstFrame) => {
          const count = field(name)?.count ?? 0;
          const frames = new Uint32Array(count),
            times = new Float64Array(count);
          let values,
            width = 0,
            from = 0;
          while (from < count) {
            const end = Math.min(1024, count - from);
            const [data, index] = await Promise.all([
              api.fieldEntity(id, name, tag, from, end),
              api.fieldIndex(id, name, from, end),
            ]);
            const rows = Math.min(data.count, index.count);
            if (!rows) break;
            width = data.width;
            values ??= new Float32Array(count * width);
            values.set(data.subarray(0, rows * width), from * width);
            for (let i = 0; i < rows; i++) frames[from + i] = firstFrame + index.steps[i];
            times.set(index.times.subarray(0, rows), from);
            from += rows;
          }
          return {
            frames: frames.subarray(0, from),
            times: times.subarray(0, from),
            values: values?.subarray(0, from * width) ?? new Float32Array(),
            width,
            coverage: { ...actions.fieldCoverage(name), frames: from },
          };
        },
        force,
      );
    },
    /** Read rotation components or the signed governing values in envelope mode. */
    nodeRotation(tag, at = context.app.getPlayhead().frame) {
      if (context.app.resultSuspension()) return null;
      const { fields, view } = get();
      const entity = fields.layouts.get("nodeRotation")?.data?.byId.get(tag);
      if (!entity) return null;
      const values = cache.get("nodeRotation", at),
        peaks = fields.envelopes.get("nodeRotation")?.data;
      const envelope = view.resultMode === "envelope";
      if (envelope ? !peaks : !values) return null;
      return Object.fromEntries(
        entity.components.map((name, i) => {
          const offset = entity.offset + i;
          return [
            name,
            envelope
              ? Math.abs(peaks.min[offset]) > Math.abs(peaks.max[offset])
                ? peaks.min[offset]
                : peaks.max[offset]
              : values[offset],
          ];
        }),
      );
    },
    /** Read exact v1 nodal displacement extrema and their global frame indices. */
    loadNodeExtremes(tag: number, force?: boolean) {
      return load("nodeExtremes", tag, (id) => api.nodeExtremes(id, tag), force);
    },
    /** Bounded field frame cache. */
    fieldCache: cache,
    /** Subscribe to field cache arrivals and resets. */
    subscribeFieldCache: cache.subscribe,
  };
  return {
    actions,
    /** Invalidate rows and all resources when a run changes domain. */
    reset() {
      generation++;
      frames.clear();
      pending.clear();
      bytes = 0;
      patch("fields", fieldResources(resource));
      notify();
    },
  };
}

/** Manifest and resources keyed by field id, entity-history key, or node tag. */
interface Layout {
  id: string;
  total: number;
  entities: Entity[];
  byId: Map<number, Entity>;
}
interface FieldHistory {
  frames: Uint32Array;
  times: Float64Array;
  values: Float32Array;
  width: number;
  coverage: Coverage;
}

export const fieldResources = (resource: ResourceFactory) => ({
  manifest: resource<Awaited<ReturnType<Api["fields"]>>>(),
  layouts: new Map<string, Resource<Layout>>(),
  envelopes: new Map<string, Resource<FieldEnvelope>>(),
  histories: new Map<string, Resource<FieldHistory>>(),
  nodeExtremes: new Map<number, Resource<Awaited<ReturnType<Api["nodeExtremes"]>>>>(),
});
