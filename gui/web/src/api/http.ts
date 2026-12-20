import { TERMINAL } from "../contract.js";
import type {
  Api,
  ApiError,
  Check,
  Coverage,
  Envelope,
  Events,
  FieldEnvelope,
  FieldIndex,
  FrameData,
  Model,
  Output,
  Reference,
  RunInfo,
  RunStatus,
  Script,
} from "../contract.js";
import { STREAM_IDLE_MS, STREAM_RETRY_MS } from "../tuning.js";

interface BinaryResponses {
  shape: Float32Array;
  envelope: Envelope;
  frames: FrameData;
  index: FieldIndex;
  fieldEnvelope: FieldEnvelope;
}

interface RequestOptions {
  body?: unknown;
  signal?: AbortSignal;
  binary?: keyof BinaryResponses;
  optional?: boolean;
  inspect?: boolean;
}

interface StreamPage {
  next: number;
  status?: RunStatus;
  firstFrame?: number;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const enc = encodeURIComponent;
const run = (id: string) => `/api/runs/${enc(id)}`;
const model = (id: string) => `/api/models/${enc(id)}`;
const littleEndian = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;

export function createHttpApi(base = ""): Api {
  function call<K extends keyof BinaryResponses>(
    method: string,
    path: string,
    options: RequestOptions & { binary: K },
  ): Promise<BinaryResponses[K]>;
  function call<T>(method: string, path: string, options?: Omit<RequestOptions, "binary">): Promise<T>;
  async function call(
    method: string,
    path: string,
    { body, signal, binary, optional, inspect }: RequestOptions = {},
  ) {
    const res = await fetch(base + path, {
      method,
      signal,
      headers: body === undefined ? undefined : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (inspect) performance.mark("gui:geometry-response");
    if (!res.ok) {
      const raw = await res.text();
      let data: (Partial<ApiError> & { error?: string }) | null;
      try {
        data = JSON.parse(raw);
      } catch {
        data = null;
      }
      // A missing route is distinct from a registered route rejecting an id.
      const missing =
        /^(?:route not found|unknown (?:route|endpoint)|not implemented|unsupported route|no such route)\b/i;
      const unsupported =
        res.status === 404 &&
        (data?.unsupported === true ||
          missing.test(data?.error ?? raw.trim()) ||
          (optional && (!data?.error || /^not found$/i.test(data.error))));
      throw Object.assign(new Error(data?.error || `${res.status} ${res.statusText}`), {
        status: res.status,
        log: data?.log,
        file: data?.file,
        line: data?.line,
        trace: data?.trace,
        needsDecision: data?.needsDecision,
        run: data?.run,
        retention: data?.retention,
        expectedBytes: data?.expectedBytes,
        unsupported,
      });
    }
    if (!binary) return res.json();
    const buffer = await res.arrayBuffer();
    const header = (name: string) => Number(res.headers.get(`X-Frames-${name}`));
    const from = header("From"),
      width = header("Width"),
      rows = header("Count");
    const interval = header("Interval");
    const coverage = interval
      ? { frames: binary === "fieldEnvelope" ? rows : header("Coverage"), total: header("Total"), interval }
      : null;
    const view = new DataView(buffer);
    if (binary === "index") {
      const steps = new Uint32Array(rows),
        times = new Float64Array(rows);
      for (let i = 0; i < rows; i++) {
        steps[i] = view.getUint32(i * 12, true);
        times[i] = view.getFloat64(i * 12 + 4, true);
      }
      return { from, count: rows, width, steps, times, coverage };
    }
    if (binary === "fieldEnvelope") {
      const floats = (offset: number) =>
        Float32Array.from({ length: width }, (_, i) => view.getFloat32(4 * (offset + i), true));
      const frames = (offset: number) =>
        Uint32Array.from({ length: width }, (_, i) => view.getUint32(4 * (offset + i), true));
      return {
        count: rows,
        width,
        coverage,
        min: floats(0),
        max: floats(width),
        minFrames: frames(2 * width),
        maxFrames: frames(3 * width),
      };
    }
    const values: Float32Array & { coverage?: Coverage } = new Float32Array(buffer);
    if (coverage) values.coverage = coverage;
    if (!littleEndian) {
      for (let i = 0; i < values.length; i++) values[i] = view.getFloat32(i * 4, true);
    }
    if (binary === "shape") return values;
    const count = Number(res.headers.get("X-Frames-Count"));
    if (binary === "envelope") return Object.assign(values, { count });
    return Object.assign(values, {
      count,
      from: Number(res.headers.get("X-Frames-From")),
      width: Number(res.headers.get("X-Frames-Width")),
    });
  }

  const get = <T>(path: string, options?: Omit<RequestOptions, "binary">) => call<T>("GET", path, options);
  const getBinary = <K extends keyof BinaryResponses>(
    path: string,
    options: RequestOptions & { binary: K },
  ) => call("GET", path, options);
  const post = <T>(path: string, body: object, options?: Omit<RequestOptions, "binary">) =>
    call<T>("POST", path, { body, ...options });
  const optional = { optional: true };
  const page = (from = 0, count = 1) => `from=${from}&count=${count}`;
  const field = (id: string, name: string) => `${run(id)}/fields/${enc(name)}`;
  const element = (id: string, tag: number) => `${run(id)}/elements/${enc(tag)}`;
  const storeyQuery = (group?: string, reference?: Reference) =>
    (group == null ? "" : `&group=${enc(group)}`) +
    (reference == null ? "" : `&reference=${enc(JSON.stringify(reference))}`);
  const api: Api = {
    scriptTree: (path) => get(`/api/scripts/tree?path=${enc(path)}`, optional),
    lastCapture: (path) => get(`/api/runs/capture?path=${enc(path)}`, optional),
    planRun: (path, threads, capture, steps, modelId) =>
      post("/api/runs/plan", { path, threads: threads ?? undefined, capture, steps, modelId }, optional),
    modelMetadata: (id) => get(`${model(id)}/metadata`, optional),
    runMetadata: (id) => get(`${run(id)}/model-metadata`, optional),
    fields: (id) => get(`${run(id)}/fields`, optional),
    fieldLayout: (id, name, from, count) => get(`${field(id, name)}/layout?${page(from, count)}`, optional),
    fieldData: (id, name, from, count) =>
      getBinary(`${field(id, name)}/data?${page(from, count)}`, { ...optional, binary: "frames" }),
    fieldIndex: (id, name, from, count) =>
      getBinary(`${field(id, name)}/index?${page(from, count)}`, { ...optional, binary: "index" }),
    fieldEntity: (id, name, tag, from, count) =>
      getBinary(`${field(id, name)}/entities/${enc(tag)}?${page(from, count)}`, {
        ...optional,
        binary: "frames",
      }),
    fieldEnvelope: (id, name) =>
      getBinary(`${field(id, name)}/envelope`, { ...optional, binary: "fieldEnvelope" }),
    memberInteriors: (id, frame, envelope) =>
      get(`${run(id)}/member-interiors?frame=${frame}&envelope=${+envelope}`, optional),
    memberDiagram: (id, tag, frame = 0, envelope = false) =>
      get(`${element(id, tag)}/diagram?frame=${frame}&envelope=${+envelope}`, optional),
    responsePairs: (id, tag) => get(`${element(id, tag)}/pairs`, optional),
    pairHistory: (id, tag, pair, from, count) =>
      get(`${element(id, tag)}/pairs/${pair}?${page(from, count)}`, optional),
    nodeExtremes: (id, tag) => get(`${run(id)}/nodes/${enc(tag)}/envelope`, optional),
    sectionCut: (id, definition) => post(`${run(id)}/section-cut`, definition, optional),
    storeyProfile: (id, frame, group, reference) =>
      get(`${run(id)}/storey-profile?frame=${frame}${storeyQuery(group, reference)}`, optional),
    storeyEnvelope: (id, group, reference) =>
      get(`${run(id)}/storey-envelope?progress=1${storeyQuery(group, reference)}`, optional),
    meta: () => get("/api/meta"),
    listScripts: async () => (await get<{ scripts: Script[] }>("/api/scripts")).scripts,
    openScript: async (path) =>
      (await post<{ script: Script }>("/api/scripts/open", { path }, optional)).script,
    readSource: (path) => get(`/api/scripts/source?path=${enc(path)}`),
    saveSource: (path, text) => call("PUT", "/api/scripts/source", { body: { path, text }, ...optional }),
    async inspect(path) {
      const result = await post<Model>("/api/models/inspect", { path }, { inspect: true });
      performance.mark("gui:geometry-parsed");
      return result;
    },
    nodeDetail: (id, tag) => get(`${model(id)}/nodes/${enc(tag)}`, optional),
    elementDetail: (id, tag) => get(`${model(id)}/elements/${enc(tag)}`, optional),
    properties: (id) => get(`${model(id)}/properties`, optional),
    section: (id, tag) => get(`${model(id)}/sections/${enc(tag)}`, optional),
    checks: async (id) => (await get<{ checks: Check[] }>(`${model(id)}/checks`, optional)).checks,
    modes: (path, count) => post("/api/models/modes", { path, count }, optional),
    modeShape: (id, index) => getBinary(`${model(id)}/modes/${enc(index)}`, { binary: "shape", ...optional }),
    projectUrl: (id) => base + run(id) + "/project",
    startRun: async (path, threads, capture, steps, confirmEvict, units, parameters) =>
      String(
        (
          await post<{ runId: string }>("/api/runs", {
            path,
            threads: threads ?? undefined,
            capture,
            steps,
            confirmEvict,
            units,
            parameters,
          })
        ).runId,
      ),
    listRuns: async () => (await get<{ runs: RunInfo[] }>("/api/runs")).runs,
    runHistory: (expected = 0) => get(`/api/runs?expectedBytes=${expected}`),
    runSource: (id) => get(`${run(id)}/source`, optional),
    pinRun: (id, pinned) => post(`${run(id)}/pin`, { pinned }, optional),
    deleteRun: (id) => post(`${run(id)}/delete`, {}, optional),
    events: (id, since = 0, signal) => get<Events>(`${run(id)}/events?since=${since}`, { signal }),
    runGeometry: (id) => get(`${run(id)}/geometry`),
    framesMeta: (id, since = 0, signal) => get(`${run(id)}/frames/meta?since=${since}`, { signal }),
    relativePeaks: (id, reference, from, count) =>
      get(`${run(id)}/frames/relative-peaks?frame=${reference}&from=${from}&count=${count}`),
    framesData: (id, from, count) =>
      getBinary(`${run(id)}/frames/data?from=${from}&count=${count}`, { binary: "frames" }),
    nodeHistory: (id, tag) => get(`${run(id)}/nodes/${enc(tag)}/history`),
    envelope: (id) => getBinary(`${run(id)}/envelope`, { binary: "envelope" }),
    reactions: (id) => get(`${run(id)}/reactions`, optional),
    listOutputs: async (id) => (await get<{ outputs: Output[] }>(`${run(id)}/outputs`)).outputs,
    readOutput(id, name, { cols, maxRows } = {}) {
      const query = new URLSearchParams();
      if (cols) query.set("cols", cols.join(","));
      if (maxRows != null) query.set("maxRows", String(maxRows));
      return get(`${run(id)}/outputs/${enc(name)}${query.size ? "?" + query : ""}`);
    },
    diagnostics(query) {
      const params = new URLSearchParams();
      for (const [key, value] of Object.entries(query))
        if (value != null && value !== "") params.set(key, String(value));
      return get(`/api/diagnostics${params.size ? "?" + params : ""}`, optional);
    },
    async cancelRun(id) {
      await post(`${run(id)}/cancel`, {});
    },
    watchRun(id, watcher) {
      const controller = new AbortController();
      const { signal } = controller;
      let terminal = false;
      async function stream<T extends StreamPage>(
        read: (id: string, since: number, signal: AbortSignal) => Promise<T>,
        deliver: (data: T) => void,
        isEvents: boolean,
      ) {
        let since = 0;
        let lastStatus, firstFrame;
        while (!signal.aborted) {
          const draining = terminal;
          try {
            const data = await read(id, since, signal);
            if (signal.aborted) return;
            const changed = data.next !== since;
            if (changed || lastStatus !== data.status || firstFrame !== data.firstFrame) deliver(data);
            since = data.next;
            lastStatus = data.status;
            firstFrame = data.firstFrame;
            if (isEvents && data.status && TERMINAL.includes(data.status)) {
              terminal = true;
              return;
            }
            if (!isEvents && draining && !changed) return;
            if (!changed) await sleep(STREAM_IDLE_MS);
          } catch (cause) {
            const error: ApiError = cause instanceof Error ? cause : new Error(String(cause));
            if (signal.aborted) return;
            const waitingForDomain =
              !isEvents &&
              error.status === 404 &&
              !error.unsupported &&
              /no (?:analysis|model|frame|geometry)|not (?:ready|available)/i.test(error.message);
            if (!waitingForDomain) watcher.onError(error);
            if (error.status === 404 && !waitingForDomain && isEvents) terminal = true;
            if (error.status === 404 && (!waitingForDomain || draining)) return;
            await sleep(STREAM_RETRY_MS);
          }
        }
      }
      Promise.all([
        stream(api.events, (d) => watcher.onEvents(d.status, d.events), true),
        stream(api.framesMeta, watcher.onMeta, false),
      ]).then(() => {
        if (!signal.aborted) watcher.onEnd();
      });
      return () => controller.abort();
    },
  };
  return api;
}
