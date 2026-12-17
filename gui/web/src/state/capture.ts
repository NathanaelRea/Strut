import type {
  Api,
  Capture,
  CaptureOption,
  CaptureRecommendation,
  FieldAvailability,
  Plan,
} from "../contract.js";

import type { Resource, ResourceFactory } from "./app.js";
import { CAPTURE_PLAN_MS } from "../tuning.js";

export const runPresets = ["last", "quick", "standard", "full"] as const;
export type RunPreset = (typeof runPresets)[number];
export function runOptions(preset: RunPreset): Capture | null {
  return preset === "last" || !runPresets.includes(preset) ? null : { preset };
}

interface PlanSettings {
  background?: boolean;
  options?: Capture;
  capture?: Capture;
  /** null asks the service to choose (auto calibration). */
  threads?: number | null;
  steps?: number | null;
}

/** Thread count for a launch or plan: the layout override, null for auto when the service calibrates, else its default. */
export function chosenThreads(
  meta: { threads?: { default: number; auto?: boolean } } | null | undefined,
  layout: { threads?: number },
): number | null | undefined {
  const t = meta?.threads;
  if (!t) return undefined;
  return layout.threads ?? (t.auto ? null : t.default);
}

/** Capture configuration and estimate resources for the currently open script. */
export const captureResources = (resource: ResourceFactory) => ({
  options: null as Capture | null,
  threads: undefined as number | null | undefined,
  steps: null as number | null,
  recommended: null as CaptureRecommendation | null,
  isRecommended: false,
  plan: resource<Plan>(),
  planStale: false,
  request: null as (NonNullable<FieldAvailability["fix"]> & { seq: number }) | null,
  last: new Map<string, Resource<Awaited<ReturnType<Api["lastCapture"]>>>>(),
});

/** Debounces edit-driven planning and ignores replies belonging to obsolete scripts/options. */
export function createCaptureState(api: Api, { get, patch, read, resource, preparePlan, sourceVersion }) {
  let timer,
    token = 0,
    queued,
    snapshot;
  function cancel() {
    token++;
    clearTimeout(timer);
    queued?.(resource());
    queued = null;
  }
  const actions = {
    /** Return a rollback for edits in one Configure dialog. Keep any freshly loaded history. */
    beginCaptureDraft() {
      const { script, capture } = get();
      // A pending estimate can finish without any edits while the dialog is open.
      const openingToken = token;
      const version = sourceVersion(script.path);
      return () => {
        const current = get();
        if (current.script !== script || token === openingToken) return;
        cancel();
        const stale = version !== sourceVersion(script.path);
        patch("capture", { ...capture, last: current.capture.last, planStale: stale || capture.planStale });
        if (!stale && capture.plan.status === "loading") void actions.requestPlan({ background: true });
      };
    },
    /** Ask the shell to open the capture sheet with a focused capture. */
    requestCapture(fix: FieldAvailability["fix"]) {
      if (fix) patch("capture", { request: { ...fix, seq: (get().capture.request?.seq ?? 0) + 1 } });
    },
    /** Presets and per-quantity overrides. A false override disables the quantity. */
    setCapture(options: Capture) {
      return actions.requestPlan({ options });
    },
    /** Merge one quantity override, preserving the other quantities and preset. */
    setCaptureQuantity(id: string, option: false | CaptureOption) {
      const previous = get().capture.options ?? get().capture.plan.data?.capture ?? { preset: "standard" };
      return actions.setCapture({ ...previous, quantities: { ...previous.quantities, [id]: option } });
    },
    /** Set the estimated step count, or clear the override with null. */
    setCaptureSteps(steps: number | null) {
      if (steps !== null && (!Number.isSafeInteger(steps) || steps < 1))
        throw new RangeError("steps must be a positive safe integer");
      return actions.requestPlan({ steps });
    },
    /** Fetch the persisted last configuration as a resource keyed by script path. */
    loadLastCapture(path = get().script?.path, force?: boolean) {
      if (!path) return Promise.resolve(resource());
      return read(
        "capture",
        "last",
        path,
        () => api.lastCapture(path),
        force,
        () => path,
      );
    },
    /** Debounced plan for the open script. Pass overrides to change options or thread count. */
    requestPlan(settings: PlanSettings = {}) {
      const path = get().script?.path;
      if (!path) return Promise.resolve(resource());
      const currentCapture = get().capture;
      const {
        options = settings.capture ?? currentCapture.options,
        threads = currentCapture.threads,
        steps = currentCapture.steps,
      } = settings;
      const version = sourceVersion(path);
      cancel();
      patch("capture", {
        options,
        threads,
        steps,
        isRecommended: isRecommended(options, currentCapture.recommended),
        plan: resource("loading"),
      });
      const current = token;
      return new Promise<Resource<Plan>>((resolve) => {
        queued = resolve;
        timer = setTimeout(
          async () => {
            let result,
              selection = options,
              plannedVersion;
            try {
              if (selection == null) {
                const saved = await actions.loadLastCapture(path, true);
                if (token !== current || get().script?.path !== path) return resolve(resource());
                selection = saved.data?.capture;
              }
              // Warming an estimate must never write a buffer edited during model loading.
              if (token !== current || get().script?.path !== path) return resolve(resource());
              if (!settings.background) await preparePlan(path);
              else if (version !== sourceVersion(path) || get().edit.dirty || get().edit.dirtyFiles.length) {
                patch("capture", { plan: resource(), planStale: true });
                return resolve(resource());
              }
              if (token !== current || get().script?.path !== path) return resolve(resource());
              plannedVersion = sourceVersion(path);
              const model = get().model;
              const modelId = model.status === "ready" && !model.stale ? model.modelId : undefined;
              result = resource(
                "ready",
                await api.planRun(path, threads, selection, steps ?? undefined, modelId),
              );
            } catch (error) {
              result = resource("error", null, error);
            }
            if (token !== current || get().script?.path !== path) return resolve(resource());
            queued = null;
            const chosen = selection ?? result.data?.capture ?? null;
            const recommended = result.data?.recommended ?? currentCapture.recommended;
            patch("capture", {
              plan: result,
              planStale: result.status !== "ready" || plannedVersion !== sourceVersion(path),
              options: chosen,
              recommended,
              isRecommended: isRecommended(chosen, recommended),
            });
            resolve(result);
          },
          settings.background ? 0 : CAPTURE_PLAN_MS,
        );
      });
    },
    /** Stable summary for a launch now. A baseline range is exposed separately from run time. */
    captureSummary() {
      const { plan, options, threads, steps, recommended, isRecommended } = get().capture;
      if (snapshot?.plan === plan && snapshot.options === options && snapshot.threads === threads)
        return snapshot;
      const data = plan.data;
      return (snapshot = {
        plan,
        options,
        threads,
        steps,
        recommended,
        isRecommended,
        capture: data?.capture ?? options,
        quantities: data?.quantities.filter((item) => item.option) ?? [],
        totalBytes: data?.totalBytes ?? null,
        fits: data?.fits ?? null,
        freeBytes: data?.freeBytes ?? null,
        reserveBytes: data?.reserveBytes ?? null,
        stepCount: data?.stepCount ?? null,
        stepSource: data?.stepSource ?? null,
        refusal: data?.refusal ?? null,
        time: data?.time ?? null,
        runRangeMs: data?.time?.includesCapture ? data.time.rangeMs : null,
        baselineRangeMs: data?.time?.baselineRangeMs ?? null,
      });
    },
  };
  return { actions, cancel };
}

function isRecommended(options: Capture, recommended: CaptureRecommendation) {
  return (
    !!options &&
    !!recommended &&
    (options.preset ?? "standard") === recommended.preset &&
    !Object.keys(options.quantities ?? {}).length
  );
}
