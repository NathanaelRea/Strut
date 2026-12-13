// Serial batch queue: starts one run at a time through an injected runner and follows it to a
// terminal status before starting the next. No DOM, so tests drive it with a fake runner.
import type { RunEvent, RunStatus, RunWatcher } from "../contract.js";
import type { BatchJob, Parameters } from "./batch-plan.js";

export type JobStatus =
  | "pending"
  | "starting"
  | "running"
  | "completed"
  | "completed-with-failures"
  | "failed"
  | "cancelled"
  | "skipped";
export type JobState = BatchJob & {
  status: JobStatus;
  runId?: string;
  error?: string;
  /** Fraction of the current analyze call, when the solver reports steps. */
  progress?: number;
  frames?: number;
  startedAt?: number;
  endedAt?: number;
};
export type QueueSnapshot = {
  jobs: JobState[];
  active: boolean;
  cancelling: boolean;
  done: number;
  /** Overall fraction: finished jobs plus the running job's own fraction. */
  progress: number;
};
export interface BatchRunner {
  startRun(path: string, parameters?: Parameters): Promise<string>;
  cancelRun(id: string): Promise<void>;
  watchRun(id: string, watcher: RunWatcher): () => void;
}
export type QueueOptions = {
  stopOnFailure?: boolean;
  onChange?: (snapshot: QueueSnapshot) => void;
  onRunStarted?: (job: JobState) => void;
  onRunFinished?: (job: JobState) => void;
  onIdle?: (snapshot: QueueSnapshot) => void;
};

const TERMINAL: RunStatus[] = ["completed", "failed", "cancelled"];
const FINISHED: JobStatus[] = ["completed", "completed-with-failures", "failed", "cancelled", "skipped"];
export const isFinished = (s: JobStatus) => FINISHED.includes(s);

export function createBatchQueue(runner: BatchRunner, options: QueueOptions = {}) {
  let jobs: JobState[] = [];
  let current: JobState | null = null;
  let stopWatch: (() => void) | null = null;
  let cancelling = false;
  let destroyed = false;

  function snapshot(): QueueSnapshot {
    const done = jobs.filter((j) => isFinished(j.status)).length;
    const live = current && !isFinished(current.status) ? (current.progress ?? 0) : 0;
    return {
      jobs: jobs.map((j) => ({ ...j })),
      active: !!current,
      cancelling,
      done,
      progress: jobs.length ? Math.min(1, (done + live) / jobs.length) : 0,
    };
  }
  const changed = () => {
    if (!destroyed) options.onChange?.(snapshot());
  };

  function finish(job: JobState, status: JobStatus, error?: string) {
    if (isFinished(job.status)) return;
    job.status = status;
    job.endedAt = Date.now();
    if (error) job.error = error;
    if (status === "completed") job.progress = 1;
    stopWatch?.();
    stopWatch = null;
    if (current === job) current = null;
    options.onRunFinished?.({ ...job });
    if (cancelling || (options.stopOnFailure && (status === "failed" || status === "cancelled"))) {
      skipRest(cancelling ? "Batch cancelled" : "Stopped after a failed run");
    }
    changed();
    void next();
  }

  function skipRest(reason: string) {
    for (const j of jobs)
      if (j.status === "pending") {
        j.status = "skipped";
        j.error = reason;
      }
  }

  function follow(job: JobState, id: string) {
    let failedCall = false;
    let lastStatus: RunStatus = "running";
    stopWatch = runner.watchRun(id, {
      onEvents(status: RunStatus, events: RunEvent[]) {
        if (job !== current) return;
        lastStatus = status;
        for (const e of events) {
          if (e.kind === "analyze" && e.rc !== 0) failedCall = true;
          if (e.kind === "progress") {
            job.frames = e.frames;
            if (e.steps) job.progress = Math.min(1, e.step / e.steps);
          }
          if (e.kind === "error" && !job.error) job.error = e.message;
          if (e.kind === "status" && e.status === "failed" && e.exitCode != null && !job.error)
            job.error = `Exit ${e.exitCode}`;
        }
        if (TERMINAL.includes(status))
          finish(job, status === "completed" && failedCall ? "completed-with-failures" : status);
        else changed();
      },
      onMeta(meta) {
        if (job !== current) return;
        job.frames = meta.next;
        changed();
      },
      onError(error) {
        if (job === current && !job.error) job.error = error.message;
      },
      onEnd() {
        if (job === current && !TERMINAL.includes(lastStatus))
          finish(job, "failed", job.error ?? "Lost contact with the run");
      },
    });
  }

  async function next() {
    if (destroyed || current || cancelling) {
      if (cancelling && !current) {
        cancelling = false;
        changed();
        options.onIdle?.(snapshot());
      }
      return;
    }
    const job = jobs.find((j) => j.status === "pending");
    if (!job) {
      options.onIdle?.(snapshot());
      return;
    }
    current = job;
    job.status = "starting";
    job.startedAt = Date.now();
    changed();
    let id: string;
    try {
      id = await runner.startRun(job.path, job.parameters);
    } catch (error) {
      finish(job, "failed", (error as Error)?.message ?? String(error));
      return;
    }
    if (destroyed) return;
    job.runId = id;
    if (cancelling) {
      // Cancel was pressed while the start request was in flight.
      job.status = "running";
      await runner.cancelRun(id).catch(() => {});
      finish(job, "cancelled");
      return;
    }
    job.status = "running";
    options.onRunStarted?.({ ...job });
    changed();
    follow(job, id);
  }

  return {
    snapshot,
    /** Append jobs; starts the queue if it is idle. */
    enqueue(batch: BatchJob[]) {
      jobs.push(...batch.map((j) => ({ ...j, status: "pending" as JobStatus })));
      changed();
      void next();
    },
    /** Cancel the running job and skip everything still pending. */
    async cancel() {
      if (!current) {
        skipRest("Batch cancelled");
        changed();
        return;
      }
      cancelling = true;
      skipRest("Batch cancelled");
      changed();
      const job = current;
      if (job.runId && job.status === "running") {
        try {
          await runner.cancelRun(job.runId);
        } catch (error) {
          job.error = (error as Error).message;
        }
        // Some servers report cancellation only on the next poll; the watch finishes the job.
      }
    },
    /** Remove one pending job. */
    remove(key: string) {
      const i = jobs.findIndex((j) => j.key === key && j.status === "pending");
      if (i >= 0) jobs.splice(i, 1);
      changed();
    },
    /** Drop finished jobs from the list. */
    clearFinished() {
      jobs = jobs.filter((j) => !isFinished(j.status));
      changed();
    },
    /** Put skipped, failed and cancelled jobs back in the queue. */
    retry() {
      for (const j of jobs)
        if (j.status === "skipped" || j.status === "failed" || j.status === "cancelled") {
          Object.assign(j, { status: "pending", error: undefined, runId: undefined, progress: undefined });
          delete j.frames;
        }
      changed();
      void next();
    },
    setStopOnFailure(value: boolean) {
      options.stopOnFailure = value;
    },
    destroy() {
      destroyed = true;
      stopWatch?.();
      stopWatch = null;
    },
  };
}

export type BatchQueue = ReturnType<typeof createBatchQueue>;
