"""Bounded compute-then-scatter storage for element assembly.

Workers compute ranges of elements. Each has one exclusive scratch slice and
writes one exclusive matrix and force slice per element. The caller gives each
element exclusive ownership of any mutable constitutive state it accesses and
keeps all captured buffers alive and at fixed addresses until compute returns.
Scatter runs synchronously in original element order on the caller's thread.

A sweep longer than one batch is pipelined by `ordered_element_pipeline`.
While the pool computes batch k + 1 into the other half of double-sized result
buffers, the caller scatters batch k in element order and then helps finish
batch k + 1. Each global entry still receives its element contributions in
element order on one thread, so results do not depend on the thread count.
Two rules keep it that way:

- Compute must not read what the scatter writes (the global matrix and force
  vector), and the scatter reads only results of batches that have finished.
- Any worker may compute any element of an overlapped batch, and the
  assignment changes from sweep to sweep. Worker scratch may therefore hold
  only temporaries, or caches that give the same values on every worker and
  that every worker invalidates together.
"""

from solver.parallel import strut_parallelize, strut_parallelize_overlapped, unsafe_untrack
from std.atomic import Atomic, Ordering
from std.collections import List
from std.os import abort
from std.time import perf_counter_ns

from solver.threads import element_worker_count


# Chunks per worker in an overlapped batch. The caller joins after its
# scatter, so workers claim chunks as they finish them; more chunks shorten
# the tail at the join.
comptime PIPELINE_CHUNKS_PER_WORKER = 8


struct ElementWorkPlan(Movable):
    """Cumulative estimates in source order, reusable for each nonlinear iteration."""

    var cumulative: List[Int]
    var minimum_work: Int
    var threads: Int

    def __init__(out self, minimum_work: Int):
        self.cumulative = [0]
        self.minimum_work = minimum_work
        self.threads = 0

    def append(mut self, work: Int):
        self.cumulative.append(self.cumulative[len(self.cumulative) - 1] + work)

    def worker_count(mut self, start: Int, count: Int) -> Int:
        var work = self.cumulative[start + count] - self.cumulative[start]
        return element_worker_count(count, work, self.minimum_work, self.threads)


def element_work_boundary(
    cumulative: Pointer[Int, _], start: Int, count: Int, worker: Int, workers: Int
) -> Int:
    if worker == 0:
        return start
    if worker == workers:
        return start + count
    var work = cumulative[unsafe_offset=start + count] - cumulative[unsafe_offset=start]
    var target = cumulative[unsafe_offset=start] + work * worker // workers
    var low = start
    var high = start + count
    while high - low > 1:
        var middle = (low + high) // 2
        if cumulative[unsafe_offset=middle] < target:
            low = middle
        else:
            high = middle
    if target - cumulative[unsafe_offset=low] < cumulative[unsafe_offset=high] - target:
        return low
    return high


@always_inline
def _claim_chunk(cursor: MutPointer[Int64, _]) -> Int:
    return Int(Atomic[Int64].fetch_add[ordering=Ordering.RELAXED](cursor, Int64(1)))


@fieldwise_init
struct PipelineTimes(ImplicitlyCopyable):
    """The caller's time in the scatter of one sweep, for the profile metrics."""

    var scatter_ns: Int
    """All of the scatter, including the last batch, which nothing overlaps."""
    var overlapped_ns: Int
    """The part of scatter_ns that ran while the pool computed the next batch."""


def ordered_element_pipeline[
    E: def(Int, Int, Int) -> None,
    S: def(Int, Int, Int) -> None,
](
    mut plan: ElementWorkPlan,
    length: Int,
    capacity: Int,
    evaluate: E,
    scatter: S,
    timed: Bool = False,
) -> PipelineTimes:
    """`ordered_element_pipeline_flushed` with nothing to flush."""

    def flush() {imm}:
        pass

    return ordered_element_pipeline_flushed(plan, length, capacity, evaluate, scatter, flush, timed)


def ordered_element_pipeline_flushed[
    E: def(Int, Int, Int) -> None,
    S: def(Int, Int, Int) -> None,
    F: def() -> None,
](
    mut plan: ElementWorkPlan,
    length: Int,
    capacity: Int,
    evaluate: E,
    scatter: S,
    flush: F,
    timed: Bool = False,
) -> PipelineTimes:
    """Compute elements [0, length) in batches of `capacity`; scatter each in order.

    `flush()` runs on this thread after each batch's `scatter`, once the pool
    has finished the next batch and before it starts another. A `scatter`
    that only queues its matrices can scatter them there on the idle pool;
    their result slots are still unchanged. Its time counts as scatter time
    that nothing overlaps.

    `evaluate(index, worker, slot)` computes element `index` with the scratch
    of `worker` into result slot `slot`. `scatter(start, count, first_slot)`
    adds elements [start, start + count) in element order from slots
    first_slot onward. It runs on this thread only. Batch k uses the slots
    [(k % 2) * capacity, (k % 2 + 1) * capacity), so the result buffers need
    2 * capacity slots. Workers come from `plan`, which must cover [0, length).

    The first batch is computed alone, in contiguous ranges of equal estimated
    work. Each later batch is computed while this thread scatters the batch
    before it: workers claim chunks of similar work from a counter, and this
    thread claims what is left once its scatter is done. With `timed`, the
    result holds this thread's time in `scatter`.
    """
    var times = PipelineTimes(0, 0)
    if length <= 0:
        return times
    if capacity <= 0:
        abort("element pipeline batch capacity must be positive")
    # The plan's estimates stay in place while the sweep runs.
    var cumulative = unsafe_untrack(plan.cumulative.unsafe_ptr())
    var first_count = min(capacity, length)
    var first_workers = plan.worker_count(0, first_count)

    def run_first(worker: Int) {imm}:
        var first = element_work_boundary(cumulative, 0, first_count, worker, first_workers)
        var end = element_work_boundary(cumulative, 0, first_count, worker + 1, first_workers)
        for index in range(first, end):
            evaluate(index, worker, index)

    strut_parallelize(run_first, first_workers)

    var start = 0
    var half = 0
    while start < length:
        var count = min(capacity, length - start)
        var first_slot = half * capacity
        var next_start = start + count
        if next_start >= length:
            var last_start = 0
            if timed:
                last_start = Int(perf_counter_ns())
            scatter(start, count, first_slot)
            flush()
            if timed:
                times.scatter_ns += Int(perf_counter_ns()) - last_start
            break

        var next_count = min(capacity, length - next_start)
        var next_first_slot = (1 - half) * capacity
        var workers = plan.worker_count(next_start, next_count)
        var chunks = min(next_count, workers * PIPELINE_CHUNKS_PER_WORKER)
        # Tracked pointers: the counter and the stamps must live until the join.
        var claimed = Int64(0)
        var cursor = Pointer(to=claimed)
        var stamps = SIMD[DType.int64, 2](0)
        var stamp_slots = Pointer(to=stamps)
        var batch_start = start

        def run(worker: Int) {imm}:
            var chunk = _claim_chunk(cursor)
            while chunk < chunks:
                var first = element_work_boundary(cumulative, next_start, next_count, chunk, chunks)
                var end = element_work_boundary(
                    cumulative, next_start, next_count, chunk + 1, chunks
                )
                for index in range(first, end):
                    evaluate(index, worker, next_first_slot + index - next_start)
                chunk = _claim_chunk(cursor)

        def scatter_batch() {imm}:
            if timed:
                stamp_slots[][0] = Int64(perf_counter_ns())
            scatter(batch_start, count, first_slot)
            if timed:
                stamp_slots[][1] = Int64(perf_counter_ns())

        strut_parallelize_overlapped(run, workers, scatter_batch)
        var flush_start = 0
        if timed:
            flush_start = Int(perf_counter_ns())
        flush()
        if timed:
            times.scatter_ns += Int(perf_counter_ns()) - flush_start
            var batch_scatter = Int(stamps[1] - stamps[0])
            times.scatter_ns += batch_scatter
            # With one worker, strut_parallelize_overlapped scatters before the
            # batch's compute starts, so nothing overlaps the scatter.
            if workers > 1:
                times.overlapped_ns += batch_scatter
        start = next_start
        half = 1 - half
    return times


def _no_scatter_hook[Context: Deinitable](context: Context):
    pass


struct ParallelElementWork(Movable):
    """Flat matrix, force, and worker scratch storage reusable across sweeps."""

    var matrices: List[Float64]
    var forces: List[Float64]
    var _scratch: List[Float64]
    var capacity: Int
    var matrix_size: Int
    var force_size: Int
    var _scratch_size: Int
    var plan: ElementWorkPlan
    var pipelined: Bool
    """Set by finish_plan when sweeps span several batches and workers."""

    def __init__(
        out self,
        capacity: Int = 0,
        matrix_size: Int = 0,
        force_size: Int = 0,
        scratch_size: Int = 0,
        minimum_work: Int = 1,
    ):
        self.capacity = capacity
        self.matrix_size = matrix_size
        self.force_size = force_size
        self._scratch_size = scratch_size
        self.plan = ElementWorkPlan(minimum_work)
        self.pipelined = False
        self.matrices = []
        self.forces = []
        self._scratch = []
        self.matrices.resize(capacity * matrix_size, 0.0)
        self.forces.resize(capacity * force_size, 0.0)

    def finish_plan(mut self):
        """Size the buffers once the plan lists every element, at model build.

        A sweep over more than one batch with more than one worker gets room
        for two batches, so compute_and_scatter can pipeline it.
        """
        var count = len(self.plan.cumulative) - 1
        var workers = self.plan.worker_count(0, count)
        self._scratch.resize(workers * self._scratch_size, 0.0)
        self.pipelined = count > self.capacity and workers > 1
        if self.pipelined:
            self.matrices.resize(2 * self.capacity * self.matrix_size, 0.0)
            self.forces.resize(2 * self.capacity * self.force_size, 0.0)

    def compute[
        Context: Deinitable,
        kernel: def(
            Context,
            Int,
            Int,
            Pointer[Float64, MutUntrackedOrigin],
            Pointer[Float64, MutUntrackedOrigin],
            Pointer[Float64, MutUntrackedOrigin],
        ) thin -> None,
    ](mut self, context: Context, start: Int, count: Int):
        """Run kernel(context, index, matrix, force, scratch) for one batch."""
        if start < 0 or count < 0 or count > self.capacity:
            abort("parallel element compute range exceeds workspace")
        var workers = self.plan.worker_count(start, count)
        var cumulative = self.plan.cumulative.unsafe_ptr()
        var matrices = unsafe_untrack(self.matrices.unsafe_ptr())
        var forces = unsafe_untrack(self.forces.unsafe_ptr())
        var scratch = unsafe_untrack(self._scratch.unsafe_ptr())
        var matrix_size = self.matrix_size
        var force_size = self.force_size
        var scratch_size = self._scratch_size

        def run(worker: Int) {imm}:
            var local_scratch = scratch.unsafe_offset(worker * scratch_size)
            var first = element_work_boundary(cumulative, start, count, worker, workers)
            var end = element_work_boundary(cumulative, start, count, worker + 1, workers)
            for index in range(first, end):
                var local_idx = index - start
                kernel(
                    context,
                    index,
                    worker,
                    matrices.unsafe_offset(local_idx * matrix_size),
                    forces.unsafe_offset(local_idx * force_size),
                    local_scratch,
                )

        if workers == 1:
            run(0)
        else:
            strut_parallelize(run, workers)

    def scatter[
        Context: Deinitable,
        add: def(Context, Int, Int, Int) thin -> None,
    ](self, context: Context, start: Int, count: Int):
        """Run add(context, index, matrix_offset, force_offset) in source order."""
        if start < 0 or count < 0 or count > self.capacity:
            abort("parallel element scatter range exceeds workspace")
        for local_idx in range(count):
            add(
                context,
                start + local_idx,
                local_idx * self.matrix_size,
                local_idx * self.force_size,
            )

    def compute_and_scatter[
        Context: Deinitable,
        kernel: def(
            Context,
            Int,
            Int,
            Pointer[Float64, MutUntrackedOrigin],
            Pointer[Float64, MutUntrackedOrigin],
            Pointer[Float64, MutUntrackedOrigin],
        ) thin -> None,
        ScatterContext: Deinitable,
        add: def(ScatterContext, Int, Int, Int) thin -> None,
    ](
        mut self,
        context: Context,
        scatter_context: ScatterContext,
        length: Int,
        timed: Bool = False,
    ) -> PipelineTimes:
        """`compute_and_scatter_batched` without batch hooks."""
        return self.compute_and_scatter_batched[
            Context,
            kernel,
            ScatterContext,
            add,
            _no_scatter_hook[ScatterContext],
            _no_scatter_hook[ScatterContext],
        ](context, scatter_context, length, timed)

    def compute_and_scatter_batched[
        Context: Deinitable,
        kernel: def(
            Context,
            Int,
            Int,
            Pointer[Float64, MutUntrackedOrigin],
            Pointer[Float64, MutUntrackedOrigin],
            Pointer[Float64, MutUntrackedOrigin],
        ) thin -> None,
        ScatterContext: Deinitable,
        add: def(ScatterContext, Int, Int, Int) thin -> None,
        begin_batch: def(ScatterContext) thin -> None,
        flush_batch: def(ScatterContext) thin -> None,
    ](
        mut self,
        context: Context,
        scatter_context: ScatterContext,
        length: Int,
        timed: Bool = False,
    ) -> PipelineTimes:
        """Compute then scatter each batch of [0, length), overlapping them when planned.

        `add` receives offsets into the whole result buffers, which hold two
        batches when the sweep is pipelined. With `timed`, the result holds
        the caller's time in `add` and `flush_batch`.

        `begin_batch` runs before the `add` calls of a batch and `flush_batch`
        after them, both on this thread. In a pipelined sweep `flush_batch`
        waits until the pool has finished the next batch; the batch's results
        stay in place until it returns.
        """
        if length > len(self.plan.cumulative) - 1:
            abort("parallel element sweep is longer than its plan")
        if not self.pipelined or length <= self.capacity:
            var times = PipelineTimes(0, 0)
            for start in range(0, length, self.capacity):
                var count = min(self.capacity, length - start)
                self.compute[Context, kernel](context, start, count)
                var scatter_start = 0
                if timed:
                    scatter_start = Int(perf_counter_ns())
                begin_batch(scatter_context)
                self.scatter[ScatterContext, add](scatter_context, start, count)
                flush_batch(scatter_context)
                if timed:
                    times.scatter_ns += Int(perf_counter_ns()) - scatter_start
            return times

        var matrices = unsafe_untrack(self.matrices.unsafe_ptr())
        var forces = unsafe_untrack(self.forces.unsafe_ptr())
        var scratch = unsafe_untrack(self._scratch.unsafe_ptr())
        var capacity = self.capacity
        var matrix_size = self.matrix_size
        var force_size = self.force_size
        var scratch_size = self._scratch_size

        def evaluate(index: Int, worker: Int, slot: Int) {imm}:
            kernel(
                context,
                index,
                worker,
                matrices.unsafe_offset(slot * matrix_size),
                forces.unsafe_offset(slot * force_size),
                scratch.unsafe_offset(worker * scratch_size),
            )

        def scatter_batch(start: Int, count: Int, first_slot: Int) {imm}:
            begin_batch(scatter_context)
            for local_idx in range(count):
                var slot = first_slot + local_idx
                add(scatter_context, start + local_idx, slot * matrix_size, slot * force_size)

        def flush() {imm}:
            flush_batch(scatter_context)

        return ordered_element_pipeline_flushed(
            self.plan, length, capacity, evaluate, scatter_batch, flush, timed
        )
