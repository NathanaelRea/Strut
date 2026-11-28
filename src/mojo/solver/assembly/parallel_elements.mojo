"""Bounded compute-then-scatter storage for element assembly.

Workers compute contiguous ranges. Each has one exclusive scratch slice and
writes one exclusive matrix and force slice per element. The caller gives each
element exclusive ownership of any mutable constitutive state it accesses and
keeps all captured buffers alive and at fixed addresses until compute returns.
Scatter runs synchronously in original element order on the caller's thread.
"""

from solver.parallel import strut_parallelize, unsafe_untrack
from std.collections import List
from std.os import abort

from solver.threads import element_worker_count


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
        self.matrices = []
        self.forces = []
        self._scratch = []
        self.matrices.resize(capacity * matrix_size, 0.0)
        self.forces.resize(capacity * force_size, 0.0)

    def prepare_scratch(mut self):
        var count = len(self.plan.cumulative) - 1
        var workers = self.plan.worker_count(0, count)
        self._scratch.resize(workers * self._scratch_size, 0.0)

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
