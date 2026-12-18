"""Synchronous indexed work on the Mojo CPU thread pool.

The caller runs a chunk to avoid waking another worker. Batches larger than
the runtime pool reuse worker queues so every worker index is valid.

A chunk that runs on a worker must not start a batch of its own: waiting for
it could hold up a queue that batch needs. The caller's chunk 0 may, and then
passes `first_worker` past the queues the outer batch keeps busy.
"""

from tuning.parallel import (
    BULK_MIN_ELEMENTS,
    BULK_ELEMENTS_PER_WORKER,
)
from solver.threads import positive_hint, solver_thread_count
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.runtime import parallelism_level
from std.runtime._asyncrt import TaskGroup


@inline(.always)
__async def _run_task[F: def(Int) -> None, origin: ImmOrigin](index: Int, func: Pointer[F, origin]):
    """Run one chunk on a worker. The task frame stores both arguments by value."""
    func[](index)


@inline(.always)
def strut_parallelize[F: def(Int) -> None](func: F, count: Int, first_worker: Int = 0):
    """Run `func(0)` to `func(count - 1)` and return when all have finished.

    The caller runs chunk 0. Chunk `i > 0` starts on worker queue
    `(first_worker + i - 1) % parallelism_level()`.
    """
    if count <= 0:
        return
    if count == 1:
        func(0)
        return

    # Workers must only reach storage that lives until the join. `func` is the
    # caller's closure, alive until this call returns, so each task gets a
    # pointer to it. Do not start tasks from a local closure that captures
    # `func`: the task frames would point at that closure's captures, a local
    # of this function whose lifetime ends after the loop below. The compiler
    # could then reuse that stack slot in `func(0)` while workers still read it.
    var workers = parallelism_level()
    var group = TaskGroup()
    for i in range(1, count):
        group._create_task(_run_task(i, Pointer(to=func)), (first_worker + i - 1) % workers)
    func(0)
    group.wait()


@inline(.always)
def strut_parallelize_overlapped[
    F: def(Int) -> None, G: def() -> None
](func: F, count: Int, caller_first: G):
    """Run func(0..count-1) like strut_parallelize, with caller_first() on this thread first.

    The workers start on func(1..count-1), then this thread runs caller_first()
    and only then func(0). Chunk 0 therefore starts late, so func should share
    its work dynamically, for example by claiming chunks from an atomic counter.
    """
    if count <= 1:
        caller_first()
        if count == 1:
            func(0)
        return

    # Same rule as strut_parallelize: each task gets a pointer to `func`, the
    # caller's closure, which lives until this call returns after group.wait().
    var workers = parallelism_level()
    var group = TaskGroup()
    for i in range(1, count):
        group._create_task(_run_task(i, Pointer(to=func)), (i - 1) % workers)
    caller_first()
    func(0)
    group.wait()


@inline(.always)
def unsafe_untrack[
    mut: Bool, origin: Origin[mut=mut], T: AnyType, //
](ptr: Pointer[T, origin]) -> Pointer[T, UntrackedOrigin[mut=mut]]:
    """Borrow a raw pointer for a synchronous batch whose caller retains the storage."""
    return ptr.unsafe_origin_cast[UntrackedOrigin[mut=mut]]()


def bulk_workers(count: Int, threads: Int = 0) -> Int:
    """Workers for a memory-bound pass over `count` elements, at most
    `threads`, or the solver thread count when it is 0."""
    var crossover = positive_hint["STRUT_BULK_MIN_ELEMENTS", 1 << 26](BULK_MIN_ELEMENTS)
    if count < crossover:
        return 1
    # A measured two-worker crossover must actually admit two workers.
    var grain = positive_hint["STRUT_BULK_ELEMENTS_PER_WORKER", 1 << 26](
        min(BULK_ELEMENTS_PER_WORKER, max(1, crossover // 2))
    )
    var limit = threads if threads > 0 else solver_thread_count()
    var cap = positive_hint["STRUT_BULK_WORKERS", 65536](limit)
    return max(1, min(min(limit, cap), count // grain))


@always_inline
def bulk_begin(count: Int, worker: Int, workers: Int, align: Int = 1) -> Int:
    """First element of `worker`'s share of `count`, a multiple of `align`.
    The share ends where the next worker's begins, and the last at `count`."""
    if worker >= workers:
        return count
    return count * worker // workers // align * align


def parallel_memset_zero[
    T: AnyType
](ptr: Pointer[T, MutUntrackedOrigin], count: Int, threads: Int = 0):
    """Zero `count` elements from `ptr`, split as `bulk_workers` says."""
    if count <= 0:
        return
    var workers = bulk_workers(count, threads)
    if workers == 1:
        unsafe_memset_zero(ptr, count)
        return

    def zero(worker: Int) {imm}:
        var begin = bulk_begin(count, worker, workers)
        unsafe_memset_zero(ptr.unsafe_offset(begin), bulk_begin(count, worker + 1, workers) - begin)

    strut_parallelize(zero, workers)


def parallel_memcpy[
    T: AnyType
](
    dest: Pointer[T, MutUntrackedOrigin],
    src: Pointer[T, ImmUntrackedOrigin],
    count: Int,
    threads: Int = 0,
):
    """Copy `count` elements between buffers that do not overlap, split as
    `bulk_workers` says."""
    if count <= 0:
        return
    var workers = bulk_workers(count, threads)
    if workers == 1:
        unsafe_memcpy(dest=dest, src=src, count=count)
        return

    def copy(worker: Int) {imm}:
        var begin = bulk_begin(count, worker, workers)
        unsafe_memcpy(
            dest=dest.unsafe_offset(begin),
            src=src.unsafe_offset(begin),
            count=bulk_begin(count, worker + 1, workers) - begin,
        )

    strut_parallelize(copy, workers)
