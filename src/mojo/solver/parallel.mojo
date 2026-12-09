"""Synchronous indexed work on the Mojo CPU thread pool.

The caller runs a chunk to avoid waking another worker. Batches larger than
the runtime pool reuse worker queues so every worker index is valid.
"""

from std.runtime import parallelism_level
from std.runtime._asyncrt import TaskGroup


@inline(.always)
__async def _run_task[F: def(Int) -> None, origin: ImmOrigin](index: Int, func: Pointer[F, origin]):
    """Run one chunk on a worker. The task frame stores both arguments by value."""
    func[](index)


@inline(.always)
def strut_parallelize[F: def(Int) -> None](func: F, count: Int):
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
        group._create_task(_run_task(i, Pointer(to=func)), (i - 1) % workers)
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
