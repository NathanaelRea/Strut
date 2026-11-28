"""Synchronous indexed work on the Mojo CPU thread pool.

The caller runs a chunk to avoid waking another worker. Batches larger than
the runtime pool reuse worker queues so every worker index is valid.
"""

from std.runtime import parallelism_level
from std.runtime._asyncrt import TaskGroup


@inline(.always)
def strut_parallelize[F: def(Int) -> None](func: F, count: Int):
    if count <= 0:
        return
    if count == 1:
        func(0)
        return

    @inline(.always)
    __async def task(index: Int) {imm}:
        func(index)

    var workers = parallelism_level()
    var group = TaskGroup()
    for i in range(1, count):
        group._create_task(task(i), (i - 1) % workers)
    func(0)
    group.wait()


@inline(.always)
def unsafe_untrack[
    mut: Bool, origin: Origin[mut=mut], T: AnyType, //
](ptr: Pointer[T, origin]) -> Pointer[T, UntrackedOrigin[mut=mut]]:
    """Borrow a raw pointer for a synchronous batch whose caller retains the storage."""
    return ptr.unsafe_origin_cast[UntrackedOrigin[mut=mut]]()
