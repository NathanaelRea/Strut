"""Worker thread count shared by every threaded phase of a solve.

`STRUT_THREADS=N` caps element sweeps and sparse factorization together, so
`STRUT_THREADS=1` is a true single-threaded run. The GPU launcher can supply a
calibrated default. Other runs use performance cores.
"""

from std.os import abort, getenv
from std.sys import num_performance_cores


comptime THREADS_ENVIRONMENT_KEY = "STRUT_THREADS"


def solver_thread_count() -> Int:
    var override = getenv(THREADS_ENVIRONMENT_KEY)
    if override == "":
        override = getenv("STRUT_GPU_WORKERS")
    if override == "":
        return max(1, num_performance_cores())
    try:
        var threads = atol(StringSpan(override))
        if threads > 0:
            return threads
    except:
        pass
    abort(THREADS_ENVIRONMENT_KEY + " must be a positive integer")


def element_worker_count(items: Int, work: Int, minimum_work: Int, mut threads: Int) -> Int:
    """Resolve the runtime limit only for a sweep large enough to use it."""
    var useful = min(items, work // minimum_work)
    if useful < 2:
        return 1
    if threads == 0:
        threads = solver_thread_count()
    return min(threads, useful)
