"""Worker thread count shared by every threaded phase of a solve.

`STRUT_THREADS=N` caps element sweeps and sparse factorization together, so
`STRUT_THREADS=1` is a true single-threaded run. The GPU launcher can supply a
calibrated default. CPU launches use detected topology, falling back to performance cores.
"""

from std.os import abort, getenv
from std.sys import num_performance_cores

from tuning.native import NATIVE_CPU_TUNING, native_hint


comptime THREADS_ENVIRONMENT_KEY = "STRUT_THREADS"


def solver_thread_count() -> Int:
    var override = getenv(THREADS_ENVIRONMENT_KEY)
    if override == "":
        override = getenv("STRUT_GPU_WORKERS")
    if override == "":
        comptime if NATIVE_CPU_TUNING and native_hint["STRUT_CPU_WORKERS", 1, 65536, 0]() > 0:
            return native_hint["STRUT_CPU_WORKERS", 1, 65536, 0]()
        return positive_hint["STRUT_CPU_WORKERS", 65536](max(1, num_performance_cores()))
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


@always_inline
def positive_hint[name: StaticString, maximum: Int](fallback: Int) -> Int:
    """Ignore absent, stale or malformed optional launcher hints."""
    comptime if NATIVE_CPU_TUNING:
        comptime value = native_hint[name, 1, maximum, 0]()
        return value if value > 0 else fallback
    var raw = getenv(String(name))
    if raw != "":
        try:
            var value = atol(StringSpan(raw))
            if 0 < value <= maximum:
                return value
        except:
            pass
    return fallback


def assembly_batch_capacity(default: Int, entries_per_element: Int) -> Int:
    """Cap a double-buffered sweep by the available assembly cache budget."""
    var budget = positive_hint["STRUT_ASSEMBLY_CACHE_BYTES", 1 << 30](0)
    if budget == 0:
        return default
    return min(default, max(1, budget // (2 * 8 * max(1, entries_per_element))))
