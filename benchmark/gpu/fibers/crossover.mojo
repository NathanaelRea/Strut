"""Find where device fiber sections overtake the configured CPU workers, per material family.

Each case is one homogeneous 3D fiber section (Steel02, Concrete01 or
Concrete02) with `instances` copies. Both sides walk the same deformation
history, one trial and one commit per increment.

- Host: the compiled SIMD section of `sections/fiber3d.mojo` with deferred
  history. Trials run on `workers` threads through `strut_parallelize` and
  store the nine response terms per instance. The commit is
  `fiber_section3d_commit_runtime_all`, which re-evaluates the fibers.
- Device: `FiberDevice`. The trial time covers the deformation upload, the
  sweep, the response download and the synchronize. The commit time covers the
  commit sweep and a synchronize, which a solver would overlap with host work.

Setup, the warmup increments and the response comparison are not timed.

    crossover [fibers=48] [steps=4] [warmup=2] [workers=solver default] [families=012] [slots...]

One line per case, as `key=value` fields after the word `crossover`. Times
are milliseconds per increment: the mean over the timed increments, and the
fastest increment as `*_min_ms`. `ratio` is `cpu_ms / gpu_ms`, so the device
wins above 1.
"""

from std.ffi import external_call
from std.sys import argv
from solver.threads import solver_thread_count
from solver.fiber_calibration import measure_fiber_case


def main() raises:
    var args = argv()
    var fibers = Int(args[1]) if len(args) > 1 else 48
    var steps = Int(args[2]) if len(args) > 2 else 4
    var warmup = Int(args[3]) if len(args) > 3 else 2
    var workers = Int(args[4]) if len(args) > 4 else solver_thread_count()
    var families = String(args[5]) if len(args) > 5 else String("012")
    var sizes: List[Int] = []
    for i in range(6, len(args)):
        sizes.append(Int(args[i]))
    if len(sizes) == 0:
        var defaults: List[Int] = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152]
        sizes.extend(defaults^)
    if fibers <= 0 or fibers % 8 != 0 or steps <= 0 or warmup < 0 or workers <= 0:
        raise Error("fibers must be a multiple of 8, and steps and workers positive")

    # The host commit sizes its own batch from STRUT_THREADS.
    var key = String("STRUT_THREADS")
    var threads = String(workers)
    _ = external_call["setenv", Int32](
        key.as_c_string_span().ptr(), threads.as_c_string_span().ptr(), Int32(1)
    )

    var valid = True
    for family in range(3):
        if families.find(String(family)) < 0:
            continue
        for slots in sizes:
            if not measure_fiber_case(family, fibers, slots, warmup, steps, workers):
                valid = False
    if not valid:
        raise Error("device responses differ from the host")
