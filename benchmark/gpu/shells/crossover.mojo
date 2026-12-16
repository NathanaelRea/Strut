"""Find where device layered-shell sections overtake the configured CPU workers.

Each case is a wall of ShellMITC4-like elements with two representative sections
from MegaTall Model1: 12 ConcreteS layers with 6 or 4 Steel02 PlateRebar
layers, at the model's thicknesses and material constants. Of every 16,616 elements,
1,360 use 18 layers and 15,256 use 16, matching the model's counts. Model1 has 16,616
shells, so 66,464 Gauss points. Both sides walk the same cyclic strain history
that cracks and crushes the concrete and yields and reverses the rebar, with
one trial and one commit per increment.

- Host: the solver's `layered_shell_set_trial_batch[True, points]`, one call
  per element on `workers` threads through `strut_parallelize`, into
  per-thread stress and tangent scratch as the shell kernels use it. The trial
  time also covers storing the 33 terms per Gauss point for the comparison.
  The commit is `ShellRebarBank.commit` plus the ConcreteS loop of
  `ShellAssemblyCache.commit_layered_states`.
- Device: `ShellLayerDevice` of `strut_shells`, one instance per Gauss point
  with resident history. Every increment runs the trial twice, which the
  device and the host both allow without a commit in between. The second run
  synchronizes after the strain upload, the sweep and the response download,
  for `gpu_upload_ms`, `gpu_sweep_ms` and `gpu_download_ms`. The first run
  enqueues all three and synchronizes once, for `gpu_trial_ms`. The commit
  time covers the commit sweep and a synchronize, which a solver would overlap
  with host work.

Setup, the warmup increments and the response comparison are not timed. All
33 terms of every Gauss point are compared after every trial, warmup included,
so a device history that drifts from the host fails the case. The device takes
`sin` and `cos` from the stress components where the host calls `atan2` and
`sincos`, so the comparison uses a tolerance of `_TOLERANCE` relative to the
largest stress or tangent term of the point. An untimed retry then abandons a
trial and repeats the committed strain with and without a revert. ConcreteS
keeps the crack strain of an abandoned trial, as OpenSees does: its
`revertToLastCommit` returns without restoring `cStrain`.

    crossover [steps=8] [warmup=2] [workers=solver default] [element_points=4] [points...]

`element_points` is 4 (ShellMITC4) or 9 (ShellMITC9) and sets how many Gauss
points one host call updates. Each `points` argument is a Gauss point count,
rounded down to whole elements.

One line per case, as `key=value` fields after the word `crossover`. Times
are milliseconds per increment: the mean over the timed increments, and the
fastest increment as `*_min_ms`. `ratio` is `cpu_ms / gpu_ms` for trial plus
commit and `ratio_trial` the same for the trial alone, so the device wins
above 1. `cracked` and `reversed` count ConcreteS states with a committed
crack strain and rebar points with a committed reversal at the end.
"""

from std.collections import List
from std.ffi import external_call
from std.sys import argv
from solver.threads import solver_thread_count
from solver.shell_calibration import measure_shell_case


def main() raises:
    var args = argv()
    var steps = Int(args[1]) if len(args) > 1 else 8
    var warmup = Int(args[2]) if len(args) > 2 else 2
    var workers = Int(args[3]) if len(args) > 3 else solver_thread_count()
    var element_points = Int(args[4]) if len(args) > 4 else 4
    var sizes: List[Int] = []
    for i in range(5, len(args)):
        sizes.append(Int(args[i]))
    if len(sizes) == 0:
        # 66,464 is Model1: 16,616 ShellMITC4 elements.
        var defaults: List[Int] = [4096, 16384, 33232, 66464, 132928, 265856]
        sizes.extend(defaults^)
    if steps <= 0 or warmup < 0 or workers <= 0:
        raise Error("steps and workers must be positive")
    if element_points != 4 and element_points != 9:
        raise Error("element_points must be 4 or 9")

    # The host commit sizes its own batch from STRUT_THREADS.
    var key = String("STRUT_THREADS")
    var threads = String(workers)
    _ = external_call["setenv", Int32](
        key.as_c_string_span().ptr(), threads.as_c_string_span().ptr(), Int32(1)
    )

    var valid = True
    for size in sizes:
        if element_points == 4:
            if not measure_shell_case[4, True](size, warmup, steps, workers):
                valid = False
        elif not measure_shell_case[9, True](size, warmup, steps, workers):
            valid = False
    if not valid:
        raise Error("device responses differ from the host")
