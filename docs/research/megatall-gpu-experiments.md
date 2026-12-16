# MegaTall GPU experiments after #135

Across ten pairs per case against #135, the prototype changes
reduced analysis time by a median of 3.27% for 40 steps and 2.66% for
510 steps. Starting the next material trial early slowed the short run.
The faster path skips work when the actual projected inputs match.

[The matrix trace](megatall-factor-reuse.md) found very little exact factor
reuse. At earthquake step boundaries, 14.16% of the stored lower triangle
changed, reaching 99.765% of the symbolic factor work after propagation.
We therefore tested whether the first material sweep after a commit could
start early or skip work.

## What paid off

- **Single-group Steel02 batches.** Compare every projected axial strain
  and both curvatures by bits. On a match immediately after commit, publish
  the previous nine section sums again. Zero strain increment leaves the
  committed Steel02 reversal parameters unchanged. A separate instrumented
  510-step run recomputed the 84,930-instance batch on all 509 matching
  transitions. Every response term matched bit for bit. A mixed batch
  folds other materials into its first output buffer and stays on the
  original path.
- **Layered shells.** The fixed geometry and DOF map let the GPU retain
  its input strains when every displacement bit matches after commit.
  An instrumented run matched on 509 of 509 transitions for 66,464
  integration points. The actual material trial still runs. ConcreteS
  retains trial crack strain through revert, so a guessed trial could
  affect subsequent results. Revert disables both reuse paths.
- **CPU work on the GPU path.** Scatter fully active unit-coefficient
  element rows using one ownership check per unsplit row. Group four
  diagonal pivots in the forward solve and update independent rows with
  SIMD, retaining the subtraction order for each row. For sparse mass
  and damping limited to mass and committed stiffness, walk the gaps
  between mass entries without selecting damping terms at every slot.

## Experiments left out of the solver

A prototype queued Steel02 trials immediately after commit and checked
the projected inputs before accepting the output. In four 40-step runs
both eligible batches matched on all 39 boundaries. Median compute-only
analysis time rose from 6.163 s to 6.273 s. An instrumented control run
spent just 42.78 ms total waiting at 364 fiber collections, and 0.824 ms
at 91 shell collections. Those are host wait times. CPU assembly already
overlaps most of the material kernels. Even perfect prediction could hide
only a small part of the elapsed time.

| 40-step prototype, four runs per configuration | Median analysis (s) |
| --- | ---: |
| All switches off | 6.163 |
| Queue early Steel02 trials | 6.273 |
| Reuse single-group Steel02 response | 6.102 |
| Specialize committed damping residual | 6.085 |
| Block forward solve | 6.106 |
| Reuse, damping and forward solve together | 5.997 |

These exploratory runs alternated the configuration order. The differences
between individual changes are small relative to run variation. Later
probes tried pinned input staging and retaining an extra copy of trial
history for a cheaper commit. Neither justified keeping the extra storage.
A replay of 40 matrices and 50 solves also tested 11 combinations of GPU
prefix and worker count, twice in opposite order. All completed without
rejected factors or flagged solutions. The larger GPU prefixes gave no
consistent advantage. The normal calibrated cut remains in use.

The last prototype avoided reading the opposite diagonal when two entries
already met SparseSYM's absolute tolerance. A microbenchmark reconstructed
a perfectly symmetric matrix from the first lower triangle. It reduced
mean load time from 3.20 to 1.91 ms, but real assembly can produce
different low bits in the two triangles. Across six direct 510-step pairs
the shortcut won twice and raised median analysis time from 97.40 to
97.61 s. We dropped it.

## Paired measurements

**The prototype build reduced analysis time by a median of 3.27% per pair
on the short case and 2.66% on the long case.** The short case misses
all 345 extra Newton iterations in the longer run. Use the longer case
when estimating savings on nonlinear earthquake histories.

| Case | #135 median analysis | Retained median analysis | Median paired reduction | Pairs faster | Median paired reduction in total case time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 gravity + 30 earthquake | 5.959 s | 5.715 s | 3.27% | 10/10 | 2.89% |
| 10 gravity + 500 earthquake | 100.905 s | 98.062 s | 2.66% | 8/10 | 2.66% |

Each percentage is the median of ten within-round reductions,
`100 × (1 − prototype / baseline)`. The two time columns take medians
independently. Pairing helps account for changes in load on a shared
desktop. The long pairs ranged from 4.23% slower to 4.52% faster.
The first four were split two wins each. The last six all improved, by
2.32 to 4.52 s. The measured range is important when judging small changes.

On the long case the median paired time outside the symbolic, numeric and
solve timers fell 6.25%. That includes assembly, material sweeps, residuals
and matrix loading. Triangular solve time fell 1.69%. Numeric factor time
**rose 0.97%** and was lower in only one pair. The factor algorithm and
GPU partition were unchanged. The experiment does not isolate a cause
for the factor timing difference.

### Test conditions and data

The experiments used the direct GPU build
on a Ryzen 7 9800X3D and Radeon RX 9070 XT. The #135 baseline was built
from `da7d7196` with the same Mojo sources as `90407326`. Both builds used
eight assembly workers, ten factor workers and a calibrated GPU prefix
of 2,940 out of 17,362 panels. Each round used identical inputs and all
371 recorders. Analysis excludes parsing, model building and final file
writing. Case time includes those phases and excludes process startup
and the GPU guard.

The first series alternated #135 and the prototype for four pairs per
case. A second series tested all six orders of #135, the prototype and
the symmetry shortcut on the short case. We also ran six more long
pairs comparing #135 and the prototype in alternating order. The table
includes every round that tested both builds and excludes runs that
only compared one of them with the symmetry shortcut.

All direct pairs had the same factor and solve counts (40/50 and 855/865).
Every recorder had the same shape and finite values. The maximum scaled
difference was below 2.19 × 10⁻¹¹ on short runs and 1.46 × 10⁻¹¹ on long
runs. For each recorder family and column, divide the maximum absolute
difference by the baseline peak, floored at one millionth of the peak
in its three-column group. A zero scale requires exact equality. GPU
accumulation order can change low bits. The full recorder files differed
at byte level even though the isolated reuse checks were bit-exact.

### CPU cross-check

With eight CPU workers and the same 510-step case, every one of the
371 files was byte-identical across both builds in both execution orders.
The #135 and prototype analysis times were 125.834 and 121.334 s in the
first pair, then 123.415 and 121.464 s with the order reversed. These
checks used the GPU-capable executables with `--backend cpu`. The
standalone CPU build also produced identical files in 121.190 s.
Comparing that CPU reference with all ten prototype long GPU runs gave
a maximum scaled difference below 9.76 × 10⁻¹¹.

The [factor scheduling follow-up](megatall-factor-scheduling.md) tests a wider
range of worker counts against this prototype build.

## Benchmark procedure

The experimental solver changes stayed local. These commands describe
how the runs were timed. Building #135 alone reproduces only the control.

Build each revision with `uv run python scripts/build_mojo_solver.py --gpu`.
Use `uv run python scripts/build_megatall_benchmark_case.py --transient-steps 30`
and repeat with 500. Keep gravity at 10. Run each solver with
`uv run scripts/gpu_guard.py --wait -- <binary> --input <case> --output <fresh-directory> --backend gpu`.
Use the same calibrated GPU environment for both revisions. Check the
reported partition with `STRUT_VERBOSE=1`, enable `STRUT_LDLT_TIMING=1`
and collect the phase timings from each output directory. The calibration
on this machine used thresholds of 1,999,968 Steel02 slots, 3,999,984 slots
for each concrete family, 65,536 shell points and 249,984 overlap slots.
Local GPU checks exercised the material paths on small inputs, including
repeated and rejected trials.
