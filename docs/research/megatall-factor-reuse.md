# Can MegaTall reuse unchanged LDLᵀ subtrees?

**Skip incremental subtree reuse for this workload.** At a typical earthquake
step boundary, a change in one of every seven stored entries reaches almost all
the expensive factor columns. The best of 499 boundaries leaves just 0.36% of
symbolic work clean. A predictor that can compute *changed* inputs exactly
and early would be a different experiment.

## Results

Strut #135 at `90407326`, MegaTall Model1, 10 gravity steps followed by 500
Newmark steps at 0.02 s, GPU backend, default ordering, compute only. The
existing #135 GPU binary came from `da7d7196` with identical Mojo sources.
The calibrated run chose 2,940 of 17,362 panels on the GPU and 10 factor
workers on a Ryzen 7 9800X3D and Radeon RX 9070 XT.

Each row averages transitions between successive numeric factorizations.
A boundary compares the previous step's **last factored matrix** with this
step's first. The accepted displacement can differ from the state at that
last factorization. No comparison crosses the gravity to earthquake reset.

| Transition | Count | Lower entries changed | Direct columns | Columns incl. ancestors | Symbolic FLOPs affected | Panels affected | FLOPs at panel granularity | GPU prefix FLOPs affected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earthquake step boundary | 499 | 14.16% | 56.31% | 85.98% | 99.765% | 81.86% | 99.787% | 99.747% |
| Second iteration within step | 345 | 13.75% | 55.61% | 85.53% | 99.756% | 81.24% | 99.778% | 99.740% |

- The first 30 earthquake steps all took one iteration. Step 135 was the
  first to require two iterations. Across 500 steps, 155 took one and 345
  took two. Gravity used two solves per factor. Totals were 855 numeric
  factors and 865 solves.
- Even over the first 30 earthquake steps, 99.82% of symbolic work was
  affected on average. No earthquake transition left the GPU prefix clean.
- As a sensitivity check, at every tenth earthquake boundary I counted only
  changes larger than 1% of the larger absolute entry value. That still
  marked 7.49% of entries and 99.54% of symbolic work on average. This
  threshold is diagnostic only. Ignoring those smaller changes would
  change the system being solved.

## How to interpret the data

The per-step measurements cover the earthquake stage. The
correction norms come from the linear solve before any line search. I
inferred boundaries from the case's NormDispIncr threshold of 0.05 and
checked the totals against the completed run. The [trace reader](../../benchmark/gpu/linear_trace.py)
provides the lower CSC pattern, effective matrices and corrections. Exclude
calibration records and start at the first 155,130-equation MegaTall pattern.

For each pattern, replay the [symbolic analysis](../../src/mojo/solver/sparse_ldlt.mojo#L4454)
with Auto ordering and postorder. The reconstructed counts match the solver
log for 3,898,182 lower entries, 41,673,855 factor entries, 17,362 panels
and 31,541,885,623 FLOPs. Compare the FP64 bit patterns of adjacent
matrices. Assign each changed slot (i, j) to min(inverse[i], inverse[j]),
then mark parents up to the root. Weight each marked column by the square
of its symbolic count minus one. For the panel estimate, charge every
column of a marked panel and propagate through panel parents. Normalize
the prefix estimate by its own symbolic work. This estimates dependency
closure. Actual factor differences and elapsed time can vary.
Rounding can hide changes and the kernels also pay for padding and transfers.

## GPU activity during the earthquake

A separate guarded run without trace writes recorded 18,287 samples of the
Radeon driver’s device-wide `gpu_busy_percent`, solver CPU ticks and step
progress, about 5.9 ms apart at the median. It produced the same factor and
solve totals. The two iteration groups inferred from the trace also separated
cleanly in this run. One-iteration steps lasted 127–222 ms and two-iteration
steps lasted 231–327 ms.

Mean GPU busy time was 40.9% weighted by sample interval. Integrating the
remaining fraction gives **128 ms idle equivalent per 217 ms earthquake
step** on average. CPU work averaged 1,724 core-ms per step. The analysis assigns
each sample interval to the step active at its start and uses the median
interval for the last sample. CPU ticks are summed across solver threads.

These are coarse estimates. Device utilization includes desktop activity,
driver averaging can span steps, and CPU ticks do not identify simultaneous
kernel gaps. The 128 ms cannot be treated as an available scheduling window.
The whole run, including gravity, spent 12.01 s in CPU triangular solves
(13.9 ms per solve). A stream timeline around that phase would be a good
first check for contiguous gaps.

## Follow-up

The [prototype measurements](megatall-gpu-experiments.md) include the
fiber and shell collection waits, a test of starting Steel02 early, and
paired timings with exact material and projection reuse. The early trial
hit on every eligible short-case boundary but slowed the run.

A localized-yielding model with a smaller weighted closure would be a
better test of incremental factorization. Preserve clean columns, replay
all incoming updates into dirty panels, recheck pivot scales and inertia,
and reset on failed factorization or plan changes. The
[device graph](../../src/mojo/gpu_targets/device/strut_gpu/ldlt.mojo#L497)
currently clears the whole device factor. It would need selective clearing
and scheduling before it could retain clean branches.
