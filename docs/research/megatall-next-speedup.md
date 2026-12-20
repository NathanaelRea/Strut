# What would it take to double MegaTall performance again?

**The integrated solver cut wall time by 14.5–16.6% in two 400-step pairs.**
All 152,110 responses matched the baseline byte for byte. See the
[integrated solver checks](#integrated-solver-checks) for both run orders.
The changes reduce repeated element evaluation, history traffic and
intermediate matrix passes. Even making assembly free would fall far
short of 2×. I would first test whether a different factor graph can
reduce work enough to justify the rest of the redesign.

The [published 400-step comparison](megatall-benchmark.md#the-400-step-benchmark)
was 108.98 s for Strut and 418.97 s for patched OpenSeesSP. Another 2×
or 3× means **54.49 s or 36.33 s** including input, gravity and recorders.
The numerical checks below use the published OpenSees, SP and Strut files.
SP was not timed again. All new experiments used CPU code on the same
Ryzen 7 9800X3D. The published comparison remains the historical baseline.

[Scatter timers](#how-much-of-scatter-is-synchronization) · [Memory traffic](#which-passes-move-the-data) ·
[Cost targets](#cost-of-one-more-doubling) · [Predictor reuse](#reuse-the-accepted-tangent-at-the-predictor) ·
[Next experiments](#next-decisions)

## End-to-end measurements

Each process read the same grouped Tcl model, took 10 gravity and 400
earthquake steps and wrote three recorders. The timer included launch
and exit. The baseline was `3ec741f9`. Earlier experimental builds
were based on `286e9924`. The only solver source differences between
those two baselines are optional transient timers, disabled here.
I checked the build fingerprints of the reused binaries against their
source trees. The new row and geometry experiments used a separate
build with the baseline timers. The build used four compiler threads for
the prototype and two for the control. Both ran with eight solver threads.

| Eight threads | Process wall | Process CPU | Other busy CPUs |
| --- | ---: | ---: | ---: |
| Baseline, first two trials | 159.80, 147.02 s | 923.87, 711.10 s | 6.07, 5.58 |
| Combined changes, dynamic spans | 106.81 s | 676.67 s | 3.42 |
| Combined changes, cached rows and shared geometry | 252.66 s | 652.04 s | 11.59 |
| Combined changes, cached rows | 97.45 s | 629.63 s | 2.01 |
| Baseline, third trial | 184.56 s | 907.73 s | 7.34 |
| Combined changes, cached rows, repeat | 90.00 s | 592.89 s | 0.91 |
| Baseline, immediately following repeat | 105.16 s | 702.10 s | 0.37 |

The last two trials are the only adjacent complete comparison at low
background load. **105.16 → 90.00 s gives 1.17×**, with 14.4% less wall
time and 15.6% less process CPU time. The candidate ran first in this pair.
It had more competition than its control. This is one observation, with
no estimate of run-to-run variability. The other trials validate the outputs but their
timing differences are confounded by background load. Do not divide
the slowest baseline by the fastest candidate.

The prototype took 90.0044 s. The historical SP time divided by that
is **4.65×**. Even after these savings, the prototype would need another
**1.65×** to hit 54.49 s or **2.48×** to hit 36.33 s. These results do
not isolate the effect of cached rows. They include the earlier work
on element responses, assembly, state and the linear solve.

Other CPU activity is the change in machine-wide busy CPU seconds from
`/proc/stat`, less the timed process tree's user and system CPU seconds,
divided by elapsed time. It estimates competing logical CPUs, including
desktop and system activity. It cannot correct for clock rate, cache
interference or when a job ran. The [run log](megatall-data/opportunity-runs.csv)
keeps the trials under load. The names give build, threads, earthquake
steps, measurement mode and trial. For the new variant, `d` uses dynamic
spans, `r` uses cached rows and `g` adds shared geometry. A blank numeric
timer means the diagnostic was off.

### Numerical checks

All 400-step runs produced identical bytes for every recorded response
and time stamp against both published Strut CPU runs. There are 410 rows
of 116 reactions, 128 story displacements and 127 drifts, or **152,110
values**. The worst absolute errors divided by the corresponding archived
reference group peak were **1.34, 2.60 and 4.86 ppm** respectively against
both serial OpenSees and eight-rank SP. The short runs matched the same 40-row prefix.
Those include fresh executions of the prototype with both switches
at one, two, four and eight threads. This tests the benchmark's output
precision. It leaves possible differences below that precision, other
thread counts, reversals and rollback paths outside this comparison.

With both experimental switches enabled, the targeted test run passed
all seven [MegaTall slices](../../tests/validation/test_megatall_slices.py)
against pinned OpenSees, including near-collapse, cracking and seismic
cases. All three [condensation tests](../../tests/unit/test_trace_condensation.py)
passed. Those runs only tested the experimental build.

## Integrated solver checks

We repeated the eight-thread, 400-step benchmark with the integrated
CPU solver and the same control binary. The solver sources in `b411fc62`
and the control revision `3ec741f9` are identical. Both processes include
input, gravity and output. The [run log](megatall-data/opportunity-runs.csv)
labels these builds `control` and `integrated`.

| Run order | Control | Integrated | Wall time saved | Other busy CPUs, control / integrated |
| --- | ---: | ---: | ---: | ---: |
| Integrated first | 107.09 s | 89.35 s | 16.6% | 0.76 / 0.80 |
| Control first | 112.98 s | 96.55 s | 14.5% | 1.62 / 2.17 |

The paired speedups were 1.20× and 1.17×. The second pair had more
background activity. Dividing the archived SP time by the two new times
gives 4.69× and 4.34×. These ratios use a historical reference. Both
pairs matched the archived one- and eight-thread Strut recorder files
byte for byte, with the same peak-normalized errors against OpenSees
and SP as the prototype.

We also ran the integrated solver from a fresh process at one, two, four
and eight threads on the 30-step case. All three output files were identical
across thread counts. The seven [MegaTall slices](../../tests/validation/test_megatall_slices.py)
passed against pinned OpenSees. The [predictor regression](../../tests/unit/test_predictor_reuse.py)
additionally compares binary tangents, right-hand sides and solutions with
eager history under Newton and NewtonLineSearch.

For the [1,000-step accuracy check](megatall-benchmark.md#the-1000-step-check)
we used the original tolerance of 0.05 and 17-digit recorder files.
The eight-thread run matched the archived Strut runs at one and eight
threads byte for byte, including gravity (374,710 values). The largest
earthquake difference relative to each group's reference peak was below
0.00012 ppm against both archived UmfPack + Plain and Mumps + RCM runs at
the same tolerance. This compares implementations at a fixed tolerance.
The [difference from the tighter reference](megatall-benchmark.md#the-1000-step-check)
still applies.

We counted the `STRUT_LDLT_TIMING=1` numeric factor lines between successive
Tcl step markers in this run. The 10 gravity factors were followed by
1,845 earthquake factors. Counts matched the OpenSees and SP iteration
logs on all 1,000 steps. This instrumented run is excluded from the timing
comparison.

The default Tcl and Python parity suites recorded 1,246 passes, six skips
and 45 expected failures. On Fedora 44 without ARPACK, seven Ex5 and Ex6
frame cases and two RockingBC cases initially failed. The control binary
reproduced all nine failures with byte-identical output. Loading Ubuntu
24.04's baseline AMD, UMFPACK and ARPACK libraries for the test process
resolved all nine at the original tolerances. See the
[parity harness notes](../parity-harness-triage.md#rockingbc-dependencies)
for the eigensolver dependency.

The CPU solver uses the cached row assignment, deferred fiber history,
compact layered-shell history, eligible predictor reuse, streamed Newmark
load and first forward solve. Shared geometry and cache-sized factor windows
remain experiments.

The [scatter plan](../../src/mojo/solver/sparse_pattern.mojo) retains
at most one sweep's worth of row spans for reuse across steps.
Every destination has a single owner. Each worker
visits its contributions in insertion order and reads the current
coefficients. A changed sequence or worker count requires a new plan.
Unsupported layouts use the original ordered accumulation.

The [predictor](../../src/mojo/solver/run_case/analysis/transient_nonlinear.mojo)
requires a full accepted tangent and bitwise-equal displacements in a
fixed-step Newmark analysis. It reuses only eligible frame and truss
responses. Shell forces still require a fresh trial. Retries and worker
queries discard the snapshot. On qualifying models the frame buffers hold
156 doubles per 3D frame, about 37.6 MB for 30,166 frames, plus metadata,
truss results and a displacement vector. This storage stays fixed across
steps. The assembly cache budget controls batch size separately.

The [linear solver](../../src/mojo/solver/sparse_ldlt.mojo) consumes the
first right-hand side during eligible CPU supernodal factorizations.
Factor reuse still needs a fresh forward solve. Tests compare the fused
and ordinary paths bit for bit, including the binary linear trace.

## What the prototypes change

The baseline CPU path ran matrix scatter in parallel. It assigns
slot intervals to workers, each of which scans the batch in element order.
If an element crosses an interval boundary, the worker tests term-row
ranges and may test every destination slot. The parallel pipeline overlaps
**queuing** these matrices with computing the next batch. The actual
[flush waits for those workers](../../src/mojo/solver/assembly/parallel_elements.mojo#L207).
The cost of a serial loop, a worker stall and the duration of a flush are
different measurements.

| Experiment | Mechanism | What must stay true |
| --- | --- | --- |
| Row spans | Assign whole reduced rows to blocks. Split each incoming matrix into ordered spans, dynamically claim blocks and compress verified runs of six consecutive slots. | A given slot sees the original summation order, including repeated transformed terms. The compact path checks contiguity. |
| Cached assignment (new trial) | Count the pairs reaching each reduced row, charging one operation for a unit pair and three for a transformed pair. Assign rows to workers by the midpoint of their cumulative cost. Store consecutive spans in insertion order. | The first element indexes a candidate plan. Match every element, in order, and the worker count. Recheck eligibility and fetch current pointers and coefficients. Fall back on column-first or non-flat expansions. The row mapping belongs to one assembler. |
| Shared shell geometry (new trial) | Hash each fixed four-node shell's immutable Gauss data once, then compare every FP64 bit before reusing its offset. Keep the original allocation to isolate read locality. | Only geometry is shared. Each element keeps its history, result and material offsets. Exclude thermal, alternative, noncontiguous and GPU layouts. |
| Fiber, shell and predictor changes | Batch history work, defer eligible committed histories until evaluation, compact shell state and replay eligible beam and truss responses at bitwise-equal displacements. | Commit and revert semantics, energy reads, queries and retries are observable. A cache hit on an element response does not waive an owed history update. |
| Newmark load and first right-hand side | Form effective entries while loading symmetric storage. Carry the first RHS through factor tasks using ordered forward contributions. | Keep the lower triangle choice, asymmetry check and pivot rejection. Preserve source order in each forward sum and the ordinary path for additional RHSs. |
| Cache-sized factor windows | Prioritize ready work within a postorder window sized by shared cache per worker. | Keep update order within each panel. Measure elapsed time as well as cache fills. Improving locality can leave fewer ready tasks. |

The combined prototype includes row spans, both matrix and solve changes,
state work and predictor reuse. The cached-row variant replaces dynamic
scheduling with a fixed assignment. The geometry variant also shares
geometry. None of these combinations includes the window experiment.

### How much of scatter is synchronization?

The short case kept 10 gravity and 30 earthquake steps. Four instrumented
runs alternated the dynamic spans and cached assignment in A, B, B, A
order in the **same binary**. All runs measured 3,408 parallel flushes.
The trials below use summed monotonic-clock intervals, in seconds. Each
worker times its own loop. The maximum and mean are taken within each
flush before summing across flushes.

| Run | Planning | Dispatch through join | Longest worker | Mean worker | Process |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamic A1 | 0.087 | 0.589 | 0.566 | 0.386 | 9.498 |
| Cached B1 | 0.029 | 0.473 | 0.458 | 0.405 | 8.740 |
| Cached B2 | 0.028 | 0.480 | 0.464 | 0.407 | 8.816 |
| Dynamic A2 | 0.081 | 0.571 | 0.547 | 0.377 | 8.893 |

The two-run means for planning plus dispatch through join fell from 664
to 505 ms. The longest worker fell by 96 ms even though mean worker time
rose by 25 ms. Shell dispatch alone fell from 310 to 238 ms. Planning
includes validating every batch and building new plans. Worker loops
include any atomic claims, cache misses and descheduling. The interval
outside the longest worker averaged about **24 ms for all dynamic flushes**
and **16 ms for all cached flushes**, including launch, late starts, join
and probe overhead. A faster barrier on this path has little room left.
This does not measure waits in the factorization scheduler.

Only the 160 ms phase saving repeated at roughly the same magnitude.
Other processes used the equivalent of 1.66, 0.71, 0.89 and 0.66 logical
CPUs respectively. The A1 process time is particularly exposed to that
difference. Do not attribute the entire process difference to scatter.

The geometry trial found **2,274 distinct blocks among 16,616 shells**.
At 868 doubles per block, the addressable geometry on the hot path fell
from 115.38 MB to 15.79 MB. This changes the set of addresses used in
a sweep. It does not reduce the allocated bytes in this prototype.
One instrumented cached run with sharing took 8.944 s. The two without
sharing took 8.740 and 8.816 s. A smaller working set alone does not make
a case for enabling it.

All 29 eligible predictors in the short trace reported 30,166 reused
frame responses and 3,568 truss responses, with history updates still
pending for 88,650 section instances. The eligibility check includes
a bitwise displacement comparison. This avoids element evaluation but
still sends the contributions through the assembler.

## Which passes move the data?

I sampled user-mode cycles, instructions and L2 fills in separate
30-step diagnostic processes. Each run includes startup, 10 gravity
steps, 40 numeric factors in total and all three recorders. The
[per-symbol groups](megatall-data/opportunity-samples.csv) use exclusive
instruction addresses. Each L2 event counts as 64 bytes. The event
includes fills sourced from local DRAM or MMIO, including prefetch effects.
It misses writeback traffic and cache-to-cache transfers. Attribution
can shift with inlining, instruction skid and work moved into a caller.
Use totals to check apparent wins in a single routine. These counts
cannot establish that the memory controller is saturated.

All builds used eight threads except the first row. Ginst means billions
of retired instructions. The remaining columns are **estimated GB of
local-DRAM or MMIO L2 fills**. State + frame combines commit, shell
rebar bank and 3D frame and fiber symbols. Newmark + load groups
`TransientSparseMatrices` and symmetric pattern loads. Forward covers
parallel forward kernels, which do not appear separately in the serial
profile. Updates covers `apply_updates` only. Other routines contribute
to the totals. The first 8-thread baseline had 4.21 other CPUs busy.
The displayed repeat had 0.93.

| Build | Ginst | Scatter Ginst | All fills | Scatter | State + frame | Newmark + load | Forward | Updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1t | 358.4 | 7.4 | 203.3 | 8.7 | 62.7 | 24.4 | — | 5.7 |
| Baseline 8t (repeat) | 428.4 | 38.9 | 216.5 | 16.3 | 61.3 | 23.3 | 18.1 | 19.0 |
| Row spans | 400.1 | 9.7 | 213.0 | 13.3 | 61.3 | 23.2 | 18.1 | 18.4 |
| Cached factor windows | 425.0 | 38.7 | 203.3 | 16.0 | 61.2 | 23.0 | 17.5 | 7.1 |
| Fiber history | 423.6 | 39.7 | 198.1 | 15.7 | 46.9 | 22.9 | 17.9 | 17.3 |
| Shell history | 428.3 | 40.0 | 207.0 | 16.1 | 57.4 | 23.0 | 18.0 | 17.6 |
| Fused forward solve | 426.3 | 39.4 | 202.0 | 15.7 | 61.2 | 23.1 | 7.7 | 16.6 |
| Streamed matrix | 409.7 | 39.3 | 209.5 | 16.3 | 61.1 | 17.8 | 18.1 | 17.8 |
| Combined, row spans | 377.3 | 9.7 | 163.8 | 13.7 | 32.6 | 17.6 | 7.7 | 17.6 |
| Combined, cached rows | 368.7 | 8.9 | 166.1 | 13.1 | 32.8 | 17.9 | 7.9 | 18.9 |
| Plus shared geometry | 367.7 | 8.8 | 154.8 | 13.0 | 32.5 | 17.6 | 7.7 | 17.9 |

Three differences matter for design.

* **Scatter burns instructions on redundant visits.** The extra 31.5 billion
  instructions in its parallel path account for about 45% of the 70 billion
  instruction increase from one to eight threads. Row spans get close to
  serial instruction count, yet fills remain about 50% above serial. Fixed
  rows help the longest worker. They leave roughly the same bytes to move.
* **Charge deferred work to the next trial.** In the fiber-only experiment,
  commit and rebar-bank fills dropped from 25.31 to 7.50 GB. Frame and fiber
  evaluation rose from 35.97 to 39.35 GB. The combined change, which can also
  skip repeated evaluations, reduced the two groups together to 32.82 GB.
  In the same run backward-panel fills stayed near 15 GB. Fusing the first
  forward pass helps only one direction.
* **Count the entire pipeline.** The streamed Newmark path replaces a full
  effective matrix pass and changes the residual loop. Together these
  routines fell from 28.72 to 13.43 billion instructions. The combined
  cached-row run removed about 14% of total instructions and 23% of
  estimated fills versus the repeat baseline. Sharing geometry additionally
  dropped shell-symbol fills from 19.69 to 11.44 GB in separate short runs,
  with no clear benefit in the instrumented wall trials above.

As a bandwidth control I added two 256 MiB FP64 arrays into a third with
NumPy, using disjoint contiguous slices, a persistent thread pool and
12 timed passes after two warmups. In 1, 8, 8, 1 order, median logical
rates counting two reads and a write were 44.0, 49.1, 46.8 and 46.2 GB/s.
A single worker came close to the aggregate streaming rate. A streaming
pass is unlikely to scale like a compute kernel. Sparse access, mixed
reads and writes and processor caching differ from this control.

### Factor scheduling and triangular solves

The windowed schedule used the same factor graph and **159.8 billion**
instructions in `apply_updates`, close to 160.3 billion for the row-only
build with the standard factor schedule. The two diagnostics had 0.53
and 0.87 other CPUs busy. Estimated fills in that routine fell from
18.42 to 7.13 GB. Total numeric time moved much less, from 2.450 to
2.356 s for 40 calls. These builds also differ in scatter code. Treat
this as motivation to measure scheduling on top of the combined prototype.
The postorder window changes priority among ready tasks.
It leaves both the amount of update
arithmetic and dependencies at the root in place.

A scalar lower factor has 41,673,855 entries, about 333 MB of FP64 data
before supernode padding. Two walks per solve over 1,045 earthquake solves
would address about 697 GB, equivalent to 50 GB/s over 13.99 s. Some of
that can hit in cache. Carrying the first right-hand side during the factor
walk can save a second read of a just-written panel. The backward pass
needs the ancestors' answers first. Test visiting subtrees in reverse
order of factor completion so the last panels written are among the
first read, retaining the within-row summation order. For several right-hand
sides, measure the existing block solve first. The earthquake has one
right-hand side per factor.

### What the task graph allows

I exported the [CPU scheduler's plan](../../src/mojo/solver/sparse_ldlt.mojo#L5061)
for that pattern. It groups 17,362 panels into 991 tasks. The plan
estimates 31.92 billion operations including the work in amalgamated
panels and addresses 335.9 MB of panel entries. The **100 heaviest tasks
account for 82.2%** of work. The 702 one-lane tasks have just 2.75% of
work but 28.1% of factor bytes. The 273 two-lane tasks have 81.0% of
work and 67.4% of bytes.

I used the difference between each node's initial priority and its
parent's priority as task work. The longest sum along a parent chain
is 6.46 billion operations in 23 tasks. If a task ran on just one core,
work divided by span would cap ideal concurrency at **4.94**. Dividing
each node's work by its planned lanes gives an optimistic span of
2.25 billion operations. That is below the perfectly balanced
eight-core time in work units (31.92 / 8 = 3.99 billion). The plan
already exposes enough potential concurrency by that test. Actual
dependencies inside a task, uneven rows and memory costs reduce it.
This estimate is independent of the measured 4.84× factor scaling.

Measure ready time, start, per-lane completion and parent release for
the heavy two-lane tasks first. Check whether another lane shortens the
critical chain while other heavy tasks are ready. For small leaf tasks,
measure factor bytes revisited after eviction. Tuning just the arithmetic
of every single-lane task would address very little of the total work.

## Cost of one more doubling

Use the [same 600-step trace](../performance-log.md#2026-12-17--megatall-through-the-peak-of-the-earthquake)
throughout this calculation. Its 165.46 s covers earthquake analysis. The
175.62 s process measurement came from a different run. For an illustrative
whole-process budget I carry the remaining 10.16 s as a fixed allowance.
It includes timing variation and profiler effects as well as setup.

| Work in the 600 steps | Measured seconds | Example 2× budget | Example 3× budget |
| --- | ---: | ---: | ---: |
| Numeric factorization and both triangular passes | 74.95 | 30 | 20 |
| Global assembly and saving fiber state | 59.51 | 24 | 16 |
| Other earthquake work | 31.00 | 23 | 12 |
| Fixed allowance | 10.16 | 10.16 | 10.16 |
| Total | 175.62 | 87.16 | 58.16 |

These are illustrative targets. Several allocations could meet each goal.
Making assembly free would
give 1.39× on the process budget. Even an ideal increase in its scaling from
2.8× to 8× with unchanged single-core work buys about 1.22× overall.
Eliminating both factorization and triangular solves buys 1.74×. Removing
a pass is useful only to the extent that it removes work from the whole step.
For example, fusing the forward solve moves arithmetic onto the critical path
of factorization. Compare the sum of the two phases.

At 31.54 billion symbolic operations per factor, the 1,045 iterations
represent 32.96 trillion operations. A 30 s linear algebra budget would
require **1.10 TFLOP/s sustained even with free solves** at the current
operation count. The [earlier eight-core dense experiment](../performance-log.md#ordering-factorization-slices-assembly-and-fiber-state-on-c7a3df51)
measured 0.82 TFLOP/s under load. This provides a calibration point. It sets no hardware
limit. Even at 0.82 TFLOP/s with 8 s left for solves, only 17.3 billion
operations per factor fit. Any proposal to reach 2× on this CPU needs
to explain how it will cut the work or change that throughput.

There is also a limit on predictor reuse. Even a free predictor on all
599 repeat boundaries saves **17.8 s** if the 1,646 assemblies have
equal cost. The cost of those sweeps must be measured separately because
this assumption can fail. It would still leave all 1,045 factorizations
and the accepted-state updates. Combine the goals by cost per iteration
and sweep. The 2× example allows 28.7 ms per factor **including** the
solve and 14.6 ms per assembly **including** its share of history work.
The corresponding 3× targets are 19.1 and 9.7 ms. The published case
spent 71.7 and 36.2 ms on those two groups respectively.

## What can stay unchanged

The state at the **last factorization**, the **accepted state** after applying
the correction and the **next predictor** are three different points.
Newmark can start at the accepted displacement with different velocity and
acceleration. The previous factor generally belongs to an earlier displacement.
The committed tangent also contributes to Rayleigh damping. The
[499-boundary dependency study](megatall-factor-reuse.md) found that
propagating changed columns to their ancestors reached 99.765% of factor work.
A cache of clean subtrees under today's ordering has little to save.

### Eliminate invariant equations first

I tested a different ordering constraint. Mark both endpoints of every
lower entry whose FP64 bits ever differ from its first value in the earthquake
stage. Remaining equations have constant rows, including couplings to the
changing part. If they are eliminated first, their interior factors and
Schur contributions can in principle be kept. Each connected component
creates a clique among its retained neighbors in symbolic elimination.

For a boundary of size `b`, even the best subsequent scalar elimination
order needs at least `b(b+1)/2` lower entries and
`b(b+1)(2b+1)/6 − b` symbolic operations on that clique. This uses
[Strut's column cost](../../src/mojo/solver/sparse_ldlt.mojo#L941). I count
only the largest boundary so overlapping cliques are never double counted.
The second graph drops all edges that were zero in every sampled matrix.
That is an optimistic retrospective screen. A solver using that graph
would have to verify every omitted entry on every new matrix and fall back
before solving on a miss.

The fresh trace contains 655 numeric factors and 665 right-hand sides.
I excluded the ten gravity factors and their 20 solves. **None of the
644 adjacent effective matrices were identical.** On the 399 step
boundaries the mean change affected 13.96% of stored entries and
60.94% of equations counting both endpoints. On the 245 within-step
transitions those values were 13.49% and 60.14%. Across all 645 matrices,
1,311,588 of 3,898,182 entries changed at least once, leaving 18,664 of
155,130 equations with completely invariant rows.

| Graph | Invariant components | Widest boundary | Minimum lower entries | Minimum symbolic operations |
| --- | ---: | ---: | ---: | ---: |
| Structural | 404 | 21,306 | 227.0 million | 3,224 billion |
| Observed nonzeros | 2,081 | 9,746 | 47.5 million | 308.6 billion |

Even the optimistic graph has **9.78× the entire current factor work**
in one induced clique alone. This rejects eliminating *every* invariant
row before the others using conventional sparse direct elimination.
It says nothing about approximate compression or a different formulation.

### Eliminate just the small components

For each interface limit, remove complete invariant components whose
boundary has at most that many equations. Add exactly the symbolic edges
of each boundary clique and keep the remaining equations in their original
relative numbering. Count only the remaining factor. This gives the
method free interior solves, no setup cost and no update cost for the
reduced right-hand side. I tried Auto on the reduced graph and also
restricted the **original** Auto permutation to the retained equations.

| Graph | Max boundary | Removed equations | Lower input entries | Auto Gop | Original order Gop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structural | None | 0 | 3,898,182 | 31.54 | 31.54 |
| Structural | 32 | 197 | 3,904,359 | 33.64 | 32.31 |
| Structural | 128 | 900 | 4,068,661 | 31.93 | 34.09 |
| Structural | 512 | 1,427 | 4,602,717 | 35.37 | 61.58 |
| Observed nonzeros | None | 0 | 3,090,275 | 40.14 | 31.53 |
| Observed nonzeros | 32 | 1,652 | 3,205,356 | 35.60 | 42.36 |
| Observed nonzeros | 128 | 4,207 | 3,551,784 | 38.52 | 68.80 |
| Observed nonzeros | 512 | 8,524 | 7,152,702 | 99.94 | 1,123.51 |

Gop means a billion symbolic operations. No tested elimination limit
beat the unmodified pattern. Dropping only the zeros removed 20.7% of
the input entries. At fixed order, fill fell from 41.67 to 41.55 million
and work by **0.044%**. Most of those zeros fill back in. Reordering
from scratch raised the work by **27.3%**. An initial 18-matrix screen
gave a 23.1% increase with Auto. Just 759 additional nonzero slots in
the complete trace changed the ordering result. A reduced input count
is a poor optimization score.

### Reuse the accepted tangent at the predictor

This is the most promising **exact reuse** opportunity from this study.
An observation-only CPU build compared FP64 bits before
scatter for each element and after assembly for the entire system.
The 400-step trace has one setup sweep, 400 predictors and 645 updates.
The number of updates on every step matches the
[published factor counts](megatall-data/step-times.csv). Exclude the
setup-to-first-predictor transition. For each remaining boundary, compare
the **last update** with the **next predictor**, before mass and damping
are added to form the effective matrix.

| Quantity | Identical boundaries | Changed entries or elements per boundary |
| --- | ---: | ---: |
| Displacement | 399/399 | 0 |
| Assembled tangent | 399/399 | 0 |
| Element tangents, all four families | 399/399 | 0 |
| Frame and truss internal forces | 399/399 | 0 |
| Shell internal forces | 0/399 | 16,336–16,472 of 16,616 shells |
| Assembled internal force | 0/399 | 40,511–42,107 entries |

The [per-step comparisons](megatall-data/opportunity-sweeps.csv) include
the two-iteration stretch beginning at step 182. The largest absolute
difference in assembled internal force was 2.98e-8 in model units.
Even tiny differences rule out bitwise reuse. The median shell count was
16,427. Rechecking only a short list of shells is unlikely to help.
On the other hand, 399 of 1,046 assemblies are candidates for skipping
stiffness formation and scatter. This observation alone does not make
skipping safe. The combined prototype only replays eligible frame and
truss contributions. It still evaluates shells and assembles the tangent.

The pinned [ConcreteS implementation](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/material/nD/ConcreteS.cpp#L155-L281)
commits stress and strain. Even at equal total strain the next trial
starts from that committed stress and runs the correction again.
[Steel02](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/material/uniaxial/Steel02.cpp#L253-L431)
also carries branch, reversal and energy history. Equality of nodal
displacement is only the first check. A step cache must be scoped to
a material and formulation with the right commit semantics. A change
of velocity, acceleration or load also requires a fresh residual.

### Use an old factor to solve the new matrix

Lagging the tangent [changed the answer in an earlier experiment](strut-10x-speedup.md#opt-in-modes-class-c).
I instead used the preceding direct factor as a preconditioner for the
**current** system. Start at zero, solve for a correction with the old
factor, add the correction and recompute `b − A_current x` in FP64.
Compare with the saved direct correction using the infinity norm of the
difference divided by the infinity norm of the saved correction.

The sample contains all factors from steps 1, 29–30, 134–136, 249–251
and 399–400. I excluded the four transitions across gaps. There are six
step boundaries and seven second iterations. Refactor the previous matrix
for every trial, so there is no accumulated error from older factors.

| Applications of previous factor | Median relative error | Worst relative error | Within 1e-5 | Within 1e-10 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.86e-4 | 1.59e-2 | 0/13 | 0/13 |
| 2 | 2.63e-5 | 3.29e-4 | 5/13 | 0/13 |
| 3 | 5.97e-7 | 9.87e-6 | 13/13 | 0/13 |
| 4 | 2.80e-8 | 3.15e-7 | 13/13 | 1/13 |
| 5 | 6.56e-10 | 1.19e-8 | 13/13 | 4/13 |
| 6 | 2.90e-11 | 8.01e-10 | 13/13 | 10/13 |

These thresholds screen linear solves. Neither proves recorder parity.
The 600-step trace gives 58.3 ms per factor and 13.4 ms per solve.
Six solves already cost about 80 ms before any residual formation,
against 71.7 ms for fresh factorization and solve. Even three free-of-overhead
solves on every iteration would only save about 33 s in the process budget.
The simple iteration is a poor candidate for this CPU. A different
preconditioner would have to be much cheaper to apply, and a solver would
need a reliable stopping test and direct fallback without access to the
reference correction.

### Would moving work to the GPU close the gap?

The [published hybrid run](megatall-benchmark.md#the-400-step-benchmark)
took 99.77 s using the original CPU implementation. GPU warmup was
outside the timing window. That comparison cannot tell us whether the GPU
would help the new CPU path. Do not add the two gains. In the
[earlier hybrid scheduling test](megatall-factor-scheduling.md#moving-the-cpugpu-boundary)
expanding the GPU prefix from 2,940 to 3,702 panels raised mean numeric
time from 49.24 to 61.24 ms. The host ran out of independent tasks in 53
of 80 trials at the larger cut, up from eight. Additional device work
can strand CPU cores.

A distinct experiment would keep a connected subtree **and its forward
right-hand side** resident across factorization and both triangular
passes. Exchange boundary updates and solved interface values, then
recover the interior solution locally. Measure the bandwidth cost of
uploading changed coefficients, scheduling, ordered boundary reductions,
back substitution and host pivot checks. This changes the transfer
boundary. It leaves the cost of changing interior factors in the budget.
Use a timeline of the complete step. Average GPU idle time gives no
guarantee of a usable overlap window. This study ran no GPU jobs.

## Next decisions

1. **Screen orderings against 17.3 billion operations per factor.** On a captured
   earthquake matrix, count filled entries, operations per column,
   critical-path work and bytes of live panels for each ordering.
   Start with independent orderings of the floor diaphragms and the
   vertical core. Count the effect on high-work separators. Constrain
   any proposed invariant interiors to have small boundaries.
   Score steady-state work **after** charging fill on those boundaries.
   Reject a plan on the trace if its predicted budget fails before writing
   new kernels. On a promising graph, replay both solves and the actual
   RHSs. A different permutation can change rounding and needs full
   history checks. The window experiment addresses traffic at fixed work.
   The separate [separator compression study](megatall-spand.md)
   shows why the same budget needs to include extra solves when switching
   to an approximate factorization.
2. **Keep the assembled tangent and recompute shell force.** At a
   qualifying predictor, check bitwise kinematics, active element loads,
   constraints, formulation and material history. During the fresh shell
   trial, check every layer's tangent against the accepted one, or prove
   equality from its constitutive branch and inputs. For example, ConcreteS
   resets the tangent to the elastic matrix and only modifies it on the
   compressive correction path. Its tensile damage can change stress with
   that matrix unchanged. Check steel separately. Keep the unfiltered
   accepted tangent alive while assembling forces in original order. Form
   shell stiffness only on a failed check. The fallback must use the
   already evaluated trial state so no history evolves twice. Validate
   support reactions and the separate damping capture. Measure whether the
   check costs less than rebuilding and scattering 16,616 shell matrices.
   The nominal 24 by 24 shell results alone are 76.6 MB per sweep.
3. **If whole-tangent eligibility fails often, cache an ordered prefix.**
   Beam and truss assembly precedes shell assembly on the tested CPU path.
   Save the already summed prefix of internal force and tangent if all
   contributing elements qualify. Restore those slots once, clear the
   complement and append newly evaluated shells in the original order.
   Compare the cost with storing and scattering individual matrices.
   Frame and truss tangents alone occupy 35.78 MB per sweep (144 and
   36 doubles per element respectively). A full CSR snapshot moves
   61.13 MB in each direction, so measure
   the density of touched slots before choosing sparse or dense storage.
   Never recover a prefix by subtracting old contributions. The rounding
   would differ. Preserve any support-column and Rayleigh captures and
   invalidate the snapshot on queries, failed steps, retries, topology,
   load or constraint changes. The committed stiffness used for damping
   can exclude nonparticipating links. It cannot stand in for an unfiltered
   tangent without checking that distinction.
4. **Co-locate the remaining work.** Prepare compact row contributions
   as each element batch finishes. Test fixed partitions of contiguous
   destinations with a small ordered list of cross-partition contributions,
   leaving material state with the worker evaluating the element.
   Measure bytes written to temporary matrices, DRAM-sourced fills and
   wall time through the first solve. Avoid introducing a second global
   pass to merge contributions. For fiber state, preserve the last accepted
   deformation and perform the owed update in the same cache visit as
   the next constitutive evaluation. Count both visits together.
5. **Use one representation from assembly through factor input.**
   Prototype an immutable mapping from reduced pairs to the solver's
   permuted panel and local row. A row owner accumulates in the original
   order, keeps the two directions separate for the symmetry test, and
   finalizes mass and damping terms when the last contributor is known.
   Publish the numeric entries to the owning panel in its read order.
   A ready panel still waits for all descendants and the scale information
   it needs. Never factor a partially accumulated column or silently force
   symmetry. Keep ordinary CSR for nonsymmetric, changing-pattern and
   query-heavy cases. First measure the full cost of address maps,
   mirror checks and the row traversals still needed by residuals.
   One avoided write and reread of the lower CSC values alone represents
   62.4 MB per iteration, or about 65 GB through step 600. At the measured
   streaming rates that alone is worth only about 1.4 s. The larger bet is
   to also remove repeated temporary element matrices, residual passes
   and the global wait between assembly and the first ready panels.
6. **Check each candidate over full histories.** Alternate orders on a quiet
   host, report paired wall ratios across several 400-step pairs and
   check all recorder rows at one and eight threads. Repeat the
   [1,000-step comparison](megatall-benchmark.md#the-1000-step-check)
   at output precision 17, including iteration and retry histories.
   Keep the original convergence criteria. Include failures, rollback,
   material queries, other assembly layouts and the wider parity suite
   before changing solver defaults.

## Reproduce

Use the [400-step setup](../../benchmark/README.md#large-models) with the
grouped Tcl recorders. Use the exact same generated file with each binary.
For the short screen change only the loop bound from 400 to 30. For each
trial create a fresh directory, set `STRUT_THREADS` and time the process
from launch through exit. Do the comparisons outside the timer.

```bash
uv run scripts/setup_reference_data.py
uv run python scripts/build_mojo_solver.py
uv run scripts/build_megatall_benchmark_case.py --transient-steps 400
case=megatall_model1_410steps
root=$PWD
out=$(mktemp -d)
uv run python scripts/json_to_tcl.py "benchmark/.tmp/$case/$case.json" "$out/model.tcl"
mkdir "$out/run"
(cd "$out/run" && STRUT_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    /usr/bin/time -f %e "$root/build/strut/strut" "$out/model.tcl" --output "$PWD")
```

For counters repeat the short case in fresh directories. To group the samples
run `perf report --stdio --no-children --sort symbol -F overhead,period,symbol`
on the resulting file, keeping the events separate. These names are for
the 9800X3D. Set the periods per event. A first attempt with repeated
`-c` used the last period for every counter and oversampled cycles and
instructions. Its timings and counter totals were discarded.

```bash
sed 's/strut_tr_step < 400 /strut_tr_step < 30 /' "$out/model.tcl" > "$out/short.tcl"
mkdir "$out/profile"
(cd "$out/profile" && STRUT_THREADS=8 STRUT_LDLT_TIMING=1 \
    perf record -e 'cycles/period=2500003/u,instructions/period=3500003/u,l2_fill_rsp_src.dram_io_near/period=31001/u' \
    "$root/build/strut/strut" "$out/short.tcl" --output "$PWD")
```

The [trace reader](../../benchmark/gpu/linear_trace.py) and
[condensation check](../../benchmark/gpu/trace_condensation.py) run on the
CPU. Use a new trace path because the writer appends. Allow about 23 GB
of free space. Tracing disables symbolic reuse between stages, so keep
the trace run out of all timing comparisons.

```bash
mkdir "$out/capture"
(cd "$out/capture" && STRUT_THREADS=8 STRUT_LINEAR_TRACE="$out/linear.bin" \
    "$root/build/strut/strut" "$out/model.tcl" --output "$PWD")
uv run benchmark/gpu/linear_trace.py "$out/linear.bin"
uv run benchmark/gpu/trace_condensation.py "$out/linear.bin" --pattern 2
```

The worker timestamps and per-sweep comparisons came from temporary
instrumentation. Their results are recorded above and in the linked CSV
files. The release solver supports process timings, hardware sampling
and the linear trace used by the condensation screen. Run each measurement
separately. To compare the complete analysis, build the baseline and
candidate with the same flags, then run both on the same input and compare
all three recorder files with `cmp`.
