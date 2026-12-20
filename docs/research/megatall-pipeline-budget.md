# How much faster can MegaTall get with identical results?

**About 1.3× over `a01ad6cf`, if every exact item below lands at its
estimate.** Two of them are built here. Together they cut the eight-thread,
400-step run from 87.71 and 86.69 s to 82.68 and 82.53 s (1.06× and 1.05×)
with every recorder byte unchanged. Numeric factorization now takes 47% of
an earthquake step and nothing measured here lets an exact solver skip
part of it. A second 2× needs a factorization that costs about 40% less.
The orderings on record save 8–11%, which leaves an FP32 factor with
refinement or a GPU. Both change rounding, so they need the full-history
checks.

The [published comparison](megatall-benchmark.md#the-400-step-benchmark)
was 108.98 s for Strut against 418.97 s for patched OpenSeesSP, or 3.84×.
Another 2× or 3× means **54.49 s or 36.33 s**. SP was not timed again.
Its archived time divided by the two new runs is 5.07× and 5.08×. Apart
from one [Hybrid check](#budget-for-2-and-3), all runs used CPU code on
the same Ryzen 7 9800X3D as the
[previous study](megatall-next-speedup.md). The control is `a01ad6cf`.

A desktop application used about two logical CPUs during the first half
of this work and stopped before the second. Every timing below comes from
the quiet machine unless it says "under load".

[Step budget](#where-a-step-goes) · [Thread scaling](#what-limits-each-phase-at-eight-threads) ·
[Kept changes](#two-changes-kept) · [Unchanged work](#what-stays-unchanged) ·
[Targets](#budget-for-2-and-3) · [Next experiments](#next-decisions)

## End-to-end measurements

Each process read the same grouped Tcl model, took 10 gravity and 400
earthquake steps and wrote three recorders. The timer covers launch
through exit. Each set ran in the order control, candidate, candidate,
control. The quiet set and the second loaded set used the final source
tree. The first loaded set used a diagnostic build of both changes with
its timers switched off.

| Eight threads, 400 steps | `a01ad6cf` | Both changes | Wall time saved | Other busy CPUs |
| --- | ---: | ---: | ---: | ---: |
| Quiet machine, final tree, first pair | 87.71 s | 82.68 s | 5.7% | 0.21 / 0.07 |
| Quiet machine, final tree, second pair | 86.69 s | 82.53 s | 4.8% | 0.08 / 0.07 |
| Under load, diagnostic build, first pair | 97.40 s | 93.13 s | 4.4% | 2.30 / 2.26 |
| Under load, diagnostic build, second pair | 97.64 s | 93.17 s | 4.6% | 2.26 / 2.29 |
| Under load, final tree, first pair | 98.00 s | 93.68 s | 4.4% | 2.42 / 2.42 |
| Under load, final tree, second pair | 98.42 s | 94.00 s | 4.5% | 2.46 / 2.44 |

The quiet pairs give 1.061× and 1.050×. The first quiet control shared
the machine with 0.21 busy CPUs, so the second pair is the cleaner one. A
third quiet run of the final tree took 82.12 s. Between the quiet pairs
user-mode cycles fell 4.0%, estimated DRAM-sourced L2 fills 2.0% and
retired instructions 0.3%. The four loaded pairs give 1.046–1.048×.
Compare within a set. "Other busy CPUs" is defined as in the
[previous study](megatall-next-speedup.md#end-to-end-measurements).
The [run log](megatall-data/pipeline-runs.csv) lists every timed process.
Its build column names `a01ad6cf`, the diagnostic builds (`queries+history`,
`queries only` with the Steel02 change switched off, and `a01ad6cf + timers`)
and the final tree. Its settings column says "quiet machine" for runs taken
after the desktop application stopped.

### Numerical checks

Every 400-step run in the run log wrote the same bytes as `a01ad6cf` for
all 410 rows of 116 reactions, 128 story displacements and 127 drifts
(152,110 values). The final tree also matched `a01ad6cf` on the 30-step
case at 1, 2, 4, 8 and 16 threads.

For the [1,000-step check](megatall-benchmark.md#the-1000-step-check) the
same input ran 1,000 earthquake steps with 17-digit recorders. The final
tree at eight threads and at one thread matched `a01ad6cf` at eight
threads byte for byte in all 1,010 rows (374,710 values). Both
eight-thread runs printed 1,855 numeric factorizations. The 1,845 in the
earthquake equal the count the
[previous study](megatall-next-speedup.md#integrated-solver-checks)
matched against the OpenSees and SP iteration logs. The three processes
shared the machine, so they give no timings.

`uv run run_tests.py` on the final tree passed all 2,089 unit and JSON
tests. The default Tcl and Python parity suites recorded 1,237 passes, six
skips, 45 expected failures and nine failures. The nine are the seven Ex5
and Ex6 frame cases and two RockingBC cases that the
[previous study](megatall-next-speedup.md#integrated-solver-checks)
traced to this Fedora machine having no ARPACK. `a01ad6cf` fails the same
nine with the same mismatch reports. The two solvers wrote identical bytes
in all 225 output files of those cases, leaving out their timing files.
A second pass built with `STRUT_MOJO_ASSERT=safe`, as CI does, gave the
same counts and the same nine mismatch reports. Its bounds-checked solver
also wrote the 30-step recorders unchanged at eight threads.

## Where a step goes

Temporary monotonic-clock timers around each stage of the transient loop
give this table for the diagnostic build of both changes at eight threads.
It is the mean of three quiet runs whose steps took 195.7, 194.3 and
193.8 ms. The 400 steps took 645 iterations: 245 steps needed two and 155
needed one. There were 400 predictor sweeps and 645 update sweeps. The
timed loop is 77.9 s of the 82.2 s process. Launch, input, gravity and
output take the other 4.3 s.

| Phase | ms per step | Share | Per call |
| --- | ---: | ---: | --- |
| Numeric factorization with the first forward solve | 91.83 | 47.2% | 56.95 ms × 645 |
| Form and load the effective matrix | 16.34 | 8.4% | 10.13 ms × 645 |
| Backward solve | 9.74 | 5.0% | 6.04 ms × 645 |
| Update sweeps | 48.55 | 24.9% | 30.11 ms × 645 |
| Predictor sweeps | 15.05 | 7.7% | 15.05 ms × 400 |
| Residual | 3.29 | 1.7% | 2.04 ms × 645 |
| Serial work in and between steps | 9.84 | 5.1% | see below |
| Whole step | 194.6 | 100% | |

Linear algebra is 60.6% of the step, the sweeps 32.7% and serial work
5.1%. The numeric time is the mean of the 645 `STRUT_LDLT_TIMING=1` lines
of the same runs (median 56.4 ms, fastest 54.3 ms, 90th percentile
59.7 ms). The matrix row is the rest of the factor phase.

Inside the 1,046 sweeps the frames took 10.33 ms per sweep, the shells
10.06 ms, sweep setup 1.32 ms and the serial truss loop 0.96 ms. The scatter
workers held the main thread for 2.67 ms per frame sweep and 3.23 ms per
shell sweep. A predictor replays the frames in 3.27 ms and recomputes the
shells. The serial 9.84 ms includes 2.15 ms between `analyze` calls,
1.36 ms committing state, 1.40 ms accepting the step and
0.98 ms saving the step's starting vectors. About 8.4 ms of it lies between
the last update sweep of one step and the next predictor, with seven cores
idle. The [phase timers](megatall-data/pipeline-phases.csv) hold every run.

The same timers in one quiet run of `a01ad6cf` gave 204.8 ms per step,
with 6.46 ms between `analyze` calls and 53.30 ms in update sweeps.

The frame part of an update sweep depends on what the sweep owes. A first
sweep of a step also applies the deferred fiber history and the last one
captures the predictor's replay data.

| Frame time in an update sweep | Sweeps | Without the Steel02 change | With it |
| --- | ---: | ---: | ---: |
| First and last of its step | 155 | 21.41 ms | 17.39 ms |
| First of two | 245 | 19.96 ms | 15.73 ms |
| Second and last | 245 | 13.21 ms | 11.86 ms |

Solving the three rows gives 10.2 ms for a plain trial, 5.5 ms for the
owed history and 1.7 ms for the capture. Before the change they were
11.8, 8.2 and 1.4 ms.

## What limits each phase at eight threads

The short case has 30 earthquake steps of one iteration each. These are
milliseconds per step from the same diagnostic build on the quiet machine.
Two columns show both trials.

| Per step | 1 thread | 2 | 4 | 8 | 16 | 1 → 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole step | 535.8 | 315.1 | 192.0 | 132.8, 135.2 | 132.4, 132.9 | 4.00× |
| Numeric factorization, median | 311.6 | 183.2 | 97.9 | 55.6, 57.8 | 52.1, 51.8 | 5.50× |
| Backward solve | 11.45 | 7.69 | 6.38 | 6.04, 6.02 | 6.12, 6.15 | 1.90× |
| Predictor sweep | 54.66 | 31.06 | 20.15 | 15.11, 15.29 | 16.57, 16.81 | 3.60× |
| Update sweep | 111.04 | 59.86 | 41.02 | 33.10, 33.30 | 36.17, 36.32 | 3.34× |
| Frames, both sweeps | 66.93 | 35.46 | 25.98 | 21.68, 21.90 | 23.79, 23.86 | 3.07× |
| Shells, both sweeps | 93.79 | 50.14 | 29.40 | 20.38, 20.69 | 22.71, 23.02 | 4.57× |
| Trusses, serial | 1.67 | 1.70 | 1.82 | 1.90, 1.89 | 1.91, 1.92 | — |
| Residual | 3.42 | 2.31 | 2.21 | 2.25, 2.28 | 2.33, 2.32 | 1.51× |
| Process wall, s | 25.24 | 15.95 | 10.76 | 8.31, 8.40 | 8.28, 8.29 | 3.02× |

The last column divides one thread by the mean of the two eight-thread
trials. Perfect scaling of today's one-thread work would make this step
2.00× faster. If the 400-step mix scaled the same way the process would
gain about 1.9×. No kernel tuning gets there, because the phases that
scale worst are waiting for memory.

Sixteen threads cut the numeric factorization by 8% and slow the sweeps
by 9%, so the short case finishes in the same time. The same table
[under load](megatall-data/pipeline-phases.csv) showed sweeps 1.5–2.1×
slower at sixteen threads and the process 13% slower. That was sixteen
threads competing with two busy CPUs for sixteen logical ones.

### Same instructions, more cycles

`perf record` on `a01ad6cf` sampled user-mode cycles, instructions and
DRAM-sourced L2 fills on the short case at one and eight threads. The
[symbol groups](megatall-data/pipeline-samples.csv) use the method of the
[previous study](megatall-next-speedup.md#which-passes-move-the-data).
Backward panels is the single symbol `_backward_panel`, because the
one-thread solve runs both directions in other code.

| Group | Gcycles, 1 → 8 threads | Ratio | Ginstructions | Fills, GB |
| --- | ---: | ---: | ---: | ---: |
| Factor updates | 57.1 → 71.3 | 1.25× | 190.8 → 206.6 | 3.3 → 16.6 |
| Effective matrix load | 5.7 → 8.0 | 1.39× | 8.2 → 8.2 | 9.1 → 8.9 |
| Shells | 13.6 → 19.7 | 1.45× | 35.4 → 35.3 | 22.9 → 22.5 |
| Matrix scatter | 8.2 → 20.2 | 2.46× | 16.9 → 16.6 | 16.9 → 14.8 |
| Zeroing (`memset`) | 2.1 → 5.8 | 2.73× | 1.0 → 1.6 | 16.6 → 12.3 |
| Fiber sections | 10.5 → 30.2 | 2.86× | 17.4 → 17.5 | 27.7 → 27.9 |
| Residual | 1.5 → 5.4 | 3.54× | 5.4 → 5.5 | 9.0 → 9.2 |
| Backward panels | 2.9 → 10.6 | 3.69× | 2.6 → 2.6 | 14.6 → 14.7 |
| Whole process | 127.3 → 215.1 | 1.69× | 338.1 → 367.2 | 149.4 → 160.3 |

The last five groups fetch the same bytes or fewer at eight threads and,
apart from `memset`, run the same instructions. They still need 2.5–3.7×
the cycles.
Their cores wait on a shared memory bus. Each backward solve fetches about
300 MB in 6.04 ms, or 49 GB/s. That is the
[streaming rate](megatall-next-speedup.md#which-passes-move-the-data) of
this machine, so more threads cannot help it. Scatter already runs at
serial instruction counts with one owner per row, and the previous study
measured only 16 ms of launch and join overhead across 3,408 flushes. Its
workers are waiting for bytes, so better ownership or cheaper
synchronization has little left to win. The first three groups pay
1.25–1.45×. Factor updates also run 8% more instructions and fetch five
times the bytes.

### Which passes move the data

The 400-step profile of `a01ad6cf` counted 1,999 GB of estimated fills.
The `perf stat` totals of its two timed runs are 1,998 and 2,004 GB, or
23 GB/s averaged over the whole process.

| Group | Fills, GB | Share |
| --- | ---: | ---: |
| Fiber sections and frames | 315.6 | 15.8% |
| Factor updates and panel kernels | 281.3 | 14.1% |
| Shells | 265.5 | 13.3% |
| Matrix scatter | 213.7 | 10.7% |
| Backward solve | 198.1 | 9.9% |
| Zeroing factor panels and the assembled matrix | 188.1 | 9.4% |
| Effective matrix load | 155.2 | 7.8% |
| Factor scheduling, panel input and scaling | 152.9 | 7.6% |
| Residual with committed stiffness | 144.3 | 7.2% |
| Fused forward solve | 16.7 | 0.8% |
| Everything else | 68.0 | 3.4% |

Sweeps and scatter fetch 795 GB, about 760 MB per sweep. The scatter
symbols alone fetch about 200 MB per sweep. The element matrices are
112 MB and the destination is 61 MB. Moving fewer bytes is the remaining
lever for the sweeps.

## Two changes kept

### Restated `test` and `algorithm` keep deferred load queries

`analyze` leaves the element load queries to the first later command that
may read or change them. The benchmark loop restates `test` and `algorithm`
after every step. Neither was marked as keeping the deferral, so each step
refreshed the queries for nothing. This was an
[open item](../performance-log.md#2026-12-17--where-megatall-loses-cpu-scaling).
Both commands only replace solver settings. They now
[keep the deferral](../../src/mojo/frontends/opensees/command_table.mojo#L274).
The time between `analyze` calls fell from 6.46 ms per step in a quiet
400-step run of `a01ad6cf` to 2.14–2.17 ms in the six quiet 400-step runs
that have the change. That is 1.7 s of the process. The
[session test](../../tests/mojo/test_case_session.mojo) restates both
between steps and then compares `getLoadFactor` and `nodeUnbalance` with
the eager path.

### Steel02 blocks that stay on their branch

Deferred fiber history updates the committed arrays in place. Pinned
[Steel02](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/material/uniaxial/Steel02.cpp#L253-L431)
changes its reversal point, asymptote origin, plastic strain, strain
extremes and branch flag only when a fiber first loads or reverses. It
reads the committed stress and strain extremes only then. The committed
tangent is never read. The SIMD kernel now
[tests each block](../../src/mojo/sections/steel02_simd.mojo#L25) of fibers
before loading history. If no lane changes branch it skips four history
loads, and the in-place update skips eight stores. The values it would
have stored equal the ones already there, so the arrays keep the same bits.
The separate trial bank used by eager history is unchanged.

Over 400 steps 71–77% of the blocks in the history pass and 72–78% of the
trial blocks kept their branch. One diagnostic binary with a switch gave:

| Eight threads, 400 steps | Switch off | Switch on |
| --- | ---: | ---: |
| Process wall | 84.50, 84.31 s | 82.69, 82.04, 81.82 s |
| Update sweeps per step | 54.06, 53.95 ms | 48.74, 48.43, 48.48 ms |
| Frames per step, all sweeps | 32.05, 31.98 ms | 27.15, 27.06, 26.84 ms |
| User-mode cycles | 2,808, 2,804 G | 2,703–2,727 G |
| Estimated fills | 1,991, 1,999 GB | 1,958–1,965 GB |

That is 1.027× on the process, 10% off the update sweeps and 16% off the
frames. Five runs of the same switch under load gave 1.023×. The existing
[predictor regression](../../tests/unit/test_predictor_reuse.py)
compares deferred with eager history bit for bit at one and eight threads.

## What stays unchanged

### In the factor: nothing worth keeping

The [earlier dependency study](megatall-factor-reuse.md) counted any
changed bit. I repeated it inside the solver for all 645 earthquake
factorizations and added thresholds. A change counts at a level if it
exceeds that fraction of the geometric mean of the solver's two row
scales. A panel is dirty if one of its entries or one of its update
sources is. The [per-factor counts](megatall-data/pipeline-factor-dirty.csv)
give the medians below.

| Ignore changes up to | Changed lower entries of 3,898,182 | Dirty panels of 17,362 | Factor work still needed | Smallest |
| --- | ---: | ---: | ---: | ---: |
| nothing | 536,655 | 14,215 | 99.95% | 99.92% |
| 1e-14 | 189,854 | 11,567 | 99.87% | 99.82% |
| 1e-10 | 144,957 | 11,179 | 99.81% | 99.08% |
| 1e-8 | 73,602 | 10,020 | 99.73% | 84.32% |
| 1e-6 | 18,097 | 4,101 | 98.37% | 67.45% |
| 1e-4 | 3,949 | 817 | 91.75% | 48.55% |
| 1e-2 | 55 | 123 | 48.36% | 0.00% |

A median 94,177 of 155,130 equations see a change. Even a solver that
ignored every change below 1e-6 of the row scales, which would change the
iterates, would redo 98% of the work. Partial refactorization is closed
under this ordering.

### In the tangent: most shell entries

A second diagnostic compared every assembled tangent slot with the
previous assembly in a one-thread, 400-step run. Of 7,641,234 slots,
2,196,828 receive only frame and truss terms, 4,765,388 only shell terms
and 679,018 both. The [per-assembly counts](megatall-data/pipeline-slot-changes.csv)
give these shares of slots whose bits changed.

| Assembly | Count | Frame-only slots | Shell-only slots | Mixed slots | All slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predictor, against the accepted tangent | 399 | 0 | 0 | 0 | 0 |
| First update, against the predictor | 400 | 39.8% (29.8–61.1) | 1.70% (0.65–7.43) | 14.4% | 13.8% |
| Second update, against the first | 245 | 13.5% (12.2–14.4) | 0.00% (at most 0.01) | 6.6% | 4.5% |

Values are medians with the range in parentheses. The predictor tangent
matched the accepted one at all 399 boundaries, which repeats the
[earlier result](megatall-next-speedup.md#reuse-the-accepted-tangent-at-the-predictor)
on today's solver. Its internal force differed in 24,926–32,947 entries
by at most 8.7e-17 of the largest force, so the force still needs a fresh
shell trial.

The new result is the shell column. Almost every shell stiffness an update
sweep computes and scatters equals the one already in the matrix. Shells
cost 10.1 ms per sweep, 3.23 ms of it waiting on scatter. In the 400-step
profile the element kernel that integrates stiffness and residual takes
49% of the shell cycles and the layer trial 45%. The layer state must
still be updated and the forces formed. The stiffness integration and its
scatter are skippable for a shell whose section tangents all kept their
bits.

### In the factor schedule: no idle lanes

The [task graph reconstruction](megatall-next-speedup.md#what-the-task-graph-allows)
asked for lane imbalance on heavy tasks.
[Per-lane timers](megatall-data/pipeline-factor-lanes.csv) on 60 earthquake
factorizations in two runs show lanes inside factor kernels for a median
97.0% of lane time (95.1–97.4%), waiting for another lane's phase for 1.0%
and idle for 2.0%. Multi-lane tasks hold 97.2% of the planned work. Work
finishes in step with the clock: 10% at 12.8% of the wall time, 50% at
51.9% and 90% at 88.5%. A different schedule has about 3% to recover. The
loss from one to eight threads is inside the kernels. Factor updates run
1.25× the cycles and fetch five times the bytes from memory.

Sixteen lanes spend 93.3% of lane time in kernels and 4.2% waiting. The
factorization finishes 9% sooner on 1.76× the kernel lane time, which is
what two hardware threads per core give this kernel.

## Experiments that did not pay

All four kept recorder bytes unchanged. The first three ran under load,
each against its own control.

| Experiment | Result | Why not |
| --- | --- | --- |
| Skip the owed stress and tangent for Steel02 blocks that keep their branch, and rebuild the committed stress only where a later branch change reads it | 30 steps: 9.06, 9.08 → 9.01, 9.01 s. 400 steps: 93.75, 93.85 → 94.40, 93.97 s | No gain over the kept change. Fiber stress readers would also need a guard. |
| Software prefetch of the next 1, 2 or 4 sections' Steel02 history | Frame time in a first-and-last update sweep 19.48 → 19.23 ms at one section and 19.58 ms at four. Process 9.02, 9.06 → 8.99, 9.01 s at one | Within noise. The hardware prefetcher already follows the streams. |
| glibc `x86_rep_stosb_threshold=0x800` so zeroing uses `rep stosb` | Fills 164.0 → 161.1 GB, cycles 1.2% lower, 9.08, 9.10 → 9.03, 9.03 s | Small. `x86_memset_non_temporal_threshold=0x100000` changed nothing. Panels are already zeroed inside their own factor task. |
| Sixteen threads for every phase, quiet machine | 400 steps, final tree: 82.68, 82.53, 82.12 → 80.90 s on 1.8× the CPU time | About 2%. The factor phase gains 10.6 ms per step and the sweeps give 6.8 ms back, so the extra lanes belong to the factor phase alone. |

## Budget for 2× and 3×

The loop has to fit in 50.2 s for 2× over the published run and 32.0 s
for 3×, after the 4.3 s outside it. That is **125 and 80 ms per step**
against 194.6 ms now.

These are the exact changes the timers can size beyond the two already
built. None changes an iterate. The savings are estimates.

| Exact change, not built | Basis | Estimated ms per step |
| --- | --- | ---: |
| Keep the accepted tangent at qualifying predictors and form only shell forces | Predictor sweep 15.05 ms, identical tangent at 399 of 399 | 9 |
| Form and load the next effective matrix while the step is accepted | 8.4 ms of serial work per step with seven idle cores. The load takes 10.1 ms on eight | 7 |
| Give the factorization sixteen lanes and keep the sweeps at eight | Numeric 91.8 → 84.3 ms per step in the sixteen-thread run | 8 |
| Skip stiffness and scatter for shells with unchanged section tangents | 98.3% and 100.0% of shell-only slots unchanged. 1.61 update sweeps per step with 10.1 ms of shells each | 9 |
| Move trusses into the element pipeline and trim sweep setup | 2.50 and 3.44 ms per step, both serial | 3 |
| Trim commit, accept and step setup | Commit 1.36, accept 1.40 and saving the step's vectors 0.98 ms, all serial | 2 |
| Sum | | 38 |

Landing all of it gives about 157 ms per step and 67.0 s for the process.
That is **1.23× over the final tree and 1.30× over `a01ad6cf`**. The
[cache-sized factor windows](megatall-next-speedup.md#factor-scheduling-and-triangular-solves)
at their earlier 3.8% and a cheaper matrix load might add 0.05×. The range
is 6.2–6.5× against the archived SP time.

The 2× target then leaves about 72 ms per step for linear algebra, once
the sweeps and serial work have taken every saving above. That is 44 ms
per iteration for the matrix load, the factorization and both solves.
They take 73 ms today and about 64 ms with the two linear-algebra rows
above. The matrix load and the backward solve would leave the
factorization about 33 ms of the 44, against 57 ms at eight lanes and
52 ms at sixteen.

Faster kernels alone do not close that gap. The lanes are already busy.
The factorization does 31.54 GFlop at 554 GFlop/s, and eight pinned dense
`dgemm` processes
[reached 820](../performance-log.md#ordering-factorization-slices-assembly-and-fiber-state-on-c7a3df51)
on this machine. At that rate it would still take 38 ms. Today's
one-thread factorization divided by eight is 39 ms. So its arithmetic or
its bytes have to shrink, by about 40% at today's efficiency:

* **A different ordering** with about 40% fewer than today's 31.54 billion
  operations per factor. General-purpose orderings do not get there. A
  [229-configuration probe](hybrid-ldlt-partitioning.md#refining-the-coarse-graph)
  of the native partitioner bottomed out at 28.09 billion and CHOLMOD
  NESDIS needs 29.12 billion. The 8% cheaper ordering moved a
  [510-step run](hybrid-ldlt-partitioning.md#full-510-step-comparison) by
  0.27%. An ordering built on the tower's floors and core has not been
  scored.
* **An FP32 factor with FP64 refinement.** Half the bytes and twice the
  SIMD lanes, then residual corrections against the FP64 matrix. One
  correction costs about 8 ms at today's rates: a 2 ms residual and two
  triangular passes over half the bytes at 3 ms each. With one correction
  per solve the FP32 factorization has to run 1.9× faster than the
  sixteen-lane FP64 one. Whether one correction is enough on these
  matrices is not measured.
* **A GPU for the large fronts.** The [published hybrid run](megatall-benchmark.md#the-400-step-benchmark)
  gained 8.5% on an older CPU path. On the final tree it gains nothing:
  three Hybrid runs took 81.10, 81.07 and 81.27 s against 81.01 s on
  eight CPU threads. Its calibration trials still factored in 46.1 ms
  with 2,940 panels on the GPU against 55.5 ms on the CPU alone, which
  is about 6 s over the run. One place it gives that back is in the
  code: `SparseLDLT.factorize` solves the first right-hand side during
  factorization only on the CPU path, so Hybrid still makes a separate
  forward pass per iteration. That pass is not timed here.

All three change rounding. The algorithm and tolerances stay the same,
but byte-identity with today's Strut is lost and iteration counts have to
be rechecked. Each needs the 1,000-step, 17-digit comparison.

The 3× target leaves about 26 ms per step for all linear algebra, or
16 ms per iteration. The backward solve takes 6.04 ms at the streaming
rate of this machine and the matrix load about 5.8 ms after the change
above. That leaves under 5 ms for a factorization that takes 57. I see no
route to 3× on this CPU with one direct factorization per iteration. It
needs more memory bandwidth, a GPU that also holds the solves, or fewer
factorizations. The last
[changes the iterates](strut-10x-speedup.md#opt-in-modes-class-c).

## Next decisions

1. **Finish the predictor.** Keep the accepted tangent, recompute shell
   forces and reuse the predictor's eligibility checks. The same checks
   allow forming the next effective matrix at acceptance. The matrix
   depends on the accepted tangent, the committed stiffness and the mass
   with fixed Newmark constants. A changed step size or integrator
   discards it, and any command that touches the model has to join or
   cancel the load first. The first right-hand side is not known yet, so
   start only the load early and keep the fused forward solve.
2. **Give the factor phase its own lane count.** Try 12 and 16 with sweeps
   and solves at eight. Results are already identical across lane counts.
   The sixteen-thread run sizes it at 7.5 ms per step in the numeric phase
   and up to 3.1 ms in the matrix load.
3. **Reuse unchanged shell stiffness.** Compare each Gauss point's section
   tangent with the one from the previous assembly. When all match, skip
   the stiffness integration and leave the element's slots alone. A slot
   touched by any changed element must be re-summed from every
   contributor in the original order, so keep the element matrices.
   Never subtract an old contribution. Measure the retained 77 MB against
   the saved 3.23 ms of scatter and the stiffness kernel.
4. **Screen cheaper factorizations on captured matrices** before writing
   kernels: operation counts for alternative orderings, and FP32
   refinement steps needed to reach FP64 residuals on the 645 systems.
   Reject either on the trace if the matrix load, factorization and all
   solves cannot fit in 44 ms per iteration.
5. **Stop** work on partial refactorization, lane rebalancing, scatter
   synchronization, Steel02 prefetch and lazy committed stress. Each was
   measured above.

## Reproduce

Build the two trees with the same flags and use the same generated file,
as in the [previous study](megatall-next-speedup.md#reproduce). The 30-step
case changes only the loop bound. Counters came from
`perf stat -e cycles:u,instructions:u,l2_fill_rsp_src.dram_io_near:u`
around the timed process. The event name is for the 9800X3D.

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

For the 1,000-step check change the loop bound to 1000 and add
`-precision 17` after each recorder's file name. The ground motion in the
generated file already covers 40 s.

The phase, lane, slot and factor-dependency numbers came from temporary
instrumentation that is not in the tree. Their results are in the linked
CSV files. `STRUT_LDLT_TIMING=1` prints the numeric factorization times
in the release solver.
