# Choosing CPU and GPU work for repeated sparse LDLᵀ

Research against Strut `90407326` (#135), 2026-12-16. New measurements appear under [MegaTall experiments](#megatall-experiments).

**The four budgets found a competitive cut on MegaTall.** Faster
calibration saved time on the first run. With a cached plan, moving shell
projection to the GPU saved 0.168 s of process wall time in a matched
40-step comparison. The prototypes below describe experiments on #135.
Their results do not change the published benchmark.

## What #135 already does

- [Machine calibration](../gpu.md#which-subtrees-can-run-together) seeds a
  budget. With tree calibration enabled, [the planner](../../src/mojo/solver/sparse_ldlt.mojo#L4956)
  tries 10%, 18%, 30% and 45% of estimated work. A bare uncalibrated
  planner starts at roughly one worker's share. For each budget it chooses
  the prefix ending at the largest individual subtree seen within budget.
  **It checks legality only after choosing that endpoint.** A rejected cut
  can hide a useful neighboring cut. Even a legal winner can exclude every
  endpoint between successive records for largest subtree.
- [The 8M limit](../../src/mojo/solver/sparse_ldlt.mojo#L4860) caps the work
  budget for combining small CPU tasks. [Cut validation](../../src/mojo/solver/sparse_ldlt.mojo#L5029)
  protects those tasks and requires independent CPU work. There is no 8M
  GPU subtree minimum here.
- [Tree trials](../../src/mojo/solver/sparse_ldlt.mojo#L5084) warm once and
  time three complete numeric factors per distinct cut and team, including
  CPU after a successful device reference. Full GPU competes when there is
  no legal hybrid candidate. A cache hit reuses the cut and team. The
  measurement already captures overlap and transfers for the tested plans.
- In the [five-shape MegaTall sweep](../../benchmark/README.md#calibration-experiments),
  the fastest hybrid median was 48.88 ms at 2,940 panels and ten workers,
  versus the best CPU median of 55.81 ms at eight. That saves 6.93 ms
  (12.4%) per first-matrix factor. At ten workers, 7,327 panels took
  81.40 ms. These are panel counts, not work fractions. Three cuts plus
  CPU across three teams cost **48 trial factorizations** before the real
  one. The reported 22.7% analysis reduction also includes GPU materials.
  Neither result measures the benefit of a new planner.

## What transfers from the literature

[SSIDS, §§6–7 and Algorithm 3](https://epubs.stfc.ac.uk/manifestation/40018271/RAL-TR-2018-012.pdf#page=17)
splits the largest subtree, assigns descending work round-robin, and retains
the best balance in the pseudocode. The experiments use two CPU NUMA nodes.
The separate leaf and root phases would introduce a barrier Strut avoids.
[Section 8, Tables 8.1–8.2](https://epubs.stfc.ac.uk/manifestation/40018271/RAL-TR-2018-012.pdf#page=24)
adds a GPU speed ratio and minimum subtree work. On a P100 the authors
report up to 2.2× and a different best ratio across problems. The CPU
handles the remaining root because that GPU kernel cannot accept child
subtree contributions. An entire tree can still go to the GPU.

The later [SPRAL partitioner](https://github.com/ralna/spral/blob/3d96a48ad337e765d455355cac4f50fa5a5078f3/src/ssids/anal.F90#L356-L399)
and [resource assignment](https://github.com/ralna/spral/blob/3d96a48ad337e765d455355cac4f50fa5a5078f3/src/ssids/anal.F90#L545-L621)
skip GPUs for small subtrees and divide GPU work by a relative
performance coefficient before comparing maximum to mean load. That
coefficient is an input. The loop logs the best scalar but recomputes
placement from the final partition. Save the actual best plan in Strut.
A well-balanced leaf assignment can still leave a long CPU chain above it.

[GNCP (2024), abstract](https://doi.org/10.1016/j.jocs.2024.102312)
uses CPU threads, GPU memory and matrix size to choose a truncation level.
Around 65% refers to FLOPs at those nodes in the examples. CPU work toward
ancestors can begin as individual nodes complete. Try two contiguous return
groups only if traces show an early branch could unlock costly CPU ancestors
while the rest of the prefix is still running. Each group needs complete
factor data and a valid status before release. Charge extra transfers,
events and any lost batching against time saved.

[Rennich, Stosic and Davis (2016)](https://doi.org/10.1016/j.parco.2016.06.004)
factor whole subtrees on device. Their [workshop precursor](https://people.engr.tamu.edu/davis/publications_files/IA3_2014_Workshop_Rennich_Stosic_Davis_preprint.pdf)
details batching small operations. Strut already [batches by level and
captures a reusable graph](../../src/mojo/gpu_targets/device/strut_gpu/ldlt.mojo#L631-L788).
Preserve one contiguous return initially. Reuse metadata across steps and
refresh changed numeric values. Keeping factors on device across steps
would not remove the current host consumers.

[Karsavuran, Ng and Peyton (SC24), §§III–IV](https://arxiv.org/pdf/2409.14009)
compare right-looking SPD Cholesky updates, trading larger transfers and
workspace against more frequent small transfers, and retaining small
supernodes on CPU. Offloading every BLAS call slowed most cases. The
abstract’s roughly 4× peak is against their CPU code.
For Strut, profile dense and scattered updates separately by dimensions
and batch occupancy. Test crossover changes within the resident prefix
before adding per-panel host round trips. Preserve LDLᵀ pivot semantics.

## Model the actual synchronization points

[Device begin and finish](../../src/mojo/gpu_targets/device/strut_gpu/ldlt.mojo#L826-L857)
upload **all** input values, compute row maxima, copy scales back and
synchronize before [host factor work starts](../../src/mojo/solver/sparse_ldlt.mojo#L4660).
The device then runs its batches and returns just the factor prefix.
[Workers](../../src/mojo/solver/sparse_ldlt.mojo#L5560-L5599) can finish
unrelated branches while newly released parents start. A global maximum
followed by all ancestors would hide the scale barrier and overcharge
some parents.

For cut c and team p, use the end of scale synchronization as time zero.

1. Measure S, the elapsed time through that barrier. Fit G(c), the time
   from zero until successful device completion, from launch cost, per-level
   batch counts and shapes, and packed return bytes. Measure device events
   separately from host timestamps. Wall time in finish alone omits work
   already completed. Include submission delay before CPU workers start.
2. Give every GPU boundary root finish time G(c). For a host task u,
   earliest start is the latest child finish or worker launch, whichever
   comes later. Simulate the existing priority queue with p workers,
   accounting for coarsened leaves and parallel panel lanes. Fit durations
   by task shape and team from sampled traces. Summing subtree estimates
   across all nodes double-counts descendants.
3. Predict S plus the later of the last host task and the caller's
   completion of the GPU pivot scan, plus join overhead. Compare CPU-only
   with its own scaling path. This gives a machine-dependent minimum
   profitable offload without imposing a universal FLOP floor.

## Experiment and decision criteria

1. Capture first gravity, early transient and later nonlinear matrices
   with matching symbolic keys. Include a broad tree, a narrow tree and
   a small CPU-favorable case. Log cut, team, predicted work, bytes,
   scale barrier, GPU completion, worker idle time before release, last
   host finish, plan construction and total numeric time. Use opt-in
   tracing and compare with uninstrumented timings. Run GPU jobs through
   [the guard](../../scripts/gpu_guard.py).
2. Replay the current plans plus nearby legal endpoints on both sides,
   including beyond 45% where feasible. Reject over-memory plans before
   allocation. Screen coarsened tasks by marking forbidden intervals
   between their first and last panels, then validate shortlisted cuts
   with the existing predicate. Sample widely first and refine locally.
   Keep the best measured plan per matrix as a reference, not a claim
   of global optimality.
3. Fit on separate traces and evaluate on held-out trees and machines.
   Compare current calibration, a simple nearest-legal-cut search and
   model ranking at equal trial budgets. Report time above the best
   measured plan, cold startup, cached time and complete analysis wall
   time. Keep CPU eligibility, device failure handling, negative pivot
   checks and recorder parity. Version the plan cache when eligibility
   changes. Reject changes that only improve prediction accuracy.
4. For repeated patterns, sample normal solves first. Count numeric
   refactorizations, not steps. A single active plan cannot tell how a
   different cut performs. If sustained drift justifies a challenger,
   compare both on the same assembled values without advancing state.
   [Switching cuts](../../src/mojo/solver/sparse_ldlt.mojo#L5072) rebuilds
   allocations and the device plan. Require remaining factors × conservative
   savings per factor to exceed probing, rebuild and possible rollback.
   For example, 200 ms of overhead at 2 ms saved needs more than 100
   remaining factors. Freeze on ties or short runs. Revalidate on a new
   tree. If rankings stay stable across phases, keep one cached winner.

## MegaTall experiments

Local release builds on Ryzen 7 9800X3D and Radeon RX 9070 XT, compared
with a saved executable built from #135. Analysis time excludes parsing,
model construction, machine calibration and recorders. Cold runs include
the first tree calibration. Device jobs went through the GPU guard.
The machine picked 14 base workers and tested 14, 12 and 16 for factors.
All comparisons reused the same material thresholds. Background load and
device clocks varied, so compare within each alternating series only.

### What the partition sweep showed

Two exploratory sweeps covered 36 distinct nonzero cuts plus CPU on the
first matrix. The temporary probe rounded requested endpoints to the
nearest legal task boundary and validated them with `_valid_gpu_cut`.
It used 12 workers and timed three factors after a warmup. The wide pass
ranked 2,940 panels first at 45.10 ms. At 2,980 panels the work estimate
rose from 16.1832% to 16.1845%, yet time rose to 61.44 ms. At 2,940
panels the three measured calls spent about 1.5 ms in device setup and
scaling, 32.6 ms from worker launch to device completion, then 11–12 ms
until the workers joined. These are host intervals, not device kernel
timings. The last interval includes independent CPU work still in flight.

The finer pass also tried skipping atomic adds for updates with a single
writer at a given depth. It picked 2,945 panels, then took 2.09 s for 40
real factors. Four rotating runs at 2,938 panels and separate trials
of single-writer updates and host shell strain reuse found no convincing
steady improvement. A further 46 configurations varied separator seeds,
subtree order, coarsening, padding or maximum panel width. The best single
samples were too close to the default to justify a model-specific choice.
These probes were removed. The original solver uses the four budgets.
A learned ranking or online switching would need evidence of better
alternatives to repay its complexity and plan rebuild cost.

### Calibration and shell projection

The screening prototype used one warmup and one sample for each plan.
When the first team on a GPU cut took over 30% longer than the best
previous sample, it skipped the remaining teams for that cut. It screened
all eligible CPU teams. The two fastest distinct cuts each advanced with
their fastest team for a fresh warmup and three timed factors. A CPU win
still required a successful device confirmation. With four or fewer plans
the prototype kept the original sweep.

The projection prototype packed 72 geometry coefficients per Gauss point
and the element degree-of-freedom map on the device. It uploaded the
displacement vector each sweep and computed six strains per point before
material evaluation. The host still assembled forces and tangents.

- **Cold tree calibration alone.** Four alternating pairs took 8.85,
  9.01, 8.92, 9.10 s on #135 and 7.66, 7.67, 7.63, 7.68 s with screening.
  Both chose 2,940 panels every time. The prototype measured ten plans
  once after warmup and confirmed two, for 28 trial factors versus 48.
  The 30% pruning margin is experimental. Do not infer a portable threshold.
- **Cached shell projection alone.** With the same 2,940 panels and
  12 factor workers, median time across six alternating 40-step pairs
  fell from 5.86 to 5.81 s. All six differences favored projection,
  one by less than 1 ms. The extra device allocation was 41,184,960
  bytes. An independent check matched 2,664 host strain bit patterns.
- **Longer runs.** With 10 gravity and 500 transient steps, each default
  ordering run took 855 numeric factorizations. In A-B-B-A order,
  baseline took 100.12 and 100.49 s and projection took 98.47 and
  98.65 s. The modest saving is outside numeric LDLᵀ. In a separate
  comparison, projection plus the existing CHOLMOD NESDIS option took
  96.55 and 95.69 s versus 101.01 and 100.36 s on #135. That combination
  also changed the factor team to 16 and the cut to 4,309 of 17,586
  panels. Extra symbolic work made it unattractive on the short run.
  Two pairs are exploratory. NESDIS requires the optional library.
- **Long-run recorder check.** All 371 files contained 510 rows. Worst
  scaled differences from the original hybrid run were `9.58e-12`
  with projection and `6.80e-11` with projection and NESDIS, rounded
  up. The reference for this comparison was #135 on GPU.

### Final paired runs

Both prototypes enabled against #135 with both disabled. First run each
40-step case with a fresh tree cache, then reuse that exact plan for
its corresponding 510-step case. Each pair used opposite launch order
to the preceding pair. All ten plans chose 2,940 panels. The 40-step
recorder check against CPU had worst scaled error `1.065e-10` across
371 files. These are seconds of analysis with recorders off.

| Pair | Factor workers, old / new | Cold 40 old | Cold 40 new | Cached 510 old | Cached 510 new |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 16 / 16 | 8.840 | 7.456 | 102.684 | 99.367 |
| 2 | 16 / 14 | 8.919 | 7.560 | 101.986 | 106.754 |
| 3 | 16 / 14 | 8.885 | 7.550 | 100.425 | 97.192 |
| 4 | 14 / 14 | 9.006 | 7.742 | 98.746 | 97.106 |
| 5 | 12 / 14 | 8.964 | 7.622 | 100.617 | 99.002 |
| Median | | 8.919 | 7.560 | 100.617 | 99.002 |

The cold median fell 15.2% with five wins. The cached median fell 1.6%
with four wins. Pair 1's long runs replace a pair that overlapped an
unrelated CPU-intensive OpenSees run (252.766 and 132.955 s). None of
the long runs recalibrated and all recorded 855 factors. The cached
gain is small relative to the spread. Keep both options experimental.

### Full wall time with recorders

We repeated the [published measurement](../../benchmark/README.md#large-models)
with eight base workers, 12 factor workers and 2,940 GPU panels. Each
sample timed a fresh solver process from launch through exit, including
input, construction, analysis and all recorder output. We ran each
configuration once per round and varied the order. Calibration finished
before timing, so faster calibration contributed no savings here.
The prototype used GPU shell projection and the original ordering.

| Process wall time (s) | Round 1 | Round 2 | Round 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| CPU, 8 workers | 8.441 | 8.505 | 8.533 | 8.505 |
| #135 hybrid | 7.184 | 7.083 | 7.141 | 7.141 |
| Hybrid with projection | 6.973 | 7.009 | 6.936 | 6.973 |

The matched reduction was 2.4%. Comparing with the historical 7.279 s
would overstate the change. All 371 recorder files had 40 rows. The
largest scaled difference from a single-thread CPU run was below
`1.11e-10` across the timed runs.

### Measurement details

The [standard runner](../../benchmark/gpu/run_megatall.py) measures analysis
time and checks recorder output separately. For the cold pairs we used
a fresh tree cache per warmup, held machine settings fixed and read
`analysis_time_us.txt`. For the long comparisons we generated the input
with `uv run scripts/build_megatall_benchmark_case.py --transient-steps 500`,
invoked the solver under the GPU guard and checked the actual factor count.
We used the runner's recorder comparison with the expected row count
changed to 510.

## Follow-up on elimination ordering

**The earlier NESDIS comparison changed three settings.** It changed the
ordering, enabled shell projection and used 16 factor workers instead of
12. Holding projection on and workers at 14, native ordering took 97.48
and 101.12 s versus 99.93 and 103.80 s for NESDIS on 510 steps. Those
two pairs provide no evidence for switching the default to NESDIS.
Other activity on the machine varied during this series.

### Refining the coarse graph

A symbolic probe on the captured Model1 pattern evaluated 229 configurations,
including changes to matching, coarse graph separators, layer selection,
refinement passes, hub exclusion and leaf size. The smallest work estimate
was 28.09 GFLOPs, using 13 settings tuned on this one matrix. The simpler
experiment got to 29.07 GFLOPs using two changes together.

A prototype of the [native partitioner](../../src/mojo/solver/sparse_nd.mojo)
added a third way to separate the two sides of a coarse cut. For each crossing
edge, subtract the smaller remaining endpoint weight from both endpoints.
Mark vertices that reach zero as separators. Every crossing edge then
touches a separator. This permits picking light vertices from both sides.
For each candidate, run one Fiduccia–Mattheyses pass toward each side
before local refinement and the existing balance check. This affects
native multilevel ordering for both CPU and GPU. Other ordering methods
can still win the solver's selection.

| Ordering | Structural GFLOPs | Nonzeros in L | Largest front | CPU replay | Hybrid replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 31.54 | 41,673,855 | 1,749 | 2.698 s | 2.675 s |
| Native with coarse refinement | 29.07 | 40,162,260 | 1,581 | 2.534 s | 2.549 s |
| CHOLMOD NESDIS | 29.12 | 40,143,846 | 1,569 | 2.570 s | 2.596 s |

The [replay](../../benchmark/gpu/replay_ldlt.mojo) used one captured CPU
trace with 40 factors and 50 solves. For this probe both `SparseLDLT(8)`
constructors in a temporary copy used 14 workers. The hybrid runs used
a fixed 18% trial budget, selecting 2,940, 3,018 and 4,309 panels
respectively. Values are median factor plus solve time, excluding symbolic
analysis, across four CPU and three GPU runs per ordering. Each series
rotated the order. No factor was rejected and no solution exceeded the
replay error limit. The CPU and hybrid experiments ran separately. Compare
orderings within each column. The more complex 13-setting variant reached
2.508 s on hybrid replay. That small extra gain on the training matrix
did not justify keeping the extra tuning parameters.

### Full 510-step comparison

Same executable, 14 workers, GPU shell projection on, cached tree plans,
855 factors per run. Only coarse refinement varied. We discarded an entire
preliminary series that overlapped CPU-heavy OpenSees jobs (101–173 s).
For the repeat, each process started after a three-second interval with
less than 0.75 core of observed CPU activity. This controls launch
conditions and cannot guarantee isolation for the whole run.

| Pair | Native seconds | Refined seconds |
| --- | ---: | ---: |
| 1 | 98.641 | 96.668 |
| 2 | 96.671 | 96.403 |
| 3 | 96.581 | 96.558 |
| 4 | 97.077 | 98.555 |

The median moved from 96.874 to 96.613 s (0.27%). The first-matrix
estimate fell 7.8%, but median factor time barely moved (39.607 to
39.545 s). Median solve time fell from 11.118 to 10.698 s and symbolic
time rose from 0.310 to 0.326 s. Phase medians do not add to the total
median. The replay gain does not establish a sustained analysis speedup.

The 40-step CPU comparison across 371 recorder files had worst scaled
error `2.22e-9` rounded up. On 510 steps the comparison with the #135
hybrid reference across the same 371 files gave `7.68e-11`. The prototype passed bounds-checked tests of separator validity and balance.

### Does factor offload still pay?

With refined ordering and GPU materials held fixed, we supplied separate
local cache files for valid 14-worker placements. In hybrid, CPU, CPU,
hybrid order the 510-step runs took 97.856, 97.745, 97.707 and 98.536 s.
The CPU placement reported 855 calibrated CPU factors and zero GPU
factors. The two medians differ by only 0.47 s. This small sample gives
no reason to force either placement. On the initial matrix, the 3,018-panel
hybrid plan had beaten CPU by 41.63 versus 47.98 ms. The first matrix
was a poor predictor of the long-run margin here. A useful next experiment
would compare paired samples at the gravity-to-transient transition with
the cost of rebuilding the device plan included.
