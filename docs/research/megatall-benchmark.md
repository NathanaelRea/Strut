# MegaTall performance and accuracy

**Use 400 earthquake steps for timing and 1,000 for accuracy.** At 400 steps
Strut took 358 s on one core and 109 s on eight, giving speedups of
**8.17×** over OpenSees and **3.84×** over patched OpenSeesSP. That run
ends at 8 s. Just 13 steps later, the original OpenSees SparseSYM
configuration veered away from the other solvers. The timing configuration,
UmfPack + Plain, tracked the reference through 20 s.

The distinction matters when choosing a convergence test. At the timing
tolerance of `0.05`, Strut, UmfPack and Mumps agree very closely with one
another. Their largest drift difference from a tighter solution is 388 parts
per million (ppm) of peak drift. At `1e-6` this fell to 5.27 ppm in both
Strut and UmfPack.

[Timing results](#the-400-step-benchmark) · [Step histories](#why-400-steps) ·
[Accuracy and runtimes](#the-1000-step-check) · [Step 413](#what-happened-at-step-413) ·
[Optimization targets](#where-to-spend-optimization-time) · [Reproduction](#reproduce-the-study)

## The 400-step benchmark

We measured wall time on December 17–18, 2026 on a Ryzen 7 9800X3D
with eight physical cores and a Radeon RX 9070 XT. The benchmark checkout
was [`49e670e0`](https://github.com/NathanaelRea/Strut/commit/49e670e09ba85bd433a7389aea69610a19ef413e).
We reused the Strut binaries built at [`cb49b400`](https://github.com/NathanaelRea/Strut/commit/cb49b400aad5d846981d211dd9c4aaa591292741)
with Mojo 1.2.0. This was an **exploratory pass**. Each tower and validation
configuration ran once. The two frames use medians of three runs.

| Workload | OpenSees 1 core | Strut 1 thread | SP 8 ranks | Strut 8 threads | Hybrid 8 + GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| MegaTall, 162,624 DOFs | 2,928.93 s | 358.39 s | 418.97 s | 108.98 s | 99.77 s |
| Force-based frame, 1,728 DOFs | 5.593 s | 0.668 s | — | 0.282 s | — |
| Displacement-based frame with P-Delta, 1,728 DOFs | 6.224 s | 0.631 s | — | 0.318 s | — |
| Validation, 57 cases | 603.01 s | 247.18 s | — | 198.16 s | — |
| Same 53 cases as the earlier report | 598.78 s | 242.57 s | — | 193.48 s | — |

The table includes process startup, model construction, analysis and output.
We timed each tower configuration separately. We discarded an interrupted
OpenSees attempt and a Strut start that overlapped another test suite.
Hybrid used eight CPU workers and 2,940 GPU panels after an untimed warmup.
It took 8.5% less time than Strut CPU and was **4.20×** faster than SP.

The tower ran 10 gravity steps followed by 400 earthquake steps at 0.02 s.
The frames kept their own 10 gravity and 40 earthquake steps at 0.01 s.
Their one-core speedups were 8.37× and 9.87×. No SP or Hybrid measurements
were made for the frames or validation cases.

All 1,080 validation cases completed on all three configurations. We kept
each case that took at least one second on any of them. Strut won 50 of
57 one-core comparisons, for a 2.44× speedup on summed time. Holding the
[earlier three-run selection](https://github.com/NathanaelRea/Strut/blob/49e670e09ba85bd433a7389aea69610a19ef413e/docs/benchmark-opensees-examples.md)
fixed gives 2.47×. Builds and tests overlapped part of validation, so this
single pass cannot establish a regression. The rocking boundary condition
and effective stress slope cases accounted for 52% of Strut's eight-thread
total.

[Wall times and ratios (CSV)](megatall-data/wall-times.csv) ·
[57 validation cases and membership in the previous 53 (CSV)](megatall-data/validation.csv) ·
[Full benchmark report](../benchmark-opensees-examples.md)

### Why the eight-core advantage is smaller

There are two different comparisons. Going from one to eight threads sped
up **Strut itself by 3.29×**. The reference time dropped by **6.99×**
because the eight-core comparison also changed the OpenSees executable,
linear solver and equation ordering. Thus 8.17 × 3.29 / 6.99 ≈ 3.84.
This ratio alone cannot tell us how much MPI, the solver or the partition
contributed.

| Run | Linear system and numbering | Parallel work |
| --- | --- | --- |
| OpenSees Tcl 3.8.0, one core | UmfPack + Plain | One BLAS thread. UmfPack orders the equations internally. |
| [Patched OpenSeesSP 3.8.0](../../benchmark/README.md#openseessp-on-megatall) | Mumps + RCM | Eight MPI ranks, one BLAS thread each. METIS partitions the domain. |
| Strut CPU | SparseSYM + RCM input | One or eight threads share a matrix. Strut uses its own factorization. |
| Strut Hybrid | Same Strut input | Eight CPU workers plus the GPU. |

The [earlier 30-step earthquake](../../benchmark/README.md#earlier-30-step-earthquake)
illustrates the effect. Standard OpenSees took 229.66 s with one BLAS
thread and 159.41 s with eight. Patched SP took 34.39 s. The same 9.90 s
Strut result is 16.1× faster than threaded standard OpenSees and 3.47×
faster than SP. We used the faster matching eight-core reference.

We kept the grouped Tcl recorders for 116 vertical base reactions, 128
horizontal story displacements and 127 interstory drifts. SP reconstructs
the last two from high-precision node displacements inside the timer.
All 152,110 values per run passed the 10 ppm comparison. Strut's CPU files
were byte-identical across thread counts. Relative to each recorder group's
peak in serial OpenSees, the largest difference was 4.86 ppm for Strut CPU
and Hybrid and under 0.01 ppm for SP.

An older split-recorder conversion forced OpenSees to compute reactions 116 times
per step. Its [122× result](../why-strut-is-fast.md#the-cost-of-asking-for-one-reaction)
does not describe this workload.

## Why 400 steps

The [reconstructed Model 1](../../scripts/megatall_recon/README.md) has
27,220 nodes and 50,350 elements. Its synthetic record has 4,000 samples
at 0.01 s, covering a nominal 40 s. A full analysis takes 2,000 steps at
0.02 s. The largest input acceleration is **2.20 m/s² at 11.38 s**.
The largest response in the first 20 s arrives considerably later.

![Both plots share a 40-second timeline. Cumulative eight-core speedup reaches 3.97× at step 400 (8 s). The timing trace ends at 4.01× at step 600 (12 s), just after peak acceleration at 11.38 s.](../images/megatall-timing.svg)

We timed the first 12 s of shaking (600 steps) in a separate pair of runs.
Each ratio divides elapsed time on eight SP ranks by elapsed time on
eight Strut threads at the same step. The Tcl clock includes input and
gravity but excludes process launch, teardown and SP reconstruction.
The earthquake-only clock starts after gravity.

| Earthquake step | Time | Peak input so far (m/s²) | Strut from Tcl start | SP from Tcl start | Ratio from Tcl start | Earthquake only |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 0.6 s | 0.0055 | 12.06 s | 34.92 s | 2.90× | 3.98× |
| 150 | 3 s | 0.2134 | 37.40 s | 137.61 s | 3.68× | 4.04× |
| 300 | 6 s | 0.8888 | 81.92 s | 320.94 s | 3.92× | 4.08× |
| 400 | 8 s | 1.8920 | 113.05 s | 448.56 s | 3.97× | 4.09× |
| 600 | 12 s | 2.2000 | 175.35 s | 703.01 s | 4.01× | 4.09× |

The cumulative ratio stayed within 2% of its final value from step 317
and within 1% from step 409. That makes 400 a practical timing cutoff.
The **3.97×** checkpoint and the standalone **3.84×** result come from
different runs and clocks. Within-run convergence does not measure
run-to-run uncertainty.

- The first 134 earthquake steps took one iteration each. Step 135 was
  the first to take two. Steps 158–174 and 178–181 returned to one.
  Every subsequent step took two at the timing tolerance.
- From step 182 through 600, median step times were 310 ms in Strut
  and 1,269 ms in SP. The middle 90% of speedups spanned 3.84–4.38× for
  individual steps and 4.00–4.19× for rolling 25-step windows.
- Separate [150-step runs](../performance-log.md#2026-12-17--megatall-with-150-earthquake-steps)
  took 34.60 and 35.29 s with eight Strut threads and 106.79 s with one.
  Shaking took 87–88% of eight-thread wall time. At 600 steps it took
  96.5%. Full process times at 600 were 575.82 s for Strut on one thread,
  175.62 s on eight, and 704.47 s for SP. All 226,310 responses passed.

[Step times, iterations and cumulative ratios (CSV)](megatall-data/step-times.csv) ·
[Stage timings](../performance-log.md#2026-12-17--megatall-through-the-peak-of-the-earthquake)

## The 1,000-step check

The first 400 steps reached only 53.2% of the peak drift seen through 20 s.
To test whether the faster configuration lost accuracy later, we compared
all 371 channels at each of 1,000 earthquake steps after the same 10
gravity steps. We checked gravity separately. No OpenSees run needed a
retry. Iteration counts describe solver work and cannot establish when
a material yielded.

The reference was serial OpenSees with UmfPack + Plain and
`NormDispIncr 1e-7 30`. Patched SP with Mumps + RCM at the same tolerance
matched the reference's iteration count at every step and all three
histories within 1e-11% of their respective peaks. This checks numerical
agreement at the chosen time step. Time-step convergence and the physical
accuracy of the reconstructed materials remain separate questions.

For each group, we divided the largest absolute difference over all
channels and earthquake steps by that group's largest absolute reference
value over 20 s. A difference can exceed 100% if two traces have opposite
signs. The last column compares the magnitudes of the two peak drifts,
regardless of when they occurred.

| OpenSees configuration | Tolerance | Earthquake iterations | Reactions | Displacements | Drifts | Peak drift change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UmfPack + Plain | 0.05 | 1,845 | 0.00391% | 0.00904% | 0.0388% | −0.00353% |
| UmfPack + RCM | 0.05 | 1,845 | 0.00391% | 0.00904% | 0.0388% | −0.00353% |
| Mumps + RCM, patched SP | 0.05 | 1,845 | 0.00391% | 0.00904% | 0.0388% | −0.00353% |
| SparseSYM + RCM | 0.05 | 1,843 | 33.0% | 215.3% | 145.6% | +31.5% |
| UmfPack + Plain | 1e-3 | 1,961 | 0.00174% | 0.00900% | 0.0388% | −0.00352% |
| UmfPack + Plain | 1e-5 | 2,370 | 0.000440% | 0.00203% | 0.00554% | −0.000893% |
| UmfPack + Plain | 1e-6 | 3,376 | 0.0000439% | 0.000231% | 0.000527% | −0.000127% |
| UmfPack + Plain | 1e-7 | 4,667 | Reference | Reference | Reference | Reference |

**Plain numbering held up.** At `0.05`, the two UmfPack orderings and
Mumps took the same number of iterations at every step. Each matched
UmfPack + Plain within 0.000004 ppm. Strut matched UmfPack + Plain
within 0.00012 ppm at each of the three tolerances tested in both engines.
The one- and eight-thread Strut recorder files were byte-identical at
each setting.

**The loose tolerance left a growing difference.** The worst UmfPack drift
discrepancy rose from 5.18 ppm in steps 401–600 to 75.8 ppm in 601–800
and 388 ppm in 801–1,000. The largest story displacement discrepancy was
0.0304 mm. Peak drift occurred at step 972 (19.44 s) in pair 111 in both
runs, at 0.191853% of story height versus 0.191860% in the reference.
The timing run's peak drift magnitude was only 0.00353% lower.

![OpenSees SparseSYM departs from the reference at step 413 and reaches 711 mm. Tightening the UmfPack tolerance reduces the late drift discrepancy.](../images/megatall-accuracy.svg)

### What happened at step 413

The [original authors](https://opensees.berkeley.edu/wiki/index.php/Mega-Tall_Building_Benchmark_Models)
compared CPU and GPU histories against one another and MSC.Marc using
El Centro. They do not say that the length of the record required SparseSYM.
Our reconstruction uses synthetic excitation and substitutes ConcreteS
for the unavailable PSUMAT in walls and coupling beams. These findings
apply to that reconstruction in OpenSees 3.8.0.

Step 413 (8.26 s) was SparseSYM's only one-iteration step after step 200.
The [displacement increment test](https://opensees.berkeley.edu/wiki/index.php/Norm_Displacement_Increment_Test)
accepted a correction norm of 0.03361 against a limit of 0.05, even
though the reported residual norm was 7.88 × 10⁹. Changing only the
system to UmfPack in both stages, keeping RCM, gave two iterations
and a residual norm of 5.31 × 10⁴.

We replayed SparseSYM through step 450 with a tolerance of `0.001` at
step 413 alone. All three output files matched the first run byte for
byte through 412. Step 413 now took three iterations. We restored
`0.05` at step 414.

| Step | Reference roof | Original SparseSYM | Replay |
| ---: | ---: | ---: | ---: |
| 412 | −30.127 mm | −30.214 mm | −30.214 mm |
| 413 | −31.599 mm | −30.361 mm | −31.689 mm |
| 449 | −213.671 mm | +257.050 mm | −213.693 mm |
| 450 | −217.794 mm | +272.536 mm | −217.815 mm |

At step 450 the roof error fell from **490 mm to 0.021 mm**. The original
run went on to a peak roof displacement of 711 mm against 336 mm in the
reference and still differed by 237 mm at step 1,000. The replay isolates
the effect of accepting that step early. The [underlying solver discrepancy](../opensees-bugs.md#megatall-sparsesym-accepts-a-step-with-a-large-residual)
remains open.

[Roof histories, replay and drift discrepancies (CSV)](megatall-data/tower-history.csv)

### Runtime at each tolerance

Wall times below use hours, minutes and seconds. The three Strut
single-thread runs were timed directly with GNU time in sequence. The
other twelve times are approximate, reconstructed from solver logs and
output timestamps while jobs shared the machine. SP times here end at
solver output, before offline reconstruction. Use the separate
[400-step measurements](#the-400-step-benchmark) for performance claims.

| NormDispIncr | UmfPack + Plain | UmfPack + RCM | SparseSYM + RCM | SP Mumps + RCM | Strut 1 thread | Strut 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 2:25:15 | 2:45:46 | 12:00:00 | 0:23:11 | 0:16:41 | 0:06:38 |
| 1e-3 | 2:36:55 | — | — | — | — | — |
| 1e-5 | 3:04:35 | — | — | — | — | — |
| 1e-6 | 4:06:28 | — | — | — | 0:28:44 | 0:08:20 |
| 1e-7 | 6:01:52 | — | — | 0:56:39 | 0:39:02 | 0:13:04 |

Of the UmfPack tolerances tested, `1e-6` was the loosest to meet 10 ppm
against the tighter reference in every group. It used 28% fewer iterations
than `1e-7`. Tightening from `0.05` to `1e-6` cost 72% more time on one
Strut thread and reduced the maximum drift discrepancy by a factor of 74.
The observed ratios of serial UmfPack + Plain time to one-thread Strut
time were 8.7× at `0.05`, 8.6× at `1e-6` and 9.3× at `1e-7`. Different
background loads limit how precisely those ratios can be compared.

[All 15 configurations, runtimes and errors (CSV)](megatall-data/accuracy.csv)

## Where to spend optimization time

The [follow-up CPU study](megatall-next-speedup.md) tests row ownership,
state reuse and factor scheduling on the same model. It also estimates
the work that would have to disappear to double end-to-end performance.

The [600-step profile](../performance-log.md#2026-12-17--megatall-through-the-peak-of-the-earthquake)
measured 165.46 s of earthquake analysis on eight Strut threads. Numeric
factorization took 60.96 s (36.8%) and assembly took 48.88 s (29.5%).
Triangular solves took 13.99 s and saving fiber state took 10.63 s.
The first two phases account for two thirds of the time.

1. **Assembly.** In the shorter diagnostic, factorization sped up 4.84×
   from one to eight threads and assembly only 2.80×. Profiled samples
   clustered in the matrix scatter loops. Test precomputed row ranges
   and stable ownership of destination rows while preserving summation order.
2. **Factorization and state.** Measure scheduling and triangular solves
   on the longer two-iteration stretch. Test batching independent fiber
   state copies across section definitions. Sharing identical definitions
   alone produced no consistent total-time win.
3. **Setup.** Changing section declaration order saved about 0.45 s of
   model construction. Avoiding redundant load queries saved about 0.14 s
   in the short trial. Keep the fallback behavior intact. Neither
   experiment justifies changing the model used for comparison.

The [phase breakdown and experiments](../performance-log.md#2026-12-17--where-megatall-loses-cpu-scaling)
include the profiler overhead, background load and inconclusive runtime
controls. No solver defaults changed.

## Reproduce the study

- Follow the [400-step timing commands](../../benchmark/README.md#large-models)
  and the [600-step setup](../../benchmark/README.md#megatall-with-600-earthquake-steps).
  The case name counts gravity as well as earthquake steps.
- For the [1,000-step accuracy check](../performance-log.md#2026-12-18--megatall-accuracy-through-1000-earthquake-steps),
  use 17 significant digits, the same excitation and time step, and
  the stated tests in both stages. Compare all rows at matching times.
- To redraw the two histories from the included CSVs and the seeded
  motion generator, run `uv run python -m scripts.docs.plot_megatall_histories`
  from the repository root. Redrawing uses no solver or GPU.
