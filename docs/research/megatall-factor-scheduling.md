# MegaTall factor scheduling after #135

## Workload

The [first experiments](megatall-gpu-experiments.md) reduced assembly
and solve time. This follow-up isolates numeric factorization. The trace
came from the prototype GPU build on the same 9800X3D and RX 9070 XT,
with 10 gravity and 30 earthquake steps. Each replay factors 40 real matrices
and solves 50 right-hand sides. The input is fixed across variants.

Timing starts at the numeric factor call. A separate diagnostic starts
immediately before host workers launch and ends when the GPU prefix is
available on the host. This delivery interval overlaps host work and
excludes the initial upload and row scaling. It includes host scheduling
and copying factors back. Adding it to the factor time would double count.

To measure overlap, mark every GPU task and propagate the mark to its
parents in the coarsened factor task graph. At GPU completion, before
releasing the GPU roots, read the atomic remaining-task count and subtract
the marked tasks still accounted for in that counter. That leaves the
number of unfinished independent CPU tasks. A zero means the independent
work has drained. A positive count can still leave some workers idle.
Neither the count nor the duration measures device utilization.

## Moving the CPU/GPU boundary

The table uses ten factor workers and the mean of two passes per cut in
opposite orders. Each pass includes 40 factors. We used the last
pass per order for nondefault cuts, since each stage reported the same
list of legal cuts and the repeated probes wrote the same log names.

| GPU panels | Delivery (ms) | Factor (ms) | No independent CPU tasks left |
| ---: | ---: | ---: | ---: |
| 1,355 | 11.01 | 53.66 | 0/80 |
| 2,553 | 22.46 | 51.35 | 0/80 |
| 2,936 | 28.49 | 49.57 | 0/80 |
| 2,939 | 35.88 | 49.76 | 7/80 |
| 2,940 | 36.76 | 49.24 | 8/80 |
| 3,702 | 39.01 | 61.24 | 53/80 |
| 4,795 | 44.26 | 68.52 | 80/80 |

Adding 762 panels above the calibrated cut increased delivery by only
2.25 ms but added about 12 ms to factor time. The cut changes which
ancestors can run before delivery. At 2,940 panels 23 tasks remained
blocked, counting the GPU roots. At 3,702 panels that count rose to 48.
A split chosen by device throughput alone would miss that effect.

## Kernel screening

The host sweep fixed the GPU prefix at 2,940 panels, with ten factor
workers and scratch planned for up to sixteen. Four passes reversed the
order every other time. The median run averaged 50.64 ms per factor.
Neither packing smaller updates (`pack`, 50.78 ms), requiring larger
updates (`less`, 51.51 ms), using only six-column or eight-column tiles
(`narrow` and `eight`, 50.67 and 52.02 ms), nor using twelve columns
more often (`wide`, 51.54 ms) improved on it.

The device sweep used eight assembly workers and planned up to ten factor
workers. Four passes at the same cut tested two or eight scatter columns
(`c2`, `c8`), lower and higher thresholds for dense updates (`dense`,
`sparse`), alternate dense tile widths (`tile8`, `tile32`) and a host
rank loop unrolled by two (`unroll`). The stock median was 49.72 ms
and the quickest was 48.74 ms for two scatter columns. The latter won
only two paired replays out of four, so the full case is the deciding test.

## Joint worker and panel sweep

Each of three rounds shuffled 20 combinations of five adjacent cuts and
four host teams. Scratch and scheduling plans used a maximum of 14
workers throughout. Each cell is the median per-factor time in ms.

| GPU panels | 8 workers | 10 | 12 | 14 |
| ---: | ---: | ---: | ---: | ---: |
| 2,936 | 51.19 | 50.24 | 49.10 | 46.21 |
| 2,938 | 51.53 | 49.81 | 47.36 | 46.00 |
| 2,939 | 51.46 | 49.13 | 48.51 | 46.88 |
| 2,940 | 50.93 | 49.33 | 47.35 | 45.72 |
| 2,941 | 50.37 | 49.27 | 48.28 | 47.23 |

Fourteen workers won at every cut by median. They also produced a
64.85 ms outlier at 2,940 panels, included in the analysis. The #135
launcher tried only the selected assembly worker count and its immediate
neighbors. That gave 8, 6 and 10 on this machine.

All 132 replays in this analysis completed without rejections, corrections or
solutions above the replay error limit of 1e-5. Worst solution error
was below 4.64e-10. These replays do not advance material history.

## Full solver decision

**Leave the wider worker search open and reject the two-column kernel.**
All comparisons below use the prototype from the
[first experiments](megatall-gpu-experiments.md) as control. The
paired results include recorder output
and exclude calibration. Each row below reports the median within-pair
percentage reduction. A negative reduction means the trial took longer.

| Change | Steps | Pairs faster overall | Numeric factor | Analysis | Total case |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two scatter columns | 40 | 3/8 | −1.52% | −1.24% | −1.08% |
| 14 factor workers | 40 | 4/4 | 7.57% | 3.11% | 2.57% |
| 14 factor workers | 510 | 4/4 | 5.28% | 1.41% | 1.41% |

The wider search chose 14 factor workers on its first calibration with
the GPU prefix unchanged at 2,940. Assembly stayed at eight workers.
The paired runs reused the selected plan and compared it with the
original ten-worker plan in alternating order. The 510-step analysis
saved 0.45 to 2.62 seconds per run. Triangular solve time increased
1.16% by paired median. All 371 recorders had matching dimensions and
finite values. The largest scaled difference using the earlier comparison
method was below 1.86 × 10⁻¹¹. Both builds used 40 factors and 50 solves
on the short case and 855 factors and 865 solves on the long case.

The GPU guard stopped two incomplete attempts at the fourth long pair
as desktop VRAM use changed. The completed pair used a reduced 2 GiB
MAX allocator pool for both runs with the guard limits unchanged.
The first three long pairs also improved individually. The measurements
come from a shared desktop and the change is incremental. Adding these
percentages to the earlier gains would mix different baselines.

### Calibration cost

The prototype launcher tested one extra available team near 1.75 times
the assembly count, subject to the solver's existing 2× limit. The
ratio is a search heuristic from this machine. The actual tree timings
determined whether to use that team. An explicit `STRUT_THREADS` still
selects only the requested count. Candidate lists participate in the
cache key, so a changed list triggers fresh tree calibration once.

Here the extra team ran four factors at each of three hybrid cuts
and the CPU cut. Its measured medians were 49.57, 46.87, 70.88 and
52.30 ms. Multiplying their sum by four estimates 0.88 s of extra
cold calibration, assuming warmups take the median time. At the observed
warm savings, a short one-off job can lose time. Approximately six repeated
40-step analyses on the same cached tree recover that cost. A typical
510-step run would recover it within one analysis.
