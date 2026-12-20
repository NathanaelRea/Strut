# MegaTall direct solves and separator compression on eight CPU cores

**Keep the stock direct solver for MegaTall.** We investigated whether
sparsified nested dissection (spaND) could make Strut faster by shrinking
the dense part of the factorization. Even when we [reused the preconditioner
within each stage](#what-changed-the-outcome), the extra cost of solving
outweighed the savings. Over 40 factorizations and 50 solves we saved
131 ms in setup and spent an extra 558 ms on solves.

We ran the exact cache layout and update fusion changes through the full
nonlinear analysis. Neither showed a consistent speedup under varying
CPU load. Stock Strut took a median **116.18 s** over three runs. The
fastest experimental run took **111.21 s** and had the least contention.
All spaND timings below come from replaying captured linear systems.

## All 410 steps with recording enabled

| Run | CPU version | Wall | Analysis | Factor | Solve | Other busy CPUs¹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Stock | 157.88 s | 156.00 s | 50.87 s | 11.76 s | 5.20 |
| B | Alignment + fusion | 122.88 s | 120.75 s | 41.30 s | 9.89 s | 3.41 |
| C | Alignment | 116.78 s | 115.51 s | 40.07 s | 9.61 s | 2.91 |
| D | Stock | 116.18 s | 114.85 s | 40.68 s | 9.47 s | 2.87 |
| E | Fusion | 118.12 s | 116.84 s | 41.37 s | 9.57 s | 2.91 |
| F | Alignment + fusion | 111.21 s | 109.88 s | 38.61 s | 9.33 s | 2.02 |
| G | Stock | 115.71 s | 114.42 s | 40.61 s | 9.45 s | 2.62 |

¹ Approximate mean number of logical CPUs busy outside the solver. See
the [sampling method](#measurement-protocol).

All seven runs completed 655 factorizations and 665 solves on eight physical
CPU cores, with zero GPU factorizations. The 371 recorder files matched byte
for byte across runs, covering 152,110 finite numbers per run. Analysis
includes the factor and solve times.

Other work varied on this shared desktop. The first stock run overlapped another
solver benchmark. Its time is included in the median. Runs C, D and E had
similar sampled outside CPU loads. Alignment cut factor time by 0.62 s compared
with stock in D, while the whole run took 0.60 s longer. Comparing the fastest
trial of one variant to the busiest stock run would overstate the gain.

In runs F and G, alignment plus fusion finished 4.50 s (3.9%) ahead of stock.
Only 2.12 s of that gap was in numeric factorization and solves. Run F also had
the lowest outside load. Retest the combination on an idle machine before
changing defaults.

## Combining cache layout, update fusion and spaND

The exact layout and fusion changes can be used together. The layout aligns the
external part of wide factor columns to 64-byte cache lines and rounds movable
work boundaries to 16 rows. Fusion pairs consecutive updates with identical
destinations and preserves their accumulation order. Both changes also work on
the exact part of a partially compressed factorization.
[The earlier experiments](sparse-factorization-strategies.md#full-precision-cpu-experiments)
explain the kernels.

We tried every combination on the same 10 matrices and 12 right-hand sides
from a 410-step run. After Strut eliminates the interior variables, the
shallow cut passes 4,125 remaining variables to the prototype. The deep cut
passes 19,437. We used full second-order spaND at tolerance 0.1 for both.

The table gives **seconds for all numeric factorizations and solves**,
averaged over two runs in opposite order. It includes interface conversion,
scaling, basis selection, coarse factorization and iteration costs. It
excludes symbolic analysis, trace I/O, nonlinear element calculations and
checking the answer against the capture.

| Exact kernels | Direct | With shallow spaND | With deep spaND, failed accuracy |
| --- | ---: | ---: | ---: |
| Existing layout | 0.787 | 1.261 | 6.854 |
| Aligned layout | 0.769 | 1.259 | 6.537 |
| Pair fusion | 0.774 | 1.278 | 6.757 |
| Aligned layout and pair fusion | 0.773 | 1.252 | 6.749 |

At compression tolerance 0.1 the shallow version retained about 1,072 of 4,125
interface coordinates on average. The basis calculation and projection alone
took 228 ms across ten factorizations with the existing layout. The whole direct
factorization took 617 ms. Only 8.8% of the original factor arithmetic was
available at this cut. The compressed solve still needed 19 iterations per
gravity right-hand side and six per earthquake right-hand side. All 12 answers
passed, with a worst relative difference of 1.66 × 10⁻¹¹ or less.

The deeper version reached 56.5% of original factor arithmetic and retained
about 8,065 of 19,437 coordinates. All four gravity solves hit the 50-iteration
cap. The worst relative solution error was 1.30 × 10⁻³. This failure occurred
with every combination of exact kernels. A single earthquake system would have
been misleading. On factor 145, full second-order compression at the same cut
and tolerance took 15 iterations versus 29 for first order and met the accuracy
target. It still took 403 ms for factor and solve versus 72 ms for direct LDLᵀ.

We also ran four rounds on the first 40 matrices and 50 right-hand sides. The
median within-round change in factor-plus-solve time versus the unchanged layout
was +0.18% for alignment, +0.12% for fusion and −0.73% for both. All 800 solves
matched the captured solutions exactly. Tiny changes in these times are hard to
distinguish from background work.

## What the prototype implements

We used
[Strut at 286e9924](https://github.com/NathanaelRea/Strut/commit/286e9924c40e33d2006ec4007f305987a64a4341).
The experiment used an isolated CPU replay and a separate full-case binary. No
shipped solver options changed. Across 103 replay trials we timed 1,556
factorizations and 1,878 solves, including repetitions of the same systems. The
52 accuracy failures were the same four gravity right-hand sides hitting the
iteration cap in 13 trials at the deeper cut with ε = 0.1. No factorization was
rejected.

1. Use the same Auto ordering and elimination tree as Strut. Mark panels of
   width at least 64 and depth at most 8 or 14, counting the root as zero.
   Include every ancestor of a marked panel. The two choices mark 26 or 138
   panels. The work share counts their own factorization and the updates they
   send, excluding updates they receive from the interior. Counting all work
   *received* by a separator overstates what compression can save.
2. Let Strut eliminate the unmarked variables in FP64. Assemble the actual Schur
   complement on the marked panels by skipping their outgoing updates and
   pivots. Save this complement and use identity on the retained coordinates in
   Strut’s triangular factors. Pass the reduced right-hand side to the interface
   solver between the forward and backward sweeps. This does not require first
   computing an exact solution.
3. Apply a block Cholesky scaling so the diagonal blocks become identities.
   Process independent interfaces together using graph coloring. For the current
   scaled off-diagonal rows B of each interface, diagonalize BBᵀ and keep
   directions with singular value above ε. This uses a full spectral
   decomposition. The
   [paper’s Algorithms 3.1–3.2](https://arxiv.org/pdf/2007.00789#page=13) use a
   special partition and early-stopping rank-revealing QR. We used the existing
   Strut panel graph, including an experiment merging successive connected
   panels up to 512 coordinates.
4. Apply the
   [first-order, second-order or superfine approximation](https://arxiv.org/pdf/2007.00789#page=5).
   First order discards the fine coupling E. Full second order retains it in the
   forward and backward factors and drops the EᵀE update to the next Schur
   complement. The superfine scheme omits directions with coupling at most ε²
   from those factors too. The two-level experiment merges consecutive connected
   coarse blocks up to 384 coordinates, then repeats scaling and sparsification
   before the last block Cholesky.
5. Use preconditioned conjugate gradients on the original reduced system. Stop
   at relative recursive 2-norm residual 10⁻¹⁰ or 50 iterations. Recompute and
   record the true reduced residual. Judge each expanded solution by the replay
   driver’s relative infinity-norm difference from the original FP64 solution,
   with a limit of 10⁻⁵. Also record the full-system residual. These checks
   concern individual linear solves. Only the direct variants went through the
   full nonlinear trajectory.

The prototype uses FP64 C++ and OpenBLAS 0.3.29 for the interface solver, with
eight OpenMP workers and one BLAS thread per call. The preconditioner sweeps are
serial, the matrix product is parallel, and block conversion and allocation are
charged to the run. These results characterize this implementation and
partition. A faster basis finder, a different multilevel partition or an
implementation that avoids the extra copy could change the costs. The published
sTiles package is a separate factorization backend. It selected sparse
supernodal mode on this case and
[lost the earlier replay](sparse-factorization-strategies.md#stiles-on-the-same-matrices).
We kept Strut’s exact interior for these combinations.

## What changed the outcome

**The second compression level saved no iterations.** At ε = 0.1, the
shallow cut reduced 4,125 interface coordinates to an average of 1,072
after one level and 219 after two. The 94.7% reduction describes the
dimension of the remaining coarse system. The experiment still had to
solve for all 155,130 unknowns. Both versions took 124 iterations across
the 12 right-hand sides. Building and applying the second level raised
the measured time to 1.54 s. Merging interfaces up to width 512 before a
single compression level reduced the total to 88 iterations but cost 1.79 s.

**On gravity, tolerance and interface selection both mattered.** Tightening the
deep cut to 0.01 passed all 12 solves, retained 14,006 coordinates and cost 4.21
s. At 0.001 the result was 17,582 coordinates and 3.73 s. Merging up to width
512 also passed at 0.1, with an 8.30 s total. The direct block Cholesky control
on the same extracted deep interface took 2.63 s. The unmodified Strut
implementation had a substantial advantage even before adding any compression.
This difference includes conversion to the prototype’s block format, fill,
scheduling and kernel performance.

**Reuse gave the closest results.** On the shallow cut at ε = 0.1, the full
second-order scheme took 124 iterations across the sample, versus 240 for first
order and 131 for superfine. With the aligned layout, freezing the basis for
each stage and recomputing the coarse factor took 1.11 s. Holding the entire
reduced preconditioner fixed for each stage cost 0.98 s. The current matrix and
exact interior were still rebuilt each time. On 18 selected earthquake matrices
at ε = 0.01, freezing that preconditioner took 1.434 s against 1.430 s for
freezing the uncompressed reduced factor. Direct aligned Strut took 1.30 s.

We then tested reuse over 40 consecutive factorizations and 50 solves, with both
cache changes active. We rebuilt the exact interior every time and the reduced
preconditioner only twice, once per stage. The table averages two runs in
opposite order at the shallow cut and ε = 0.01.

| Method | Factor and setup | Solve | Combined |
| --- | ---: | ---: | ---: |
| Direct | 2.360 s | 0.688 s | 3.047 s |
| Reused full second order | 2.228 s | 1.246 s | 3.475 s |
| Reused superfine | 2.320 s | 1.133 s | 3.453 s |

All three methods passed the accuracy check. Totals use unrounded times.
Full second order saved about 131 ms of setup but added 558 ms to solves. At
this setup cost the 50 solves would have to fit within 819 ms to break even.
Reducing the cost of basis discovery alone cannot close that gap. The next
useful experiment would accelerate application of the reduced preconditioner,
especially the serial forward and backward sweeps, and avoid converting the
interface every time. Check the gravity residuals separately.

## Measurement protocol

The [host replay driver](../../benchmark/gpu/replay_ldlt.mojo) reads captured
matrices, right-hand sides and reference solutions. We used temporary
modifications to the driver and solver. The experimental variants are
unavailable as Strut options.

Use [the MegaTall case builder](../../scripts/build_megatall_benchmark_case.py)
with `--transient-steps 400` and all other defaults. The input here was an
existing generated Model1 file with SHA-256
`f35ad9d24afddfffb8ffbce637ae3d26ad098e6af6f7e3fd785a74671245291e`. It has ten
gravity steps and 400 Newmark steps at 0.02 s, the model's 0.05 displacement
test, RCM numbering and SparseSYM. It has 155,130 equations. The gravity stage
uses KrylovNewton and the transient stage starts with NewtonLineSearch.

The machine was a Ryzen 7 9800X3D. Each process used CPUs 0–7 with one hardware
thread per physical core. Set both `STRUT_THREADS` and `STRUT_CPU_WORKERS` to 8.
Run the host CLI with `--backend cpu`, the case JSON and a fresh output
directory. Wall time spans process creation through exit, including input
loading, model construction and recorder writes. Hash verification is outside
the timer. Stock is the unmodified binary. The experimental full-case binary has
the two exact changes selectable independently. Neither full-case binary uses
compression.

The [full runs](#all-410-steps-with-recording-enabled) appear in launch order.
We compared the recorder files directly and hashed their names and contents
in sorted order. To estimate outside load, we sampled total busy CPU time
every two seconds and subtracted the solver process’s CPU time. Sampling
started partway through run A, missed the final eight seconds of run D and
resumed for runs E through G. Wall times are unadjusted.

We captured a separate trace with `STRUT_LINEAR_TRACE` and `--compute-only`.
Replay times sum numeric factorization and solve times, excluding trace
capture. Each stage starts with a fresh solver, so any preconditioner
reuse also restarts. We rotated the exact kernels across four rounds
and reversed run order for the paired compression and reuse trials.

Factor numbers start at one and continue across the stage boundary.

| Replay | Factors from the 410-step run |
| --- | --- |
| Single earthquake system | 145 |
| Consecutive factorizations | 1–40 |
| Mixed gravity and earthquake sample | 1, 10, 11, 40, 145, 146, 354, 355, 654, 655 |
| Earthquake-only sample | 11, 39, 40, 144–148, 352–357, 652–655 |

Gravity factors 1 and 10 each have two right-hand sides, giving 12 solves
for the 10 matrices in the mixed sample.
