# Sparse factorization beyond supernodal nested dissection

**Keep the existing CPU solver for MegaTall.** Just 136 of 17,362
destination panels receive 90% of the estimated factorization work.
We tested two ways to make those panels cheaper.

- **Move less data.** Aligning external rows and cutting work in multiples
  of 16 rows saved a median 3.3% of factor time and 1.5% of wall time in
  four pairs of **40-step** runs. Fusing consecutive products into one
  register tile saved less than 1% on replay. The [410-step trials](megatall-spand.md#all-410-steps-with-recording-enabled)
  found no repeatable wall-time advantage under varying load.
- **Compress updates.** At the same local error budget, the typical 192×192
  block needed rank 154 but its change needed only 15–17 at four sampled
  step boundaries. The directions that changed varied enough to make
  reusing the previous basis unreliable. A [separate test of separator
  compression](megatall-spand.md#what-changed-the-outcome) found that
  even reusing the spaND preconditioner saved less time in setup than it
  added to the solves.

These are CPU experiments on [Strut `286e9924`](https://github.com/NathanaelRea/Strut/commit/286e9924c40e33d2006ec4007f305987a64a4341).
No solver defaults changed. The [measurement protocol](#reproducing-the-measurements)
explains how we selected matrices and compared paired runs. The
[sTiles and spaND comparison](#stiles-and-spand-on-megatall) separates
the papers’ reported results from our measurements.

## Where the arrays go

[Nested dissection](../why-strut-is-fast.md#how-strut-factors-the-tangent)
chooses *which equations go first*. Supernodes group columns that share
a pattern. We can still decide where contributions accumulate, which
values stay in cache and whether to approximate any part of a front.

Strut’s [CPU factorization](../../src/mojo/solver/sparse_ldlt.mojo#L2663-L2814)
is left-looking. When a target panel is ready, a worker owns a range of
its rows and pulls contributions from completed source panels. On a dense
piece it performs `C ← C − A D Bᵀ`. [The kernel](../../src/mojo/solver/sparse_ldlt.mojo#L1872-L2034)
packs A and the scaled B into scratch. It keeps the output tile in registers
over the source columns and writes it back to the factor. A later source
can read and write the same target again.

On this Ryzen 7 9800X3D, `lscpu -C` reports 64-byte lines, 48 KiB L1 data
and 1 MiB L2 per core, and 96 MiB shared L3. A line holds eight doubles.
At rank 192 the [wide kernel](../../src/mojo/solver/sparse_ldlt.mojo#L1644-L1665)
streams a 16×192 A strip (24 KiB) and a 192×12 B strip (18 KiB) for a
16×12 output tile (24 AVX-512 accumulator vectors). Just those two
operands occupy 42 KiB before padding. Keeping more copies live can
cost more than repeating a short packing loop.

### Count work at its destination

For [each incoming update](../../src/mojo/solver/sparse_ldlt.mojo#L4971-L5026),
let `k` be the source width, `c = split − first` the target columns it
touches, and `h` the remaining source rows starting at `first`. Its
lower-triangle work is `k c (2h − c + 1)`. Sort the destination totals
(`_panel_work`, including panel factor and solve work) in decreasing order.

| Auto ordering, eight workers | Panels | Panels reaching 50% / 90% of work | Packed L and D | Logical left operand copies per factor |
| --- | ---: | ---: | ---: | ---: |
| MegaTall, 155,130 equations | 17,362 | 41 / 136 | 320.3 MiB | 1,047.3 MiB |
| 10×10×30 frame lattice, six DOFs per node | 1,933 | 8 / 21 | 37.7 MiB | 112.9 MiB |
| 30³ scalar grid | 17,223 | 5 / 19 | 24.8 MiB | 58.3 MiB |

The last column sums `8 k h` bytes over packed incoming updates only
(`k ≥ 6`, `c ≥ 6`, `h ≥ 48`). Each owned source row is copied once per
such update. It excludes padding, the right operand and within-panel work.
It counts logical copies. Cache hits and DRAM traffic require separate
measurements. The [two synthetic patterns](../../src/mojo/sparse_ldlt_bench.mojo#L707-L724)
are structural controls. Only MegaTall was timed.

For MegaTall the padded panel estimate is 31.92 billion operations,
versus 31.54 billion from the unpadded column counts. Packed incoming
updates contribute 26.91 billion. A traversal of the eight-worker cuts
and [tile dispatch](../../src/mojo/solver/sparse_ldlt.mojo#L1974-L2033)
assigns 22.28 billion to full tiles with contiguous destination rows.
Only 0.33 billion use explicit gathers, including masked edges. Counting
all lanes in the issued tile shapes gives 29.54 billion instead of 26.91.
This is a model of loop bounds. A separate `perf record -e cycles:u`
sample of the complete 40-factor replay attributed 51.6% of user cycles
to `apply_updates`, which includes inlined packing and computation.

## Full-precision CPU experiments

The [replay](../../benchmark/gpu/replay_ldlt.mojo) reads real matrices,
right-hand sides and reference solutions. A short pass comprises 40
factors and 50 solves. Temporary CPU variants used one executable per
experiment, the same explicit Auto permutation for controls, and eight
workers restricted to logical CPUs 0–7, one per physical core. We rotated
run order. Each percentage is the median of the within-round change in
numeric factor time, excluding setup. A negative value means faster.
Compare each variant only to its control in the same series. Control
medians varied from 53 to 61 ms per factor on this shared desktop.
All 128 replays finished with no rejected factors or inaccurate solves
at the driver’s 10⁻⁵ solution threshold.

### Keep output tiles in registers across sources

[Sympiler](https://arxiv.org/abs/1705.06575) uses symbolic analysis to
specialize the numerical loop. Here is a case where the pattern can
tell us which operations to combine. Strut already [lists incoming
sources in descending order](../../src/mojo/solver/sparse_ldlt.mojo#L5009-L5025).
Scan each list once. If the next two updates both qualify for packing,
touch the same columns and have identical ordered row lists from
`first` through the last external row, pair them and advance by two.
Otherwise advance by one. No reordering is needed.

There are **628 disjoint pairs** on MegaTall. They account for 11.16
billion operations, **35.0%** of total estimated work. The same scan
covers 42.0% on the frame and 27.1% on the grid. For each pair, pack
the two left strips consecutively and do the same for the two scaled
right strips. The [existing inner loop](../../src/mojo/solver/sparse_ldlt.mojo#L1644-L1665)
can walk through both in order, using one output load and one store.
This removes a logical 291.4 MiB of intermediate output loads and stores
per MegaTall factor. All multiplications, the two input packs and the
original dependencies remain.

The combined inner dimension can reach 384. A strip pair for one
16×12 microtile can therefore occupy 84 KiB. Our trial limited the left
pack to 64 rows. At maximum width the left and right packs then occupy
192 and 576 KiB before padding. Both fit in this CPU’s private L2.

The fused version matched the 18 selected earthquake solutions in a
bounds-checked build and all 50 short-case solutions in the timed build.
It reduced paired median factor time by **0.58%**, winning four of six
rounds, and reduced whole-process instructions by 0.36%. This is too
small a timing difference to recommend the added kernel. One reason to
expect a small return is that most paired arithmetic already has long
inner loops. Pairs with a combined width of 192 or less represent just
0.54% of total factor work.

### How much tiling is too much?

Consider just the external row jobs on the 135 of the 136 hot panels
that have explicit [row-block cuts](../../src/mojo/solver/sparse_ldlt.mojo#L5384-L5467).
Their packed updates do 20.21 billion useful operations. The 301 jobs
have median height 429. Each output entry receives 4.24 packed updates
on average, counting untouched entries too. Splitting jobs into smaller
output tiles could reduce the distance between writes to the same line.
It also risks repeating the input packs.

| Maximum output tile inside a job | Left pack | Scaled right pack | Source and tile intersections |
| --- | ---: | ---: | ---: |
| Original job, full panel width | 563 MiB | 473 MiB | 10,728 |
| 64 × 48 | 1,901 MiB | 1,754 MiB | 96,130 |
| 64 × full width | 563 MiB | 1,754 MiB | 35,597 |
| 128 × full width | 563 MiB | 1,071 MiB | 24,329 |

This calculation assumes independent packing for each nonempty
intersection. If a source of width `k` touches `r` rows and `c` columns of
a tile, charge `8kr` and `8kc` bytes. It omits padding and the diagonal.
Cutting both dimensions this way raises total packing volume by 3.5×.
For a more general version of the paired loop, keep one worker per
output strip, pack each scaled right operand once for a small group of
successive sources, then sweep full-width strips. Precompute only the
row ranges and contiguous runs needed by those groups. Compare the
costs of partial tiles, extra scratch, instructions and worker stalls
with the existing loop before extending it to irregular intersections.

### Group columns by who updates them

[Karsavuran, Ng and Peyton (2025)](https://arxiv.org/pdf/2501.08395)
compare partition refinement and a traveling salesman formulation.
Grouping columns with similar incoming neighbors creates longer dense
runs for [blocked right-looking Cholesky](https://arxiv.org/pdf/2409.13090),
which pushes updates from a finished source directly into later blocks.

We tested a simpler heuristic with Strut’s existing left-looking kernels.
Join consecutive columns when the first is the only child of the second
and its exact count is one greater. Within groups at least 24 wide, sort
columns lexicographically by membership in earlier panels’ external row
lists, absent first. Give wider sources priority, then higher source
indices. Preserve ties. Reanalyze the permutation, including fill and
panel boundaries. The capped variant splits the groups at the original
panel boundaries before sorting.

The uncapped version cut contiguous runs within source/target intersections
from 135,247 to 129,923. The number of panel pairs grew from 92,301 to
94,742 and the left pack grew 0.26%. Factors took **1.88% longer** in
paired median, with zero wins in six rounds. The capped version took
0.90% longer with one win. Worst relative solution difference was below
3.42 × 10⁻¹⁰. This tests the ordering heuristic on Strut. It leaves
the paper’s right-looking algorithm open.

### Pack a completed source once

[BLASFEO](https://arxiv.org/abs/1902.08115) uses a packed representation
as the native layout for small dense matrices. Our trial kept the
column-major factor for the solves and added a read-only copy of selected
external rectangles in 16-row strips. The worker finishing a panel packed
it before releasing the parent. Consumers read aligned strips directly
and packed any unaligned prefix locally. Row ownership stayed fixed across
all sources. A [previous alignment attempt](../performance-log.md#factorization-fronts-stage-reuse-residual-band-lu-and-fiber-trial-state-on-8fbe216d)
had lost that invariant.

| Source selection | Extra storage | Factor time vs control | Wins |
| --- | ---: | ---: | ---: |
| Width ≥96, at least 3 passes | 155.4 MiB | +6.36% | 0/4 |
| Width <96, at least 3 passes | 81.6 MiB | +3.30% | 0/4 |
| Any width, at least 2 passes | 274.1 MiB | +11.75% | 0/4 |

Passes are the sum of packed heights divided by the source’s external
height. The numerical solutions matched the capture exactly. This design
adds a write before the parent can start, a larger working set and edge
handling. The timings do not isolate those costs. Drop the duplicate
copy. A native tiled layout that replaces the original rectangle would
also have to serve the two triangular solves efficiently.

### Give workers whole cache lines

A [row-block task](../../src/mojo/solver/sparse_ldlt.mojo#L3155-L3235)
owns its entries throughout an update. Two disjoint ranges can still
share a line. With the original packed triangle, 67,146 of 76,744
interior cut/column pairs placed the entries on opposite sides of the
cut in the same cache line. The count measures potential sharing. It
cannot tell whether two cores wrote the line simultaneously.

For panels at least 24 columns wide, pad by zero to seven doubles per
column so its first external row is line aligned. That added 160,058
doubles (1.22 MiB). Round each movable [work-balanced cut](../../src/mojo/solver/sparse_ldlt.mojo#L5384-L5467)
relative to the first external row, keeping the diagonal boundary,
endpoints and strict ordering. Both eight- and sixteen-row cuts with
padding reduced the count to zero.

The padding depends on the address of the actual allocation. Reserve
space first and apply it before constructing the scatter offsets. With
all offsets measured in doubles, the arithmetic is

```text
extra = 0
for column j in panel order:
    if panel_width >= 24:
        external = base_address / 8 + old_start[j] + extra + panel_end - j
        extra += (-external) mod 8
    new_start[j] = old_start[j] + extra
new_start[n] = old_start[n] + extra

for movable cut x in increasing order within each panel:
    candidate = panel_width + 16 * floor((x - panel_width + 8) / 16)
    if previous_cut < candidate < next_cut:
        x = candidate
```

| Experiment | Variant | Factor time | Factor plus solve time | Factor wins |
| --- | --- | ---: | ---: | ---: |
| Initial, short | Pad and round to 8 | −3.67% | −3.20% | 4/4 |
| Repeat, short | Round to 8 alone | −0.47% | −0.24% | 4/6 |
| Repeat, short | Pad and round to 8 | −0.92% | −0.68% | 4/6 |
| Planned, short | Pad and optimize cuts | −1.99% | −1.37% | 4/6 |
| Selected earthquake factors | Pad and optimize cuts | −2.13% | −1.34% | 4/6 |
| Selected earthquake factors | Pad and round to 16 | −6.36% | −5.00% | 5/6 |
| Confirmation, short | Pad and round to 16 | −2.89% | −2.13% | 4/6 |

The dynamic program tried the rounded eight-row cut and its neighbors
eight rows away, limiting movement to 12 rows and a quarter of the
smaller adjacent block when feasible. It minimized padded multiply-add
work over consecutive cuts, including external trailing updates. The
simple 16-row rule achieved essentially the same modeled work, 32.14
versus 32.15 billion in the affected loops, including inactive lanes.
On the confirmation replay, median whole-process user instructions
fell from 232.57 to 228.48 billion with the simple rule. The solutions
matched the capture exactly. A different allocation can also change cache
set conflicts. The timings alone cannot attribute savings to false sharing.

**Full-model check.** We built a temporary copy of the solver with
both layouts in one executable. We ran the short case with recorders
enabled in four pairs, reversing the order each time. Padding and
16-row cuts took **3.26% less time in factorization, 1.56% less in
analysis and 1.47% less in wall time** by paired median. The variant
won three of four pairs on each metric. The wall-time changes ranged
from −3.05% to +0.98%. All eight runs performed 40 factorizations and
50 solves and wrote the same 371 recorder files byte for byte
(14,840 finite values per run). This is a candidate for a larger
trial on other machines. The four pairs leave considerable uncertainty.

## sTiles and spaND on MegaTall

### sTiles on the same matrices

The [structure-adaptive Cholesky preprint, Table 3 and §6.3](https://arxiv.org/pdf/2609.29765#page=19)
reports a 1.3× advantage over PARDISO in aggregate factorization time
on the 47 sparse matrices on AMD EPYC. The authors estimate 1.5–1.6×
at comparable fill on three particularly expensive problems. The
much larger suite-wide ratios include very different matrix shapes.
The seven matrices routed to active-column tiles were all from
latent Gaussian models.

We tried the authors’ [sTiles 2026.12.14 Linux x86-64 build](https://github.com/esmail-abdulfattah/sTiles/releases/tag/Version_2026.12.14)
on a fresh 40-factor, 50-solve MegaTall trace. A diagnostic run selected
TMETIS, 40,645,779 factor nonzeros and **sparse supernodal mode**. It
reported 14.1% active-column occupancy and 10.43× fill. Automatic tile
size was 120. We also tried size 80 with automatic mode selection.

| Configuration | Runs | Median numeric factorization | Median solves | Library Cholesky timer alone |
| --- | ---: | ---: | ---: | ---: |
| Strut CPU LDLᵀ | 4 | 4.24 s | 1.20 s | — |
| sTiles auto | 2 | 15.91 s | 2.33 s | 14.89 s |
| sTiles size 80 | 2 | 16.92 s | 3.06 s | 15.85 s |

All eight runs used the same eight physical cores and each solver’s
own ordering. We used
`OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`
with eight solver workers. We timed the [host replay](../../benchmark/gpu/replay_ldlt.mojo)
and sTiles value assignment plus Cholesky. We put the lower triangle in
the binding’s canonical row order outside the timer, reusing the same
index map. We excluded symbolic analysis, input conversion and error
checks on both sides. Each sTiles solution agreed with the captured
solution to within 4.83 × 10⁻¹⁰ in relative infinity norm.

Background work varied substantially. Compare within this series only.
Even the fastest sTiles numerical pass took over three times as long
as the slowest Strut pass. This tests the whole implementation on one
model and machine. It does not isolate individual scheduling ideas.

### Second-order spaND and the cost of iteration

[Orthogonal spaND](https://arxiv.org/pdf/1901.02971) scales separator
blocks and rotates weakly coupled directions out of the interface.
Its positive definiteness guarantee assumes positive definite input.
The [second-order variant, equations 2.5–2.6](https://arxiv.org/pdf/2007.00789#page=5)
keeps the small coupling `E` in the factors and drops only `EᵀE` from
the Schur update. The quadratic error describes that local approximation.

The [second-order spaND paper, §4 and Appendix B](https://arxiv.org/pdf/2007.00789#page=23)
compares two orders of a preconditioner. It roughly halves the iterations
at a fixed compression tolerance. For the 24 tabulated problems, using
the best tested tolerance per scheme, the median reduction in factor
plus solve time was 21.2% for the full variant and 22.0% for the
superfine variant versus first-order spaND. On `afshell8`, the full
variant took 8 iterations instead of 16. Factorization stayed at 3.9 s.
The [paper’s tests](https://arxiv.org/pdf/2007.00789#page=15) used a
single thread and a relative residual threshold of 10⁻¹⁰.

The [later prototype](megatall-spand.md) tests these ideas on Strut.
We estimated the break-even point using the four control runs in the
[40-step layout comparison](#give-workers-whole-cache-lines).
Median wall time was 9.61 s, of which numeric factors took 2.40 s and
solves 0.69 s. Speeding up just factorization by 1.25×, 1.5× or 2× would
save 5.0%, 8.3% or 12.5% of wall time with everything else fixed.

For a preconditioner rebuilt on each matrix, let `P` be setup time in
ms per matrix, `k` average iterations per right-hand side and `I` ms
per iteration including the matrix product, preconditioner and vector
operations. At unchanged nonlinear convergence and symbolic cost we need
`40 P + 50 k I < 3,092 ms`. Even if setup costs just 30 ms, about half
of current factor time, eight iterations require under 4.73 ms each.
At 20 iterations, the median of the full variant’s tabulated runs,
the limit falls to 1.89 ms. These are thresholds for a prototype.
Neither iteration count is a prediction for MegaTall.

## Can we compress the change between steps?

The [earlier reuse study](megatall-factor-reuse.md) found that almost
every expensive column depends on a changed input. This rules out
skipping many clean subtrees on MegaTall. It says little about the
*numerical rank* of the changes that reach the expensive columns.

### Measure the blocks before elimination

Use 192-column panels and take successive nonoverlapping groups of 192
external rows in stored order, dropping short tails. This gives 372
off-diagonal blocks from 84 panels. For each panel J and row group R,
reconstruct the block after incoming updates and before eliminating J
from the exact FP64 factor, up to rounding.

```text
S(R,J) = L(R,J) D(J) L(J,J)ᵀ
B      = W(R) S_now(R,J) W(J)
Δ      = W(R) [S_now(R,J) − S_previous(R,J)] W(J)
```

Use the unit diagonal of L and put the [stored diagonal](../../src/mojo/solver/sparse_ldlt.mojo#L10-L17)
in D. W is diagonal with entries `1/√Kᵢᵢ` from the **current** permuted
input, positive on these samples. Using the same W on both terms avoids
measuring a change of scale. The rank at threshold τ counts singular
values strictly above τ. A rank-r representation of a 192×192 block
uses 384r doubles, so rank 96 already costs as much as dense storage.

| First factor at earthquake step | Rank of B | Rank of Δ against its own size | Rank of Δ against B | 90th percentile against B |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 154 | 41 | 15 | 36 |
| 135 | 154 | 79 | 15 | 30 |
| 250 | 154 | 103 | 17 | 32 |
| 400 | 154 | 135 | 16 | 30 |

The first three rank columns are medians across 372 blocks at relative
cutoff 10⁻⁸. The middle column uses `τ = 10⁻⁸ ‖Δ‖₂`. The other columns use
`τ = 10⁻⁸ ‖B‖₂`. At step 400 the median ratio of change norm to block norm
was just 3.38 × 10⁻⁶. Keeping eight digits *of that change* is a much
stricter demand. Tightening the block-relative cutoff to 10⁻¹² raises
the median change rank at step 400 to 111. The numerical opportunity
depends on the error budget. Geometry-based clusters could give different
results from these consecutive row groups.

### Put the error back into the solve

Take seven captured Newton systems, the first at each step above and
the second at 135, 250 and 400. Compare with the immediately preceding
factorization, including within a step. For each Δ, compute its full SVD
offline and retain the components above `ε ‖B‖₂`. In a fresh factorization,
add the **negative of the discarded part**, undoing W on each side,
to each affected lower block after its incoming updates. Factor and
solve normally. Errors from earlier panels propagate. The injected
perturbations are precomputed independently from exact factors, so this
does not simulate adaptive rank decisions or accumulated drift over time.

| ε | Median change ranks across seven systems | Worst initial solution error | Corrections taken | Worst final error | Worst final residual |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10⁻⁶ | 1–10 | 1.14 × 10⁻³ | 7/7 | 3.46 × 10⁻⁶ | 2.25 × 10⁻⁵ |
| 10⁻⁸ | 12–17 | 1.60 × 10⁻⁵ | 7/7 | 5.08 × 10⁻¹¹ | 9.51 × 10⁻¹¹ |
| 10⁻¹⁰ | 25.5–56.5 | 1.77 × 10⁻⁸ | 4/7 | 2.17 × 10⁻¹⁰ | 6.44 × 10⁻¹¹ |
| 10⁻¹² | 53–111 | 1.49 × 10⁻¹⁰ | 1/7 | 1.49 × 10⁻¹⁰ | 5.85 × 10⁻¹¹ |

The [replay](../../benchmark/gpu/replay_ldlt.mojo#L168-L195) measures
infinity-norm error relative to the captured FP64 solution and
`‖b − Kx‖∞ / ‖b‖∞` against the original input. It takes [at most one
correction](../../benchmark/gpu/replay_ldlt.mojo#L296-L324) with the
perturbed factor when that residual exceeds 10⁻¹⁰. A zero-perturbation
control reproduced all seven initial solutions. Its residual triggered
one correction. The 10⁻⁸ trial missed the replay’s 10⁻⁵ solution limit
at step 135 before correction. All sampled pivots remained positive.

**This is an accuracy experiment.** It paid for the exact factors, the
SVD and the perturbed factorization. It demonstrates neither a faster
solver nor nonlinear step parity.

### Can finding the change be cheap enough?

One option is to sketch Δ at a large target while keeping its diagonal
block dense. For a thin test matrix Ω, form `B Ω` by applying each incoming
product as `A [D (B_sourceᵀ Ω)]`, with the corresponding scales, row
maps and input term. Subtract the previous block’s action under the
same scaling. Use a second pass or a second sketch for the other factor.
[Randomized range finding and independent error probes](https://arxiv.org/pdf/0909.4061)
and [sampling child contributions in HSS multifrontal solvers](https://arxiv.org/pdf/1502.07405)
are precedents. The proposal here is to sample *differences in time*.

The 372 blocks cover 14.32 billion incoming operations, 44.9% of the
panel estimate. Count `2 k c` for each mapped row hitting one of these
rectangles. Storing the previous rectangles alone costs 104.6 MiB. One
more solve costs about 13 ms against 53–61 ms per factor in short
replays. At 55 ms per factor, if the target blocks also took 44.9% of
the *time*, a 13 ms correction would consume 53% of that budget before
sampling or computing a residual. Measure that time share first.

Even the arithmetic looks difficult. Consider two independent passes per
block, one to find a basis and one to project onto it. For an incoming
product hitting `r` rows and `c` columns, each pass with `p` test vectors
costs `2kp(r+c)` operations. Add `6 × 192² × p` per block for two products
with the stored previous block and reconstruction. This omits the input
term, scaling, orthogonalization and error checks. Summed over all 372
blocks, the model gives **12.57 billion operations at width 24 and 16.76
billion at width 32**, compared with 14.32 billion to update directly.
Sharing sketches across several blocks or keeping the product compressed
through later eliminations changes that calculation.

### Can we reuse the previous basis and skip a pass?

We tested the previous change’s leading left singular vectors as a
ready-made basis. For each transition, express those vectors in the
new row scale by multiplying by `W_new(R) W_old(R)⁻¹`, then orthonormalize
to get Q. Given this subspace, the best projection is `Q Qᵀ Δ_new`.
Count passes when its spectral error is at most `10⁻⁸ ‖B_new‖₂`.
Compare with an optimal basis from the new change’s SVD.

| Basis width | Blocks passing with a fresh optimal basis | Blocks passing with the previous basis |
| ---: | ---: | ---: |
| 16 | 164–241 | 41–107 |
| 24 | 256–321 | 49–144 |
| 32 | 337–363 | 60–156 |
| 48 | 371–372 | 72–186 |

Ranges cover nine comparisons, each over 372 blocks. Three go from
the first to the second iteration of a step. Six compare the same
iteration on consecutive steps. For example, transferring the first
iteration’s width-32 basis from step 250 to 251 worked for **61** blocks.
A fresh optimal basis worked for **337**.

Even granting free advance knowledge of which blocks pass, the best
single-width result across these trials saves **6.2% of total factor
arithmetic**. Charge one projection pass and `4 × 192² × p` for the old
block and reconstruction. Choose the cheaper of that and a dense update
for passing blocks. Use dense updates everywhere else. This still ignores
how to learn the basis, test it or correct the solution. Low rank alone
gives little reason to build this particular preconditioner.

The [follow-up experiment](megatall-spand.md) measured separator
compression with Strut's existing panels and with merged interfaces.
Geometric grouping using node coordinates is still open. Compare the
number of remaining variables, fill and factor work after one level of
[second-order spaND](https://arxiv.org/abs/2007.00789) against the exact parent cost.
Try this on positive definite systems and keep an FP64 fallback for
high rank, failed checks or bad pivots.

A plain stale-factor iteration [already lost at eight threads](../performance-log.md#2026-12-08--speed-up-prototypes-on-34dd11dd).
An exact [multiple-rank Cholesky modification](https://people.clas.ufl.edu/hager/files/multirank.pdf)
would instead require suitable updates to the input and positive
definiteness. These measured local ranks do not establish either.

## Other algorithms we have not benchmarked

### Direct methods

**Pack active columns.** In [Abdul Fattah et al. (2026), §§4.1–4.3](https://arxiv.org/pdf/2609.29765#page=7),
symbolic Cholesky identifies the columns each off-diagonal tile will
use after fill. Pack those columns consecutively at full height, including
zeros inside them. A contiguous run needs one base offset. Otherwise
precompute one destination index per output column. For small updates
the authors fuse multiplication and scatter. The paper targets banded or
bordered patterns on this path and assumes symmetric positive definite
(SPD) matrices. Recheck the maps if pivoting moves rows or columns.

For example, with aligned storage and 64-byte cache lines, a 64×64
tile of eight-byte values spans 512 lines. Keeping eight full columns
reduces that to 64 lines before metadata. Eight scattered entries in
every column give the same nonzero count and save zero lines in this
format. Measure active columns after fill as well as nonzeros.

**Reorder quickly when the graph changes.** [Zarebavami et al. (2026)](https://arxiv.org/abs/2602.00898)
order local patches of a triangle mesh, then order the separators on a
smaller quotient graph. This trades some separator quality for cheaper
setup. It is most interesting for changing contact or remeshing, where
the cost of ordering keeps recurring. MegaTall reuses a fixed pattern.

**Stream a chain with a border.** [Serinv (2025)](https://arxiv.org/pdf/2503.17528)
factors SPD block tridiagonal matrices with an arrowhead. After setting
aside a common border, each block couples only to its neighbors.
Its [streaming Cholesky loop](https://github.com/vincent-maillou/serinv/blob/8c531db5d8e20a087ed526aa369b98c6d282a0b6/src/serinv/algs/pobtaf.py#L300-L473)
keeps the border corner resident and alternates two slots each for the
diagonal, subdiagonal and border blocks. Events coordinate upload,
computation and return of completed factors. For a building, first check
every coupling that skips a floor. Charge the cost of widening the
border or grouping floors to cover all of them.

**Test pivots after a block solve.** For symmetric indefinite systems,
[SSIDS, Algorithm 1](https://epubs.stfc.ac.uk/manifestation/40018271/RAL-TR-2018-012.pdf#page=8)
chooses 1×1 and 2×2 pivots inside a diagonal block, applies them to other
blocks and accepts a prefix ending at a whole pivot. The
[multiplier scan](https://github.com/ralna/spral/blob/3d96a48ad337e765d455355cac4f50fa5a5078f3/src/ssids/cpu/kernels/ldlt_app.cxx#L303-L321)
checks contiguous entries down each column. Budget for backups,
[restoration](https://github.com/ralna/spral/blob/3d96a48ad337e765d455355cac4f50fa5a5078f3/src/ssids/cpu/kernels/ldlt_app.cxx#L534-L547)
and delayed variables. This changes [Strut’s scalar pivot test](../../src/mojo/solver/sparse_ldlt.mojo#L2429-L2440).
For example, a 2×2 block with zero diagonal and unit off-diagonals is
invertible yet fails on either scalar pivot.

### Compress large fronts

**Block low rank (BLR).** For an `m × n` tile, two thin factors of rank
`r` occupy `r(m+n)` scalars. [STRUMPACK’s tile test](https://github.com/pghysels/STRUMPACK/blob/e6f6835e623170a5fab713c26b3305eb74b95938/src/BLR/BLRMatrix.cpp#L727-L733)
keeps them only below `mn`. A 128×128 tile at rank 64 already breaks
even before metadata. Its [columnwise LU](https://github.com/pghysels/STRUMPACK/blob/e6f6835e623170a5fab713c26b3305eb74b95938/src/BLR/BLRMatrix.cpp#L1450-L1508)
assembles one block column at a time and pivots within a diagonal tile.
The [child update](https://github.com/pghysels/STRUMPACK/blob/e6f6835e623170a5fab713c26b3305eb74b95938/src/sparse/fronts/FrontBLR.cpp#L208-L245)
decompresses a column range, scatters into the parent and releases tiles.
Count those reads and writes alongside the smaller stored factors.

**Hierarchical compression.** When off-diagonal interactions share
nested bases, [STRUMPACK’s hierarchically semiseparable algorithm, §§4.2–4.4](https://arxiv.org/pdf/1502.07405#page=8)
combines thin random samples from children, avoiding a full dense parent
above the switch to compressed fronts. For oscillatory wave problems
with high ordinary ranks, [butterfly compression, §3.1](https://arxiv.org/pdf/2007.00202#page=5)
instead needs low ranks between row clusters at level `l` and column
clusters at level `L−l` in trees of depth `L`. Check that property before
extrapolating from Helmholtz or Maxwell results.

In an [H² solver, Boukaram et al., pp. 12–13](https://arxiv.org/pdf/2509.11152#page=12)
batch small operations by graph color, use prefix sums of block sizes
to assign offsets in one buffer and split conflicting writes into
successive batches. Their
[measurements](https://arxiv.org/pdf/2509.11152#page=20) cover dense
hierarchical matrices on CPUs.

### Reduce what reaches the parent

- [HIF-DE, §4.5](https://arxiv.org/pdf/1307.2895#page=20) approximates
  interactions of a 3D cell face using representative variables near its
  edges. Compressing those edges again can introduce couplings across
  cell boundaries. Inspect added fill as well as remaining variables.
- For SPD elasticity, [sparse geometric factorization, §7.2](https://arxiv.org/pdf/1907.03406#page=19)
  preserves the matrix action on rigid body modes using at least piecewise
  linear functions per displacement component. Test that basis explicitly
  before extending it to frame and shell rotations.
- [ParAC, §II](https://arxiv.org/pdf/2505.02977#page=3) samples a spanning
  tree among the neighbors of an eliminated graph vertex in place of a
  dense clique. The sampler requires Laplacian structure or a valid
  reduction to it. Positive definiteness alone gives no such guarantee.

## What a residual misses

[Strut counts negative pivots of `K − σM`](../../src/mojo/solver/sparse_eigen.mojo#L579-L597)
to [check for missing modes](../../src/mojo/solver/sparse_eigen.mojo#L636-L658).
Consider `diag(1, δ)` and `diag(1, −δ)` with `δ > 0`. Both solve
`b = (1, 0)` exactly with the same vector, yet their negative counts
differ. Keep an uncompressed factorization for inertia. Treat approximate
factors as opt-in preconditioners and compare the original system’s
residual, [committed steps and iteration counts](../analysis-trace.md)
and [recorder histories](../harness.md#path-sensitive-response-parity).

## Reproducing the measurements

1. Start from the [MegaTall Model 1 case builder](../../scripts/build_megatall_benchmark_case.py#L203-L245).
   We used existing generated cases equivalent to its defaults and
   `--transient-steps 400`, each with ten gravity steps. Capture
   [fresh linear traces](https://github.com/NathanaelRea/Strut/blob/286e9924c40e33d2006ec4007f305987a64a4341/benchmark/README.md?plain=1#L913-L935) on the
   CPU with `STRUT_THREADS=8`, `STRUT_LINEAR_TRACE` set to a new file
   and `--compute-only`. Check them with the [trace reader](../../benchmark/gpu/linear_trace.py).
   The short case has 155,130 unknowns, 3,898,182 lower-triangle input
   entries, 41,673,855 structural factor entries and 92,301 panel updates.
2. The longer run had 655 factors and 665 solves. Number the factors from 1
   across both stages. The selected earthquake replay used factors
   `11, 39, 40, 144–148, 352–357, 652–655` with one solve each.
   The error experiment used `40, 145, 146, 354, 355, 654, 655` and
   the preceding factor of each. We inferred transient step ends when
   the captured correction’s Euclidean norm fell below 0.05. The counts
   agreed with [the earlier step log](megatall-data/step-times.csv) for
   all 400 steps. This is a check specific to this case.
3. For timing, use the host version of [the replay driver](../../benchmark/gpu/replay_ldlt.mojo),
   eight CPU workers, no equilibration or refinement, and Mojo
   `--fp-mode contract=off`. The trials used temporary modifications of
   the driver and factorizer. These variants are unavailable as solver
   options. Compare each variant with its control in the same executable
   and rotate their order between rounds.
4. Pair by experiment and round. Compute `100 × (trial / control − 1)`
   before taking the median. Sum factor and solve seconds before dividing
   for the combined metric. Where used, `perf stat` counted user
   instructions and cycles for the entire replay process, including
   I/O, setup and error checks.
5. For any implementation intended for use in Strut, compare the actual
   factor entries, accounting for any new padding, and solutions across
   thread counts and schedules using the [bitwise test](../../tests/mojo/test_sparse_ldlt.mojo#L282-L318).
   The replay checks only the supplied right-hand sides. Include
   indefinite systems, multiple models and another CPU before choosing
   defaults.
