# Strut speed-up research: about 2x exact, not 10x

Can Strut run 10x faster and still match OpenSees 3.8.0 step for step? Not on one run. Profiling the main workloads and prototyping 25 ideas put the exact ceiling on the 162,624-DOF mega-tall at about **1.8x at 1 thread and 2–2.5x at 8 threads**. Models that one change targets gain more: the coupled-hinge script 4.3x, the soil column 2.5x, `dyn_shell` 2.0x and the SDOF query loops 1.7x. Beyond that, the only large levers change the answer (an opt-in lagged tangent, 2.0x) or the unit of work (four concurrent 2-thread runs, 1.81x more analyses per hour).

## Where the time goes

Profiled on `main` 6eee10ed, Ryzen 7 9800X3D (8 cores, 16 threads, AVX-512):

| Workload | 1 / 8 threads | What bounds it |
| --- | ---: | --- |
| Mega-tall, 40 steps | 40.9 / 19.6 s | Factorization 34%, layered shells 19%, frame fibers 13% at 1 thread. At 8 threads only the main thread works for 43% of the run. |
| RC fiber frames 5x5x8 | 0.82 / 0.29 s | Fiber trial and commit, 75%, bound by memory traffic per fiber |
| Soil column (PressureIndependMultiYield) | 3.27 / 1.39 s | The PIMY material, 57% |
| Ex8 pushover | 2.89 / 1.68 s | 10,341 band factorizations (29%); fibers about 54% |
| `dyn_shell` | 2.32 s | Refactoring an unchanged band matrix, 52% |
| SDOF query loops | 6.0 s (OpenSees 3.1 s) | Two solver-thread round trips per query; 2.6 s of Tcl arithmetic that OpenSees also pays |
| 913 sub-second scripts | 16.8 s total | 5.4 ms of Mojo runtime start-up and teardown per process |

No single phase dominates the mega-tall. Free factorization would make it only 1.5x faster at 1 thread, and the main-thread-only time caps 8 threads at 2.4x. The largest exact savings come from work Strut repeats:
- 30 of the mega-tall's 81 tangent sweeps reproduce the previous sweep's 50,350 element matrices bit for bit.
- 99.3% of `mrf_dynamic_concentrated`'s factorizations, and 51% of the soil column's, refactor an unchanged matrix.

## Method

Each idea was prototyped on its own branch from `main` 34dd11dd and given a parity class:

- **A:** byte-identical to `main` on every output file of all 950 output-writing cases (the validation suite plus the workloads above), at 1 and 8 threads;
- **B:** round-off differences only;
- **C:** changes the iterates, so it is acceptable only as an opt-in.

Timings are quiet, interleaved A/B runs against the `main` binary on an otherwise idle machine. Every surviving prototype was then re-timed in one final campaign. Each figure below is the median paired speedup: base time divided by prototype time within the same round. Treat differences under 3% on a small case, or under 2% on the mega-tall, as noise. In the campaign the mega-tall took 40.4 s at 1 thread and 18.8 s at 8. Figures marked * come from the prototype's own A/B instead of the campaign.

## Results, in build order

### Fixes

- **Element and section recorders change force-beam state.** Sampling a loaded `ForceBeamColumn3d` re-runs its compatibility iterations and overwrites its stored tangent (`recorder/responses.mojo`). OpenSees' `getResponse` only reads stored state. The Ex8 pushover therefore takes 6,951 corrector iterations with Element recorders and 3,385 without. Fixing it is worth about 1.5x on `ex8_push` and changes its outputs by at most 1.8e-7 of peak.
- **`ModifiedNewton -factoronce` is missing.** OpenSees 3.8.0 accepts it; Strut supports factor-once only for `ExpressNewton`.
- **`strut_parallelize` can free its closure early.** Its stack slot can be reused while workers still read it. A bounds-checked build crashed on the mega-tall at 8 threads once a new parallel region triggered it.

### Exact changes (class A unless noted)

| # | Change | ID | Mega-tall 1t / 8t | Other workloads, 1 thread unless noted |
| ---: | --- | --- | ---: | --- |
| 1 | Huge pages for large solver buffers | S09 | 1.042 / 1.104 | — |
| 2 | Dependency-scheduled supernodal factorization | S09 | 1.019 / 1.106 | — |
| 3 | Skip matrices no step reads; start BandGeneral pivoted | S08 | 1.016 / 1.040 | `ex8_push` 1.098 (8t 1.226), `mrf_pz` 1.099 |
| 4 | Live Tcl queries without a thread round trip; commands dispatched by id; native reply formatting | S07 | — | `sdof_gallery` 1.688 |
| 5 | Uniaxial commit and revert dispatched on the material type | S19 | 1.026 / 1.027* | — |
| 6 | Compact shell rebar storage; step base restored by revert (class B today: two shell cases differ by 2e-11) | S08 | 1.106 / 1.220 | — |
| 7 | Reuse the factorization when the assembled matrix is bit-identical | S03 | — | `dyn_shell` 2.040, `mrf_dyn` 1.100 |
| 8 | Vectorized pivoted band elimination | S22 | — | `ex8_push` 1.181 (8t 1.383), `mrf_pz` 1.298, `ex8_cycle` 1.126 |
| 9 | One Tcl interpreter for hinge expressions; memoized `analyze` retry probe | S15 | — | `hinge` 4.256, `rc_eq` 1.173 |
| 10 | Soil material state kept in registers | S18 | — | `soil` 1.92 (8t 1.26)* |
| 11 | Exact Steel02 power shortcut | S14 | 1.066 / 1.046 | `rc_disp` 1.082, `rc_force` 1.052 |
| 12 | Evaluate each line-search trial state once | S01 | 1.047 / 1.027 | `mrf_dyn` 1.221 |
| 13 | Scatter element matrices while the next batch computes | S06 | 1.015 / 1.068 | — |
| 14 | Ordering candidates and sparse set-up in parallel | S13 | 1.012 / 1.094 | — |
| 15 | Parallel uniaxial and shell-concrete commit; O(1) clean-step check | S04 | 1.066 / 1.198 | — |
| 16 | Layered-shell material points eight at a time in SIMD | S10 | 1.139 / 1.027 | — |
| 17 | Row-block factorization tasks; parallel backward solve | S11 | 1.015 / 1.137 | — |
| 18 | Register-tiled factorization kernels | S21 | 1.054 / 1.047 | — |
| 19 | Reuse responses of elements whose committed state repeats | S02 | 1.043 / 1.038 | `rc_disp` 1.216 (8t 1.116), `rc_force` 1.127 (8t 1.100) |
| 20 | Commit fiber states in the last trial sweep | S17 | 1.026 / 1.041 | — |
| 21 | Static steps start from stored element responses, as in OpenSees | S12 | 1.004 / 1.017 | `mrf_pz` 1.108; `rc_eq` 0.951, to fix first |
| 22 | A quad's four soil points in SIMD lanes, on top of row 10 | S18 | — | `soil` 2.516 (8t 1.352) |

Rows 1–6 build on existing `perf/*` branches. Each row is measured against `main` on its own. The gains overlap, so they do not multiply.

### Opt-in modes (class C)

- **Lagged tangent (S23).** It reuses the factored stiffness across steps and refactors when convergence slows. The mega-tall's factorizations drop from 40 to 2, and it runs 2.024x faster at 1 thread and 1.758x at 8. Against a converged `NormDispIncr 1e-7` run, the error grows from 0.007% to 0.053% on story displacement and from 0.056% to 0.51% on drift.
- **Shell responses reused across commit (S02).** Mega-tall 1.11x at 1 thread and 1.07x at 8*, with every output within 2.7e-11 of its peak.

### Batch studies (S25)

Four concurrent 2-thread mega-tall runs complete 350 analyses per hour. One 8-thread run at a time completes 194, so the concurrent layout gives 1.81x. Four 1-thread runs give 1.46x. Memory limits it to four runs of about 5.3 GiB. One analysis does not scale well to 8 threads (2.2x over 1 thread), so independent runs use the cores better.

## How far the exact set goes

Only small stacks were measured together:
- Rows 1, 2, 3 and 6 give 1.177x at 1 thread and 1.485x at 8, about 80% of the sum of their separate savings.
- Rows 19 and 20 give 1.060x at 1 thread and 1.053x at 8*.

Summing the separate savings and removing the known overlaps gives the estimate of about 1.8x at 1 thread and 2–2.5x at 8 on the mega-tall. Adding the lagged tangent gives about 3x. All three combined figures are estimates.

10x on one run would need a different contract, not more of the same work:
- more opt-in iterate changes such as the lagged tangent;
- several analyses per machine;
- many small scripts per process, since the Mojo runtime start-up dominates them.

The GPU does not help on this machine. The RX 9070 XT's FP64 rate is 1/32 of its FP32 rate, and Strut's GPU factorization made the mega-tall slower (26.8 s against 21.65 s).

## Not worth building

The ideas that measured no better than noise, or worse, are logged in [the performance log](../performance-log.md#2026-12-08--speed-up-prototypes-on-34dd11dd) so they are not rebuilt. One lead is still open: keeping tiny models on one thread. Under heavy outside load it took the Ex8 earthquake run from 4.20 s to 0.95 s. It did nothing for Ex7 or the soil column, which stay 5–6x slower at 8 threads than at 1 under load, for a reason not yet found.

## Caveats

- **One machine.** Every timing comes from one 16-thread Zen 5 machine, with transparent huge pages in `madvise` mode. Single 8-thread figures carry about ±2–3%.
- **Short mega-tall model.** The mega-tall is the 40-step model: 10 gravity steps and 30 transient steps. The full 2,000-step record spends more time in yielding transient steps, where rows 11, 12, 16 and 19 matter more than set-up work.
- **Prototype figures.** The figures come from prototypes. Each implementation PR re-measures its own change.
