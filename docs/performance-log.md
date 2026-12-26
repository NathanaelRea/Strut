# Performance log

What has been tried to make Strut faster, what it did, and whether it was kept. Read this before starting performance work, so a rejected idea is not rebuilt and an open lead is not rediscovered. Add an entry for every experiment, including the ones that fail.

See the [current timings against OpenSees](./benchmark-opensees-examples.md) and the [MegaTall timing and accuracy study](research/megatall-benchmark.md). How to measure is in [benchmark/README.md](../benchmark/README.md).

## Adding an entry

One row per experiment, in the table for its area:

- **Change**: what was done, specific enough to recognise the same idea later.
- **Result**: before and after on a named case, with the thread count. Say how it was measured if you used a tool other than `scripts/ab_compare.py`.
- **Status**: `kept`, `reverted`, `rejected` (measured, not worth it), or `open` (not built, or built and not measured).
- **Why**, for anything not kept: the reason, so the next person can tell whether it still applies.

Results that were taken while other jobs were running are marked "under load". Treat their ratios as rough and their thread-scaling as unknown.

## Measuring: mistakes already made

- **OpenSees threads.** The pinned conda OpenSees starts about 15 BLAS threads unless `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` are set. That slows it on small models that reach LAPACK: `opensees_example_mrf_panel_zone_pushover` took 5.4 s unpinned and 1.09 s pinned. Numbers published before 2026-11-27 were unpinned. The harness now pins and records the setting. Pinning does not change the mega-tall: 845.0 s pinned, 845.1 s unpinned.
- **Thread scaling under load.** With four agents building and two OpenSees jobs running, 4-to-8-thread factorization results reversed between runs. On 2026-12-20 two busy CPUs made sixteen MegaTall threads 13% slower than eight. On a quiet machine they were 2% faster.
- **A script that errors is not a comparison.** On the two unconfined Ex9c sections OpenSees stops converging at step 24 of 100 and the script then dies on an undefined variable, while Strut completes the history. The old harness recorded a time for both engines. The manifests now carry `benchmark_skip` with the reason and the runner leaves them out.
- **Check that the script finished.** An early benchmark wrapper reported 0 µs for 17 Ex7/Ex8 cases after OpenSees stopped inside the Tcl script. The runner requires a completion marker from OpenSees. Compute-only runs require positive analysis times on both engines.
- **Match the timing mode to the change.** Use `run_benchmarks.py --compute-only` to measure element, material, or solver changes without recorder I/O. Compare runs in the same mode and verify the win with recorders on before publishing.
- **Model build is outside "analysis time".** The mega-tall spent 24 s building its model next to a 27 s solve, and no table showed it. Check `phase_times_us.json` (`model_build_dof_map_us`, `case_load_parse_us`) and wall time (`run_benchmarks.py`) as well.
- **The sampler has no call stacks.** `scripts/profile_sample.py` attributes by instruction pointer, so allocator and `memmove` time shows up as `libc` or `libAsyncRTRuntimeGlobals` with no caller. `gdb -p <pid> -batch -ex "bt 14"` on `build/strut/strut_g1` gives the caller.
- **Address-space limits.** The mega-tall peaks at 4.0 GB resident, and the allocator maps 1 GB aligned regions on top of that. Under `ulimit -v 8000000` it aborts in the allocator at the first transient step, which reads like a solver crash. Use 16 GB or no limit.
- **Auto-rebuild.** `scripts/run_strut_case.py` rebuilds `build/strut/strut` when a `.mojo` file is newer than the binary. Editing source during a timing run swaps the binary mid-run. Set `STRUT_MOJO_BIN`.
- **A diagnostic flag that changes the path.** The stage-reuse cache first switched itself off under `STRUT_LDLT_TIMING=1`, which the timing scripts set to read factorization times, so a timed mega-tall run analysed the pattern twice and showed none of the 0.9 s gain. A flag that only prints must not change what runs. When a change measures as nothing, check that the measured run takes the new path.
- **One pair under load is not a verdict.** The fused transient residual was first set aside on a single pair at load 5.9 (23.76 → 25.60 s). Interleaved over four rounds it is a 0.9 s gain. Time alternatives in the same session, every build once per round, and read the rounds that agree.
- **Code placement.** Shifting every function of an unchanged binary by 16, 32 or 48 bytes made `opensees_source_dynamic_shell` 7%, 9% and 14% slower; 64 and 128 bytes matched the original. So an edit in code a case never runs can move that case by more than 10%. Before crediting or blaming a change on one case, time it at several shifts: build with `mojo build ... --emit object -o s.o src/mojo/strut.mojo`, write `pad.s` as `.text` followed by `.fill N,1,0xcc`, and link with `cc -no-pie -o out pad.o s.o -L$LIB -lKGENCompilerRTShared -lm -Wl,-rpath,$LIB`, where `LIB` is `.venv/lib/python3.12/site-packages/modular/lib`. Since Strut links Tcl, also pass the `-D` defines from `tcl_link_args()` in `scripts/build_mojo_solver.py` to `mojo build` and its `-L`, `-l:libtcl9.0.so` and rpath to `cc`. An empty `pad.o` reproduces the addresses of the binary `mojo build` makes. The cases checked on 2026-11-28 other than dynamic shell moved 0.5 to 6% across shifts. CI's flag on the factorization-reuse change (2026-12-09) was the same effect: `elastic2d_transient_nonlinear_sparse`, which factors once, ran 1.3 to 2.2% slower at flat instruction counts because `SparseLDLT._solve_single_ptr`, unchanged, now sat 16 bytes past a 64-byte boundary. `main` linked with 16 bytes of padding is 1.4% slower on that case too.
- **Read the buffer the solver reads.** A temporary predictor check compared the new tangent with `mats.k_comm` and reported up to 1.95 million differing entries on MegaTall. With link filtering active, [`_filter_committed_links`](../src/mojo/solver/run_case/analysis/transient_nonlinear.mojo#L1943) swaps that buffer with `k_comm_damp`, so it held an older matrix. Against a copy of the assembled values taken at acceptance, all 399 boundaries matched. Give a diagnostic its own copy of what it compares.

## Log

### 2026-12-20 · Adaptive `Int16` stale-factor GMRES and assembly/sweep cuts (`ac589854`, PR #154)

Built on top of `24943914` (PRs #152 and #153) on the Ryzen 7 9800X3D at eight threads using the grouped 400-step and 1,000-step MegaTall Tcl inputs unless noted. All MegaTall timings ran on a quiet machine; OpenSees and OpenSeesSP were not re-run (archived 400-step baselines: OpenSees 1-core `2,928.93 s`, patched OpenSeesSP 8-rank `418.97 s`).

| Change | Result | Status and reason |
| --- | --- | --- |
| Adaptive default `Int16` stale-factor GMRES for large CPU `SparseSYM` transient models (`free_count >= 10_000`, `factor_flops >= 1e9`, `factor_flops >= 40 * factor_nnz`, `attempt == 0`) with symmetric lower-triangle FP64 SpMV, `prefetchnta`, aligned non-temporal `form_effective_lower` stores, and SIMD Q16 diagonal panel solves | Quiet 400-step MegaTall (8t, default `NormDispIncr 0.05`): `81.01 → 45.73 s` (**9.16×** vs archived OpenSeesSP, **2.38×** vs `cb49b400` `108.98 s`, **1.77×** vs `c54e6fa0` `81.01 s`). One thread under load (`load 3.0 → 6.6`, desktop app running): `331.50 → 138.87 s` (**21.09×** vs archived OpenSees 1-core, **2.39×** vs `c54e6fa0`). Paired A/B vs `origin/main` `24943914` at 8t in `B-C-C-B` order: `84.78, 84.58 → 47.59, 47.91 s` (**1.77×**). Reuses 644/645 earthquake solves (`3,437` GMRES iters, 1 refactor, 0 fallbacks). Max diff vs `origin/main`: `0.0054 ppm` (`storyx`), `0.0135 ppm` (`reaction`), `0.2119 ppm` (`drift1`); max roof diff vs archived OpenSees UmfPack `0.05`: `4.32e-5 mm` (`0.225 ppm`). | Kept as default on eligible CPU models (`STRUT_LDLT_FP32_REUSE=0` forces exact direct FP64; `STRUT_LDLT_FP32_TOL` / `STRUT_LDLT_FP32_MAX_ITERS` override Krylov settings). Quantizing the 333 MB factor to ~83 MB keeps solves L3-resident; fixed-8-chunk symmetric SpMV halves matrix traffic (91.7 → 46.1 MB) while preserving `1t == 8t` bit-identity. |
| Auto-tighten GMRES relative tolerance to the active convergence test (`clamp(attempt_tol * 1e-4, 1e-11, 1e-7)` for displacement tests; `clamp(attempt_tol * 1e-3, 1e-11, 1e-9)` for force/energy) | Quiet 400-step tight `NormDispIncr 1e-7` (8t): `106.60 s` (`1,418/1,419` solves reused, 1 refactor, `11,004` GMRES iters). Worst roof diff vs committed tight `1e-7` reference: `1.10e-8 mm` (**0.0001 ppm**). | Kept. Tighter user convergence tolerances automatically receive tighter linear solves without manual flags. |
| 1,000-step, 17-digit MegaTall stress test (20 s shaking, default `0.05`, 8t) | `132.75 s` (`999/999` predictors reused, `1,822/1,845` solves reused, `23` refactors = `-98.8%` factorizations, exact `1,845` Newton iterations). Worst roof diff vs OpenSees UmfPack `0.05`: `4.32e-5 mm` (`0.129 ppm`); vs tight `1e-7` ref: `90.37 ppm` (matching UmfPack `0.05`'s `90.40 ppm`). | Kept. Confirms long-history accuracy and automatic refactor recovery through peak shaking. |
| Exact pure-CPU cuts combined (`STRUT_LDLT_FP32_REUSE=0`): zero-copy `k_comm_damp` predictor swap, fused Fiber3D `commit_and_trial`, live-Tcl `track_energy` gating, and exact bitwise unchanged-shell stiffness cache | Quiet 400-step MegaTall (8t, exact direct FP64): `81.01 → 73.68 s` (**1.10×** vs `c54e6fa0`, **5.69×** vs OpenSeesSP). Worst roof diff vs OpenSees UmfPack `0.05`: `1.36e-8 mm` (`0.0001 ppm`). | Kept. Speeds up exact direct solves and improves general models even where GMRES is inactive. |
| Full parity, determinism and Strut-only CI/seeded benchmark verification vs `origin/main` (`24943914`) | `STRUT_MOJO_ASSERT=safe`: `2,087 passed, 2 skipped, 0 failed`, `40/40` `test_sparse_ldlt.mojo`, bounds-checked 40-step MegaTall pass. `1t == 8t` byte-identical on all 3 MegaTall recorders. Validation A/B vs `origin/main`: `1,080/1,080` passed (`1,075` byte-identical, `5` layered-shell/`ConcreteS` cases within `6.9e-13`), `7/7` MegaTall slices passed (`<= 5.7e-14`). `ci_benchmark.py compare`: `-3.3%` geomean (`megatall_slice_umfpack` `-15.0%`, `megatall_slice_sparse_t1` `-8.7%`); seeded `pr`: `-3.4%` (1t) / `-0.5%` (4t), `megatall` `-19.7%` (1t) / `-7.7%` (4t); `controls`: `-1.1%` (1t) / `+0.2%` (4t); `large`: `-2.0%` (1t) / `-0.8%` (4t), `large_megatall_108` `-9.6%` (1t). | Kept. README one-core and eight-core MegaTall entries, SVGs, `docs/benchmark-opensees-examples.md`, `docs/images/examples/megatall*.png`, and `docs/why-strut-is-fast.md` updated; Hybrid (`81.1 s`) retained from `c54e6fa0`. |

### 2026-12-20 · MegaTall step budget with identical results

The [budget study](research/megatall-pipeline-budget.md) timed every stage
of the earthquake loop on `a01ad6cf` with temporary timers, then sized
what a solver with unchanged results can still skip. Runs used the grouped
400-step input on the Ryzen 7 9800X3D at eight threads unless noted. Rows
marked "under load" ran while a desktop application used about two logical
CPUs, so compare within them. The rest ran on a quiet machine. The short
case has 30 earthquake steps. Every process in the
[run log](research/megatall-data/pipeline-runs.csv) wrote recorder files
identical to `a01ad6cf`.

| Change | Result | Status and reason |
| --- | --- | --- |
| Let `test` and `algorithm` keep deferred load queries | Time between `analyze` calls was 6.46 ms per step in `a01ad6cf`. It is 2.14–2.17 ms in six runs with the change, or 1.7 s less per process. | Kept. Closes the [2026-12-17 item](#2026-12-17--where-megatall-loses-cpu-scaling). Both commands only replace solver settings. |
| In deferred fiber history, skip unchanged Steel02 history for SIMD blocks whose lanes all stay on their branch | One binary with a switch: 84.50, 84.31 → 82.69, 82.04, 81.82 s. Update sweeps 54.0 → 48.5 ms per step. Cycles fell 3.3% and estimated DRAM fills 1.7%. Under load: 96.11, 95.59 → 93.58, 93.75, 93.85 s. 71–77% of history blocks and 72–78% of trial blocks keep their branch. | Kept. Four history loads fewer per block, and eight stores fewer in the in-place update. |
| Both changes against `a01ad6cf` | Order main, both, both, main. Final tree: 87.71, 86.69 → 82.68, 82.53 s, or 1.061× and 1.050×. Cycles fell 4.0%. Under load, two more sets: 97.40, 97.64 → 93.13, 93.17 s and 98.00, 98.42 → 93.68, 94.00 s, all 1.046–1.048×. The 1,000-step, 17-digit check matched `a01ad6cf` in all 374,710 values at eight threads and at one, with 1,845 earthquake factorizations. `run_tests.py` gave the same counts as `a01ad6cf` in release and bounds-checked builds. | Kept. |
| Re-time the README tower row at `c54e6fa0` with the [documented commands](../benchmark/README.md#large-models) | One run each on a quiet machine. One thread 358.39 → 331.50 s, eight threads 108.98 → 81.01 s, Hybrid 99.77 → 81.10 s. Against the archived OpenSees times that is 8.84× on one core and 5.17× on eight, with or without the GPU. Two more Hybrid runs took 81.07 and 81.27 s. Hybrid put 2,940 of 17,362 panels on the GPU, and its calibration trials took 46.1 ms per factorization against 55.5 ms on the CPU alone. CPU recorders matched `a01ad6cf` byte for byte. Hybrid's differ by at most 7.1e-12 of a group's peak. | README row and charts updated. Open: Hybrid no longer beats eight CPU threads. The trial gain is worth about 6 s over 655 factorizations and the run does not show it. One cause is in the code and not yet timed: `SparseLDLT.factorize` solves the first right-hand side during factorization only on the CPU path, so Hybrid still makes the separate forward pass that #151 removed. |
| Also skip the owed stress and tangent for those blocks and rebuild the committed stress where a later branch change reads it | Under load. 400 steps: 93.75, 93.85 → 94.40, 93.97 s. 30 steps: 9.06, 9.08 → 9.01, 9.01 s. | Rejected. No gain over the kept change. Fiber stress readers would also need a guard. |
| Software prefetch of the next 1, 2 or 4 sections' Steel02 history | Under load, 30 steps. Frame time in a first-and-last update sweep 19.48 → 19.23, 19.19 and 19.58 ms. Process 9.02, 9.06 → 8.99, 9.01 s at one section. | Rejected. Within noise. |
| glibc `memset` tunables for the whole process | Under load, 30 steps. `x86_rep_stosb_threshold=0x800`: fills 164.0 → 161.1 GB and 9.08, 9.10 → 9.03, 9.03 s. `x86_memset_non_temporal_threshold=0x100000`: no change. | Rejected. Under 1%. Panels are already zeroed inside their own factor task. |
| Sixteen threads instead of eight | Final tree: 82.68, 82.53, 82.12 → 80.90 s on 1.8× the CPU time. Per step the factor phase gains 10.6 ms and the sweeps lose 6.8 ms. 30 steps: 8.31, 8.40 → 8.28, 8.29 s. Under load, 30 steps: 9.15, 9.05 → 10.25, 10.28 s with sweeps 1.5–2.1× slower. | Rejected as the default. About 2% for 1.8× the CPU time. Open for the factor phase alone, about 8 ms per step. |
| Time each lane of the factor scheduler | 60 earthquake factorizations in two runs. Lanes ran factor kernels for a median 97.0% of lane time (95.1–97.4), waited on another lane for 1.0% and idled for 2.0%. Sixteen lanes: 93.3% in kernels, 9% less wall time on 1.76× the lane time. | Closes the lane-imbalance item of 2026-12-19. A different schedule has about 3% to recover. |
| Count the factor work that depends on changed input entries, at eight change thresholds | 645 earthquake factorizations. Median 99.95% for any changed bit, 99.73% above 1e-8 of the row scales and 98.37% above 1e-6. | Rejected. Partial refactorization has nothing to keep under this ordering. |
| Compare every tangent slot between consecutive assemblies | 400 steps, one thread. The predictor matched the accepted tangent at 399 of 399 boundaries. A median 1.70% of shell-only slots changed at a first update and 0.00% at a second. Frame-only slots: 39.8% and 13.5%. | Open. Skip stiffness and scatter for shells whose section tangents keep their bits. Estimated 9 ms per step. |
| Time the serial work between the last update sweep and the next predictor | 8.4 ms per step with seven cores idle. Forming and loading the effective matrix takes 10.1 ms per factorization. | Open. Load the next step's matrix during acceptance once the predictor keeps the accepted tangent. Estimated 7 ms per step. |
| Scale each phase from one to eight threads | 30 steps. Step 4.00×, numeric factorization 5.50×, shells 4.57×, update sweep 3.34×, frames 3.07×, backward solve 1.90×. Fiber, scatter, residual and backward kernels need 2.5–3.7× the cycles for the same fills. Under load the step scaled 3.65× and the factorization 4.93×. | Kept as a diagnostic. These phases wait for memory. Each backward solve fetches about 300 MB in 6.04 ms. |

The step now takes 194.6 ms: 92 ms numeric factorization, 16 ms forming
and loading the effective matrix, 10 ms backward solve, 64 ms sweeps and
13 ms residual and serial work. The exact items still open add up to about
38 ms. 2× over the published 108.98 s leaves about 44 ms per iteration for
the matrix load, factorization and both solves, against 73 ms today.

### 2026-12-19 · Where the next MegaTall speedup could come from

The [CPU study](research/megatall-next-speedup.md) separates process timings
from worker timers, hardware samples and offline replays. Tests used the
same grouped recorders as the 400-step comparison on the Ryzen 7 9800X3D.
The [run log](research/megatall-data/opportunity-runs.csv) includes
competing work. The short screen used 10 gravity and 30 earthquake steps
at eight threads unless noted. The final CPU timings use the integrated solver.

| Change | Result | Status and reason |
| --- | --- | --- |
| Recheck whole-row spans and compact contiguous slots | About 39.6 → 9.7 billion scatter instructions in short `perf record` runs. The serial path took 7.4 billion. | Kept the row spans and verified slot compression. Cached row owners replace dynamic dispatch. |
| Precompute a cost-weighted destination assignment per batch and validate it on reuse | Two rounds in opposite orders, 3,408 flushes each. Planning plus dispatch and join averaged 664 → 505 ms. Longest worker minus mean fell from 175 to 55 ms. | Kept. The measured saving is about 2% of the short process. |
| Intern bitwise-identical shell geometry | 16,616 shells point to 2,274 blocks. Cached scatter with sharing took 8.94 s, versus 8.74 and 8.82 s without. | Rejected for now. Fewer active bytes, no demonstrated process gain. |
| Schedule the factor graph in cache-sized postorder windows | About 18.4 → 7.1 GB of estimated DRAM-sourced L2 fills in `apply_updates` versus the row build. Numeric time was 2.45 → 2.36 s. | Open. The builds also differ in scatter. Combine with the state and solve changes and repeat before adoption. |
| Use the last factor for iterative correction of the current system | 13 adjacent pairs sampled across 400 steps. Three applications reached 1e-5 on all pairs. Six reached 1e-10 on 10 pairs. | Rejected for this solver. Six solves alone exceed the cost of direct factor and solve. |
| Combine predictor reuse, batch history, compact shell state, streamed Newmark load, fused first RHS and cached rows | Eight threads, 400 earthquake steps with output. The prototype took 90.00 s versus 105.16 s. The integrated solver measured 107.09 → 89.35 s and 112.98 → 96.55 s in opposite run orders (1.17–1.20×). All 152,110 values matched archived Strut. Peak-normalized difference against archived SP and OpenSees ≤4.87 ppm. The 1,000-step check matched all 374,710 Strut values and both reference iteration histories. | Kept without geometry sharing or cache-sized windows. See the [integrated solver checks](research/megatall-next-speedup.md#integrated-solver-checks). |
| Batch and defer fiber history in isolation | Estimated commit and frame L2 fills combined fell from 61.3 to 46.9 GB. The frame portion increased by 3.4 GB. | Kept for eligible indexed sections. Include deferred work in the next evaluation or query. |
| Compact layered shell state in isolation | Whole-process fills fell from 216.5 to 207.0 GB, with little change in instruction count. | Kept where the two history banks need less space than the ordinary states. |
| Fuse formation and loading of the effective matrix | Residual and load code fell from 28.72 to 13.43 billion instructions. Total short diagnostic was 10.24 versus 10.30 s. | Kept in the combination for eligible committed-stiffness damping. The short run alone was inconclusive. |
| Carry the first RHS through factorization | Estimated parallel forward fills fell from 18.1 to 7.7 GB. Backward-panel fills stayed near 15 GB. | Kept for eligible CPU supernodes. Reused factors and subsequent right-hand sides take the usual solve path. |
| Compare accepted states with predictors before and after scatter | 399/399 bit-identical tangents in a separate 400-step trace. Shell force differed on 399/399 boundaries. All per-step update counts matched the published history. | Open. Test validated stiffness reuse with fresh shell forces. Reusing the complete response or the previous numeric factor is unsafe. |
| Reconstruct the CPU factor task graph at eight threads | 100 of 991 tasks account for 82.2% of planned arithmetic. Two-lane tasks account for 81.0%. | Open. Measure lane imbalance on heavy tasks before increasing task count. |
| Eliminate all invariant rows before changed rows | 18,664 unchanged equations over 645 earthquake matrices. The widest induced clique alone needs at least 308.6 billion operations even after removing observed zeros. | Rejected. This is 9.78× the present factor work. |
| Eliminate only components with at most 32, 128 or 512 retained neighbors | All six reduced graphs cost more than 31.54 billion operations at both original and fresh Auto order. | Rejected for these partitions. The screen already gives interior solves for free. |
| Drop edges zero across the full trace | Lower input entries fell 20.7%. Work fell only 0.044% at fixed order and rose 27.3% after Auto reordering. | Rejected as a factor optimization. Dense fill recovers most zeros. |
| Check sustained streaming bandwidth with NumPy FP64 add on three 256 MiB arrays | Medians in 1/8/8/1-thread order were 44.0/49.1/46.8/46.2 GB/s. | Kept as a diagnostic. Removing passes is more promising than parallelizing another streaming copy. |

### 2026-12-19 · MegaTall sparse factorization on eight CPU cores

Keep the current supernodal LDLᵀ solver. We timed Strut `286e9924` on a
Ryzen 7 9800X3D under varying load. The [seven 410-step runs](research/megatall-spand.md#all-410-steps-with-recording-enabled)
used the CPU CLI with all 371 recorders. Every file matched byte for byte.
The three stock runs took 157.88, 116.18 and 115.71 s wall time. The first
overlapped another benchmark.

| Change | Result on MegaTall | Status and reason |
| --- | --- | --- |
| [Align external rows and round worker boundaries to 16 rows](research/sparse-factorization-strategies.md#give-workers-whole-cache-lines) | 116.78 s. Factorization took 0.62 s less than in the adjacent 116.18 s stock run. | Open. The small factor saving did not carry through to wall time. |
| [Fuse adjacent updates with identical destinations](research/sparse-factorization-strategies.md#keep-output-tiles-in-registers-across-sources) | 118.12 s alone. The 40-factor replay saved 0.58% in factor time. | Rejected alone. The extra kernel gave no clear wall-time gain. |
| Combine alignment and fusion | 122.88 and 111.21 s in two full runs. | Open. The fastest run had the least CPU contention. Retest on an idle machine. |
| [Reorder panel columns](research/sparse-factorization-strategies.md#group-columns-by-who-updates-them) | Factor time rose 0.90–1.88% on the 40-factor CPU replay. | Rejected. Longer contiguous runs came with more panel pairs. |
| [Keep a second packed copy](research/sparse-factorization-strategies.md#pack-a-completed-source-once) | Factor time rose 3.30–11.75% on the 40-factor CPU replay. | Rejected. Avoiding repeat packs did not offset the copying and extra storage. |
| [Factor the same matrices with sTiles](research/sparse-factorization-strategies.md#stiles-on-the-same-matrices) | Median numeric factorization for 40 matrices took 15.91 s with automatic settings against 4.24 s in Strut. | Rejected for this model. The library selected sparse supernodal mode. |
| [Sparsify separators with second-order spaND](research/megatall-spand.md#what-changed-the-outcome) | For 40 factors and 50 solves, reusing the preconditioner took 3.475 s against 3.047 s direct with the same exact kernels. | Rejected for this prototype. Reuse saved 131 ms in setup but added 558 ms in solves. |

The [linear replays](research/megatall-spand.md#combining-cache-layout-update-fusion-and-spand)
timed captured matrices and right-hand sides separately from the nonlinear
analysis. Only the exact variants ran all 410 steps. The spaND prototype
also missed the accuracy target on gravity solves at the deeper cut with
compression tolerance 0.1.

### 2026-12-18 · MegaTall accuracy through 1000 earthquake steps

The [15 configurations and their runtimes](research/megatall-benchmark.md#the-1000-step-check)
include OpenSees Tcl and patched SP, plus Strut with one and eight CPU
threads. We reused the 400-step benchmark binaries and extended the same
model to 20 s. OpenSees and the eight-thread Strut runs overlapped.
We then timed one-thread Strut sequentially with GNU time. It took
1,000.96 s at `0.05`, 1,724.21 s at `1e-6` and 2,341.97 s at `1e-7`.
At each setting, all three files matched eight-thread Strut byte for byte.

The two UmfPack orderings agreed. Both Strut and UmfPack + Plain at
`1e-6` stayed within 5.3 ppm of the `1e-7` reference. At the timing
tolerance of `0.05` their maximum drift discrepancy from the reference
was 388 ppm. OpenSees SparseSYM + RCM [diverged at step 413](opensees-bugs.md#megatall-sparsesym-accepts-a-step-with-a-large-residual).
On a 450-step replay, tightening that step alone cut the roof error at
step 450 from 490 mm to 0.021 mm. To repeat the control, insert
`if {$strut_tr_step == 412} {test NormDispIncr 0.001 10 1}` before the first
`analyze` inside the generated loop. The test resets at the end of the step.

The first 400 steps reached 53.2% of the 20 s peak drift and averaged
1.61 iterations at the timing tolerance. Every subsequent step took two.
At `1e-7`, UmfPack averaged 3.55 iterations in the first 400 and 5.41 in
the remaining 600. Keep the shorter run for timing and check the longer
histories separately when changing solvers or tolerances.

For reproduction, generate the grouped Tcl as in the
[benchmark instructions](../benchmark/README.md#megatall-with-600-earthquake-steps)
with `--transient-steps 1000`. Use `--system UmfPack` for Plain and the
default case for SparseSYM + RCM. Set `-precision 17` on the three
OpenSees recorders. Change both `numberer` commands for the RCM control.
For tighter UmfPack + Plain runs, start from the Plain input and set all
seven tests, including fallbacks, to `NormDispIncr` with the indicated
tolerance and 30 iterations. The generator's `--tight` mode keeps RCM.
For SP, reconstruct drifts from 17-digit nodal displacements before
rounding. Check all 1,010 rows, recorded times and analysis return codes.

### 2026-12-17 · Exploratory README run with 400 earthquake steps

We ran the README workloads on the Ryzen 7 9800X3D with the same Strut
CPU and Hybrid binaries as the published MegaTall run (`cb49b400`). Only
the tower duration changed. It now covers 10 gravity steps and 400
earthquake steps at 0.02 s. The two 1,728-DOF frames kept 10 gravity and
40 earthquake steps at 0.01 s. These are wall seconds with recorders. The
frames use medians of three trials, all other cases one completed trial
per configuration. The [earlier three-run medians](../benchmark/README.md#earlier-30-step-earthquake) cover 30 earthquake steps.

| Workload | OpenSees 1 core | Strut 1 thread | Patched SP 8 ranks | Strut 8 threads | Hybrid 8 + GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| MegaTall, 162,624 DOFs | 2,928.93 | 358.39 | 418.97 | 108.98 | 99.77 |
| Force-based frame | 5.593 | 0.668 | — | 0.282 | — |
| Displacement-based frame with P-Delta | 6.224 | 0.631 | — | 0.318 | — |
| Validation, 57 cases at or above 1 s | 603.01 | 247.18 | — | 198.16 | — |
| Same 53 cases as the earlier table | 598.78 | 242.57 | — | 193.48 | — |

The one-core tower speedup was 8.17× against OpenSees 3.8.0 with UmfPack
and Plain. On eight cores the CPU speedup was 3.84× and Hybrid gave 4.20×
against patched OpenSeesSP with Mumps and RCM. Hybrid used 2,940 GPU panels
on the Radeon RX 9070 XT after an untimed warmup. We excluded an interrupted
serial OpenSees attempt and an eight-thread start during another test suite.
Both Strut CPU outputs matched the first 410 rows of the 600-step run
byte for byte. All 152,110 responses passed the 10 ppm comparison. Against
serial OpenSees the largest peak-normalized difference was 4.86 ppm for
Strut and below 0.01 ppm for SP. Both frames agreed within 4.8 ppm.

All 1,080 validation cases completed on all three configurations. The
one-second filter retained the previous 53 and added four. The aggregate
one-core speedup was 2.44×, or 2.47× holding the original set fixed. Strut
won 50 of 57 one-core comparisons. The full rocking boundary condition
case and effective stress slope accounted for 52% of Strut's eight-thread
total. Other builds and tests overlapped parts of validation. This run
cannot establish a regression against the earlier three-run medians.

### 2026-12-17 · MegaTall through the peak of the earthquake

We ran [10 gravity steps and 600 earthquake steps](../benchmark/README.md#megatall-with-600-earthquake-steps)
on the Ryzen 7 9800X3D. This reaches 12 s, including the 2.20 m/s² peak
at 11.38 s. We kept the published CPU binaries, solver settings, grouped
recorders and fallback algorithms. The generated inputs differed from the
40-step versions only in the loop bound. We added Tcl stage and step timers
and a failure check to the timing copies.

| Configuration | Process wall | Input before gravity | Gravity analysis | Earthquake stage |
| --- | ---: | ---: | ---: | ---: |
| Strut `cb49b400`, 8 threads | 175.62 s | 1.04 s | 4.86 s | 169.45 s |
| OpenSeesSP 3.8.0, patched, 8 ranks | 704.47 s | 1.03 s | 9.40 s | 692.59 s |
| Strut `cb49b400`, 1 thread | 575.82 s | 1.00 s | 7.49 s | 567.07 s |

One run each. Process wall time includes startup, teardown and SP recorder
reconstruction. The stage timers exclude those costs. Strut spent 96.5%
of wall time on shaking. The eight-core ratio was **4.01×** end to end
and **4.09×** during the earthquake. The earlier 30-step earthquake
gave 3.47× end to end using medians of three runs. Within Strut, eight
threads gave a 3.28× speedup over one thread end to end and 3.35× during
shaking. The two Strut runs produced byte-identical recorder files.

We compared all 226,310 SP responses directly with Strut. The largest
absolute differences relative to Strut's peak in each group were 1.34 ppm
for base reactions, 2.04 ppm for story displacements and 4.49 ppm for
drifts. All passed the 10 ppm check. Strut's first 160 rows matched the
150-step earthquake trial byte for byte.

#### When the speedup levels off

At the end of each earthquake step, we divided SP elapsed time by Strut
elapsed time. Starting the clock at Tcl entry includes model input and
gravity, and excludes process startup, teardown and SP reconstruction.
At steps 30, 150, 300 and 600 the cumulative ratios were 2.90×, 3.68×,
3.92× and 4.01×. They stayed within 2% of the step-600 ratio from step
317, and within 1% from step 409. Starting the clock after gravity instead
gave 3.98×, 4.04×, 4.08× and 4.09× at the same steps. These are checkpoints
within one pair of runs. The separate 40-step benchmark timed whole
processes and had a faster Strut gravity stage in our earlier replays.

Both solvers first needed a second iteration at step 135. They went back
to one on steps 158–174 and 178–181. From step 182 on, every step took two.
The median step in that last stretch cost Strut 310 ms and SP 1,269 ms.
The middle 90% of individual speedups spanned 3.84–4.38×. For overlapping
25-step windows contained in that stretch, the middle 90% of ratios of
elapsed times spanned 4.00–4.19×. These ranges measure step-to-step
variation within a run. They do not measure run-to-run uncertainty.

In a separate eight-thread GDB trace, Strut's numeric factorization count
matched the iteration count in SP's convergence log on every step.
There were 155 steps with one and 445 with two. Recorder files matched the
untraced Strut run byte for byte. Of 165.46 s in the traced earthquake
stage, 1,045 numeric factorizations took 60.96 s (36.8%) and 1,646 global
assemblies took 48.88 s (29.5%). Triangular solves used 13.99 s and
fiber state storage used 10.63 s. Factorization and assembly remain the
largest targets after including the strongest motion.

### 2026-12-17 · MegaTall with 150 earthquake steps

We extended the 40-step trial below to 10 gravity steps and 150 earthquake
steps (`uv run scripts/build_megatall_benchmark_case.py --transient-steps 150`).
We kept the published model, loads and solver settings, increased the
transient loop bound and added Tcl timers and a failure check. Runs used
the same CPU binary, three grouped recorders and the original fallback loop.

| Threads in run order | Process wall | Input before gravity | Gravity analysis | Earthquake stage |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 34.60 s | 1.275 s | 2.991 s | 30.003 s |
| 1 | 106.79 s | 1.016 s | 7.515 s | 97.993 s |
| 8 | 35.29 s | 0.994 s | 3.050 s | 30.975 s |

The earthquake stage took 87–88% of eight-thread wall time. Process startup
and teardown are outside the stage timers. All 160 recorder rows matched
byte for byte across thread counts and a separate eight-thread GDB trace.
The first 40 rows also matched the short benchmark.

The trace counted one numeric factorization per earthquake step through
step 134, then two on every step from 135 (2.70 s) through 150. In the two
eight-thread timing runs the median step rose from 184–190 ms on steps
31–134 to 302–314 ms on steps 135–150. Of 31.48 s in the traced earthquake
stage, numeric factorization took 10.26 s, assembly 9.85 s, fiber state
storage 2.70 s and triangular solves 2.36 s.

The [synthetic input](../scripts/megatall_recon/bundle.py#L69) has 4,000
samples at 0.01 s. The full analysis uses 2,000 steps at 0.02 s.
After the 2.2 scale factor, the peak acceleration magnitudes through
0.6, 3 and 6 s are 0.0055, 0.2134 and 0.8888 m/s². These are peaks of
the input samples. A 600-step run reaches 12 s and includes the full
record's 2.20 m/s² peak at 11.38 s.

### 2026-12-17 · Where MegaTall loses CPU scaling

The [40-step benchmark](../benchmark/README.md#earlier-30-step-earthquake) uses the live Tcl
entry point with three grouped recorders. On the Ryzen 7 9800X3D, the published
`cb49b400` executable took 26.69 s on one thread and 9.71 and 9.77 s on eight
in an 8/1/8 replay with `perf stat`. The eight-thread runs used 51.3–51.9 CPU s
versus 26.6 CPU s on one thread. User instructions rose from 358 to 426–427
billion and cycles from 136 to 256–259 billion. Both the amount of work and
the cost per instruction rose. Those counters alone cannot identify a bandwidth
limit. The [8.6× and 3.5× comparisons](../benchmark/README.md#earlier-30-step-earthquake)
also change the OpenSees executable, solver and numbering.

OpenSeesSP [partitions the domain with METIS](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/tcl/commands.cpp#L1835-L1867),
[updates subdomains](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/domain/subdomain/ActorSubdomain.cpp#L633-L658)
and [passes each rank's local matrix entries to MUMPS](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/system_of_eqn/linearSOE/mumps/MumpsParallelSolver.cpp#L191-L244).
Strut shares one matrix across threads. The idea worth testing is to assign
each worker a stable subset of rows and cache the contributions to those rows.
The comparison cannot isolate the benefit of MPI or of the solver change.

#### Time by phase

Seconds **under load**. A separate validation benchmark was running during
the diagnostic trials. One run each at one and four threads, per-row medians
of four runs at eight. The two largest phases account for about half the
eight-thread time. Factorization scales much better than assembly.

| Phase | 1 thread | 4 threads | 8 threads |
| --- | ---: | ---: | ---: |
| Numeric LDLᵀ, 40 calls | 12.615 | 4.081 | 2.605 |
| Global assembly, 91 calls | 7.169 | 3.189 | 2.564 |
| Tcl input and model construction before the first analyze | 0.994 | 0.998 | 0.998 |
| Load solver state once | 0.700 | 0.714 | 0.707 |
| Store or restore 3D fiber state, 41 calls | 0.811 | 0.736 | 0.721 |
| Triangular solves, 50 calls | 1.161 | 0.782 | 0.703 |
| Symbolic analysis once | 0.631 | 0.345 | 0.289 |
| Load symmetric matrix, 40 calls | 0.577 | 0.313 | 0.247 |
| Refresh load queries, 31 calls | 0.147 | 0.168 | 0.158 |
| Whole Tcl script, including unlisted work | 27.110 | 12.789 | 10.326 |

For the diagnostic runs we set `STRUT_THREADS` and `STRUT_LDLT_TIMING=1`
and ran `strut /path/to/model.tcl --output "$PWD"` from a fresh output directory.
We timed the script with Tcl `clock microseconds`
at entry, before and after gravity, after each transient step and at exit.
GDB in non-stop mode timed function entries to the instruction following
each call. The script timer excludes startup and teardown. Breakpoints add
overhead, so use the replay above for process wall time. All 35 full runs
with recorders, including the input experiments below, matched the published
Strut reaction, displacement and drift files byte for byte. These are CPU
diagnostics on one model. The solver and benchmark inputs are unchanged.

#### Experiments and next changes to test

| Experiment | Result at 8 threads | Status and next step |
| --- | --- | --- |
| Assign the existing section tags in declaration order, updating Aggregator, Legendre and ShellMITC4 references in a scratch Tcl copy. Alternate original and reordered inputs across three pairs. | Construction fell from 1.000–1.004 s to 0.550–0.558 s. Process times were 10.92/10.75, 10.33/10.58 and 10.50/10.16 s (original/reordered). Five earlier build-only pairs with consecutive tags gave medians of 0.987/0.543 s. | Open. [Sorted insertion](../src/mojo/engine_api/builder/sections.mojo#L133) shifts 966,818 section entries and [moves](../src/mojo/engine_api/builder/sections_state.mojo#L18) 100,024,600 explicit fiber records by input count. Append and index by tag, then build the sorted pools once before use. Preserve original tags, lookups and arithmetic order. Only the construction saving repeated consistently. |
| Keep the 30 one-step calls and omit the unconditional `test` and `algorithm` resets on this no-fallback history. Also try a single 30-step call. | Both cut [load-query refreshes](../src/mojo/engine_api/builder/patterns.mojo#L201) from 31 to 2, taking 0.013 and 0.012 s respectively. | Open. Keep the benchmark's fallback loop. Let settings-only commands [preserve deferred queries](../src/mojo/frontends/opensees/session.mojo#L911) after checking load reads, changes, failure and `loadConst` semantics. |
| Profile [matrix scatter](../src/mojo/solver/sparse_pattern.mojo#L489) with `perf record -e cpu-clock:u -F 1499`. Trace flush calls separately to keep breakpoint overhead out of the table. | 3,408 flush calls. Of 6,362 samples in the parallel scatter worker, 4,397 landed in two inner slot-test and add loops and 299 in the outer element range check. Frame and shell work inside assembly took 1.14 and 1.19 s respectively. | Open. Test precomputed row spans for each destination block so the inner loops visit fewer slots. Preserve per-slot summation order and measure extra storage. The [accepted-state sweep](../src/mojo/solver/run_case/analysis/transient_nonlinear.mojo#L5464) supplies committed stiffness for Rayleigh damping. |
| Point Legendre integrations at the first matching fiber definition with identical torsion properties, keeping separate material histories. Two pairs in opposite orders. | Active definitions fell from 1,388 to 171. Fiber state storage took 0.723/0.678 and 0.719/0.696 s (original/shared), with no whole-script win. | Open. [Worker selection](../src/mojo/sections/fiber3d.mojo#L4455) runs per definition. The input's padded slot counts predict 1,363 single-worker groups, about 25% of slots. Test batching disjoint instance ranges across definitions while keeping their identity. |
| Try individual runtime controls with 40 factors each. | Separate trial history (`STRUT_FIBER_DEFER_HISTORY=0`) took 11.65 s, `STRUT_LDLT_WAIT_PERCENT=25` took 10.25 s and `STRUT_BULK_WORKERS=4` took 10.22 s. Nearby defaults took 10.10–10.27 s. Removing recorders once took 10.44 s amid changing load. | Inconclusive under load. No basis to change defaults or attribute a saving to recorders. |

### 2026-12-16 · MegaTall speculative execution and factor reuse after #135

**Decision deferred.** Keep the [published 7.279 s wall time](../benchmark/README.md#large-models).
It used 8 assembly and 12 factor workers. Our roughly 7.14 s measurement
used 8 and 14 in a different session and timed the GPU guard too. The
earlier worker sweep already measured 7.181 s with 12 factor workers.
These results do not establish a new wall-time benchmark.

Model1 on a 9800X3D and RX 9070 XT, under load. Paired results below
use solver analysis timers, cached calibration and all 371 recorders.
Each percentage is the median reduction within pairs. The two series
have different controls and their gains cannot be added.

| Experiment | Result | Status and reason |
| --- | --- | --- |
| Reuse clean LDLᵀ subtrees | At 499 earthquake boundaries, 14.16% of lower entries changed but affected 99.765% of symbolic work after propagation. | Rejected for MegaTall. Too little clean work remains. |
| Launch Steel02 trials immediately after commit | At 8 assembly and 10 factor workers, all 39 predictions hit per short run. Compute-only median rose from 6.163 to 6.273 s. | Rejected. CPU assembly already hid most device work. |
| Reuse exact Steel02 responses and shell projections, specialize damping and scatter, block forward solve | At 8/10 against #135, analysis fell 3.27% over 10 short pairs and 2.66% over 10 long pairs. Two long pairs regressed. | Open question about individual contributions. The package was measured together. |
| Expand factor worker search | With the previous package and 8 assembly workers, 14 vs 10 factor workers saved 3.11% on 40 steps and 1.41% on 510 steps over four pairs each. Estimated extra cold calibration was 0.88 s. | Open comparison against the published 12-worker setup. Short one-off runs may lose time. |
| Reduce GPU scatter width from four columns to two | At 8/10, replay improved but 40-step analysis slowed 1.24% across eight pairs. | Rejected. Only three full runs improved. |

See the [dependency trace](research/megatall-factor-reuse.md),
[solver experiments](research/megatall-gpu-experiments.md) and
[scheduling measurements](research/megatall-factor-scheduling.md).
Before adopting the package, compare #135 and the prototype with the
same 8/12 split and process timer, then measure calibration separately.

### 2026-12-16 · MegaTall hybrid solver experiments after #135

We compared local prototypes with `90407326` on a Ryzen 7 9800X3D and
Radeon RX 9070 XT. The [research notes](research/hybrid-ldlt-partitioning.md#megatall-experiments)
include the individual runs, recorder checks and ordering study.
The [published 7.279 s result](../benchmark/README.md#large-models) stands.
The matched baseline for this experiment was 7.141 s.

| Change | Result | Status | Why |
| --- | --- | --- | --- |
| Search more contiguous GPU prefixes | Two first-matrix sweeps at 12 workers covered 36 nonzero cuts. The wide sweep picked the existing 2,940-panel cut. | rejected | Neighboring cuts showed no consistent advantage over the four budgets. |
| Skip atomic additions for single-writer updates and reuse host shell strains | Rotating 40-step trials with 14 base workers and 12 factor workers showed no clear gain. | rejected | Extra kernel and assembly paths did not pay off. |
| Screen cut and worker combinations before confirming two finalists | With 14 base workers and 12, 14 or 16 factor workers, median cold-tree analysis fell from 8.96 to 7.67 s over four alternating 40-step pairs. | open | Check whether screening misses good plans on other trees and devices before adopting it. Cached runs skip these trials. |
| Project shell strains on the GPU | With 8 base workers, 12 factor workers and 2,940 GPU panels, median process wall time fell from 7.141 to 6.973 s over three 40-step rounds including all 371 recorders. | rejected | The 2.4% saving required another 41 MB of device storage and a separate geometry path. |
| Refine native nested dissection on the coarse graph | At 14 workers, estimated work fell 7.8% but median 510-step hybrid analysis fell only from 96.87 to 96.61 s across four pairs. | rejected | The improvement in isolated replay did not carry through to the full analysis. |

### 2026-12-15 · Full Strut rerun at `b3938d62`

Strut completed all 1,080 default validation cases on one and eight threads.
The same 53 cases met the one-second publication threshold in both runs.
Their eight-thread total fell from 268.2 to 180.0 s (32.9% less time), and
their one-thread total fell from 305.6 to 215.8 s. Against the same 579.5 s
OpenSees baseline, the eight-thread speedup rose from 2.2× to 3.2×.

The rerun also covered MegaTall, both 3D frames and the six engine examples.
All comparisons reuse the earlier OpenSees 3.8.0 measurements on the same
machine. The [full report](benchmark-opensees-examples.md) gives the new
three-run medians with recorders enabled.

### 2026-12-15 · CPU validation cases on PR #134

Median of three process wall times per build on a Ryzen 7 9800X3D with eight
Strut threads, one OpenBLAS thread, live Tcl, recorders on and no warmup.
The validation benchmark runner alternated the first build with `5437fe74`.
The second build added only RockingBC, beam and session changes. Its three
full RockingBC runs took 69.57, 69.73 and 69.58 s. All four cases also ran
on the final build with byte-identical outputs compared with the baseline.
The full rerun above measures the combined effect on the published suite.

| Change | Case | Before | After | Speedup | Status |
| --- | --- | ---: | ---: | ---: | --- |
| Cache heat kernels by surface and stored time, clearing on rewind | TripleFrictionPendulumX | 18.253 s | 0.200 s | 91.1× | kept |
| Handle plain parameter updates and queries directly in the Tcl callback | Madsen 5.9 | 15.992 s | 10.987 s | 1.46× | kept |
| Same Tcl dispatch change | CalRel manual 4 | 1.548 s | 1.038 s | 1.49× | kept |
| Reuse contact buffers within each Newton solve and avoid copying the Jacobian | RockingBC full | 135.525 s | 100.736 s | 1.35× | kept |
| Reuse work across evaluations, use fixed-size beam matrices and read force ratios while the solver waits | RockingBC full | 100.736 s | 69.578 s | 1.45× | kept |

Together the RockingBC changes gave 1.95× on 1,136,332 calls to `analyze`.
Voluntary context switches fell from 6.28 million in the first build to
2.27 million in the second. In a 35 s sample of the second build, `perf`
attributed 19.9% of user cycles to `RockingBC.trial_state`, 15.6% to
OpenBLAS, 8.9% to Tcl and 7.2% to UMFPACK. A 10× speedup over the original
would require about 13.6 s including recorder output and adaptive retries.

Both upstream RockingBC cases still differ from OpenSees 3.8.0. The short
case first differs at force-ratio query 1,948. The full case records
1,131,733 rows versus 1,131,689 in OpenSees and differs in the final contact
distributions and query counts. Both cases' Strut outputs match the
pre-change Strut files byte for byte.

### 2026-12-15 · Published wall times at `bdf3648d`

The [README](../README.md#performance) and [full report](benchmark-opensees-examples.md)
now use the same OpenSees 3.8.0 UmfPack baseline for MegaTall. Strut used
SparseSYM. Each entry is the median process wall time of three runs with
recorders enabled and no warmup on a Ryzen 7 9800X3D. The solver was built
with Mojo 1.2.0 and assertions off.

| Workload | OpenSees | Strut, 1 thread | Strut, 8 threads |
| --- | ---: | ---: | ---: |
| MegaTall, 10 gravity and 30 earthquake steps | 1,093.908 s | 26.472 s | 9.686 s |
| Force-based 3D frame | 5.629 s | 0.617 s | 0.258 s |
| Displacement-based 3D frame with P-Delta | 5.851 s | 0.602 s | 0.237 s |
| 53 published validation cases | 579.5 s | 305.6 s | 268.2 s |
| Same 23 cases as the previous report | 92.54 s | 22.20 s | 16.95 s |

All 1,080 default validation cases completed on both engines. The report
includes the 53 that took at least one second on any measured configuration.
The full RockingBC example alone accounts for 133.25 s of the eight-thread
total. The previous report's 23 cases took 16.0 s on eight threads at
`d5fd4466`. These separate runs span multiple solver changes, so the difference
cannot be attributed to #134 alone.

### 2026-12-15 · Constrained assembly and sparse Newmark updates on CPU

The local CI benchmark compared [PR #134](https://github.com/NathanaelRea/Strut/pull/134)
at `45ace13a` with its merge base `60dfa4ac` on a Ryzen 7 9800X3D.
MegaTall Model 1 ran 10 gravity and 30 transient steps with SparseSYM and
eight threads. The harness alternated binaries for 12 timed runs per build
after one warmup each.

| Change | Result | Status |
| --- | --- | --- |
| Walk precomputed reduced term pairs for constrained elements when each local DOF maps to distinct equations. Skip zero entries in the sparse Newmark mass terms, skip the empty Rayleigh link filter assembly, and swap the committed tangent buffer into place. | Median MegaTall analysis time 8.647 → 7.870 s (−9.0%, paired 95% CI −9.4% to −8.3%). The solver's total case timer fell from 9.645 to 8.861 s (−8.1%). Userspace instructions fell 5.2% and recorder outputs matched exactly. | kept |

The local CI suite used five alternating runs per binary on each of its
13 timed cases. None met the harness's significance threshold. The
geometric mean change in analysis time was −0.2% (95% CI −0.7% to +0.4%).
Recorder outputs matched on all 13 timed cases and 859 output-only cases.

For the [README](../README.md#performance), `run_benchmarks.py --engine strut --strut-single-thread --warmup 1 --repeat 3`
measured process wall time at `45ace13a` with all 371 recorders enabled.
The three runs took 25.587, 25.768 and 25.650 s on one thread (median 25.65 s)
and 9.247, 9.373 and 9.026 s on eight threads (median 9.25 s).
That revision of the README used the [December 6 OpenSees UmfPack result](#2026-12-06--opensees-with-umfpack-as-a-stronger-mega-tall-baseline).
The full report then used the original SparseSYM result.
Speedups use unrounded Strut times.

### 2026-12-14 · Irregular ProfileSPD solves and regional reaction recorders

Compared with Strut `60dfa4ac` on a Ryzen 7 9800X3D, Mojo 1.2.0, assertions
off. Each timing covers a fresh process from startup through recorder output.
After one warmup per binary, the binaries alternated which ran first in each
pair. Speedup divides the two median wall times. The same Tcl input ran in
both binaries, with the same thread count, solver, tolerances and recorders.

| Workload | Entry point | Threads | Pairs | Before | After | Speedup | Range of paired speedups |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bar, first free node retagged | Live CLI | 1 | 3 | 4.167 s | 0.256 s | 16.30× | 16.19–16.55× |
| Bar, first free node retagged | Staged Tcl | 1 | 5 | 4.369 s | 0.280 s | 15.63× | 11.78–16.85× |
| Bar, first free node retagged | Staged Tcl | 8 | 3 | 4.166 s | 0.239 s | 17.40× | 17.26–18.13× |
| Damped truss grid | Live CLI | 1 | 3 | 9.190 s | 0.915 s | 10.04× | 9.89–10.17× |
| Damped truss grid | Staged Tcl | 1 | 5 | 10.102 s | 0.844 s | 11.98× | 8.76–12.45× |
| Damped truss grid | Staged Tcl | 8 | 3 | 9.019 s | 0.872 s | 10.35× | 10.31–10.70× |
| Bar, original numbering | Staged Tcl | 1 | 5 | 0.231 s | 0.231 s | 1.00× | 0.96–1.02× |

**Why one node tag matters.** In the [axial wave](../benchmark/profile_spd/model/axial_wave.tcl)
model, changing the first free node's tag from 2 to 10002 moves its equation
to the end under Plain numbering. The bar, loading and time step stay the
same. The last column now reaches the first row. Trimming a suffix of columns
therefore still visits all 49,995,000 possible off-diagonal positions in
each of 400 backward solves, although only 19,997 positions are stored.

The symbolic pass counts these visits from the running minimum of the first
stored row, scanning columns from right to left. When more than half the
visits would miss, back substitution keeps a linked list of columns that
can still contribute. Each column enters once and drops out once at most.
Each stored entry, including a numerical zero, is subtracted in the same
ascending column order as before. The list costs one integer per equation.
A regular narrow band keeps the contiguous loop.

**Why recording three supports matters.** The [truss grid](../benchmark/region_reactions/model/truss_grid.tcl)
uses the connectivity of `truss_grid` in `scripts/python_benchmark_models.py`.
It has 15,840 free equations and 23,280 bars. The first 200 of 240 floors
have regional Rayleigh damping. Each of 40 Newmark steps records the roof
corner displacement and reactions including inertia at three supports.
The old recorder searched the override lists separately for each mass and
element, even for a short selection. The builder now indexes selected tags
while keeping recorder order. The recorder maps overrides to assembly
indices for the current sample and reuses the resolved factors when
evaluating each element force.

Both changes were kept. The one-thread staged runs were under variable
load. Their median phase times show where the time went. The bar's 400
linear solves fell from 4.138 s to 0.026 s with one factorization in both
builds. Grid input processing fell from 1.333 s to 0.145 s and analysis
from 8.530 s to 0.472 s. Both grid runs used 80 solves and two factorizations.
The live CLI gives a steadier estimate of the whole-process gain.

Every measured run produced byte-identical recorder files to the baseline.
Against OpenSees 3.8.0, the largest absolute error divided by the peak of
each output column was at most 1.15e-12 on the retagged bar and 7.31e-15
on the grid. Both models completed every step.

To reproduce from the repository root, save the release binary from
`60dfa4ac` as `$BASELINE` and build the candidate. Run the same commands for
both binaries and time the processes. Omit `--input-tcl` for the live CLI.

```sh
export STRUT_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p build/bench
sed 's/^set firstFree 2$/set firstFree 10002/' \
    benchmark/profile_spd/model/axial_wave.tcl > build/bench/retag.tcl
run=$(mktemp -d build/bench/run.XXXXXX)
for version in before after; do
    solver="$BASELINE"
    if [ "$version" = after ]; then solver=build/strut/strut; fi
    time "$solver" --input-tcl build/bench/retag.tcl --output "$run/bar-$version"
    time "$solver" --input-tcl benchmark/region_reactions/model/truss_grid.tcl \
        --output "$run/grid-$version"
done
for model in bar grid; do
    for file in "$run/$model-before/"*.out; do
        cmp "$file" "$run/$model-after/${file##*/}"
    done
done
```

### 2026-12-14 · ProfileSPD back substitution and recorder setup

Median process wall time with recorders, against Strut `50ed6f95` on a
Ryzen 7 9800X3D. Both builds use Mojo 1.2.0 with assertions off. Each pair
ran the same Tcl input in fresh processes, alternating which binary ran
first after one warmup per binary. Speedup divides the two wall medians.
All recorder files matched the baseline byte for byte.

| Change | Workload | Threads | Pairs | Before | After | Speedup | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Trim unreachable columns from the end of each ProfileSPD back-substitution row | [Axial wave](../benchmark/profile_spd/model/axial_wave.tcl), staged Tcl | 1 | 5 | 6.873 s | 0.239 s | 28.8× | kept |
| Same | Axial wave, positional Tcl CLI | 1 | 3 | 7.445 s | 0.251 s | 29.6× | kept |
| Same | Axial wave, staged Tcl | 8 | 3 | 7.749 s | 0.238 s | 32.5× | kept |
| Same | OpenSees Example 6.1, mesh refined from 10 × 4 to 120 × 48, staged Tcl | 1 | 3 | 29.428 s | 2.944 s | 10.0× | kept |
| Also skip impossible joint-center searches and index multi-element recorder selections | Static truss grid, 32 bays × 320 stories, one load step, displacements at all nodes and axial forces in all bars | 1 | 3 | 1.496 s | 0.506 s | 2.96× | kept |

For the wave model, Strut factors a tridiagonal system once and solves it 400 times.
For 10,000 equations, the old backward sweep checked 49,995,000 candidate
columns per solve for 9,999 off-diagonal entries. A column whose first
stored row lies below the current row cannot contribute again as the sweep
moves up. Trimming that suffix preserves the original ascending order of
the subtractions and still checks for gaps inside an irregular profile.
At one thread the 400 solves took 6.652 s before and 0.023 s after.
The slowest of the five paired wall speedups was 19.65×. Relative to
OpenSees 3.8.0, the maximum absolute difference divided by each recorder
column's peak was at most 1.15e-12 across all 400 steps.

The refined [Example 6.1](../tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts/Example6.1.tcl)
changes only `nx` and `ny`. It retains 10 gravity steps, 1,000 transient
steps and 1,001 displacement samples. The truss grid uses the topology and
loads of `truss_grid` in `scripts/python_benchmark_models.py`. Its Tcl input
processing fell from 1.070 s to 0.172 s. The new joint tag set rejects
misses cheaply. A hit falls back to the existing scan of the builder's
element list.

The solve change applies to the double-precision ProfileSPD path that
stores pivots directly. The separate soil LDLᵀ path already traverses
stored columns. In a one-thread baseline sample, factorization accounted
for 70% of cycles on the effective-stress slope and 66% on the centrifuge.
The mega-tall uses a different sparse solver.

To compare two release binaries on the wave benchmark, run the following
from the repository root. The comparison script reports best times. For
the medians above, time individual processes and alternate the order.

```sh
STRUT_THREADS=1 uv run scripts/ab_compare.py --baseline "$BASELINE" \
    --candidate build/strut/strut --cases benchmark/profile_spd/direct_tcl_case.json --repeat 3 --phases
```

### 2026-11-27 · Combined results

Baseline for the 2026-11-27 entries is `main` at b9419ca. Times are analysis time on a Ryzen 7 9800X3D (8 cores, 96 MB L3) unless stated. "1t" and "8t" are `STRUT_THREADS`.

The 2026-11-27 rows were measured one change at a time while another program held about 2.7 cores, so their absolute times run high. The table below is all of those changes together against the baseline, taken afterwards on a quiet machine with `scripts/ab_compare.py` (recorders on, best of 3). Use it for the size of the combined effect, and the rows for which change did what.

| Case | Baseline 1t | Now 1t | Baseline 8t | Now 8t |
| --- | ---: | ---: | ---: | ---: |
| Mega-tall, 40 steps | 65.4 s | 55.9 s | 28.6 s | 27.1 s |
| `ex8_genericframe3d_analyze_static_cycle` | 15.0 s | 12.0 s | 15.1 s | 3.61 s |
| `ex8_genericframe3d_analyze_static_push` | 7.06 s | 5.65 s | 7.05 s | 1.68 s |
| `total_stress_single` (soil column) | 9.20 s | 5.15 s | 9.20 s | 2.17 s |
| `ex7_frame3d_analyze_static_cycle` | 1.43 s | 1.20 s | 1.46 s | 0.29 s |
| `ex5_frame2d_analyze_static_cycle` | 1.07 s | 0.97 s | 1.07 s | 0.25 s |
| `ex5_frame2d_analyze_dynamic_sine_uniform` | 579 ms | 569 ms | 582 ms | 178 ms |
| `rc_frame3d_force_5x5x8` (synthetic) | 1.67 s | 1.22 s | 0.77 s | 0.54 s |
| `rc_frame3d_disp_pdelta_5x5x8` (synthetic) | 1.58 s | 1.29 s | 1.05 s | 0.83 s |
| `mrf_dynamic_concentrated` | 1.95 s | 1.28 s | 1.94 s | 1.28 s |
| `mrf_panel_zone_pushover` | 1.50 s | 1.39 s | 1.50 s | 1.40 s |
| `shear_frame_viscous_damper` | 647 ms | 523 ms | 649 ms | 522 ms |
| `laterally_loaded_pile_foundation` | 421 ms | 158 ms | 319 ms | 157 ms |
| `deep_foundation_subject_to_lateral_spreading` | 192 ms | 50 ms | 144 ms | 49 ms |
| `corotational02_06_test06_prism_geom01` | 384 ms | 47 ms | 381 ms | 47 ms |
| `corotational02_05_test05_prism_geom01` | 274 ms | 34 ms | 274 ms | 34 ms |
| `gallery_shellcircle_circle` | 243 ms | 54 ms | 240 ms | 51 ms |
| `one_dimensional_consolidation` | 339 ms | 331 ms | 337 ms | 180 ms |
| `gallery_hexaextrusion_hexa` | 571 ms | 562 ms | 512 ms | 509 ms |
| `opensees_ssp_brick_up` | 5.7 ms | 1.1 ms | 5.7 ms | 1.1 ms |

The mega-tall baseline here already has the model-build fix from the first row of the next table, and uses an input without the `RelativeNormDispIncr` fallback, which the baseline cannot run. 24 cases were compared and the table lists the larger ones. Recorder output is bit-identical to the baseline in 19 of them and differs by at most 1.1e-11 relative in the rest.

### Model build and start-up

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-11-27 | Reserve layered-shell concrete states once instead of `resize` per shell (`shell_cache.mojo`). The per-shell `resize` reallocated and copied every state 16,616 times. | Mega-tall model build 24 s → 0.44 s; whole run 89.6 s → 66.4 s (1t). | kept |
| 2026-11-27 | Solver core without Python: native timers, paths, JSON and file writes; Python initialised only if something needs it. | Solver start before reading input, basic truss: 37 ms → about 14 ms. `Py_Initialize` plus `import pathlib` had cost 35 ms per process. | kept |
| 2026-11-27 | Send the model to the solver over stdin instead of a temporary file. | Part of basic truss end to end 80 ms → 58.5 ms. | kept |
| 2026-11-27 | Lazy session for every `--input-tcl` script, so batch and interactive scripts share one path. | Not built: it would change when Tcl commands observe solver results. | rejected |
| 2026-11-29 | Embed Tcl 9 and submit the static truss model as typed `CaseInput` in the solver process. | Median end to end, Python → native: basic truss 39.89 → 6.67 ms, legacy example 2 39.53 → 6.68 ms, planar elastic truss 39.87 → 6.92 ms. OpenSees measured 6.90, 5.63, and 5.73 ms in the native pass. Bounds-checked build, 20 repeats and 3 warmups per engine. | kept |
| 2026-11-29 | Extend the native Tcl builder to mixed-DOF topology and elastic beams. | Median end-to-end times for native Strut / OpenSees were 7.120 / 6.065 ms on RCFrame3, 7.112 / 7.449 ms on regression RCFrame3, and 7.010 / 6.087 ms on the 2D corotational elastic beam. Bounds-checked build, 20 runs and 3 warmups, default Strut threads, OpenSees BLAS pinned to one thread. | kept |
| 2026-11-29 | Extend native batch Tcl to reconfigured analyses, retry chains, modal queries, staged recorders and domain updates. | Median end-to-end results for ten newly native cases are listed below. Bounds-checked build, 20 timed runs and three warmups per engine, default Strut threads, OpenSees BLAS pinned to one thread. | kept |

| Direct-Tcl case | Native Strut median (ms) | OpenSees median (ms) |
| --- | ---: | ---: |
| `strut_parity_analysis_algo_newton` | 10.895 | 10.060 |
| `strut_parity_analysis_secant_newton_transient` | 7.531 | 5.796 |
| `strut_parity_analysis_modal_damping_single_ratio` | 7.569 | 6.202 |
| `strut_parity_geo_initial_state_wrapper` | 118.435 | 122.122 |
| `strut_parity_geo_quadup_column` | 8.082 | 6.963 |
| `strut_parity_geo_beam_contact2d_slide` | 8.091 | 6.222 |
| `strut_shell_element_asdshellq4` | 7.582 | 7.132 |
| `opensees_example_ex9_analyze_moment_curvature_2d` | 11.896 | 6.542 |
| `opensees_source_verification_planar_truss_elastic_pp` | 7.561 | 5.994 |
| `strut_parity_elem_flat_slider_2d_uniform` | 11.520 | 8.849 |

The corpus check covers all 624 enabled direct-Tcl cases. It verifies typed
input digests for the 515 batch cases and executes the 109 interactive and
replay cases. OpenSees parity checks the recorder and query outputs.

### Interactive Tcl scripts (`analyze` in a loop, queries between analyses)

| Date | Change | Result (end to end) | Status |
| --- | --- | --- | --- |
| 2026-11-27 | Persistent solver session: one process keeps the model and committed state; the front end sends stages and queries over a pipe; a failed step returns -3 with the trial state reverted. Replaces replaying the whole history in a new process per `analyze`. | `opensees_source_example_4_1` 8.2 s → 0.35 s (OpenSees 0.23 s). | kept |
| 2026-11-27 | First session version: each command re-entered the analysis driver from the top. | One-step transient loops got slower, because every `analyze 1` rebuilt workspaces and refactored: `sdof_transient` 16.6 s → 24.3 s, `dynamic_shell` 5.7 s → 15.9 s (under load). | superseded by the next row |
| 2026-11-27 | Keep the driver alive: at the end of its step loop the driver asks the session for the next command while still inside its setup scope, and extends the loop when the command continues the same stage with the same settings. | `dynamic_shell` 7.6 s → 2.0 s (OpenSees 13.4 s); `sdof_transient` 17.6 s → 10.8 s (under load). | kept |
| 2026-11-27 | Skip rebuilding unchanged Tcl stages; compact binary request and reply for one-step calls. | `sdof_transient` screens 11.6 s → 8.7 s → 6.3 s. | kept |
| 2026-11-27 | One solver process for the whole script: `wipe` resets the domain in the running session; eigen-before-analyze sweeps use it too. | 72-model sweeps (`aisc25_3d`, `frame_0004_test_3d`) 2.9 s → 0.1 s (OpenSees 0.015 s). | kept |
| 2026-11-27 | HSConstraint and adaptive DisplacementControl inside the session. | `opensees_source_arc_length_02` 14.3 s → 1.8 s (OpenSees 3.5 s). | kept |
| 2026-11-29 | Run static Tcl loops through the typed in-process session. | Median wall time for standalone native Tcl / Python live runner / OpenSees was 6.929 / 46.539 / 5.906 ms for an elastic truss and 6.984 / 45.377 / 5.924 ms for an elastic beam. Each script ran three LoadControl steps with response queries. Bounds-checked binaries, 10 timed runs and 3 warmups. | standalone test driver |
| 2026-11-29 | Route interactive Tcl manifests through the native in-process session. | Median end-to-end time for native Strut / OpenSees was 169.542 / 213.853 ms for Example 4.1, 17.111 / 10.875 ms for the AISC25 wipe sweep, and 16.999 / 10.911 ms for the frame 0004 wipe sweep. Three Newmark cases ran in 8.057–8.456 / 5.954–6.376 ms. All ten cases used the native driver. Bounds-checked build, 10 repetitions and 3 warmups, OpenSees BLAS pinned to one thread. | kept |
| 2026-11-27 | In-process solver (shared library called from the Python front end) to remove the pipe. | Not built. Measured on `sdof_transient` (290,730 calls, 20 µs each): the solver request is 5 µs, of which pipe and scheduling are about 3 µs. Expected saving 3 to 4 µs per call. The rest is the Tcl script running through the Python handlers. | rejected |
| 2026-12-08 | Answer read-only live queries (`node`, `time`, `testIter`, `testNorm`, `numIter`, `numFact`) on the calling thread from the waiting driver's state instead of a round trip to the solver thread. The driver publishes that state before its reply wakes the caller and withdraws it before it runs again. `nodeDisp`, `nodeVel` and `nodeAccel` read one value or field without building the full nodal response. Re-issuing an unchanged `test` or `algorithm` keeps the driver. | Quiet paired `abtime` against `main` e5fbfa90, five rounds, 1t: `sdof_gallery` 6.27 → 5.15 s (1.21×, range 1.19–1.23), `sdof_verif` 6.26 → 5.16 s (1.21×, 1.20–1.24). The unpushed first version, which parked after its reply and read nodes through the full response, measured 1.11× (spike S07). Parking before the reply makes the parked state certain rather than likely; on this machine the worker almost always parked first anyway (voluntary context switches on `sdof_verif` within 1% either way). | kept |
| 2026-12-08 | Dispatch live commands by integer id from one command table, looked up when Tcl registers the command. `analyze`, `getTime` and one-value node queries skip the generic dispatch. Format replies with `strfromd`, checked with Tcl's parser, instead of evaluating `format`. Apply element load queries only before a command that may read them. Log live queries in ten slots instead of a string dictionary. | Quiet paired `abtime` against `main` a046af1d, five rounds, 1t: `sdof_gallery` 5.17 → 3.86 s (1.35×, range 1.31–1.37), `sdof_verif` 5.23 → 3.86 s (1.36×, 1.35–1.36); against `main` before the parked queries, 1.62× and 1.61× in the same rounds. `suite_small` 1.01× (1.00–1.02, three rounds). User instructions on `sdof_verif` 85.0 G → 61.7 G. | kept |

Open:

- Re-measure `sdof_transient` on the native session against pinned OpenSees.
- The native wipe sweeps (`aisc25_3d`, `frame_0004_test_3d`) measured about 17 ms against 11 ms in OpenSees.

The five historical byte differences are covered by OpenSees parity. Four
planar frame cases assemble beam mass for eigenanalysis. The rigid diaphragm
example reads the committed beam force from the session.


### Element state determination

The 2026-12-12 frame experiments used `scripts/ci_benchmark.py compare` against
`85900361` on one pinned Ryzen 7 9800X3D core, with two warmups and nine
alternating measurements per native binary. The five cases were the three
`rc2d` models, Ex5 uniform sine and Ex6 multiple-support earthquake. All
compared outputs matched. A separate 21-repeat comparison against the PR
base (`a4831ea2`) put the four force-beam cases 2.8–3.1% ahead of base.
With `STRUT_MOJO_ARCH=x86-64-v3` on the same machine, 15 repeats put the
four force-beam cases 0.6–1.1% ahead of base and P-Delta 2.6% behind.
P-Delta uses displacement beams and its instruction count changed by 0.02%.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-12 | Reuse 2D force-beam batch points and results across compatibility iterations. Keep accepted section deformations in the element state until an attempt succeeds. Removes 14 scratch lists. | Ex5 1t 273.3 → 261.7 ms, Ex6 98.1 → 94.7 ms. The four force-beam cases retired 2.5–3.4% fewer instructions on the native target and 1.8–2.3% fewer on x86-64-v3. | kept |
| 2026-12-12 | Outline homogeneous Steel02 and Concrete02 SIMD loops. | Ex5 1t 273.8 → 307.0 ms, 7.7% more instructions. | rejected, all five cases slower |
| 2026-12-12 | Use Int32 direction flags and unaligned-safe SIMD transfers for 2D Steel02. | Ex5 1t 272.7 → 276.7 ms despite 3.2% fewer instructions. | rejected, no timing gain |
| 2026-12-12 | Share one Concrete02 compression envelope evaluation between lanes setting new minima and lanes reloading. | Ex5 1t 272.5 → 280.2 ms, 2.1% slower across five cases. | rejected, extra work on common paths |
| 2026-12-12 | Remove dynamic alignment checks in shared contiguous Float64 SIMD loads and stores. | Ex5 1t 274.4 → 279.8 ms despite 5.7% fewer instructions. | rejected, 1.8% slower across five cases |
| 2026-12-09 | Evaluate the ConcreteS and rebar layers of all of a layered shell's Gauss points in 8-wide SIMD lanes (`sections/shell_layered_batch.mojo`, spike S10). Model build enables it for sections with only elastic, ConcreteS and non-thermal rebar layers. Compact Steel02 and Elastic rebar run in lanes masked by kind; other rebar keeps its scalar update, one lane at a time. Each lane performs the scalar operation sequence, and each point adds its layers in layer order, so results are bit for bit the same; a randomized test compares both paths at 1, 3, 4 and 9 points, on the native target and `x86-64-v3`. The 4-point kernel (MITC4, DKGQ, DKGT, NLDKGQ, NLDKGT), MITC9 and ASDShellT3 use it. | Quiet paired `abtime` against `main` 7165c7ef: mega-tall 31.45 → 28.27 s at 1t (1.113×, range 1.110–1.115, 2 rounds) and 10.57 → 10.57 s at 8t (1.000×, 0.997–1.003); layered-shell wall cases 35.1 → 24.8 ms (1.416×, 1.411–1.857) and 18.6 → 14.5 ms (1.283×, 1.246–1.284) at 1t, 7 rounds. Profile build, mega-tall at 1t: `shell_compute_us` 5.65 → 2.79 s over the same 1,345,896 shell calls; linear factor and solve unchanged. Byte-identical on all 950 output-writing cases at 1t and 8t, and on 976 cases of this tree at 1t. | kept |
| 2026-12-09 | Keep `PressureIndependMultiYield` stress and yield surfaces in 8-lane SIMD registers, with flat surface rows. Unroll the quad4 force and stiffness accumulation, and pass the PIMY trial strain in a register. The runtime-indexed `StaticTuple` loops had stalled on store forwarding. Each helper keeps its operation order, so results are bit for bit the same. | Quiet paired `abtime` against `main` 83abb2e1, 5 rounds: `soil` 3.345 → 1.689 s at 1t (1.989×, range 1.964–1.996) and 1.355 → 1.086 s at 8t (1.245×, 1.209–1.292). `rc_force` 0.999× and `ex7_push` 0.974× at 1t, both within noise (ranges 0.995–1.038 and 0.969–1.028). Byte-identical on all 950 output-writing cases at 1t and 8t. | kept |
| 2026-12-09 | NewtonLineSearch forms each trial state's tangent in the sweep that updates it (spike S01). In Newmark steps that run the accepted-state sweep, the sweep after each update, which tests the line search, also assembles the tangent for the next iteration. A line search move discards it, and the update after a move forms forces only. When NormDispIncr or MaxDispIncr passes on the correction, that sweep forms what the accepted state needs instead, with or without the tangent, and the accepted-state sweep does not run. One helper decides whether that sweep runs and whether it forms a tangent. `STRUT_FUSE_LINE_SEARCH_SWEEP=0` keeps the separate sweeps; profile builds count the transient sweeps by purpose. | Quiet paired `abtime` against `main` 83abb2e1: `mrf_dyn` 1.249 → 1.010 s at 1t (1.237×, range 1.220–1.264) and 1.256 → 1.014 s at 8t (1.237×, 1.212–1.246), 5 rounds; mega-tall 34.27 → 32.89 s at 1t (1.042×, 1.038–1.046), 2 rounds, and 1.015× at 8t, under the 2% bar. Transient element sweeps: `mrf_dyn` 175,290 → 105,123 and mega-tall 90 → 60, with the same iterations and factorizations. Byte-identical on all 950 output-writing cases at 1t and 8t, and on the 976 that include the cases added since. | kept |
| 2026-12-09 | Scatter each batch of element matrices on the calling thread while the pool computes the next batch, in sweeps longer than one batch: shells, 3D beam-columns, quads (with QuadUP and SSPbrickUP) and the continuum cache. One helper, `ordered_element_pipeline`, keeps two batches of results; the first batch uses work-balanced ranges and later batches hand out chunks from a counter, so the caller joins once its scatter is done. Each global entry still sums its element contributions in element order on one thread. 2D fiber frames compute their serial elements inside the scatter loop and are not converted. | Quiet paired `abtime` against `main` 83abb2e1: mega-tall 12.74 → 11.87 s at 8t (1.074×, range 1.068–1.080, 2 rounds); at 1t, where nothing pipelines, 0.988× (0.980–0.995) with user instructions equal within 0.04%, so code placement. `rc_force` has one batch per family and is unchanged (5 rounds). In the profile build at 8t the mega-tall's shell sweeps now wait on the scatter: 1.14 s of scatter per run, 99% of it overlapped. Byte-identical on all 950 output-writing cases and on this tree's 973 at 1t and 8t; peak RSS 3,722 → 3,724 MiB at 8t. | kept |
| 2026-12-09 | Store layered-shell rebar in a compact bank: plain Steel02 and Elastic PlateRebar layers keep their response and history in 192-byte points on the shell cache instead of 3,216-byte generic uniaxial states, committed and reverted in parallel once the bank is large. Other rebar keeps a generic state that the point indexes. Step bases restore plain uniaxial states and compact points by reverting them when their trial equalled their commit at the save, and copy only the rest. The transient driver's accepted-state refresh now counts compact rebar too: it had looked only at the uniaxial list, so a model whose rebar was all compact committed the previous iterate's rebar state (2e-11 on two shell cases). | Quiet paired `abtime` against `main` 9de4fc76, 2 rounds: mega-tall 39.78 → 34.57 s at 1t (1.151×, range 1.136–1.166) and 16.39 → 13.18 s at 8t (1.243×, 1.242–1.245); 1.124× and 1.199× over tag dispatch alone. Peak RSS about 5,330 → 3,620 MiB at 1t and 3,725 MiB at 8t. Byte-identical on all 950 output-writing cases and two new shell cases at 1t and 8t. | kept |
| 2026-12-09 | Commit and revert a plain Elastic, Steel01, Steel02, Concrete01 or Concrete02 uniaxial state by its material tag. The state is classified on its first commit or revert, when the history fields its material never writes must match bit for bit, and from then on copies only its own history instead of walking about 65 wrapper checks and 25 history fields. | Quiet paired `abtime` against `main` 9de4fc76, 2 rounds: mega-tall 39.78 → 38.85 s at 1t (1.024×, range 1.017–1.031) and 16.39 → 15.80 s at 8t (1.037×, 1.037–1.038). `rc_force` has no generic uniaxial states and is unchanged (1.002× at 1t, 1.009× at 8t, 5 rounds). Byte-identical on all 950 output-writing cases at 1t and 8t. | kept |
| 2026-12-09 | Skip Steel02's two Menegotto-Pinto powers when `\|epsrat\|**R` is below 2**-55. Then `1 + power` and its root are exactly 1 for any faithful pow, so the skipped result is bit-identical. The shortcut sits in the shared trial response, so the generic uniaxial state, the compact shell rebar bank and the 2D and 3D fiber SIMD kernels all get it. The SIMD kernel skips only when every kept lane qualifies. | Quiet paired `abtime` against `main` 83abb2e1, 5 rounds for `rc_disp` and `rc_force`, 2 for the mega-tall. 1t: mega-tall 34.12 → 33.01 s (1.034×, range 1.033–1.034); `rc_disp` 0.689 → 0.651 s (1.061×, 1.053–1.107); `rc_force` 0.754 → 0.705 s (1.070×, 1.060–1.082). 8t: mega-tall 13.06 → 12.77 s (1.023×, 1.016–1.030); `rc_disp` and `rc_force` within noise (1.009× and 1.032×). Byte-identical on all 950 output-writing cases at 1t and 8t. | kept |
| 2026-12-08 | Element recorders and live queries read stored force-beam state instead of re-running the element, as OpenSees `getResponse` does. | Quiet paired `abtime` against `34dd11dd`, five rounds. Ex8 pushover was 1.557× at 1t (2.947 → 1.888 s) and 1.573× at 8t (1.737 → 1.115 s). Ex7 pushover was 1.103× at 1t (0.088 → 0.080 s) and 1.142× at 8t (0.052 → 0.043 s). Ex8 correctors fell from 6,951 to 3,385, the count it already had with its Element recorders removed. | kept |
| 2026-11-27 | Thread sweeps by estimated work (integration points × fibers or layers) instead of element count. The old rule needed 64 elements, so Ex7/Ex8 (42 expensive elements) never threaded. | Ex8 pushover 7.35 s → 1.89 s (8t). | kept |
| 2026-11-27 | Compute-then-scatter threading for 2D fiber frames, quads, u-p elements and bricks. Scatter stays serial in element order, so results are bit-identical for any thread count. | Ex5 dynamic 0.60 s → 0.20 s; soil column `total_stress_single` 9.5 s → 2.7 s (8t) and 5.5 s (1t). | kept |
| 2026-11-27 | 3D local-to-global stiffness rotation as two block products over contiguous inline storage. The old version indexed tuples at run time. | It was 16% of Ex8 pushover and 46% of the laterally loaded pile; now 0.4%. Pile 449 ms → 165 ms, lateral spreading 203 ms → 52 ms (1t). | kept |
| 2026-11-27 | Concrete02 commit in 3D fiber sections by switching the active history bank instead of copying five arrays. | Synthetic 3D frame 1556 ms → 1292 ms (1t). | kept |
| 2026-11-27 | Unaligned SIMD loads and stores in the 3D fiber loops (removes a per-vector alignment branch); bulk copies for long disjoint ranges. | Ex8 pushover 5993 ms → 5842 ms (1t). | kept |
| 2026-11-27 | Small 3D batches: the first free worker claims the next element, instead of fixed ranges. | Ex8 pushover 2752 ms → 2424 ms (8t, under load, combined with the row above). | kept, isolated effect not measured |
| 2026-11-27 | Parallel scatter of element matrices for frame models. | Not built: ordered scatter is 3% of the synthetic 3D frame run at 1 and 8 threads. | rejected for frames; open for the mega-tall, see below |
| 2026-11-27 | Skip the global stiffness rotation in residual-only 3D sweeps. | Dropped: the rotation is 0.4% after the rewrite. | rejected |
| 2026-11-27 | Parallel copies of 2D fiber histories. | 1.7% slower on Ex5 and 0.9% slower on Ex6 at 1t. | rejected |
| 2026-11-28 | Unroll quad4 strain interpolation, extract the plane tangent by fixed indices, and assemble accepted transient trial states without a tangent when committed-stiffness damping and reaction recorders do not need it. | `total_stress_single` 1t tangent/residual sweeps 18,018/0 → 9,978/8,040. Final quiet median 5.538 s → 3.929 s. All 4,492 recorder files per pair matched byte for byte. | kept |
| 2026-11-28 | Retain the last trial response for each 2D and 3D fiber section with built-in constitutive kernels. Exact deformation keys apply only while its trial and committed histories are unchanged. | Full bounds-checked suite and zero-tolerance Ex7 cycle comparison passed. Ex5 and synthetic RC frame pass the first paired byte comparisons in the combined build. Isolated time unmeasured. | kept |
| 2026-11-28 | Reuse the serial 2D fiber worker’s element tangent and force buffers across elements and sweeps. | Combined Ex5 build, first locked 1t pair 626 → 339 ms at loads 9.22 and 7.65, with byte-identical recorders. Isolated time unmeasured. | kept |
| 2026-11-28 | Reconstruct 3D Concrete02 fiber strain from section deformation using its original arithmetic. | The 768-element synthetic frame removes about 32.6 MiB of Concrete02 strain storage at five points per element. First combined 1t pair 1.239 → 0.846 s at load 1.13–1.15, byte-identical, peak RSS 212,604 → 179,692 KiB. The biaxial history regression passed with bounds checks. Isolated time unmeasured. | kept |
| 2026-11-28 | Skip SIMD Steel02 reversal powers with zero isotropic hardening and the second power when its base is one and the exponent is finite. | Byte-identical Ex5 in the combined build and full bounds-checked suite passed. Isolated timing unmeasured. | kept |
| 2026-11-28 | ConcreteS reuses principal stresses when there is no compressive correction and skips the damage exponential when it cannot change the stress. | Full bounds-checked suite passed, including the ConcreteS material paths and mega-tall slices. Isolated timing unmeasured. | kept |
| 2026-11-29 | Reuse the accepted-state committed-stiffness Rayleigh tangent in the next Newton iteration. | The acceptance sweep forms the tangent before material commit, and the next iteration sees the new committed history. Equal displacement does not establish equivalent inputs. | rejected by state trace |
| 2026-11-29 | Skip the implicit Transformation reaction sweep by passing through the accepted internal force vector. | The nonlinear post-acceptance path already passes this vector. The linear path solves in reduced coordinates and still needs the full internal force for reactions. | already implemented for nonlinear acceptance |

Against `64cc5a7`, the combined build reduced median one-thread analysis time on Ex5 from 0.554 s to 0.331 s (1.67x), on the synthetic 3D RC frame from 1.217 s to 0.883 s (1.38x), on Ex8 from 5.181 s to 3.265 s (1.59x), on `total_stress_single` from 5.538 s to 3.929 s (1.41x), and on the mega-tall slice from 0.865 s to 0.777 s (1.11x). Each result comes from three quiet pairs. Recorder files matched in every pair, and one-minute loads ranged from 0.50 to 1.19.

One-thread validation matched 18,409 recorder files over 278 case entries, including seven mega-tall slices. The static-input A/B check used zero relative and absolute tolerance, and cases needing Tcl replay or generated inputs matched through their regular entry points. The five smaller benchmark cases also matched byte for byte at 2, 4, and 8 threads.

On the 40-step mega-tall, instrumented sweep phases took 16.17 s → 14.62 s (1.11x, median of two pairs, load 1.13–3.33). Both builds made 81 tangent sweeps and 10 residual sweeps and produced the same 371 recorder files. Frame tangent work took 5.12 s → 3.94 s. Shell tangent work still took 6.57 s on the candidate.

The November 27 3D fiber sweep stopped scaling at 4 threads. On the 768-element synthetic frame, tangent compute took 1024 / 576 / 400 / 386 ms at 1 / 2 / 4 / 8 threads. The fiber state it touched was 183 MB against 96 MB of L3. Using a quarter of the concrete fibers gave 4.8x scaling on 8 threads. Workers were busy (83% of region wall time) and dispatch took microseconds, which pointed to memory traffic.

On November 29, the 768-element frame's tangent compute took 378 → 347 ms (1.09x) from 4 to 8 threads on the baseline and 263 → 234 ms (1.12x) on the combined candidate. These are medians of three quiet pairs per thread count at loads of 0.70–1.28. The candidate was 1.48x faster than the baseline at 8 threads. All recorder outputs matched.

Open:

- The Concrete02 3D strain arrays are now stored as section deformation. Material parameter tables and separation of hot and cold history fields remain open.
- Steel02's Menegotto-Pinto powers (`simd_exp` and `simd_log`, 19% of the Ex8 pushover baseline at 1t) still run when any SIMD lane needs them after the exact shortcuts.
- The 2D force-based frame baseline allocated 11 times per element evaluation (693 per step on Ex5). Warm serial evaluations now reuse the output buffers. The remaining allocation rate is unmeasured.

### Per-step overhead on small models

| Date | Change | Result (1t) | Status |
| --- | --- | --- | --- |
| 2026-11-27 | Native `perf_counter_ns` and native progress writes in the four analysis drivers, replacing calls through Python. | Part of every row below. | kept |
| 2026-11-27 | Reuse displacement, force, rollback and Krylov storage across steps; fixed-size storage for link orientation, transforms and DOF gathers; skip the tangent scatter in force-only link sweeps. | `mrf_pushover_concentrated` 142 ms → 76 ms; allocator calls per step 1,197 → 119. `mrf_dynamic_concentrated` 1.13 s → 0.64 s. | kept |
| 2026-11-27 | Corotational 3D response: one trial frame, one Jacobian, geometric stiffness reusing the projection blocks, inline storage. | `corotational02_05_test05_prism_geom01` 311 ms → 38 ms. Results differ by at most 2.1e-14 from changed multiply-add contraction. | kept |
| 2026-11-27 | Unsymmetric sparse LU with a symbolic analysis per pattern and no allocation per factorization, replacing a list-of-rows elimination that allocated about 6,450 times per factorization. Falls back to the old elimination when numeric fill exceeds the fixed allowance. | Test06 corotational 151 ms → 50 ms; `gallery_shellcircle_circle` 253 ms → 66 ms. | kept |
| 2026-11-27 | Pointer-and-length entry on `ElementMatrixSink`, so link, zero-length and MVLEM tangents come from stack storage. | Link allocations per step on `mrf_pushover_concentrated` 45 → 0. Recorder files byte-identical. | kept |
| 2026-11-27 | SSPbrickUP tangent in reused storage, four columns at a time, same summation order. | `opensees_ssp_brick_up` 6.8 ms → 1.2 ms. | kept |
| 2026-11-27 | PySimple1: cache the near-field reference power, simplify a drag exponent of one. | No measurable change in the kernel (1,238 → 1,250 samples). | kept, no gain |
| 2026-11-27 | LU workspace as eager fields of the solver backend struct. | Slowed an unrelated 5 ms BandGeneral cantilever by 6%, from the changed field layout. Fixed by restoring the field offsets and creating the workspace on first use. | reverted |
| 2026-11-28 | Measure the effect of the Broyden parity fix in `b36baca`, which applies secant corrections before displacement-control projection and reforms the tangent after the configured number of corrections. | Compared `22df51a` with the BFGS branch on identical Broyden inputs. `strut_parity_analysis_algo_broyden` took 5.08 → 5.86 ms with 615 → 803 nonlinear iterations and 240 factorizations in both builds. `strut_parity_analysis_algo_broyden_count_one` took 4.53 → 5.61 ms with 507 → 730 iterations and 507 → 434 factorizations. The original Tcl parser's implicit count of 8 took 5.15 ms and 615 iterations on `22df51a`. Timings are medians of 60 alternating 1t runs on one pinned CPU under load, with profiling disabled. Iterations and factorizations come from separate profile runs. Time per iteration fell on both inputs. | kept |
| 2026-11-28 | Reuse the factorized reference-load solution and Broyden history buffers during displacement control. Apply the projection once, after each secant correction. | `strut_parity_analysis_algo_broyden` 5.64 → 5.54 ms and `strut_parity_analysis_algo_broyden_count_one` 5.14 → 5.12 ms against `9b9fca6`. Median of 60 alternating 1t runs on one pinned CPU under load. All 12 recorder files are byte-identical. Timings overlap the BFGS build with the original Broyden loop (5.51 and 5.08 ms), so the gain from avoiding a triangular solve and allocations per correction is below measurement noise on these cases. | kept |
| 2026-11-28 | Write Float64 recorder rows through a bounded stack buffer, using the same formatter. Append whole chunks to the recorder string. | 500,000-row microbenchmark 346.2 → 126.1 ms at 1t, under load. Bounds-checked writer matches `String(Float64)` for more than one million generated values. Moment-frame string reallocations 1,183,582 → 853 with all recorder changes. | kept |
| 2026-11-28 | Resolve active transient recorder indices once per stage, skip unsampled steps, write selected element DOFs directly, and reuse the nodal row buffer. | Soil recorder cadence no longer scans all entries when the next sample is in the future. Moment-frame row-copy allocation site 943,650 calls → 0. Zero-tolerance A/B and file bytes agree on the soil column and moment frame. | kept |
| 2026-11-28 | Reuse current raw internal forces for compatible reaction recorders, current Bilin hinge responses and elastic PDelta end forces. Return PDelta force scratch in a fixed-width array. | Final moment-frame allocation count across these recorder changes 258.17 → 50.13 per committed step at 1t. The old PDelta force scratch site made 1,227,746 allocations and disappeared from the native assembly path. Four cases passed a bounds-checked byte comparison. | kept |
| 2026-11-28 | Recorder changes together against `64cc5a7`. | Three alternating 1t pairs. `mrf_dynamic_concentrated` median 1.266 → 0.766 s (−39.5%, load 1.99–2.15). `total_stress_single` 5.531 → 4.938 s (−10.7%, load 1.69–2.06). All 4,527 recorder files byte-identical. | kept |
| 2026-11-28 | Relink both recorder binaries with 0, 16, 32 and 48 bytes of text padding to check small-case timing flags. | At 1t, plane strain, source Examples 6.1 and 7.1, Ex5 dynamic and shell circle all switched the sign of their before-and-after timing gap across placements. No sub-10% gain or slowdown is attributed to the change on these cases. | kept |
| 2026-12-08 | Accept OpenSees 3.8.0's `ModifiedNewton -factoronce` option and retain its formed tangent across analysis steps. | `strut_parity_analysis_modified_newton_factoronce` uses 1 numeric factorization at 1t with the flag and 3 without it, counted at the solver entry point in the release binary. | kept |
| 2026-12-09 | Evaluate ASDCoupledHinge3D expressions in one Tcl interpreter per domain (and per section tester), created at the first expression and deleted with its owner, instead of a new parent and safe child per evaluation. Expressions with `[`, `rand` or `srand` still get a new pair. Memoize the batch `analyze` retry probe: the retry branch per call site, and each branch walk whose substituted text has no `$` or backslash. | Quiet paired `abtime` against `main` f6c5278f, eight rounds, 1t: `strut_parity_geo_asd_coupled_hinge` 0.214 → 0.015 s (14.7×, range 12.9–14.9), `opensees_example_rc_frame_earthquake` 0.322 → 0.273 s (1.18×, 1.17–1.20). The hinge case creates 7 interpreter pairs instead of 486 for the same 486 expressions. One pair per commit (spike S15) measured 4.3× on the hinge case. | kept |

Open:

- `mrf_panel_zone_pushover` is 1.32 s against 1.05 s in OpenSees with one BLAS thread. `mrf_pushover_distributed` is 89 ms against 43 ms, and `mrf_pushover_concentrated` 71 ms against 51 ms.
- Remaining per-step allocations: `assemble_internal_forces_typed_soa` residual and local storage, `add_uniform_excitation_load`, the coupled Krylov QR helper, and deep copies of Parallel-material child states on rollback.
- `corotational02_05_test05_prism_linear` barely moved and is 6.2 ms against 3.7 ms in OpenSees: its transformation is on the linear element path, which the corotational rewrite did not touch.

### Sparse factorization and large models

Reference workload: the 40-step mega-tall (155,130 equations after constraints, 40 factorizations of about 100 GFlop each, largest front 3,252).

The full record (10 gravity and 2,000 transient steps) completes in Strut: 2,202 s of analysis at 8t with recorders on, 4.0 GB peak resident, measured 2026-11-27. That is 1.1 s per step against 0.65 s per step over the 40-step input, so the short input understates the cost of the later steps. OpenSees has not been run on the full record; at its 40-step rate of 21 s per step it would need about 12 hours.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-11-27 | AMD with the highest-degree hubs deferred (six vertices of degree 1,304 on the mega-tall), chosen only when predicted flops drop at least 15% and fill does not grow. | Predicted flops −18.7%, fill −7.3%. Mega-tall 64.8 s → 58.8 s (1t), 26.35 s → 26.27 s (8t), results equal to 4.5e-13. `gallery_hexaextrusion_hexa` looked 3 to 5% slower at 4 and 8 threads under load; on a quiet machine it is 509 ms against 512 ms at 8t. | kept |
| 2026-11-27 | Nested dissection (breadth-first-layer separators, AMD constrained to order interiors before separators), same selection rule, tried only above 8,192 equations and 50 M flops. | Shell wall 40×60: flops −26%, fill −8%, selected. Mega-tall: flops +8%, fill +14%, not selected. 3D frame 8×8×18: flops +1%, not selected. | kept as a guarded trial |
| 2026-11-27 | Project an unconstrained global AMD order into separator groups. | 171.5 GFlop on the mega-tall against 100.3 for AMD. | rejected |
| 2026-11-27 | Wide-front updates cut into columns, with a larger subtree work budget. | 915 / 531 / 342 / 338 ms against 921 / 537 / 350 / 329 ms at 1 / 2 / 4 / 8 threads (under load). | reverted, no repeatable gain |
| 2026-11-27 | Cache tile height 128. | 972 / 556 / 354 / 351 ms (under load). | reverted |
| 2026-11-27 | Taller SIMD microtile. | 984 / 575 / 389 / 370 ms (under load). | reverted |
| 2026-11-27 | Parallel row-scale pass. | Saved 2 ms of a 330 ms factorization. | reverted |
| 2026-11-27 | `RelativeNormDispIncr` convergence test. Not a speed-up: the mega-tall's fallback chain names it, and the run aborted at the transient stage without it. | Mega-tall 40-step input runs again. | kept |
| 2026-12-06 | An `LD_PRELOAD` shim that calls `madvise(MADV_HUGEPAGE)` on every large allocation. The kernel's transparent huge pages are in `madvise` mode, so solver arrays otherwise sit on 4 KiB pages. | Mega-tall dTLB misses −98%, wall time about −10%. | replaced by the row below |
| 2026-12-06 | `solver/huge_pages.mojo`: Linux-only `madvise(MADV_HUGEPAGE)` on the 2 MiB-aligned interior of persistent buffers of 4 MiB or more, before first touch: LDLᵀ factor and symbolic arrays, sparse pattern and value arrays, scatter slot maps, fiber and shell state pools, Lanczos basis, banded and profile storage. A no-op elsewhere. A 2 MiB threshold matched 4 MiB; 8 MiB was slower on medium models. The helper's `resize` must keep `List.resize`'s doubling: an exact reserve reallocated 2D fiber state once per element (582 copies against 112 on a 28-element frame). | Medians against `f1d5b19b`, 8t, 4 interleaved rounds under load (load 9 to 13), from `perf stat` and `/usr/bin/time`. Mega-tall 20 steps: dTLB misses 126 M → 27 M (−79%), page faults −65%, peak RSS 5,448 → 5,335 MB, wall 16.6 → 16.3 s (paired rounds too noisy to call). `rc3d_8x8x12_rd`: dTLB −78%, faults −84%, wall 2.29 → 2.14 s, analysis −1 to −5% in every round. Shell wall 40×60: dTLB −73%, faults −52%, analysis 115 → 92 ms. `rc_frame2d` 3×4: no buffer reaches the threshold; faults and RSS equal, time within noise over 15 rounds. All recorder outputs bit-identical. | kept |
| 2026-12-08 | Production port of the huge-page buffers onto `e5fbfa90`, with the Linux-only capacity probe in `reserve_huge` (no `madvise` call elsewhere). Check the kernel mode in `/sys/kernel/mm/transparent_hugepage/enabled`: the gain needs `madvise` or `always`. | Mega-tall 40 steps, quiet `abtime`, paired, 2 rounds, against `e5fbfa90`: 1 thread 40.20 → 39.21 s (1.025×, range 1.022–1.029); 8 threads 18.32 → 17.46 s (1.049×, range 1.049–1.050). `perf stat`, 8 threads: dTLB-load-misses 234 M → 44 M (−81%), page faults 1.82 M → 0.70 M (−61%). Peak RSS, `/usr/bin/time -v`, two runs each: 5,444 → 5,363 MiB. Parity IDENTICAL 950 at 1 and 8 threads. | kept |
| 2026-12-08 | Supernodal LDLT: schedule fronts by their etree dependencies in a DAG with per-front lane counts, process single-RHS solves in 4-column chunks, add a multi-RHS `solve_block` for block Lanczos, pack blocked update columns, and split panel zeroing and scatter across column slices. Every factor entry keeps its operation order, so output does not depend on thread count. | Quiet paired `abtime` against `e5fbfa90`, megatall 2 rounds: 1t 40.23 → 39.76 s (1.012×, range 1.009–1.014), 8t 18.22 → 16.85 s (1.081×, range 1.078–1.084). `rc_force` 5 rounds: 1t 1.003× (0.994–1.032), 8t 1.024× (1.011–1.061). Parity IDENTICAL 950 at 1 and 8 threads. Rechecked after the review fixes (atomic slot priority, traced block solves) and the merge of `dab70154`: megatall 8t, 2 rounds, 17.77 → 16.07 s (1.106×, range 1.105–1.107) against `dab70154`, and 1.001× (0.998–1.003) against the head before the fixes. | kept |

Known limit: the mega-tall stops scaling at 4 threads. The 40-step run takes 55.7 / 36.9 / 28.3 / 26.0 s at 1 / 2 / 4 / 8 threads on a quiet machine, and the fewer flops from the new ordering save 9.6 s at one thread and 1.5 s at eight. Factorization of its pattern took 921 / 537 / 350 / 329 ms at 1 / 2 / 4 / 8 threads (under load), and 98% of the modelled work is in 163 wide upper fronts.

Open, in the order they should be done. Items 1 and 2 were answered on 2026-12-02; see [Ordering, factorization slices, assembly and fiber state](#ordering-factorization-slices-assembly-and-fiber-state-on-c7a3df51).

1. A wall-clock phase table for the mega-tall. Done at 8 threads: factorization 37%, stiffness assembly 14%, the nonlinear solve outside factorization 14%.
2. Whether wide fronts are bound by memory bandwidth. They are not: the hardware delivers about 900 GFlop/s across 8 cores and the factorization reached 254. The loss is per-thread setup work, described in that section.
3. Parallel scatter and effective-matrix loading that keeps each slot's summation order. Still open; the effective matrix is now formed in one vectorised pass, and since 2026-12-09 the element scatter overlaps the next batch's compute (see [Element state determination](#element-state-determination)), but each scatter still runs on one thread.
4. Subtree-parallel triangular solves. The backward pass runs over the factorization DAG since 2026-12-09 (see the speed-up prototypes table). The forward pass is still serial: running it in parallel would reorder the scatter-adds into rows that several panels share.

Not tried: mixed-precision factorization with refinement; a GPU backend (in progress in a separate pull request). Reusing a factorization when the assembled matrix is bitwise unchanged shipped on 2026-12-09 (see the speed-up prototypes table); it does nothing for the mega-tall, whose matrix changes at every factorization.

### Eigenvalue analysis

`eigen` used to assemble a dense stiffness over every DOF, factor it densely and run Jacobi on the full reduced matrix, whatever number of modes was asked for. That is cubic in the number of free DOFs: `eigen 10` on a 3D elastic frame took 69 s at 1,350 free DOFs and 475 s at 2,592, and ran out of memory near 20,000.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-01 | Partial eigensolver for `eigen` and for modal damping (`solver/sparse_eigen.mojo`): block Lanczos on `K^-1 M` with the sparse LDLT factor, full reorthogonalization, thick restart, and a count of the eigenvalues below the last one (negative pivots of `K - sigma M`) when more than 16 modes are asked for. Used from 64 free DOFs up when at most a quarter of the modes are requested. | Table below. `eigen()` in `doc_3dframe_rendering` (378 free DOFs, 7 modes) 346 → 2.5 ms at 1t, OpenSeesPy 3.4 ms; its wall time 425 → 82 ms against 146 ms. E2E at 1t: `opensees_source_verification_eigen_frame_extra` 1.91 → 0.107 s (OpenSees 0.146 s), `gallery_validation_frame_legacy_eigenframe_extra` 1.18 → 0.099 s (OpenSees 0.096 s). | kept |
| 2026-12-01 | Assemble the reduced stiffness and mass for `eigen` over the sparse pattern, with the assembler the static and transient analyses use, instead of dense matrices over all DOFs. | 9,720 free DOFs: 3.0 s (under load) → 0.57 s. 21,780 free DOFs: killed for memory → 1.57 s inside an 8 GB limit. | kept |

Wall time of the whole process for a generated 3D elastic frame (lumped mass, `eigen 10`, a recorder for all ten mode shapes), at 1t with the 1-minute load between 1 and 2, best of 3. "Before" is the same binary with `STRUT_EIGEN_SOLVER=dense`, run once. Eight threads change the new times by less than 3%.

| Free DOFs | Before | Now | OpenSees | Before / now |
| ---: | ---: | ---: | ---: | ---: |
| 216 | 0.137 s | 0.019 s | not run | 7x |
| 576 | 1.85 s | 0.035 s | 0.010 s | 53x |
| 1,350 | 68.9 s | 0.069 s | 0.019 s | 998x |
| 2,592 | 475 s | 0.13 s | 0.038 s | 3,500x |
| 4,704 | not run | 0.24 s | 0.091 s | |
| 9,720 | not run | 0.57 s | 0.39 s | |
| 21,780 | out of memory | 1.57 s | 2.03 s | |

Eigenvalues agree with the dense solver to 6.4e-13 relative and mode shapes to 4.4e-13 once signs are aligned. Against OpenSees the eigenvalues agree to between 1.6e-13 (2,592 DOFs) and 2.2e-11 (21,780 DOFs), and the mode shapes to 1.9e-7, which is the six digits its recorder prints. The sign of each mode differs between the dense solver, the new one and ARPACK, as it already did between the first and the last.

How it was checked: a temporary build compared the sparse-assembled matrices with the dense ones entry by entry on every `eigen` call in the test suite (76 calls, 27 model configurations, 21 with transformation constraints) and on nonlinear fiber frames with rigid diaphragms after a gravity analysis. Stiffness differed by at most 2.7e-15 of its largest entry and mass not at all. `STRUT_MOJO_ASSERT=safe uv run run_tests.py` passes (694 unit and JSON tests, 736 parity tests, 21 skips, 18 expected failures). With `STRUT_EIGEN_SOLVER=sparse` forced on every model with at least four times as many free DOFs as modes, the only change is that the strict expected failure `doc_example1b` passes.

Limits:

- Models below 64 free DOFs keep the dense solver, so results captured with its mode-shape signs do not move. So do requests for more than a quarter of the modes, `eigen -standard`, and 2D models where the small mass given to massless DOFs puts a requested mode more than 1e9 above the first.
- The sparse assembly is used only when every element is one of the types compared above: elastic, force-based and displacement-based beam-columns in 2D and 3D, truss, zeroLength, FourNodeQuad and shells. Any other element type keeps the dense assembly and the dense solver. Extending the list needs the same entry-by-entry comparison for the new type.
- The dense assembly for `eigen` reads the last converged tangent of a force-based 3D fiber beam-column instead of updating the element. The native assembly now takes the same option, and `eigen` sets it.

Open:

- Below about 5,000 DOFs OpenSees is still 2.5 to 3.5 times faster on the whole process. Not profiled; process start and model build are part of both numbers.
- `run_static_linear` with transformation constraints still assembles and collapses a dense stiffness over all DOFs.
- Not fixed, found while testing, and the same with the dense solver: a `dispBeamColumn` 3D fiber frame with `eleLoad -beamUniform` fails its static gravity analysis in Strut (`analyze` returns -3 and the displacements stay zero) where OpenSees converges. A strongly cracked `forceBeamColumn` 3D frame aborts the Strut process with "element compatibility did not converge" where OpenSees reports the same failure, returns -3 from `analyze` and carries on.

### Mojo 1.2 follow-ups

Measured 2026-11-28 against the Mojo 1.2.0 build of d6b1cf5. Every speed claim held at code shifts of 0, 16, 32 and 48 bytes (see "Code placement" above). "Bit-identical" means every recorder file compared byte for byte.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-11-28 | BandGeneral solve and unpivoted factorization over contiguous band rows, instead of `_band_general_slot` plus a bounds branch per element. Same summation order. | `opensees_source_dynamic_shell` 498 → 388 ms, bit-identical. Its spread across code shifts fell from 15% to 6%. | kept |
| 2026-11-28 | Forward substitution in column form over packed lower multipliers, so independent rows update together. Paired CSR rows in the linear transient residual. BandSPD and ProfileSPD offsets hoisted out of the inner loops. | Dynamic shell 388 → 332 ms, bit-identical on 116 comparisons. | kept |
| 2026-11-28 | Back-substitution in column form, in the descending order of reference LAPACK `dtbsv`, which OpenSees BandGeneral reaches through `dgbtrs`. | Dynamic shell 332 → 258 ms. Byte-identical on 106 of 116 comparisons, at most 4.3e-11 relative. Against OpenSees, dynamic shell mean difference 3.18e-13 → 3.09e-13. | kept |
| 2026-11-28 | Modal eigen dense products, Cholesky, triangular inverse and Jacobi with independent outputs in SIMD lanes; each sum keeps its order. | Eigen frames 16.8 → 3.6 ms (4.5–4.7x), bit-identical. Ex8 dynamic cases 1.4–1.7x from their eigen-based damping. | kept |
| 2026-11-28 | Explicit `fma` in the `simd_log` and `simd_exp` Horner polynomials, under global `contract=off`. | About 13% on the 8-wide kernels; Ex5, Ex7 and Ex8 fiber frames 2–2.4% faster at 1t. Ex6 static push byte-identical. | kept |
| 2026-11-28 | Global `--fp-mode contract=fast`. | Suite wash (1.00x): fiber frames up to 1.21x, eigen 0.63x, solves and shells 0.89–0.97x. Serial `sum += a*b` loops get twice as slow, because on Zen 5 a dependent add takes 2 cycles and an FMA 4. | rejected |
| 2026-11-28 | Explicit `fma` in the Steel02 and Concrete02 updates. | Ex6 static push moved from 7.5e-6 to 1.7e-2 of OpenSees (3.1e-3 with Steel02 alone). A one-ULP stress change switches its load path, so the reported 15–17% Ex6 speed-up was a different path, not faster arithmetic. The parity suite did not catch it. | rejected |
| 2026-11-28 | Concrete02 SIMD reload: apply the `sigmin` clamp before testing `sigmax`, as the scalar path and OpenSees `Concrete02::setTrialStrain` do. | Correctness fix for the case where both clamps fire; Ex6 byte-identical. | kept |
| 2026-11-28 | Faster scalar `pow_nonneg` (28 ns per call vs 6.2 ns for libm, from width-1 `select` chains). Width-2 broadcast is bit-identical and 1.9x faster per call. | No case gained more than 3% even with libm `pow` (viscous damper). | rejected, not worth it |
| 2026-11-28 | `@inline(.always)` on `quad4_plane_tangent`. | `total_stress_single` 1t 5,518 → 5,417 ms at every shift; nothing else moved. | open (not merged) |

All of the kept rows together against d6b1cf5, with `scripts/ab_compare.py` (repeat 3, 271 cases, mega-tall excluded): total analysis 20.90 s → 19.23 s (1.09x). The four DIFF cases are the path-sensitive static cycles and pushes (Ex5, Ex7 and Ex8 cycle, Ex8 push), which change on any rounding difference. The worst slowdowns at shift 0 (hexa mesh 0.94x, pinched cylinders 0.94–0.96x) overlap the baseline at four shifts.

### Benchmark harness

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-11-27 | OpenSees runs the same staged script the parity suite uses, for every direct-Tcl case. The harness had its own older compatibility layer and sometimes timed generated Tcl. | Valid comparisons 210 → 233 of 235 non-interactive cases, including all of Ex7/Ex8. The other two are the Ex9c sections above. | kept |
| 2026-11-27 | Time the `analyze` and `eigen` calls themselves, instead of inserting Tcl statements around source lines. | Removes broken syntax, double counting and missed nested commands. | kept |
| 2026-11-27 | `--e2e`: wall time from the Tcl script to results for both engines, including live cases. | 33 interactive cases are measured for the first time. | kept |
| 2026-11-27 | Pin OpenSees to one BLAS and OpenMP thread, and record it in `metadata.json` and the Markdown header. | See "Measuring" above. | kept |

### Element sweeps and recorders on `5c6fc05`

The baseline is the unmodified Mojo 1.2.0 CPU build of `5c6fc05`. The combined build applies both performance branches to that revision.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-11-29 | Unroll quad4 strain interpolation and plane tangent extraction. Use a force-only accepted-state sweep in default Newmark soil analyses without bearings, reaction output or committed-stiffness damping. | Soil tangent / force-only sweeps changed from 18,018 / 0 to 9,978 / 8,040 at one thread. All 4,492 recorder files matched byte for byte. | kept |
| 2026-11-29 | Reuse bit-identical 2D and 3D fiber trials until commit or revert. | Bounds-checked builds recompute the force and tangent on each cache hit. | kept |
| 2026-11-29 | Reuse the serial 2D fiber force and matrix buffers while retaining parallel worker state and failure propagation. | Ex5 recorder files matched at one and eight threads. | kept |
| 2026-11-29 | Store 3D Concrete02 strain history as section deformation and keep the previous trial stress and tangent for near-zero increments. | The synthetic RC frame and 3D parity cases matched the baseline bytes. | kept |
| 2026-11-29 | Skip Steel02 powers when zero isotropic hardening or a unit second base gives an exact result. | Ex5, Ex8 and the synthetic RC frame matched the baseline bytes. | kept |
| 2026-11-29 | Reuse ConcreteS principal stresses and skip damage evaluation when it leaves stress unchanged. | ConcreteS and the seven mega-tall slices matched the baseline bytes. | kept |
| 2026-11-29 | Format recorder rows in a bounded stack buffer, including contact force rows. | The bounds-checked formatter test compares more than one million Float64 bit patterns with the former formatting path. | kept |
| 2026-11-29 | Plan active transient recorders once per stage, skip dispatch before the earliest deadline, and emit selected DOFs directly. | Recorder histories matched, including the soil column's 4,492 files. | kept |
| 2026-11-29 | Reuse compatible Newmark reaction probes and Bilin hinge responses and retain elastic P-Delta end forces in stack-width storage. | Across the combined changes, the moment frame made 275.18 → 63.12 Mojo aligned allocations per committed step at one thread. All 35 recorder files matched. | kept |
| 2026-11-29 | Publish committed recorder rows on demand in live Tcl sessions. | Tests read the committed prefix across failed and retried steps and read explicit static `record` samples from an open channel. | kept |
| 2026-11-29 | Apply the accepted-state force-only shortcut outside the default Newmark soil path. | The rebase keeps tangent assembly for other integrators, bearings and frame-only stages. Reaction probe reuse also excludes damped Elastic materials and uses main's nonlinear shell reaction handling. | broader routing dropped |
| 2026-11-29 | Combine the element-sweep and recorder changes on `5c6fc05`. | Strut-to-Strut validation matched across 432 current cases, including seven tower slices and all 107 cases added in #25, plus 32 additional cases from the previous performance branches. | kept |

The work counts use the release executables at one thread. An allocator interposer counted calls to the Mojo aligned allocator over all 34,960 moment-frame steps. Debugger breakpoints counted entries into the tangent and force-only assembly specializations on the soil column.

The solver-ready inputs passed A/B at zero relative and absolute tolerance. The 33 cases requiring native Tcl replay matched through that entry point. The two disabled Ex5 and Ex8 OpenSees comparisons reproduced their documented discrepancies in the pinned baseline. The bounds-checked candidate and baseline produced the same 40 recorder files for those two cases.

The timing table uses analysis seconds with recorders enabled. Each cell reports the median and minimum of samples taken alone on an idle machine. The six shorter workloads use three alternating pairs.

| Workload | Threads | Baseline (s) | Combined (s) | Median ratio | 1-minute load |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ex5 dynamic | 1 | 0.239 / 0.229 | 0.156 / 0.130 | 1.53× | 0.64–1.12 |
| Ex8 pushover | 1 | 4.226 / 4.203 | 3.064 / 3.046 | 1.38× | 0.56–1.15 |
| Soil column | 1 | 5.584 / 5.559 | 3.316 / 3.285 | 1.68× | 0.75–1.25 |
| Synthetic 3D fiber frame | 1 | 1.209 / 1.187 | 0.879 / 0.873 | 1.38× | 0.58–0.91 |
| Moment frame | 1 | 1.424 / 1.423 | 0.911 / 0.909 | 1.56× | 0.61–1.03 |
| Mega-tall slice | 1 | 0.857 / 0.846 | 0.739 / 0.729 | 1.16× | 1.82–2.97 |
| Mega-tall, 40 steps | 1 | 58.300 / 58.228 | 54.690 / 54.594 | 1.07× | 1.18–1.79 |

The tower row uses the two accepted one-thread pairs. Foreground activity prevented completing the third one-thread pair and the quiet eight-thread series. The one-thread timing difference is below 10% and remains unattributed pending code-placement controls.

The six shorter workloads and the 40-step tower matched the baseline recorder bytes on both one and eight threads. The 40-step inputs wrote 371 matched files. The all-node variants matched 1,448 slice files and 27,591 tower files at one thread.

### Ordering, factorization slices, assembly and fiber state on `c7a3df51`

Measured 2026-12-02 on the Ryzen 7 9800X3D. Mega-tall numbers are analysis time of the 40-step input with recorders on, best of 2, with the 1-minute load between 1.7 and 4.7; another checkout's jobs were running for part of it, so treat differences under about 5% as noise.

What the baseline looked like, before any change:

- **Mega-tall phases at 8 threads** (instrumented build, 32.8 s): factorize 12.2 s, assemble_stiffness 4.7 s, solve_nonlinear 4.5 s, assemble_fiber_section_response 2.7 s, nonlinear_iter 2.6 s, uniaxial_commit_all 1.4 s. The main thread spends 8.7% of its time in `SparseAssembler.add_element_matrix_borrowed`, 6.3% in the triangular solve, 4.8% in `add_pattern_values`, 4.4% in `_assemble_transient_residual` and 4.0% in `UniMaterialPointState.copy_from`.
- **Hardware references.** OpenBLAS `dgemm` reaches 130 GFlop/s on one core. Eight single-threaded GEMM processes pinned to separate cores reached 820 GFlop/s together while another job held part of three cores. A STREAM triad moves 43 GB/s at 1 thread and 45 GB/s at 8, so one thread saturates the memory.
- **Factorization of the mega-tall pattern** (81.6 GFlop): 814 / 463 / 318 / 321 ms at 1 / 2 / 4 / 8 threads, which is 100 GFlop/s at one thread and 254 at eight. Pinning threads to separate cores changed nothing. At 8 threads the update code used 1.75 times the cycles it needs at 1 thread. Inside `apply_updates` the share of samples on 512-bit FMA and broadcast instructions fell from 61% to 42%, integer and index instructions took 3.2 times as many samples, and the scalar `_update_runs` path 12 times as many. Every lane repeats the row mapping, the `_row_bound` searches and the right-hand pack for every incoming update, and a lane's thin row slice of an update fell below the 48-row limit of the blocked kernel.
- **Fiber sweeps.** One 3D fiber evaluation costs 1.59 ns in cache (a 1x1x1 frame) and 2.55 ns on an 8x8x12 frame with 570 MB of state, at 1 thread. From 1 to 8 threads the element phase gains 2.85x on a 2x2x3 frame and 1.6x on 8x8x12, where the sweep moves about 60 GB/s.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-02 | Multilevel nested dissection in `solver/sparse_nd.mojo`: compress vertices with identical closed neighbourhoods, coarsen by heavy-edge matching, refine the vertex separator with Fiduccia-Mattheyses passes (gain buckets, worsening moves, rollback to the best state) and compare it with layered cuts, recurse to 128 compressed vertices, then constrained AMD over the regions. Auto tries it above 8,192 equations and 50 M flops and takes it when predicted flops drop at least 15% with no extra fill, before the breadth-first cut. | Table below. Mega-tall: 81.6 → 31.5 GFlop per factor (CHOLMOD NESDIS 29.1), fill 58.3 → 41.7 M, largest front 3,375 → 1,749, tree height 152 → 35. Factorization of the pattern 814 → 361 ms at 1t and about 320 → 125 ms at 8t. Mega-tall 25.96 → 21.46 s (8t) and 55.39 → 38.55 s (1t). Recorder output differs from the baseline by at most 9.4e-10 of each file's largest value. | kept |
| 2026-12-02 | First multilevel version: level-order bisection from 8 seeds, greedy separator refinement, recursion to 1,024 vertices, tried only on graphs with hubs. | Mega-tall 44.9 GFlop. Worse than the breadth-first cut on the grids and lattices (grid 3D 40^3: 22.4 against 14.6 GFlop). | superseded by the row above |
| 2026-12-02 | Choose the blocked or the scalar update kernel from the size of the whole update, not from a worker's row slice of it. | Mega-tall 8t alone 25.96 → 24.16 s, numeric factorization 10.50 → 8.74 s; 1t unchanged (55.39 → 55.33 s). 371 recorder files byte-identical, and identical at 1 and 8 threads. | kept |
| 2026-12-02 | Load SparseSYM patterns of 262,144 values or more straight into CSC order, instead of zeroing the matrix and adding. Form the transient effective matrix in one SIMD pass with the same operations per entry. | Both alone: mega-tall 25.96 → 24.87 s (8t), 55.39 → 54.57 s (1t). On top of the changes above the direct load took 21.15 → 20.36 s at 8t; the SIMD pass did not move it (20.36 → 20.40 s). Byte-identical. | kept; the SIMD pass has no measured gain |
| 2026-12-02 | Recompute 3D Concrete02 compression and tension history at commit for section pools of 131,072 padded slots or more, so a trial writes 16 fewer bytes per fiber and a fiber keeps 48 bytes instead of 64. Stress and tangent keep two banks, because a near-zero strain increment keeps the previous trial's values. | Generated RC frames at 8t: 5x5x8 0.368 → 0.295 s, 8x8x12 2.185 → 1.827 s; at 1t 0.821 → 0.811 s and 3.904 → 3.692 s. Mega-tall 25.96 → 25.58 s at 8t, inside the noise. Byte-identical on 674 validation cases at 1 and 8 threads. | kept |
| 2026-12-02 | The same deferral for every 3D Concrete02 pool, whatever its size. | 8t: RC 5x5x8 0.362 → 0.266 s and 8x8x12 2.149 → 1.783 s, but Ex7 dynamic 0.144 → 0.162 s (under load). | rejected: slower on small models |
| 2026-12-02 | Drop the trial stress and tangent arrays as well. | Not built. OpenSees `Concrete02::setTrialStrain` returns early on a near-zero strain increment and leaves the previous trial's stress and tangent, so a trial is not a function of committed state alone. | rejected |

Predicted flops per factorization, in GFlop. "Multilevel" is the kept version; Auto selects it on every pattern here except the RC frame, where it is 8% better than AMD and the rule asks for 15%.

| Pattern | AMD | Breadth-first cut | Multilevel | CHOLMOD NESDIS |
| --- | ---: | ---: | ---: | ---: |
| Mega-tall (155,130 equations) | 109.5 (81.6 with deferred hubs) | 108.6 | 31.5 | 29.1 |
| Grid 2D 600 x 600 | 4.41 | 2.19 | 1.96 | 2.86 |
| Grid 3D 40^3 | 51.7 | 14.6 | 9.25 | 16.3 |
| Frame 20 x 20 x 60 | 459 | 320 | 225 | 258 |
| Tall lattice 14 x 14 x 125 | 215 | 299 | 137 | 148 |
| Generated RC frame 8 x 8 x 18 | 0.91 | 0.92 | 0.84 | 0.96 |
| Generated shell wall 40 x 60 | 0.71 | 0.53 | 0.44 | 0.39 |
| Generated diaphragm frame 14 x 12 x 27 | 3.23 | 4.54 | 1.52 | 2.06 |

Mega-tall, 40 steps, each change alone against the baseline and all of them together. The second number is the time in numeric factorization (40 factorizations).

| Build | 8 threads | 1 thread |
| --- | ---: | ---: |
| Baseline `c7a3df51` | 25.96 s (10.50 s) | 55.39 s (30.84 s) |
| Ordering only | 21.46 s (6.39 s) | 38.55 s (14.50 s) |
| Update-kernel choice only | 24.16 s (8.74 s) | 55.33 s (30.97 s) |
| Direct load and SIMD effective matrix only | 24.87 s (10.43 s) | 54.57 s (30.91 s) |
| Fiber history only | 25.58 s (10.28 s) | 55.48 s (30.86 s) |
| All of them | 18.96 s (4.84 s) | 37.42 s (14.49 s) |

Factorization of the mega-tall pattern with everything in: 361 / 221 / 149 / 125 ms at 1 / 2 / 4 / 8 threads (87 and 252 GFlop/s at 1 and 8), symbolic analysis about 800 ms, one triangular solve 24 ms (32 ms before).

Other workloads, baseline → all changes, analysis seconds, best of 3: Ex8 pushover 2.98 → 3.01 (1t) and 1.64 → 1.66 (8t); Ex7 dynamic 0.440 → 0.441 and 0.150 → 0.148; soil column 3.33 → 3.27 and 1.41 → 1.31; moment frame 1.00 → 0.97 at both.

How it was checked: `scripts/ab_compare.py` against the baseline over all validation cases at 1 and 8 threads. 674 of 675 pass; the remaining one is the full 2,000-step mega-tall, which exceeds the harness timeout on both builds. One case changes at all, `gallery_hexaextrusion_hexa`, by 7.2e-12 relative, because it now takes the multilevel ordering. `STRUT_MOJO_ASSERT=safe uv run run_tests.py` passes (700 unit and JSON tests, 736 parity tests, 21 skips, 18 expected failures).

Open, in the order they should be done. All six were taken up on 2026-12-03; see [the next section](#factorization-fronts-stage-reuse-residual-band-lu-and-fiber-trial-state-on-8fbe216d).

1. **Parallel structure of the numeric factorization.** At 8 threads it runs at 252 GFlop/s where the cores can deliver about 900. Compute the row mapping and bounds once per target panel and share them across lanes, pack the shared block once per update, and factor independent panels of the upper tree at the same time; the tree is now 35 levels high, not 152.
2. **Parallel scatter of element matrices** with disjoint slot ownership, so each slot is still summed in element order. `add_element_matrix_borrowed`, the residual and the uniaxial commit copies are serial and are now a larger share of the mega-tall.
3. **Reuse the symbolic analysis across stages.** The mega-tall analyses the same pattern twice, about 0.8 s each.
4. **BandGeneral on Ex8-class models.** `opensees_example_ex8_genericframe3d_analyze_static_push` does 10,299 serial factorizations (27% of its cycles at 1t), and each one allocates and copies the whole band so that it can restart with pivoting.
5. **`PressureIndependMultiYield`** is 61% of the soil column at 1t and is scalar code.
6. **Recorder float formatting** is 15% of `mrf_dynamic_concentrated` (`SIMD.write_to` and `_to_decimal`).

### Factorization fronts, stage reuse, residual, band LU and fiber trial state on `8fbe216d`

Measured 2026-12-03 on the Ryzen 7 9800X3D. Mega-tall numbers are analysis time of the 40-step input with recorders on, from interleaved sessions in which every build runs once per round; "best" is the fastest of four rounds at 8 threads and of two at 1 thread. Other worktrees were building and testing during every session (1-minute load 1.2 to 8.7), so everything here is under load: the rounds that were not disturbed agree to about 0.2 s, and the baseline `c7a3df51` measured 25.96 s at 8 threads on a quiet machine the day before and 27.24 s in these sessions.

Why the factorization does not scale, measured on the mega-tall pattern (31.5 GFlop per factorization):

- **Memory is not the limit.** Eight single-threaded factorizations at once, each pinned to its own core, took 419 to 549 ms each (376 to 529 ms for two at once) and reached 574 GFlop/s together at load 6.8. The threaded factorization reached 269 to 316.
- **Three losses of similar size.** `perf stat` on the bench at 1 and 8 threads attributes the 8-thread factorization's distance from an ideal 8x (about 2.5x) to 1.26x more instructions (per-lane setup and packing), 1.32x more cycles per instruction, and threads idle about 30% of the time. No single change removes it.
- **The 81 tangent sweeps are all needed.** The 30 transient steps each sweep once at the start of the step and once per iteration (40 iterations), and the static stage adds 11. The sweep after the last iteration gives the committed stiffness for Rayleigh damping; the sweep at the start of the next step is a different state determination (zero strain increment from the committed state), as in OpenSees.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-03 | Factor two independent fronts of similar work above the subtree cut at the same time, each with half of the workers and its own dispatch slots. | Mega-tall pattern at 8 threads 131.0 → 117.3 ms per factorization under load (241 → 269 GFlop/s); 1, 2 and 4 threads unchanged. Mega-tall numeric factorization 5.12 → 4.53 s. Packed-factor fingerprints equal to the old code at 1, 2, 4 and 8 threads; 674 validation cases byte-identical. | kept |
| 2026-12-03 | Column ownership on wide fronts; cached incoming row bounds; one shared right-hand pack per update; 8-column tiles and specialised column tails; other work and height thresholds; largest-first subtree assignment; larger subtree jobs; a batched forward triangular solve. | Each within the noise of its paired baseline at 8 threads (130 to 150 ms per factorization under load). The batched forward solve raised a solve from 27 to 32 ms to 39 to 46 ms. Aligning tiles to source rows failed the residual check (3.4e-5), because slot ownership could move between updates. | rejected |
| 2026-12-03 | Let an idle LDLT worker and a joining dispatcher spin on `pause` before they sleep (`STRUT_LDLT_SPIN` in a scratch build). | Mega-tall pattern at 8 threads 99.8 → 93.8 ms with 20,000 iterations and 92.6 ms with 200,000; 4 threads unchanged (133 ms). Mega-tall end to end 19.41 → 19.32 s, inside the noise. Same solution fingerprint. | rejected: about 0.2 s of 19 s, and it burns a core on an oversubscribed machine |
| 2026-12-03 | Choose the fiber history layout for the whole model instead of per section definition: recompute at commit when the padded fiber state reaches two thirds of the last-level cache (read from `/sys/devices/system/cpu/cpu0/cache/index3/size`, 32 MiB when unreadable). `STRUT_FIBER_DEFER_HISTORY=0\|1` forces a layout; `scripts/bench_fiber_history_crossover.py --check` reruns the sweep. | The old limit of 131,072 slots per definition was a guess. On generated RC frames the two layouts cross at 1.0 to 1.5 million Concrete02 fibers (64 to 90 MiB at 64 bytes each) on a 96 MiB L3, at 1, 4 and 8 threads: recomputing costs 2 to 8% at 1 thread while the state fits in cache, and gains up to 25% at 8 threads beyond it. With the rule, the sweep's worst choice was 3.8% from the faster layout (under load). Both layouts gave the same recorder bytes in all 54 rows. | kept |
| 2026-12-03 | Keep the CSC storage and the symbolic analysis of a large SparseSYM stage and hand them to the next stage when its pattern is identical entry for entry and the thread count is the same. | The mega-tall analyses its pattern once instead of twice: set-up 1.77 → 0.88 s. Mega-tall 19.29 → 18.55 s (8t) and 38.04 → 37.60 s (1t). Byte-identical. | kept |
| 2026-12-03 | Form the transient residual in one pass per row (damping and inertia sums in their old order, then the residual), split across workers by rows, instead of two serial passes over the pattern and a third over the rows. | Mega-tall 18.55 → 17.64 s (8t) and 37.60 → 37.21 s (1t), the same in all four rounds. Byte-identical. | kept |
| 2026-12-03 | Scatter layered-shell element matrices in parallel, each worker owning a range of slots and walking its contributions in element order. | Mega-tall 19.41 → 19.83 s at 8t (19.93 and 19.83 against 19.58 and 19.41 in the quieter rounds). Every worker still reads all the index arrays, and that pass is what costs. Byte-identical. | rejected |
| 2026-12-03 | BandGeneral: reserve the pivot-restart buffers when the band is sized, copy into them in bulk, and clear only the extra fill slots. | The Ex8 pushover matrix is 174 x 174 with half-bandwidth 162, and all 10,299 factorizations restart with partial pivoting. On a captured matrix one factorization takes 83.9 → 74.6 µs (restart initialisation 16.7 → 8.0 µs; the pivoted elimination is 45 µs, about 78 GFlop/s for a matrix this close to dense). Ex8 pushover end to end 2.98 → 2.97 s (1t), inside the noise. Byte-identical. | kept |
| 2026-12-03 | BandGeneral: scan for the first pivot that needs a row exchange before eliminating; a tiled upper-column layout pass. | 74.2 → 73.2 µs and 74.2 → 74.8 µs per factorization. The layout pass never runs on this matrix. | rejected |
| 2026-12-03 | Recompute 3D Steel02 and Concrete01 fibers at commit from the committed state and the section's last trial deformation, so a trial sweep writes no per-fiber state. Both materials restore their whole history from the committed copy before they compute (OpenSees `Steel02.cpp` about line 253, `Concrete01.cpp` about line 147). Chosen by the same cache rule, over the combined Steel02, Concrete01 and Concrete02 state. | The mega-tall has 4.32 M Steel02 and 0.24 M Concrete01 fibers and no Concrete02: its fiber state falls from 717.9 to 358.9 MiB, and it runs in 17.65 → 15.95 s (8t) and 36.44 → 36.26 s (1t). Generated RC 5x5x8 0.257 → 0.238 s and 8x8x12 1.605 → 1.504 s at 8t. Ex7 dynamic and Ex8 pushover, which stay on banks, moved by at most 1.7% over 12 alternating repeats. 674 cases byte-identical with the rule and with each layout forced. | kept |
| 2026-12-03 | `PressureIndependMultiYield`: copy committed yield surfaces to the trial bank only up to the last surface a trial or commit changed, instead of all of them on every trial. | The soil column has 25 surfaces at each of 640 Gauss points and about 2.2 evaluations per point per step; `set_trial_strain` was 46% of its cycles at 1t. `total_stress_single` 3.27 → 2.98 s (1t) and 1.27 → 1.05 s (8t), `total_stress_independent` 3.75 → 3.55 s and 1.23 → 1.12 s, medians of three alternating pairs. Byte-identical. | kept |
| 2026-12-03 | Recorder rows: keep the standard library's binary-to-decimal conversion (`_to_decimal`, a private symbol of Mojo 1.2) and write its digits two at a time into the row buffer, instead of one `write_to` per digit. | The moment frame writes 3.84 M fields; formatting falls from 16.4% to 5.6% of its cycles. `mrf_dynamic_concentrated` 966 → 859 ms, `mrf_pushover_concentrated` 94.1 → 83.6 ms, the Ex4 portal sine case 19.8 → 16.8 ms, an elastic cantilever 8.28 → 5.75 ms (1t, medians of five alternating pairs). Same characters as the old writer on more than a million bit patterns (signed zeros, subnormals, infinities, NaN, neighbours of powers of ten and of rounding halfway points) and on 13,394 output files. | kept |

Mega-tall, 40 steps, best analysis time in one interleaved session (load 3.2 to 8.7); the second number is the time in numeric factorization.

| Build | 8 threads | 1 thread |
| --- | ---: | ---: |
| Baseline `c7a3df51` | 27.24 s (11.47 s) | 54.81 s (30.77 s) |
| Previous section, all (`2161bf4f`) | 19.66 s (5.12 s) | 37.48 s (14.41 s) |
| + paired fronts, fiber rule, stage reuse, fused residual, band LU (`a8dbbf86`) | 17.65 s (4.55 s) | 36.44 s (14.45 s) |
| + Steel02 and Concrete01 recomputed at commit (`49127e61`) | 15.95 s (4.29 s) | 36.26 s (14.39 s) |

A second session with the soil and recorder commits on top (`a7c02920`, load 4.8 to 7.3, another worktree's tests pinned to three of the eight cores): baseline 28.24 s, previous section 20.05 s, `49127e61` 16.81 s and `a7c02920` 17.14 s at 8 threads; 56.95, 37.94, 37.25 and 37.00 s at 1 thread. The last two commits do not touch the mega-tall. Across both sessions the whole branch is 1.65 to 1.7 times the baseline at 8 threads and 1.5 times at 1 thread.

Other workloads, baseline → `a7c02920`, analysis seconds, best of 3 in the second session (1 thread, then 8): generated RC 5x5x8 0.845 → 0.839 and 0.370 → 0.257; RC 8x8x12 3.90 → 3.66 and 2.15 → 1.57; Ex8 pushover 2.97 → 2.95 and 1.66 → 1.61; Ex7 dynamic 0.440 → 0.441 at 1 thread (0.144 → 0.142 at 8 over 12 repeats in the first session; the second was too loaded to resolve it); soil column 3.30 → 2.83 and 1.50 → 1.01; moment frame 0.99 → 0.85 at both.

How it was checked: every validation case against the build of the previous section (`2161bf4f`) with zero tolerance and a raw-byte comparison of every output file, at 8 threads, at 1 thread, and at 8 threads with `STRUT_FIBER_DEFER_HISTORY=1`. 674 of 675 cases are identical in each sweep; the other is the full 2,000-step mega-tall, which exceeds the 90-second cap on both builds. So nothing in this section changes an output byte, and the differences from `c7a3df51` remain those of the previous section. The byte comparison was checked against a known difference: it flags `gallery_hexaextrusion_hexa` when run against `c7a3df51`. `STRUT_MOJO_ASSERT=safe uv run run_tests.py` passes (704 unit and JSON tests, 736 parity tests, 21 skips, 18 expected failures).

Open, in the order they should be done:

1. **Serial work on the main thread of the mega-tall.** At 8 threads the scatter of element matrices is about 12% of the run, the triangular solves 7%, the copies of non-fiber uniaxial state (`UniMaterialPointState.copy_from`, `uniaxial_commit`) 7% and `memset` 3%. The scatter needs a scheme in which a worker does not read every index; the copies and the `memset` callers were not looked at.
2. **Numeric factorization at 8 threads.** 4.3 s of the mega-tall. The cores deliver more than twice its rate on independent factorizations, and the loss is spread over extra per-lane instructions, cache sharing and idle time. The next step is a per-lane timeline of one factorization (busy, waiting, which panel), not another guess.
3. **The Steel02 crossover was not swept.** It uses the two-thirds-of-L3 rule measured on Concrete02 frames. A steel-heavy sweep would show whether it should recompute earlier, since it saves more bytes per fiber.
4. **Ex8-class BandGeneral models** try an unpivoted elimination that fails on every one of 10,299 factorizations and then restart; the failed attempt is about 30% of a factorization. Going straight to the pivoted path when the previous factorization needed it shipped on 2026-12-08 (see the speed-up prototypes table). The pivoted elimination itself was vectorized on 2026-12-09, and live loops now keep the pivoted start across `analyze` calls.
5. **`PressureIndependMultiYield`**: `set_trial_strain` was 46% of the soil column before the copies were cut and its share afterwards was not measured. Evaluating several Gauss points per SIMD lane was not tried.
6. **The recorder writer calls a private standard-library symbol** (`std.builtin._format_float._to_decimal`). A Mojo upgrade can rename it; `tests/mojo/test_recorder_text.mojo` compares the writer with `write_to` and will catch a change in digits.

### Flat history for Concrete04, SteelMPF, Hysteretic and Steel4

The flat groups share material arithmetic with the generic state path and
leave the section reduction in fiber order. Sizes below exclude section
geometry and the response scratch array.

| Material | Per bank | Banked per fiber | Can rebuild at commit in 3D |
| --- | ---: | ---: | --- |
| Concrete04 | 64 B | 128 B | Yes |
| SteelMPF | 232 B | 464 B | Yes |
| Hysteretic | 72 B | 144 B | No |
| Steel4 | 152 B | 304 B with `-mem 0`, otherwise 400 B plus stored curves | No |

SteelMPF resets its branch states in `SteelMPF.cpp:303–349` and still uses
the same scalar `pow`. Hysteretic's zero-increment path can retain the last
trial response and revert preserves its tangent
(`HystereticMaterial.cpp:206–225,466–477`).

Steel4 carries cycle plastic strain into the next trial and can change its
parent cursor before commit (`Steel4.cpp:502–517,554–611`). OpenSees grows the
parent vectors by `-mem` when they fill (`Steel4.cpp:655–692`). Strut stores
88-byte parent records in a growable list outside the banks. Commit and
revert copy the 152-byte step, and commit updates the parent store in place. Steel4 now shares its immutable parameters per flat
group, reads sides and parent curves by reference, and evaluates the yield
and ultimate denominators in two SIMD lanes with the existing power
arithmetic. Default isotropic parameters give an exact zero shift for finite
positive strain demand.

Concrete04 results from the first phase follow.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-04 | Store plain Concrete04 fibers in grouped Float64 banks. Evaluate each group with the shared Concrete04 kernel, then reduce the responses in the original fiber order. A record uses 64 bytes. 2D keeps two banks. 3D uses the existing whole-model cache rule to choose whether to rebuild trial history at commit. | The 768-element 3D frame with Concrete04 and Steel02 fell from 43.945 to 4.459 s and from 6,827 to 183 MiB at 1t. At 8t it fell from 15.006 to 1.209 s and from 6,834 to 189 MiB. The Concrete02+Steel02 controls improved slightly at both thread counts in both dimensions. | kept |

`STRUT_FIBER_FLAT_HISTORY=0` sends eligible fibers through the generic state path.
`STRUT_FIBER_DEFER_HISTORY=0|1` selects the 3D layout as before. Non-fiber
Concrete04 uses the same arithmetic with one lane.

The recorder comparison used 1 and 8 threads, automatic and forced history
layouts, and both settings of the flat-history switch. All 372 recorder-file
pairs matched `77d17301`, including Concrete04 stress and strain recorders in
2D and 3D and a 60-step tension-enabled frame. The original 200-step
tension-enabled input stopped at step 73 on both builds before writing
recorders.

The validation A/B sweep passed 933 cases at zero tolerance at both thread
counts. The full mega-tall case hit the 90-second cap on both builds at each
thread count. The 8t sweep also compared all 14,250 recorder files byte for byte.
The bounds-checked suite passed 1,363 unit and JSON tests and 1,019
parity tests, with 21 skips and seven expected failures.

Best analysis time of three interleaved runs per binary, with the peak RSS
from each fastest run. Both layout switches were unset. The tests ran on a
Ryzen 7 9800X3D with one-minute load averages from 1.65 to 8.64, including
concurrent worktree activity. The 3D frame has 768 elements and 60 steps.
The 2D frame has 156 elements and 200 steps.

| Frame | Materials | Threads | Base s | Flat s | Base RSS MiB | Flat RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| f3d | `c04_s02` | 1 | 43.945 | 4.459 | 6827 | 183 |
| f3d | `c04_s02` | 8 | 15.006 | 1.209 | 6834 | 189 |
| f3d | `c04_s4` | 1 | 52.636 | 13.421 | 7070 | 430 |
| f3d | `c04_s4` | 8 | 16.253 | 2.984 | 7076 | 438 |
| f3d | `c02_s02` | 1 | 1.377 | 1.366 | 153 | 153 |
| f3d | `c02_s02` | 8 | 0.447 | 0.443 | 162 | 163 |
| f2d | `c04_s02` | 1 | 1.832 | 0.381 | 277 | 52 |
| f2d | `c04_s02` | 8 | 0.951 | 0.119 | 275 | 52 |
| f2d | `c04_s4` | 1 | 2.409 | 1.012 | 281 | 66 |
| f2d | `c04_s4` | 8 | 1.090 | 0.232 | 280 | 66 |
| f2d | `c02_s02` | 1 | 0.228 | 0.226 | 49 | 50 |
| f2d | `c02_s02` | 8 | 0.083 | 0.081 | 49 | 49 |

Phase two compared every recorder file against `strut_base` (`77d17301`).
The matrix used 43 inputs and both thread counts. Each pair used automatic
and forced history layouts with flat history enabled and disabled. It
included the material-specific fiber recorders, cyclic Steel4 with
`-iso -ult -asym -mem 1 -init`, and Hysteretic with pinching and damage.
All 876 recorder-file comparisons matched across the 516 configuration
runs and 80 timing repeats.
On the 13-step asymmetric Steel4 input, OpenSees 3.8.0 and the existing
Strut baseline differed by up to 1.56e-13 in recorded stress and 7.29e-17
in strain. The new build reproduced the Strut baseline bytes on that input.

The zero-tolerance validation A/B sweep passed 933 cases. The full mega-tall
case exceeded the 600-second limit on both builds.

The bounds-checked phase-two run passed 1,369 unit and JSON tests.
In the parity suite, 1,018 passed, 21 skipped, seven were expected failures,
and the OpenSeesPy Ex5 static pushover reached its 60-second timeout during
the concurrent sweep. Ex5 passed in 24.94 seconds when rerun alone with
bounds checks enabled. The final release build was a cache hit.

The one-thread 3D profiles sampled user-space CPU cycles. In `all_mpf`,
64.6% was in glibc `pow`, including its wrapper, and 19.2% in branch
evaluation. In `all_hyst`, trial arithmetic took 48.5%, the flat group loop
24.4%, section evaluation 11.0%, and bank finalization 10.4%. In `all_s4`,
the stress calculation took 81.9% and the rest of material trial evaluation
12.8%. The finite-difference tangent still needs two stress evaluations, and
the parent check can call it again.

Phase-two analysis seconds and maximum RSS in MiB. The base and phase-one
columns use one run per input and thread count. The new column uses the
fastest of three runs and its RSS. Both layout environment variables were
unset for timings. The one-minute load averages were 0.58 to 28.49 across
the shared-machine sweep.

| Frame | Materials | Threads | Base s / MiB | Phase 1 s / MiB | New s / MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| f3d | `all_s02` | 1 | 3.384 / 224 | 3.381 / 228 | 3.437 / 229 |
| f3d | `all_s02` | 8 | 0.951 / 230 | 0.973 / 235 | 1.083 / 235 |
| f3d | `all_mpf` | 1 | 55.199 / 7,823 | 47.651 / 7,828 | 23.852 / 541 |
| f3d | `all_mpf` | 8 | 19.655 / 7,830 | 19.000 / 7,834 | 5.090 / 548 |
| f3d | `all_hyst` | 1 | 24.597 / 6,850 | 21.207 / 6,855 | 8.299 / 352 |
| f3d | `all_hyst` | 8 | 11.488 / 6,860 | 11.068 / 6,864 | 2.090 / 361 |
| f3d | `all_s4` | 1 | 151.796 / 8,647 | 135.307 / 8,650 | 119.005 / 891 |
| f3d | `all_s4` | 8 | 41.226 / 8,655 | 34.036 / 8,654 | 18.320 / 898 |
| f3d | `c02_mpf` | 1 | 4.202 / 373 | 3.595 / 374 | 2.128 / 160 |
| f3d | `c02_mpf` | 8 | 1.319 / 383 | 1.197 / 383 | 0.565 / 170 |
| f3d | `c02_hyst` | 1 | 2.709 / 349 | 2.517 / 349 | 1.835 / 156 |
| f3d | `c02_hyst` | 8 | 0.939 / 354 | 0.939 / 355 | 0.482 / 164 |
| f3d | `c02_s4` | 1 | 7.969 / 397 | 7.618 / 397 | 6.301 / 169 |
| f3d | `c02_s4` | 8 | 2.312 / 404 | 1.868 / 404 | 1.269 / 175 |
| f3d | `c04_s4` | 1 | 51.500 / 7,070 | 17.452 / 430 | 11.943 / 202 |
| f3d | `c04_s4` | 8 | 20.082 / 7,076 | 3.260 / 438 | 2.381 / 209 |
| f3d | `c02_s02` | 1 | 1.394 / 153 | 1.397 / 153 | 1.327 / 154 |
| f3d | `c02_s02` | 8 | 0.479 / 163 | 0.478 / 159 | 0.411 / 159 |
| f3d | `c04_s02` | 1 | 42.983 / 6,828 | 4.646 / 183 | 4.369 / 183 |
| f3d | `c04_s02` | 8 | 17.068 / 6,835 | 1.634 / 189 | 1.142 / 189 |
| f2d | `all_s02` | 1 | 0.857 / 60 | 0.458 / 59 | 0.291 / 60 |
| f2d | `all_s02` | 8 | 0.358 / 59 | 0.129 / 60 | 0.099 / 59 |
| f2d | `all_mpf` | 1 | 4.220 / 292 | 3.401 / 290 | 1.593 / 87 |
| f2d | `all_mpf` | 8 | 1.567 / 292 | 1.641 / 290 | 0.396 / 87 |
| f2d | `all_hyst` | 1 | 1.496 / 277 | 1.369 / 274 | 0.320 / 53 |
| f2d | `all_hyst` | 8 | 0.968 / 276 | 1.051 / 274 | 0.089 / 53 |
| f2d | `all_s4` | 1 | 10.049 / 306 | 9.524 / 307 | 7.643 / 75 |
| f2d | `all_s4` | 8 | 2.697 / 295 | 2.662 / 308 | 1.479 / 76 |
| f2d | `c02_mpf` | 1 | 0.383 / 62 | 0.380 / 63 | 0.302 / 50 |
| f2d | `c02_mpf` | 8 | 0.144 / 62 | 0.139 / 63 | 0.090 / 50 |
| f2d | `c02_hyst` | 1 | 0.376 / 60 | 0.287 / 61 | 0.268 / 49 |
| f2d | `c02_hyst` | 8 | 0.123 / 61 | 0.115 / 61 | 0.078 / 50 |
| f2d | `c02_s4` | 1 | 0.745 / 62 | 0.754 / 63 | 0.723 / 50 |
| f2d | `c02_s4` | 8 | 0.209 / 62 | 0.200 / 62 | 0.156 / 49 |
| f2d | `c04_s4` | 1 | 2.569 / 281 | 2.003 / 66 | 0.980 / 52 |
| f2d | `c04_s4` | 8 | 1.166 / 279 | 0.272 / 66 | 0.207 / 52 |
| f2d | `c02_s02` | 1 | 0.231 / 49 | 0.228 / 50 | 0.229 / 50 |
| f2d | `c02_s02` | 8 | 0.103 / 49 | 0.103 / 49 | 0.073 / 49 |
| f2d | `c04_s02` | 1 | 1.860 / 276 | 0.382 / 52 | 0.385 / 52 |
| f2d | `c04_s02` | 8 | 1.051 / 275 | 0.150 / 52 | 0.112 / 52 |

The Steel02 controls got a second paired pass at lower load. The table
uses the minimum of three runs per solver, with execution order alternated
between builds. One-minute load ranged from 1.51 to 2.04. The paired control
passes also matched 216 recorder-file pairs against the base.

| Frame | Materials | Threads | Phase 1 s / MiB | New s / MiB | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| f3d | `all_s02` | 1 | 3.296 / 224 | 3.279 / 224 | -0.5% |
| f3d | `all_s02` | 8 | 0.912 / 230 | 0.910 / 230 | -0.3% |
| f3d | `c02_s02` | 1 | 1.346 / 153 | 1.332 / 154 | -1.0% |
| f3d | `c02_s02` | 8 | 0.403 / 159 | 0.415 / 159 | +3.0% |
| f3d | `c04_s02` | 1 | 4.323 / 183 | 4.329 / 183 | +0.1% |
| f3d | `c04_s02` | 8 | 1.101 / 189 | 1.126 / 190 | +2.3% |
| f2d | `all_s02` | 1 | 0.290 / 59 | 0.289 / 60 | -0.5% |
| f2d | `all_s02` | 8 | 0.099 / 60 | 0.098 / 60 | -0.7% |
| f2d | `c02_s02` | 1 | 0.225 / 49 | 0.229 / 50 | +1.8% |
| f2d | `c02_s02` | 8 | 0.074 / 50 | 0.074 / 49 | -0.5% |
| f2d | `c04_s02` | 1 | 0.378 / 52 | 0.388 / 52 | +2.6% |
| f2d | `c04_s02` | 8 | 0.119 / 52 | 0.111 / 52 | -6.6% |

Several controls measured slightly slower in the paired pass. The pinned
one-thread follow-up reproduced the 2D Concrete04 and Steel02 slowdown.
Its median time was 379.8 ms for phase one and 389.0 ms for phase two.
User-space cycles rose 2.4%, with 0.6% more retired instructions. The
2D Concrete02 and Steel02 control rose from 226.5 to 230.0 ms with
essentially the same instruction count. An inline-dispatch experiment
recovered part of the Concrete04 difference and still left slower paired
controls. The table reports the byte-verified build with its original dispatch.

### 2026-12-05 · Generic fiber material triage

Measured on a Ryzen 7 9800X3D with Strut `3a476e83`. The study uses the
same RC frame generator as the history crossover harness.
The 2D frame has six bays and 12 stories, with 156 elements and 200 transient
steps. The 3D frame has five bays in each direction and eight stories, with
768 elements and 60 transient steps. Both include 10 gravity steps. Both use
force-based elements, five Lobatto stations, `SparseSYM`, the generator's
0.4 g excitation setting, and 12 core subdivisions per axis. The smaller
patch mesh keeps the generic working sets practical while still exceeding
the 96 MiB L3 in 3D. Every row keeps the original Steel02 bars and replaces
the materials in the core and cover patches. This puts enough of each
candidate in the same fiber loop to measure it, including materials normally
used only in the bars. The material strengths and stiffnesses use the
generator's kip–inch scale. [Frame generator](../scripts/gen_synthetic_case.py),
[history crossover harness](../scripts/bench_fiber_history_crossover.py)

The triage harness runs one CPU case at a time under the shared heavy-job
lock. It checks the completed
step count and compares the roof-displacement recorder across runs. Times
come from Strut's analysis timer. Peak RSS comes from GNU `time` and includes
the entire process. To reproduce the measurements, generate the release
coverage report and run the harness. The optional counter uses a C compiler
and Frida against the symbol-bearing Strut binary.
[Triage harness](../scripts/bench_fiber_material_triage.py)

```sh
uv run python scripts/build_mojo_solver.py
uv run scripts/command_coverage.py --json .tmp/fiber-material-coverage.json
uv run --with frida==17.31.0 scripts/bench_fiber_material_triage.py \
  --coverage .tmp/fiber-material-coverage.json --output .tmp/fiber-material-triage.json \
  --perf-stat --count-evaluations --count-threads 8
```

`perf record -e cpu-clock:u` samples a separate 1t run at 997 Hz. The
harness uses the solver's phase durations to approximate the analysis
window and saves the symbol histogram in the output JSON. The lower
overhead share counts identifiable generic state management and history
copies. The upper share also counts shared section loops, mixed trial
dispatch symbols, and unattributed memory copies. The denominator is that
upper bucket plus named constitutive arithmetic and samples in Mojo math
and libm. The
section loop still performs resultants and tangent accumulation, and the
compiler inlines some material arithmetic into the dispatch symbols. The
upper share and its ceiling, `1 / (1 - upper share)`, are therefore
optimistic estimates for removing overhead while keeping arithmetic fixed.
The flat-bank experiment below tests that assumption.

#### Calibration against the four existing banks

The generic runs set `STRUT_FIBER_FLAT_HISTORY=0`. The flat runs use the
default layout and automatic 3D defer policy. Figures are medians of two
runs per configuration, with a separate 1t profile. The roof recorder was
byte-identical in all pairs. One-minute load at the timing endpoints ranged
from 2.6 to 18.9, including work in other checkouts. Treat the ratios as
indicative, particularly at 8t.

| Material | Dim | Generic s, 1t / 8t | Flat s, 1t / 8t | Generic / flat RSS MiB, 1t | Generic overhead, strict / broad | Fiber ceiling | Observed 1t / 8t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Concrete04 | 2D | 1.414 / 0.496 | 0.386 / 0.110 | 172 / 40 | 22% / 71% | 3.41× | 3.67 / 4.52× |
| Concrete04 | 3D | 17.471 / 6.231 | 2.070 / 0.597 | 2956 / 106 | 35% / 67% | 3.04× | 8.44 / 10.43× |
| Hysteretic | 2D | 1.000 / 0.390 | 0.579 / 0.127 | 170 / 42 | 24% / 60% | 2.52× | 1.73 / 3.07× |
| Hysteretic | 3D | 10.261 / 4.726 | 3.160 / 0.971 | 2885 / 176 | 55% / 80% | 5.09× | 3.25 / 4.87× |
| SteelMPF | 2D | 2.720 / 0.835 | 1.392 / 0.340 | 195 / 61 | 21% / 43% | 1.75× | 1.95 / 2.45× |
| SteelMPF | 3D | 24.494 / 8.142 | 11.964 / 2.599 | 3289 / 254 | 27% / 44% | 1.80× | 2.05 / 3.13× |
| Steel4 | 2D | 8.866 / 1.787 | 5.430 / 1.017 | 184 / 50 | 9% / 15% | 1.18× | 1.63 / 1.76× |
| Steel4 | 3D | 65.690 / 15.890 | 55.028 / 8.953 | 3547 / 317 | 12% / 18% | 1.22× | 1.19 / 1.77× |

The 3D profile puts Steel4 near 1.2× and SteelMPF near 1.8×, close to their
1t results of 1.19× and 2.05×. It overstates Hysteretic at 1t and misses
most of the gain for Concrete04. In 3D, the original generic path evaluates
sections even when their current deformation matches the previous trial.
The default Concrete04 bank can reuse that response. A separate counted
rerun dropped from 2.33 million section trial calls to 1.60 million with the
same roof trace. Whole-analysis cost per patch trial fell from 30.8 to
5.6 ns as well. That combines cheaper state access and the banked kernel,
so dividing a percentage of the generic profile alone cannot reproduce the
measured speedup. Hysteretic also spends time on section reduction and bank
finalization after banking, both included in the broad overhead bucket. Its
counted rerun made 986,880 section trials in each layout and fell from
43.0 to 13.3 ns per patch trial.
[`fiber_section3d_set_trial_instance`](../src/mojo/sections/fiber3d.mojo#L3621)

In the Concrete04 rerun, generic cache misses rose from 0.53 billion at 1t
to 3.07 billion at 8t, with user-space instructions changing by less than
2%. The flat runs recorded 0.18 and 0.24 billion misses. These are
process-wide `perf stat` counts, including loading. Together with the
2,956 → 106 MiB RSS drop and the higher measured 8t speedups across all
four 3D calibrators, the counters point to a memory penalty that the 1t
symbol split cannot project. Hysteretic showed the same effect at fixed
trial counts. Its generic misses rose from 0.39 to 2.67 billion, while
the flat runs recorded 0.04 to 0.07 billion. The candidate ranking uses
the strict overhead share, counted trial cost, 8t scaling and RSS as
evidence. The ceilings remain profile diagnostics.

The calibration variants use seven top-level generic state fields each
for Concrete04, SteelMPF and Steel4, and nine for Hysteretic. The histories
sit in `concrete04`, `wall_history`, `steel4`, or the committed and trial
Hysteretic records. Hysteretic also retains its trial tangent on revert.
The generic Steel4 calibration uses fixed-step history with curve memory
disabled.

#### Candidate ranking

The command coverage probe recognized all requested factories in pinned
OpenSees 3.8.0. The 2D and 3D section builders confirm the material routes.
The isotropic Steel01 and Hardening measurements use the requested 2D scope.
The control keeps its original Concrete02 core and cover and Steel02 bars.
[Coverage probe](../scripts/command_coverage.py),
[2D section builder](../src/mojo/sections/fiber2d.mojo#L3105),
[3D section builder](../src/mojo/sections/fiber3d.mojo#L820)

The ns/eval column divides 1t analysis time by the number of patch trial
attempts. A separate 8t run counts entries to the section trial kernels and
checks its roof trace against the timed run. The counts use 40 patch lanes
per section in 2D after coordinate coalescing and 240 in 3D. They exclude
cache hits and deferred commit replay. The estimate includes global solve,
commit and revert time in the numerator. A 3D ElasticPP spot check at 1t
counted 1,155,390 trials against 1,151,190 at 8t, a difference of 0.36%.
Use `--count-threads 1` for a 1t denominator. The JSON also includes a
fiber-only estimate weighted by the corresponding profile share.

Field counts are live top-level members of the 146-field generic record.
They include the six common committed/trial response members, material
history, and material-specific response flags. They exclude shared
dispatch bookkeeping and dormant fields touched only by unconditional
generic copies. Concrete02 and Steel02 counts include the plastic-strain
and alpha slots their generic trial code passes through. A nested history
or list counts as one top-level field, with its size described in the last
column. [Point state](../src/mojo/materials/uniaxial/core.mojo#L388),
[trial, commit and revert](../src/mojo/materials/uniaxial/ops.mojo#L341)

Rows are ordered by strict overhead share in 3D where available, with 2D
shares used for 2D-only rows. Each ceiling uses `1 / (1 - share)` for its
corresponding overhead estimate. An em dash in the broad column means the
profile could not isolate constitutive arithmetic inside the mixed symbols.
Very high broad estimates are grouped at >10× because their arithmetic
denominators are small. SteelDRC is high in the ranking because its list
copies are visible by type and add to generic commit and dispatch costs.

Two-dimensional and three-dimensional results are ordered the same way
within each cell. Candidate timings use one measured run per thread count,
with retiming at lower load for cases affected by other worktrees and
fresh profiles when material parameters changed. Timing endpoint
one-minute load ranged from 1.8 to 13.4. Small differences
in the rankings and 8t timings are directional. The piecewise
models use early breakpoints. Sampled 3D patch strains crossed those
breakpoints in ElasticPP, ElasticMultiLinear and MultiLinear. The FRP case uses the explicit ultimate-point
form after the unjacketed 3D configuration failed local compatibility.

| Rank | Material | Dim | s, 1t / 8t | RSS MiB, 1t / 8t | Overhead, strict / broad | Ceiling, strict / broad | 1t ns / eval | Fields | History and implementation |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | SteelDRC | 2D<br>3D | 2.143 / 1.070<br>29.259 / 8.867 | 209 / 210<br>3810 / 3817 | 47% / 63%<br>65% / 73% | 1.89× / 2.70×<br>2.87× / 3.65× | 88<br>122 | 7 | Copies trial/committed step state, including two reversal-side lists. |
| 2 | ElasticPP | 2D<br>3D | 1.265 / 0.926<br>9.924 / 4.484 | 170 / 170<br>2885 / 2892 | 44% / 98%<br>65% / 96% | 1.78× / >10×<br>2.86× / >10× | 35<br>36 | 10 | Plastic strain pair, response energy and retain-tangent flag. |
| 3 | ElasticMultiLinear | 2D<br>3D | 0.933 / 0.422<br>9.182 / 4.498 | 169 / 170<br>2884 / 2892 | 36% / 96%<br>62% / 94% | 1.56× / >10×<br>2.67× / >10× | 24<br>30 | 8 | Shared piecewise curve and a per-fiber segment cursor. |
| 4 | MultiLinear | 2D<br>3D | 0.946 / 0.486<br>10.052 / 5.000 | 175 / 174<br>3028 / 3034 | 41% / 97%<br>59% / 94% | 1.70× / >10×<br>2.41× / >10× | 25<br>35 | 7 | Per-fiber mutable segment list. Commit moves positive and negative anchors. |
| 5 | Steel01 (iso) | 2D | 0.825 / 0.514 | 170 / 170 | 55% / 99% | 2.23× / >10× | 38 | 17 | Ten reversal and envelope-shift slots plus response energy. |
| 6 | ElasticPPGap | 2D<br>3D | 1.066 / 0.497<br>12.169 / 5.754 | 171 / 171<br>2942 / 2949 | 55% / —<br>53% / — | 2.23× / —<br>2.14× / — | 25<br>24 | 7 | Two moving gap/yield edges. Preserve damage and asymmetric reversal. |
| 7 | MinMax(Concrete02) | 2D<br>3D | 0.995 / 0.428<br>12.813 / 5.403 | 170 / 171<br>2884 / 2892 | 33% / 84%<br>49% / 83% | 1.49× / 6.10×<br>1.96× / 5.82× | 24<br>31 | 15 | Concrete02 history plus failure flags and hidden response. Sidecar on existing bank is plausible. |
| 8 | ConfinedConcrete01 | 2D<br>3D | 1.007 / 0.398<br>12.820 / 5.181 | 170 / 170<br>2885 / 2892 | 28% / —<br>48% / — | 1.39× / —<br>1.92× / — | 21<br>22 | 12 | Three extra committed/trial pairs. Shared confinement envelope. |
| 9 | SteelMP | 2D<br>3D | 1.394 / 0.481<br>12.973 / 5.042 | 175 / 173<br>2999 / 3006 | 21% / 45%<br>44% / 70% | 1.27× / 1.83×<br>1.79× / 3.30× | 56<br>55 | 7 | Two 8-field cyclic histories. |
| 10 | Hardening | 2D | 0.583 / 0.320 | 169 / 170 | 43% / 99% | 1.77× / >10× | 26 | 11 | Plastic strain and accumulated strain pairs plus retain-response flag. 3D kernel exists. |
| 11 | ConcreteSakaiKawashima | 2D<br>3D | 1.359 / 0.505<br>14.888 / 5.291 | 169 / 170<br>2885 / 2892 | 27% / 81%<br>41% / 89% | 1.37× / 5.20×<br>1.69× / 9.02× | 28<br>27 | 6 | Compression envelope and retained tangent at zero strain. |
| 12 | Steel03 | 2D<br>3D | 2.020 / 0.565<br>16.214 / 5.641 | 173 / 173<br>3027 / 3035 | 15% / 30%<br>35% / 51% | 1.18× / 1.44×<br>1.55× / 2.06× | 81<br>68 | 7 | Two 10-field histories, including variable curvature. |
| 13 | Concrete06 | 2D<br>3D | 1.797 / 0.600<br>18.431 / 7.279 | 174 / 175<br>3028 / 3035 | 18% / 53%<br>33% / 55% | 1.23× / 2.12×<br>1.50× / 2.22× | 36<br>37 | 7 | Two 10-field compression/tension histories. Shared parameters. |
| 14 | Fatigue(Steel02) | 2D<br>3D | 1.663 / 0.660<br>22.917 / 6.476 | 170 / 171<br>2885 / 2892 | 14% / 31%<br>29% / 41% | 1.16× / 1.44×<br>1.40× / 1.69× | 66<br>97 | 28 | Steel02 response/history plus a 14-field rainflow state including parameter record. |
| 15 | FRPConfinedConcrete02 | 2D<br>3D | 2.669 / 0.860<br>23.930 / 9.058 | 182 / 180<br>3405 / 3412 | 17% / 46%<br>28% / 55% | 1.20× / 1.87×<br>1.40× / 2.20× | 58<br>55 | 7 | Explicit ultimate point. Two 25-field histories plus previous response and confinement data. |
| 16 | MinMax(Steel02) | 2D<br>3D | 1.569 / 0.533<br>21.276 / 6.153 | 170 / 170<br>2885 / 2891 | 17% / 34%<br>27% / 40% | 1.20× / 1.52×<br>1.38× / 1.65× | 62<br>90 | 28 | Steel02 history plus failure flags and hidden response. Same wrapper sidecar. |
| 17 | ECC01 | 2D<br>3D | 3.232 / 0.915<br>25.913 / 7.903 | 172 / 172<br>2957 / 2964 | 12% / 65%<br>25% / 67% | 1.14× / 2.88×<br>1.33× / 3.06× | 27<br>25 | 7 | Two 5-field histories. Reversal and branch rules. |
| 18 | ASDConcrete1D | 2D<br>3D | 4.631 / 1.623<br>40.637 / 14.095 | 216 / 216<br>3973 / 3980 | 11% / 50%<br>18% / 38% | 1.13× / 2.02×<br>1.22× / 1.61× | 32<br>42 | 8 | Two 9-field responses, damage laws, regularization and IMPL-EX state. |
| 19 | ConcreteCM | 2D<br>3D | 4.774 / 1.354<br>47.665 / 11.434 | 193 / 193<br>3201 / 3209 | 11% / 29%<br>14% / 29% | 1.12× / 1.41×<br>1.16× / 1.42× | 100<br>102 | 7 | Monotonic envelope measured. Two 19-field wall histories allocated. |
| 20 | ReinforcingSteel | 2D<br>3D | 5.574 / 1.507<br>56.425 / 12.770 | 227 / 229<br>4498 / 4504 | 9% / 17%<br>11% / 19% | 1.10× / 1.21×<br>1.12× / 1.23× | 179<br>193 | 7 | Large 68-field nested record with 11 curves and two 11-value arrays. |
| 21 | Concrete07 | 2D | 5.939 / 1.838 | 175 / 176 | 7% / 30% | 1.08× / 1.42× | 103 | 7 | Two 18-field histories. Preserve crack-closure and combined-response semantics. |
| — | Concrete02+Steel02 | 2D<br>3D | 0.230 / 0.074<br>0.854 / 0.302 | 40 / 40<br>102 / 107 | —<br>— | —<br>— | 8<br>3 | 14 / 27 | Already banked. Counts are generic equivalents for Concrete02 and Steel02. |

The omissions below are convergence failures on the shared benchmark
frames. All listed factories passed the release probe.

- **Concrete07, 3D.** The gravity solve or force-based element compatibility
  failed across parameter retries, including runs with a 50-iteration gravity budget.

The ConcreteCM row measures its released monotonic-envelope option. The
cyclic input failed transient convergence in 2D and force-based element
compatibility in 3D. Four cyclic parameter retries failed the 2D screen.
The envelope row characterizes that option’s storage and arithmetic.

#### Recommendation

Prototype compact generic point storage first. Several overhead-heavy
materials use 7–11 live top-level fields. Even ElasticMultiLinear and ElasticPP retain about
2.8 GiB in the 3D frame, while the already-banked control uses 102 MiB.
A small common response record with typed history payloads and
material-specific commit and revert can target both resident size and
the dormant slots visited today. Keep immutable material data shared.
The 8t counters and the Concrete04 cache-hit result justify measuring
memory traffic and repeated section trials alongside the payload size
in that prototype.

Use **ElasticPP, ElasticMultiLinear, ElasticPPGap, 2D Hardening, and
MinMax(Concrete02)** as the first targets. The first three have small
histories, and Hardening already has a 3D kernel to reuse. For MinMax,
test a failure-state sidecar on the existing Concrete02 bank. The same
3D frame with wide limits went from 0.854 to 12.813 s at 1t and from
102 to 2,884 MiB when the wrapper sent its Concrete02 patches down the
generic path. Preserve the committed failure and hidden-response rules.
SteelDRC ranks high on measured overhead, with about one fifth of its
3D samples in the typed reversal-side list copy alone. Reducing that
cost calls for changing the nested history representation. MultiLinear
also keeps mutable per-fiber segment state.

### 2026-12-05 · Compact scalar fiber points

This change moves ElasticPP, ElasticMultiLinear, ElasticPPGap, 2D Hardening,
and MinMax(Concrete02) out of the generic `UniMaterialState` point array while
preserving scalar fiber trial order and geometric-order section reduction.
Concrete04 and Hysteretic also use compact points when their #55 flat banks are
disabled (`STRUT_FIBER_FLAT_HISTORY=0`), giving two direct comparisons against
the #55 banks with the same constitutive material. The existing 3D Hardening
bank takes precedence.

Each compact material stores its committed and trial response (48 bytes)
co-located with its typed mutable history in a single contiguous per-kind
buffer shared across the section's instances. Immutable `UniMaterialDef`
records, initial tangents, and `ElasticPPGapParameters` are deduplicated once
per distinct material definition on the section. A mixed section keeps compact
and generic points in side-by-side pools with a site map from geometric fiber
lanes to instance-local offsets. Uniform-kind sections dispatch once outside
the fiber loop: generic-only sections run directly over
`runtime_other_states.generic` and commit/revert via a flat contiguous loop
in `finish_range`, avoiding per-point site/kind dispatch. Section
`trial_response` caching is enabled whenever a section's fallback sites are
all compact and exclude `ElasticMultiLinear` (which can switch segments when
re-evaluated at a descending knot). MinMax keeps the underlying Concrete02
response and uses two failure flags to decide when to mask that response or
skip a commit or revert.
[Compact scalar history](../src/mojo/sections/fiber_compact_history.mojo)

The 146-field generic point includes 74 top-level list headers and three
more in its inline wall and multilinear histories. Only populated lists
allocate their backing storage. Several other histories sit directly in
every point, including the two-bank soil spring state, fatigue, two
Hysteretic records, and inline optional wrapper and element histories.
Common commit and revert inspect these members even for simple materials.
The ordinary path copies 18 scalar history or response fields, one
Hysteretic record, and three damper fields even when most are dormant.
Material-specific operations also copy active nested history. Moving only
the largest embedded history out of line would leave the list headers and
most of these copies in place.
[Generic state](../src/mojo/materials/uniaxial/core.mojo#L388),
[commit and revert](../src/mojo/materials/uniaxial/ops.mojo#L1724)

On this build, `size_of[UniMaterialState]()` is 3,216 bytes and a leaf
without the component list is 3,184 bytes. The 77 list headers account for
1,848 bytes, the soil spring state for 408 bytes, fatigue for 128 bytes,
and the Hysteretic pair for 96 bytes. The inline optional MinMax, Ratchet,
and coupled-force histories account for another 152 bytes. Empty headers
and inactive inline histories account for most of the cost of even a
history-light material.

The layout table adds constructor-allocated bytes to the inline point size,
excluding shared pool buffers, allocator padding, deduplicated section
definitions, and the 24-byte site map entry shared by every instance of a
section. Co-locating response and history keeps the exact per-point byte
sizes below in a single buffer per populated kind:

| Material | Generic bytes | Generic allocations per point | Compact bytes | Compact allocations per point |
| --- | ---: | ---: | ---: | ---: |
| ElasticPP | 3,216 | 0 | 64 | 0 |
| ElasticMultiLinear | 3,216 | 0 | 56 | 0 |
| ElasticPPGap | 3,272 | 1 | 64 | 0 |
| Hardening | 3,216 | 0 | 80 | 0 |
| MinMax(Concrete02) | 3,216 | 0 | 88 | 0 |
| Concrete04 | 3,296 | 1 | 128 | 0 |
| Hysteretic | 3,216 | 0 | 144 | 0 |
| ReinforcingSteel | 4,864 | 1 | — | — |
| SteelDRC | 4,144 | 3 | — | — |

Paired runs on the 2D and 3D triage frames, measured on the Ryzen 7 9800X3D
with a one-minute load of 2 to 3. The baseline solver is `035c3ec2`, whose
fiber and material code matches `origin/main`. Each row is the median of three
repeats, with binary order alternated between repeats. Section trial counts
come from a separate counted run. Every recorder file matched the baseline
byte for byte, across all materials, dimensions and thread counts.

| Material | Dim | Analysis s, 1t | Analysis s, 8t | RSS MiB, 1t / 8t | Section trials |
| --- | ---: | ---: | ---: | ---: | ---: |
| ElasticPP | 2D | 0.889 → 0.197 | 0.398 → 0.078 | 170 → 37 / 171 → 37 | 911,215 → 641,854 |
| ElasticPP | 3D | 8.926 → 0.965 | 4.081 → 0.311 | 2886 → 112 / 2893 → 119 | 1,156,790 → 863,114 |
| ElasticMultiLinear | 2D | 0.861 → 0.292 | 0.365 → 0.080 | 170 → 37 / 170 → 37 | 979,845 |
| ElasticMultiLinear | 3D | 9.249 → 1.498 | 4.486 → 0.419 | 2886 → 104 / 2892 → 111 | 1,260,620 |
| ElasticPPGap | 2D | 0.974 → 0.230 | 0.411 → 0.086 | 171 → 38 / 172 → 37 | 1,081,285 → 753,391 |
| ElasticPPGap | 3D | 12.335 → 1.638 | 5.258 → 0.520 | 2942 → 112 / 2949 → 118 | 2,095,105 → 1,448,978 |
| Hardening | 2D | 0.658 → 0.134 | 0.336 → 0.054 | 169 → 38 / 170 → 38 | 550,470 → 440,471 |
| MinMax(Concrete02) | 2D | 1.036 → 0.407 | 0.429 → 0.113 | 169 → 39 / 170 → 38 | 1,038,165 → 740,748 |
| MinMax(Concrete02) | 3D | 12.786 → 3.317 | 5.427 → 0.816 | 2885 → 133 / 2892 → 140 | 1,731,370 → 1,212,034 |
| Concrete04 | 2D | 1.417 → 0.535 | 0.524 → 0.144 | 171 → 40 / 172 → 41 | 1,193,065 → 828,454 |
| Concrete04 | 3D | 17.156 → 5.693 | 6.166 → 1.436 | 2957 → 168 / 2964 → 175 | 2,337,780 → 1,603,764 |
| Hysteretic | 2D | 0.974 → 0.487 | 0.354 → 0.108 | 170 → 42 / 170 → 42 | 571,100 → 452,489 |
| Hysteretic | 3D | 10.286 → 3.041 | 4.467 → 0.929 | 2885 → 182 / 2892 → 189 | 992,480 → 775,605 |
| Concrete02+Steel02 | 2D | 0.226 → 0.224 | 0.071 → 0.071 | 40 → 41 / 40 → 41 | 740,212 |
| Concrete02+Steel02 | 3D | 0.839 → 0.861 | 0.299 → 0.315 | 102 → 102 / 112 → 112 | 1,212,018 |
| ReinforcingSteel | 2D | 5.532 → 5.594 | 1.461 → 1.546 | 228 → 228 / 229 → 227 | 776,865 |
| ReinforcingSteel | 3D | 56.515 → 55.326 | 13.010 → 12.988 | 4498 → 4497 / 4505 → 4505 | 1,223,690 |
| SteelDRC | 2D | 2.295 → 2.226 | 1.045 → 1.051 | 210 → 210 / 210 → 210 | 611,425 |
| SteelDRC | 3D | 35.412 → 30.028 | 10.513 → 9.864 | 3811 → 3810 / 3818 → 3818 | 1,004,210 |

Section trials fall for the cached kinds because sections whose fallback
points are all compact, other than ElasticMultiLinear, can reuse their last
trial response. ElasticMultiLinear sections keep the original trial count.

The calibration materials ran with `STRUT_FIBER_FLAT_HISTORY=0` for the
generic and compact columns, and with the default layout for the #55 bank.

| Material | Dim | Generic s, 1t / 8t | Compact s, 1t / 8t | #55 bank s, 1t / 8t | Speedup over generic: compact, bank (1t / 8t) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Concrete04 | 2D | 1.417 / 0.524 | 0.535 / 0.144 | 0.392 / 0.122 | 2.65× / 3.65×, 3.62× / 4.28× |
| Concrete04 | 3D | 17.156 / 6.166 | 5.693 / 1.436 | 1.976 / 0.599 | 3.01× / 4.29×, 8.68× / 10.29× |
| Hysteretic | 2D | 0.974 / 0.354 | 0.487 / 0.108 | 0.583 / 0.127 | 2.00× / 3.29×, 1.67× / 2.79× |
| Hysteretic | 3D | 10.286 / 4.467 | 3.041 / 0.929 | 3.155 / 0.841 | 3.38× / 4.81×, 3.26× / 5.31× |

The compact layout is faster than the Hysteretic bank at 1t and within 10% at
8t. The Concrete04 bank stays
2.4 to 2.9 times faster in 3D at equal section trial counts, so it keeps
precedence.

The generic controls, which this change does not route through compact
storage, stay within noise. The 3D SteelDRC baseline ran slower than both
other builds in the same session. A design that dispatched on material kind
for every point, measured in the same session, was 1.2 to 3.3 times slower
than this layout at 1t on the compact materials, at the same trial counts.

### Merge with the full command coverage (#49) at `f7c032a3`

Measured 2026-12-03 on the Ryzen 7 9800X3D, after main took #49 (`002eb179`) and this work was merged with it. The 1-minute load was 1.2 to 4.4. Builds: `c7a3df51` is main's solver before #49 (the three commits between them do not touch `src/mojo`), `a7c02920` is the previous section before the merge.

Mega-tall, 40 steps, analysis time, best of three interleaved rounds at 8 threads and of two at 1 thread:

| Build | 8 threads | 1 thread |
| --- | ---: | ---: |
| main before #49 (`c7a3df51`), second session | 26.64 s | 54.88 s |
| main (`002eb179`), second session | 27.63 s | 57.40 s |
| main (`002eb179`) | 27.99 s | 58.11 s |
| Previous section before the merge (`a7c02920`) | 16.14 s | 36.71 s |
| Merged (`f7c032a3`) | 17.45 s | 38.97 s |

So the merged build is 1.60 times faster than main at 8 threads and 1.49 times at 1 thread, and #49 costs the mega-tall 1.0 to 1.3 s at 8 threads and 2.3 to 2.5 s at 1 thread on either side of the merge.

The published benchmarks were then rerun with `scripts/run_benchmarks.py --engine strut`, each run alone on an idle machine, with recorders removed. 510-step mega-tall: 282.9 s at 8 threads and 710.4 s at 1 thread, against 502.3 and 1,066.1 s published at `86cfbe4`; a second pair of runs gave 285.0 and 711.8 s. Peak resident memory is 5.40 and 5.33 GiB, up from 4.24 and 4.20 GiB at `86cfbe4`. 40-step mega-tall: 16.95 and 38.68 s (25.6 and 55.2 s published). `rc_frame3d_force_5x5x8` 0.274 and 0.824 s (0.379 and 0.821 s), `rc_frame3d_disp_pdelta_5x5x8` 0.272 and 0.758 s (0.488 and 0.797 s). The 14 example cases over one second total 6.25 and 14.7 s, slower than the 5.85 and 14.2 s published at `fb7ded9`: on those small models #49 costs more than this work gains. A first attempt at these runs was thrown away: `gvfsd-metadata` was spinning on one core and the 510-step run took 310 s at 8 threads.

`scripts/ci_benchmark.py compare`, 14 timed cases:

- **main against `c7a3df51`: geometric mean +7.8%.** The three generated 2D fiber frames are 9.6 to 11.1% slower (`rc2d_force_fiber` 85.9 → 94.9 ms), Ex5 dynamic sine 14.9% (276 → 317 ms), `elastic2d_transient_nonlinear_sparse` 8.6%, the mega-tall slices 3.5 to 5.1%, and `opensees_example_ex1a_canti2d_push` goes from 3.30 to 4.79 ms. The 3D fiber frames, the shell wall and the band cases are within 2.1%. The gate passes because it fails only on a single case above 15% twice.
- **merged against main: geometric mean −2.3%**, with no case more than 1.4% slower (`megatall_slice_sparse_t4` −6.6%, `shell_wall_sparse` −6.4%, `ex1a` −15.0%).

Three cases outside that suite lost far more to #49 (`scripts/ab_compare.py`, `c7a3df51` → main, wall time, best of 3):

- `opensees_source_dynamic_shell` 0.728 → 2.576 s and `opensees_source_dynamic_shell_2` 0.064 → 0.241 s. On `c7a3df51` they run in `run_transient_linear`, which factors once; on main they run in `run_transient_nonlinear`, and 43% of the cycles are in `try_factorize_loaded`.
- `opensees_example_mrf_dynamic_concentrated` 990 → 1,405 ms of analysis and `mrf_panel_zone_pushover` 776 → 927 ms. On main 9.3% of the cycles are in `SectionInput.__deinit__` and 2.7% in `ElementInput.__deinit__`, which the parent's profile does not show, so records of those types are now copied and destroyed during the analysis. Where the copies are made was not traced.
- `opensees_source_arc_length_02` 0.757 → 0.929 s, not profiled.

Where #49's cost comes from was profiled on its branch head before it merged, and the same code is on main: `UniMaterialPointState` grew from 87 to 145 fields and `_commit_point`, `_revert_point` and `_set_trial_component` from 23, 20 and 41 branches to 69, 67 and 98; `_assemble_frame2d_native_soa_indices` checks per element for thermal, shear, P-Delta-load and cooling variants and went from about 2.2% to 8.1% of `rc2d_force_fiber`; on the mega-tall slice instructions rose 2.3% and cache misses 9.7%. None of it is addressed here.

Merging needed two changes beyond the textual conflicts. Main's HHT endpoint weighting and operator-split path read the inertia force M a of the last residual, so `newmark_residual` stores it per row again. Main passes a thermal profile to the 3D fiber trial evaluation, which this work had split into an indexed function, so the profile is passed through. A full compile takes 3.8 minutes and peaks at 8.8 GiB (main 8.5 GiB).

How it was checked: every validation case against main with a raw-byte comparison of every recorder file, at 8 threads, at 1 thread, and at 8 threads with `STRUT_FIBER_DEFER_HISTORY=1`. 932 of 934 cases are identical in each sweep. The other two are the full 2,000-step mega-tall, which exceeds the 150-second cap on both builds, and `gallery_hexaextrusion_hexa`, which differs by 7.2e-12 because of the multilevel ordering, as before. On the 40-step mega-tall the merged build differs from main by at most 9.1e-10 of each file's peak, the same ordering effect as before the merge (9.4e-10). #49 itself moves that model: main differs from `c7a3df51` in all 371 recorder files by up to 4.6e-11 of the file peak, which a tolerance comparison does not show. `STRUT_MOJO_ASSERT=safe uv run run_tests.py` passes (1,358 unit and JSON tests, 1,019 parity tests, 21 skips, 7 expected failures).

Open:

1. **Recover #49's cost on existing models.** In order of size: find why the two `dynamic_shell` scripts no longer take the linear transient driver; remove the `SectionInput` and `ElementInput` copies made during the analysis; classify elements once at model build so the 2D frame loop does not test for the new variants per element; keep the state of the original uniaxial materials out of the enlarged `UniMaterialPointState` and its 69-branch commit.
2. **The benchmark gate has no aggregate limit.** A change that slows every case by 8% passes. A limit on the geometric mean would have caught this.

### 2026-12-06 · OpenSees with `UmfPack` as a stronger mega-tall baseline

Measured 2026-12-06 22:40 to 2026-12-07 01:57 on the Ryzen 7 9800X3D (8 cores, 30 GB), OpenSees 3.8.0 (the pinned conda build), Strut at `14b30a7c` with Mojo 1.2.0. Each run started only when the 1-minute load was below 1.0; the start loads were 0.61 to 0.99. Another worktree's build overlapped the end of UmfPack 1-thread run 3 (load 3.46 at its end, 18:01 against 17:15 and 17:28), which is not the median. The published OpenSees time of 1,765.7 s for the model as written (`SparseSYM`) is unchanged.

The input is the standard 40-step mega-tall (10 gravity and 30 transient steps) with only `system SparseSYM` changed to `system UmfPack` in both stages. The tolerance (`NormDispIncr 0.05`), iteration limits, fallback chain and the model's own test print flags (1 in gravity, 2 in the transient stage) are those of the published run, so the timed runs print as much as the published one did. The OpenSees runs used the Tcl and timing wrapper that `run_benchmarks.py` generates, run directly under `/usr/bin/time -v` for wall time and peak RSS. Strut used the standard case with `SparseSYM`.

| Configuration | Wall, 1 BLAS thread | Wall, default BLAS threads | Newton iterations | Factorizations | Fallbacks | Peak RSS |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| OpenSees + `SparseSYM` (as published) | 1,765.7 s (published); 1,724.9 s in one count run | not measured | 50 (2 per gravity step, 1 per transient step) | 40, inferred | none | 3.32 GiB |
| OpenSees + `UmfPack` | **1,047.8 s** (1,035.4 / 1,047.8 / 1,081.1) | **1,002.4 s** (1,015.8 / 1,002.4 / 993.1) | 50 (same per step) | 40, inferred | none | 4.34 GiB |
| Strut, 1 thread | 39.94 s (median of 3) | | 50 | 40 | none | 6.27 GiB |
| Strut, 8 threads | 18.30 s (median of 3) | | 50 | 40 | none | 6.33 GiB |

- UmfPack is 1.69 times faster than SparseSYM in OpenSees at one BLAS thread, and default BLAS threads (16 OS threads, about 2.7 cores busy) save another 4%. Against UmfPack at one BLAS thread, Strut is 26.2 times faster on one thread and 57.3 times faster on eight; against UmfPack with default threads, 25.1 and 54.8 times.
- Every OpenSees run, with either system, converged at every step on the first attempt: `KrylovNewton` in gravity and `NewtonLineSearch 0.75` with `NormDispIncr` in the transient stage. No `failed to converge` warning was printed, so no step reached the fallback chain. The per-step iteration counts are identical in all seven OpenSees runs.
- OpenSees does not report factorizations. `KrylovNewton` forms the tangent once per step at two iterations (`KrylovNewton.cpp:162`, re-forming only past `maxDim`), and `NewtonLineSearch` once per iteration, which gives 10 + 30 = 40. Strut's count comes from its profile build (`tangent_factorizations`).
- Strut's iteration and factorization counts and peak RSS come from the `STRUT_PROFILE=1` build with `--profile`, one run each at 1 and 8 threads (42.4 s and 22.2 s wall). Its wall times come from the normal build through `run_benchmarks.py`. Strut has no per-step iteration output, so the per-step split of its 50 iterations is not recorded.
- Peak RSS is `Maximum resident set size` from `/usr/bin/time -v`. For OpenSees + UmfPack it is the largest of the six runs; they agreed within 9 MiB.

Commands (`$B` is `benchmark/.tmp/umfpack_baseline`, `$OS` the pinned OpenSees binary):

```bash
uv run scripts/build_megatall_benchmark_case.py
uv run scripts/build_megatall_benchmark_case.py --system UmfPack
# Tcl and timing wrapper exactly as run_benchmarks.py writes them
#   (scripts/run_benchmarks.py: _prepare_benchmark_case(..., reference=True, strut=False)).
cd $B/runs/<run>   # a fresh empty directory per run
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -v -o time.txt \
  $OS $B/prep/tcl/megatall_model1_40steps_umfpack/__strut_benchmark.tcl
env -u OPENBLAS_NUM_THREADS -u OMP_NUM_THREADS /usr/bin/time -v -o time.txt \
  $OS $B/prep/tcl/megatall_model1_40steps_umfpack/__strut_benchmark.tcl
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -v -o time.txt \
  $OS $B/prep/tcl/megatall_model1_40steps/__strut_benchmark.tcl   # SparseSYM counts
uv run scripts/run_benchmarks.py --engine strut --strut-single-thread --repeat 3 --no-archive \
  --output-root $B/strut_results \
  --cases benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json
STRUT_PROFILE=1 uv run python scripts/build_mojo_solver.py
STRUT_THREADS=1 build/strut/strut_profile \
  --input benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json \
  --output $B/strut_profile_1t/out --profile $B/strut_profile_1t/profile.json   # and STRUT_THREADS=8
```

Iterations were counted from each OpenSees run's stderr: one `iteration: N` line per iteration followed by a blank line at convergence in gravity (print flag 1), and one line with the converged count per transient step (print flag 2).

### 2026-12-08 · Speed-up prototypes on `34dd11dd`

Twenty-five prototypes tested the ideas in [the speed-up research](./research/strut-10x-speedup.md) against `main` at 34dd11dd. Each one was checked byte for byte on all 950 output-writing cases, at 1 and 8 threads. Each was timed with quiet, interleaved A/B runs, and the result is the median paired speedup. The changes worth keeping get their own rows as they land. The rows below are the ones not to rebuild, plus one open lead. The RC-frame throughput row was measured on 6eee10ed.

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-08 | Zero only the Rayleigh link slots each step instead of the whole 20.8 MB array. | Mega-tall 1.00x at 1t and 8t. | rejected |
| 2026-12-08 | `madvise(MADV_HUGEPAGE)` on every large mapping, not only the solver buffers. | No gain over advising the solver buffers alone. | rejected |
| 2026-12-08 | Krylov iterations against a stale factorization instead of refactoring. | The 1-thread solver replay ran 1.5–1.7x faster. At 8t it ran 0.44–0.74x, because one factorization costs less than 6–10 triangular solves there. Round-off differences. | rejected |
| 2026-12-08 | Relaxed supernode amalgamation, and choosing the ordering from a portfolio. | Small gains, with round-off differences. | rejected |
| 2026-12-08 | Blocked, register-tiled BandGeneral elimination. | Slower on Ex8, because 70% of its multipliers are zero. | rejected |
| 2026-12-08 | Non-temporal stores for the Concrete02 trial bank, and lazy loads of the previous trial. | Non-temporal stores ran 30–40% slower at 8t; the fiber sweep is not DRAM-bound here. Lazy loads were within noise. | rejected |
| 2026-12-08 | A shorter runtime busy-wait for idle workers. | 0.99–1.00x. | rejected |
| 2026-12-08 | Per-material-kind batches for uniaxial commit and revert, on top of per-point tag dispatch. | 0.997x at 1t and 1.008x at 8t over tag dispatch alone. | rejected |
| 2026-12-08 | Hoist `D·dvol` and `stress·dvol` out of the MITC4 Gauss-point loops. | Exact. 1.18 G fewer instructions (0.17 s at 1t on the mega-tall), under the 2% bar. | rejected |
| 2026-12-08 | `perf/sparse-assembly-data-movement`, rebased onto 34dd11dd. | Mega-tall 0.979x at 1t and 0.944x at 8t, with round-off differences. | rejected |
| 2026-12-08 | Eight concurrent 1-thread runs of the RC fiber frame, instead of eight 8-thread runs back to back. | 2.72–2.82 s against 2.62–2.71 s, so no throughput gain; both saturate memory. Four 2-thread mega-tall runs do gain (1.81x analyses per hour). | rejected |
| 2026-12-08 | Skip matrix work that no step reads (spikes S08 and S22). BandGeneral starts with partial pivoting after a factorization that exchanged rows; each row update stops at LAPACK's `ju`, so a factorization without exchanges is the unpivoted one bit for bit. ModifiedNewton and BFGS `-initial` keep their factors while the effective matrix is bit-identical. The Rayleigh link filter is assembled only for the damping term that reads it. Iterations that keep their tangent, and the accepted-state sweep at Newmark commits, evaluate elements into the null sink, except in models with thermal shells. | Quiet `abtime`, paired, against `24e63d3a`, 5 rounds: `ex8_push` 1.857 → 1.727 s at 1t (1.076×, range 1.074–1.091) and 1.034 → 0.904 s at 8t (1.144×, 1.121–1.156); `mrf_pz` 0.823 → 0.757 s (1.089×) and 0.815 → 0.758 s (1.073×); `ex8_cycle` 1.021× (under the 3% bar) and 1.040×. Mega-tall, 2 rounds: 40.89 → 40.14 s at 1t (1.019×, under the 2% bar) and 19.07 → 18.64 s at 8t (1.023×). Parity IDENTICAL 950 at 1 and 8 threads. | kept |
| 2026-12-09 | Keep the factors of bit-identical matrices on every solver path (spike S03). The linear solver backend remembers the matrix behind its current factors and keeps them when the next one has the same bits: a 64-bit hash filters, an exact comparison of the bit patterns decides. BandGeneral, BandSPD, ProfileSPD and FullGeneral factor into their own buffers, so loading a matrix keeps the factors. The transient drivers fold the hash into forming K_eff. Every path pauses hashing for 8 to 64 factorizations after four misses in a row, and a paused driver forms K_eff without the hash, so a model whose matrix keeps changing does `main`'s work. Replaces the ModifiedNewton `-initial` reuse from the previous row. | Quiet `abtime`, paired, 1t, 5 rounds, against `9cf51d67`: `dyn_shell` 2.112 → 1.006 s (2.10×, range 2.02–2.11); `mrf_dyn` 1.246 → 1.128 s (1.11×, 1.10–1.11), which keeps 69,689 of 70,180 factorizations. CI's six comparison cases, quiet, 9 alternating runs each: geomean −0.4% (95% CI −0.8 to +0.3%), every case within 1.2% with a CI that covers 0 or stays under 1%. Earlier, against `24e63d3a`: `soil` and `ex8_push` noise, mega-tall 0.998× at 1t and 0.996× at 8t. Parity IDENTICAL 950 at 1 and 8 threads. | kept |
| 2026-12-09 | Vectorize the pivoted BandGeneral elimination (spike S22). Each step copies column k into the solve scratch, finds the pivot with a vector maximum that keeps the scalar scan's rules (the first largest magnitude wins, a NaN never wins, a NaN diagonal stays the pivot), and forms the multipliers with one vector division, stored only where the solve reads them. When the 3 kl + 1 columns a row can reach are at least n, the LU rows are n wide (Ex8: 174 slots instead of 487). Each `analyze` starts pivoted when the previous one ended with row exchanges, so live loops also keep the pivoted start of the 2026-12-08 row. The blocked elimination above stays rejected. | Quiet `abtime`, paired, 5 rounds, against the previous row (`ddd9e1c9`) and `main` (`9cf51d67`): `ex8_push` 1.738 → 1.576 s at 1t (1.11×, range 1.09–1.11; 1.11× over `main`) and 0.904 → 0.756 s at 8t (1.20×, 1.18–1.21); `mrf_pz` 0.755 → 0.635 s at 1t (1.19×, 1.18–1.20) and 0.757 → 0.637 s at 8t (1.19×, 1.18–1.21); `ex8_cycle` 5.539 → 4.870 s at 1t (1.14×, 1.14–1.14) and 3.344 → 2.765 s at 8t (1.21×, 1.19–1.22). A run on `b2e7cd2f` split `ex8_cycle`: the kernel alone gave 1.08× at 1t and 1.12× at 8t, and carrying the pivoted start across `analyze` calls 1.04× and 1.10× more. Parity IDENTICAL 950 and `ex8_cycle` at 1 and 8 threads. The 78 GFlop/s in the 2026-12-03 BandGeneral row is a dense-equivalent rate: S22 counted 0.64 of the 3.44 MFlop a dense band would take per Ex8 factorization, about 14 GFlop/s. | kept |
| 2026-12-09 | Run Auto's ordering candidates side by side, and the large set-up passes on blocks (spike S13). RCM runs first, because it alone decides whether any other candidate is needed. Then AMD, the hub-aware AMD variants and the multilevel candidate run at once within `STRUT_THREADS`, the multilevel partition splits its top two levels over the threads left, and the serial rules pick from them, so the choice does not depend on the thread count. AMD keeps 32-bit quotient-graph lists. The pattern rows (counted, then written in place and sorted), the element slots, the SparseSYM load, K_eff when the reuse hash is paused, the link-filtered Rayleigh values, and large zero and copy passes run on blocks of rows or slots. | Quiet `abtime`, paired, against `f1181816`, 2 rounds: mega-tall 13.066 → 11.737 s at 8t (1.113×, range 1.111–1.116) and 34.73 → 34.57 s at 1t (1.005×, under the 2% bar). `ab_compare.py --phases` at 8t: `linear_symbolic_us` 740 → 285 ms, a third of the gain; the rest is in untimed set-up and per-iteration passes, and `linear_factor_us` does not move. User CPU 52.5 → 58.0 s at 8t: workers woken for the new passes spin before they sleep. `rc_force` and `rc_disp`, 5 rounds: within 1.4% at 1t and 8t, under the 3% bar. Peak RSS 3,705–3,720 → 3,663–3,670 MiB at 8t, unchanged at 1t; the spike had added 129 MiB at 8t. Parity IDENTICAL 950 at 1 and 8 threads, and 973 with the newer cases at 8t. | kept |
| 2026-12-09 | Factor each multi-lane supernodal front with 16 or more external rows as one phase of row-block tasks, and run the backward solve over the factorization DAG (spike S11). Cut at analysis by work, the first tasks split the diagonal block's rows and apply their updates; the last of them factors the diagonal block and publishes each 16-column pivot block. External row blocks zero, scatter and update their own rows, then solve them and apply the trailing updates one pivot block behind, spinning up to 50 µs and then parking on a futex while they wait. Every entry keeps `factor_panel`'s operation order. The per-pivot-block solve phase is gone; fronts with fewer external rows keep the trailing-update phase. After the serial forward pass, workers take DAG nodes top down, each following one child and handing out the rest, when the solve reads at least 1 M factor entries, 8,192 per node, and no root path holds three quarters of them. | Quiet `abtime`, paired, against `7165c7ef`, 2 rounds: mega-tall 10.543 → 10.064 s at 8t (1.048×, range 1.047–1.048) and 31.30 → 31.22 s at 1t (1.002×). `ab_compare.py --phases` at 8t: `linear_factor_us` 2,688 → 2,480 ms, `linear_solve_us` 1,126 → 865 ms, voluntary context switches −62%. User CPU at 8t 54.0–54.3 → 54.6–54.7 s; peak RSS unchanged. `rc_force` and `rc_disp`, 5 rounds: within noise at 1t and 8t. Whole solves at 8t in a quiet loop, serial against DAG backward pass: mega-tall 23.9 → 19.4 ms; synthetic lattices of 0.5–7.8 M factor entries 1.03–1.55×, under 0.1 M 0.70–0.92×, and a tall column of 1,982 tiny DAG nodes 0.78×, which the node rule keeps serial. Beside another 8-thread mega-tall, under load 14–19 (indicative): factorization 4.18–4.45 s against 4.09–4.76 s, solves 1.37–1.69 s against 2.16–3.20 s. The replayed mega-tall trace gives the same factor and solution bits at 1, 2, 4 and 8 threads. Parity IDENTICAL 950 at 1 and 8 threads, and 976 with the newer cases at 8t. | kept |
| 2026-12-09 | Register-tile the supernodal LDLᵀ update kernels without changing any entry's operations or their order (spike S21, lever 1). Scalar incoming updates apply up to eight source columns per pass over each run of target rows, with masked vectors for runs shorter than a vector, instead of a target pass per rank-4 or rank-1 group and scalar short runs. A full 16-column pivot block solves its rows in registers, two vectors at a time where 32 vector registers hold them, instead of column AXPYs. Edge tiles of blocked updates (partial rows or columns, or on the diagonal) load and store in place with masks or masked gathers and scatters instead of through a zeroed staging tile. Full tiles whose target rows form at most three runs per half move as masked runs instead of a gather and scatter. Not ported: the spike's vector B pack (#83's pack already does it), its two-level in-panel blocking (within noise), and its class-B relaxed amalgamation and ordering portfolio. | Quiet `abtime`, paired, against `d07180b`, 2 rounds: mega-tall 28.62 → 26.53 s at 1t (1.079×, range 1.076–1.082) and 10.35 → 10.12 s at 8t (1.023×, 1.016–1.030). `ab_compare.py --phases`: `linear_factor_us` 14,083 → 12,265 ms at 1t and 2,425 → 2,198 ms at 8t, the whole saving. Replay of the 40 captured mega-tall tangents, quiet, 2 rounds: 355.1 → 310.3 ms per factorization at 1t (1.142×, 1.136–1.148) and 61.3 → 55.7 ms at 8t (1.108×, 1.105–1.111); `x86-64-v3` builds 666.5 → 630.4 ms (1.055×) and 107.1 → 101.7 ms (1.046×), so no path is gated on AVX-512. The replay gives `main`'s factor and solution bits at 1, 2, 4 and 8 threads, native and `x86-64-v3`. Parity IDENTICAL 950 at 1 and 8 threads, and 976 with the newer cases at 8t. | kept |
| 2026-12-08 | Keep tiny models on one thread, with a 64k-work serial floor. | Under 16 busy loops, Ex8 EQ went from 4.20 s to 0.95 s. Ex7 EQ and the soil column did not improve: they stay 5–6x slower at 8t than at 1t under load. | open: find the blocking region, then calibrate the floor per call site |
| 2026-12-08 | `strut_parallelize` gives each task a pointer to the caller's closure, instead of starting it from a local closure whose captures the compiler could reuse before the join. A lifetime fix that S04's bounds-checked run exposed, not a speed-up. | The bounds-checked mega-tall with S04 at 8t completes instead of exiting 139. Release outputs byte-identical on all 950 cases at 1t and 8t. Mega-tall 1.004x at 1t and 0.997x at 8t, `rc_force` 1.000x at 1t and 8t (`abtime`, quiet, paired; no change). | kept |

### 2026-12-09 · Published benchmark refresh at `d5fd4466`

Strut re-run on the published cases after the 2026-12-08 and 2026-12-09 changes above, on the Ryzen 7 9800X3D, Mojo 1.2.0, assertions off. Wall time with recorders, median of 3 runs at 1 and 8 threads, through `run_benchmarks.py --engine strut --strut-single-thread`. OpenSees was not re-run, so the published OpenSees times are those of 2026-12-06. Results are in [benchmark-opensees-examples.md](./benchmark-opensees-examples.md).

| Case | 2026-12-06 1t | Now 1t | 2026-12-06 8t | Now 8t |
| --- | ---: | ---: | ---: | ---: |
| Mega-tall, 40 steps | 40.9 s | 27.7 s | 19.6 s | 10.7 s |
| `rc_frame3d_force_5x5x8` | 0.815 s | 0.686 s | 0.287 s | 0.243 s |
| `rc_frame3d_disp_pdelta_5x5x8` | 0.761 s | 0.649 s | 0.306 s | 0.281 s |
| 23 validation cases over 1 s, total | 33.3 s | 20.8 s | 24.8 s | 16.0 s |
| `opensees_source_dynamic_shell` | 2.32 s | 0.964 s | 2.34 s | 0.965 s |
| `ex8_genericframe3d_analyze_static_push` | 2.89 s | 1.49 s | 1.68 s | 0.779 s |
| `total_stress_single` (soil column) | 3.27 s | 1.69 s | 1.39 s | 1.08 s |
| `gallery_validation_basic_test_sdof` | 6.00 s | 3.69 s | 6.04 s | 3.70 s |

The two SDOF cases are still the only published cases where Strut takes longer than OpenSees (3.08 s), now by about 0.6 s instead of 2.9 s.

## OpenSeesPy end-to-end baseline

Measured 2026-11-30 on a Ryzen 7 9800X3D with one worker per engine,
CPython 3.12.15, the OpenSeesPy 3.8.0.0 wheel, and the Mojo 1.2.0
CPU extension with assertions disabled. Each backend had one warmup
and three measured subprocess runs per case. All 276 measured runs
matched the Python oracle.

| Workload | OpenSeesPy median wall (ms) | Strut median wall (ms) | OpenSeesPy / Strut |
| --- | ---: | ---: | ---: |
| 14-story fiber frame, 150 Newmark steps | 391.13 | 128.70 | 3.04× |
| 945-node truss grid, 20 static steps | 195.92 | 146.39 | 1.34× |
| Elastic bar, 4,000 single-step calls | 112.63 | 106.01 | 1.06× |
| Elastic bar, one 4,000-step call | 117.14 | 60.75 | 1.93× |

The median of the case startup medians was 106.6 ms for OpenSeesPy and
50.5 ms for Strut. The backend imports accounted for 77.5 ms and 21.0 ms,
respectively. After subtracting startup per sample, the elastic bar's
single-step loop took a median 20.4 ms with OpenSeesPy and 45.6 ms with
Strut. Its batch took 10.6 ms and 11.7 ms, respectively. These intervals
include the recording proxy and process teardown. The full table includes
spread and import time for every case.
[Python benchmark results](../benchmark/README.md#cpu-results-2026-11-30)

### Python recorder publishing

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-05 | Track published byte offsets and append new rows to Python recorder files and solver scratch files after `analyze` (#53). | `bench_fiber_wall_loop` 10.118 → 0.735 s and `bench_fiber_wall_batch` 0.381 → 0.296 s. Both passed OpenSeesPy parity at 1t, with three measured runs after one warmup. The 800-call force-only repro went from 69.4 → 0.810 s of analysis time. | kept |

## Same-model Tcl and Python CPU benchmarks

Measured on the Ryzen 7 9800X3D with OpenSees Tcl 3.8.0, OpenSeesPy
3.8.0.0, CPython 3.12.15 and Mojo 1.2.0 with `STRUT_MOJO_ASSERT=none`.
Each median uses three fresh processes after one warmup. OpenSees uses
one BLAS/OpenMP thread throughout. Strut runs with one worker and with
`STRUT_THREADS` unset (eight performance cores). One-minute system load
readings during the study ranged from roughly 1.7 to 4.0.

### End-to-end comparison

Times are seconds. Pairs give one Strut worker / the default worker count.
OpenSees Tcl ran in a fresh process for each sample. The listed Strut Tcl
path is the one selected by the benchmark runner. The Python port timings
below use the branch head before the modal optimization. Single
OpenSees values apply to both Strut thread settings.

| Case | Strut Tcl path | OpenSees Tcl | Strut Tcl | OpenSeesPy | strut.opensees | Tcl speedup | Python speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rc_frame3d_force_5x5x8` | generated JSON | 6.053 | 1.011 / 0.545 | 15.651 / 15.462 | 1.101 / 0.568 | 5.99× / 11.10× | 14.22× / 27.24× |
| `rc_frame3d_disp_pdelta_5x5x8` | generated JSON | 6.397 | 1.008 / 0.674 | 15.821 / 15.765 | 1.063 / 0.680 | 6.34× / 9.50× | 14.89× / 23.17× |
| `ex5_frame2d_analyze_static_push` | live | 2.542 | 0.256 / 0.182 | 7.591 / 7.566 | 0.249 / 0.172 | 9.93× / 13.94× | 30.53× / 44.03× |
| `ex6_genericframe2d_analyze_static_push` | live | 1.920 | 0.118 / 0.058 | 5.879 / 5.906 | 0.159 / 0.103 | 16.32× / 33.37× | 36.91× / 57.20× |
| `ex7_frame3d_analyze_dynamic_eq_uniform` | batch | 3.446 | 0.492 / 0.209 | 10.278 | — | 7.01× / 16.45× | — |
| `ex7_frame3d_analyze_dynamic_eq_bidirect` | batch | 3.633 | 0.512 / 0.218 | 10.707 | — | 7.10× / 16.66× | — |
| `ex8_genericframe3d_analyze_dynamic_eq_uniform` | batch | 2.977 | 0.562 / 0.324 | 8.076 | — | 5.29× / 9.19× | — |
| `ex8_genericframe3d_analyze_static_push` | batch | 7.150 | 3.170 / 1.912 | 21.179 | 3.220 / 1.993 | 2.26× / 3.74× | 6.58× / 10.63× |
| `total_stress_single` | batch | 11.076 | 3.507 / 1.691 | 23.124 | — | 3.16× / 6.55× | — |

The standalone RC cases also ran as native Tcl in both modes. Their
50×3 roof displacement arrays were numerically identical between modes
at both thread settings.

| Strut Tcl mode | RC force, 1t / default (s) | RC disp/PDelta, 1t / default (s) |
| --- | ---: | ---: |
| Generated JSON, staged analysis | 1.011 / 0.545 | 1.008 / 0.674 |
| Native Tcl, batch staged analysis | 1.018 / 0.587 | 0.998 / 0.594 |
| Native Tcl, live session | 1.021 / 0.544 | 0.986 / 0.593 |

Forced batch capture on Ex5 and Ex6 skipped the real retry path and
wrote 1,010 and 110 rows. Both the live Tcl scripts and Python ports wrote
1,011 and 111. The resulting forced-batch timings of 170 / 94 ms and
105 / 48 ms describe those shorter histories.

### Time inside the analysis calls

OpenSees Tcl times `analyze` and `eigen` through the benchmark wrapper.
Strut staged runs emit `analysis_time_us.txt`. The live Tcl runner lacks
an analysis-only timer. Python timings surround individual backend calls
and exclude the recording proxy's argument and return snapshots. Analysis
calls can include solver initialization and recorder work.

| Case | OpenSees Tcl | Strut Tcl, 1t / default | OpenSeesPy | strut.opensees, 1t / default |
| --- | ---: | ---: | ---: | ---: |
| `rc_frame3d_force_5x5x8` | 5.873 | 0.944 / 0.479 | 15.315 / 15.137 | 1.029 / 0.496 |
| `rc_frame3d_disp_pdelta_5x5x8` | 6.197 | 0.943 / 0.607 | 15.450 / 15.399 | 0.991 / 0.607 |
| `ex5_frame2d_analyze_static_push` | 2.517 | — / — | 7.460 / 7.439 | 0.171 / 0.094 |
| `ex6_genericframe2d_analyze_static_push` | 1.905 | — / — | 5.755 / 5.782 | 0.098 / 0.040 |
| `ex7_frame3d_analyze_dynamic_eq_uniform` | 3.424 | 0.465 / 0.186 | 10.148 | — |
| `ex7_frame3d_analyze_dynamic_eq_bidirect` | 3.606 | 0.482 / 0.192 | 10.581 | — |
| `ex8_genericframe3d_analyze_dynamic_eq_uniform` | 2.954 | 0.512 / 0.278 | 7.945 | — |
| `ex8_genericframe3d_analyze_static_push` | 7.123 | 3.139 / 1.882 | 21.058 | 3.084 / 1.857 |
| `total_stress_single` | 11.019 | 3.431 / 1.614 | 23.002 | — |

OpenSeesPy startup through import took 104–110 ms and the import itself
took 76–77 ms on the frame ports. Strut Python startup took 48–50 ms and
its import took 19–20 ms. These costs are included in the wall table.
An `exit` script took 5.3 ms in OpenSees Tcl, 6.7 ms in Strut batch Tcl,
and 6.9 ms in Strut live Tcl. This screen isolates process and frontend
startup.

### Port parity

The OpenSeesPy ports of the RC frames, Ex5, Ex6, and the total-stress
column match the OpenSees Tcl retained file histories step by step. The
two Ex7 ports pass the Tcl manifests' strict gravity prefix and response
criteria. Worst normalized response error was 5.02e-08 for uniform
excitation and 1.39e-08 for bidirectional excitation against a limit
of 1e-3. Ex8 passed the same criteria with errors of 7.94e-06 for the
earthquake and 2.01e-06 for the pushover. The source Ex8 model uses a
12×12 core patch and eight subdivisions along the cover faces. Ex7
uses 20 for both. Correcting an initial Ex8 port that used Ex7's grid
reduced the OpenSeesPy earthquake wall time from 17.82 s to 8.08 s.

The frame ports omit the plot and XML visualization outputs disabled
by the Tcl harness. They also omit the Drift file because the 3.8.0.0
recorder factory rejects its Tcl arguments. The two RC frames and the
planar pushovers pass the Python oracle. The three earthquake ports
switch from Penalty gravity to Transformation for the transient phase.
The Strut session rejects the handler change with `constraints:
unsupported constraints after the session opened`. The soil column
adds transient recorders after a sampled set was active for gravity.
Strut rejects that with `recorder: unsupported changed sampled recorder
set`. The full 59 MiB OpenSeesPy soil histories are generated under
`.tmp/openseespy-reference-recorders`. The repository holds the call
trace and all 22 recorder SHA-256s.

Ex8 static also passes the Python oracle. It compares all call arguments
and return values and uses the Tcl manifest's recorder layout, strict
gravity prefix, and response criteria. The largest normalized recorder
error was 7.50e-05. The ordinary stepwise comparison reached a 1.06e-09
cross-axis displacement difference at row 56. Forcing the original
Ex7 and Ex8 Tcl scripts through the live session aborts in gravity
with `BandGeneral matrix is singular or near-singular`. Forcing the soil
script through live Tcl reaches the same sampled-recorder restriction
as Python.

Recreate the staged Tcl recording outputs with
`scripts/run_benchmarks.py --strut-single-thread` and the
case manifests or generated JSON files. The two RC generators are listed
in the benchmark README. Generate any missing local soil histories with
`uv run scripts/generate_openseespy_references.py total_stress_single`.
Then run `uv run scripts/compare_openseespy_ports.py RESULTS_ROOT`. The
cross-check uses the recorder layouts and tolerances from the Tcl
verifier, including its response mode for the diaphragm examples.
Regenerating the Ex8 static reference also uses the CPU Tcl build to
capture its recorder layout.

### What accounts for the timing differences

1. **Reference solver distribution.** The stock OpenSeesPy wheel spends
   5.75 s inside `analyze()` on Ex6 and 15.32 s on RC force. The Tcl 3.8.0
   binary spends 1.90 s and 5.87 s in its analysis calls. Preloading the
   Tcl distribution's OpenBLAS in the wheel changed these times to
   5.68 s and 15.12 s. The library switch explains about 1–2% of the
   wheel time in this screen. On Ex6, about 96% of the additional
   user-space cycle samples were in `Concrete02::setTrialStrain`
   and its two envelope functions. The wheel's slower native material
   update gives the paired Python comparison a much larger baseline.
   All five matched workloads had higher end-to-end speedups on Python.
2. **Session and startup.** The RC mode switch retained both analyze
   stages and numerically identical results. Native live versus batch
   at 1t differed by +3 ms on force and −12 ms on disp/PDelta. At default
   threads it differed by −43 ms and −1 ms. Ex6 Python's 42–46 ms
   wall gap over live Tcl is comparable to the 42 ms startup difference.
   The forced batch pushover variant changes the committed history.
   Its times cannot isolate the cost of analyze round trips.
   The earlier elastic bar screen isolates this overhead on an
   unchanged 4,000-step history. Calling once per step added about
   34 ms to the Strut script after startup, or 8.5 μs per call.
3. **Recorders and bridge.** Removing recorders in a timing diagnostic
   cut Ex5 Strut script time from 191 to 167 ms at 1t
   and 114 to 89 ms at default threads. At 1t, `analyze()` fell from
   170 to 158 ms and the two `wipe()` calls from 12.2 to 0.2 ms.
   Node queries took 4.6 ms total with recorders, and all other calls
   including model setup took 0.6 ms. Ex6 saved 4.3 / 3.3 ms of
   script time when recorders were omitted. Both RC recorder toggles
   moved script time by at most 22 ms in either direction. On RC force
   the Strut commands for setup and other calls totalled 3.4 ms at
   1t, and `wipe()` totalled 4.6 ms.
4. **Thread use.** The Strut Python RC force `analyze()` sum fell from
   1,029 to 496 ms at default threads. Ex6 fell from 98 to 40 ms.
   Native live Tcl shows comparable scaling. The single-threaded
   modal phase in the rendering example took nearly the same time
   at both settings.

The `STRUT_PROFILE=1` Tcl compute-only profiles were collected separately
from the wall samples. `profile_hotspots.py` puts 87% of Ex7 uniform in
nonlinear iterations and fiber response assembly, 86% of Ex8 push
in fiber response assembly, nonlinear solves and iterations, and
89% of the soil column in stiffness assembly. RC force spends
60% in nonlinear iterations and 9% in factorization. The repository's
sampling profiler attributed 73% of RC force's user-space cycle samples
to the 3D fiber section trial kernel.

### Modal analysis in `doc_3dframe_rendering`

The seven-mode query has 378 free DOFs. On one thread the baseline
`eigen()` call took 918 ms of the 1,004 ms Strut median wall time.
`analyze(10)` took 3.5 ms. The OpenSeesPy wheel took 3.5 ms for
`eigen()` and 9.1 ms for `analyze(10)`. Linux user-space cycle sampling
of the Strut extension attributed 91% of cycles to the dense
maximum-pivot Jacobi eigensolver. In a separate three-run screen,
substituting dummy eigenvalues for the period printout and headless
visualization cut Strut's script time from 981 ms to 26 ms.

| Change | Result | Status |
| --- | --- | --- |
| Cache the largest off-diagonal entry in each row. Rescan rows whose maximum changed and check the two updated columns in other rows. Keep the original row-major tie order and rotation arithmetic. | Strut eigen time fell from 918 to 361 ms at 1t. Wall time fell from 1,004 to 449 ms at 1t and 1,046 to 448 ms at default threads. The OpenSeesPy oracle passes. | kept |

The rendering call trace is byte-identical to `688b1d31`. The 515 batch
typed-input SHA-256s and the recorder and query output bytes for the
109 interactive and replay Tcl cases also match that revision. The
bounds-checked modal tests include a tied maximum after the first Jacobi
rotation. The full `STRUT_MOJO_ASSERT=safe uv run run_tests.py` run passed
690 unit and JSON tests plus 732 parity tests, with 21 skips and 18
expected failures.

The remaining 361 ms was the main opportunity on this case. The partial
eigensolver of 2026-12-01 ([Eigenvalue analysis](#eigenvalue-analysis))
took the call to 2.5 ms and the wall time to 82 ms.

### Next changes

- Carry committed state across a Penalty to Transformation stage change.
  The three blocked earthquake ports have default-thread batch Tcl
  times of 0.21–0.32 s. Adding the measured Python startup puts the
  corresponding end-to-end targets at 0.26–0.37 s, about 22–40× faster
  than the pinned wheel if the live stage has comparable solve cost.
- Keep each recorder's sample clock when appending a set to an active
  session. The soil column's 1.69 s batch Tcl run plus Python startup
  gives a target of roughly 1.74 s, about 13× faster than its wheel run.
- Write compatible Python recorder formats directly during the solve.
  Ex5's two `wipe()` calls spend about 12 ms on recording and
  publication. That is an upper bound of about 7% of default-thread
  wall time from removing that part of the work.

### Generated Python megatall

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-11-30 | Emit flat OpenSeesPy calls from the same JSON model and analysis writer used by Tcl. Measure the generated Model1 script without the Python recording proxy. | Generation took about 1.0 s for 27,220 nodes and 50,350 elements. The 15.2 MiB source took 2.2–2.4 s to compile. Strut spent about 0.59 s executing commands up to the first analysis call. The original 40-step wall time was 91.22 s on one thread and 60.88 s on eight threads, with peak RSS of 6.10 and 6.13 GiB. | kept |

With recorders enabled, the native JSON solve spent 54.88 s on one thread
and 25.36 s on eight. The Python session spent 88.16 s and 57.82 s in its
analysis calls. The shared retry loop restores the primary test and algorithm
after each transient step. Those settings calls mark the Strut session dirty,
so it enters a new analysis stage on its next call. The continuous JSON
transient block can reuse its setup across steps. The timings use release
builds on the Ryzen 7 9800X3D with desktop load.

The tight comparison exposed a 0.455% peak-normalized reaction discrepancy.
Preserving the nodal loads applied directly at fixed supports restored exact
agreement in the printed reactions. The worst remaining group error was
2.53e-6 in story drifts. After the reaction fix, all 515 batch typed-input
SHA-256s and the output bytes for all 109 interactive or replay cases
matched `00a2db8f`. The full bounds-checked suite passed 692 unit and JSON
tests and 736 parity tests, with 21 skips and 18 expected failures.
[Four-entry-point benchmark and tight parity](./benchmark-opensees-examples.md#solver-json-as-python)

## Earlier work

These landed before this log existed and were not re-measured for it. Their pull requests and commits hold the numbers.

- Sparse LDLT with supernodes and threaded element sweeps for 3D frames and layered shells (#5).
- Small-model element and progress overhead (#14).
- Vectorised fiber kernels: structure-of-arrays parameters, grouped material dispatch, Steel02 and Concrete02 chunk fast paths (commits `ec2f89f`, `07ea68a`, `1d51f5a`, `240f49e`).
- Sparse and banded backends in place of dense assembly (`75158ee`).

### Recorder path before a shared sink

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-05 | Profile the existing recorders at `bffbc624` and add nonlinear static, live Tcl, and 2,048-node recorder workloads. | The wall loop added 2.84 ms per call relative to the same loop without recorders. Its premium over batching the same 200 steps was 2.21 ms per step. See the before timings and stage breakdown below. | kept |

The Python before timings are end-to-end medians from
`scripts/run_python_benchmarks.py` with one warmup and three measured runs
per engine. The runner compared every sample against OpenSeesPy 3.8.0.
The machine was a Ryzen 7 9800X3D with one Strut worker, one BLAS/OMP thread,
and the optimized solver (`STRUT_MOJO_ASSERT=none`).

| Case | Strut wall (ms) | Reference wall (ms) |
| --- | ---: | ---: |
| `bench_fiber_wall_loop` | 731.35 | 824.42 |
| `bench_fiber_wall_batch` | 286.42 | 825.04 |
| `bench_recorder_pushover` | 61.57 | 111.04 |
| `bench_recorder_nodes_loop` | 848.35 | 137.70 |
| `bench_recorder_nodes_batch` | 376.71 | 135.76 |
| `strut_recorder_tcl_loop` | 125.18 | 15.53 |

The live Tcl row is a separate end-to-end measurement under load, with one
warmup and three alternating subprocesses per engine. It times the checked-in
fixture with `strut --interactive-tcl` and pinned OpenSees Tcl 3.8.0. The
staged Tcl parity harness compared 200 rows in each of the displacement and
axial-force files. Both files contain response columns only.

The profiler timed only transient `analyze` calls, excluding model generation,
the gravity analysis, queries, and final teardown. In separate processes it
ran each workload three times with recorder registration enabled and disabled.
The 200-step loop medians were 654.74 / 85.90 ms with / without recorders.
The corresponding batch medians were 213.21 / 82.67 ms, and the 3,000-step
run (six calls of 500 steps each) was 3,092.80 / 1,221.51 ms. The incremental
batch costs were 417 ns/value at 200 steps and 398 ns/value at 3,000 steps,
using 1,567 fields per step including the four time columns. A single
OpenSeesPy pair on the long case took 10.13 / 9.55 s (123 ns/value difference).

Temporary Mojo monotonic-clock probes accumulated time inside
`RecorderSampler.sample`, the text row formatter, the filename search,
`write_recorder_files` and `FileRecorder.publish`. Three instrumented runs
per configuration used the same model and build settings. The table reports
stage medians, with an empty clock interval subtracted per formatted row.
Sampling is derived by subtracting the measured formatter and filename
search from the inclusive sampler scope. It includes walking 485 recorder
inputs per wall step, element and section response evaluation, cadence and
index handling, and the part of probe overhead outside the nested timers.
The walk and response evaluation were timed together.

| Stage | 200 calls, ms/call (% of 2.84 ms) | Loop premium, ms/step (% of 2.21 ms) | One 200-step call, ns/value (% of 417) | Six 500-step calls, ns/value (% of 398) |
| --- | ---: | ---: | ---: | ---: |
| Sampling and response evaluation | 0.366 (12.9%) | 0.013 (0.6%) | 225.0 (54.0%) | 223.8 (56.2%) |
| Filename scan for time rows | 0.0013 (0.05%) | 0.0001 (0.01%) | 0.7 (0.2%) | 0.7 (0.2%) |
| Solver text formatting and buffer append | 0.067 (2.4%) | 0.003 (0.1%) | 41.0 (9.8%) | 38.0 (9.6%) |
| Scratch-file writes, including stats | 1.412 (49.6%) | 1.384 (62.7%) | 17.8 (4.3%) | 6.5 (1.6%) |
| Python file publication | 1.078 (37.9%) | 0.821 (37.2%) | 164.3 (39.4%) | 154.7 (38.9%) |
| Difference from uninstrumented control | −0.080 (−2.8%) | −0.013 (−0.6%) | −32.2 (−7.7%) | −25.7 (−6.5%) |

The loop premium column subtracts batch stage time per step from loop stage
time per step. The residual includes measurement perturbation, run-to-run
variation, and changes outside the probe scopes. The total timed loop was
2.4% slower with probes; the batch medians changed by +1.2% at 200 steps and
−0.1% at 3,000 steps. The independent stage medians and the uninstrumented
differences therefore have limited precision.

| Inside Python publication | Loop, ms/call | 200-step batch, ns/value | 3,000 steps, ns/value |
| --- | ---: | ---: | ---: |
| Build paths and stat | 0.183 | 1.2 | 0.4 |
| Open, read, split into rows and check histories | 0.643 | 18.0 | 14.9 |
| Split fields, parse, format with `strfromd`, and join | 0.230 | 144.3 | 138.8 |
| Open user file, append and stat | 0.021 | 0.8 | 0.7 |

Retained scratch text was 15.66, 31.40, 47.13, 62.87, 78.66 and 94.37 MiB
after each 500-step call (21.05 bytes/value at 3,000 steps). These are
summed string lengths before the scratch writes. The uninstrumented
process's median RSS rose from 97.61 to 229.78 MiB across the same checkpoints.
With recorders disabled it stayed near 49.38 MiB. RSS includes allocator
capacity and other process allocations. The four final user files totalled
47.08 MiB.

The loop premium is concentrated in scratch writes and Python's per-file
read and stat work. Long batches spend about 224 ns/value in sampling and
155 ns/value in Python publication. A sink can eliminate the scratch
round trip, but matching the measured reference rate may also require
reducing sampling or response evaluation. The four time-file scans per
step are small on this wall. Static fan-out still warrants checking because
the ordinary static paths scan for each entity row.

The call-site audit found these filename searches.

- `static_nonlinear.mojo` calls the four-argument, linear-scan
  `_append_output` once per accepted HSConstraint step when
  `STRUT_TCL_REPLAY=hs-window` and the analysis is in its final stage.
  This diagnostic is inactive in the benchmark. Ordinary LoadControl
  and DisplacementControl rows go through the unindexed
  `RecorderOutput.emit` and the filename-taking `_append_recorder_row`,
  once per emitted entity row on each eligible committed step, or on
  eligible algorithm updates for iteration recorders. The timed static
  rows also take the filename path.
- `modal_eigen.mojo` uses the same linear-scan `_append_output` for the
  concatenated eigenvalues once per solve if any modal recorder is
  present, then once per requested mode/node pair per modal recorder.
  The number of selected DOFs changes row width and leaves the append
  count unchanged.
- Live Tcl usually flushes recorder scratch files at domain close.
  `recorderValue` and reads of a recorder filename can force a flush
  during the loop. Tcl's end-to-end workload therefore measures a
  different publication cadence from Python's per-`analyze` flush.

### Recorder sink and per-value cost

| Date | Change | Result | Status |
| --- | --- | --- | --- |
| 2026-12-05 | Replace per-entity scratch files and Python publication with one buffered sink per user recorder file, shared by the Python and Tcl frontends (`eef40350`, fix `ab1c9aed`). | Looped `analyze(1)` now costs the same as one batched call: wall 2.55× → 1.00×, 2,048 nodes 2.25× → 1.01×. Rows no longer stay in memory after they are written. | kept |
| 2026-12-05 | Borrow element and section inputs while sampling instead of copying them each step (`4966d3e5`). | 3,000-step wall recorder cost 302 → 180 ns/value. The copies' destructors were about 12% of the run with recorders on. | kept |
| 2026-12-05 | Format `%.{p}g` with an exact fast path for precisions 1–12 that falls back to `strfromd` near ties, near powers of ten, outside [1e-11, 1e13), and under a non-default rounding mode or decimal point (`96197340`). | 180 → 127 ns/value. The formatter takes 31 ns/value against 81 ns for `strfromd`. A differential test checks 6.4 million values against `strfromd`; a one-off run of 56.8 million found no mismatch. | kept |

Recorder files stayed byte-identical throughout. The five Python recorder
cases and the Tcl loop, looped and batched, hash the same as at `19cd100c`.
The optimized suite at `96197340` passed 1,430 unit and JSON tests and 1,052
parity tests, with 21 skips and 8 expected failures.

End-to-end medians after the sink (`ab1c9aed`), measured the same way as the
before table but with other worktrees' test suites running (1-minute load
about 7). The two later commits only cut per-value cost.

| Case | Strut before (ms) | Strut after (ms) | Reference after (ms) |
| --- | ---: | ---: | ---: |
| `bench_fiber_wall_loop` | 731.35 | 253.50 | 890.84 |
| `bench_fiber_wall_batch` | 286.42 | 252.74 | 906.11 |
| `bench_recorder_pushover` | 61.57 | 57.98 | 174.96 |
| `bench_recorder_nodes_loop` | 848.35 | 112.42 | 197.38 |
| `bench_recorder_nodes_batch` | 376.71 | 111.74 | 197.67 |
| `strut_recorder_tcl_loop` | 125.18 | 32.34 | 14.79 |

Per-value cost is the recorder-on minus recorder-off time of the six
`analyze(500)` calls on the wall, divided by 4,701,000 recorded values, with
one Strut worker and one BLAS/OMP thread. At `ab1c9aed` eight alternating
pairs gave Strut 302 ns/value and OpenSeesPy 153 ns/value (1-minute load
1.5–4.4). At `96197340` three pairs gave Strut 127 ns/value (load about 4).
In a recorder-on/off `perf` diff at `4966d3e5`, `strfromd` and its helpers
took about 35% of the recorder cost. Recomputing beam integration rules and
element state for force and section responses took most of the rest.

The Tcl loop still trails OpenSees Tcl. At `ab1c9aed`, 200 `analyze 1` calls
with two recorders took 30.8 ms in Strut against 14.7 ms, and 13.9 ms against
8.1 ms without recorders. Recorders added 16.9 ms in Strut and 6.6 ms in
OpenSees; the formatter change has since cut part of Strut's share. The
remaining gap is about half fixed startup and per-command cost.
