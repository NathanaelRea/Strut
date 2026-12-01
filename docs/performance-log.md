# Performance log

What has been tried to make Strut faster, what it did, and whether it was kept. Read this before starting performance work, so a rejected idea is not rebuilt and an open lead is not rediscovered. Add an entry for every experiment, including the ones that fail.

Current timings against OpenSees are in [benchmark-opensees-examples.md](./benchmark-opensees-examples.md). How to measure is in [benchmark/README.md](../benchmark/README.md).

## Adding an entry

One row per experiment, in the table for its area:

- **Change**: what was done, specific enough to recognise the same idea later.
- **Result**: before and after on a named case, with the thread count. Say how it was measured if it was not `scripts/ab_compare.py` on a quiet machine.
- **Status**: `kept`, `reverted`, `rejected` (measured, not worth it), or `open` (not built, or built and not measured).
- **Why**, for anything not kept: the reason, so the next person can tell whether it still applies.

Results that were taken while other jobs were running are marked "under load". Treat their ratios as rough and their thread-scaling as unknown.

## Measuring: mistakes already made

- **OpenSees threads.** The pinned conda OpenSees starts about 15 BLAS threads unless `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` are set. That slows it on small models that reach LAPACK: `opensees_example_mrf_panel_zone_pushover` took 5.4 s unpinned and 1.09 s pinned. Numbers published before 2026-11-27 were unpinned. The harness now pins and records the setting. Pinning does not change the mega-tall: 845.0 s pinned, 845.1 s unpinned.
- **Thread scaling under load.** With four agents building and two OpenSees jobs running, 4-to-8-thread factorization results reversed between runs. Take scaling numbers with the 1-minute load below 2, and print the load next to each number.
- **A script that errors is not a comparison.** On the two unconfined Ex9c sections OpenSees stops converging at step 24 of 100 and the script then dies on an undefined variable, while Strut completes the history. The old harness recorded a time for both engines. The manifests now carry `benchmark_skip` with the reason and the runner leaves them out.
- **Zero is not a time.** The harness used to record 0 µs for OpenSees on all 17 Ex7/Ex8 cases and report OK, because its compute-only wrapper differed from the parity path and the script failed inside OpenSees. A zero or missing time is now a failure.
- **Model build is outside "analysis time".** The mega-tall spent 24 s building its model next to a 27 s solve, and no table showed it. Check `phase_times_us.json` (`model_build_dof_map_us`, `case_load_parse_us`) and end-to-end time (`run_benchmarks.py --e2e`) as well.
- **The sampler has no call stacks.** `scripts/profile_sample.py` attributes by instruction pointer, so allocator and `memmove` time shows up as `libc` or `libAsyncRTRuntimeGlobals` with no caller. `gdb -p <pid> -batch -ex "bt 14"` on `build/strut/strut_g1` gives the caller.
- **Address-space limits.** The mega-tall peaks at 4.0 GB resident, and the allocator maps 1 GB aligned regions on top of that. Under `ulimit -v 8000000` it aborts in the allocator at the first transient step, which reads like a solver crash. Use 16 GB or no limit.
- **Auto-rebuild.** `scripts/run_strut_case.py` rebuilds `build/strut/strut` when a `.mojo` file is newer than the binary. Editing source during a timing run swaps the binary mid-run. Set `STRUT_MOJO_BIN`.
- **Code placement.** Shifting every function of an unchanged binary by 16, 32 or 48 bytes made `opensees_source_dynamic_shell` 7%, 9% and 14% slower; 64 and 128 bytes matched the original. So an edit in code a case never runs can move that case by more than 10%. Before crediting or blaming a change on one case, time it at several shifts: build with `mojo build ... --emit object -o s.o src/mojo/strut.mojo`, write `pad.s` as `.text` followed by `.fill N,1,0xcc`, and link with `cc -no-pie -o out pad.o s.o -L$LIB -lKGENCompilerRTShared -lm -Wl,-rpath,$LIB`, where `LIB` is `.venv/lib/python3.12/site-packages/modular/lib`. An empty `pad.o` reproduces the addresses of the binary `mojo build` makes. The cases checked on 2026-11-28 other than dynamic shell moved 0.5 to 6% across shifts.

## Log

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

Open:

- Re-measure `sdof_transient` on the native session against pinned OpenSees.
- The native wipe sweeps (`aisc25_3d`, `frame_0004_test_3d`) measured about 17 ms against 11 ms in OpenSees.

The five historical byte differences are covered by OpenSees parity. Four
planar frame cases assemble beam mass for eigenanalysis. The rigid diaphragm
example reads the committed beam force from the session.


### Element state determination

| Date | Change | Result | Status |
| --- | --- | --- | --- |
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

Known limit: the mega-tall stops scaling at 4 threads. The 40-step run takes 55.7 / 36.9 / 28.3 / 26.0 s at 1 / 2 / 4 / 8 threads on a quiet machine, and the fewer flops from the new ordering save 9.6 s at one thread and 1.5 s at eight. Factorization of its pattern took 921 / 537 / 350 / 329 ms at 1 / 2 / 4 / 8 threads (under load), and 98% of the modelled work is in 163 wide upper fronts.

Open, in the order they should be done:

1. A wall-clock phase table for the mega-tall at 1, 2, 4 and 8 threads (element compute, scatter, effective-matrix loading, numeric factorization, triangular solves, the rest). An instrumented build was prepared for this and never run on a quiet machine; it is not in the repository. A main-thread sample at 8 threads put factorization near 41% of the solve, serial scatter and matrix loading near 17%, and triangular solves near 6%.
2. Test whether wide fronts are bound by memory bandwidth: factor one dense 3,252 front (85 MB) alone at 1 / 2 / 4 / 8 threads and compare GFlop/s with a cache-resident 512 front. If so, the trailing update needs a cache-blocked level-3 structure. The three kernel experiments above did not test this and were measured under load.
3. Parallel scatter and effective-matrix loading that keeps each slot's summation order.
4. Subtree-parallel triangular solves.

Not tried: reusing a factorization when the assembled matrix is bitwise unchanged; mixed-precision factorization with refinement; a GPU backend (in progress in a separate pull request).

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

The timing table uses analysis seconds with recorders enabled. Each cell reports median / minimum from accepted `headroom run --quiet` samples. The six shorter workloads use three alternating pairs.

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

## Earlier work

These landed before this log existed and were not re-measured for it. Their pull requests and commits hold the numbers.

- Sparse LDLT with supernodes and threaded element sweeps for 3D frames and layered shells (#5).
- Small-model element and progress overhead (#14).
- Vectorised fiber kernels: structure-of-arrays parameters, grouped material dispatch, Steel02 and Concrete02 chunk fast paths (commits `ec2f89f`, `07ea68a`, `1d51f5a`, `240f49e`).
- Sparse and banded backends in place of dense assembly (`75158ee`).
