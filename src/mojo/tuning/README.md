# Tuning Strut

Start with the decision you want to change. Keep units in names and document the measurement or constraint behind a threshold. Give independent choices separate names even when their defaults match.

| Decision | Source | How to check a change |
| --- | --- | --- |
| Worker counts and queue granularity | [parallel.mojo](parallel.mojo) | Compare one thread and multiple threads on small and large models. |
| Element batch sizes and work estimates | [assembly.mojo](assembly.mojo) | Measure element assembly and scatter time, plus peak memory. |
| Sparse ordering, factor reuse and solve dispatch | [sparse.mojo](sparse.mojo) | Compare fill, factorization time and solve time on several sparsity patterns. |
| Allocation and fiber history caching | [memory.mojo](memory.mojo) | Measure resident memory and run the fiber history crossover sweep. |
| Device dispatch and kernel geometry | [gpu.mojo](gpu.mojo) | Check kernel indexing and shared memory together, then run the guarded GPU checks. |
| Calibration workloads and correctness checks | [calibration.mojo](calibration.mojo) | Compare CPU and device responses before trusting timings. |
| Launcher defaults shared with the build | [calibration.json](calibration.json) | Run the calibration and build tests. Compare selected workers and splits on representative devices. |
| Numerical convergence and fallback decisions | [numerics.mojo](numerics.mojo) | Check eigenvalues, convergence and step-by-step parity. |
| Session polling, Tcl batching, timing and reporting | [execution.mojo](execution.mojo) | Check Tcl retries, progress and overhead on small solves. |

Numerical thresholds can change which solutions are accepted. Solver dispatch, ordering and GPU reductions can also change rounding. Keep physical coefficients, fixed data layouts and OpenSees compatibility values with their implementations.

Use powers of two for unmeasured work budgets and storage sizes. Express tile counts in terms of the kernel geometry and durations in explicit time units. Keep measured values, actual machine limits and problem dimensions even when they fall between powers of two.

Use `comptime` for choices that change the generated kernel or its storage layout. For a scheduling decision that depends on the machine, use hardware information first and time competing choices when the crossover is uncertain. The LDLT factorization starts with binary work budgets and tries half and double the default work and wait settings independently. The portable build reads the selected multipliers at runtime. A native build specializes the same settings at compile time.

## CPU defaults and local compilation

The CLI and Python API inspect the current process at startup. On Linux they count physical cores in the affinity mask, respect cgroup v1 and v2 CPU quotas, and read cache levels and sharing domains from sysfs. Fractional quotas round down to at least one worker. If topology is incomplete they use the visible logical CPU count. `STRUT_THREADS=N` takes precedence. Use `strut calibrate --show` to inspect the topology, NUMA nodes and memory limits.

The generic packed LDLT update reserves half the smallest visible L2 for its packed inputs, subtracts the right panel and fits whole SIMD tiles in the remaining space. The original 192-row limit still bounds scratch storage. Fiber history uses two thirds of the smallest visible L3 domain. Adding cache capacities across sockets would overestimate the capacity available to one worker. Direct native launches without launcher hints retain the original defaults.

The Linux wheel and standalone archive contain two prebuilt libraries. Strut selects x86-64-v4 when all processors expose the required AVX-512 features and otherwise uses x86-64-v3. Each library serves both the CLI and the Python API. SIMD widths and register tiles are fixed at build time. The wheel applies hardware defaults and optional calibration settings at runtime. Neither frontend starts a compiler on its own. GPU runs use the v3 host and a separately compiled plugin.

Run `strut calibrate` on an otherwise idle machine under the affinity, quota and thread settings you use for analysis. Set `STRUT_CPU_CALIBRATE=0` to ignore saved measurements. Set `STRUT_NATIVE=0` to bypass a locally compiled library.

For a custom CPU build, install `mojo-compiler==1.2.0` and `patchelf==0.19.3.0` in the same environment as Strut, then run `strut optimize`. Allow several minutes. This compiles a single shared library from the bundled Mojo sources and precompiled materials, specializing scheduling and LDLT row blocks for this machine. The default native row height is the largest of 192 or 128 whose two square Float64 tiles fit in half the detected L2, with a 64-row minimum and a 192-row fallback when L2 is unknown. A measured or explicit row count takes precedence. Strut checks both entry points before caching the library.

| Command | Effect |
| --- | --- |
| `strut optimize` | Refresh the current native build and repeat timing probes only with `STRUT_CPU_CALIBRATE=1`. |
| `strut optimize --show` | Print the current hardware profile, cache directory and build settings or failure. |
| `strut optimize --reset` | Remove the current native build and its matching calibration. Subsequent launches use a matching cached build or the bundled library. |
| `strut calibrate --quick` | Measure two-worker dispatch, copy and layered-shell crossovers, and bandwidth with one worker and the selected team. |
| `strut calibrate` | Also sample intermediate bandwidth teams and compare LDLT row blocks, work per lane and wait durations on tall, wide and solid lattices. |
| `strut calibrate --show` | Print detected hardware and matching results as JSON. |
| `strut calibrate --reset` | Remove only the matching CPU entry. |

Both calibration modes replace the matching profile on success. The next CPU launch uses the new settings. If a custom build no longer matches, Strut uses the bundled solver until you run `strut optimize` again. Native binaries are cached under `native/` alongside the CPU calibration directory. The CPU cache lives in `$STRUT_CACHE_DIR/cpu` or `$XDG_CACHE_HOME/strut/cpu` (normally `~/.cache/strut/cpu`). The key includes solver file identity, hardware, affinity, resource limits and tuning overrides. A missing or malformed entry leaves the hardware defaults in effect. GPU runs use their own calibration.

The copy and shell probes alternate serial and parallel order. Two consecutive sizes must show at least 1.05× speedup. The shell probe compares response values and covers the layered material kernel, so its crossover is an estimate for the complete shell assembly path. The bandwidth cap uses the smallest sampled team within a factor of 1.05 of peak throughput. Sparse trials check residuals and change one setting at a time, requiring a 1.05× improvement in geometric mean speed across the three cases. A second comparison in reverse order must confirm the gain. This search can miss interactions between settings. Check real models before drawing conclusions from synthetic results.

## Classifying defaults

| Class | Decisions |
| --- | --- |
| Algorithmic constraints | Numerical acceptance, graph balance, index limits, GPU shared-memory layouts and SIMD tile alignment. Keep these out of timing sweeps. |
| Hardware-derived | SIMD width, CPU team limit, packed row capacity, fiber history cache capacity and device memory budgets. |
| Empirically calibrated | Shell and bulk parallel thresholds, bandwidth team size, LDLT row, work and wait choices, GPU material crossovers, worker teams and tree cuts. |
| Conservative fallbacks | Fixed batch and scratch limits, unmeasured element costs, scheduling defaults and missing cache or device information. Retain these when a probe cannot make a reliable choice. |

## Building and measuring

Run `uv run python scripts/build_mojo_solver.py` and then `uv run run_tests.py`. Run them serially. For performance comparisons, use the [benchmark guide](../../../benchmark/README.md) with the same model, thread count and hardware for both builds. Follow the [GPU guard instructions](../../../docs/gpu.md) for device jobs.

Python reads the JSON directly. The build writes the fiber slot cap, timing sample counts and candidate split percentages to an ignored Mojo module under `build/strut/generated/`. For a standalone Mojo command importing the solver, add `-I "$(uv run scripts/mojo_target.py)"` alongside the normal source and backend include paths. The wheel includes the shared JSON, a separate device source tree and the CPU build inputs. The compiler version must match the one used for the precompiled materials package.

Measured worker counts, winning GPU splits and crossover thresholds stay in the local cache under `$STRUT_CACHE_DIR/gpu` or the default `~/.cache/strut/gpu`. Keep them out of source control.

## Other policies

- [Host resources](../../python/strut/_resources.py) controls GPU memory reserves and database retry limits.
- [GUI service](../../../gui/strut_gui/tuning.py) controls recording warnings and process supervision. [Browser settings](../../../gui/web/src/tuning.ts) control rendering and interaction timing.
- [Benchmark policy](../../../scripts/benchmark_policy.py) defines trial counts, timeouts and regression thresholds.
