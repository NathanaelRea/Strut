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

## Building and measuring

Run `uv run python scripts/build_mojo_solver.py` and then `uv run run_tests.py`. Run them serially. For performance comparisons, use the [benchmark guide](../../../benchmark/README.md) with the same model, thread count and hardware for both builds. Follow the [GPU guard instructions](../../../docs/gpu.md) for device jobs.

Python reads the JSON directly. The build writes the fiber slot cap, timing sample counts and candidate split percentages to an ignored Mojo module under `build/strut/generated/`. For a standalone Mojo command importing the solver, add `-I "$(uv run scripts/mojo_target.py)"` alongside the normal source and backend include paths. The wheel contains the same JSON and only the tuning modules needed by the device plugin.

Measured worker counts, winning GPU splits and crossover thresholds stay in the local cache under `$STRUT_CACHE_DIR/gpu` or the default `~/.cache/strut/gpu`. Keep them out of source control.

## Other policies

- [Host resources](../../python/strut/_resources.py) controls GPU memory reserves and database retry limits.
- [GUI service](../../../gui/strut_gui/tuning.py) controls recording warnings and process supervision. [Browser settings](../../../gui/web/src/tuning.ts) control rendering and interaction timing.
- [Benchmark policy](../../../scripts/benchmark_policy.py) defines trial counts, timeouts and regression thresholds.
