# Setup: reference data and OpenSees binaries

`uv run run_tests.py` installs the pinned test data and OpenSees binaries on first use. To set up everything up front, including the agent reference sources, run [`scripts/setup.sh`](../scripts/setup.sh). Everything is cached in `~/.cache/strut/` and shared by all checkouts.

## Reference data

`uv run scripts/setup_reference_data.py` installs everything from [`tests/fixtures/opensees/reference-data.lock.json`](../tests/fixtures/opensees/reference-data.lock.json). Each item downloads once per machine into `~/.cache/strut/reference/` and is checked against its pinned sha256 or commit.

- **Test fixtures:** the OpenSees example Tcl is committed under [`tests/fixtures/opensees/`](../tests/fixtures/opensees/README.md). Ground motions are pinned downloads copied in next to it. `--fixtures-only` installs just these. Only the direct-Tcl parity cases need them: unit tests write synthetic ground motions instead. The mega-tall model is generated locally by [`scripts/megatall_recon/`](../scripts/megatall_recon/README.md), never downloaded.
- **Synthetic ground motions:** [`scripts/synthetic_ground_motion.py`](../scripts/synthetic_ground_motion.py) writes seeded synthetic records in the `.AT2`/`.DT2`, `.acc` and `A10000.tcl` layouts the examples read. [`scripts/sweep_synthetic_parity.py`](../scripts/sweep_synthetic_parity.py) reruns a ground-motion parity case over many seeds and intensities and reports parity and each engine's convergence per run, e.g. `uv run scripts/sweep_synthetic_parity.py opensees_example_ex3_canti2d_analyze_dynamic_eq_uniform --seeds 1-5 --pga-scale 1,5`.
- **Agent reference:** `docs/agent-reference/OpenSees` (v3.8.0, matching the binary) and `docs/agent-reference/modular` (the tag matching the Mojo version) are links to shared shallow clones.

### Accelerating synthetic ground motions with Mojo

All generators use the Mojo CPU library. The solver build and first use build it automatically with the locked toolchain. Run these commands from the repository root to prebuild it, generate files or measure throughput.

```sh
uv run scripts/build_ground_motion.py
uv run scripts/synthetic_ground_motion.py cp.AT2 --model clough-penzien --seed 42
uv run scripts/synthetic_ground_motion.py rdk.AT2 --model rdk2008 --seed 42 --magnitude 7 --rrup 20 --vs30 650
uv run scripts/synthetic_ground_motion.py motion.AT2 --model continuous --seed 42 --duration 20 --dt 0.001
uv run scripts/benchmark_ground_motion.py --model rdk2008 --duration 20 --dt 0.005
```

Omit `--model` from the benchmark to time all three generators. It reports median CPU time after warmup, including Python list conversion and excluding file I/O. Generation, integration and formatting are timed separately. DT2 includes integration. Cold RDK clears the gamma quantile and modulation caches before each generation.

For Clough-Penzien and RDK2008, Python prepares the filter parameters and seeded uniform draws. Mojo converts those draws to Gaussian noise and evaluates the filters, envelopes and scaling. Expect small floating-point differences from older Python-generated records. Changing the sampling interval changes the noise history in these two models. Use continuous motion for comparisons at shared timestamps.

For an example of separating generator differences from solver roundoff, see the [Ex3 cantilever force investigation](research/synthetic-cantilever-parity.md).

### Sampling one synthetic motion at multiple resolutions

Use `--model continuous` for time-step studies. Hold the seed, duration, PGA and site and envelope options fixed. Choose steps that divide the duration evenly.

```sh
uv run scripts/synthetic_ground_motion.py coarse.AT2 --model continuous --seed 42 --duration 20 --dt 0.01
uv run scripts/synthetic_ground_motion.py fine.AT2 --model continuous --seed 42 --duration 20 --dt 0.005
```

Every second acceleration in the fine file matches the coarse file. To query arbitrary times in seconds, construct the motion once and reuse it.

```python
from scripts.synthetic_ground_motion import ContinuousGroundMotion

motion = ContinuousGroundMotion(seed=42, duration=20, pga=0.3)
acceleration_g = motion(0.01275)
```

In Python, reuse the calibration across all refinement levels.

```python
motion = ContinuousGroundMotion(seed=42, duration=20)
coarse = motion.sample(0.01)
fine = motion.sample(0.005)
```

Mojo rotates the same 64 harmonics in parallel and recomputes their angles every 256 samples to limit roundoff. Compare shared samples with an absolute tolerance.

The generator sums 64 seeded harmonics weighted by the Clough-Penzien filter response and applies the selected envelope. The highest carrier frequency is bounded by four times the site frequency (10 Hz by default). Keep the sampling frequency above twice that bound. This model is intended for numerical verification.

The generator estimates peak acceleration and corrects velocity and displacement drift on a fixed internal grid. Individual output grids can miss the peak and retain small integration residuals. The shared-sample guarantee applies to acceleration. The `.DT2` writer integrates displacement separately at each output step.

For a Strut JSON case, evaluate the excitation directly at solver times. Reuse the same series when changing the analysis step. This avoids interpolation between file samples. The example scales acceleration from g to m/s².

```python
case["time_series"] = [motion.time_series(tag=2, factor=9.80665, start_time=0.0)]
case["pattern"] = {"type": "UniformExcitation", "tag": 2, "direction": 1, "accel": 2}
```

The series stores calibrated coefficients and returns zero outside the motion interval. Choose a step small enough to resolve the carriers. For OpenSees comparisons, use a sampled Path series in both solvers. Keep the input file fixed to isolate integration error. Regenerating the file at each step also tests the effect of sampling the excitation.

## OpenSees reference binaries

`uv run scripts/setup_opensees.py` installs `OpenSees`, `OpenSeesMP`, `OpenSeesSP` and a matching `mpiexec` on linux-64. It needs no sudo, compilers or system Tcl/MPI, and takes about 20 seconds.

- **Pinned:** the binaries come from the conda-forge `opensees` package (currently 3.8.0). [`scripts/opensees/opensees-linux-64.lock`](../scripts/opensees/opensees-linux-64.lock) pins every package by URL and sha256. A pinned, checksum-verified micromamba installs it.
- **Shared across worktrees:** the environment installs once per lockfile into `~/.cache/strut/opensees/<lock-hash>/`. Override the location with `STRUT_CACHE_DIR` or `XDG_CACHE_HOME`. Every checkout with the same lock reuses it. A branch that changes the lock gets its own prefix. Re-running the script when the install already exists is a no-op. Concurrent runs are serialized with a file lock.
- **Lookup order** in `scripts/run_opensees.sh` and `scripts/run_openseesmp.sh`:
  1. `OPENSEES_BIN` / `OPENSEESMP_BIN`
  2. A local source build at `.build/opensees-linux/` (from [scripts/build_opensees_linux.sh](../scripts/build_opensees_linux.sh))
  3. The shared locked install

  When the locked `OpenSeesMP` is selected, the locked install's `mpiexec` is used.
- **Other commands:**
  - `setup_opensees.py path [--binary OpenSeesMP|--prefix]` prints the installed path.
  - `verify` re-runs the OpenSees smoke test. `verify --mp` (or `install --with-mp`) also runs `OpenSeesMP` on two MPI ranks. Only the opt-in OpenSeesMP benchmarks need MPI, so the default install skips that check.
  - `lock` re-resolves the spec in the script and rewrites the lockfile. To upgrade OpenSees, edit `CONDA_SPECS` and then run `lock`.
- **Cleanup:** delete stale prefixes under `~/.cache/strut/opensees/` once no branch uses their lock.

## Solver builds

`scripts/build_mojo_solver.py` skips the build when `build/strut/<name>.src-sha256` matches. The fingerprint covers the Mojo sources, the build flags, the Mojo compiler version and the two build scripts.

- **Shared across worktrees:** each CPU build (the CLI, `--python` and `--with-tests`) is also published to `~/.cache/strut/builds/<fingerprint>/`. Another checkout with identical source links it in and prints `Build cache hit (shared)`. Set `STRUT_BUILD_CACHE` to move the cache, or `STRUT_BUILD_CACHE=0` to turn it off. The newest 20 entries are kept (`STRUT_BUILD_CACHE_MAX_ENTRIES`). `--gpu` builds stay in the worktree, since their self-check depends on the device.
- **Compiler threads:** local builds default to `--num-threads 2`, which cuts peak memory by a few GiB at about the same wall time. Override with `STRUT_MOJO_BUILD_THREADS`. The CI build jobs set it to `0` to use every runner core.

## Pull request tests

CI builds the test CLI and Python extension in parallel. Three shards run
standalone Mojo unit tests alongside those builds. Once the builds finish,
the remaining unit and JSON tests and two OpenSees parity shards run in
parallel. The unit job uses the test CLI for Mojo suites that share the full
solver. `uv run run_tests.py` builds the solver and runs the full enabled suite
locally.

To reproduce the standalone Mojo selection with solver builds disabled, run
`STRUT_FORBID_SOLVER_BUILD=1 uv run pytest -q -n 4 --dist=loadfile -m self_compiling_mojo tests/unit`
from a checkout without prebuilt solver binaries. Set `STRUT_TEST_SHARD=1/3`
to run just the first shard.

Every PR runs all unit and JSON checks. PR parity covers every enabled case
except reviewed upstream variants with an enabled representative in
`tests/validation/test_parity_cases.py`. New cases run by default. To reproduce
PR parity, run
`STRUT_PARITY_PROFILE=pr STRUT_REFRESH_REFERENCE=1 uv run pytest -q -n 4 tests/validation/test_parity_cases.py`.
Pushes to main, manual CI runs and the default local test command exercise the
full enabled parity set.
