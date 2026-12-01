# AGENTS.md

- Use `uv` for Python dependencies and commands, and `uv run mojo` for Mojo.
- After Mojo changes, build with `uv run python scripts/build_mojo_solver.py` and fix all compiler warnings. Run tests with `uv run run_tests.py`. Run builds and tests that share solver artifacts or caches one at a time.
- Set `STRUT_MOJO_ASSERT=safe` when building and testing with bounds checks.
- Before implementing OpenSees behavior, inspect its source in `docs/agent-reference/OpenSees/`. If the reference checkout is missing, run `uv run scripts/setup_reference_data.py`.
- Implement only commands that work in the pinned OpenSees release (3.8.0 Tcl, or OpenSeesPy 3.8.0 when Tcl lacks the registration). Do not port legacy, withdrawn, restricted or build-flag-only code, even when its source or old example scripts are still in the OpenSees repo. Before starting a command, check that the pinned binary accepts it; `uv run scripts/command_coverage.py --json PATH` lists every accepted factory.
- Match OpenSees behavior exactly, including behavior that looks like a bug, so step parity stays meaningful. Record each possible OpenSees bug in `docs/opensees-bugs.md`, with its source location, its effect, what Strut does, and the affected parity cases. Record behavior that only OpenSeesPy shows in `docs/openseespy-bugs.md` instead.
- Before committing, format with `uv run ruff format .` and `uv run mojo format -q -l 100 src/mojo tests/mojo`. CI checks both.
- Run anything that uses the GPU through `uv run scripts/gpu_guard.py -- <command>` (`run_strut_case.py --backend gpu` does this already). The GPU may drive the desktop; an unguarded MAX process reserves 90% of free VRAM and has crashed the display. The guard runs one GPU job at a time across worktrees, caps the MAX pool and kills jobs that run VRAM or RAM low.
- Heavy benchmarks (`ab_compare.py`, `run_benchmarks.py`, `ci_benchmark.py`, the mega-tall scripts, `gpu_guard.py`) share a machine-wide lock in `scripts/heavy_lock.py` and wait for each other. Wrap any new heavy script's entry point in `heavy_job("name")`. If one prints `heavy_lock: waiting for ...`, another worktree's job is running; let it finish.
