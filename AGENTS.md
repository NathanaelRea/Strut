# AGENTS.md

- Use `uv` for Python dependencies and commands, and `uv run mojo` for Mojo.
- After Mojo changes, build with `uv run python scripts/build_mojo_solver.py` and fix all compiler warnings. Run tests with `uv run run_tests.py`. Run builds and tests that share solver artifacts or caches one at a time.
- Set `STRUT_MOJO_ASSERT=safe` when building and testing with bounds checks.
- Before implementing OpenSees behavior, inspect its source in `docs/agent-reference/OpenSees/`. If the reference checkout is missing, run `uv run scripts/setup_reference_data.py`.
- Implement only commands that work in the pinned OpenSees release (3.8.0 Tcl, or OpenSeesPy 3.8.0 when Tcl lacks the registration). Do not port legacy, withdrawn, restricted or build-flag-only code, even when its source or old example scripts are still in the OpenSees repo. Before starting a command, check that the pinned binary accepts it; `uv run scripts/command_coverage.py --json PATH` lists every accepted factory.
- Match OpenSees behavior exactly, including behavior that looks like a bug, so step parity stays meaningful. Record each possible OpenSees bug in `docs/opensees-bugs.md`, with its source location, its effect, what Strut does, and the affected parity cases. Record behavior that only OpenSeesPy shows in `docs/openseespy-bugs.md` instead.
- Before committing, format with `uv run ruff format .` and `uv run mojo format -q -l 100 src/mojo tests/mojo`. CI checks both.
- Keep CI YAML `run:` blocks at most three lines and put longer logic in `.github/scripts/`. The lint job runs `scripts/check_workflow_scripts.py`.
- Run anything that uses the GPU through `uv run scripts/gpu_guard.py -- <command>` (`run_strut_case.py --backend gpu` does this already). The GPU may drive the desktop. Unguarded MAX reserves 90% of free VRAM and has crashed the display. The guard runs one GPU job at a time, caps the MAX pool and kills jobs when VRAM or RAM runs low.
- Put scripts that only generate docs, images or README charts in `scripts/docs/`. Build, test and benchmark jobs skip PRs that change only Markdown, `docs/` and `scripts/docs/`, so nothing the solver, tests or benchmarks import may live there.
- When a commit fixes an issue, check the issue's Credit box. If it shows `- [X] If this leads to a fix, add me as a co-author`, end the commit message and PR body with `Co-authored-by: <login> <ID+login@users.noreply.github.com>`, getting the ID from `gh api users/<login> --jq .id`. Otherwise add `Reported-by: <login>`. Use the same trailer in the squash-merge message.
