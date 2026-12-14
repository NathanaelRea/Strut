"""Select expensive CI jobs from the complete Git diff for an Actions event."""

import json
import os
import re
import subprocess
from enum import IntFlag, auto
from pathlib import Path


class Jobs(IntFlag):
    NONE = 0
    BACKEND = auto()
    GUI = auto()
    GUI_INTEGRATION = auto()
    BENCHMARK = auto()
    DASHBOARD = auto()


GUI_FULL = Jobs.GUI | Jobs.GUI_INTEGRATION
SOLVER_CI = Jobs.BACKEND | GUI_FULL
SOLVER = SOLVER_CI | Jobs.BENCHMARK
ALL = SOLVER | Jobs.DASHBOARD

# Directory entries end in a slash and precede any broader rules for their
# parents. Unclassified paths run all checks until their consumers are known.
PATH_JOBS = {
    "docs/": Jobs.NONE,
    "scripts/docs/": Jobs.NONE,
    "benchmark/dashboard/": Jobs.DASHBOARD,
    ".github/actions/dashboard/": Jobs.DASHBOARD,
    ".github/workflows/lint.yml": Jobs.NONE,
    ".github/workflows/release.yml": Jobs.NONE,
    ".github/ISSUE_TEMPLATE/": Jobs.NONE,
    ".github/scripts/test_changed_jobs.py": Jobs.NONE,
    "scripts/check_workflow_scripts.py": Jobs.NONE,
    ".python-version": SOLVER,
    "pyproject.toml": SOLVER,
    "setup.py": SOLVER,
    "uv.lock": SOLVER,
    ".github/scripts/changed_jobs.py": ALL,
    ".github/workflows/changed-jobs.yml": ALL,
    "gui/web/": Jobs.GUI,
    "gui/check_seams.py": Jobs.GUI,
    "gui/": GUI_FULL,
    "src/python/": SOLVER_CI,
    "src/mojo/": SOLVER,
    "tests/fixtures/": SOLVER,
    "tests/validation/": Jobs.BACKEND | Jobs.BENCHMARK,
    "tests/": Jobs.BACKEND,
    "run_tests.py": Jobs.BACKEND,
    ".github/unit_tests.py": Jobs.BACKEND,
    ".github/scripts/test_mpi_parity.sh": Jobs.BACKEND,
    ".github/actions/setup-ci/": SOLVER_CI,
    ".github/scripts/install_runtime_numerics.sh": SOLVER_CI,
    ".github/scripts/setup_reference.sh": SOLVER_CI,
    ".github/workflows/ci.yml": SOLVER_CI | Jobs.DASHBOARD,
    ".github/workflows/benchmark.yml": Jobs.BENCHMARK,
    ".github/workflows/benchmark-main.yml": Jobs.BENCHMARK,
    ".github/scripts/benchmark/record_history.sh": Jobs.BENCHMARK | Jobs.DASHBOARD,
    ".github/scripts/benchmark/": Jobs.BENCHMARK,
    ".github/scripts/release/": Jobs.NONE,
    "benchmark/": Jobs.BACKEND | Jobs.BENCHMARK,
    "scripts/build_mojo_solver.py": SOLVER,
    "scripts/mojo_target.py": SOLVER,
    "scripts/setup_reference_data.py": SOLVER,
    "scripts/setup_opensees.py": SOLVER,
    "scripts/setup_superlu.py": Jobs.BACKEND,
    "scripts/opensees/": SOLVER_CI,
    "scripts/release/": GUI_FULL,
    "scripts/smoke_test_wheel.py": GUI_FULL,
    "scripts/setup_benchmark_perf.sh": Jobs.BENCHMARK,
    "scripts/": Jobs.BACKEND | Jobs.BENCHMARK,
}


def select_jobs(paths):
    selected = Jobs.NONE
    for path in paths:
        if path.endswith(".md"):
            continue
        # The fake GUI catalog also reads direct Tcl validation manifests.
        if path.startswith("tests/validation/") and path.endswith(
            "/direct_tcl_case.json"
        ):
            selected |= Jobs.GUI
        for rule, jobs in PATH_JOBS.items():
            if path == rule or (rule.endswith("/") and path.startswith(rule)):
                selected |= jobs
                break
        else:
            return ALL
    return selected


def commit(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("missing or invalid commit SHA")
    if value == "0" * 40:
        raise ValueError("no commit SHA for one side of the diff")
    return value


def changed_paths(event_name, event_path, *, cwd=None):
    event = json.loads(event_path.read_text(encoding="utf-8"))
    if event_name == "pull_request":
        pull = event["pull_request"]
        # Compare the PR head with its merge base so unrelated changes on the
        # base branch never affect the result.
        revisions = [commit(pull["base"]["sha"]) + "..." + commit(pull["head"]["sha"])]
    elif event_name == "push":
        revisions = [commit(event["before"]), commit(event["after"])]
    else:
        raise ValueError(f"unsupported event {event_name!r}")
    # A rename affects both its origin and destination. NUL delimiters also
    # preserve Git paths containing newlines or other special characters.
    paths = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", *revisions, "--"],
        cwd=cwd,
        stderr=subprocess.PIPE,
    )
    return [os.fsdecode(path) for path in paths.split(b"\0") if path]


def jobs_for_event(event_name, event_path, *, cwd=None):
    if event_name == "workflow_dispatch":
        return ALL
    try:
        return select_jobs(changed_paths(event_name, event_path, cwd=cwd))
    except (KeyError, OSError, ValueError, TypeError, subprocess.CalledProcessError):
        print("::warning::Could not determine the changed paths. Running all checks.")
        return ALL


def main():
    selected = jobs_for_event(
        os.environ["GITHUB_EVENT_NAME"], Path(os.environ["GITHUB_EVENT_PATH"])
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as outputs:
        for job in Jobs:
            enabled = str(job in selected).lower()
            print(f"{job.name.lower()}={enabled}", file=outputs)


if __name__ == "__main__":
    main()
