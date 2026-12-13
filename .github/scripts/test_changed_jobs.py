import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from changed_jobs import (
    ALL,
    GUI_FULL,
    SOLVER,
    SOLVER_CI,
    Jobs,
    jobs_for_event,
    select_jobs,
)


class JobSelectionTest(unittest.TestCase):
    def test_path_rules(self):
        cases = [
            (["AGENTS.md", "docs/plot.svg", "scripts/docs/render.py"], Jobs.NONE),
            (
                [
                    "benchmark/dashboard/src/main.ts",
                    ".github/actions/dashboard/action.yml",
                ],
                Jobs.DASHBOARD,
            ),
            (["gui/UX.md"], Jobs.NONE),
            (["gui/web/pnpm-lock.yaml"], Jobs.GUI),
            (["gui/check_seams.py"], Jobs.GUI),
            (["gui/strut_gui/serve.py"], GUI_FULL),
            (["gui/tests/test_probe.py"], GUI_FULL),
            (["scripts/smoke_test_wheel.py"], GUI_FULL),
            (["tests/unit/test_beams.py"], Jobs.BACKEND),
            ([".github/scripts/test_mpi_parity.sh"], Jobs.BACKEND),
            (["src/python/strut/opensees.py"], SOLVER_CI),
            ([".github/actions/setup-ci/action.yml"], SOLVER_CI),
            ([".github/scripts/benchmark/compare.sh"], Jobs.BENCHMARK),
            (
                [".github/scripts/benchmark/record_history.sh"],
                Jobs.BENCHMARK | Jobs.DASHBOARD,
            ),
            (["scripts/setup_benchmark_perf.sh"], Jobs.BENCHMARK),
            (
                ["tests/validation/frame.json"],
                Jobs.BACKEND | Jobs.BENCHMARK,
            ),
            (
                ["tests/validation/frame/direct_tcl_case.json"],
                Jobs.BACKEND | Jobs.BENCHMARK | Jobs.GUI,
            ),
            (["tests/fixtures/frame.tcl"], SOLVER),
            (["scripts/setup_opensees.py"], SOLVER),
            (["src/mojo/solver/case.mojo"], SOLVER),
            (["uv.lock"], SOLVER),
            ([".github/scripts/changed_jobs.py"], ALL),
            (["future-path/options.toml"], ALL),
            ([], Jobs.NONE),
        ]
        for paths, expected in cases:
            with self.subTest(paths=paths):
                self.assertEqual(select_jobs(paths), expected)

    def test_mixed_change_combines_jobs(self):
        self.assertEqual(
            select_jobs(
                [
                    "gui/web/src/main.ts",
                    "tests/unit/test_beam.py",
                    "benchmark/dashboard/src/main.ts",
                    ".github/scripts/benchmark/compare.sh",
                ]
            ),
            Jobs.GUI | Jobs.BACKEND | Jobs.BENCHMARK | Jobs.DASHBOARD,
        )


class ChangedPathsTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "repo"
        self.event = Path(scratch.name) / "event.json"
        self.root.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "CI test")
        self.git("config", "user.email", "ci@example.com")
        self.git("config", "commit.gpgsign", "false")
        self.before = self.write_commit("tests/unit/test_initial.py")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def write_file(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test\n", encoding="utf-8")

    def write_commit(self, name):
        self.write_file(name)
        self.git("add", ".")
        self.git("commit", "-qm", "Add test input")
        return self.git("rev-parse", "HEAD")

    def select(self, event_name, event_data):
        self.event.write_text(json.dumps(event_data), encoding="utf-8")
        return jobs_for_event(event_name, self.event, cwd=self.root)

    def test_pull_request_uses_the_merge_base(self):
        base = self.write_commit("src/mojo/base.mojo")
        self.git("checkout", "-qb", "pr", self.before)
        head = self.write_commit("gui/web/src/with\nnewline.ts")
        event = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
        self.assertEqual(self.select("pull_request", event), Jobs.GUI)

    def test_push_includes_the_source_and_destination_of_a_rename(self):
        self.git("mv", "tests/unit/test_initial.py", "renamed.md")
        self.git("commit", "-qm", "Rename test input")
        after = self.git("rev-parse", "HEAD")
        self.assertEqual(
            self.select("push", {"before": self.before, "after": after}),
            Jobs.BACKEND,
        )

    def test_diff_includes_files_past_the_hosted_path_filter_limit(self):
        for number in range(301):
            self.write_file(f"docs/{number}.md")
        after = self.write_commit("src/mojo/solver.mojo")
        self.assertEqual(
            self.select("push", {"before": self.before, "after": after}), SOLVER
        )

    def test_missing_history_runs_all_jobs(self):
        for before in ("0" * 40, "1" * 40, None):
            with self.subTest(before=before):
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(
                        self.select("push", {"before": before, "after": self.before}),
                        ALL,
                    )
                self.assertIn("Running all checks", output.getvalue())

    def test_manual_run_selects_everything_without_event_details(self):
        self.assertEqual(jobs_for_event("workflow_dispatch", self.event), ALL)


if __name__ == "__main__":
    unittest.main()
