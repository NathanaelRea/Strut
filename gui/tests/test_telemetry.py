"""Exercise history persistence with a solver-free workspace."""

import hashlib
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.database import Database
from strut_gui.domain import (
    Analyze,
    AnalyzeStart,
    Frame,
    InspectError,
    Log,
    Model,
    TclError,
)
from strut_gui.engine.fake import Fake
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import resolve_tcl, scan_tcl
from strut_gui.workspace import Workspace


class QuickEngine(Fake):
    def __init__(self):
        self.error = None
        self.exit_code = 0
        self.return_code = 0
        self.wait_for_cancel = False
        self.running = Event()
        self.inspect_count = 0

    def inspect(self, script, count=0, cancel=None):
        self.inspect_count += 1
        if not count and self.error is not None:
            raise InspectError(
                TclError(self.error, "model setup stack", str(script), 3),
                "engine setup log",
            )
        return super().inspect(script, count, cancel)

    def run(self, script, workdir, emit, cancel, threads, capture):
        details = self.inspect(script)
        emit(Model(details.geometry, details=details))
        emit(Log("stderr", "WARNING test diagnostic"))
        command = "analyze(1, 0.05)"
        emit(AnalyzeStart(1, command, 1))
        self.running.set()
        if self.wait_for_cancel and cancel.wait(2):
            return -15
        if self.exit_code:
            return self.exit_code
        path = workdir / "response.out"
        path.write_text("0.05 0\n")
        width = 3 * len(details.geometry.nodeIds)
        emit(Frame(0.05, pack(f"<{width}f", *([0.0] * width))))
        emit(Analyze(1, command, self.return_code, 0.05, 1))
        return 0


class WorkspaceHistory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                "os.environ",
                {
                    "XDG_CACHE_HOME": str(self.root / "cache"),
                    "XDG_DATA_HOME": str(self.root / "data"),
                    "XDG_STATE_HOME": str(self.root / "state"),
                    "STRUT_GUI_RETENTION_BYTES": str(1 << 30),
                },
            )
        )
        self.inputs = self.root / "scripts"
        self.inputs.mkdir()
        self.script = self.inputs / "model.tcl"
        self.script.write_text("model BasicBuilder -ndm 2 -ndf 2\nnode 1 0 0\n")
        self.saved = self.root / "runs"
        self.engine = QuickEngine()
        self.database_path = self.root / "strut.db"

    def create_workspace(self):
        return Workspace(
            self.engine,
            [self.inputs],
            OutputFiles(),
            {".tcl": ("tcl", scan_tcl, resolve_tcl)},
            saved_runs=self.saved,
            database=Database(self.database_path),
        )

    def items(self, kind, **filters):
        return Database(self.database_path).history(kind=kind, **filters)["items"]

    def test_inspection_records_failures_and_cache_hits(self):
        workspace = self.create_workspace()
        self.addCleanup(workspace.close)
        missing = self.inputs / "missing.tcl"
        with self.assertRaises(FileNotFoundError):
            workspace.open_script(str(missing))
        self.assertEqual(self.items("open")[0]["path"], str(missing))

        self.engine.error = "unsupported test material"
        with self.assertRaises(InspectError):
            workspace.inspect(str(self.script))
        failed = self.items("inspection")[0]
        self.assertEqual(
            (failed["status"], failed["file"], failed["line"]),
            ("failed", str(self.script), 3),
        )
        self.assertEqual(failed["diagnostics"][0]["kind"], "unsupported")
        self.assertEqual(failed["diagnostics"][1]["message"], "engine setup log")
        self.assertEqual(failed["environment"]["name"], "fake")
        self.assertEqual(
            failed["scriptHash"], hashlib.sha256(self.script.read_bytes()).hexdigest()
        )

        self.engine.error = None
        first = workspace.inspect(str(self.script))
        self.assertEqual(workspace.inspect(str(self.script))[0], first[0])
        self.assertEqual(self.engine.inspect_count, 2)
        successes = self.items("inspection", status="success")
        self.assertEqual(
            [item["options"]["source"] for item in successes],
            ["memory cache", "solver"],
        )
        self.assertEqual(
            self.items("inspection", status="resolved")[0]["id"], failed["id"]
        )

        with self.assertRaises(FileNotFoundError):
            workspace.modes(str(self.script), 2)
        modal = self.items("inspection", status="failed")[0]
        self.assertEqual(modal["operation"], "modal")
        self.assertEqual(modal["stages"][0]["kind"], "modal")
        self.assertFalse(modal.get("regression", False))

    def test_legacy_state_and_archived_runs_carry_over(self):
        workspace = self.create_workspace()
        self.addCleanup(workspace.close)
        state_path = workspace.state_file(self.script)
        original = {"capture": {"preset": "quick"}}
        state_path.write_text(json.dumps(original))

        self.assertEqual(workspace.last_capture(str(self.script)), original)
        self.assertEqual(
            json.loads(workspace.database.get_setting(f"model:{self.script}")), original
        )
        state_path.unlink()
        self.assertEqual(workspace.last_capture(str(self.script)), original)

        run_id = workspace.start(str(self.script), threads=1)
        run = workspace.run(run_id)
        with run.condition:
            self.assertTrue(run.condition.wait_for(lambda: run.status != "running", 5))
        self.assertTrue(workspace.pin_run(run_id, True)["saved"])

        [entry] = self.items("run")
        self.assertEqual(entry["frames"], 1)
        self.assertEqual(entry["diagnostics"][0]["message"], "WARNING test diagnostic")
        self.assertEqual(entry["stages"][0]["kind"], "transient")
        self.assertEqual(entry["artifacts"]["state"], "saved")
        self.assertIn(
            "response.out", [file["path"] for file in entry["artifacts"]["files"]]
        )
        self.assertEqual(entry["options"]["capture"]["preset"], "quick")
        self.assertEqual(entry["environment"]["threads"], 1)
        self.assertEqual(
            entry["scriptHash"], hashlib.sha256(self.script.read_bytes()).hexdigest()
        )

        workspace.close()
        restored = self.create_workspace()
        self.addCleanup(restored.close)
        archived = self.items("run")
        self.assertEqual([run["id"] for run in archived], [entry["id"]])
        self.assertEqual(restored.run(run_id).info()["frames"], 1)
        restored.pin_run(run_id, False)
        self.assertEqual(self.items("run")[0]["artifacts"]["state"], "transient")
        restored.delete_run(run_id)
        after = self.items("run")[0]
        self.assertEqual(after["status"], "success")
        self.assertEqual(after["artifacts"]["state"], "deleted")
        self.assertFalse((self.saved / run_id).exists())

    def test_catalog_records_missing_and_present_inputs(self):
        self.script.write_text(
            self.script.read_text()
            + "source missing.tcl\n"
            + "timeSeries Path 3 -filePath {recorded motion.txt} -fileTime missing_times.txt\n"
        )
        present = self.inputs / "recorded motion.txt"
        present.write_text("0.01\n")
        workspace = self.create_workspace()
        self.addCleanup(workspace.close)
        with sqlite3.connect(self.database_path) as db:
            dependencies = {
                path: json.loads(details)
                for path, details in db.execute(
                    "SELECT dependency_path, details FROM model_dependencies WHERE model_path = ?",
                    (str(self.script),),
                )
            }
        self.assertTrue(dependencies[str(present)]["exists"])
        self.assertEqual(dependencies[str(present)]["kind"], "input")
        self.assertFalse(dependencies[str(self.inputs / "missing_times.txt")]["exists"])
        self.assertEqual(
            dependencies[str(self.inputs / "missing.tcl")]["kind"], "source"
        )

    def test_database_errors_do_not_interrupt_inspection(self):
        workspace = self.create_workspace()
        self.addCleanup(workspace.close)
        with (
            patch.object(
                workspace.database,
                "record",
                side_effect=sqlite3.OperationalError("locked"),
            ),
            self.assertLogs("strut_gui.telemetry", level="WARNING"),
        ):
            _, model = workspace.inspect(str(self.script))
            self.assertTrue(model.geometry.nodeIds)

    def test_crashes_nonconvergence_and_cancellation_keep_outcomes(self):
        workspace = self.create_workspace()
        self.addCleanup(workspace.close)

        def run_once(*, cancel=False):
            run = workspace.run(workspace.start(str(self.script)))
            if cancel:
                self.assertTrue(self.engine.running.wait(5))
                run.request_cancel()
            with run.condition:
                self.assertTrue(
                    run.condition.wait_for(lambda: run.status != "running", 5)
                )
            # The worker finalizes the diagnostic record while holding this lock.
            return next(
                row for row in workspace.list_runs() if row["runId"] == run.run_id
            )

        self.engine.exit_code = -11
        crash = run_once()
        crash_diag = self.items("run", q=crash["runId"])[0]
        self.assertEqual(crash_diag["status"], "failed")
        self.assertEqual(crash_diag["message"], "Solver exited on signal 11")

        self.engine.exit_code = 0
        self.engine.return_code = -3
        failed = run_once()
        diagnostic = self.items("run", q=failed["runId"])[0]
        self.assertEqual(diagnostic["status"], "failed")
        self.assertEqual(diagnostic["stages"][0]["returnCode"], -3)

        self.engine.return_code = 0
        self.engine.running.clear()
        self.engine.wait_for_cancel = True
        cancelled = run_once(cancel=True)
        diagnostic = self.items("run", q=cancelled["runId"])[0]
        self.assertEqual(diagnostic["status"], "cancelled")
        self.assertEqual(diagnostic["stages"][0]["status"], "cancelled")
