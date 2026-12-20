"""Retained result domains can be selected while running and after restart."""

import sys
import unittest
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import (
    CaptureLayouts,
    CaptureOption,
    CaptureRow,
    FieldLayout,
    Frame,
    Geometry,
    Model,
    ModelDetails,
)
from strut_gui.engine.fake import Fake
from strut_gui.engine.output_files import OutputFiles
from strut_gui.workspace import Run, Workspace, result_size


class DomainHistory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                "os.environ",
                {
                    "XDG_CACHE_HOME": str(self.root / "cache"),
                    "XDG_STATE_HOME": str(self.root / "state"),
                    "STRUT_GUI_RETENTION_BYTES": str(1 << 20),
                },
            )
        )
        self.script = self.root / "model.tcl"

    def workspace(self):
        workspace = Workspace(Fake(), [], OutputFiles(), {}, self.root / "saved")
        self.addCleanup(workspace.close)
        return workspace

    def new_run(self, workspace):
        directory = Path(workspace.temp.name) / "parent"
        directory.mkdir()
        run = Run("parent", self.script, directory)
        workspace.runs[run.run_id] = run
        return run

    @staticmethod
    def domain(run, tag):
        coords = [float(tag), 0.0, 0.0]
        geometry = Geometry(2, [tag], coords, [], [])
        details = ModelDetails(
            geometry, {}, {tag: {"coords": coords}}, {}, {}, {}, snapshot=str(tag)
        )
        values = pack("<3f", *coords)
        run.emit(Model(geometry, details=details))
        run.emit(
            CaptureLayouts(
                [
                    FieldLayout(
                        "nodeDisplacement",
                        "displacement",
                        3,
                        [{"id": tag, "offset": 0, "width": 3}],
                        CaptureOption(),
                    )
                ]
            )
        )
        run.emit(Frame(0.5, values))
        run.emit(CaptureRow("nodeDisplacement", 0, 0.5, values))

    def test_relative_peaks_use_reference_and_only_requested_frames(self):
        run = self.new_run(self.workspace())
        self.domain(run, 1)
        run.emit(Frame(1, pack("<3f", -1, 0, 0)))
        run.emit(Frame(2, pack("<3f", 1, 3, -4)))
        self.assertEqual(run.relative_peaks(0, 1, 1), [2, 0, 0, 2])
        self.assertEqual(run.relative_peaks(0, 1, 2), [2, 3, 4, 5])
        self.assertEqual(run.relative_peaks(0, 2, 1), [0, 3, 4, 5])
        self.domain(run, 2)
        with self.assertRaises(ValueError):
            run.relative_peaks(0, 1, 1)

    def assert_domain(self, workspace, row, index):
        domain = workspace.run(row["runId"])
        self.assertEqual(row["parentRunId"], "parent")
        self.assertEqual(row["domainIndex"], index)
        self.assertEqual(row["path"], str(self.script))
        self.assertEqual(row["status"], "completed")
        details, model_id = domain.read_geometry()
        self.assertEqual(details.geometry.nodeIds, [index + 1])
        self.assertIs(workspace.model(model_id), details)
        self.assertEqual(domain.read_frame_meta(0)["firstFrame"], index)
        self.assertEqual(
            domain.read_frame_data(0, 10),
            (pack("<3f", index + 1, 0, 0), index, 1, 3),
        )
        body, headers = domain.field_rows("nodeDisplacement", "data", 0, 10)
        self.assertEqual(body, pack("<3f", index + 1, 0, 0))
        self.assertEqual(headers["X-Frames-Count"], 1)
        status, events, cursor = domain.read_events(0)
        self.assertEqual(status, "completed")
        self.assertEqual(cursor, len(events))
        self.assertEqual(
            [event.to_json()["seq"] for event in events], list(range(cursor))
        )

    def test_live_domains_survive_archive_restart_and_unsave(self):
        workspace = self.workspace()
        run = self.new_run(workspace)
        for tag in (1, 2, 3):
            self.domain(run, tag)
        run.units = {"force": "kN"}
        run.provenance = {"engine": "fake"}
        latest, second, first = workspace.list_runs()
        self.assertEqual((latest["runId"], latest["domainIndex"]), ("parent", 2))
        self.assertEqual(latest["status"], "running")
        self.assert_domain(workspace, first, 0)
        self.assert_domain(workspace, second, 1)
        self.assertEqual(workspace.run(first["runId"]).units, run.units)
        self.assertEqual(workspace.run(second["runId"]).provenance, run.provenance)
        with self.assertRaisesRegex(ValueError, "read-only"):
            workspace.delete_run(first["runId"])
        with self.assertRaisesRegex(ValueError, "read-only"):
            workspace.pin_run(second["runId"], True)

        run.finish(0)
        run.disk_bytes = result_size(run.workdir)
        workspace.pin_run("parent", True)

        reopened = self.workspace()
        history = reopened.run_history()
        self.assertEqual(
            [row["runId"] for row in history["runs"]],
            ["parent", second["runId"], first["runId"]],
        )
        self.assertEqual(history["retention"]["savedBytes"], result_size(run.workdir))
        self.assertTrue(all(row["saved"] for row in history["runs"]))
        self.assertEqual(reopened.run(first["runId"]).units, run.units)
        self.assertEqual(reopened.run(second["runId"]).provenance, run.provenance)
        self.assert_domain(reopened, first, 0)
        self.assert_domain(reopened, second, 1)
        reopened.pin_run("parent", False)
        self.assertFalse(any(row["saved"] for row in reopened.list_runs()))
        self.assertEqual(
            reopened.retention(expected=reopened.retention_budget)["wouldEvict"][
                "runId"
            ],
            "parent",
        )
        self.assert_domain(reopened, second, 1)
        reopened.delete_run("parent")
        self.assertEqual(reopened.list_runs(), [])
        self.assertEqual(reopened.retained_bytes(), 0)
        self.assertFalse(run.workdir.exists())
        with self.assertRaises(FileNotFoundError):
            reopened.run(first["runId"])

    def test_over_budget_reset_discards_all_domains(self):
        workspace = self.workspace()
        run = self.new_run(workspace)
        self.domain(run, 1)
        self.domain(run, 2)
        earlier = workspace.list_runs()[1]["runId"]
        run.refuse_results("Run exceeded retention")
        run.finish(1)
        self.assertEqual(len(workspace.list_runs()), 1)
        self.assertEqual(result_size(run.workdir), 0)
        with self.assertRaises(FileNotFoundError):
            workspace.run(earlier)
