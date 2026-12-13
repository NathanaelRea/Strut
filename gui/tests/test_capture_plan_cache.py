"""Checks for capture planning reuse and request-time safety."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import FieldLayout, fiber_warning
from strut_gui.engine.fake import Fake
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import resolve_tcl, scan_tcl
from strut_gui.workspace import CAPTURE_LAYOUT_CACHE_SIZE, CAPTURE_RESERVE, Workspace


class CapturePlanCacheTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XDG_CACHE_HOME": str(directory / "cache"),
                    "XDG_STATE_HOME": str(directory / "state"),
                },
            )
        )
        os.environ.pop("STRUT_GUI_RETENTION_BYTES", None)
        os.environ.pop("STRUT_GUI_RESERVE_BYTES", None)
        self.disk = self.enterContext(
            patch(
                "strut_gui.workspace.shutil.disk_usage",
                return_value=SimpleNamespace(free=512 * 1024**2),
            )
        )
        root = directory / "models"
        root.mkdir()
        self.script = root / "model.tcl"
        self.script.write_text("model basic -ndm 3 -ndf 6\n")
        self.engine = Fake()
        self.workspace = Workspace(
            self.engine,
            [root],
            OutputFiles(),
            {".tcl": ("tcl", scan_tcl, resolve_tcl)},
            saved_runs=directory / "runs",
        )
        self.addCleanup(self.workspace.close)
        model = self.engine.inspect(self.script)
        self.inspect = self.enterContext(
            patch.object(self.workspace, "inspect", return_value=("model", model))
        )
        self.engine_layouts = self.engine.layouts
        self.layouts = self.enterContext(
            patch.object(self.engine, "layouts", wraps=self.engine_layouts)
        )

    def plan(self, capture=None, steps=None):
        return self.workspace.capture_plan(str(self.script), 1, capture, steps)

    def test_default_full_fits_with_low_free_space(self):
        full, _, _ = self.plan()
        self.assertEqual(full["capture"], {"preset": "full"})
        self.assertEqual(full["recommended"]["preset"], "full")

        steps = (64 * 1024**2) // full["per100StepsBytes"] * 100
        plan, _, _ = self.plan({"preset": "full"}, steps=steps)
        self.assertGreater(plan["totalBytes"], self.disk.return_value.free // 10)
        self.assertTrue(plan["fits"])
        self.assertIsNone(plan["retention"]["refusal"])
        self.assertIsNone(plan["wouldEvict"])

    def test_default_falls_back_when_full_exceeds_available_space(self):
        standard, _, _ = self.plan({"preset": "standard"})
        self.disk.return_value = SimpleNamespace(
            free=CAPTURE_RESERVE + standard["totalBytes"]
        )
        plan, _, _ = self.plan()
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["capture"], {"preset": "standard"})
        self.assertEqual(plan["recommended"]["preset"], "standard")

    def test_start_defaults_to_full_and_remembers_explicit_capture(self):
        path = str(self.script)
        explicit = {"preset": "standard"}
        with patch.object(self.engine, "run", return_value=1):
            first = self.workspace.start(path, 1)
            self.assertEqual(
                self.workspace.runs[first].capture_plan["capture"], {"preset": "full"}
            )
            self.assertIsNone(self.workspace.last_capture(path)["capture"])

            self.workspace.start(path, 1, explicit)
            self.assertEqual(self.workspace.last_capture(path)["capture"], explicit)
            last = self.workspace.start(path, 1)
            self.assertEqual(
                self.workspace.runs[last].capture_plan["capture"], explicit
            )
            self.assertEqual(self.plan()[0]["capture"], {"preset": "full"})

    def test_free_space_reserve_applies_to_plan_and_running_recorder(self):
        self.disk.return_value = SimpleNamespace(free=CAPTURE_RESERVE - 1)
        self.assertFalse(self.plan(steps=1)[0]["fits"])
        with patch.dict(os.environ, {"STRUT_GUI_RESERVE_BYTES": "4096"}):
            workspace = Workspace(
                self.engine,
                [self.script.parent],
                OutputFiles(),
                {".tcl": ("tcl", scan_tcl, resolve_tcl)},
                saved_runs=self.workspace.saved_runs,
            )
            self.addCleanup(workspace.close)
        with patch.object(self.engine, "run", return_value=1):
            run_id = workspace.start(str(self.script), 1, {"preset": "quick"}, steps=1)
        run = workspace.runs[run_id]
        self.assertEqual(run.capture_plan["reserveBytes"], 4096)
        self.assertEqual(run.reserve_bytes, 4096)

    def test_default_retention_follows_disk_space_without_a_fixed_quota(self):
        self.disk.return_value = SimpleNamespace(free=64 * 1024**3)
        full, _, _ = self.plan({"preset": "full"}, steps=100)
        steps = (24 * 1024**3 // full["totalBytes"]) * 100
        plan, _, _ = self.plan({"preset": "full"}, steps=steps)
        self.assertGreater(plan["totalBytes"], 20 * 1024**3)
        self.assertTrue(plan["fits"])
        self.assertIsNone(plan["retention"]["budgetBytes"])
        self.assertIsNone(plan["retention"]["refusal"])
        self.assertIsNone(plan["wouldEvict"])

    def test_configured_retention_limit_still_refuses_explicit_full(self):
        path = str(self.script)
        with patch.dict(os.environ, {"STRUT_GUI_RETENTION_BYTES": "1"}):
            workspace = Workspace(
                self.engine,
                [self.script.parent],
                OutputFiles(),
                {".tcl": ("tcl", scan_tcl, resolve_tcl)},
                saved_runs=self.workspace.saved_runs,
            )
            self.addCleanup(workspace.close)

        plan, _, _ = workspace.capture_plan(path, 1, {"preset": "full"})
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["recommended"]["preset"], "quick")
        self.assertTrue(plan["retention"]["refusal"])
        with self.assertRaisesRegex(ValueError, "1-byte budget"):
            workspace.start(path, 1, {"preset": "full"})

    def test_fibre_warning_reports_time_and_storage_costs(self):
        self.assertIn("recorder time", fiber_warning(100_000, 10_000, 0, 0))
        self.assertIn("129 MiB of storage", fiber_warning(1, 1, 129 * 1024**2, 0))
        self.assertIn(
            "129 MiB of storage per 100 steps",
            fiber_warning(100_000, None, None, 129 * 1024**2),
        )
        self.assertIsNone(fiber_warning(1, 1, 0, 0))

    def test_wide_fibre_recording_warns_and_can_start(self):
        quantity = "fiberStressStrain"
        capture = {"preset": "none", "quantities": {quantity: {}}}

        def layouts(model, options):
            layouts = self.engine_layouts(model, options)
            if quantity in options:
                layouts.append(
                    FieldLayout(
                        quantity, quantity, 100_000, [{"id": 1}], options[quantity]
                    )
                )
            return layouts

        self.layouts.side_effect = layouts
        with patch.object(self.engine, "estimate_steps", return_value=None):
            unknown, _, _ = self.plan(capture)
        self.assertIsNone(unknown["fits"])
        self.assertNotIn("refusal", unknown)
        fibre = next(row for row in unknown["quantities"] if row["id"] == quantity)
        self.assertGreater(fibre["recorderValuesPerStep"], 290_304)
        self.assertIn("ms of recorder time per step", fibre["warning"])
        self.assertIn("Total steps are unknown", fibre["warning"])
        self.assertNotIn("refusal", fibre)

        with patch.object(self.engine, "run", return_value=1):
            run_id = self.workspace.start(str(self.script), 1, capture, steps=10)
        self.assertTrue(self.workspace.runs[run_id].capture_plan["fits"])

    def test_preview_reuses_displayed_model_but_launch_validates_inputs(self):
        model = self.inspect.return_value[1]
        preview_id = self.workspace.remember(self.script, model)
        self.workspace.capture_plan(str(self.script), 1, None, preview_id=preview_id)
        self.inspect.assert_not_called()
        self.workspace.capture_plan(str(self.script), 1, None, preview_id="missing")
        self.inspect.assert_called_once()
        self.inspect.reset_mock()
        self.disk.return_value = SimpleNamespace(free=0)
        with self.assertRaisesRegex(ValueError, "exceeds free disk space"):
            self.workspace.start(str(self.script), 1, {"preset": "full"})
        self.inspect.assert_called_once()

    def test_reuses_layouts_and_refreshes_history_disk_and_retention(self):
        before, _, fingerprint = self.plan()
        self.assertEqual(self.layouts.call_count, 2)
        self.assertEqual(before["stepCount"], 600)
        self.assertTrue(before["fits"])
        before["supported"]["nodeDisplacement"][0][0] = -1

        self.workspace.write_state(
            self.script,
            {
                "history": [
                    {
                        "fingerprint": fingerprint,
                        "steps": 8,
                        "engine": self.engine.version(),
                        "threads": 1,
                        "capture": json.dumps({"preset": "full"}),
                        "wallMs": 100,
                    }
                ]
            },
        )
        self.workspace.retention_budget = 0
        self.disk.return_value = SimpleNamespace(free=0)
        after, _, _ = self.plan({"preset": "full"})
        self.assertEqual(self.layouts.call_count, 4)
        self.assertEqual(after["supported"]["nodeDisplacement"], [[1, 18]])
        self.assertEqual(after["stepCount"], 8)
        self.assertEqual(after["time"]["source"], "history")
        self.assertEqual(after["freeBytes"], 0)
        self.assertFalse(after["fits"])
        self.assertTrue(after["retention"]["refusal"])
        with self.assertRaisesRegex(ValueError, "exceeds free disk space"):
            self.workspace.start(str(self.script), 1, {"preset": "full"})
        self.assertEqual(self.layouts.call_count, 4)
        self.assertFalse(self.workspace.runs)

    def test_layouts_follow_scope_inputs_and_model_identity(self):
        self.plan()
        capture = {
            "preset": "none",
            "quantities": {"memberForce": {"elements": [[2, 3]]}},
        }
        first, _, old_fingerprint = self.plan(capture, steps=10)
        self.assertEqual(self.layouts.call_count, 3)
        member = next(row for row in first["quantities"] if row["id"] == "memberForce")
        self.assertEqual(member["entities"], 2)
        self.assertGreater(member["availableEntities"], 2)
        self.assertEqual(member["values"], 24)
        self.assertEqual(first, self.plan(capture, steps=10)[0])
        self.assertEqual(self.layouts.call_count, 3)

        with self.script.open("a") as source:
            source.write("# revision\n")
        _, _, fingerprint = self.plan(capture, steps=10)
        self.assertNotEqual(fingerprint, old_fingerprint)
        self.assertEqual(self.layouts.call_count, 6)

        changed_model = self.engine.inspect(self.script)
        changed_model.geometry.nodeIds = [1, 2]
        self.inspect.return_value = "model", changed_model
        after, _, _ = self.plan(capture, steps=10)
        self.assertEqual(self.layouts.call_count, 9)
        self.assertEqual(after["supported"]["nodeDisplacement"], [[1, 2]])
        self.assertEqual(after["legacyFrameBytes"], 12 * 2 * 10)

    def test_bounds_number_of_cached_layout_summaries(self):
        for tag in range(1, CAPTURE_LAYOUT_CACHE_SIZE + 2):
            self.plan(
                {
                    "preset": "none",
                    "quantities": {"memberForce": {"elements": [[tag, tag]]}},
                }
            )
        self.assertEqual(
            len(self.workspace.capture_layout_cache), CAPTURE_LAYOUT_CACHE_SIZE
        )
