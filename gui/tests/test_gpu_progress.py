"""GPU launcher progress must reach the run log ahead of solver output."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import Log
from strut_gui.engine.fake import Fake
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import _RunReader
from strut_gui.workspace import Workspace


class GPUProgressTest(TestCase):
    def test_setup_is_progress_and_failures_remain_diagnostics(self):
        events = []
        reader = _RunReader(None, None, None, events.append, False, {})
        for message in (
            "Compiling Strut GPU backend for this machine...",
            "Calibrating Strut GPU scheduling, CPU workers and material placement.",
            "Strut GPU selected 6 CPU workers and a 12% factorization work budget.",
            "gpu_guard: VRAM 2.00 -> peak 4.00 GiB, lowest MemAvailable 20.0 GiB",
        ):
            reader.line("stderr", message.encode())
            self.assertEqual(events[-1], Log("stdout", message))
        for message in (
            "Warning: Strut GPU calibration failed",
            "gpu_guard: killed the job",
        ):
            reader.line("stderr", message.encode())
            self.assertEqual(events[-1], Log("stderr", message))

    def test_only_automatic_gpu_jobs_default_to_calibration(self):
        with (
            TemporaryDirectory() as temp,
            patch.dict(os.environ, {"STRUT_BACKEND": "gpu"}),
        ):
            for key in (
                "STRUT_THREADS",
                "STRUT_GPU_FIBERS",
                "STRUT_GPU_STEEL",
                "STRUT_GPU_CALIBRATE",
            ):
                os.environ.pop(key, None)
            workspace = Workspace(Fake(), [], OutputFiles(), {}, Path(temp) / "saved")
            self.addCleanup(workspace.close)
            workspace.max_threads = 16
            self.assertTrue(workspace.meta()["threads"]["auto"])
            os.environ["STRUT_THREADS"] = "5"
            self.assertEqual(workspace.meta()["threads"], {"default": 5, "max": 16})
            os.environ.pop("STRUT_THREADS")
            os.environ["STRUT_GPU_CALIBRATE"] = "0"
            self.assertNotIn("auto", workspace.meta()["threads"])
            os.environ["STRUT_BACKEND"] = "cpu"
            os.environ.pop("STRUT_GPU_CALIBRATE")
            self.assertEqual(workspace.meta()["threads"], {"default": 16, "max": 16})
