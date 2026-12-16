"""GPU launcher progress must reach the run log ahead of solver output."""

import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import Log
from strut_gui.engine.strut_cli import _RunReader


class GPUProgressTest(TestCase):
    def test_setup_is_progress_and_failures_remain_diagnostics(self):
        events = []
        reader = _RunReader(None, None, None, events.append, False, {})
        for message in (
            "Compiling Strut GPU backend for this machine...",
            "Calibrating Strut GPU material sweeps for this GPU and CPU thread setting.",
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
