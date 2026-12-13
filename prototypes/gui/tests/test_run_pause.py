"""Exercise live run controls without building a solver."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
from time import sleep
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import RunControl
from strut_gui.engine.fake import Fake
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import ProbeEngine, resolve_tcl, scan_tcl
from strut_gui.workspace import Workspace


class PauseTests(unittest.TestCase):
    def test_fake_resume_and_workspace_shutdown_while_paused(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XDG_CACHE_HOME": str(root / "cache"),
                    "XDG_STATE_HOME": str(root / "state"),
                },
            )
        )
        script = root / "test.tcl"
        script.touch()
        workspace = Workspace(
            Fake(), [root], OutputFiles(), {".tcl": ("tcl", scan_tcl, resolve_tcl)}
        )
        self.addCleanup(workspace.close)
        run = workspace.run(workspace.start(str(script)))

        # The first pause can arrive while the worker is still preparing the run.
        run.request_pause(True)
        run.request_pause(True)
        frames = run.frame_count
        sleep(0.1)
        self.assertEqual(run.frame_count, frames)
        self.assertEqual(run.info()["status"], "running")
        self.assertTrue(workspace.run_history()["runs"][0]["paused"])

        run.request_pause(False)
        with run.condition:
            self.assertTrue(run.condition.wait_for(lambda: run.frame_count > frames, 3))
        run.request_pause(True)
        workspace.close()
        self.assertEqual(run.info()["status"], "cancelled")
        self.assertFalse(run.info()["paused"])
        _, events, _ = run.read_events(0)
        pauses = [
            item["paused"]
            for event in events
            if (item := event.to_json())["kind"] == "pause"
        ]
        self.assertEqual(pauses, [True, False, True, False])
        with self.assertRaisesRegex(ValueError, "no longer active"):
            run.request_pause(True)

    def test_probe_preserves_the_child_and_reaps_it_on_paused_cancel(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        script = root / "heartbeat.py"
        script.write_text(
            "import os, time\n"
            "from pathlib import Path\n"
            "Path('pid').write_text(str(os.getpid()))\n"
            "for step in range(1000):\n"
            "    with open('steps', 'a') as stream:\n"
            "        stream.write(f'{step}\\n')\n"
            "    if step == 0:\n"
            "        print('ready', flush=True)\n"
            "    time.sleep(0.02)\n"
        )

        class Probe:
            name = "heartbeat"
            binary = sys.executable

            def launch(self, script, workdir, inspect, count, capture):
                return [self.binary, str(script)], workdir

        ready = Event()
        changes = []
        control = RunControl(Condition(), changes.append)
        results = []

        def worker():
            try:
                results.append(
                    ProbeEngine(Probe()).run(
                        script, root, lambda event: ready.set(), control, None, {}
                    )
                )
            finally:
                control.finish()

        thread = Thread(target=worker)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(control.set)
        self.assertTrue(ready.wait(3))
        control.request(True)
        pid = int((root / "pid").read_text())
        steps = root / "steps"
        frozen = steps.read_bytes()
        sleep(0.1)
        self.assertEqual(steps.read_bytes(), frozen)

        control.request(False)
        sleep(0.12)
        control.request(True)
        values = steps.read_text().splitlines()
        self.assertGreater(len(values), len(frozen.splitlines()))
        self.assertEqual(list(map(int, values)), list(range(len(values))))
        self.assertEqual(int((root / "pid").read_text()), pid)

        control.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(results), 1)
        self.assertLess(results[0], 0)
        self.assertEqual(changes, [True, False, True, False])
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_resumed_nonlinear_transient_matches_uninterrupted_history(self):
        from serve import find_strut
        from strut_gui.domain import Frame, Log
        from strut_gui.engine.strut_cli import StrutCLI

        try:
            binary = find_strut()
        except SystemExit as exc:
            self.skipTest(str(exc))
        root = Path(self.enterContext(TemporaryDirectory()))
        script = root / "transient.tcl"
        script.write_text("""wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
mass 2 2 0
uniaxialMaterial Steel01 1 0.1 100 0.02
element truss 1 1 2 1 1
timeSeries Path 1 -dt 0.1 -values {0 1 4 0 -3 -1 2 1 0}
pattern UniformExcitation 1 1 -accel 1
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 20
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
for {set i 0} {$i < 40} {incr i} {
    if {[analyze 1 0.02] != 0} {error "transient failed"}
    after 5
}
""")

        def simulate(pause):
            work = root / ("paused" if pause else "normal")
            work.mkdir()
            control = RunControl(Condition(), lambda paused: None)
            frames, log, results = [], [], []
            started = Event()

            def emit(event):
                if isinstance(event, Frame):
                    frames.append(event)
                    if len(frames) == 12:
                        started.set()
                if isinstance(event, Log):
                    log.append(event.text)

            def worker():
                try:
                    results.append(
                        ProbeEngine(StrutCLI(binary)).run(
                            script, work, emit, control, 1, {}
                        )
                    )
                finally:
                    control.finish()

            thread = Thread(target=worker)
            thread.start()
            try:
                if pause:
                    self.assertTrue(started.wait(5), log)
                    control.request(True)
                    n = len(frames)
                    self.assertLess(n, 40)
                    sleep(0.08)
                    self.assertEqual(len(frames), n)
                    control.request(False)
                thread.join(10)
                self.assertEqual(results, [0], log)
                self.assertEqual(len(frames), 40, log)
                return frames
            finally:
                control.set()
                thread.join(2)

        self.assertEqual(simulate(False), simulate(True))
