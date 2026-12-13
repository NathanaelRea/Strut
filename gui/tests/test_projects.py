"""Input snapshots, template runs and portable archives."""

import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import requires_solver

from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import resolve_tcl, scan_tcl
from strut_gui.projects import study_script, unit_labels
from strut_gui.workspace import Run, Workspace
from test_telemetry import QuickEngine


class ProjectTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                "os.environ",
                {
                    "XDG_CACHE_HOME": str(self.root / "cache"),
                    "XDG_STATE_HOME": str(self.root / "state"),
                },
            )
        )
        self.model = self.root / "model.tcl"
        self.model.write_text("source nodes.tcl\nset modulus {{E}}\n")
        self.nodes = self.root / "nodes.tcl"
        self.nodes.write_text("node 1 0 0\n")
        self.workspace = Workspace(
            QuickEngine(),
            [self.root],
            OutputFiles(),
            {".tcl": ("tcl", scan_tcl, resolve_tcl)},
            saved_runs=self.root / "runs",
        )
        self.addCleanup(self.workspace.close)

    def test_template_and_portable_run(self):
        original = self.model.read_bytes()
        run_id = self.workspace.start(
            str(self.model), units={"force": "kN"}, parameters={"E": 25000}
        )
        run = self.workspace.run(run_id)
        with run.condition:
            self.assertTrue(
                run.condition.wait_for(lambda run=run: run.status != "running", 5)
            )
        self.assertEqual(run.status, "completed", run.info())
        self.assertEqual(self.model.read_bytes(), original)
        self.assertFalse(
            any(".strut-study-" in item.path for item in self.workspace.scripts)
        )
        self.assertFalse(list(self.root.glob(".strut-study-*")))
        self.nodes.write_text("changed")
        self.model.write_text("changed")
        for saved in (False, True):
            if saved:
                self.workspace.pin_run(run_id, True)
            with (
                self.workspace.export_project(run_id) as stream,
                ZipFile(stream) as archive,
            ):
                project = json.loads(archive.read("project.json"))
                self.assertEqual(project["units"]["force"], "kN")
                self.assertEqual(project["provenance"]["parameters"], {"E": 25000})
                expected = original.replace(b"{{E}}", b"25000")
                self.assertEqual(
                    project["provenance"]["scriptHash"], sha256(expected).hexdigest()
                )
                self.assertEqual(
                    archive.read(f"{run_id}/__gui_inputs/model.tcl"), expected
                )
                self.assertEqual(
                    archive.read(f"{run_id}/__gui_inputs/nodes.tcl"), b"node 1 0 0\n"
                )
                with TemporaryDirectory() as target:
                    archive.extractall(target)
                    restored = Run.restore(Path(target) / run_id)
                    self.assertEqual(restored.units, run.units)
                    self.assertEqual(restored.provenance, run.provenance)
                    self.assertEqual(restored.frame_count, 1)
            self.assertEqual(run.saved, saved)

    def test_invalid_parameters_and_units(self):
        for params in (
            {"E": True},
            {"E": float("nan")},
            {"F": 5},
            {"E": "1; exit"},
            {"E": None},
        ):
            with self.assertRaises(ValueError):
                study_script(self.model, params)
        with self.assertRaises(ValueError):
            unit_labels({"force": 42})
        self.assertFalse(list(self.root.glob(".strut-study-*")))

    @requires_solver
    def test_real_study_matches_native_recorders(self):
        from serve import find_strut
        from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI

        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        self.model.write_text("""wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 {{E}}
element truss 1 1 2 2 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
recorder Node -file disp.out -time -node 2 -dof 1 disp
recorder Node -file base.out -time -node 1 -dof 1 reaction
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 8
algorithm Newton
integrator LoadControl 0.5
analysis Static
analyze 2
""")
        self.workspace.engine = engine
        for stiffness in (100, 200):
            run_id = self.workspace.start(
                str(self.model), parameters={"E": stiffness}, capture={"preset": "full"}
            )
            run = self.workspace.run(run_id)
            with run.condition:
                self.assertTrue(
                    run.condition.wait_for(lambda run=run: run.status != "running", 10)
                )
            self.assertEqual(run.status, "completed", run.info())
            self.assertEqual(
                self.workspace.model_properties(run.model_id)["materials"][0]["source"],
                {"path": str(self.model.resolve()), "line": 7},
            )
            displacement = run.history(2)
            reactions = run.reactions()
            for name, values in [
                ("disp.out", displacement["ux"]),
                ("base.out", reactions["fx"]),
            ]:
                rows = (run.workdir / name).read_text().splitlines()
                self.assertEqual(len(rows), 2)
                for row, value in zip(rows, values, strict=True):
                    self.assertAlmostEqual(float(row.split()[1]), value)
            self.assertAlmostEqual(displacement["ux"][-1], 10 / stiffness)
            self.assertAlmostEqual(reactions["nodalBalance"]["relative"], 0.0)
