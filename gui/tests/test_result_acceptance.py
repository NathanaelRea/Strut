"""Numerical acceptance of GUI results against pinned OpenSees Tcl recorders."""

import os
import shutil
import subprocess
import sys
import unittest
from hashlib import sha256
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import requires_solver

from serve import find_strut
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI, resolve_tcl, scan_tcl
from strut_gui.workspace import Workspace

FIXTURES = Path(__file__).with_name("fixtures") / "result_acceptance"
REPO = FIXTURES.parents[3]


def pinned_opensees():
    lock = REPO / "scripts/opensees/opensees-linux-64.lock"
    lock_id = sha256(lock.read_bytes()).hexdigest()[:16]
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "strut"
    return (
        Path(os.getenv("STRUT_CACHE_DIR") or cache)
        / "opensees"
        / lock_id
        / "bin/OpenSees"
    )


@requires_solver
class ResultAcceptanceTest(unittest.TestCase):
    def setUp(self):
        try:
            strut = find_strut()
        except SystemExit as exc:
            self.skipTest(str(exc))
        self.opensees = os.getenv("OPENSEES_BIN") or pinned_opensees()
        for name, binary, override in (
            ("Strut", strut, "STRUT_BIN"),
            ("OpenSees", self.opensees, "OPENSEES_BIN"),
        ):
            executable = shutil.which(binary)
            if executable is None:
                message = f"{name} binary unavailable at {binary}. Set {override}."
                if os.getenv(override):
                    self.fail(message)
                self.skipTest(message)
            if name == "OpenSees":
                self.opensees = str(Path(executable).absolute())
            else:
                strut = str(Path(executable).absolute())

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.reference = self.root / "reference"
        self.reference.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XDG_CACHE_HOME": str(self.root / "cache"),
                    "XDG_DATA_HOME": str(self.root / "data"),
                    "XDG_STATE_HOME": str(self.root / "state"),
                },
            )
        )
        self.workspace = Workspace(
            ProbeEngine(StrutCLI(strut)),
            [self.root],
            OutputFiles(),
            {".tcl": ("tcl", scan_tcl, resolve_tcl)},
            saved_runs=self.root / "runs",
        )
        self.addCleanup(self.workspace.close)

    def solve(self, fixture, steps):
        source = FIXTURES / fixture
        script = Path(shutil.copyfile(source, self.root / source.name))
        result = subprocess.run(
            [self.opensees, str(source)],
            cwd=self.reference,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Version 3.8.0", result.stdout + result.stderr)
        run = self.workspace.run(
            self.workspace.start(str(script), capture={"preset": "full"})
        )
        with run.condition:
            self.assertTrue(
                run.condition.wait_for(lambda: run.status != "running", timeout=20),
                run.info(),
            )
        self.assertEqual(run.info()["outcome"], "completed", run.info())
        self.assertEqual(len(run.times), steps, run.info())
        return run

    def recorder(self, name, run, width):
        rows = [
            tuple(map(float, row.split()))
            for row in (self.reference / f"{name}.out").read_text().splitlines()
        ]
        self.assertEqual(len(rows), len(run.times), name)
        for row in rows:
            self.assertEqual(len(row), width + 1, name)
        self.assert_vector(run.times, [row[0] for row in rows], f"{name} times")
        return [row[1:] for row in rows]

    def assert_vector(self, actual, expected, label):
        self.assertEqual(len(actual), len(expected), label)
        for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            # The GUI stores most response components as float32.
            self.assertTrue(
                isclose(value, reference, rel_tol=5e-7, abs_tol=5e-9),
                f"{label}[{index}] = {value}, OpenSees = {reference}",
            )

    def assert_displacements(self, run, rows, nodes, dimension):
        for index, tag in enumerate(nodes):
            history = run.history(tag)
            self.assert_vector(history["times"], run.times, f"node {tag} times")
            for axis, component in enumerate(("ux", "uy", "uz")[:dimension]):
                self.assert_vector(
                    history[component],
                    [row[index * dimension + axis] for row in rows],
                    f"node {tag} {component}",
                )

    def assert_reactions(self, run, nodes, dimension):
        rows = self.recorder("reaction", run, len(nodes) * dimension)
        reactions = run.reactions()
        self.assertCountEqual(reactions["nodes"], nodes)
        self.assert_vector(reactions["times"], run.times, "reaction times")
        for i, component in enumerate(("fx", "fy", "fz")[:dimension]):
            self.assert_vector(
                reactions[component],
                [sum(row[i::dimension]) for row in rows],
                component,
            )

    def test_static_frame_displacements_reactions_member_and_storeys(self):
        run = self.solve("static_frame.tcl", 4)
        disp = self.recorder("disp", run, 12)
        local = self.recorder("unloaded_member", run, 6)
        columns = self.recorder("columns", run, 24)
        self.assert_displacements(run, disp, range(1, 7), 2)
        self.assert_reactions(run, [1, 2], 2)
        for step, (displacement, end, forces) in enumerate(
            zip(disp, local, columns, strict=True)
        ):
            frame = run.frame_base + step
            with self.subTest(frame=frame):
                diagram = run.member_diagram(13, frame)
                self.assertEqual(diagram["components"], ["N", "Vy", "Mz"])
                self.assert_vector(diagram["values"][0], [-v for v in end[:3]], "I end")
                self.assert_vector(diagram["values"][-1], end[3:], "J end")

                profile = run.storey_profile(frame, None)
                self.assertEqual(profile["verticalAxis"], 1)
                base, first, roof = profile["rows"]
                self.assertEqual([base["z"], first["z"], roof["z"]], [0, 3, 5.5])
                for row, offset in ((base, 0), (first, 12)):
                    left, right = (
                        forces[offset : offset + 3],
                        forces[offset + 6 : offset + 9],
                    )
                    fx, fy = left[0] + right[0], left[1] + right[1]
                    moment = left[2] + right[2] + 4 * right[1] - row["z"] * fx
                    self.assert_vector(row["shear"], [fx, fy, 0], "storey shear")
                    self.assert_vector(
                        row["overturningMoment"], [0, 0, moment], "storey moment"
                    )
                for level, row, height in ((1, first, 3), (2, roof, 2.5)):
                    lower = 4 * (level - 1)
                    upper = lower + 4
                    individual = [
                        (displacement[upper + i] - displacement[lower + i]) / height
                        for i in (0, 2)
                    ]
                    self.assert_vector(
                        row["meanDrift"], [sum(individual) / 2, 0, 0], "mean drift"
                    )
                    self.assert_vector(
                        row["localDrift"],
                        [max(individual, key=abs), 0, 0],
                        "local drift",
                    )

    def test_distributed_load_member_diagram(self):
        run = self.solve("static_frame.tcl", 4)
        for step, end in enumerate(self.recorder("member", run, 6)):
            frame = run.frame_base + step
            with self.subTest(frame=frame):
                diagram = run.member_diagram(22, frame)
                self.assert_vector(diagram["values"][0], [-v for v in end[:3]], "I end")
                self.assert_vector(diagram["values"][-1], end[3:], "J end")
                midpoint = diagram["stations"].index(2.0)
                load_factor = run.times[step]
                # OpenSees end forces plus equilibrium over the first 2 m.
                self.assert_vector(
                    diagram["values"][midpoint],
                    [
                        -end[0] - load_factor,
                        -end[1] + 6 * load_factor,
                        -end[2] + 2 * end[1] - 6 * load_factor,
                    ],
                    "loaded beam midpoint",
                )

    def test_shell_mean_cut_matches_independent_support_reactions(self):
        run = self.solve("membrane.tcl", 4)
        reactions = self.recorder("reaction", run, 2)
        result = run.section_cut(
            {
                "plane": {"normal": [0, 0, 1], "point": [0, 0, 1], "continuum": "mean"},
                "reference": {"mode": "centroid"},
            }
        )
        self.assertEqual(result["meanStressElements"], [1])
        for row, supports in zip(result["rows"], reactions, strict=True):
            self.assert_vector(row["force"], [0, 0, sum(supports)], "wall compression")
            self.assert_vector(row["moment"], [0, 0, 0], "wall centroid moment")

    def test_oblique_brick_cut_matches_independent_support_reactions(self):
        run = self.solve("brick.tcl", 4)
        reactions = self.recorder("reaction", run, 4)
        # z = 0.25 + x/2 projects over the full base of the cube.
        result = run.section_cut(
            {
                "plane": {
                    "normal": [-1, 0, 2],
                    "point": [0, 0, 0.25],
                    "continuum": "mean",
                },
                "reference": {"mode": "centroid"},
            }
        )
        self.assertEqual(result["meanStressElements"], [1])
        self.assert_vector(result["about"], [0.5, 0.5, 0.5], "section centroid")
        for row, supports in zip(result["rows"], reactions, strict=True):
            self.assert_vector(row["force"], [0, 0, sum(supports)], "brick compression")
            self.assert_vector(row["moment"], [0, 0, 0], "brick centroid moment")

    def test_transient_truss_kinematics_and_reactions(self):
        run = self.solve("transient_truss.tcl", 24)
        disp = self.recorder("disp", run, 3)
        self.assert_displacements(run, disp, [2], 3)
        self.assert_reactions(run, [1, 2], 3)
        cut = run.section_cut({"plane": {"normal": [1, 0, 0], "point": [1, 0, 0]}})
        reactions = self.recorder("reaction", run, 6)
        for row, reaction in zip(cut["rows"], reactions, strict=True):
            self.assert_vector(row["force"], reaction[:3], "transient truss cut")
            self.assert_vector(row["moment"], [0, 0, 0], "transient truss moment")
        for quantity, recorder in (
            ("nodeVelocity", "vel"),
            ("nodeAcceleration", "accel"),
        ):
            rows = self.recorder(recorder, run, 3)
            field = run.field(quantity)
            for step, expected in enumerate(rows):
                self.assert_vector(
                    field.entity_at_step(2, step), expected, f"{quantity} step {step}"
                )
