"""Section-cut results checked against cantilever free-body solutions."""

import subprocess
import sys
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import CaptureOption, CaptureRow, FieldLayout
from strut_gui.workspace import ResultField, Run


class SectionPlaneTest(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.run = Run("cut", None, None)
        self.run.details = SimpleNamespace(
            geometry=SimpleNamespace(ndm=2),
            metadata={},
            nodes={1: {"coords": (0, 0, 0)}, 2: {"coords": (10, 0, 0)}},
            elements={1: {"type": "ElasticBeam2d", "nodes": [1, 2]}},
        )
        self.run.frame_base = 3
        self.run.times = [1, 2]
        self.run.member_load_stages = [
            {
                "start": 3,
                "loads": [],
                "initialTime": 0,
                "initialFactors": {"1": 0},
                "memberLoadTime": 2,
                "memberLoadFactors": {"1": 2},
            }
        ]

    def capture(self, name, components, rows, **entity):
        field = ResultField(
            self.directory,
            3,
            0,
            FieldLayout(
                name,
                name,
                len(components),
                [
                    {
                        "id": 1,
                        "offset": 0,
                        "components": components,
                        "width": len(components),
                        **entity,
                    }
                ],
                CaptureOption(),
            ),
        )
        for i, row in enumerate(rows):
            field.append(CaptureRow(name, i, i + 1, pack(f"<{len(row)}f", *row)))
        self.run.fields[name] = field

    def forces(self, *rows, components=("Fx", "Fy", "Mz")):
        self.capture(
            "elementForce",
            [f"{i}:{name}" for i in range(2) for name in components],
            rows,
            nodes=[1, 2],
        )

    def loads(self, *args):
        self.run.member_load_stages[0]["loads"] = [
            {"pattern": "1", "series": "Linear", "args": ["-ele", "1", "-type", *load]}
            for load in args
        ]

    def cut(self, normal=(2, 7, 0), point=(4, 0, 0), **request):
        return self.run.section_cut(
            {"plane": {"normal": normal, "point": point}, **request}
        )

    def test_loaded_cantilever_matches_analytic_positive_free_body(self):
        # Cantilever reactions for tip load 3, uniform load 2, and point
        # load 5 at x=8. The uniform load also applies axial load 1.
        self.forces((-10, -28, -170, 0, 3, 0), (-20, -56, -340, 0, 6, 0))
        self.loads(("-beamUniform", "2", "1"), ("-beamPoint", "5", ".8"))
        result = self.cut(reference={"mode": "centroid"})
        self.assertEqual(result["terms"], 1)
        self.assertEqual(result["about"], [4, 0, 0])
        self.assertEqual(
            result["rows"],
            [
                {"frame": 3, "time": 1, "force": [-6, -20, 0], "moment": [0, 0, -74]},
                {"frame": 4, "time": 2, "force": [-12, -40, 0], "moment": [0, 0, -148]},
            ],
        )
        reverse = self.cut(normal=(-2, -7, 0), about=(2, 0, 0), count=1)["rows"][0]
        self.assertEqual(reverse["force"], [6, 20, 0])
        self.assertEqual(reverse["moment"], [0, 0, 114])

    def test_static_nodal_balance_uses_load_factor_and_ignores_moments(self):
        self.run.status = "completed"
        self.run.details.transient = False
        self.run.details.nodes[2]["loads"] = [{"pattern": 1, "values": [5, -15, 100]}]
        self.run.reaction_data.extend([2, -10, 30, 0])
        self.assertEqual(self.run.last_nodal_balance()["relative"], 0)
        self.run.reaction_data[-2] = 26
        self.assertAlmostEqual(self.run.last_nodal_balance()["relative"], 0.1)
        self.run.details.transient = True
        self.assertIsNone(self.run.last_nodal_balance())

    def test_plane_scope_ignores_unrecorded_neighbors(self):
        self.forces((-3, 0, 0, 3, 0, 0))
        self.run.details.elements[2] = {"type": "Truss", "nodes": [1, 2]}
        plane = {"normal": [1, 0, 0], "point": [4, 0, 0], "elements": [1]}
        result = self.run.section_cut({"plane": plane})
        self.assertEqual(result["rows"][0]["force"], [-3, 0, 0])
        with self.assertRaisesRegex(ValueError, "known element tags"):
            self.run.section_cut({"plane": {**plane, "elements": [9]}})

    def test_interior_cut_matches_split_opensees_element_recorder(self):
        root = Path(__file__).resolve().parents[3]
        binary = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1" && strut_resolve_opensees_binary OpenSees "${OPENSEES_BIN:-}"',
                "bash",
                root / "scripts/opensees_env.sh",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        if binary.returncode or not Path(binary.stdout.strip()).is_file():
            self.skipTest("Pinned OpenSees Tcl binary unavailable")

        # Independent meshes of the same cantilever. The split mesh gives a
        # direct OpenSees end-force recorder at the requested interior plane.
        script = self.directory / "reference.tcl"
        script.write_text(
            """
model BasicBuilder -ndm 2 -ndf 3
foreach {tag x} {1 0 2 10 3 0 4 4 5 10} { node $tag $x 0 }
fix 1 1 1 1
fix 3 1 1 1
geomTransf Linear 1
foreach {tag i j} {1 1 2 2 3 4 3 4 5} {
    element elasticBeamColumn $tag $i $j 1 10000 1 1
}
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0 3 0
    load 5 0 3 0
    eleLoad -ele 1 2 3 -type -beamUniform 2 1
    eleLoad -ele 1 -type -beamPoint 5 0.8
    eleLoad -ele 3 -type -beamPoint 5 [expr {4.0 / 6}]
}
recorder Element -file unsplit.out -precision 16 -ele 1 forces
recorder Element -file split.out -precision 16 -ele 3 forces
constraints Plain
numberer Plain
system BandGeneral
integrator LoadControl 1
algorithm Linear
analysis Static
if {[analyze 2] != 0} { error "Cantilever analysis failed" }
remove recorders
exit
"""
        )
        subprocess.run(
            [binary.stdout.strip(), script],
            cwd=self.directory,
            capture_output=True,
            check=True,
            timeout=10,
        )

        def rows(name):
            return [
                [float(value) for value in row.split()]
                for row in (self.directory / name).read_text().splitlines()
            ]

        self.forces(*rows("unsplit.out"))
        self.loads(("-beamUniform", "2", "1"), ("-beamPoint", "5", ".8"))
        results = self.cut(about=(4, 0, 0))["rows"]
        recorder = rows("split.out")
        self.assertEqual(len(results), 2)
        for result, end in zip(results, recorder, strict=True):
            self.assertAlmostEqual(result["force"][0], end[0])
            self.assertAlmostEqual(result["force"][1], end[1])
            self.assertAlmostEqual(result["moment"][2], end[2])

    def test_nodal_cut_matches_existing_axis_request(self):
        self.forces((0, -3, -30, 0, 3, 0))
        arbitrary = self.cut(point=(0, 0, 0))
        axis = self.run.section_cut({"axis": 0, "coordinate": 0})
        self.assertEqual(arbitrary, axis)
        self.assertEqual(axis["rows"][0]["moment"], [0, 0, -30])

    def test_rotated_3d_uniform_load_matches_analytic_result(self):
        # Local y points along global z and local z along negative global y.
        # Uniform local y load of 2 remains over the last 6 units.
        self.run.details.geometry.ndm = 3
        self.run.details.elements[1]["type"] = "ElasticBeam3d"
        self.forces(
            (0, 0, -20, 0, 100, 0, 0, 0, 0, 0, 0, 0),
            components=("Fx", "Fy", "Fz", "Mx", "My", "Mz"),
        )
        self.loads(("-beamUniform", "2", "0"))
        for i, axis in enumerate(((1, 0, 0), (0, 0, 1), (0, -1, 0)), 1):
            self.capture(f"memberAxes.{i}", ["x", "y", "z"], [axis])
        result = self.cut(about=(4, 0, 0))
        self.assertEqual(result["dependencies"], ["elementForce", "memberAxes"])
        self.assertEqual(result["rows"][0]["force"], [0, 0, -12])
        self.assertEqual(result["rows"][0]["moment"], [0, 36, 0])

    def test_unsupported_and_unbalanced_interior_results_are_rejected(self):
        self.forces((0, -3, -29, 0, 3, 0))
        with self.assertRaisesRegex(ValueError, "end forces do not balance"):
            self.cut()
        self.loads(("-beamUniform", "2", "1", ".25", ".75"))
        with self.assertRaisesRegex(ValueError, "unsupported member load"):
            self.cut()
        self.run.details.elements[1]["type"] = "twoNodeLink"
        with self.assertRaisesRegex(ValueError, "unsupported element"):
            self.cut()
        with self.assertRaisesRegex(ValueError, "normal must be nonzero"):
            self.cut(normal=(0, 0, 0))
