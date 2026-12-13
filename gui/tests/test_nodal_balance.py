"""Final-frame transient force balance using synthetic recorder data."""

import sys
import unittest
from array import array
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import CaptureOption, CaptureRow, FieldLayout
from strut_gui.workspace import ResultField, Run


class NodalBalanceTest(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(TemporaryDirectory()))
        run = self.run_model = Run("run", path / "model.tcl", path)
        run.status = "completed"
        run.times = [0.5, 1.0]
        run.frame_base = 10
        run.geometry = SimpleNamespace(
            ndm=2, fixed=[SimpleNamespace(node=1, dofs=[1, 2])]
        )
        run.details = SimpleNamespace(
            geometry=run.geometry,
            transient=True,
            metadata={"patterns": [{"type": "Plain"}]},
            nodes={
                1: {"mass": [9.0, 0.0], "fixed": [1, 2]},
                2: {
                    "mass": [2.0, 3.0],
                    "loads": [{"pattern": 1, "values": [4.0, 2.0]}],
                },
            },
        )
        run.reaction_data = array("d", [0.5, -15, -9, 0, 1.0, -4, -1, 0])
        run.member_load_stages = [
            {
                "start": 10,
                "loads": [],
                "memberLoadFactors": {"1": 2},
                "memberLoadTime": 1.0,
            }
        ]
        self.acceleration = ResultField(
            path,
            10,
            0,
            FieldLayout(
                "nodeAcceleration",
                "nodeAcceleration",
                2,
                [{"id": 2, "offset": 0, "width": 2}],
                CaptureOption(),
            ),
        )
        run.fields["nodeAcceleration"] = self.acceleration
        self.acceleration.append(
            CaptureRow("nodeAcceleration", 0, 0.5, pack("<2f", 20, 30))
        )

    def test_uses_matching_step_factors_reactions_and_free_dof_inertia(self):
        self.acceleration.append(
            CaptureRow("nodeAcceleration", 1, 1.0, pack("<2f", 2, 1))
        )
        result = self.run_model.reactions()["nodalBalance"]
        self.assertEqual(result["frame"], 11)
        self.assertEqual(result["time"], 1.0)
        self.assertEqual(result["applied"], [8, 4, 0])
        self.assertEqual(result["reaction"], [-4, -1, 0])
        self.assertEqual(result["inertia"], [4, 3, 0])
        self.assertEqual(result["residual"], [0, 0, 0])
        self.assertEqual(result["status"], "partial")
        self.assertIn("Equilibrium is unverified", result["reason"])

    def test_never_substitutes_another_acceleration_row(self):
        self.assertEqual(self.run_model.last_nodal_balance()["status"], "unavailable")
        self.acceleration.append(
            CaptureRow("nodeAcceleration", 1, 1.1, pack("<2f", 2, 1))
        )
        self.assertEqual(self.run_model.last_nodal_balance()["status"], "unavailable")

    def test_refuses_unsupported_pattern_and_missing_factors(self):
        self.run_model.details.metadata["patterns"] = [{"type": "UniformExcitation"}]
        self.assertIn("non-Plain", self.run_model.last_nodal_balance()["reason"])
        self.run_model.details.metadata["patterns"] = [{"type": "Plain"}]
        self.run_model.member_load_stages[0]["memberLoadFactors"] = {}
        self.assertIn("factor", self.run_model.last_nodal_balance()["reason"])

    def test_refuses_aggregate_reactions_at_partially_restrained_nodes(self):
        self.run_model.geometry.fixed[0].dofs = [1]
        self.assertIn("free directions", self.run_model.last_nodal_balance()["reason"])
