import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import requires_solver

from serve import find_strut
from strut_gui.engine.probe import PLANAR_ARGS
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI, read_model


def node(tag, x, y):
    return {"name": tag, "ndf": 2, "crd": [x, y]}


def load(elements, metadata):
    with TemporaryDirectory() as directory:
        workdir = Path(directory)
        model = {
            "StructuralAnalysisModel": {
                "properties": {},
                "geometry": {
                    "nodes": [
                        node(1, 0, 0),
                        node(2, 1, 0),
                        node(3, 1, 1),
                        node(4, 0, 1),
                    ],
                    "elements": elements,
                },
            }
        }
        (workdir / "__gui_model_1.json").write_text(json.dumps(model))
        (workdir / "__gui_metadata_1.txt").write_text(metadata)
        data = {
            "domain": 1,
            "ndm": 2,
            "tags": [1, 2, 3, 4],
            "fixed": [],
            "transient": 0,
        }
        result = read_model(workdir, data)
    return {element.id: element for element in result.geometry.elements}


class PlanarThicknessTest(unittest.TestCase):
    def test_traced_thickness_and_material_fill_strut_json(self):
        elements = load(
            [
                {"name": 1, "type": "FourNodeQuad", "nodes": [1, 2, 3, 4]},
                {"name": 2, "type": "SSPquad", "nodes": [1, 2, 3, 4]},
            ],
            "planar\t1\t0.25\t7\nplanar\t2\t0.5\t8\n",
        )
        self.assertEqual((elements[1].thickness, elements[1].material), (0.25, "7"))
        self.assertEqual((elements[2].thickness, elements[2].material), (0.5, "8"))

    def test_opensees_json_values_win_over_trace(self):
        elements = load(
            [
                {
                    "name": 1,
                    "type": "FourNodeQuad",
                    "nodes": [1, 2, 3, 4],
                    "thickness": 2.0,
                    "material": "3",
                }
            ],
            "planar\t1\t0.25\t7\n",
        )
        self.assertEqual((elements[1].thickness, elements[1].material), (2.0, "3"))

    def test_no_thickness_is_guessed(self):
        elements = load(
            [
                {"name": 1, "type": "FourNodeQuad", "nodes": [1, 2, 3, 4]},
                {
                    "name": 2,
                    "type": "Truss",
                    "nodes": [1, 2],
                    "thickness": 1.0,
                },
                {"name": 3, "type": "SSPquad", "nodes": [1, 2, 3, 4]},
                {"name": 4, "type": "FourNodeQuad", "nodes": [1, 2, 3, 4]},
            ],
            "planar\t3\t0\t1\nplanar\t4\tnan\t1\n",
        )
        for tag in elements:
            with self.subTest(tag=tag):
                self.assertIsNone(elements[tag].thickness)

    def test_python_argument_positions(self):
        commands = {
            "quad": ("quad", 1, 1, 2, 3, 4, 0.25, "PlaneStrain", 7),
            "SSPquad": ("SSPquad", 1, 1, 2, 3, 4, 7, "PlaneStrain", 0.25),
            "SSPquadUP": ("SSPquadUP", 1, 1, 2, 3, 4, 7, 0.25, 2e6, 1.0),
            "tri31": ("tri31", 1, 1, 2, 3, 0.25, "PlaneStress", 7),
            "bbarQuad": ("bbarQuad", 1, 1, 2, 3, 4, 0.25, 7),
            "quadUP": ("quadUP", 1, 1, 2, 3, 4, 0.25, 7, 2e6, 1.0, 1e-4, 1e-4),
        }
        for kind, args in commands.items():
            with self.subTest(kind=kind):
                at, material = PLANAR_ARGS[kind]
                self.assertEqual((args[at], args[material]), (0.25, 7))


@requires_solver
class PlanarProbeTest(unittest.TestCase):
    def test_wall_macro_fibres_are_drawn_at_their_declared_size(self):
        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        fixtures = Path(__file__).resolve().parents[2] / "tests/fixtures/strut_parity"
        g = engine.inspect(fixtures / "elem_mvlem_cyclic.tcl").geometry
        self.assertEqual(g.elements[0].profile, g.elements[1].profile)
        profile = g.profiles[g.elements[0].profile]
        self.assertEqual(profile["materials"], ["2", "1", "1", "1", "1", "2"])
        self.assertEqual(profile["loops"][0], [[18, -3], [24, -3], [24, 3], [18, 3]])
        wall = engine.inspect(fixtures / "elem_esfi_mvlem_3d_eave.tcl").geometry
        self.assertEqual(wall.elements[0].thickness, 6)
        varied = engine.inspect(fixtures / "elem_e_sfi_cyclic.tcl").geometry
        profile = varied.profiles[varied.elements[0].profile]
        self.assertEqual(profile["materials"], ["4", "5"])
        self.assertEqual(profile["loops"][1][0], [-12, -3.25])

    def test_strut_quads_expose_thickness_and_material(self):
        try:
            strut = find_strut()
        except SystemExit as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as directory:
            script = Path(directory) / "quads.tcl"
            script.write_text("""wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
node 5 2 0
node 6 2 1
nDMaterial ElasticIsotropic 7 30e9 0.2
nDMaterial ElasticIsotropic 8 20e9 0.25
element quad 1 1 2 3 4 0.25 PlaneStrain 7
element SSPquad 2 2 5 6 3 8 PlaneStress 0.5
""")
            model = ProbeEngine(StrutCLI(strut)).inspect(script)
        elements = {e.id: e for e in model.geometry.elements}
        self.assertEqual((elements[1].thickness, elements[1].material), (0.25, "7"))
        self.assertEqual((elements[2].thickness, elements[2].material), (0.5, "8"))


if __name__ == "__main__":
    unittest.main()
