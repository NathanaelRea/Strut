import os
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import find_strut
from solver import requires_solver
from strut_gui.domain import (
    Analyze,
    CaptureMetadata,
    CaptureOption,
    CaptureRow,
    CaptureStopped,
    Frame,
    Log,
    Model,
)
from strut_gui.engine import DispatchEngine
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI, _coupon_cycles
from strut_gui.engine.strut_py import StrutPython, find_python


class ProbeBackendTest(unittest.TestCase):
    def test_python_discovery_uses_cpu(self):
        with (
            patch.dict(os.environ, {"STRUT_BACKEND": "gpu"}),
            patch("strut_gui.engine.strut_py.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            self.assertEqual(find_python(sys.executable), sys.executable)
            self.assertEqual(run.call_args.kwargs["env"]["STRUT_BACKEND"], "cpu")
            self.assertEqual(os.environ["STRUT_BACKEND"], "gpu")

    def test_material_preview_uses_cpu(self):
        with (
            patch.dict(os.environ, {"STRUT_BACKEND": "gpu"}),
            patch("strut_gui.engine.strut_cli.subprocess.run") as run,
        ):
            run.return_value.stdout = ""
            _coupon_cycles("test-strut", (("Steel01", 300, 200000, 0.01),))
            self.assertEqual(run.call_args.kwargs["env"]["STRUT_BACKEND"], "cpu")

    def test_only_ordinary_inspection_overrides_backend(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"STRUT_BACKEND": "gpu"}),
            patch(
                "strut_gui.engine.strut_cli.subprocess.Popen",
                side_effect=OSError("stop at launch"),
            ) as popen,
        ):
            workdir = Path(directory)
            probes = ((StrutCLI(), ".tcl"), (StrutPython(sys.executable), ".py"))
            for probe, suffix in probes:
                engine = ProbeEngine(probe)
                for inspect, count, backend in (
                    (True, 0, "cpu"),
                    (True, 2, "gpu"),
                    (False, 0, "gpu"),
                ):
                    with (
                        self.subTest(probe=probe.name, inspect=inspect, count=count),
                        self.assertRaisesRegex(OSError, "stop at launch"),
                    ):
                        engine._execute(
                            workdir / f"model{suffix}",
                            workdir,
                            lambda event: None,
                            Event(),
                            None,
                            inspect=inspect,
                            count=count,
                        )
                    self.assertEqual(
                        popen.call_args.kwargs["env"]["STRUT_BACKEND"], backend
                    )


@requires_solver
class ProbeTest(unittest.TestCase):
    def check_property_sources(self, engine, root, entry_name, helper_name):
        script = root / entry_name
        helper = root / helper_name
        properties = engine.model_properties(engine.inspect(script))
        materials = {(row["kind"], row["tag"]): row for row in properties["materials"]}
        for kind, tag, line in (
            ("uniaxial", "1", 4),
            ("uniaxial", "2", 4),
            ("nd", "1", 5),
            ("nd", "2", 5),
        ):
            self.assertEqual(
                materials[kind, tag]["source"], {"path": str(helper), "line": line}
            )
        self.assertNotIn("source", materials["uniaxial", "3"])
        self.assertEqual(
            properties["sections"][0]["source"], {"path": str(helper), "line": 6}
        )
        self.assertEqual(
            properties["transforms"][0]["source"], {"path": str(script), "line": 5}
        )

    def test_tcl_property_sources(self):
        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "model.tcl").write_text("""model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
source {mats é.tcl}
set tag 1
geomTransf Linear $tag
set command {uniaxialMaterial Elastic 3 100}
eval $command
""")
            (root / "mats é.tcl").write_text("""set kind Elastic
proc defineMaterials {kind} {
    foreach tag {1 2} {
        uniaxialMaterial $kind $tag 200
        nDMaterial ElasticIsotropic $tag 200 0.2
        section Elastic $tag 200 2 3
    }
}
defineMaterials $kind
""")
            self.check_property_sources(engine, root, "model.tcl", "mats é.tcl")

    def test_python_property_sources(self):
        interpreter = find_python(None)
        if interpreter is None:
            self.skipTest("Strut Python is unavailable")
        engine = ProbeEngine(StrutPython(interpreter))
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "model.py").write_text("""import openseespy.opensees as ops
ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0, 0)
import materials
ops.geomTransf("Linear", 1)
exec("ops.uniaxialMaterial('Elastic', 3, 100)")
""")
            (
                root / "materials.py"
            ).write_text("""from openseespy.opensees import nDMaterial, section, uniaxialMaterial
kind = "Elastic"
for tag in (1, 2):
    uniaxialMaterial(kind, tag, 200)
    nDMaterial("ElasticIsotropic", tag, 200, .2)
    section(kind, tag, 200, 2, 3)
""")
            self.check_property_sources(engine, root, "model.py", "materials.py")

    def test_python_material_preview_across_batches(self):
        interpreter = find_python(None)
        if interpreter is None:
            self.skipTest("Strut Python is unavailable")
        try:
            tcl = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        engine = DispatchEngine(tcl, {".py": ProbeEngine(StrutPython(interpreter))})
        with TemporaryDirectory() as directory:
            script = Path(directory) / "coupons.py"
            script.write_text("""import openseespy.opensees as ops
ops.model("basic", "-ndm", 1, "-ndf", 1)
ops.node(1, 0)
for tag in range(1, 66):
    ops.uniaxialMaterial("Steel01", tag, 300 + tag, 200000, 0.01)
ops.uniaxialMaterial("Concrete01", 66, -30., -.002, -10., -.005)
""")
            materials = engine.model_properties(engine.inspect(script))["materials"]
        self.assertEqual(len(materials), 66)
        for row in materials:
            tag = int(row["tag"])
            first = row["cyclicTest"][24]
            self.assertAlmostEqual(
                first[0], (300 + tag) / 200000 if tag <= 65 else -0.001
            )
            self.assertNotIn("_testArgs", row)

    def test_hysteretic_tcl_coupon(self):
        self.check_hysteretic_coupon(".tcl")

    def test_hysteretic_python_coupon(self):
        self.check_hysteretic_coupon(".py")

    def check_hysteretic_coupon(self, suffix):
        try:
            tcl = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        definitions = [
            (10, 0.01, 12, 0.03, -8, -0.01, -9, -0.025, 0.4, 0.6, 0.02, 0.01),
            (
                10,
                0.01,
                12,
                0.03,
                11,
                0.04,
                -8,
                -0.01,
                -9,
                -0.025,
                -7,
                -0.05,
                0.4,
                0.6,
                0.02,
                0.01,
            ),
        ]
        definitions = [
            params for base in definitions for params in (base, (*base, 0.1))
        ]
        if suffix == ".py":
            interpreter = find_python(None)
            if interpreter is None:
                self.skipTest("Strut Python is unavailable")
            python = ProbeEngine(StrutPython(interpreter))
            engine = DispatchEngine(tcl, {".py": python})
            source = [
                "import openseespy.opensees as ops",
                "ops.model('basic', '-ndm', 1, '-ndf', 1)",
                "ops.node(1, 0)",
                *(
                    f"ops.uniaxialMaterial('Hysteretic', {tag}, *{args!r})"
                    for tag, args in enumerate(definitions, 1)
                ),
            ]
        else:
            engine = tcl
            source = [
                "model BasicBuilder -ndm 1 -ndf 1",
                "node 1 0",
                *(
                    f"uniaxialMaterial Hysteretic {tag} {' '.join(map(str, args))}"
                    for tag, args in enumerate(definitions, 1)
                ),
            ]

        with TemporaryDirectory() as directory:
            script = Path(directory) / f"hysteretic{suffix}"
            script.write_text("\n".join(source) + "\n")
            model = engine.inspect(script)
            materials = engine.model_properties(model)["materials"]
        self.assertEqual(len(materials), 4)
        for index, material in enumerate(materials):
            with self.subTest(material=index):
                self.assertEqual(material["type"], "HystereticMaterial")
                self.assertNotIn("_testArgs", material)
                self.assertEqual(material["pinchX"], 0.4)
                self.assertEqual(material["pinchY"], 0.6)
                self.assertEqual(material["damage1"], 0.02)
                self.assertEqual(material["damage2"], 0.01)
                self.assertEqual(material["beta"], 0.1 if index % 2 else 0)
                positive = [(0.01, 10), (0.03, 12)]
                negative = [(-0.01, -8), (-0.025, -9)]
                if index >= 2:
                    positive.append((0.04, 11))
                    negative.append((-0.05, -7))
                self.assertEqual(material["backbonePositive"], positive)
                self.assertEqual(material["backboneNegative"], negative)
                curve = material["cyclicTest"]
                self.assertEqual(len(curve), 24 * (2 * len(positive) + 1) + 1)
                self.assertEqual(curve[0], (0, 0))
                for step, (strain, stress) in enumerate(
                    (
                        point
                        for pair in zip(positive, negative, strict=True)
                        for point in pair
                    ),
                    1,
                ):
                    self.assertAlmostEqual(curve[24 * step][0], strain)
                    self.assertAlmostEqual(curve[24 * step][1], stress)
                self.assertAlmostEqual(curve[-1][0], 0)
                self.assertNotEqual(curve[-1][1], 0)

    def test_moment_frames_with_legacy_entry_and_sourced_files(self):
        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        examples = (
            Path(__file__).resolve().parents[2]
            / "tests/fixtures/opensees/OpenSeesExamplesPractical"
        )
        for name in (
            "dynamic_analysis_of_2_story_moment_frame/MRF_2Story_Concentrated_10Oct2013.tcl",
            "pushover_analysis_of_2_story_moment_frame/pushover_concentrated.tcl",
        ):
            with self.subTest(script=name), TemporaryDirectory() as directory:
                script = examples / name
                shutil.copytree(script.parent, directory, dirs_exist_ok=True)
                model = engine.inspect(Path(directory) / script.name)
                self.assertEqual(len(model.geometry.nodeIds), 24)

    def test_caught_exec_cannot_mask_external_dependency(self):
        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as directory:
            script = Path(directory) / "external.tcl"
            script.write_text('if {[catch {exec matlab -r example}]} { puts "$msg" }')
            with self.assertRaisesRegex(ValueError, "msg.*exec.*matlab"):
                engine.inspect(script)

    def test_wall_recorders_survive_inspection_and_run(self):
        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            self.skipTest(str(exc))
        script = (
            Path(__file__).resolve().parents[2]
            / "tests/fixtures/strut_parity/elem_esfi_mvlem_3d_eave.tcl"
        )
        model = engine.inspect(script)
        self.assertEqual(model.geometry.elements[0].nodes, [1, 2, 4, 3])
        events = []
        with TemporaryDirectory() as directory:
            output = Path(directory)
            code = engine.run(
                script,
                output,
                events.append,
                Event(),
                1,
                {"nodeDisplacement": CaptureOption()},
            )
            self.assertEqual(code, 0, [e.text for e in events if isinstance(e, Log)])
            self.assertEqual(sum(isinstance(e, Frame) for e in events), 91)
            for name in ("curvature", "shear", "strain", "stress", "steelx", "steely"):
                with self.subTest(recorder=name):
                    rows = (output / f"{name}.out").read_text().splitlines()
                    self.assertEqual(len(rows), 91)
                    self.assertTrue(any(float(v) for row in rows for v in row.split()))

    def test_layered_shell_section_metadata(self):
        try:
            strut = find_strut()
        except SystemExit as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as directory:
            script = Path(directory) / "shell.tcl"
            script.write_text("""wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
node 3 2 0 1
node 4 0 0 1
nDMaterial ConcreteS 1 36e9 0.20 38.5e6 2.85e6 3.6e9
nDMaterial PlateFromPlaneStress 2 1 15e9
uniaxialMaterial Steel02 3 400e6 200e9 0.01 18.5 0.925 0.15
nDMaterial PlateRebar 4 3 0
section LayeredShell 7 3 2 0.01 4 0.003 2 0.02
element ShellMITC4 10 1 2 3 4 7
""")
            engine = ProbeEngine(StrutCLI(strut))
            model = engine.inspect(script)
            steel = next(
                m
                for m in engine.model_properties(model)["materials"]
                if m["type"] == "Steel02"
            )
            self.assertNotIn("_testArgs", steel)
            rows = steel["cyclicTest"]
            self.assertEqual(len(rows), 169)
            self.assertAlmostEqual(rows[24][0], 0.002)
            self.assertLess(rows[36][1], 0)
            self.assertEqual(rows[36][0], 0)
            self.assertNotIn("cyclicTest", model.properties["materials"][0])
            self.assertEqual(model.elements[10]["props"]["section"], "7")
            self.assertAlmostEqual(model.geometry.elements[0].thickness, 0.033)
            self.assertEqual(
                model.sections["7"]["layers"],
                [
                    {"material": "2", "thickness": 0.01},
                    {"material": "4", "thickness": 0.003},
                    {"material": "2", "thickness": 0.02},
                ],
            )

    def test_profile_and_orientation_are_preserved_through_aggregator(self):
        try:
            strut = find_strut()
        except SystemExit as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as directory:
            script = Path(directory) / "beam.tcl"
            script.write_text("""wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 5 0 0
uniaxialMaterial Elastic 1 200e9
uniaxialMaterial Elastic 2 30e9
section Fiber 3 -GJ 10000 {
    patch rect 1 2 2 -0.25 -0.1 -0.2 0.1
    patch rect 1 4 2 -0.2 -0.01 0.2 0.01
    patch rect 1 2 2 0.2 -0.1 0.25 0.1
}
section Aggregator 4 2 Vy -section 3
geomTransf PDelta 5 0 0 1
element dispBeamColumn 6 1 2 3 4 5
""")
            model = ProbeEngine(StrutCLI(strut)).inspect(script)
            geometry = model.geometry.to_json()
            beam = geometry["elements"][0]
            self.assertEqual(beam["vecxz"], [0, 0, 1])
            self.assertEqual(beam["section"], "4")
            self.assertEqual(beam["profile"], "3")
            profile = geometry["profiles"][beam["profile"]]
            self.assertEqual(profile["materials"], ["1", "1", "1"])
            self.assertEqual(
                profile["loops"][1],
                [[-0.2, -0.01], [0.2, -0.01], [0.2, 0.01], [-0.2, 0.01]],
            )

    def test_remove_recorders_keeps_gui_frames_and_capture(self):
        try:
            strut = find_strut()
        except SystemExit as exc:
            self.skipTest(str(exc))
        events = []
        with TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "two_stages.tcl"
            script.write_text(
                """wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
uniaxialMaterial Elastic 1 128
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 8}
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
recorder Node -file user.out -time -node 2 -dof 1 disp
analyze 2
remove recorders
remove recorders
analyze 2
"""
            )
            output = root / "run"
            output.mkdir()
            cancel = Event()
            timer = Timer(10, cancel.set)
            timer.start()
            try:
                code = ProbeEngine(StrutCLI(strut)).run(
                    script,
                    output,
                    events.append,
                    cancel,
                    1,
                    {
                        "nodeDisplacement": CaptureOption(),
                        "supportReaction": CaptureOption(),
                    },
                )
            finally:
                timer.cancel()

            self.assertEqual(code, 0, [e.text for e in events if isinstance(e, Log)])
            user_rows = (output / "user.out").read_text().splitlines()
            self.assertEqual([float(row.split()[0]) for row in user_rows], [1, 2])

        self.assertEqual(sum(isinstance(e, Model) for e in events), 1)
        stages = [(e.call, e.rc, e.frames) for e in events if isinstance(e, Analyze)]
        self.assertEqual(stages, [(1, 0, 2), (2, 0, 4)])
        frames = [e for e in events if isinstance(e, Frame)]
        self.assertEqual([e.time for e in frames], [1, 2, 3, 4])
        self.assertEqual(
            [e.reaction for e in frames], [(-8 * t, 0, 0) for t in range(1, 5)]
        )
        for field in ("nodeDisplacement", "supportReaction"):
            rows = [
                (e.step, e.time)
                for e in events
                if isinstance(e, CaptureRow) and e.field == field
            ]
            self.assertEqual(rows, [(0, 1), (1, 2), (2, 3), (3, 4)])
        self.assertFalse([e for e in events if isinstance(e, CaptureStopped)])
        active = [
            recorder["active"]
            for e in events
            if isinstance(e, CaptureMetadata)
            for recorder in e.definitions.get("fileRecorders", [])
            if recorder["name"] == "user.out"
        ]
        self.assertEqual(active, [True, False])
