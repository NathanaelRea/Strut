import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver


def test_python_material_tester():
    import openseespy.opensees as opensees
    import strut.opensees as strut

    def history(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.uniaxialMaterial("Elastic", 7001, 900, 3, -47)
        ops.uniaxialMaterial("Steel01", 42, 12, 1200, 0.025)
        ops.uniaxialMaterial("Parallel", 81, 7001, 42)
        rows = []
        for tag in [42, 7001, 81, 42]:
            ops.testUniaxialMaterial(tag)
            for trial in [None, (0.023, 0), (0.007, 0.2), (-0.013, -0.27)]:
                if trial is not None:
                    ops.setStrain(*trial)
                rows.append(
                    [
                        ops.getStrain(),
                        ops.getStress(),
                        ops.getTangent(),
                        ops.getDampTangent(),
                    ]
                )
        ops.wipe()
        return rows

    for reference, actual in zip(history(opensees), history(strut), strict=True):
        assert actual == pytest.approx(reference)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_uniaxial_tester_commit_interval(tmp_path, mode):
    script = tmp_path / "material.tcl"
    script.write_text("""model TestUniaxial 2
uniaxialMaterial Steel01 61 10 1000 .03
uniaxialTest 61
foreach e {.001 .02 -.004} {strainUniaxialTest $e; puts "[stressUniaxialTest] [tangUniaxialTest]"}
uniaxialMaterial Steel01Thermal 54 13 1100 .02
uniaxialTest 54
strainUniaxialTest .02
puts [stressUniaxialTest]
strainUniaxialTest .031 370
puts [stressUniaxialTest]
uniaxialTest 61
puts [stressUniaxialTest]
wipe
if {[llength [info commands uniaxialTest]]} {error "tester command survived wipe"}
""")
    result = subprocess.run(
        [
            find_solver(Path(__file__).resolve().parents[2]),
            mode,
            script,
            "--output",
            tmp_path / "out",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "1.0000000000e+00 1.0000000000e+03",
        "1.0300000000e+01 3.0000000000e+01",
        "-9.8200000000e+00 3.0000000000e+01",
        "0.0000000000e+00",
        "1.3422000000e+01",
        "0.0000000000e+00",
    ]


def test_backbone_one_sided_tangents_at_breakpoints():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def history(ops):
        from math import inf, nextafter

        ops.wipe()
        ops.model("basic", "-ndm", 2)
        rows = []
        for name, tag, values, point in [
            ("Bilinear", 1, [0.006, 7, 0.018, 8], 0.006),
            ("Trilinear", 2, [0.006, 7, 0.018, 8, 0.029, 5], 0.018),
            ("Mander", 3, [-9, -0.016, -1200], 0.0),
        ]:
            ops.hystereticBackbone(name, tag, *values)
            ops.uniaxialMaterial("Backbone", tag, tag)
            ops.testUniaxialMaterial(tag)
            for strain in [nextafter(point, -inf), point, nextafter(point, inf)]:
                ops.setStrain(strain)
                rows.append((ops.getStress(), ops.getTangent()))
        ops.wipe()
        return rows

    for expected, observed in zip(history(reference), history(actual), strict=True):
        assert observed == pytest.approx(expected)
