import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("kind", "properties"),
    [
        ("gamma", ("-parameters", 12.0, 3.0)),
        ("chiSquare", ("-parameters", 5.0)),
        ("beta", ("-parameters", -2.0, 5.0, 1.3, 2.1)),
        ("beta", ("-parameters", -2.0, 5.0, 0.3, 0.8)),
        ("gumbel", ("-parameters", 1.0, 0.7)),
        ("type1LargestValue", ("-mean", 3.0, "-stdv", 1.2)),
        ("type1SmallestValue", ("-parameters", 0.5, 1.1)),
        ("pareto", ("-parameters", 4.0, 2.0)),
        ("type3SmallestValue", ("-parameters", 0.5, 3.0, 2.0)),
        ("weibull", ("-parameters", 2.0, 3.0)),
        ("weibull", ("-mean", 5.0, "-stdv", 1.5)),
        ("type2LargestValue", ("-parameters", 2.0, 5.0)),
        ("type2LargestValue", ("-mean", 6.0, "-stdv", 2.5)),
        ("normal", ("-mean", 2.0, "-stdv", 1.5)),
        ("uniform", ("-parameters", -2.0, 4.0)),
        ("exponential", ("-mean", 3.0)),
        ("shiftedExponential", ("-parameters", 0.4, -1.0)),
        ("lognormal", ("-mean", -2.0, "-stdv", 1.0)),
        ("lognormal", ("-parameters", -0.5, 0.6)),
        ("rayleigh", ("-parameters", 2.0)),
        ("shiftedRayleigh", ("-mean", 3.0, "-stdv", 2.0)),
        ("laplace", ("-parameters", 1.0, 0.7)),
    ],
)
def test_random_variable_statistics(kind, properties):
    import openseespy.opensees as reference
    import strut.opensees as native

    if kind == "normal":
        # The NormalRV PDF prefactor is process-wide and survives wipeReliability.
        # Start both engines with the same first PDF call irrespective of suite order.
        expected = _run_normal_probe(
            "openseespy.opensees", "_sample_statistics", kind, properties
        )
        actual = _run_normal_probe(
            "strut.opensees", "_sample_statistics", kind, properties
        )
    else:
        expected = _sample_statistics(reference, kind, properties)
        actual = _sample_statistics(native, kind, properties)
    assert actual == pytest.approx(expected, abs=2e-14, rel=2e-14)


def _sample_statistics(ops, kind, properties):
    ops.wipeReliability()
    try:
        ops.randomVariable(8, kind, *properties, "-startPoint", 1.25)
        ops.wipe()
        assert ops.getRVTags() == [8]
        data = [ops.getMean(8), ops.getStdv(8), ops.getRVValue(8)]
        for x in (-3.0, 0.0, 1.0, 4.0, 9.0):
            data.extend((ops.getPDF(8, x), ops.getCDF(8, x)))
        data.extend(ops.getInverseCDF(8, p) for p in (0.01, 0.5, 0.9))
        return data
    finally:
        ops.wipeReliability()


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_reliability_domain_lifetime(tmp_path, mode):
    script = tmp_path / "rv.tcl"
    script.write_text("""model basic -ndm 2
if {[info commands randomVariable] ne {}} {error "randomVariable registered before reliability"}
reliability
randomVariable 9 uniform -parameters 1 5
randomVariable 3 normal -mean 2 -stdv 4
probabilityTransformation AllIndependent
if {[transformUtoX {0.0 0.5}] ne "3.000000 4.000000 "} {error "wrong transformed values"}
if {[getRVTags] ne "3 9 "} {error "wrong tags"}
if {[getInverseCDF 9 .25] != 2 || [getCDF 3 2] != .5} {error "wrong probabilities"}
wipe
if {[getMean 3] != 2} {error "lost reliability domain on wipe"}
wipeReliability
if {[info commands randomVariable] ne {}} {error "random variables still registered"}
model basic -ndm 2
reliability
if {[getRVTags] ne {}} {error "expected an empty reliability domain"}
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "output"], check=True
    )


def test_independent_probability_transformation():
    import openseespy.opensees as reference
    import strut.opensees as native

    def sample(ops):
        ops.wipeReliability()
        ops.randomVariable(7, "normal", "-mean", 2, "-stdv", 3)
        ops.randomVariable(3, "uniform", "-parameters", -1, 1)
        ops.randomVariable(5, "lognormal", "-mean", -2, "-stdv", 1)
        ops.probabilityTransformation("AllIndependent")
        ops.wipe()
        result = [
            *ops.transformUtoX(0.5, -0.6, 0.0),
            *ops.transformUtoX(0.5, -0.6, 0.0, 5, 7, 3),
        ]
        ops.wipeReliability()
        return result

    assert sample(native) == pytest.approx(sample(reference), abs=2e-14)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_nataf_correlations_and_limit_state_tags(tmp_path, mode):
    script = tmp_path / "nataf.tcl"
    script.write_text("""reliability
randomVariable 22 normal -mean 4 -stdv 2
randomVariable 7 normal -mean 10 -stdv 3
randomVariable 40 normal -mean 1 -stdv 0.5
correlate 22 7 .6
correlate 22 40 -.2
correlate 7 40 .3
probabilityTransformation Nataf
if {[transformUtoX {1 2 0}] ne "6.000000 16.600000 1.425000 "} {error "wrong Nataf transform"}
performanceFunction 7 {3 + 1}
performanceFunction 4 {2 + 1}
gradPerformanceFunction 7 22 {-1}
gradPerformanceFunction 7 22 {-2}
if {[getLSFTags] ne "4 7 "} {error "wrong performance function tags"}
wipe
if {[getLSFTags] ne "4 7 "} {error "lost reliability state on wipe"}
wipeReliability
if {[info commands correlate] ne {}} {error "reliability commands still registered"}
reliability
if {[getLSFTags] ne {}} {error "expected empty limit-state domain"}
wipeReliability
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "output"], check=True
    )


def test_nataf_probability_transformation():
    import openseespy.opensees as reference
    import strut.opensees as native

    def sample(ops):
        ops.wipeReliability()
        try:
            ops.randomVariable(40, "normal", "-mean", 4, "-stdv", 3)
            ops.randomVariable(1, "lognormal", "-mean", 6, "-stdv", 2)
            ops.randomVariable(3, "lognormal", "-mean", -9, "-stdv", 1.5)
            ops.correlate(40, 1, 0.45)
            ops.correlate(40, 3, -0.12)
            ops.correlate(1, 3, -0.2)
            ops.probabilityTransformation("Nataf")
            ops.performanceFunction(9, "1 + 2")
            ops.performanceFunction(2, "3 + 4")
            ops.gradPerformanceFunction(9, 40, "-1")
            ops.wipe()
            assert ops.getLSFTags() == [2, 9]
            direct = ops.transformUtoX(-0.7, 0.3, 0.9)
            reordered = ops.transformUtoX(0.9, -0.7, 0.3, 3, 40, 1)
            assert reordered == pytest.approx([direct[2], direct[0], direct[1]])
            ops.correlate(40, 1, 0.1)
            assert ops.transformUtoX(-0.7, 0.3, 0.9) == pytest.approx(direct)
            ops.probabilityTransformation("Nataf")
            new = ops.transformUtoX(-0.7, 0.3, 0.9)
            assert abs(new[1] - direct[1]) > 0.1
            return [*direct, *new]
        finally:
            ops.wipeReliability()

    assert sample(native) == pytest.approx(sample(reference), abs=2.0e-14)


def test_random_variable_parameter_linkage():
    import openseespy.opensees as reference
    import strut.opensees as native

    def sample(ops):
        ops.wipe()
        ops.wipeReliability()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            for tag, x, y in [(1, 0, 0), (2, 1, 0), (3, 1, 1), (4, 0, 1)]:
                ops.node(tag, x, y)
            ops.fix(1, 1, 1)
            ops.fix(4, 1, 1)
            ops.nDMaterial("ElasticIsotropic", 1, 1000.0, 0.25)
            ops.element("quadWithSensitivity", 1, 1, 2, 3, 4, 1.0, "PlaneStress", 1)
            ops.randomVariable(
                50, "normal", "-mean", 1000.0, "-stdv", 200.0, "-startPoint", 900.0
            )
            assert (
                ops.parameter(10, "randomVariable", 50, "element", 1, "material", "E")
                == 10
            )
            assert ops.getRVParamTag(50) == 10
            values = [ops.getRVValue(50), ops.getParamValue(10)]
            assert ops.updateParameter(10, 2000.0) == 10
            assert ops.parameter(3, "randomVariable", 50) == 3
            assert ops.getRVParamTag(50) == 3
            values.extend((ops.getParamValue(3), ops.getRVValue(50)))
            assert ops.updateParameter(3, 2300.0) == 3
            values.extend(
                (ops.getParamValue(10), ops.getParamValue(3), ops.getRVValue(50))
            )

            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 10.0, 0.0)
            ops.load(3, 10.0, 0.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormDispIncr", 1.0e-10, 12)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1.0)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            values.extend(
                (
                    ops.nodeDisp(2, 1),
                    ops.sensNodeVel(2, 1, 10),
                    ops.sensNodeAccel(2, 1, 10),
                    ops.sensNodePressure(2, 10),
                    ops.sensLambda(1, 10),
                )
            )
            ops.remove("parameter", 10)
            assert ops.getRVParamTag(50) == 3
            ops.wipe()
            assert ops.getRVValue(50) == 2300.0
            with pytest.raises(ops.OpenSeesError):
                ops.getRVParamTag(50)
            return values
        finally:
            ops.wipe()
            ops.wipeReliability()

    assert sample(native) == pytest.approx(sample(reference), abs=2e-12)


def _run_normal_probe(module, callback, *arguments):
    script = """
import importlib, json, runpy, sys
from pathlib import Path

path = Path(sys.argv[1])
sys.path.insert(0, str(path.parents[2]))
ops = importlib.import_module(sys.argv[2])
probe = runpy.run_path(str(path))[sys.argv[3]]
print(json.dumps(probe(ops, *json.loads(sys.argv[4]))))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).resolve()),
            module,
            callback,
            json.dumps(arguments),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _normal_probe(ops):
    ops.wipeReliability()
    ops.randomVariable(1, "normal", "-mean", 0, "-stdv", 2)
    ops.randomVariable(2, "normal", "-mean", 0, "-stdv", 9)
    assert ops.getCDF(2, 0) == 0.5
    first = ops.getPDF(1, 0)
    ops.wipeReliability()
    ops.randomVariable(1, "normal", "-mean", 1, "-stdv", 4)
    return first, ops.getPDF(1, 1), ops.getPDF(1, 5)


def test_normal_pdf_scale_survives_reliability_reset():
    expected = _run_normal_probe("openseespy.opensees", "_normal_probe")
    assert expected == pytest.approx(
        [0.19947114020071635, 0.19947114020071635, 0.12098536225957168]
    )
    assert _run_normal_probe("strut.opensees", "_normal_probe") == pytest.approx(
        expected, rel=1e-14
    )


def test_tcl_normal_pdf_scale_survives_reliability_reset(tmp_path):
    from scripts.centrifuge_recon.verify import opensees_executable

    script = tmp_path / "normal-pdf.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 2
reliability
randomVariable 1 normal -mean 0 -stdv 2
randomVariable 2 normal -mean 0 -stdv 9
getCDF 2 0
set first [getPDF 1 0]
wipeReliability
reliability
randomVariable 1 normal -mean 1 -stdv 4
puts "PDF $first [getPDF 1 1] [getPDF 1 5] [getStdNormalPDF 0]"
""")

    def sample(command):
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        row = next(
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("PDF ")
        )
        return [float(value) for value in row]

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected = sample([pinned, script])
    assert expected[-1] == pytest.approx(expected[0])
    assert sample(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    ) == pytest.approx(expected, rel=1e-14)
