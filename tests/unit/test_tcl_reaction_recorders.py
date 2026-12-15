import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "flags", [[], ["--interactive-tcl"]], ids=["default", "interactive"]
)
@pytest.mark.parametrize("family", ["Node", "EnvelopeNode"])
def test_reaction_recorder_updates_nodal_reactions(tmp_path, flags, family):
    script = tmp_path / "model.tcl"
    script.write_text(
        """\
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 100
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 10 1000 1000 1
pattern Plain 1 Linear {load 2 1 0 0}
system BandGeneral
numberer Plain
constraints Plain
algorithm Linear
integrator LoadControl 1
analysis Static
analyze 1
puts "REACTION [nodeReaction 1]"
"""
        + f"recorder {family} -file base.out -node 1 -dof 1 -dT 2 reaction\n"
        + """\
puts "REACTION [nodeReaction 1]"
analyze 1
puts "REACTION [nodeReaction 1]"
analyze 1
puts "REACTION [nodeReaction 1]"
remove recorders
recorder Node -file disp.out -node 2 -dof 1 disp
analyze 1
puts "REACTION [nodeReaction 1]"
reactions
puts "REACTION [nodeReaction 1]"
"""
    )
    result = subprocess.run(
        [find_solver(ROOT), *flags, script, "--output", "."],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    actual = [
        [float(value) for value in line.split()[1:]]
        for line in (result.stdout + result.stderr).splitlines()
        if line.startswith("REACTION ")
    ]
    expected = [
        [0, 0, 0],
        [0, 0, 0],
        [-2, 0, 200],
        [-2, 0, 200],
        [-2, 0, 200],
        [-4, 0, 400],
    ]
    assert len(actual) == len(expected)
    for row, reference in zip(actual, expected, strict=True):
        assert row == pytest.approx(reference)


@pytest.mark.parametrize(
    "family,response",
    [
        ("Node", "reaction"),
        ("Node", "reactionIncInertia"),
        ("Node", "reactionIncludingInertia"),
        ("EnvelopeNode", "reactionInclInertia"),
        ("Node", "rayleighForces"),
        ("EnvelopeNode", "rayleighDampingForces"),
        ("Node", "nodalRayleighForces"),
        ("Node", "disp"),
    ],
)
def test_reaction_recorder_responses_match_opensees(tmp_path, family, response):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    model = (
        """\
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
mass 2 2
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1 -doRayleigh 1
rayleigh 0.4 0.1 0 0
pattern Plain 1 Linear {load 2 10}
system BandGeneral
numberer Plain
constraints Plain
algorithm Linear
integrator Newmark 0.5 0.25
analysis Transient
analyze 1 0.1
reactions
puts "REACTION [nodeReaction 1] [nodeReaction 2]"
"""
        + f"recorder {family} -file sample.out -node 1 2 -dof 1 {response}\n"
        + """\
analyze 1 0.1
puts "REACTION [nodeReaction 1] [nodeReaction 2]"
record
puts "REACTION [nodeReaction 1] [nodeReaction 2]"
analyze 1 0.1
puts "REACTION [nodeReaction 1] [nodeReaction 2]"
"""
    )

    def run(directory, command, flags=()):
        directory.mkdir()
        (directory / "model.tcl").write_text(model)
        result = subprocess.run(
            [*command, "model.tcl", *flags],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        reactions = [
            [float(value) for value in line.split()[1:]]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("REACTION ")
        ]

        return reactions, np.loadtxt(directory / "sample.out", ndmin=2)

    expected, expected_rows = run(tmp_path / "reference", [pinned])
    actual, actual_rows = run(
        tmp_path / "native", [find_solver(ROOT), "--interactive-tcl"], ["--output", "."]
    )
    assert len(actual) == len(expected) == 4
    for row, reference in zip(actual, expected, strict=True):
        assert row == pytest.approx(reference)
    np.testing.assert_allclose(actual_rows, expected_rows, rtol=5e-6, atol=1e-12)


def test_reaction_recorders_with_overlapping_rayleigh_regions(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    model = """\
model basic -ndm 1 -ndf 1
node 11 0
node 23 1
node 47 2
fix 11 1
mass 23 2
mass 47 3
uniaxialMaterial Elastic 1 100
element truss 19 11 23 1 1 -doRayleigh 1
element truss 81 23 47 1 1
rayleigh 0.1 0 0 0
region 1 -ele 19 -rayleigh 0.2 0 0.02 0
region 2 -eleOnly 19 -rayleigh 0.4 0 0.04 0
region 3 -nodeOnly 23 47 -rayleigh 0.3 0 0 0
recorder Node -file inertia.out -time -precision 12 -node 11 23 47 -dof 1 reactionIncInertia
recorder Node -file damping.out -time -precision 12 -node 11 23 47 -dof 1 rayleighForces
recorder Node -file nodal.out -time -precision 12 -node 11 23 47 -dof 1 nodalRayleighForces
pattern Plain 1 Linear {load 47 10}
system BandGeneral
numberer Plain
constraints Plain
algorithm Newton
test NormUnbalance 1e-10 10
integrator Newmark 0.5 0.25
analysis Transient
for {set step 0} {$step < 4} {incr step} {
    if {[analyze 1 0.1] != 0} {error "transient analysis failed"}
}
"""
    for name, command, flags in (
        ("reference", [pinned], []),
        ("strut", [find_solver(ROOT), "--interactive-tcl"], ["--output", "."]),
    ):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model.tcl").write_text(model)
        result = subprocess.run(
            [*command, "model.tcl", *flags],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "transient analysis failed" not in result.stderr

    for filename in ("inertia.out", "damping.out", "nodal.out"):
        expected = np.loadtxt(tmp_path / "reference" / filename, ndmin=2)
        actual = np.loadtxt(tmp_path / "strut" / filename, ndmin=2)
        assert expected.shape == (4, 4)
        np.testing.assert_allclose(actual, expected, rtol=5e-8, atol=1e-10)


def test_transient_reaction_recorder_matches_across_frontends(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    operations = [
        ("model", "basic", "-ndm", 1, "-ndf", 1),
        ("node", 1, 0),
        ("node", 2, 1),
        ("fix", 1, 1),
        ("mass", 2, 2),
        ("uniaxialMaterial", "Elastic", 1, 100),
        ("element", "truss", 1, 1, 2, 1, 1),
        ("rayleigh", 0.4, 0, 0, 0),
        ("timeSeries", "Linear", 1),
        ("pattern", "Plain", 1, 1),
        ("load", 2, 10),
        (
            "recorder",
            "Node",
            "-file",
            "reaction.out",
            "-time",
            "-node",
            1,
            2,
            "-dof",
            1,
            "reaction",
        ),
        ("constraints", "Plain"),
        ("numberer", "Plain"),
        ("system", "BandGeneral"),
        ("algorithm", "Linear"),
        ("integrator", "Newmark", 0.5, 0.25),
        ("analysis", "Transient"),
        ("analyze", 3, 0.1),
    ]
    script = "\n".join(" ".join(map(str, op)) for op in operations).replace(
        "pattern Plain 1 1\nload 2 10", "pattern Plain 1 1 {load 2 10}"
    )
    solver = find_solver(ROOT)
    for mode, command in (
        ("reference", [pinned]),
        ("staged", [solver, "--input-tcl"]),
        ("positional", [solver]),
        ("live", [solver, "--interactive-tcl"]),
    ):
        directory = tmp_path / mode
        directory.mkdir()
        (directory / "model.tcl").write_text(script + "\n")
        output = ["--output", "."] if mode != "reference" else []
        subprocess.run(
            [*command, "model.tcl", *output],
            cwd=directory,
            capture_output=True,
            check=True,
        )

    expected = np.loadtxt(tmp_path / "reference/reaction.out", ndmin=2)
    assert expected.shape == (3, 3)
    for mode in ("staged", "positional", "live"):
        actual = np.loadtxt(tmp_path / mode / "reaction.out", ndmin=2)
        np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=1e-12)

    # Each engine keeps builder state for the lifetime of the Python process.
    python_script = """
import importlib
import json
import sys

ops = importlib.import_module(sys.argv[1])
for command, *args in json.loads(sys.argv[3]):
    if command == "recorder":
        args[2] = sys.argv[2]
    result = getattr(ops, command)(*args)
    if command == "analyze":
        assert result == 0
print(ops.nodeReaction(1, 1))
ops.wipe()
"""
    for module in ("openseespy.opensees", "strut.opensees"):
        path = tmp_path / f"{module}.out"
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                python_script,
                module,
                str(path),
                json.dumps(operations),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert float(result.stdout) == pytest.approx(expected[-1, 1], rel=5e-6)
        np.testing.assert_allclose(
            np.loadtxt(path, ndmin=2), expected, rtol=5e-6, atol=1e-12
        )


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    "element,mass,rayleigh",
    [
        (element, mass, rayleigh)
        for element in ("forceBeamColumn", "dispBeamColumn")
        for mass, rayleigh in (
            ("", "rayleigh 0.1 0 0 0"),
            ("-mass 0.01", ""),
            ("-mass 0.01", "rayleigh 0.1 0 0 0"),
            ("-mass 0.01", "rayleigh 0.1 0.0001 0.0002 0.0003"),
        )
    ]
    + [
        ("dispBeamColumn", "-mass 0.01 -cMass", "rayleigh 0.1 0 0 0"),
    ],
)
def test_planar_beam_reaction_including_inertia(
    tmp_path, mode, element, mass, rayleigh
):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    model = f"""\
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 100 0
fix 1 1 1 1
mass 2 1.0 1.0 0.0
section Elastic 1 1000.0 10.0 100.0
geomTransf Linear 1
beamIntegration Lobatto 1 1 3
element {element} 1 1 2 1 1 {mass}
recorder Node -file reaction.out -time -node 1 2 -dof 1 2 3 reactionIncInertia
pattern Plain 1 Linear {{load 2 1.0 1.0 0.0}}
{rayleigh}
system BandGeneral
numberer Plain
constraints Plain
integrator Newmark 0.5 0.25
algorithm Newton
test NormDispIncr 1e-10 10
analysis Transient
if {{[analyze 3 0.1] != 0}} {{error "transient analysis failed"}}
"""
    rows = []
    for name, command, flags in (
        ("reference", [pinned], []),
        ("strut", [find_solver(ROOT), mode], ["--output", "."]),
    ):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model.tcl").write_text(model)
        result = subprocess.run(
            [*command, "model.tcl", *flags],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "dynamic reaction recorder" not in result.stderr
        data = np.loadtxt(directory / "reaction.out", ndmin=2)
        assert data.shape == (3, 7), result.stderr
        rows.append(data)
    np.testing.assert_allclose(rows[1], rows[0], rtol=5e-6, atol=1e-10)


def test_unsupported_beam_reaction_damping_errors_before_advancing(tmp_path):
    script = tmp_path / "model.tcl"
    script.write_text(
        """\
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 100 0
fix 1 1 1 1
mass 2 1.0 1.0 0.0
section Elastic 1 1000.0 10.0 100.0
geomTransf PDelta 1
element forceBeamColumn 1 1 2 1 Lobatto 1 3
recorder Node -file reaction.out -time -node 1 -dof 2 reactionIncInertia
pattern Plain 1 Linear {load 2 0.0 1.0 0.0}
rayleigh 0 0 0 0.001
system BandGeneral
numberer Plain
constraints Plain
integrator Newmark 0.5 0.25
algorithm Newton
analysis Transient
if {![catch {analyze 3 0.1} message] ||
    ![string match "*dynamic reaction recorder*forceBeamColumn2d*" $message] ||
    [getTime] != 0} {
    error "expected a dynamic reaction error before the first step: $message"
}
rayleigh 0.1 0 0 0
if {[analyze 3 0.1] != 0} {error "retry failed"}
"""
    )
    result = subprocess.run(
        [find_solver(ROOT), "--interactive-tcl", script, "--output", "."],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    assert "dynamic reaction recorder for forceBeamColumn2d" in result.stderr
    rows = np.loadtxt(tmp_path / "reaction.out", ndmin=2)
    assert rows.shape == (3, 2)
    np.testing.assert_allclose(rows[:, 0], [0.1, 0.2, 0.3])
