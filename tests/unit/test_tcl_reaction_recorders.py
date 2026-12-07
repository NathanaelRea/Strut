import subprocess
from pathlib import Path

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
"""
    )

    def run(directory, command):
        directory.mkdir()
        (directory / "model.tcl").write_text(model)
        result = subprocess.run(
            [*command, "model.tcl"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return [
            [float(value) for value in line.split()[1:]]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("REACTION ")
        ]

    expected = run(tmp_path / "reference", [pinned])
    actual = run(tmp_path / "native", [find_solver(ROOT), "--interactive-tcl"])
    assert len(actual) == len(expected) == 3
    for row, reference in zip(actual, expected, strict=True):
        assert row == pytest.approx(reference)
