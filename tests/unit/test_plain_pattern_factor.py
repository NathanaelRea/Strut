import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
TCL = """\
model basic -ndm 1 -ndf 1
node 1 0.0
node 2 0.0
fix 1 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1 -factor 2
pattern Plain 1 1 -fact -2.5 {load 2 3}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl .25
analysis Static
recorder Node -file disp.out -node 2 -dof 1 disp
proc sample {tags} {
    set status [analyze 1]
    # QUERY
}
sample {1}
timeSeries Constant 2 -factor 4
pattern Plain 2 1 -factor 0 {load 2 100}
pattern Plain 3 1 -fact 9 ignored {load 2 4}
pattern Plain 4 2 -unknown 42 {load 2 1}
sample {1 2 3 4}
loadConst -time 0.0
pattern Plain 5 {Linear -factor 2} -factor 3 {load 2 2}
sample {1 2 3 4 5}
wipe
"""
QUERY = """\
    set factors {}
    foreach tag $tags {lappend factors [getLoadFactor $tag]}
    puts "SAMPLE $status [getTime] [nodeDisp 2 1] [join $factors " "]"
"""
EXPECTED = [
    (0.0, 0.25, -0.375, -1.25),
    (0.0, 0.5, 0.05, -2.5, 0.0, 1.0, 4.0),
    (0.0, 0.25, 0.35, -2.5, 0.0, 1.0, 4.0, 1.5),
]


@pytest.mark.parametrize("live", [False, True])
def test_tcl_plain_pattern_factor(tmp_path, live):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")

    def sample_rows(output):
        return [
            tuple(map(float, line.split()[1:]))
            for line in output.splitlines()
            if line.startswith("SAMPLE ")
        ]

    script = tmp_path / "scaled.tcl"
    script.write_text(TCL.replace("    # QUERY", QUERY))
    pin = subprocess.run(
        [pinned, script], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    for got, expected in zip(
        sample_rows(pin.stdout + pin.stderr), EXPECTED, strict=True
    ):
        assert got == pytest.approx(expected)
    reference = [float(value) for value in (tmp_path / "disp.out").read_text().split()]
    assert reference == pytest.approx([row[2] for row in EXPECTED])

    command = [find_solver(ROOT)]
    if live:
        command += ["--interactive-tcl", script, "--replay-mode", "live"]
    else:
        script.write_text(TCL)
        command += ["--input-tcl", script]
    output = tmp_path / "native"
    actual = subprocess.run(
        [*command, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    if live:
        for got, expected in zip(
            sample_rows(actual.stdout + actual.stderr), EXPECTED, strict=True
        ):
            assert got == pytest.approx(expected)
    else:
        rows = [float(value) for value in (output / "disp.out").read_text().split()]
        assert rows == pytest.approx(reference)


def test_python_plain_pattern_factor():
    from openseespy import opensees as pinned
    from strut import opensees as native

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0.0)
            ops.node(2, 0.0)
            ops.fix(1, 1)
            ops.uniaxialMaterial("Elastic", 1, 10)
            ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
            ops.timeSeries("Linear", 1, "-factor", 2)
            ops.pattern("Plain", 1, 1, "-fact", -2.5, "ignored")
            ops.load(2, 3)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("FullGeneral")
            ops.test("NormDispIncr", 1e-12, 10)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 0.25)
            ops.analysis("Static")

            def row(tags):
                return (
                    ops.analyze(1),
                    ops.getTime(),
                    ops.nodeDisp(2, 1),
                    *(ops.getLoadFactor(tag) for tag in tags),
                )

            first = row([1])
            # Tag 2 is also the first internally generated series tag in Strut.
            ops.timeSeries("Constant", 2, "-factor", 4)
            ops.pattern("Plain", 2, 1, "-factor", 0)
            ops.load(2, 100)
            ops.pattern("Plain", 3, 1, "-unknown", 42)
            ops.load(2, 4)
            ops.pattern("Plain", 4, 2, "-fact")
            ops.load(2, 1)
            second = row([1, 2, 3, 4])
            ops.loadConst("-time", 0.0)
            ops.pattern("Plain", 5, 1, "-factor", 3)
            ops.load(2, 2)
            third = row([1, 2, 3, 4, 5])
            return [first, second, third]
        finally:
            ops.wipe()

    reference = run(pinned)
    for got, expected in zip(reference, EXPECTED, strict=True):
        assert got == pytest.approx(expected)
    for got, expected in zip(run(native), reference, strict=True):
        assert got == pytest.approx(expected)


_TRANSIENT_SP = """\
model Basic -ndm 1 -ndf 1
node 1 0
node 2 0 -mass 1
node 3 0 -mass 1
fix 1 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 1 -dir 1
timeSeries Linear 2 -factor 2
pattern Plain 2 2 {sp 2 1 0.2}
constraints Transformation
test NormDispIncr 1e-10 10
algorithm Newton
numberer Plain
system FullGeneral
integrator Newmark 0.5 0.25
analysis Transient
recorder Node -file prescribed.out -precision 16 -time -node 2 -dof 1 disp
analyze 2 0.5
"""


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    "commands",
    [
        """loadConst -time 0.0
analyze 2 0.5
remove loadPattern 2
analyze 2 0.5
""",
        """remove timeSeries 2
timeSeries Constant 2 -factor 3
analyze 2 0.5
remove loadPattern 2
pattern Plain 3 2 {sp 2 1 0.2}
analyze 2 0.5
""",
    ],
    ids=["freeze-and-release", "reuse-series-tag"],
)
def test_prescribed_displacement_history(tmp_path, mode, commands):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "prescribed.tcl"
    script.write_text(_TRANSIENT_SP + commands)
    subprocess.run([pinned, script], cwd=tmp_path, capture_output=True, check=True)
    output = tmp_path / "native"
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )

    def history(folder):
        return [float(v) for v in (folder / "prescribed.out").read_text().split()]

    expected = history(tmp_path)
    assert len(expected) == 12
    assert history(output) == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_removed_series_unavailable_to_new_patterns(tmp_path, mode):
    script = tmp_path / "removed.tcl"
    script.write_text(
        _TRANSIENT_SP + "remove timeSeries 2\npattern Plain 3 2 {sp 3 1 0.1}\n"
    )
    result = subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "native"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "unknown Plain time series 2" in result.stderr
