import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def _run_live(tmp_path, script):
    out = tmp_path / "output"
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            out,
        ],
        check=True,
    )
    return out


def test_record_before_analysis_with_no_free_dofs(tmp_path):
    script = tmp_path / "fixed.tcl"
    script.write_text(
        """\
model basic -ndm 2 -ndf 2
node 1 0 0
fix 1 1 1
recorder Node -file disp.out -time -node 1 -dof 1 2 disp
record
puts done
"""
    )
    result = subprocess.run(
        [find_solver(ROOT), "--interactive-tcl", script, "--output", "."],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "done" in result.stdout.splitlines()
    assert (tmp_path / "disp.out").read_text().splitlines() == ["0 0 0"]


def test_session_survives_bearing_local_iteration_failure(tmp_path):
    fixture = (
        ROOT / "tests/fixtures/strut_parity/elem_bearing_local_iteration_retry.tcl"
    )
    out = _run_live(tmp_path, fixture)
    assert (out / "__strut_query_analyze.out").read_text().split() == [
        "0",
        "-3",
        "0",
        "0",
        "-2",
        "0",
        "0",
        "-3",
        "0",
    ]
    for domain in range(2, 5):
        rows = (out / f"__strut_domains/{domain}/disp.out").read_text().splitlines()
        assert len(rows) == 25


def test_static_initialize_and_record_sample_the_committed_state(tmp_path):
    script = tmp_path / "record.tcl"
    script.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 1
pattern Plain 1 Linear {load 2 1}
recorder Node -file disp.out -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton # use the default tangent
integrator LoadControl 1
analysis Static # run a static analysis
initialize
analyze 1
set recorded [open disp.out]
set prefix [read $recorded]
if {[llength $prefix] != 2 || abs([lindex $prefix 1] - 0.1) > 1e-12} {
    error "wrong recorder history before explicit record"
}
record
set row [read $recorded]
close $recorded
if {[llength $row] != 1 || abs([lindex $row 0] - 0.1) > 1e-12} {
    error "live recorder missed the explicit sample at the same committed step"
}
analyze 1
record
""",
        encoding="utf-8",
    )
    out = _run_live(tmp_path, script)
    rows = (out / "__strut_domains/1/disp.out").read_text().split()
    assert list(map(float, rows)) == pytest.approx([0, 0.1, 0.1, 0.2, 0.2])


def test_session_keeps_successful_prefix_and_retries_failed_load_step(tmp_path):
    script = tmp_path / "model.tcl"
    script.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Path 1 -dt 1 -values {0 0.05 0.1 1 0} -useLast
pattern Plain 1 1 {load 2 1}
recorder Node -file disp.out -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 0.05 1
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "first command failed"}
if {![file exists disp.out]} {error "missing committed recorder file"}
set recorded [open disp.out]
set row [read $recorded]
if {[llength $row] != 1 || abs([lindex $row 0] - 0.005) > 1e-12} {
    error "wrong first committed recorder row"
}
if {abs([nodeDisp 2 1] - 0.005) > 1e-12} {error "wrong committed displacement"}
if {abs([eleForce 1 2] - 0.05) > 1e-12} {error "wrong committed element force"}
reactions
if {abs([nodeReaction 1 1] + 0.05) > 1e-12} {error "wrong committed reaction"}
if {[analyze 2] != -3} {error "expected failure after one step in the continued command"}
set row [read $recorded]
close $recorded
if {[llength $row] != 1 || abs([lindex $row 0] - 0.01) > 1e-12} {
    error "the recorder did not expose exactly the committed prefix"
}
if {[getTime] != 2} {error "failed step changed the clock"}
if {abs([nodeDisp 2 1] - 0.01) > 1e-12} {error "failed step changed displacement"}
test NormDispIncr 1e-12 3
algorithm ModifiedNewton -initial
if {[analyze 1] != 0} {error "retry failed"}
set recorded [open disp.out]
set rows [read $recorded]
close $recorded
if {[llength $rows] != 3 || abs([lindex $rows 2] - 0.1) > 1e-12} {
    error "wrong committed recorder history after retry"
}
if {[getTime] != 3} {error "retry did not advance the clock"}
if {abs([nodeDisp 2 1] - 0.1) > 1e-12} {error "wrong displacement after retry"}
if {abs([eleForce 1 2] - 1) > 1e-12} {error "wrong element force after retry"}
reactions
if {abs([nodeReaction 1 1] + 1) > 1e-12} {error "wrong reaction after retry"}
""",
        encoding="utf-8",
    )
    out = _run_live(tmp_path, script)
    rows = (out / "__strut_domains/1/disp.out").read_text().split()
    assert list(map(float, rows)) == pytest.approx([0.005, 0.01, 0.1])
    assert (out / "__strut_query_analyze.out").read_text().split() == ["0", "-3", "0"]


def test_session_commits_zero_displacement_control_increments(tmp_path):
    script = tmp_path / "model.tcl"
    script.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 1
pattern Plain 1 Linear {load 2 1}
recorder Node -file disp.out -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 3
algorithm Newton
integrator DisplacementControl 2 1 0.1
analysis Static
analyze 1
integrator DisplacementControl 2 1 0 1 0 0
analyze 2
integrator DisplacementControl 2 1 -0.05
analyze 1
""",
        encoding="utf-8",
    )
    out = _run_live(tmp_path, script)
    rows = (out / "__strut_domains/1/disp.out").read_text().split()
    assert list(map(float, rows)) == pytest.approx([0.1, 0.1, 0.1, 0.05])
    assert (out / "__strut_query_analyze.out").read_text().split() == ["0", "0", "0"]


def test_session_reports_displacement_control_predictor_failure(tmp_path):
    script = tmp_path / "model.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 0 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 1 -dir 1 2
pattern Plain 1 Linear {load 2 0 1 0}
recorder Node -file disp.out -node 2 -dof 2 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 3
algorithm Newton
integrator DisplacementControl 2 1 0.1
analysis Static
analyze 1
integrator DisplacementControl 2 2 0.1
analyze 1
""",
        encoding="utf-8",
    )
    out = _run_live(tmp_path, script)
    assert (out / "__strut_query_analyze.out").read_text().split() == ["-2", "0"]
    rows = (out / "__strut_domains/1/disp.out").read_text().split()
    assert list(map(float, rows)) == pytest.approx([0.1])


def test_session_reverts_failed_transient_step_before_retry(tmp_path):
    script = tmp_path / "model.tcl"
    script.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 0 -mass 1
fix 1 1
uniaxialMaterial Steel01 1 100 10 0.1
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Path 1 -dt 1 -values {0 0.1 0.15 1 0} -useLast
pattern Plain 1 1 {load 2 1}
recorder Node -file transient.out -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 0.05 1
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 1 1] != 0} {error "first step failed"}
nodeDisp 2 1
nodeVel 2 1
nodeAccel 2 1
if {[analyze 1 1] != 0} {error "second step failed"}
set displacement [nodeDisp 2 1]
set velocity [nodeVel 2 1]
set acceleration [nodeAccel 2 1]
set recorded [open transient.out]
set rows [read $recorded]
if {[llength $rows] != 2 || abs([lindex $rows 1] - $displacement) > 1e-12} {
    error "wrong recorder history before transient failure"
}
if {[analyze 1 1] != -3} {error "expected third-step failure"}
if {[getTime] != 2} {error "failed step changed the clock"}
if {[read $recorded] ne ""} {error "failed step wrote a recorder row"}
if {[nodeDisp 2 1] != $displacement || [nodeVel 2 1] != $velocity ||
    [nodeAccel 2 1] != $acceleration} {error "failed step changed node state"}
test NormDispIncr 1e-12 3
if {[analyze 1 1] != 0} {error "retry failed"}
if {[getTime] != 3} {error "retry did not advance the clock"}
set row [read $recorded]
close $recorded
if {[llength $row] != 1 || abs([lindex $row 0] - [nodeDisp 2 1]) > 1e-12} {
    error "incremental recorder read missed the successful transient retry"
}
""",
        encoding="utf-8",
    )
    out = _run_live(tmp_path, script)
    assert (out / "__strut_query_analyze.out").read_text().split() == [
        "0",
        "0",
        "-3",
        "0",
    ]


def test_session_isolates_domains(tmp_path):

    script = tmp_path / "model.tcl"
    script.write_text(
        """foreach stiffness {10 40} {
    model basic -ndm 1 -ndf 1
    node 1 0
    node 2 0
    fix 1 1
    uniaxialMaterial Elastic 1 $stiffness
    element zeroLength 1 1 2 -mat 1 -dir 1
    if {[eigen standard 1] ne {}} {error "expected empty ARPACK standard result"}
    if {abs([eigen -symmBandLapack -standard 1] - $stiffness) > 1e-12} {error "wrong domain eigenvalue"}
    pattern Plain 1 Linear {load 2 1}
    recorder Node -file disp.out -node 2 -dof 1 disp
    constraints Plain
    numberer Plain
    system BandGeneral
    test NormDispIncr 1e-12 3
    algorithm Newton
    integrator LoadControl 1
    analysis Static
    if {[analyze 1] != 0 || [getTime] != 1} {error "domain did not advance from zero"}
    wipe
}
""",
        encoding="utf-8",
    )
    out = _run_live(tmp_path, script)
    for domain, expected in enumerate((0.1, 0.025), start=1):
        values = (out / f"__strut_domains/{domain}/disp.out").read_text().split()
        assert list(map(float, values)) == pytest.approx([expected])


@pytest.mark.parametrize("system, committed", [("ProfileSPD", 3), ("SparseSYM", 3)])
def test_session_returns_singular_tangent_failure(tmp_path, system, committed):
    script = tmp_path / "singular.tcl"
    script.write_text(
        f"""model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial ElasticPP 1 100 0.02
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 1}}
constraints Plain
numberer Plain
system {system}
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.5
analysis Static
for {{set i 0}} {{$i < 6}} {{incr i}} {{
    set ok [analyze 1]
    set expected [expr {{$i < {committed} ? 0 : -3}}]
    if {{$ok != $expected}} {{error "step $i returned $ok, expected $expected"}}
}}
if {{abs([nodeDisp 2 1] - 0.015) > 1e-12}} {{error "failed step changed displacement"}}
""",
        encoding="utf-8",
    )
    _run_live(tmp_path, script)


def test_batch_reports_singular_tangent_failure(tmp_path):
    script = tmp_path / "singular.tcl"
    script.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial ElasticPP 1 100.0 0.02
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system ProfileSPD
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.5
analysis Static
analyze 6
""",
        encoding="utf-8",
    )
    run = subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "output"],
        capture_output=True,
        text=True,
    )
    assert run.returncode > 0
    assert "did not converge" in run.stderr


@pytest.mark.parametrize(
    "analysis, system, damped",
    [
        ("Static", "BandGeneral", False),
        ("Static", "ProfileSPD", False),
        ("Transient", "BandGeneral", False),
        ("Transient", "BandGeneral", True),
    ],
)
def test_positional_tcl_returns_singular_analysis_status(
    tmp_path, analysis, system, damped
):
    integrator = "LoadControl 1" if analysis == "Static" else "Newmark 0.5 0.25"
    analyze_args = "1" if analysis == "Static" else "1 0.1"
    damping = "damping SecStif 1 0.001\n" if damped else ""
    damping_option = " -damp 1" if damped else ""
    script = tmp_path / "singular.tcl"
    script.write_text(
        f"""model basic -ndm 1 -ndf 1
node 1 0
node 2 0 -mass 1
node 3 0
fix 1 1
uniaxialMaterial Elastic 1 10
uniaxialMaterial Elastic 2 0
{damping}element zeroLength 1 1 2 -mat 1 -dir 1{damping_option}
element zeroLength 2 1 3 -mat 2 -dir 1
pattern Plain 1 Linear {{load 2 1; load 3 1}}
constraints Plain
numberer Plain
system {system}
algorithm Linear
integrator {integrator}
analysis {analysis}
puts stdout "analyze=[analyze {analyze_args}]"
puts stdout continued
""",
        encoding="utf-8",
    )
    solver = find_solver(ROOT)
    # OpenSees 3.8.0 returns -3 to Tcl, then executes the next command.
    for mode, flags in (("live", ["--interactive-tcl"]), ("positional", [])):
        run = subprocess.run(
            [solver, *flags, script, "--output", tmp_path / mode],
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        assert run.stdout.splitlines() == ["analyze=-3", "continued"]


def test_positional_tcl_runs_record_and_writes_once(tmp_path):
    from scripts.command_coverage import opensees_binary

    try:
        reference = opensees_binary()
    except subprocess.CalledProcessError:
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")

    fixture = ROOT / "tests/fixtures/strut_parity/tcl_transient_explicit_record.tcl"
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    subprocess.run(
        [reference, fixture], cwd=reference_dir, check=True, capture_output=True
    )

    solver = find_solver(ROOT)
    source = tmp_path / "record.tcl"
    source.write_text(
        """puts stdout started
puts stderr diagnostic
logFile journal.log -append
puts logged
set channel [open side.txt a]
puts $channel written
close $channel
"""
        + fixture.read_text().replace(
            "record\nanalyze", "set time [getTime]\nrecord\nanalyze"
        )
        + "\nputs stdout finished\n"
    )
    (tmp_path / "side.txt").write_text("original\n")
    run = subprocess.run(
        [solver, source, "--output", "output"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
    )
    assert run.stdout.splitlines() == ["started", "finished"]
    assert run.stderr.splitlines() == ["diagnostic", "logged"]
    assert (tmp_path / "side.txt").read_text() == "original\nwritten\n"
    assert (tmp_path / "journal.log").read_text() == "logged\n"

    reference_disp = list(map(float, (reference_dir / "disp.out").read_text().split()))
    actual_disp = list(map(float, (tmp_path / "output/disp.out").read_text().split()))
    assert actual_disp == pytest.approx(reference_disp)


@pytest.mark.parametrize("flags", [[], ["--interactive-tcl", "--replay-mode", "live"]])
def test_tcl_element_responses_match_opensees(tmp_path, flags):
    from scripts.command_coverage import opensees_binary

    try:
        reference = opensees_binary()
    except subprocess.CalledProcessError:
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")

    script = tmp_path / "responses.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 10 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 29000
element truss 1 1 2 2 1
pattern Plain 1 Linear {load 2 100 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1
analysis Static
recorder Element -file axial.out -precision 17 -ele 1 basicForces
analyze 1
foreach query {axialForce basicForce basicForces localForce deformations
               {material stress} {material 1 strain} nodeTags bogus} {
    puts stdout "RESPONSE [eleResponse 1 {*}$query]"
}
"""
    )

    def responses(command, work):
        run = subprocess.run(
            [*command, script], cwd=work, check=True, capture_output=True, text=True
        )
        return [
            [float(token) for token in line.split()[1:]]
            for line in run.stdout.splitlines()
            if line.startswith("RESPONSE ")
        ]

    expected = responses([reference], tmp_path)
    assert len(expected) == 9
    assert all(expected[:-1]) and expected[-1] == []
    actual = responses([find_solver(ROOT), *flags], tmp_path)
    assert len(actual) == len(expected)
    for actual_values, expected_values in zip(actual, expected):
        assert actual_values == pytest.approx(expected_values)


@pytest.mark.parametrize("flags", [["--interactive-tcl"], []])
def test_tcl_query_results_keep_the_committed_precision(tmp_path, flags):
    from scripts.command_coverage import opensees_binary

    try:
        reference = opensees_binary()
    except subprocess.CalledProcessError:
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")

    script = tmp_path / "precision.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 10 0
fix 1 1 1
fix 2 0 1
mass 2 1.2345678901234567 1
uniaxialMaterial Elastic 1 10
element truss 1 1 2 1 1
pattern Plain 1 Linear {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 0.125
analysis Static
analyze 1
nodeDisp 2 1
setNodeDisp 2 1 14.99999999999996234 -commit
setTime 0.5300927771322838
puts stdout "below limit: [expr {[nodeDisp 2 1] < 15}]"
foreach query {{nodeDisp 2 1} {nodeDisp 2} {nodeMass 2 1} {getTime}
               {getTime %.17g} {getLoadFactor 1} {nodeVel 2 1} {nodeAccel 2 1}} {
    puts stdout "[join $query /]|[{*}$query]|"
}
"""
    )

    def query_output(command):
        return subprocess.run(
            [*command, script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

    expected = query_output([reference])
    assert len(expected) == 9
    assert query_output([find_solver(ROOT), *flags]) == expected


def test_rc_frame_pushover_positional_tcl_reaches_the_reference_step(tmp_path):
    from scripts.command_coverage import opensees_binary

    script = (
        ROOT
        / "tests/fixtures/opensees/OpenSeesExamplesBasic"
        / "reinforced_concrete_frame_pushover_analysis/RCFramePushover.tcl"
    )
    if not script.is_file():
        pytest.skip(
            "OpenSees fixtures are unavailable. Run uv run scripts/setup_reference_data.py."
        )
    try:
        reference = opensees_binary()
    except subprocess.CalledProcessError:
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")

    work = tmp_path / "pushover"
    shutil.copytree(script.parent, work)
    script = work / script.name
    subprocess.run([reference, script], cwd=work, check=True, capture_output=True)
    expected = (work / "node32.out").read_text().splitlines()
    out = tmp_path / "output"
    subprocess.run(
        [find_solver(ROOT), script, "--output", out],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    actual = (out / "node32.out").read_text().splitlines()
    assert len(actual) == len(expected) == 151


_LOADED_TRUSS = """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
pattern Plain 1 Linear {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 2
PROBE
READER
"""


@pytest.mark.parametrize(
    "reader", ["print -node 2", "database File db/model\nsave 1"], ids=["print", "save"]
)
def test_commands_after_analyze_see_the_applied_loads(tmp_path, reader):
    # A live analyze leaves the builder's applied loads to the first command
    # that reads them. getLoadFactor applies them before the reader in the
    # probed run, so both runs must print and save the same loads.
    def run(probe, directory):
        (directory / "db").mkdir(parents=True)
        script = directory / "case.tcl"
        script.write_text(
            _LOADED_TRUSS.replace("PROBE", probe).replace("READER", reader)
        )
        result = subprocess.run(
            [
                find_solver(ROOT),
                "--interactive-tcl",
                script,
                "--replay-mode",
                "live",
                "--output",
                directory / "output",
            ],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
        saved = {
            path.name: path.read_bytes()
            for path in sorted((directory / "db").iterdir())
        }
        return result.stdout + result.stderr, saved

    direct = run("", tmp_path / "direct")
    assert direct == run("getLoadFactor 1", tmp_path / "probed")
    # Two LoadControl steps of 0.25 apply 0.5 x 10 to node 2.
    if reader.startswith("print"):
        assert "unbalanced Load: 5 0" in direct[0]
    else:
        assert struct.pack("<d", 5.0) in b"".join(direct[1].values())
