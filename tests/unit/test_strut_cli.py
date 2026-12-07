from importlib.metadata import version
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts"
JSON_CASE = (
    ROOT / "tests/validation/elastic_beam_cantilever/elastic_beam_cantilever.json"
)


def run_cli(*args, cwd=None):
    return subprocess.run(
        [find_solver(ROOT), *args], cwd=cwd, capture_output=True, text=True, timeout=20
    )


@pytest.mark.parametrize("flag", ["--help", "-h", "--version"])
def test_cli_information(flag):
    result = run_cli(flag)
    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout.startswith("strut " if flag == "--version" else "Usage:")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "Usage:"),
        (["--output"], "--output requires a value"),
        (["--backend=other"], "--backend must be"),
        (["--unknown"], "unexpected argument"),
        (["case.txt"], "unexpected argument: case.txt"),
        (["missing.tcl"], "cannot open Tcl script: missing.tcl"),
        (["missing.json"], "cannot open input file: missing.json"),
        (["missing.bin"], "cannot open input file: missing.bin"),
        (
            ["case.json", "--input", "another.json"],
            "a positional input file cannot be combined with other input modes",
        ),
        (
            ["--interactive-tcl", "case.json"],
            "--interactive-tcl and --replay-mode require a Tcl script",
        ),
        (
            ["case.bin", "--replay-mode", "live"],
            "--interactive-tcl and --replay-mode require a Tcl script",
        ),
    ],
)
def test_cli_input_errors(tmp_path, args, message):
    result = run_cli(*args, cwd=tmp_path)
    assert result.returncode == 2
    assert message in result.stderr
    assert "ABORT" not in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    "args",
    [
        ("truss1.tcl",),
        ("--interactive-tcl", "truss1.tcl"),
        ("truss1.tcl", "--interactive-tcl"),
    ],
)
def test_cli_live_result(tmp_path, args):
    shutil.copy(EXAMPLES / "truss1.tcl", tmp_path)
    result = run_cli(*args, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    line = next(
        line for line in result.stdout.splitlines() if "Vertical Deflection is" in line
    )
    assert result.stdout.count("Vertical Deflection is") == 1
    assert float(line.split()[-1]) == pytest.approx(0.703976270847434)
    assert (tmp_path / "truss1").is_dir()


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("Example4.1.tcl", "Pushover analysis completed SUCCESSFULLY"),
        ("Example1.1.tcl", None),
    ],
)
def test_cli_examples(tmp_path, script, message):
    shutil.copytree(EXAMPLES, tmp_path, dirs_exist_ok=True)
    result = run_cli(script, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    if message:
        assert result.stdout.count(message) == 1
    else:
        staged = run_cli("--input-tcl", script, "--output", "staged", cwd=tmp_path)
        assert staged.returncode == 1
        assert "unsupported builder state" in staged.stderr
        for element_type in ("Truss", "CorotTruss"):
            assert result.stderr.count(f"Element: 1 type: {element_type} ") == 1
            assert result.stderr.count(f"Element: 2 type: {element_type} ") == 1


@pytest.mark.parametrize("mode", [("--interactive-tcl",), ("--input-tcl",)])
def test_cli_reports_unsupported_rcframe_load(tmp_path, mode):
    shutil.copy(EXAMPLES / "RCFrame1.tcl", tmp_path)
    result = run_cli(*mode, "RCFrame1.tcl", "--output", "out", cwd=tmp_path)
    assert result.returncode == 1
    assert "load -const in a Tcl pattern" in result.stderr


def test_python_cli_uses_distribution_version(monkeypatch, capsys):
    from strut._cli import main

    monkeypatch.setattr("sys.argv", ["strut", "--version"])
    main()
    assert capsys.readouterr().out == f"strut {version('strut-fea')}\n"


def test_cli_default_output_next_to_script(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(EXAMPLES / "truss1.tcl", models)
    result = run_cli("models/truss1.tcl", "--interactive-tcl", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert (models / "truss1").is_dir()


@pytest.mark.parametrize(
    ("suffix", "flag"), [(".json", "--input"), (".BIN", "--input-bin")]
)
def test_cli_positional_case_matches_explicit_input(tmp_path, suffix, flag):
    models = tmp_path / "models"
    models.mkdir()
    case = models / ("beam.case" + suffix)
    if flag == "--input-bin":
        cache = run_cli("--input", JSON_CASE, "--write-input-bin", case, cwd=tmp_path)
        assert cache.returncode == 0, cache.stderr
    else:
        shutil.copy(JSON_CASE, case)

    path = case.relative_to(tmp_path)
    explicit = run_cli(flag, path, "--output", "explicit", cwd=tmp_path)
    assert explicit.returncode == 0, explicit.stderr
    positional = run_cli(path, cwd=tmp_path)
    assert positional.returncode == 0, positional.stderr

    expected = (tmp_path / "explicit" / "node_disp_node2.out").read_bytes()
    assert expected
    assert (models / "beam.case" / "node_disp_node2.out").read_bytes() == expected


def test_cli_positional_json_with_options(tmp_path):
    shutil.copy(JSON_CASE, tmp_path / "beam.json")
    result = run_cli(
        "beam.json",
        "--output",
        "out",
        "--compute-only",
        "--dump-case-input",
        "beam.txt",
        "--write-input-bin",
        "beam.bin",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out").is_dir()
    assert (tmp_path / "beam.txt").stat().st_size > 0
    assert (tmp_path / "beam.bin").stat().st_size > 0


def test_cli_rejects_invalid_input_cache(tmp_path):
    cache = tmp_path / "case.bin"
    cache.write_text("invalid cache\n")
    result = run_cli("--input-bin", cache, "--output", tmp_path / "out")
    assert result.returncode == 2
    assert result.stderr == "invalid native input cache magic\n"


def test_automatic_query_unwinds_catch_and_replays_output(tmp_path):
    script = tmp_path / "query.tcl"
    (tmp_path / "trace.out").write_text("original\n")
    existing_directory = tmp_path / "existing"
    existing_directory.mkdir()
    (tmp_path / "query_body.tcl").write_text(
        """
proc check_result {} {
    set query [join {node Disp} {}]
    catch {
        if {[$query 2 1] < 0.49} {error "placeholder displacement"}
    } message
    if {$message ne ""} {error $message}
    puts "query completed"
}
check_result
"""
    )
    script.write_text(
        """
puts "before analysis"
set trace [open trace.out a]
puts $trace "appended once"
close $trace
if {![catch {open existing w}]} {error "opened a directory for writing"}
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
uniaxialMaterial Elastic 1 2
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
analyze 1
source query_body.tcl
"""
    )
    result = run_cli(script.name, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["before analysis", "query completed"]
    assert (tmp_path / "trace.out").read_text() == "original\nappended once\n"
    assert not (tmp_path / "query" / "trace.out").exists()
    assert existing_directory.is_dir()


def test_automatic_keeps_staged_recorder_files(tmp_path):
    # The live session rejects the prescribed-displacement analysis in this case.
    script = "elem_beam_contact_2dp.tcl"
    shutil.copy(ROOT / "tests/fixtures/strut_parity" / script, tmp_path)
    staged = run_cli("--input-tcl", script, "--output", "staged", cwd=tmp_path)
    automatic = run_cli(script, "--output", "automatic", cwd=tmp_path)
    assert staged.returncode == automatic.returncode == 0, (
        staged.stderr,
        automatic.stderr,
    )
    expected = {p.name: p.read_bytes() for p in (tmp_path / "staged").glob("*.out")}
    assert expected
    assert {
        p.name: p.read_bytes() for p in (tmp_path / "automatic").glob("*.out")
    } == expected


def test_automatic_prints_output_before_script_error(tmp_path):
    (tmp_path / "error.tcl").write_text('puts "before error"\nerror "script failed"\n')
    result = run_cli("error.tcl", cwd=tmp_path)
    assert result.returncode == 1
    assert result.stdout == "before error\n"
    assert "script failed" in result.stderr


def test_automatic_replays_failed_analyze_in_tcl(tmp_path):
    (tmp_path / "retry.tcl").write_text(
        """
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
uniaxialMaterial Steel01 1 1 10 0.1
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 5}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-12 1 0
integrator LoadControl 1
analysis Static
set status [analyze 1]
if {$status != 0} {
    puts "retrying failed step"
    test NormDispIncr 1e-12 10 0
    set status [analyze 1]
}
if {$status != 0} {error "retry failed"}
puts "analysis succeeded"
"""
    )
    result = run_cli("retry.tcl", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["retrying failed step", "analysis succeeded"]


@pytest.mark.parametrize(
    ("script", "element"),
    [
        ("elem_elastomeric_x_cyclic", "ElastomericX"),
        ("elem_lead_rubber_x_cyclic", "LeadRubberX"),
    ],
)
def test_live_bearing_displacement_control_reports_unsupported(
    tmp_path, script, element
):
    name = script + ".tcl"
    shutil.copy(ROOT / "tests/fixtures/strut_parity" / name, tmp_path)
    result = run_cli("--interactive-tcl", name, cwd=tmp_path)
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        f"native Tcl error: analyze: unsupported live DisplacementControl for element {element}"
    ]


@pytest.mark.parametrize("variant", ["fixed", "projected", "updated"])
def test_live_joint3d_center_load(tmp_path, variant):
    name = f"elem_joint_3d_{variant}.tcl"
    shutil.copy(ROOT / "tests/fixtures/strut_parity" / name, tmp_path)
    result = run_cli("--interactive-tcl", name, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
