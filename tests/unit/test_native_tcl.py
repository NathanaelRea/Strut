"""Native Tcl batch front-end error reporting and dump generator checks."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_unsupported_command_reports_error_even_if_caught(tmp_path):
    solver = find_solver(ROOT)
    entry = tmp_path / "unsupported.tcl"
    entry.write_text("catch {damageModel UnregisteredDamageLaw 1 2 3} message\n")
    dump = tmp_path / "native-input.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert (
        proc.stderr
        == "native Tcl error: damageModel: unsupported damageModel UnregisteredDamageLaw argument form\n"
    )
    assert not dump.exists()


def test_batch_ele_response_only_reports_error_when_invoked(tmp_path):
    entry = tmp_path / "query.tcl"
    entry.write_text(
        'if {[info commands eleResponse] ne {}} {error "unexpected live query"}\n'
        "catch {eleResponse 1 forces}\n"
    )
    proc = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "dump",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr == "native Tcl error: eleResponse: unsupported command\n"


def test_dump_covers_case_input_type_graph():
    import re

    from generate_case_input_dump import OUTPUT, render

    def field_statements(source):
        traversal = source.split("def _dump_CaseInput", 1)[1]
        # Mojo format adds trailing commas when it wraps argument lists.
        traversal = re.sub(r",\s*\n\s*(?=\))", "", traversal)
        return re.sub(r"\s+", "", traversal)

    assert field_statements(OUTPUT.read_text()) == field_statements(render()), (
        "Regenerate the typed dump with uv run scripts/generate_case_input_dump.py"
    )


def test_dump_resolves_private_alias_in_declaring_module():
    from generate_case_input_dump import render

    surface = render().split("def _dump_OrbisonSurface", 1)[1].split("\n\n", 1)[0]
    assert 'out += "capacity\\n"\n    out += String(2, "\\n")' in surface


@pytest.mark.parametrize(
    ("script", "error"),
    [
        ("missing_proc\n", 'invalid command name "missing_proc"'),
        ("model basic -ndm 2\nnode 1 0\n", "node expects tag and ndm coordinates"),
    ],
)
def test_script_errors_do_not_report_error(tmp_path, script, error):
    solver = find_solver(ROOT)
    entry = tmp_path / "error.tcl"
    entry.write_text(script)
    dump = tmp_path / "native-input.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert error in proc.stderr
    assert not dump.exists()


def test_interactive_analysis_queries(tmp_path):
    entry = tmp_path / "analysis_queries.tcl"
    entry.write_text("""model basic -ndm 2 -ndf 2
node 5 0 0
node 7 1 0
node 9 2 0
fix 5 1 1
fix 7 0 1
fix 9 0 1
equalDOF 7 9 1
uniaxialMaterial Elastic 1 100
element truss 1 5 7 1 1
element truss 2 5 9 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 7 4 0}
if {[systemSize] ne {}} {error "unexpected system"}
if {[catch {testIter}] != 1 || [catch {nodeDOFs 7}] != -1} {error "unexpected analysis state"}
constraints Transformation
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-10 6
integrator LoadControl 1
analysis Static
if {[systemSize] != 0 || [testIter] != 0 || [llength [testNorm]] != 6} {
    error "invalid initial system state"
}
initialize
if {[systemSize] != 1 || [nodeDOFs 5] ne "-1 -1 " || [nodeDOFs 9] ne "-1 0 "} {
    error "invalid equation numbering"
}
if {[analyze 1] != 0 || [testIter] != 2} {error "invalid nonlinear solve"}
if {abs([lindex [testNorm] 0] - 4.0/150.0) > 1e-10 || [testNorm] ne [testNorms]} {
    error "invalid convergence history"
}
test RelativeNormUnbalance 1e-10 5
if {[testIter] != 0 || [llength [testNorm]] != 6} {error "invalid replaced convergence test"}
if {[analyze 1] != 0 || [testIter] != 1} {error "invalid relative convergence test"}
if {abs([lindex [testNorms] 0] - 4.0) > 1e-10 || abs([lindex [testNorms] 1]) > 1e-10} {
    error "missing raw initial relative residual"
}
wipeAnalysis
if {[systemSize] ne {} || [catch {testNorms}] != 1} {error "invalid wipeAnalysis state"}
""")
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            entry,
            "--output",
            tmp_path / "output",
        ],
        check=True,
    )
