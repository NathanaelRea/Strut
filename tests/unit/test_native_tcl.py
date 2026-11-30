"""Compare the native Tcl batch builder against the Python conversion path."""

import subprocess
import sys
import tkinter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import ROOT, assert_case_input_matches, staged_case
from solver_runner import find_solver
from tcl_to_strut import TclStrutBuilder


@pytest.mark.parametrize(
    "name",
    [
        "opensees_example_basic_truss",
        "opensees_source_legacy_example2",
        "opensees_source_verification_planar_truss_elastic",
        "opensees_source_verification_portal_frame_2d",
    ],
)
def test_native_batch_case_input(tmp_path, name):
    manifest = ROOT / "tests" / "validation" / name / "direct_tcl_case.json"
    entry = staged_case(manifest, tmp_path / "bundle")
    solver = find_solver(ROOT)
    dump = tmp_path / "native-input.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_unsupported_command_requests_fallback_even_if_caught(tmp_path):
    solver = find_solver(ROOT)
    entry = tmp_path / "unsupported.tcl"
    entry.write_text("catch {damageModel Kratzig 1 2 3} message\n")
    dump = tmp_path / "native-input.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert (
        proc.stderr
        == "native Tcl fallback: damageModel: unsupported damageModel Kratzig argument form\n"
    )
    assert not dump.exists()


def test_batch_ele_response_only_requests_fallback_when_invoked(tmp_path):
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
    assert proc.returncode == 78
    assert proc.stderr == "native Tcl fallback: eleResponse: unsupported command\n"


def test_native_registers_converter_commands(tmp_path):
    entry = tmp_path / "inventory.tcl"
    converter = TclStrutBuilder(entry, ROOT).interp
    builtin = tkinter.Tcl()
    commands = set(
        converter.splitlist(converter.call("::strut::_info_builtin", "commands"))
    )
    commands.difference_update(builtin.splitlist(builtin.call("info", "commands")))
    entry.write_text(
        "set missing {}\n"
        f"foreach command {{{' '.join(sorted(commands))}}} {{\n"
        "    if {[info commands $command] eq {}} {lappend missing $command}\n"
        "}\n"
        'if {$missing ne {}} {error "missing converter commands: $missing"}\n'
        "error {converter command inventory complete}\n"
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
    assert "converter command inventory complete" in proc.stderr, proc.stderr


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


@pytest.mark.parametrize(
    ("script", "error"),
    [
        ("missing_proc\n", 'invalid command name "missing_proc"'),
        ("model basic -ndm 2\nnode 1 0\n", "node expects tag and ndm coordinates"),
    ],
)
def test_script_errors_do_not_request_fallback(tmp_path, script, error):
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


def test_mixed_model_topology_case_input(tmp_path):
    entry = tmp_path / "topology.tcl"
    entry.write_text(
        """
model BasicBuilder -ndm 3
node 1 0 0 0 -mass 1 0 3 0 0 6
node 2 1 0 0
fixX 0 1 1 1 1 1 1 -tol 1e-10
geomTransf Linear 1 0 0 1
element elasticBeamColumn 1 1 2 2 10000 4000 0.5 0.3 0.5 1
rigidDiaphragm 3 1 2
timeSeries Linear 1
pattern Plain 1 1 { load 2 0 1 0 0 0 0 }
model basic -ndm 3 -ndf 3
node 3 1 0 1 -ndf 4 -mass 0 0 1 0
mass 3 0 4 0 0
fix 3 0 0 1 0
equalDOF 2 3 3
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 20 0
integrator LoadControl 0.25 1 0.25 0.25
analysis Static
analyze 4
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native-input.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    ("kind", "equivalent"),
    [("bar", "equalDOF 2 3 1 2"), ("beam", "rigidDiaphragm 3 2 3")],
)
def test_native_planar_rigid_link(tmp_path, kind, equivalent):
    # The Python converter supports these equivalent MPC commands.
    template = """
model basic -ndm 2
node 1 0 0
node 2 1 0
node 3 1 1
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 0.5 1
LINK_COMMAND
constraints Transformation
timeSeries Linear 1
pattern Plain 1 1 { load 2 0 1 0 }
integrator LoadControl 1
analysis Static
analyze 1
"""
    native = tmp_path / "native.tcl"
    native.write_text(template.replace("LINK_COMMAND", f"rigidLink {kind} 2 3"))
    oracle = tmp_path / "oracle.tcl"
    oracle.write_text(template.replace("LINK_COMMAND", equivalent))
    solver = find_solver(ROOT)
    dump = tmp_path / "native-input.txt"
    subprocess.run(
        [solver, "--input-tcl", native, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, oracle, dump)
