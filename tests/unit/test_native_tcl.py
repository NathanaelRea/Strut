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
    entry.write_text("catch {damageModel Kratzig 1 2 3} message\n")
    dump = tmp_path / "native-input.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert (
        proc.stderr
        == "native Tcl error: damageModel: unsupported damageModel Kratzig argument form\n"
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
