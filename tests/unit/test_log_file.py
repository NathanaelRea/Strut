from pathlib import Path
import subprocess
import sys

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_log_file_tcl(tmp_path, mode):
    path = tmp_path / "diagnostics.log"
    test = tmp_path / "logger.tcl"
    test.write_text(f"""logFile {{{path}}} -noEcho
puts -nonewline "hidden"
puts "-message"
if {{[catch {{setPrecision}}] != 1}} {{error "missing precision accepted"}}
wipe
puts "after-wipe"
logFile {{{path}}} -append
puts "echoed-message"
""")

    def run(command):
        path.write_text("discard\n")
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        assert "echoed-message" in process.stderr
        assert "hidden" not in process.stderr
        return path.read_text()

    expected = run([opensees_executable(), test])
    assert (
        expected
        == "hidden-message\nWARNING setPrecision precision? - no precision value supplied\nafter-wipe\nechoed-message\n"
    )
    assert (
        run([find_solver(ROOT), mode, test, "--output", tmp_path / "native"])
        == expected
    )


def test_log_file_python(tmp_path):
    script = """import importlib,sys
ops = importlib.import_module(sys.argv[1])
ops.logFile(sys.argv[2], '-noEcho')
try:
    ops.setPrecision()
except ops.OpenSeesError as exc:
    print(str(exc))
ops.wipe()
ops.logFile(sys.argv[2], '-append')
try:
    ops.setPrecision('invalid')
except ops.OpenSeesError as exc:
    print(str(exc))
"""

    def run(module):
        path = tmp_path / (module + ".log")
        path.write_text("discard\n")
        result = subprocess.run(
            [sys.executable, "-c", script, module, path],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "no precision value" not in result.stderr
        assert "error reading precision" in result.stderr
        return result.stdout.splitlines(), path.read_text()

    expected = run("openseespy.opensees")
    assert expected[0] == ["See log file", "See stderr output"]
    assert run("strut.opensees") == expected
