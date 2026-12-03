import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def _check_tcl(stderr):
    rows = re.findall(
        r"TIME\(sec\) Real: ([^ ]+)  CPU: ([^ ]+)   System: ([^\n]+)", stderr
    )
    assert len(rows) == 3
    elapsed = [float(row[0]) for row in rows]
    assert 0.06 <= elapsed[0]
    assert elapsed[1] >= elapsed[0] + 0.04
    assert 0.1 <= elapsed[2]
    assert re.fullmatch(r"\d(?:\.\d)?(?:e[+-]\d+)?|0\.0*\d", rows[2][0])
    counters = re.findall(
        r"PAGE FAULTS: (\d+) \(NO i/o: (\d+) YES i/o (\d+)\) "
        r"CONTEXT SWITCHES (\d+) \(Invol: (\d+) Voluntary (\d+)\) "
        r"Swapped: (\d+) Max Res Set Size: (\d+)",
        stderr,
    )
    assert len(counters) == 3
    for total, minor, major, switches, involuntary, voluntary, _, rss in counters:
        assert int(total) == int(minor) + int(major)
        assert int(switches) == int(involuntary) + int(voluntary)
        assert int(voluntary) >= 1
        assert int(rss) > 0


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_process_timer(tmp_path, mode):
    script = tmp_path / "timer.tcl"
    script.write_text("""
if {[stop ignored] ne ""} {error "stop returned a value"}
if {[start ignored] ne ""} {error "start returned a value"}
after 80
wipe
if {[stop ignored] ne ""} {error "stop returned a value"}
after 60
stop
if {![catch {setPrecision} reason] || $reason ne ""} {error "missing precision accepted"}
if {![catch {setPrecision broken} reason] || $reason eq ""} {error "invalid precision accepted"}
setPrecision 1 ignored
start
after 140
stop
""")
    for command in (
        [opensees_executable(), script],
        [find_solver(ROOT), mode, script, "--output", tmp_path / "native"],
    ):
        stderr = subprocess.run(
            command, cwd=tmp_path, check=True, text=True, capture_output=True
        ).stderr
        _check_tcl(stderr)


PYTHON_PROGRAM = """import contextlib, importlib, io, sys, time
ops = importlib.import_module(sys.argv[1])
stderr = io.StringIO()
with contextlib.redirect_stderr(stderr):
    assert ops.stop("ignored") is None
    assert ops.start("ignored") is None
    time.sleep(0.08)
    ops.wipe()
    assert ops.stop("ignored") is None
    time.sleep(0.06)
    ops.stop()
    for arguments in ((), ("broken",), (2.0,), (10**50,)):
        try:
            ops.setPrecision(*arguments)
        except ops.OpenSeesError:
            pass
        else:
            raise AssertionError("invalid precision accepted")
    assert ops.setPrecision(1, "ignored") is None
    ops.start()
    time.sleep(0.14)
    ops.stop()
print(stderr.getvalue(), end="")
"""


def _check_python(stdout):
    rows = re.findall(r"^TIME\(sec\) Real: ([^\n]+)$", stdout, re.MULTILINE)
    assert len(rows) == 4
    _, elapsed, repeated, restarted = map(float, rows)
    assert elapsed >= 0.07
    assert repeated >= elapsed + 0.05
    assert restarted >= 0.13
    assert len(rows[3].split(".")[1]) > 1


def test_python_process_timer():
    for module in ("openseespy.opensees", "strut.opensees"):
        stdout = subprocess.check_output(
            [sys.executable, "-c", PYTHON_PROGRAM, module], text=True
        )
        _check_python(stdout)
