import os
import subprocess
import sys
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import SkipTest, TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import find_strut
from strut_gui.domain import Analyze, Log, RunEvent
from strut_gui.engine.monitor import AnalysisTrace
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI
from strut_gui.engine.strut_py import StrutPython, find_python


def check_monitor(tmp_path, suffix):
    if suffix == "tcl":
        try:
            probe = StrutCLI(find_strut())
        except SystemExit as exc:
            raise SkipTest(str(exc))
    else:
        if not (
            Path(__file__).resolve().parents[3] / "src/python/strut/_native.so"
        ).exists():
            raise SkipTest("Build the local Python shim to test its step trace")
        binary = find_python(sys.executable)
        probe = StrutPython(binary)

    commands = [
        ("wipe",),
        ("model", "basic", "-ndm", 2, "-ndf", 2),
        ("node", 1, 0, 0),
        ("node", 2, 1, 0),
        ("fix", 1, 1, 1),
        ("fix", 2, 0, 1),
        ("mass", 2, 2, 0),
        ("uniaxialMaterial", "Elastic", 1, 100),
        ("element", "truss", 1, 1, 2, 1, 1),
        ("timeSeries", "Path", 1, "-dt", 0.1, "-factor", 2, "-values", 0, 1, 4, 0),
        ("pattern", "UniformExcitation", 1, 1, "-accel", 1, "-fact", 3),
        ("constraints", "Plain"),
        ("numberer", "Plain"),
        ("system", "BandGeneral"),
        ("algorithm", "Newton"),
        ("test", "NormDispIncr", 1e-12, 1),
        ("integrator", "Newmark", 0.5, 0.25),
        ("analysis", "Transient"),
        ("analyze", 1, 0.1),
        ("algorithm", "ModifiedNewton"),
        ("test", "NormDispIncr", 1e-9, 8),
        ("analyze", 1, 0.1),
        ("analyze", 2, 0.05),
        ("test", "FixedNumIter", 2),
        ("analyze", 1, 0.05),
    ]
    script = tmp_path / f"monitor.{suffix}"
    if suffix == "py":
        source = ["import openseespy.opensees as ops"] + [
            f"ops.{command}({', '.join(map(repr, args))})"
            for command, *args in commands
        ]
    else:
        source = [
            " ".join(map(str, args))
            if args[0] != "timeSeries"
            else " ".join(map(str, args[:-4])) + " {0 1 4 0}"
            for args in commands
        ]
    script.write_text("\n".join(source))
    output = tmp_path / "output"
    output.mkdir()
    events = []
    assert ProbeEngine(probe).run(script, output, events.append, Event(), 1, {}) == 0, [
        event.text for event in events if isinstance(event, Log)
    ]
    failed, retry, batch, fixed = [
        event for event in events if isinstance(event, Analyze)
    ]
    assert failed.rc != 0
    assert failed.time == 0
    assert failed.monitor["algorithm"] == "Newton"
    assert failed.monitor["test"] == "NormDispIncr"
    assert failed.monitor["tolerance"] == 1e-12
    assert failed.monitor["iterations"] > 0
    assert failed.monitor["norms"][0] > 0
    assert failed.monitor["steps"][0]["rc"] == failed.rc
    assert retry.rc == 0
    assert retry.monitor["algorithm"] == "ModifiedNewton"
    assert retry.monitor["tolerance"] == 1e-9
    assert retry.monitor["iterations"] > 0
    assert retry.monitor["motion"] == {"axis": 0, "times": [0, 0.1], "values": [0, 6]}
    steps = batch.monitor["steps"]
    assert [row["step"] for row in steps] == [1, 2]
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip([row["time"] for row in steps], [0.15, 0.2], strict=True)
    )
    assert all(row["iterations"] > 0 and len(row["norms"]) == 8 for row in steps)
    assert steps[-1]["iterations"] == batch.monitor["iterations"]
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip(steps[-1]["norms"], batch.monitor["norms"], strict=True)
    )
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip(batch.monitor["motion"]["times"], [0.1, 0.15, 0.2], strict=True)
    )
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip(batch.monitor["motion"]["values"], [6, 15, 24], strict=True)
    )
    assert fixed.monitor["test"] == "FixedNumIter"
    assert fixed.monitor["iterations"] == 2
    assert "tolerance" not in fixed.monitor
    assert RunEvent(1, 0, retry).to_json()["monitor"] == retry.monitor


def check_legacy():
    assert "monitor" not in RunEvent(1, 0, Analyze(1, "analyze 1", 0, 1.0, 1)).to_json()


def check_partial(tmp_path):
    try:
        binary = find_strut()
    except SystemExit as exc:
        raise SkipTest(str(exc))
    script = tmp_path / "trace.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
mass 2 2 0
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
timeSeries Path 1 -dt 0.1 -factor 2 -values {0 0 1 2 0}
pattern UniformExcitation 1 1 -accel 1 -fact 3
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-12 1
integrator Newmark 0.5 0.25
analysis Transient
puts [list [analyze 2 0.1] [getTime] [nodeDisp 2 1]]
test NormDispIncr 1e-9 8
puts [list [analyze 2 0.1] [getTime] [nodeDisp 2 1]]
"""
    )
    path = tmp_path / "steps.tsv"
    env = os.environ.copy()
    env.pop("STRUT_ANALYSIS_TRACE", None)
    command = [binary, "--interactive-tcl", str(script), "--output", str(tmp_path)]
    plain = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    assert not path.exists()
    env["STRUT_ANALYSIS_TRACE"] = str(path)
    traced = subprocess.run(
        command, env=env, check=True, capture_output=True, text=True
    )
    assert traced.stdout == plain.stdout
    results = [line.split() for line in traced.stdout.splitlines() if line.strip()]
    assert [int(row[0]) for row in results] == [-3, 0]
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip([float(row[1]) for row in results], [0.1, 0.3], strict=True)
    )
    lines = path.read_text().splitlines(keepends=True)
    assert len(lines) == 3
    path.write_text(lines[0])
    trace = AnalysisTrace(path)
    first = trace.read_call()
    assert [(row["step"], row["iterations"], row["rc"]) for row, _ in first] == [
        (1, 1, 0)
    ]
    with path.open("a") as stream:
        stream.writelines(lines[1:])
    retry = trace.read_call()
    assert [row["step"] for row, _ in retry] == [1, 2]
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip([row["time"] for row, _ in retry], [0.2, 0.3], strict=True)
    )
    assert all(
        isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
        for a, b in zip([factors[0] for _, factors in retry], [6, 12], strict=True)
    )
    assert all(len(row["norms"]) == 8 for row, _ in retry)
    assert trace.read_call() == []


class AnalysisMonitorTest(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))

    def test_tcl_monitor(self):
        check_monitor(self.path, "tcl")

    def test_python_monitor(self):
        check_monitor(self.path, "py")

    def test_commits_before_batch_failure(self):
        check_partial(self.path)

    def test_old_analyze_event_omits_monitor(self):
        check_legacy()
