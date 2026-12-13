import os
import subprocess
import sys
from itertools import count
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import SkipTest, TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import requires_solver

from serve import find_strut
from strut_gui.domain import Analyze, Log, Progress, RunEvent
from strut_gui.engine.monitor import AnalysisTrace
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI, _RunReader
from strut_gui.engine.strut_py import StrutPython, find_python


def check_monitor(tmp_path, suffix):
    if suffix == "tcl":
        try:
            probe = StrutCLI(find_strut())
        except SystemExit as exc:
            raise SkipTest(str(exc))
    else:
        if not (
            Path(__file__).resolve().parents[2] / "src/python/strut/_native.so"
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

    @requires_solver
    def test_tcl_monitor(self):
        check_monitor(self.path, "tcl")

    @requires_solver
    def test_python_monitor(self):
        check_monitor(self.path, "py")

    @requires_solver
    def test_commits_before_batch_failure(self):
        check_partial(self.path)

    def test_old_analyze_event_omits_monitor(self):
        check_legacy()

    def test_trace_waits_for_full_rows_and_keeps_all_call_steps(self):
        path = self.path / "steps.tsv"
        trace = AnalysisTrace(path)
        trace.begin_call()
        assert trace.read_delta() == []
        path.write_text("1\t0.1\t2\t1e-6,nan\t1:2,")
        assert trace.read_delta() == []
        with path.open("a") as stream:
            stream.write("1:3,2:7\n2\t0.2\t3\t\t")
        assert trace.read_delta() == [
            (
                {
                    "step": 1,
                    "time": 0.1,
                    "iterations": 2,
                    "norms": [1e-6, None],
                    "rc": 0,
                },
                {0: 5, 1: 7},
            )
        ]
        assert trace.read_delta() == []
        with path.open("a") as stream:
            stream.write("2:-1\n")
        assert [row["step"] for row, _ in trace.read_delta()] == [2]
        assert [row["step"] for row, _ in trace.read_call()] == [1, 2]
        trace.begin_call()
        with path.open("a") as stream:
            stream.write("1\t0.3\t0\t\t\n")
        assert [row["step"] for row, _ in trace.read_call()] == [1]

    def test_live_monitor_deltas_and_authoritative_analyze(self):
        path = self.path / "steps.tsv"
        events = []
        reader = _RunReader(None, self.path, None, events.append, False, None)
        reader.analysis_trace = AnalysisTrace(path)
        start = {
            "kind": "analyze-start",
            "commandHex": b"analyze 4 0.1".hex(),
            "steps": 4,
            "time": 0,
            "excitationAxes": {"10": 0, "20": 0, "30": 1},
            "loadFactors": {"10": 0, "20": 1, "30": 2},
        }
        end = {
            "kind": "analyze",
            "rc": -3,
            "time": 0.3,
            "loadFactors": {"10": 4, "20": 5, "30": 10},
            "convergence": {"iterations": 8, "norms": [0.01]},
        }
        with patch("strut_gui.engine.strut_cli.monotonic", side_effect=count(1)):
            reader.event(start)
            path.write_text("1\t0.1\t2\t0.002,0\t1:1,1:2,2:8\n")
            reader.progress()
            reader.progress()
            with path.open("a") as stream:
                stream.write("2\t0.2\t3\t0.001,0\t1:2,1:3,2:9\n")
            reader.progress()
            deltas = [event for event in events if isinstance(event, Progress)]
            assert [event.step for event in deltas] == [1, 2]
            for step, (delta, values) in enumerate(zip(deltas, [(3, 8), (5, 9)]), 1):
                assert delta.call == 1
                assert [row["step"] for row in delta.monitor["steps"]] == [step]
                assert delta.monitor["motions"] == [
                    {"axis": axis, "times": [delta.time], "values": [value]}
                    for axis, value in enumerate(values)
                ]
                assert delta.monitor["motion"] == delta.monitor["motions"][0]
                assert delta.monitor["patternMotions"] == [
                    {"tag": 30, **delta.monitor["motions"][1]}
                ]
                assert RunEvent(1, 0, delta).to_json()["monitor"] == delta.monitor
            with path.open("a") as stream:
                stream.write("3\t0.3\t4\t0.0001,0\t1:4,1:5,2:10\n")
            with patch(
                "strut_gui.engine.strut_cli.monotonic", return_value=reader.reported_at
            ):
                reader.event(end)
            assert [event for event in events if isinstance(event, Progress)] == deltas
            reader.event({**start, "steps": 1, "time": 0.3})
            with path.open("a") as stream:
                stream.write("1\t0.4\t3\t0.001,0\t1:5,1:6,2:11\n")
            reader.event({**end, "rc": 0, "time": 0.4})

        final, next_call = [event for event in events if isinstance(event, Analyze)]
        assert final.rc == -3
        assert final.monitor["iterations"] == 8
        assert [row["step"] for row in final.monitor["steps"]] == [1, 2, 3]
        assert [row["rc"] for row in final.monitor["steps"]] == [0, 0, 0]
        assert final.monitor["motions"] == [
            {"axis": 0, "times": [0, 0.1, 0.2, 0.3], "values": [1, 3, 5, 9]},
            {"axis": 1, "times": [0, 0.1, 0.2, 0.3], "values": [2, 8, 9, 10]},
        ]
        assert final.monitor["motion"] == final.monitor["motions"][0]
        assert final.monitor["patternMotions"] == [
            {"tag": 10, "axis": 0, "times": [0, 0.3], "values": [0, 4]},
            {"tag": 20, "axis": 0, "times": [0, 0.3], "values": [1, 5]},
            {"tag": 30, **final.monitor["motions"][1]},
        ]
        assert final.monitor["patternMotions"] == [
            {"tag": 10, "axis": 0, "times": [0, 0.3], "values": [0, 4]},
            {"tag": 20, "axis": 0, "times": [0, 0.3], "values": [1, 5]},
            {"tag": 30, **final.monitor["motions"][1]},
        ]
        assert next_call.call == 2
        assert [row["step"] for row in next_call.monitor["steps"]] == [1]

    def test_old_progress_event_omits_monitor(self):
        assert "monitor" not in RunEvent(1, 0, Progress(1, 1, 2, 0.1, 1, 2)).to_json()
