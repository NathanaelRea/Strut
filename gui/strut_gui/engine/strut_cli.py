"""Drive Strut through its public Tcl CLI."""

import json
import math
import os
import re
import shutil
import stat
import subprocess
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import islice
from math import cos, dist, fsum, radians, sin
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from sys import byteorder
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event
from time import monotonic

from ..domain import (
    BEAMS,
    TRUSSES,
    Analyze,
    AnalyzeStart,
    CaptureLayouts,
    CaptureMetadata,
    CaptureRow,
    CaptureStopped,
    Element,
    FieldLayout,
    Fixity,
    Frame,
    Geometry,
    InspectError,
    Log,
    Model,
    ModelDetails,
    Progress,
    TclError,
    section_profile_key,
)
from ..tuning import (
    CHILD_SELECT_S,
    CHILD_TERMINATE_GRACE_S,
    COUPON_TIMEOUT_S,
    MODAL_AVAILABLE_FLOOR_KIB,
    MODAL_MEMORY_CHECK_S,
    MODAL_RSS_FLOOR_KIB,
)
from .monitor import AnalysisTrace, analysis_monitor

PROBE = Path(__file__).with_name("probe.tcl")
FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def tcl_string(path):
    # Hex keeps arbitrary filenames out of Tcl syntax.
    return f"[encoding convertfrom utf-8 [binary decode hex {os.fsencode(path).hex()}]]"


# Independent zero-rate cyclic tests run in a separate Strut process.
_COUPON_COUNTS = {
    "Steel01": (3, 7),
    "Steel02": (3, 6, 10, 11),
    "Concrete01": (4,),
    "Concrete02": (7,),
    "Hysteretic": (12, 13, 16, 17),
}


def _coupon_definition(fields):
    """Only re-emit supported, finite numeric arguments. Never execute model text."""
    if (
        not fields
        or fields[0] not in _COUPON_COUNTS
        or len(fields) - 1 not in _COUPON_COUNTS[fields[0]]
    ):
        return None
    try:
        params = tuple(map(float, fields[1:]))
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, params)) or not params[1]:
        return None
    return (fields[0], *params)


def _coupon_strains(recipe):
    kind, a, b = recipe[:3]
    if kind == "Hysteretic":
        positive, negative, _ = _hysteretic_parameters(recipe)
        e = positive[0][0]
        targets = [
            strain
            for pair in zip(positive, negative, strict=True)
            for strain, _ in pair
        ]
        targets.append(0)
    elif kind.startswith("Steel"):
        e = abs(a / b)
        targets = [e, -e, 2 * e, -2 * e, 4 * e, -4 * e, 0]
    else:
        e = abs(b)
        targets = [-e / 2, 0, -e, 0, -abs(recipe[4]), 0]
    if not e or not all(math.isfinite(v) for v in targets):
        return []
    points = [0.0]
    for end in targets:
        start = points[-1]
        points.extend(start + (end - start) * i / 24 for i in range(1, 25))
    return points if all(map(math.isfinite, points)) else []


def _hysteretic_parameters(recipe):
    params = recipe[1:]
    side = 6 if len(params) >= 16 else 4
    positive = list(zip(params[1:side:2], params[:side:2], strict=True))
    negative = list(
        zip(params[side + 1 : 2 * side : 2], params[side : 2 * side : 2], strict=True)
    )
    return positive, negative, params[2 * side :]


@lru_cache(maxsize=8)
def _coupon_cycles(binary, recipes):
    # Each batch runs in a separate, time-bounded child.
    script = ["model TestUniaxial 1"]
    paths = {}
    for tag, recipe in enumerate(recipes, 1):
        points = _coupon_strains(recipe)
        if not points:
            continue
        paths[tag] = points
        args = " ".join(map(str, recipe[1:]))
        path = " ".join(map(str, points))
        script += [
            "catch {",
            f"uniaxialMaterial {recipe[0]} {tag} {args}",
            f"uniaxialTest {tag}",
            "set curve {}",
            f"foreach e {{{path}}} {{",
            "strainUniaxialTest $e",
            "lappend curve [stressUniaxialTest]",
            "}",
            f'puts "{tag} $curve"',
            "}",
        ]
    if not paths:
        return {}
    try:
        with TemporaryDirectory(prefix="strut-coupon-") as directory:
            source = Path(directory) / "cycle.tcl"
            source.write_text("\n".join(script) + "\n")
            proc = subprocess.run(
                [binary, "--interactive-tcl", str(source), "--output", directory],
                cwd=directory,
                env={**os.environ, "STRUT_BACKEND": "cpu"},
                capture_output=True,
                text=True,
                check=True,
                timeout=COUPON_TIMEOUT_S,
            )
        values = {tag: [] for tag in paths}
        for row in proc.stdout.splitlines():
            tag, *stress = row.split()
            values[int(tag)].extend(map(float, stress))
        return {
            recipes[i - 1]: list(zip(points, values[i], strict=True))
            for i, points in paths.items()
            if len(values[i]) == len(points) and all(map(math.isfinite, values[i]))
        }
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return {}


def _tested_properties(binary, properties):
    materials = properties["materials"]
    recipes = [_coupon_definition(m.get("_testArgs")) for m in materials]
    unique = tuple(dict.fromkeys(r for r in recipes if r))
    results = {}
    if binary:
        for start in range(0, len(unique), 64):
            results.update(_coupon_cycles(binary, unique[start : start + 64]))
    rows = []
    for m, r in zip(materials, recipes, strict=True):
        row = dict(m)
        row.pop("_testArgs", None)
        if r in results:
            row["cyclicTest"] = results[r]
        rows.append(row)
    return {**properties, "materials": rows}


class StrutCLI:
    name = "strut"
    supports_analysis_trace = True

    def __init__(self, binary="strut"):
        # Runs use their own working directory, so a relative path must not move.
        self.binary = str(Path(binary).resolve()) if os.sep in binary else binary
        self._version = None

    def version(self):
        if self._version is None:
            result = subprocess.run(
                [self.binary, "--version"], capture_output=True, text=True, check=True
            )
            self._version = result.stdout.strip()
        return self._version

    def launch(self, script, workdir, inspect, count, capture):
        probe = workdir / "__gui_probe.tcl"
        probe.write_text(
            "namespace eval ::strut_gui {}\n"
            f"set ::strut_gui::script {tcl_string(script)}\n"
            f"set ::strut_gui::workdir {tcl_string(workdir)}\n"
            f"set ::strut_gui::inspect {int(inspect)}\n"
            f"set ::strut_gui::modeCount {count}\n"
            f"set ::strut_gui::legacyReactions {int(bool(capture))}\n"
            + PROBE.read_text()
        )
        return [
            self.binary,
            "--interactive-tcl",
            str(probe),
            "--output",
            str(workdir),
        ], workdir

    def estimate_steps(self, script):
        return literal_steps(script.read_text(errors="replace"))

    def participation(self, workdir):
        path = workdir / "__gui_modal.txt"
        if not path.is_file():
            return {}
        result = {}
        for section in path.read_text().split("\n* "):
            number = section.partition(".")[0]
            if number not in {"9", "10"}:
                continue
            directions = []
            for line in section.splitlines()[1:]:
                if line.startswith("#") and "MODE" in line.split():
                    directions = line.split()[2:]
                elif directions and line.strip() and not line.startswith("#"):
                    index, *values = line.split()
                    key = (
                        "participationMassRatios"
                        if number == "9"
                        else "cumulativeParticipationMassRatios"
                    )
                    ratios = {
                        direction: value
                        for direction, value in zip(directions, map(float, values))
                        if math.isfinite(value)
                    }
                    if ratios:
                        result.setdefault(int(index), {})[key] = ratios
        return result


def modal_memory_low(pid):
    """Leave headroom if a large eigensolve falls back to dense assembly on Linux."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        resident = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
        if not resident or int(resident[1]) < MODAL_RSS_FLOOR_KIB:
            return False
        memory = Path("/proc/meminfo").read_text()
        available = re.search(r"^MemAvailable:\s+(\d+)", memory, re.MULTILINE)
        return bool(available and int(available[1]) < MODAL_AVAILABLE_FLOOR_KIB)
    except OSError:
        return False


class ProbeEngine:
    """Run a language probe using the shared recorder and model protocol."""

    def __init__(self, probe, observe=None):
        self.probe = probe
        self.name = probe.name
        self.binary = probe.binary
        self.observe = observe

    def version(self):
        return self.probe.version()

    def estimate_steps(self, script):
        return self.probe.estimate_steps(script)

    def model_properties(self, model):
        binary = self.binary if isinstance(self.probe, StrutCLI) else None
        return _tested_properties(binary, model.properties)

    def inspection_signature(self):
        return adapter_signature(self)

    def inspection_inputs(self, script):
        return literal_inputs(script)

    def revalidate_inspection(self, files):
        return dependency_signature(files)

    def inspect(self, script, count=0, cancel=None):
        model = None
        logs = []
        diagnostic = None

        def collect(event):
            nonlocal model, diagnostic
            if isinstance(event, Model):
                model = event.details
            elif isinstance(event, TclError):
                diagnostic = event
            elif isinstance(event, Log):
                logs.append(event.text)

        with TemporaryDirectory(prefix="strut-gui-inspect-") as directory:
            workdir = Path(directory)
            code = self._execute(
                script,
                workdir,
                collect,
                cancel or Event(),
                None,
                inspect=True,
                count=count,
            )
            if count and code == -9:
                raise ValueError(
                    "The operating system stopped the modal solver. Check available memory before retrying."
                )
            if code or model is None:
                if diagnostic is not None:
                    raise InspectError(diagnostic, "\n".join(logs))
                raise ValueError("\n".join(logs) or "The script did not create a model")
            participation = self.probe.participation(workdir) if count else {}
            for index in range(1, count + 1):
                path = workdir / f"__gui_mode_{index}.txt"
                if not path.is_file():
                    raise ValueError(
                        "\n".join(logs) or "The engine did not write mode shapes"
                    )
                with path.open() as stream:
                    eigenvalue = float(next(stream))
                    if not math.isfinite(eigenvalue) or eigenvalue <= 0:
                        raise ValueError(
                            f"The engine returned eigenvalue {eigenvalue} for mode {index}"
                        )
                    values = (float(value) for line in stream for value in line.split())
                    try:
                        model.shapes[index] = pack_vectors(values, model.geometry)
                    except ValueError as exc:
                        raise ValueError(f"Invalid mode shape {index}: {exc}") from exc
                frequency = math.sqrt(eigenvalue) / math.tau
                model.modes.append(
                    {
                        "index": index,
                        "eigenvalue": eigenvalue,
                        "period": 1 / frequency,
                        "frequency": frequency,
                        **participation.get(index, {}),
                    }
                )
        return model

    def layouts(self, model, capture):
        return [rec.layout for rec in recorder_layouts(model, capture)]

    def run(self, script, workdir, emit, cancel, threads, capture):
        return self._execute(
            script, workdir, emit, cancel, threads, inspect=False, capture=capture
        )

    def _execute(
        self, script, workdir, emit, cancel, threads, *, inspect, count=0, capture=None
    ):
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if inspect and not count:
            env["STRUT_BACKEND"] = "cpu"
        if threads is not None:
            env["STRUT_THREADS"] = str(threads)
        args, cwd = self.probe.launch(script, workdir, inspect, count, capture)
        with ExitStack() as stack:
            trace = None
            if not inspect and getattr(self.probe, "supports_analysis_trace", False):
                stream = stack.enter_context(
                    NamedTemporaryFile(prefix="strut-analysis-")
                )
                env["STRUT_ANALYSIS_TRACE"] = stream.name
                trace = AnalysisTrace(stream.name)
            selector = stack.enter_context(DefaultSelector())
            process = stack.enter_context(
                subprocess.Popen(
                    args,
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
            )
            reader = _RunReader(script, workdir, selector, emit, inspect, capture or {})
            reader.analysis_trace = trace
            reader.register(process.stdout.fileno(), "stdout")
            reader.register(process.stderr.fileno(), "stderr")
            next_memory_check = 0.0
            try:
                while reader.has_process_streams or process.poll() is None:
                    if count and monotonic() >= next_memory_check:
                        next_memory_check = monotonic() + MODAL_MEMORY_CHECK_S
                        if modal_memory_low(process.pid):
                            raise ValueError(
                                "Mode computation stopped with less than 2 GiB of available memory. "
                                "Close other applications or use a smaller model."
                            )
                    if cancel.is_set() and process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=CHILD_TERMINATE_GRACE_S)
                        except subprocess.TimeoutExpired:
                            process.kill()
                    for key, _ in selector.select(CHILD_SELECT_S):
                        if key.fd in reader.streams:
                            reader.read(key.fd)
                    reader.progress()
                reader.close_recorder()
                return process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                reader.close_recorder(drain=False)
                if self.observe and reader.observed:
                    self.observe(
                        script,
                        reader.observed,
                        complete=process.returncode == 0,
                        inspect=inspect,
                    )


class _RunReader:
    """Drain pipe chunks as they arrive and publish progress on a timer."""

    def __init__(self, script, workdir, selector, emit, inspect, capture):
        self.script = script
        self.capture = capture
        self.capture_fds = {}
        self.capture_rows = {}
        self.fiber_rows = {}

        self.observed = []
        self.displacement = False
        self.workdir = workdir
        self.selector = selector
        self.emit = emit
        self.inspect = inspect
        self.streams = {}
        self.recorder = None
        self.reaction_path = None
        self.reaction_stream = None
        self.geometry = None
        self.details = None
        self.frames = self.call = self.step = self.reported_step = 0
        self.active = None
        self.analysis_start = None
        self.analysis_trace = None
        self.started = self.reported_at = self.time = 0.0

    @property
    def has_process_streams(self):
        return any(
            stream in ("stdout", "stderr") for stream, _ in self.streams.values()
        )

    def register(self, fd, stream):
        os.set_blocking(fd, False)
        self.streams[fd] = stream, bytearray()
        self.selector.register(fd, EVENT_READ)

    def unregister(self, fd):
        self.selector.unregister(fd)
        del self.streams[fd]

    def read(self, fd):
        stream, pending = self.streams[fd]
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return False
        if not chunk:
            self.unregister(fd)
            if pending and not isinstance(stream, Recorder):
                self.line(stream, pending)
            return False
        parts = chunk.split(b"\n")
        if isinstance(stream, Recorder) and stream.fiber:
            self.read_fiber_chunks(stream, pending, parts)
            return True
        if len(parts) == 1:
            pending.extend(chunk)
        else:
            pending.extend(parts[0])
            self.line(stream, pending)
            for line in parts[1:-1]:
                self.line(stream, line)
            pending[:] = parts[-1]
        return True

    def close_recorder(self, *, drain=True):
        if self.recorder is None:
            return
        if drain:
            while self.read(self.recorder):
                pass
        for fd in self.capture_fds.values():
            if drain:
                while self.read(fd):
                    pass
            self.unregister(fd)
            os.close(fd)
        self.capture_fds.clear()
        self.capture_rows.clear()
        self.fiber_rows.clear()
        self.unregister(self.recorder)
        os.close(self.recorder)
        self.recorder = None
        if self.reaction_stream is not None:
            self.reaction_stream.close()
            self.reaction_stream = None
        if drain and self.reaction_path is not None:
            self.reaction_path.unlink(missing_ok=True)

    def line(self, stream, line):
        if stream != "stderr" and line.startswith(b"@@gui "):
            self.event(json.loads(line[6:]))
        elif stream == "recorder":
            self.frame(line)
        elif isinstance(stream, Recorder):
            self.capture_row(stream, line)
        else:
            # The launcher keeps progress off CLI stdout. The GUI treats
            # stderr as a failure diagnostic, so relay setup as normal log text.
            if stream == "stderr" and line.startswith(
                (
                    b"Compiling Strut GPU backend ",
                    b"Calibrating Strut GPU ",
                    b"Strut GPU selected ",
                    b"gpu_guard: VRAM ",
                )
            ):
                stream = "stdout"
            self.emit(Log(stream, line.decode(errors="replace").rstrip("\r")))

    def event(self, data):
        match data["kind"]:
            case "dependencies":
                self.observed.extend(data["edges"] or [None])
            case "source":

                def decode(key):
                    return bytes.fromhex(data[key]).decode()

                self.observed.append([decode("parent"), decode("target"), data["line"]])
            case "error":

                def decode(key):
                    value = data.get(key)
                    return bytes.fromhex(value).decode() if value is not None else None

                self.emit(
                    TclError(
                        decode("messageHex"),
                        decode("traceHex"),
                        decode("fileHex"),
                        data["line"],
                        data.get("frames"),
                    )
                )
            case "model":
                self.close_recorder()
                details = read_model(self.workdir, data)
                read_sidecar(self.script, details)
                self.geometry = details.geometry
                self.details = details
                self.reaction_path = (
                    self.workdir / f"__gui_reaction_{data['domain']}.out"
                )
                self.frames = 0
                self.emit(Model(self.geometry, details=details))
                if not self.inspect:
                    path = self.workdir / f"__gui_disp_{data['domain']}.pipe"
                    os.mkfifo(path, 0o600)
                    # Holding a write descriptor keeps the read side alive across opens.
                    self.recorder = os.open(path, os.O_RDWR | os.O_NONBLOCK)
                    self.register(self.recorder, "recorder")
                    # Strut disallows Tcl writes to a registered recorder path.
                    commands = []
                    specifications = []
                    recorders = recorder_layouts(details, self.capture)
                    self.emit(CaptureLayouts([rec.layout for rec in recorders]))
                    self.displacement = False
                    for index, rec in enumerate(recorders):
                        if rec.layout.id == "nodeDisplacement":
                            self.displacement = True
                            continue
                        fifo = (
                            self.workdir
                            / f"__gui_capture_{data['domain']}_{index}.pipe"
                        )
                        os.mkfifo(fifo, 0o600)
                        fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
                        self.capture_fds[rec.layout.id] = fd
                        self.capture_rows[rec.layout.id] = 0
                        if rec.fiber:
                            self.fiber_rows[rec.layout.id] = FiberRow()
                        self.register(fd, rec)
                        commands.append(rec.command(fifo))
                        specifications.append(rec.arguments(fifo))
                    (self.workdir / f"__gui_capture_{data['domain']}.tcl").write_text(
                        "\n".join(commands)
                    )
                    (self.workdir / f"__gui_capture_{data['domain']}.json").write_text(
                        json.dumps(specifications)
                    )
                    os.link(path, self.workdir / f"__gui_events_{data['domain']}.pipe")
            case "analyze-start":
                if data.get("resetReaction") and self.reaction_stream is not None:
                    self.reaction_stream.close()
                    self.reaction_stream = None
                self.call += 1
                if self.geometry is not None:
                    path = self.workdir / f"__gui_definitions_{data['definitions']}.txt"
                    definitions = read_definitions(
                        path.read_text(), self.details.nodes, self.details.elements
                    )
                    definitions.update(
                        memberLoadStartFactors=data.get("loadFactors", {}),
                        memberLoadStartTime=data.get("time"),
                    )
                    self.emit(CaptureMetadata(definitions))
                self.active = AnalyzeStart(
                    self.call, bytes.fromhex(data["commandHex"]).decode(), data["steps"]
                )
                self.analysis_start = data
                if self.analysis_trace:
                    self.analysis_trace.begin_call()
                self.started = monotonic()
                self.step = self.reported_step = 0
                self.emit(self.active)
            case "analyze":
                if self.active is not None:
                    # Every recorder write precedes the analyze-leave marker.
                    # Drain the recorder FIFOs before checking the stage boundary.
                    if self.recorder is not None:
                        while self.read(self.recorder):
                            pass
                    for field, fd in self.capture_fds.items():
                        while self.read(fd):
                            pass
                        observed = self.capture_rows[field]
                        if observed is not None and observed != self.frames:
                            self.capture_rows[field] = None
                            self.emit(
                                CaptureStopped(
                                    field,
                                    f"Expected {self.frames} committed rows, received {observed}",
                                )
                            )
                    self.progress()
                    self.emit(
                        CaptureMetadata(
                            {
                                "memberLoadFactors": data.get("loadFactors", {}),
                                "memberLoadTime": data["time"],
                            }
                        )
                    )
                    self.emit(
                        Analyze(
                            self.call,
                            self.active.command,
                            data["rc"],
                            data["time"],
                            self.frames,
                            data.get("loadFactors", {}),
                            analysis_monitor(
                                self.analysis_start,
                                data,
                                self.step,
                                self.analysis_trace.read_call()
                                if self.analysis_trace
                                else (),
                            ),
                        )
                    )
                    self.active = None
                    self.analysis_start = None
                    if self.recorder is not None:
                        (self.workdir / f"__gui_stage_{data['call']}.ack").touch()

    def frame(self, line):
        fields = line.split()
        try:
            if not fields:
                raise ValueError("Empty recorder row")
            time = float(fields[0])
            if not math.isfinite(time):
                raise ValueError(f"Non-finite time {time}")
            values = pack_vectors(map(float, fields[1:]), self.geometry)
        except ValueError as exc:
            raise ValueError(
                f"Invalid displacement recorder row {self.frames + 1}: {exc}"
            ) from exc
        self.time = time
        self.emit(Frame(self.time, values, self.reaction(time)))
        if self.displacement:
            self.emit(CaptureRow("nodeDisplacement", self.frames, self.time, values))
        self.frames += 1
        self.step += 1

    def read_fiber_chunks(self, rec, pending, parts):
        key = rec.layout.id
        if self.capture_rows[key] is None:
            return
        row = self.fiber_rows[key]
        started = monotonic()
        try:
            for index, part in enumerate(parts):
                if pending:
                    pending.extend(part)
                    part = pending
                if index == len(parts) - 1:
                    # The final token may continue in the next pipe chunk.
                    split = max(part.rfind(b" "), part.rfind(b"\t")) + 1
                    row.push(part[:split].split())
                    pending[:] = part[split:]
                else:
                    row.push(part.split())
                    pending.clear()
                    row.parse_ms += (monotonic() - started) * 1000
                    width, time, values, elapsed = row.take()
                    self.commit_capture(rec, width, time, values, elapsed)
                    started = monotonic()
                    if self.capture_rows[key] is None:
                        return
            row.parse_ms += (monotonic() - started) * 1000
        except (OverflowError, ValueError):
            self.stop_capture(key, "Invalid fibre recorder row")

    def stop_capture(self, key, reason):
        self.capture_rows[key] = None
        self.emit(CaptureStopped(key, reason))

    def capture_row(self, rec, line):
        started = monotonic()
        key = rec.layout.id
        if self.capture_rows[key] is None:
            return
        parts = line.split()
        try:
            if not parts:
                raise ValueError("Empty recorder row")
            time = float(parts[0])
            values = array("f", map(float, islice(parts, 1, None)))
        except (OverflowError, ValueError):
            self.stop_capture(key, "Invalid recorder row")
            return
        self.commit_capture(
            rec, len(parts) - 1, time, values, (monotonic() - started) * 1000
        )

    def commit_capture(self, rec, width, time, values, elapsed):
        key = rec.layout.id
        step = self.capture_rows[key]
        if width != rec.raw_width or len(values) != rec.layout.width:
            self.stop_capture(
                key, f"Recorder row has {width} values, expected {rec.raw_width}"
            )
            return
        if not math.isfinite(time) or not all(map(math.isfinite, values)):
            self.stop_capture(key, "Non-finite recorder row")
            return
        if byteorder != "little":
            values.byteswap()
        self.capture_rows[key] += 1
        self.emit(CaptureRow(key, step, time, values.tobytes(), elapsed))

    def reaction(self, time):
        if not self.geometry.fixed:
            return (0.0, 0.0, 0.0)
        if self.reaction_stream is None:
            if not self.reaction_path.is_file():
                return None
            self.reaction_stream = self.reaction_path.open("rb")
        fields = self.reaction_stream.readline().split()
        width = self.geometry.ndm
        if (
            len(fields) != 1 + width * len(self.geometry.fixed)
            or float(fields[0]) != time
        ):
            return None
        values = [float(value) for value in fields[1:]]
        if not all(map(math.isfinite, values)):
            return None
        return tuple(xyz([fsum(values[i::width]) for i in range(width)], width))

    def progress(self):
        now = monotonic()
        if self.active is None or now - self.reported_at < 0.25:
            return
        trace = self.analysis_trace.read_delta() if self.analysis_trace else ()
        step = max(self.step, self.reported_step)
        time = self.time
        monitor = None
        if trace:
            latest, _ = trace[-1]
            if latest["step"] >= step:
                step, time = latest["step"], latest["time"]
            monitor = analysis_monitor(self.analysis_start, {}, step, trace, delta=True)
        elif step == self.reported_step:
            return
        self.emit(
            Progress(
                self.call,
                step,
                self.active.steps,
                time,
                self.frames,
                step / max(now - self.started, 0.001),
                monitor,
            )
        )
        self.reported_at = now
        self.reported_step = step


def pack_vectors(numbers, geometry):
    width = geometry.ndm
    values = array("f")
    for index, value in enumerate(numbers, 1):
        if not -FLOAT32_MAX <= value <= FLOAT32_MAX:
            reason = "outside float32 range" if math.isfinite(value) else "non-finite"
            raise ValueError(f"Vector component {index} is {reason} ({value})")
        values.append(value)
    if len(values) != width * len(geometry.nodeIds):
        raise ValueError("Vector width does not match geometry")
    if width != 3:
        padded = array("f", [0]) * (3 * len(geometry.nodeIds))
        for component in range(width):
            padded[component::3] = values[component::width]
        values = padded
    if byteorder != "little":
        values.byteswap()
    return values.tobytes()


def make_details(geometry, nodes, elements, properties, fibers=None, transient=False):
    axes = [geometry.coords[i::3] for i in range(3)]
    summary = {
        "ndf": max((node["ndf"] for node in nodes.values()), default=0),
        "elementTypes": dict(Counter(element.type for element in geometry.elements)),
        **{key: len(rows) for key, rows in properties.items()},
        "totalMass": [fsum(geometry.masses["values"][i::3]) for i in range(3)],
        "bbox": [min(axis, default=0) for axis in axes]
        + [max(axis, default=0) for axis in axes],
    }
    sections = {row["tag"]: row for row in properties["sections"]}
    return ModelDetails(
        geometry,
        summary,
        nodes,
        elements,
        properties,
        sections,
        fibers or {},
        transient,
    )


def xyz(values, ndm):
    return (list(values[:ndm]) + [0.0] * 3)[:3]


def read_model(workdir, data):
    domain = data["domain"]
    exported = (workdir / f"__gui_model_{domain}.json").read_bytes()
    model = json.loads(exported)["StructuralAnalysisModel"]
    metadata = (workdir / f"__gui_metadata_{domain}.txt").read_bytes()
    identity = sha256(exported)
    identity.update(metadata)
    identity.update(
        json.dumps(
            {key: data[key] for key in ("ndm", "tags", "fixed", "transient")}
        ).encode()
    )
    fixed = {row["node"]: row["dofs"] for row in data["fixed"]}
    ndm = data["ndm"]
    nodes = {}
    for row in model["geometry"]["nodes"]:
        tag, ndf = int(row["name"]), row["ndf"]
        nodes[tag] = {
            "tag": tag,
            "ndf": ndf,
            "coords": xyz(row["crd"], ndm),
            "fixed": fixed.get(tag, []),
            "mass": row.get("mass", [0.0] * ndf),
            "loads": [],
        }

    constraints = defaultdict(list)
    spring_directions = {}
    section_bases = {}
    shell_sections = {}
    shell_layers = {}
    shell_plates = {}
    walls = {}
    planar = {}
    recipes = defaultdict(list)
    coupons = {}
    property_sources = {}
    source_paths = {}
    for line in metadata.decode().splitlines():
        category, *fields = line.split("\t")
        if category == "coupon":
            tag, *args = fields
            coupons[tag] = args
        elif category == "property-source":
            command, tag, path_hex, number = fields
            if path_hex not in source_paths:
                source_paths[path_hex] = None
                with suppress(OSError, ValueError, RuntimeError):
                    path = Path(os.fsdecode(bytes.fromhex(path_hex)))
                    if path.is_absolute():
                        path = path.resolve(strict=True)
                        if path.is_file() and not path.is_relative_to(workdir):
                            source_paths[path_hex] = str(path)
            if (path := source_paths[path_hex]) and int(number) > 0:
                property_sources[command, tag] = {"path": path, "line": int(number)}
        elif category == "constraint":
            kind, retained, follower = fields
            constraints[kind, int(retained)].append(int(follower))
        elif category == "fiber":
            tag, *command = fields
            recipes[tag].append(command)
        elif category == "shell-section":
            tag, section = fields
            shell_sections[int(tag)] = section
        elif category == "shell-plate":
            tag, thickness, *materials = fields
            shell_plates[tag] = {"thickness": float(thickness)}
            if materials:
                shell_plates[tag]["material"] = materials[0]
        elif category == "wall":
            tag, *args = fields
            walls[int(tag)] = args
        elif category == "planar":
            tag, thickness, material = fields
            with suppress(ValueError):
                planar[int(tag)] = float(thickness), material
        elif category == "shell-layers":
            tag, count, *layers = fields
            n = int(count)
            if len(layers) == 2 and 0 < n <= 10000:
                layers = [layers[0], float(layers[1]) / n] * n
            if len(layers) == 2 * n:
                shell_layers[tag] = [
                    {"material": material, "thickness": float(thickness)}
                    for material, thickness in zip(
                        layers[::2], layers[1::2], strict=True
                    )
                ]
        elif category == "section-base":
            tag, base = fields
            section_bases[tag] = base
        elif category == "spring":
            tag, directions = fields
            spring_directions[int(tag)] = list(map(int, directions.split()))
        elif category == "load":
            pattern, tags, values = fields
            add_loads(nodes, int(pattern), tags, values)

    masses = {"nodes": [], "values": []}
    coords = []
    for tag in data["tags"]:
        node = nodes[tag]
        coords.extend(node["coords"])
        mass = xyz(node["mass"], ndm)
        if any(mass):
            masses["nodes"].append(tag)
            masses["values"].extend(mass)

    elements = {}
    for row in model["geometry"]["elements"]:
        tag = int(row.pop("name"))
        kind = row.pop("type")
        if tag in shell_sections and "shell" in kind.lower():
            row.setdefault("section", shell_sections[tag])
        if tag in spring_directions:
            row["directions"] = spring_directions[tag]
        if tag in planar:
            # OpenSees prints these for most planar elements; Strut does not.
            row.setdefault("thickness", planar[tag][0])
            row.setdefault("material", planar[tag][1])
        tags = list(map(int, row.pop("nodes")))
        element = {"id": tag, "type": kind, "nodes": tags, "props": row}
        if len(tags) == 2 and all(node in nodes for node in tags):
            element["length"] = dist(*(nodes[node]["coords"] for node in tags))
        elements[tag] = element

    geometry = Geometry(
        ndm,
        data["tags"],
        coords,
        [],
        [Fixity(node, dofs) for node, dofs in fixed.items()],
        masses,
        [
            {"type": kind, "retained": retained, "constrained": followers}
            for (kind, retained), followers in constraints.items()
        ],
    )
    source = model["properties"]
    properties = {
        "materials": [
            {**property_row(row, command, property_sources), "kind": kind}
            for key, kind, command in (
                ("uniaxialMaterials", "uniaxial", "uniaxialMaterial"),
                ("ndMaterials", "nd", "nDMaterial"),
            )
            for row in source.get(key, [])
        ],
        "sections": [],
        "transforms": [
            property_row(row, "geomTransf", property_sources)
            for row in source.get("crdTransformations", [])
        ],
    }
    for m in properties["materials"]:
        fields = coupons.get(m["tag"])
        if m["kind"] != "uniaxial" or not fields:
            continue
        kind = "Hysteretic" if m["type"] == "HystereticMaterial" else m["type"]
        if fields[0] != kind:
            continue
        m["_testArgs"] = fields
        if kind == "Hysteretic" and (recipe := _coupon_definition(fields)):
            positive, negative, controls = _hysteretic_parameters(recipe)
            pinch_x, pinch_y, damage1, damage2, *beta = controls
            m.update(
                backbonePositive=positive,
                backboneNegative=negative,
                pinchX=pinch_x,
                pinchY=pinch_y,
                damage1=damage1,
                damage2=damage2,
                beta=beta[0] if beta else 0.0,
            )
    fibers = {}
    for row in source.get("sections", []):
        section = property_row(row, "section", property_sources)
        tag = section["tag"]
        if tag in shell_layers:
            section["layers"] = shell_layers[tag]
        if tag in shell_plates:
            section.update(shell_plates[tag])
        if tag in section_bases:
            section["baseSection"] = section_bases[tag]
        if "fibers" in section:
            values = array("d")
            for fiber in section.pop("fibers"):
                y, z = fiber["coord"]
                values.extend((y, z, fiber["area"], int(fiber["material"])))
            # The JSON exporter includes explicit fibers but omits the cells
            # generated by patches and reinforcing layers.
            for command in recipes.get(tag, []):
                for y, z, area, material in cells(command):
                    values.extend((y, 0.0 if ndm == 2 else z, area, material))
            fibers[tag] = values
            section["fiberCount"] = len(values) // 4
        properties["sections"].append(section)
    sections = {section["tag"]: section for section in properties["sections"]}
    geometry.profiles = section_profiles(sections, recipes, ndm)
    geometry.elements = viewer_elements(
        elements, sections, properties["transforms"], geometry.profiles
    )
    add_wall_profiles(geometry, walls)
    details = make_details(
        geometry, nodes, elements, properties, fibers, bool(data["transient"])
    )
    details.metadata = read_definitions(metadata.decode(), nodes, elements)
    details.snapshot = identity.hexdigest()
    return details


def read_definitions(metadata, nodes, elements):
    definitions = {
        "patterns": [],
        "timeSeries": [],
        "groups": [],
        "memberLoads": [],
        "fileRecorders": [],
    }
    for line in metadata.splitlines():
        category, *fields = line.split("\t")
        if category in {"fileRecorder", "fileRecorderHex"}:
            args = (
                json.loads(fields[0])
                if category == "fileRecorder"
                else [bytes.fromhex(value).decode() for value in fields[0].split()]
            )
            lifetime = (
                args
                if isinstance(args, dict)
                else (
                    {"active": fields[1] == "1", "sequential": True, "tag": fields[2]}
                    if len(fields) > 1
                    else {}
                )
            )
            args = lifetime.get("args", args)
            name = Path(args[args.index("-file") + 1])
            if name.is_absolute():
                continue
            if ".." in name.parts or any(
                part.startswith("__gui_") for part in name.parts
            ):
                continue
            recorder = {
                "name": name.as_posix(),
                "tag": lifetime.get("tag"),
                "time": "-time" in args,
                "active": lifetime.get("active", True),
                "sequential": lifetime.get("sequential", False) and "-dT" not in args,
            }
            definitions["fileRecorders"].append(recorder)
            if args[0].lower() != "element" or "section" not in args:
                continue
            section = args.index("section")
            if len(args[section:]) != 3 or str(args[-1]) not in {
                "force",
                "forces",
                "deformation",
                "deformations",
            }:
                continue
            try:
                point = int(args[-2])
                if "-ele" in args:
                    start = args.index("-ele") + 1
                    tags = []
                    for arg in args[start:section]:
                        try:
                            tags.append(int(arg))
                        except ValueError:
                            break
                elif "-eleRange" in args:
                    start = args.index("-eleRange") + 1
                    lo, hi = map(int, args[start : start + 2])
                    tags = sorted(tag for tag in elements if lo <= tag <= hi)
                else:
                    tags = []
            except (ValueError, IndexError, TypeError):
                continue
            if tags:
                recorder.update(
                    response=" ".join(map(str, args[section:])),
                    point=point,
                    quantity="sectionForce"
                    if str(args[-1]).startswith("force")
                    else "sectionDeformation",
                    elements=tags,
                )
        elif category == "pattern":
            tag, kind, series = fields
            definitions["patterns"].append(
                {
                    "id": int(tag),
                    "type": kind,
                    "timeSeries": int(series) if series.lstrip("-").isdigit() else None,
                }
            )
        elif category == "series":
            tag, kind = fields
            definitions["timeSeries"].append({"id": int(tag), "type": kind})
        elif category == "memberLoad":
            pattern, series, command = fields
            definitions["memberLoads"].append(
                {"pattern": pattern, "series": series, "args": command.split()}
            )
        elif category == "region":
            tag, args, current_nodes, current_elements = fields
            definitions["groups"].append(
                expand_region(
                    tag,
                    args.split(),
                    set(map(int, current_nodes.split())),
                    set(map(int, current_elements.split())),
                    nodes,
                    elements,
                )
            )
    return definitions


def expand_region(tag, args, current_nodes, current_elements, nodes, elements):
    selections = {"node": [], "ele": []}
    only = set()
    category = None
    is_range = False
    ranges = {"node": [], "ele": []}
    for value in args:
        if value.startswith(("-node", "-ele")):
            category = "node" if value.startswith("-node") else "ele"
            if "Only" in value:
                only.add(category)
            is_range = value.endswith("Range")
        elif value.startswith("-") and not value.lstrip("-").isdigit():
            category = None
        elif category is not None:
            if is_range:
                ranges[category].append(int(value))
            else:
                selections[category].append(int(value))

    def expand(category, existing):
        bounds = ranges[category]
        selected = set(selections[category])
        if bounds:
            selected.update(
                tag
                for tag in existing
                if any(
                    min(lo, hi) <= tag <= max(lo, hi)
                    for lo, hi in zip(bounds[::2], bounds[1::2], strict=True)
                )
            )
        return selected & existing

    region_nodes = expand("node", current_nodes & nodes.keys())
    region_elements = expand("ele", current_elements & elements.keys())
    if region_elements and not only:
        region_nodes = {
            node for tag in region_elements for node in elements[tag]["nodes"]
        }
    elif not selections["ele"] and not ranges["ele"] and "node" not in only:
        region_elements = {
            tag
            for tag in current_elements & elements.keys()
            if set(elements[tag]["nodes"]) <= region_nodes
        }
    return {
        "id": f"region-{tag}",
        "name": None,
        "kind": "region",
        "parent": None,
        "elements": tag_ranges(region_elements),
        "nodes": tag_ranges(region_nodes),
    }


def add_loads(nodes, pattern, tags, values):
    ordered_nodes = [nodes.get(int(tag)) for tag in tags.split()]
    values = values.split()
    if any(node is None for node in ordered_nodes):
        return
    if sum(node["ndf"] for node in ordered_nodes) != len(values):
        return
    at = 0
    for node in ordered_nodes:
        end = at + node["ndf"]
        node["loads"].append(
            {"pattern": pattern, "values": list(map(float, values[at:end]))}
        )
        at = end


def property_row(row, command, property_sources):
    tag = str(row["name"])
    result = {**row, "tag": tag}
    if (location := property_sources.get((command, tag))) is not None:
        result["source"] = location
    return result


def patch_outline(command):
    _, kind, _, _, _, *args = command
    coords = list(map(float, args))
    if not all(map(math.isfinite, coords)):
        return []
    if kind == "rect":
        y, z, end_y, end_z = coords[:4]
        low_y, high_y = sorted((y, end_y))
        low_z, high_z = sorted((z, end_z))
        return [[[low_y, low_z], [high_y, low_z], [high_y, high_z], [low_y, high_z]]]
    if kind == "quad":
        return [[coords[i : i + 2] for i in range(0, 8, 2)]]
    if kind != "circ":
        return []

    y, z, inner, outer, *angles = coords
    start, end = angles or (0, 360)
    sweep = min(end - start, 360)
    if sweep <= 0 or not 0 <= inner < outer:
        return []

    def arc(radius, first, last, segments, closed=False):
        angles = (
            radians(first + (last - first) * i / segments)
            for i in range(segments if closed else segments + 1)
        )
        return [[y + radius * cos(angle), z + radius * sin(angle)] for angle in angles]

    if inner == 0 and sweep == 360:
        return [arc(outer, start, start + sweep, 32, closed=True)]
    # Split wide annular patches into simple polygons so no polygon fills the hole.
    pieces = math.ceil(sweep / 90) if inner else 1
    segments = max(2, math.ceil(sweep / pieces / 11.25))
    loops = []
    for i in range(pieces):
        first = start + sweep * i / pieces
        last = start + sweep * (i + 1) / pieces
        loop = arc(outer, first, last, segments)
        loop.extend(arc(inner, last, first, segments) if inner else [[y, z]])
        loops.append(loop)
    return loops


def section_profiles(sections, recipes, ndm):
    profiles = {}
    if ndm != 3:
        return profiles

    vertex_budget = 32768
    for tag in sections:
        loops, materials = [], []
        for command in recipes.get(tag, ()):
            if command[0] != "patch":
                continue
            outlines = patch_outline(command)
            loops.extend(outlines)
            materials.extend([command[2]] * len(outlines))
            if len(loops) > 128:
                break
        if not loops or len(loops) > 128:
            continue
        vertices = sum(map(len, loops))
        if vertices <= vertex_budget:
            profiles[tag] = {"loops": loops, "materials": materials}
            vertex_budget -= vertices
    return profiles


def shell_properties(section):
    layers = section.get("layers", [])
    thickness = section.get("thickness")
    if thickness is None and layers:
        thickness = fsum(float(layer["thickness"]) for layer in layers)
    thickness = float(thickness) if thickness is not None else None
    materials = {str(layer["material"]) for layer in layers if "material" in layer}
    material = section.get("material")
    if material is None and len(materials) == 1:
        material = next(iter(materials))
    return thickness if thickness and math.isfinite(
        thickness
    ) and thickness > 0 else None, material


def add_wall_profiles(geometry, walls):
    """Use the macro-fibre widths and thicknesses supplied to MVLEM."""
    if not walls:
        return
    keys = {}
    for element in geometry.elements:
        args = walls.get(element.id)
        if not args or "mvlem" not in element.type.lower():
            continue

        def values(flag, words):
            result = []
            for word in words[words.index(flag) + 1 :]:
                if word.startswith("-"):
                    break
                result.append(word)
            return result

        try:
            thickness = list(map(float, values("-thick", args)))
            widths = list(map(float, values("-width", args)))
            materials = values("-mat" if "-mat" in args else "-matConcrete", args)
        except ValueError:
            continue
        if not 0 < len(widths) == len(thickness) == len(materials) <= 128 or not all(
            math.isfinite(x) and x > 0 for x in widths + thickness
        ):
            continue
        if len(element.nodes) == 4:
            if len(set(thickness)) == 1:
                element.thickness = thickness[0]
            continue
        if len(element.nodes) != 2 or geometry.ndm != 2:
            continue
        spec = tuple(zip(widths, thickness, materials, strict=True))
        if spec not in keys:
            loops = []
            y = fsum(widths) / 2
            for width, depth, _ in spec:
                h = depth / 2
                loops.append([[y - width, -h], [y, -h], [y, h], [y - width, h]])
                y -= width
            key = f"wall-{element.id}"
            geometry.profiles[key] = {"loops": loops, "materials": materials}
            keys[spec] = key
        element.profile = keys[spec]


def planar_thickness(value):
    try:
        thickness = float(value)
    except (TypeError, ValueError):
        return None
    return thickness if math.isfinite(thickness) and thickness > 0 else None


def viewer_elements(elements, sections, transforms, profiles):
    vectors = {
        transform["tag"]: vector
        for transform in transforms
        if (vector := transform.get("vecInLocXZPlane"))
        and len(vector) == 3
        and all(map(math.isfinite, vector))
    }
    profile_keys = {
        tag: section_profile_key(tag, sections, profiles) for tag in sections
    }
    shell_sections = {
        tag: shell_properties(section)
        for tag, section in sections.items()
        if "thickness" in section or "layers" in section
    }
    result = []
    for element in elements.values():
        props = element["props"]
        section = props.get("section")
        if (
            section is None
            and (stations := props.get("sections"))
            and all(station == stations[0] for station in stations)
        ):
            section = stations[0]
        section = str(section) if section is not None else None
        shell = "shell" in element["type"].lower()
        thickness, shell_material = (
            shell_sections.get(section, (None, None)) if shell else (None, None)
        )
        if not shell and len(element["nodes"]) >= 3:
            thickness = planar_thickness(props.get("thickness"))
        material = props.get("material", shell_material)
        profile = profile_keys.get(section)
        if material is None and profile is not None:
            materials = set(profiles[profile]["materials"])
            if len(materials) == 1:
                material = next(iter(materials))
        result.append(
            Element(
                element["id"],
                element["type"],
                element["nodes"],
                profile=profile,
                vecxz=vectors.get(str(props.get("crdTransformation"))),
                thickness=thickness,
                material=str(material) if material is not None else None,
                section=section,
            )
        )
    return result


def cells(command):
    family, kind, material, count, *args = command
    count = int(count, 0) if count.startswith(("0x", "0o", "0b")) else int(count)
    if family == "layer":
        positions = layer_cells(kind, count, *map(float, args))
    else:
        rows, *geometry = args
        positions = patch_cells(kind, count, int(rows), list(map(float, geometry)))
    for y, z, area in positions:
        yield y, z, area, int(material)


def layer_cells(kind, count, area, y, z, *args):
    if kind == "straight":
        end_y, end_z = args[:2]
        for i in range(count):
            t = i / (count - 1) if count > 1 else 0.5
            yield y + (end_y - y) * t, z + (end_z - z) * t, area
    else:
        radius, *angles = args
        start, end = angles or (0, 360)
        if count and end - start >= 360:
            end = start + 360 - 360 / count
        for i in range(count):
            angle = radians(start + (end - start) * i / max(1, count - 1))
            yield y + radius * cos(angle), z + radius * sin(angle), area


def patch_cells(kind, cols, rows, args):
    if cols <= 0 or rows <= 0:
        return
    if kind == "rect":
        y, z, end_y, end_z = args[:4]
        dy, dz = (end_y - y) / cols, (end_z - z) / rows
        if dy * dz < 0:
            z, dz = end_z, -dz
        for j in range(rows):
            for i in range(cols):
                yield y + (i + 0.5) * dy, z + (j + 0.5) * dz, dy * dz
    elif kind == "circ":
        y, z, inner, outer, *angles = args
        start, end = map(radians, angles or (0, 360))
        half_angle = (end - start) / (2 * cols)
        radial_step = (outer - inner) / rows
        for j in range(rows):
            r1, r2 = inner + j * radial_step, inner + (j + 1) * radial_step
            area = half_angle * (r2**2 - r1**2)
            radius = 2 * sin(half_angle) * (r2**3 - r1**3) / (3 * area)
            for i in range(cols):
                theta = start + (2 * i + 1) * half_angle
                yield y + radius * cos(theta), z + radius * sin(theta), area
    else:
        vertices = list(zip(args[::2], args[1::2]))

        def point(u, v):
            weights = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
            return tuple(
                sum(w * value for w, value in zip(weights, axis))
                for axis in zip(*vertices)
            )

        for j in range(rows):
            for i in range(cols):
                corners = [
                    point(u / cols, v / rows)
                    for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                ]
                twice_area = cy = cz = 0.0
                for (y, z), (next_y, next_z) in zip(corners, corners[1:] + corners[:1]):
                    cross = y * next_z - next_y * z
                    twice_area += cross
                    cy += (y + next_y) * cross
                    cz += (z + next_z) * cross
                if twice_area:
                    yield (
                        cy / (3 * twice_area),
                        cz / (3 * twice_area),
                        abs(twice_area) / 2,
                    )


class FiberRow:
    """Extract stress/strain pairs without retaining a full native text row."""

    def __init__(self):
        self.time = None
        self.width = 0
        self.values = array("f")
        self.parse_ms = 0.0

    def push(self, tokens):
        if self.time is None and tokens:
            self.time = float(tokens.pop(0))
        if not tokens:
            return
        first_stress = (4 - self.width) % 6
        first_strain = (5 - self.width) % 6
        if first_strain < first_stress:
            self.values.append(float(tokens[0]))
        self.values.extend(
            float(tokens[index])
            for base in range(first_stress, len(tokens), 6)
            for index in range(base, min(base + 2, len(tokens)))
        )
        self.width += len(tokens)

    def take(self):
        result = (
            self.width,
            self.time if self.time is not None else math.nan,
            self.values,
            self.parse_ms,
        )
        self.__init__()
        return result


GLOBAL = (
    BEAMS | TRUSSES | {"zerolength", "twonodelink", "shellmitc4", "stdbrick", "brick"}
)
SECTION_COMPONENTS = {
    "FiberSection2d": ["P", "Mz"],
    "FiberSection3d": ["P", "Mz", "My", "T"],
    "ElasticSection2d": ["P", "Mz"],
    "ElasticSection3d": ["P", "Mz", "My", "T"],
    "ElasticShearSection2d": ["P", "Mz", "Vy"],
}
SECTION_DEFORMATIONS = {
    "P": "axialStrain",
    "Mz": "curvatureZ",
    "My": "curvatureY",
    "T": "twist",
    "Vy": "shearY",
    "Vz": "shearZ",
}


@dataclass
class Recorder:
    layout: FieldLayout
    family: str
    response: str
    dofs: int | tuple[int, ...] = 0
    raw_width: int = 0
    fiber: bool = False

    def arguments(self, path):
        ids = [entity["id"] for entity in self.layout.entities]
        dofs = range(1, self.dofs + 1) if isinstance(self.dofs, int) else self.dofs
        target = ["-node", *ids, "-dof", *dofs] if self.dofs else ["-ele", *ids]
        return [
            self.family,
            "-file",
            str(path),
            "-closeOnWrite",
            "-precision",
            17,
            "-time",
            *target,
            *self.response.split(),
        ]

    def command(self, path):
        arguments = self.arguments(path)
        arguments[2] = tcl_string(path)
        return "recorder " + " ".join(map(str, arguments))


def nodal_components(ndm, ndf):
    if ndm == 2 and ndf == 3:
        return ["Fx", "Fy", "Mz"]
    return ["Fx", "Fy", "Fz", "Mx", "My", "Mz"][: min(ndm, ndf) if ndf < 6 else 6]


def tag_ranges(tags):
    ranges = []
    for tag in sorted(set(tags)):
        if ranges and tag == ranges[-1][1] + 1:
            ranges[-1][1] = tag
        else:
            ranges.append([tag, tag])
    return ranges


def read_sidecar(script, model):
    path = script.with_suffix(".strut.json")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict) or data.get("schema") != 1:
        data = {}
    model.metadata.update(
        {key: data[key] for key in ("title", "units", "levels") if key in data}
    )
    model.metadata["groups"] = [
        *data.get("groups", []),
        *model.metadata.get("groups", []),
    ]
    if "levels" not in model.metadata:
        axis = 2 if model.geometry.ndm == 3 else 1
        elevations = defaultdict(list)
        for tag, node in model.nodes.items():
            elevations[round(node["coords"][axis], 6)].append(tag)
        model.metadata["levels"] = [
            {
                "id": f"derived-{index}",
                "name": str(height),
                "z": height,
                "nodes": tag_ranges(tags),
            }
            for index, (height, tags) in enumerate(sorted(elevations.items()))
        ]
        model.metadata["levelSource"] = "derived"
    else:
        model.metadata["levelSource"] = "sidecar"
    model.metadata["verticalAxis"] = 2 if model.geometry.ndm == 3 else 1
    model.snapshot = sha256(
        (model.snapshot + json.dumps(model.metadata, sort_keys=True)).encode()
    ).hexdigest()


def recorder_layouts(model, capture):
    recorders = {}
    ndm, ndf = model.geometry.ndm, model.summary["ndf"]

    def add(quantity, response, tag, components, *, dofs=0, point=None, fibers=None):
        option = capture.get(quantity)
        if option is None:
            return
        key = quantity if point is None else f"{quantity}.{point}"
        if key not in recorders:
            layout = FieldLayout(key, quantity, 0, [], option)
            recorders[key] = Recorder(
                layout, "Node" if dofs else "Element", response, dofs
            )
        rec = recorders[key]
        width = len(components) * (len(fibers) if fibers is not None else 1)
        entity = {
            "id": tag,
            "offset": rec.layout.width,
            "width": width,
            "components": components,
        }
        if point is not None:
            entity["point"] = point
        if fibers is not None:
            entity["fibers"] = fibers
            rec.fiber = True
        rec.layout.entities.append(entity)
        rec.layout.width += width
        rec.raw_width += width if fibers is None else len(fibers) * 6

    displacement_components = ["ux", "uy", "uz"]
    for tag in model.geometry.nodeIds:
        if (ndm, ndf) in {(2, 3), (3, 6)} and model.nodes[tag]["ndf"] == ndf:
            axes = ["rz"] if ndm == 2 else ["rx", "ry", "rz"]
            add("nodeRotation", "disp", tag, axes, dofs=tuple(range(ndm + 1, ndf + 1)))
        add("nodeDisplacement", "disp", tag, displacement_components)
        if model.transient:
            add("nodeVelocity", "vel", tag, ["vx", "vy", "vz"][:ndm], dofs=ndm)
            add("nodeAcceleration", "accel", tag, ["ax", "ay", "az"][:ndm], dofs=ndm)
    for fixity in model.geometry.fixed:
        add(
            "supportReaction",
            "reaction",
            fixity.node,
            nodal_components(ndm, ndf),
            dofs=ndf,
        )

    group_ranges = {
        group["id"]: group.get("elements", [])
        for group in model.metadata.get("groups", [])
    }
    scopes = {}
    for quantity, option in capture.items():
        if not (option.groups or option.elements):
            continue
        ranges = sorted(
            [
                *option.elements,
                *(
                    bounds
                    for group in option.groups
                    for bounds in group_ranges.get(group, [])
                ),
            ]
        )
        ends = []
        for first, last in ranges:
            ends.append(max(last, ends[-1]) if ends else last)
        scopes[quantity] = ([bounds[0] for bounds in ranges], ends)

    def selected(quantity, tag):
        if quantity not in capture:
            return False
        if quantity not in scopes:
            return True
        starts, ends = scopes[quantity]
        index = bisect_right(starts, tag) - 1
        return index >= 0 and tag <= ends[index]

    fiber_positions = {}
    component_cache = {}
    for tag, ele in model.elements.items():
        kind = ele["type"].lower()
        props = ele["props"]
        node_components = nodal_components(ndm, ndf)
        if kind in TRUSSES or kind in {"stdbrick", "brick"}:
            node_components = node_components[:ndm]
        if kind in GLOBAL and selected("elementForce", tag):
            key = len(ele["nodes"]), tuple(node_components)
            if key not in component_cache:
                component_cache[key] = [
                    f"{index}:{name}"
                    for index in range(key[0])
                    for name in node_components
                ]
            add("elementForce", "forces", tag, component_cache[key])
            recorders["elementForce"].layout.entities[-1]["nodes"] = ele["nodes"]
        if kind in BEAMS:
            if selected("memberForce", tag):
                per_end = (
                    ["N", "Vy", "Mz"]
                    if ndm == 2
                    else ["N", "Vy", "Vz", "T", "My", "Mz"]
                )
                add(
                    "memberForce",
                    "localForce",
                    tag,
                    [f"{end}:{value}" for end in ("i", "j") for value in per_end],
                )
            if selected("memberAxes", tag):
                for index, axis in enumerate("xyz", 1):
                    add("memberAxes", f"{axis}axis", tag, list("xyz"), point=index)
            if kind not in {
                "dispbeamcolumn2d",
                "dispbeamcolumn3d",
                "forcebeamcolumn2d",
                "forcebeamcolumn3d",
                "elasticforcebeamcolumn2d",
                "elasticforcebeamcolumn3d",
            }:
                continue
            sections = props.get("sections", [])
            if sections and selected("integrationPoints", tag):
                add(
                    "integrationPoints",
                    "integrationPoints",
                    tag,
                    [str(index) for index in range(1, len(sections) + 1)],
                )
            for point, section_tag in enumerate(sections, 1):
                section = model.sections.get(str(section_tag), {})
                components = SECTION_COMPONENTS.get(section.get("type"))
                if section.get("type") == "ElasticShearSection3d":
                    components = ["P", "Mz", "Vy", "My", "Vz", "T"]
                if components and selected("sectionForce", tag):
                    add(
                        "sectionForce",
                        f"section {point} force",
                        tag,
                        components,
                        point=point,
                    )
                if components and selected("sectionDeformation", tag):
                    add(
                        "sectionDeformation",
                        f"section {point} deformation",
                        tag,
                        [SECTION_DEFORMATIONS[name] for name in components],
                        point=point,
                    )
                # Strut can return the wrapped fibre material state separately
                # from the aggregate's generalized section resultants.
                base_tag = str(section_tag)
                seen = set()
                while (
                    wrapped := model.sections.get(base_tag, {}).get("baseSection")
                ) and wrapped not in seen:
                    seen.add(base_tag)
                    base_tag = wrapped
                fibers = model.fibers.get(base_tag)
                if fibers and selected("fiberStressStrain", tag):
                    if base_tag not in fiber_positions:
                        fiber_positions[base_tag] = [
                            [fibers[i], fibers[i + 1]] for i in range(0, len(fibers), 4)
                        ]
                    positions = fiber_positions[base_tag]
                    add(
                        "fiberStressStrain",
                        f"section {point} fiberData2",
                        tag,
                        ["stress", "strain"],
                        point=point,
                        fibers=positions,
                    )
        elif kind in TRUSSES:
            for quantity, response, components in (
                ("axialForce", "axialForce", ["N"]),
                ("axialDeformation", "deformation", ["elongation"]),
                (
                    "materialStressStrain",
                    "material 1 stressStrain",
                    ["stress", "strain"],
                ),
            ):
                if quantity == "axialDeformation" and ndf > ndm:
                    continue
                if selected(quantity, tag):
                    add(quantity, response, tag, components)
        elif kind in {"zerolength", "twonodelink"}:
            directions = props.get("directions", props.get("dir", []))
            for quantity, response in (
                ("springForce", "basicForce"),
                ("springDeformation", "deformation"),
            ):
                if (
                    isinstance(directions, list)
                    and directions
                    and selected(quantity, tag)
                ):
                    add(
                        quantity,
                        response,
                        tag,
                        [str(direction) for direction in directions],
                    )
        elif kind == "shellmitc4":
            for quantity, response, names in (
                (
                    "shellStress",
                    "stresses",
                    ["N11", "N22", "N12", "M11", "M22", "M12", "Q1", "Q2"],
                ),
                (
                    "shellStrain",
                    "strains",
                    ["e11", "e22", "g12", "k11", "k22", "k12", "g13", "g23"],
                ),
            ):
                if selected(quantity, tag):
                    add(
                        quantity,
                        response,
                        tag,
                        [f"{point}:{name}" for point in range(1, 5) for name in names],
                    )
        elif kind in {"quad", "fournodequad"}:
            for quantity, response, names in (
                ("quadStress", "stresses", ["sxx", "syy", "sxy"]),
                ("quadStrain", "strains", ["exx", "eyy", "gxy"]),
            ):
                if selected(quantity, tag):
                    add(
                        quantity,
                        response,
                        tag,
                        [f"{point}:{name}" for point in range(1, 5) for name in names],
                    )
    return list(recorders.values())


MAX_INSPECTION_INPUTS = 128
MAX_SOURCE_BYTES = 32 * 1024**2


# A line-oriented subset of Tcl. Reject substitutions, continuations and
# general control flow. Only these two known engine forms execute brace bodies.
LITERAL = rb"[-+./a-zA-Z0-9_]+"
COMMAND = re.compile(rb"([a-zA-Z][a-zA-Z0-9]*)[ \t]+(.*)")
WORDS = re.compile(LITERAL + rb"(?:[ \t]+" + LITERAL + rb")*")
SOURCE_NAME = re.compile(rb"(?:[a-zA-Z0-9_.-]+/)*[a-zA-Z0-9_.-]+\.tcl")
COMMENT = re.compile(rb"#[^{}\\\x00]*")
MESSAGE = re.compile(rb'"[a-zA-Z0-9 .,!?_:/+-]*"')
FACTORIES = {
    b"model": {b"BasicBuilder", b"basic"},
    b"element": {
        b"dispBeamColumn",
        b"elasticBeamColumn",
        b"truss",
        b"ShellMITC4",
        b"zeroLength",
    },
    b"uniaxialMaterial": {b"Concrete01", b"Elastic", b"Steel01", b"Steel02"},
    b"nDMaterial": {
        b"ConcreteS",
        b"ElasticIsotropic",
        b"PlateFromPlaneStress",
        b"PlateRebar",
    },
    b"geomTransf": {b"Corotational", b"Linear", b"PDelta"},
    b"section": {b"Aggregator", b"Elastic", b"Fiber", b"LayeredShell"},
    b"timeSeries": {b"Constant", b"Linear"},
}
DECLARATIONS = {
    b"node",
    b"fix",
    b"fixX",
    b"fixY",
    b"fixZ",
    b"mass",
    b"equalDOF",
    b"rigidDiaphragm",
    b"rigidLink",
    b"constraints",
    b"numberer",
    b"system",
    b"test",
    b"algorithm",
    b"integrator",
    b"analysis",
    b"loadConst",
}
BODIES = {
    b"section": {b"fiber", b"layer", b"patch"},
    b"pattern": {b"load", b"eleLoad", b"sp"},
}
FIBER_SECTION = re.compile(rb"Fiber[ \t]+[0-9]+(?:[ \t]+-GJ[ \t]+" + LITERAL + rb")?")
PLAIN_PATTERN = re.compile(rb"Plain[ \t]+[0-9]+[ \t]+(?:[0-9]+|Linear)")
RECORDER_FLAGS = {
    b"-time",
    b"-node",
    b"-nodeRange",
    b"-iNode",
    b"-jNode",
    b"-dof",
    b"-perpDirn",
}


def file_signature(path, *, optional=False):
    """Track inode replacement and edits even when size and mtime are restored."""
    try:
        info = path.stat()
    except FileNotFoundError:
        if optional and not path.is_symlink():
            return None
        raise
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular file")
    return (
        str(path.resolve()),
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def dependency_signature(files):
    try:
        return tuple(
            ((name, optional), file_signature(Path(name), optional=optional))
            for name, optional in files
        )
    except (OSError, ValueError, RuntimeError):
        return None


def literal_inputs(script):
    """Return the exact source inputs of the declarative inspection prefix."""
    files = {}
    active = set()
    remaining = MAX_SOURCE_BYTES

    def scan(path, entry=False):
        nonlocal remaining
        if path in active or len(files) >= MAX_INSPECTION_INPUTS:
            raise ValueError("Unbounded source graph")
        signature = file_signature(path)
        if signature[0] != str(path) or signature[4] > remaining:
            raise ValueError("Unsupported source path or size")
        remaining -= signature[4]
        active.add(path)
        files[(str(path), False)] = signature
        with path.open("rb") as stream:
            source = stream.read(signature[4] + 1)
        if len(source) != signature[4]:
            raise ValueError("Source changed while reading")
        with BytesIO(source) as stream:
            body = None
            for raw in stream:
                raw = raw.removesuffix(b"\n").removesuffix(b"\r")
                if b"\r" in raw:
                    raise ValueError("Unsupported Tcl line ending")
                line = raw.strip(b" \t")
                if not line or COMMENT.fullmatch(line):
                    continue
                if line.removesuffix(b";").rstrip(b" \t") == b"}" and body:
                    body = None
                    continue
                if (
                    line.removesuffix(b";").rstrip(b" \t") in {b"wipe", b"wipeAnalysis"}
                    and not body
                ):
                    continue
                match = COMMAND.fullmatch(line.removesuffix(b";").rstrip(b" \t"))
                if match is None:
                    raise ValueError("Unsupported Tcl command")
                command, args = match.groups()
                if command == b"puts" and body is None and MESSAGE.fullmatch(args):
                    continue
                opens = args.endswith(b" {")
                if opens:
                    args = args[:-2].rstrip(b" \t")
                if not WORDS.fullmatch(args):
                    raise ValueError("Unsupported Tcl arguments")
                kind = args.split(None, 1)[0]
                if body is not None:
                    if not opens and command in BODIES[body]:
                        continue
                elif opens:
                    if (command == b"section" and FIBER_SECTION.fullmatch(args)) or (
                        command == b"pattern" and PLAIN_PATTERN.fullmatch(args)
                    ):
                        body = command
                        continue
                elif command == b"analyze" and entry:
                    # The probe exits on entry to this command, after argument substitution.
                    break
                elif command == b"source" and SOURCE_NAME.fullmatch(args):
                    parts = args.decode("ascii").split("/")
                    if ".." not in parts and "." not in parts:
                        scan(path.parent.joinpath(*parts))
                        continue
                elif command == b"recorder" and kind in {b"Node", b"Drift"}:
                    # Only the fixed, relative output form used for native recorders.
                    words = args.split()
                    if (
                        len(words) > 3
                        and words[1] == b"-file"
                        and re.fullmatch(rb"[a-zA-Z0-9_-]+\.txt", words[2])
                        and all(
                            not flag.startswith(b"-") or flag in RECORDER_FLAGS
                            for flag in words[3:]
                        )
                    ):
                        continue
                elif command in DECLARATIONS or (
                    kind != b"Fiber" and kind in FACTORIES.get(command, ())
                ):
                    continue
                raise ValueError("Unsupported Tcl input")
            if body is not None:
                raise ValueError("Unclosed Tcl body")
        active.remove(path)

    try:
        scan(script, entry=True)
        sidecar = script.with_suffix(".strut.json")
        files[(str(sidecar), True)] = file_signature(sidecar, optional=True)
    except (OSError, ValueError, RuntimeError):
        return None
    return tuple(files.items())


def adapter_signature(engine):
    """Identify the real executable and bundled Tcl runtime behind a Strut CLI."""
    if type(engine) is not ProbeEngine or type(engine.probe) is not StrutCLI:
        return None
    if any(
        os.environ.get(key)
        for key in (
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "LD_AUDIT",
            "TCL_LIBRARY",
            "TCLLIBPATH",
        )
    ):
        return None
    binary = shutil.which(engine.binary)
    if (
        binary is None
        or not Path(binary).is_absolute()
        or (
            not Path(engine.binary).is_absolute()
            and any(not Path(path).is_absolute() for path in os.get_exec_path())
        )
    ):
        return None
    try:
        launcher = Path(binary).resolve(strict=True)
        native = launcher
        paths = [Path(binary), PROBE, Path(__file__), PROBE.parent.parent / "domain.py"]
        library_dirs = []
        with launcher.open("rb") as stream:
            prefix = stream.read(4096)
        if prefix.startswith(b"#!"):
            if b"from strut._cli import main" not in prefix or any(
                os.environ.get(key) for key in ("PYTHONHOME", "PYTHONPATH")
            ):
                return None
            interpreter = Path(os.fsdecode(prefix.splitlines()[0][2:]))
            venv = interpreter.parent.parent
            packages = list(venv.glob("lib/python*/site-packages/strut"))
            if launcher.parent != interpreter.parent or len(packages) != 1:
                return None
            package = packages[0]
            config = venv / "pyvenv.cfg"
            if (
                not re.search(
                    r"(?mi)^include-system-site-packages\s*=\s*false\s*$",
                    config.read_text(),
                )
                or any(package.parent.glob("*.pth"))
                or (package.parent / "sitecustomize.py").exists()
            ):
                return None
            native = package / "strut"
            paths.extend((interpreter, config, native))
            library_dirs.extend((package, package.with_name("strut_fea.libs")))
            library_dirs.extend(package.parent.glob("strut_fea-*.dist-info"))
            with native.open("rb") as stream:
                prefix = stream.read(4)
        if not prefix.startswith(b"\x7fELF"):
            return None
        library_dirs.append(native.parent / "lib")
        for directory in library_dirs:
            paths.extend(
                path
                for path in directory.rglob("*")
                if "__pycache__" not in path.parts and path.is_file()
            )
        env = sorted(
            (key, value)
            for key, value in os.environ.items()
            if key.startswith(("STRUT_", "LC_")) or key in {"LANG", "LANGUAGE"}
        )
        key = (
            binary,
            tuple((str(path), file_signature(path)) for path in sorted(set(paths))),
            env,
        )
        return sha256(repr(key).encode()).hexdigest()
    except (OSError, ValueError, RuntimeError):
        return None


# A static hint for literal commands. The execution probe handles Tcl
# substitution, generated commands and commands inside procedure bodies.
_TCL_CATALOG = re.compile(
    r"(?m)(?:^[ \t]*|;[ \t]*|\[|\{[ \t]*|(?<=\")(?=block[23]D\b))(?:::)?"
    r"(?:(?P<command>model|node|block2D|block3D|mesh)(?=[ \t])|source[ \t]+(?:-encoding[ \t]+\S+[ \t]+)?"
    r'(?P<target>\{[^{}\n]+\}|"[^"\n]+"|[^\s;\[\]{}"]+))'
)


def scan_tcl(path):
    source = path.read_text(errors="replace")
    creates = geometry = False
    dependencies = []
    previous = 0
    line = 1
    for match in _TCL_CATALOG.finditer(source):
        start = match.start()
        line += source.count("\n", previous, start)
        previous = start
        if source[source.rfind("\n", 0, start) + 1 : start].lstrip().startswith("#"):
            continue
        if match["command"]:
            creates |= match["command"] == "model"
            geometry |= match["command"] != "model"
            continue
        raw = match["target"]
        literal = raw[1:-1] if raw[0] in '{"' else raw
        if raw[0] != "{" and any(char in literal for char in "$[\\"):
            continue
        dependencies.append(("case-path", literal, line))
    return creates, geometry, dependencies


def literal_steps(source):
    constants = {}
    total = 0
    found = False
    for raw in source.splitlines():
        line = raw.strip().rstrip(";")
        if raw != raw.lstrip() or line.startswith("#"):
            continue
        assignment = re.fullmatch(r"set (\w+) ([0-9]+)", line)
        if assignment:
            constants[assignment[1]] = int(assignment[2])
        elif match := re.match(r"set (\w+)\b", line):
            constants.pop(match[1], None)
        if not re.search(r"(?<![\w:])analyze\s", line):
            continue
        match = re.match(
            r"(?:analyze|set \w+ \[analyze)\s+(\d+|\$\w+)(?=\s|\]|$)", line
        )
        if not match:
            return None
        token = match[1]
        steps = constants.get(token[1:]) if token.startswith("$") else int(token)
        if steps is None:
            return None
        total += steps
        found = True
    return total if found else None


def resolve_tcl(parent, kind, value, scripts):
    target = Path(os.path.abspath(parent.parent / value))
    current = Path(target.anchor)
    for part in target.parts[1:]:
        exact = current / part
        if exact.exists():
            current = exact
            continue
        try:
            matches = [
                path
                for path in current.iterdir()
                if path.name.casefold() == part.casefold()
            ]
        except OSError:
            return []
        if len(matches) != 1:
            return []
        current = matches[0]
    resolved = str(current.resolve())
    return [resolved] if resolved in scripts else []
