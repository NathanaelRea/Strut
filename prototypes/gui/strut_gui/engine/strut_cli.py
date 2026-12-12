"""Drive Strut through its public Tcl CLI."""

import json
import math
import os
import re
import subprocess
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from math import cos, dist, fsum, radians, sin
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from sys import byteorder
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from ..domain import (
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
    fiber_refusal,
)

PROBE = Path(__file__).with_name("probe.tcl")
FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def tcl_string(path):
    # Hex keeps arbitrary filenames out of Tcl syntax.
    return f"[encoding convertfrom utf-8 [binary decode hex {os.fsencode(path).hex()}]]"


class StrutCLI:
    name = "strut"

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
                    model.shapes[index] = pack_vectors(values, model.geometry)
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
        if threads is not None:
            env["STRUT_THREADS"] = str(threads)
        args, cwd = self.probe.launch(script, workdir, inspect, count, capture)
        with (
            DefaultSelector() as selector,
            subprocess.Popen(
                args,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            ) as process,
        ):
            reader = _RunReader(script, workdir, selector, emit, inspect, capture or {})
            reader.register(process.stdout.fileno(), "stdout")
            reader.register(process.stderr.fileno(), "stderr")
            try:
                while reader.has_process_streams or process.poll() is None:
                    if cancel.is_set() and process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                    for key, _ in selector.select(0.1):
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
                    raw_fibres = sum(rec.raw_width for rec in recorders if rec.fiber)
                    if reason := fiber_refusal(raw_fibres):
                        raise ValueError(reason)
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
                self.started = monotonic()
                self.step = self.reported_step = 0
                self.emit(self.active)
            case "analyze":
                if self.active is not None:
                    # Every recorder write precedes the analyze-leave marker.
                    # Drain the other FIFOs before checking the stage boundary.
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
                        )
                    )
                    self.active = None
                    if self.recorder is not None:
                        (self.workdir / f"__gui_stage_{data['call']}.ack").touch()

    def frame(self, line):
        width = self.geometry.ndm
        fields = line.split()
        if len(fields) != 1 + width * len(self.geometry.nodeIds):
            return
        try:
            time = float(fields[0])
            values = pack_vectors(map(float, fields[1:]), self.geometry)
        except ValueError:
            return
        self.time = time if math.isfinite(time) else 0.0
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
        if (
            self.active is None
            or self.step == self.reported_step
            or now - self.reported_at < 0.25
        ):
            return
        self.emit(
            Progress(
                self.call,
                self.step,
                self.active.steps,
                self.time,
                self.frames,
                self.step / max(now - self.started, 0.001),
            )
        )
        self.reported_at = now
        self.reported_step = self.step


def pack_vectors(numbers, geometry):
    width = geometry.ndm
    values = array(
        "f",
        (value if -FLOAT32_MAX <= value <= FLOAT32_MAX else 0.0 for value in numbers),
    )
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
    recipes = defaultdict(list)
    for line in metadata.decode().splitlines():
        category, *fields = line.split("\t")
        if category == "constraint":
            kind, retained, follower = fields
            constraints[kind, int(retained)].append(int(follower))
        elif category == "fiber":
            tag, *command = fields
            recipes[tag].append(command)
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
        if tag in spring_directions:
            row["directions"] = spring_directions[tag]
        tags = list(map(int, row.pop("nodes")))
        element = {"id": tag, "type": kind, "nodes": tags, "props": row}
        if len(tags) == 2 and all(node in nodes for node in tags):
            element["length"] = dist(*(nodes[node]["coords"] for node in tags))
        elements[tag] = element

    geometry = Geometry(
        ndm,
        data["tags"],
        coords,
        [Element(ele["id"], ele["type"], ele["nodes"]) for ele in elements.values()],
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
            {**property_row(row), "kind": kind}
            for key, kind in (("uniaxialMaterials", "uniaxial"), ("ndMaterials", "nd"))
            for row in source.get(key, [])
        ],
        "sections": [],
        "transforms": [
            property_row(row) for row in source.get("crdTransformations", [])
        ],
    }
    fibers = {}
    for row in source.get("sections", []):
        section = property_row(row)
        tag = section["tag"]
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


def property_row(row):
    return {**row, "tag": str(row["name"])}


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


BEAMS = {
    "elasticbeam2d",
    "elasticbeam3d",
    "elasticbeamcolumn2d",
    "elasticbeamcolumn3d",
    "elasticforcebeamcolumn2d",
    "elasticforcebeamcolumn3d",
    "dispbeamcolumn2d",
    "dispbeamcolumn3d",
    "forcebeamcolumn2d",
    "forcebeamcolumn3d",
}
TRUSSES = {"truss", "corottruss"}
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


# A static hint for literal commands. The execution probe handles Tcl
# substitution, generated commands and commands inside procedure bodies.
_TCL_CATALOG = re.compile(
    r"(?m)(?:^[ \t]*|;[ \t]*|\[|\{[ \t]+)(?:::)?"
    r"(?:(?P<model>model)(?=[ \t])|source[ \t]+(?:-encoding[ \t]+\S+[ \t]+)?"
    r'(?P<target>\{[^{}\n]+\}|"[^"\n]+"|[^\s;\[\]{}"]+))'
)


def scan_tcl(path):
    source = path.read_text(errors="replace")
    creates = False
    dependencies = []
    previous = 0
    line = 1
    for match in _TCL_CATALOG.finditer(source):
        start = match.start()
        line += source.count("\n", previous, start)
        previous = start
        if source[source.rfind("\n", 0, start) + 1 : start].lstrip().startswith("#"):
            continue
        if match["model"]:
            creates = True
            continue
        raw = match["target"]
        literal = raw[1:-1] if raw[0] in '{"' else raw
        if raw[0] != "{" and any(char in literal for char in "$[\\"):
            continue
        dependencies.append(("case-path", literal, line))
    return creates, dependencies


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
