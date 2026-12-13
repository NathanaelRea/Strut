"""Child process entry point for OpenSeesPy scripts."""

import builtins
import importlib
import importlib.util
import io
import json
import linecache
import math
import os
import runpy
import sys
import traceback
from contextlib import suppress
from functools import wraps
from operator import index as integer_index
from pathlib import Path
from time import sleep
from types import ModuleType

PROPERTY_COMMANDS = ("uniaxialMaterial", "nDMaterial", "section", "geomTransf")


class Inspected(BaseException):
    pass


def write_event(data, path=None):
    message = "@@gui " + json.dumps(data, allow_nan=False)
    if path is None:
        print(message, flush=True)
    else:
        with path.open("w") as stream:
            stream.write(message + "\n")


def hex_text(value):
    return str(value).encode().hex()


def observe_imports(script, edges):
    original_import = builtins.__import__
    original_module = importlib.import_module
    probe_file = __file__

    def record(frame, target):
        if not isinstance(target, str) or not target.endswith(".py"):
            return
        while frame and frame.f_code.co_filename.startswith(("<", probe_file)):
            frame = frame.f_back
        if frame:
            parent = frame.f_code.co_filename
            if os.path.isabs(parent) and parent != target:
                edges.setdefault((parent, os.path.abspath(target)), frame.f_lineno)

    def importing(name, globals=None, locals=None, fromlist=(), level=0):
        module = original_import(name, globals, locals, fromlist, level)
        qualified = name
        if level and globals and globals.get("__package__"):
            qualified = importlib.util.resolve_name(
                "." * level + name, globals["__package__"]
            )
        frame = sys._getframe(1)
        if qualified:
            parts = qualified.split(".")
            for end in range(1, len(parts) + 1):
                entry = sys.modules.get(".".join(parts[:end]))
                record(frame, getattr(entry, "__file__", None))
        for item in fromlist or ():
            entry = sys.modules.get(f"{qualified}.{item}")
            record(frame, getattr(entry, "__file__", None))
        return module

    def importing_module(name, package=None):
        module = original_module(name, package)
        record(sys._getframe(1), getattr(module, "__file__", None))
        return module

    reading_line = False

    def audit(event, args):
        nonlocal reading_line
        if event == "exec":
            target = args[0].co_filename
            if target != str(script) and target not in module_files:
                # runpy executes a code object directly. Ordinary imports are
                # also observed by the wrappers, where the caller is explicit.
                frame = sys._getframe(1)
                while frame and frame.f_code.co_filename.startswith(("<", probe_file)):
                    frame = frame.f_back
                if frame and frame.f_code.co_filename != target:
                    record(frame, target)
        elif event == "open" and not reading_line:
            path, mode, _ = args
            if (
                not isinstance(path, str)
                or not path.endswith(".py")
                or not mode
                or "r" not in mode
            ):
                return
            frame = sys._getframe(1)
            if frame.f_code.co_filename.startswith(("<", probe_file)):
                return
            # The compiled code for exec(open(...).read()) has filename
            # <string>. Observe the read at the user's call site.
            reading_line = True
            try:
                if "exec" in linecache.getline(
                    frame.f_code.co_filename, frame.f_lineno
                ):
                    record(frame, os.path.abspath(path))
            finally:
                reading_line = False

    module_files = {
        getattr(module, "__file__", None) for module in sys.modules.values()
    }
    builtins.__import__ = importing
    importlib.import_module = importing_module
    sys.addaudithook(audit)


class Probe:
    def __init__(self, ops, workdir, inspect, count, reactions, scriptdir):
        self.ops = ops
        self.native_recorder = ops.recorder
        self.query_errors = (
            AttributeError,
            RuntimeError,
            TypeError,
            ValueError,
            getattr(ops, "OpenSeesError", RuntimeError),
        )
        self.workdir = workdir
        self.inspect = inspect
        self.count = count
        self.reactions = reactions
        self.scriptdir = scriptdir
        self.recorder_files = {}
        self.domain = -1
        self.call = 0
        self.wiped()

    def file(self, name, extension, index=None):
        suffix = f"_{index}" if index is not None else ""
        return self.workdir / f"__gui_{name}{suffix}.{extension}"

    def wiped(self, *_):
        self.domain += 1
        self.armed = False
        self.user_recorders = set()
        self.file_recorders = []
        self.manual_record = False
        self.transient = False
        self.event_path = None
        self.patterns = {}
        self.excitation_axes = {}
        self.algorithm = self.test = ()
        self.member_loads = {}
        self.active_pattern = None
        self.frozen_patterns = set()
        self.series = {}
        self.regions = {}
        self.recipes = {}
        self.coupons = {}
        self.property_sources = {}
        self.section = None
        self.section_bases = {}
        self.springs = {}
        self.walls = {}
        self.planar = {}
        self.constraints = {}

    def load_factors(self):
        factors = {}
        for tag in self.patterns:
            try:
                factor = self.ops.getLoadFactor(tag)
            except self.query_errors:
                continue
            if math.isfinite(factor):
                factors[tag] = factor
        return factors

    def convergence(self):
        result = {}
        if self.algorithm:
            result["algorithmHex"] = hex_text(self.algorithm[0])
        if self.test:
            result["testHex"] = hex_text(self.test[0])
            if len(self.test) > 1 and self.test[0] != "FixedNumIter":
                tolerance = float(self.test[1])
                if math.isfinite(tolerance):
                    result["tolerance"] = tolerance
        return result

    def convergence_result(self):
        with suppress(*self.query_errors):
            iterations = self.ops.testIter()
            if type(iterations) is int and iterations > 0:
                result = {"iterations": iterations}
                with suppress(*self.query_errors):
                    norms = list(self.ops.testNorm())
                    if all(map(math.isfinite, norms)):
                        result["norms"] = norms
                return result
        return {}

    def definitions(self, stream):
        for tag, recorder in self.file_recorders:
            self.row(
                stream,
                "fileRecorder",
                json.dumps(
                    {
                        "args": recorder,
                        "tag": tag,
                        "active": tag in self.user_recorders,
                        "sequential": not self.manual_record,
                    }
                ),
            )
        for tag, loads in self.member_loads.items():
            if tag not in self.patterns:
                continue
            series = self.series.get(self.patterns[tag][1], "")
            if tag in self.frozen_patterns:
                series = "Constant"
            for args in loads:
                self.row(stream, "memberLoad", tag, series, self.words(args))

        for tag, kind in self.series.items():
            self.row(stream, "series", tag, kind)
        for tag, (kind, series) in self.patterns.items():
            self.row(stream, "pattern", tag, kind, series)
        for tag, (args, nodes, elements) in self.regions.items():
            self.row(
                stream,
                "region",
                tag,
                self.words(args),
                self.words(nodes),
                self.words(elements),
            )

    @staticmethod
    def row(stream, *items):
        stream.write("\t".join(map(str, items)) + "\n")

    @staticmethod
    def words(items):
        return " ".join(map(str, items))

    def metadata(self):
        with self.file("metadata", "txt", self.domain).open("w") as stream:
            for tag, args in self.coupons.items():
                self.row(stream, "coupon", tag, *args)
            for (name, tag), (file, line) in self.property_sources.items():
                self.row(
                    stream, "property-source", name, tag, os.fsencode(file).hex(), line
                )
            for tag, recipes in self.recipes.items():
                for name, args in recipes:
                    self.row(stream, "fiber", tag, name, *args)
            for tag, base in self.section_bases.items():
                self.row(stream, "section-base", tag, base)
            for tag, dirs in self.springs.items():
                self.row(stream, "spring", tag, self.words(dirs))
            for tag, args in self.walls.items():
                self.row(stream, "wall", tag, *args)
            for tag, (thickness, material) in self.planar.items():
                self.row(stream, "planar", tag, thickness, material)
            for retained in self.ops.getRetainedNodes():
                for follower in self.ops.getConstrainedNodes(retained):
                    kind = self.constraints.get((retained, follower), "constraint")
                    self.row(stream, "constraint", kind, retained, follower)
            self.definitions(stream)
            for pattern in self.patterns:
                with suppress(self.ops.OpenSeesError):
                    tags = self.ops.getNodeLoadTags(pattern)
                    if tags:
                        values = self.ops.getNodeLoadData(pattern)
                        self.row(
                            stream,
                            "load",
                            pattern,
                            self.words(tags),
                            self.words(values),
                        )

    def model(self):
        tags = self.ops.getNodeTags()
        if not tags:
            return 0
        ndm = self.ops.getNDM()[0]
        self.ops.printModel(
            "-JSON", "-file", str(self.file("model", "json", self.domain))
        )
        self.metadata()
        fixed = [
            {"node": node, "dofs": self.ops.getFixedDOFs(node)}
            for node in self.ops.getFixedNodes()
        ]
        write_event(
            {
                "kind": "model",
                "domain": self.domain,
                "ndm": ndm,
                "tags": tags,
                "fixed": fixed,
                "transient": self.transient,
            }
        )
        return ndm

    def modes(self, ndm):
        if not self.count or not ndm:
            return
        tags = self.ops.getNodeTags()
        eigenvalues = self.ops.eigen(self.count)
        for index, value in enumerate(eigenvalues, 1):
            with self.file("mode", "txt", index).open("w") as stream:
                print(value, file=stream)
                for tag in tags:
                    print(*self.ops.nodeEigenvector(tag, index)[:ndm], file=stream)
        with suppress(self.ops.OpenSeesError):
            result = self.ops.modalProperties("-return")
            self.file("modal", "json").write_text(json.dumps(result))

    def analyze(self, original, *args, **kwargs):
        if not self.armed:
            ndm = self.model()
            if self.inspect:
                self.modes(ndm)
                raise Inspected
            if ndm:
                self.armed = True
                self.event_path = self.file("events", "pipe", self.domain)
                while not self.event_path.exists():
                    sleep(0.005)
                dofs = list(range(1, ndm + 1))
                self.native_recorder(
                    "Node",
                    "-file",
                    str(self.file("disp", "pipe", self.domain)),
                    "-closeOnWrite",
                    "-precision",
                    17,
                    "-time",
                    "-node",
                    *self.ops.getNodeTags(),
                    "-dof",
                    *dofs,
                    "disp",
                )
                fixed = self.ops.getFixedNodes()
                if self.reactions and fixed:
                    self.native_recorder(
                        "Node",
                        "-file",
                        str(self.file("reaction", "out", self.domain)),
                        "-closeOnWrite",
                        "-precision",
                        17,
                        "-time",
                        "-node",
                        *fixed,
                        "-dof",
                        *dofs,
                        "reaction",
                    )
                for specification in json.loads(
                    self.file("capture", "json", self.domain).read_text()
                ):
                    self.native_recorder(*specification)
        self.call += 1
        with self.file("definitions", "txt", self.call).open("w") as stream:
            self.definitions(stream)
        command = f"analyze({', '.join(map(repr, args))})"
        steps = args[0] if args and isinstance(args[0], int) else None
        write_event(
            {
                "kind": "analyze-start",
                "commandHex": hex_text(command),
                "steps": steps,
                "definitions": self.call,
                "loadFactors": self.load_factors(),
                "time": self.ops.getTime(),
                "excitationAxes": self.excitation_axes,
            },
            self.event_path,
        )
        rc = -1
        convergence = self.convergence()
        try:
            rc = original(*args, **kwargs)
            # A linear solve can leave a previously configured test's history intact.
            if (
                steps
                and steps > 0
                and rc not in {-1, -2}
                and self.algorithm[:1] != ("Linear",)
            ):
                convergence.update(self.convergence_result())
        finally:
            self.finish_analysis(rc, convergence)
        return rc

    def finish_analysis(self, rc, convergence):
        write_event(
            {
                "kind": "analyze",
                "rc": rc,
                "time": self.ops.getTime(),
                "call": self.call,
                "loadFactors": self.load_factors(),
                "convergence": convergence,
            },
            self.event_path,
        )
        if self.event_path:
            ack = self.file("stage", "ack", self.call)
            while not ack.exists():
                sleep(0.002)

    def command(self, name, original):
        @wraps(original)
        def wrapped(*args, **kwargs):
            if name == "analyze":
                return self.analyze(original, *args, **kwargs)
            if name == "eigen" and self.inspect and self.ops.getNodeTags():
                self.modes_at_eigen(original)
            if name == "recorder":
                return self.user_recorder(original, args, kwargs)
            if name == "remove" and args == ("recorders",) and self.armed:
                for tag in sorted(self.user_recorders):
                    original("recorder", tag)
                self.user_recorders.clear()
                return None
            result = original(*args, **kwargs)
            if name in PROPERTY_COMMANDS and len(args) >= 2:
                with suppress(TypeError):
                    # The solver converts property tags to signed 32-bit integers.
                    tag = (integer_index(args[1]) + 2**31) % 2**32 - 2**31
                    key = name, tag
                    frame = sys._getframe(1)
                    file = frame.f_code.co_filename
                    if os.path.isabs(file):
                        self.property_sources[key] = file, frame.f_lineno
                    else:
                        self.property_sources.pop(key, None)
            self.record(name, args)
            return result

        return wrapped

    def modes_at_eigen(self, original):
        # An eigen-only script can be opened before an expensive eigen solve.
        self.ops.eigen = original
        self.modes(self.model())
        raise Inspected

    def user_recorder(self, original, args, kwargs):
        args = self.recorder_paths(args)
        result = original(*args, **kwargs)
        if type(result) is int and result >= 0:
            self.user_recorders.add(result)
            if args and args[0].lower() in {"element", "node"} and "-file" in args:
                output = Path(args[args.index("-file") + 1])
                if output.is_relative_to(self.workdir):
                    args = list(args)
                    args[args.index("-file") + 1] = output.relative_to(
                        self.workdir
                    ).as_posix()
                    self.file_recorders.append((result, args))
        return result

    def open_file(self, original):
        @wraps(original)
        def opened(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                key = os.path.abspath(os.fsdecode(file))
                file = self.recorder_files.get(key, file)
            return original(file, *args, **kwargs)

        return opened

    def recorder_paths(self, args):
        args = list(args)
        for flag in ("-file", "-fileAdd", "-xml", "-binary"):
            if flag in args:
                index = args.index(flag) + 1
                if index >= len(args):
                    continue
                path = Path(args[index])
                if path.is_absolute() and not path.is_relative_to(self.scriptdir):
                    continue
                if path.is_absolute():
                    path = path.relative_to(self.scriptdir)
                target = self.workdir / path
                if not target.resolve().is_relative_to(self.workdir):
                    target = self.workdir / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                self.recorder_files[str(self.scriptdir / path)] = target
                args[index] = str(target)
        return tuple(args)

    def record(self, name, args):
        if name == "record":
            self.manual_record = True
            self.file("manual_record", "flag").touch()
        if name == "remove" and len(args) == 2:
            if args[0] == "recorder":
                self.user_recorders.discard(args[1])
            elif args[0] == "loadPattern":
                self.patterns.pop(args[1], None)
                self.excitation_axes.pop(args[1], None)
                self.member_loads.pop(args[1], None)
                self.frozen_patterns.discard(args[1])
            elif args[0] == "timeSeries":
                self.series.pop(args[1], None)
        elif name == "wipe":
            self.wiped()
        elif name == "wipeAnalysis":
            self.algorithm = self.test = ()
        elif (
            name == "uniaxialMaterial"
            and len(args) >= 2
            and args[0]
            in ("Hysteretic", "Steel01", "Steel02", "Concrete01", "Concrete02")
        ):
            kind, tag, *params = args
            with suppress(TypeError, ValueError, OverflowError):
                self.coupons[integer_index(tag)] = (kind, *map(float, params))
        elif name in {"algorithm", "test"}:
            setattr(self, name, args)
        elif name == "analysis":
            self.transient = str(args[0]).endswith("Transient")
        elif name == "timeSeries":
            self.series[args[1]] = args[0]
        elif name == "pattern":
            kind, tag, *rest = args
            series = ""
            self.excitation_axes.pop(tag, None)
            if kind == "Plain" and rest:
                series = rest[0]
            elif kind == "UniformExcitation":
                self.excitation_axes[tag] = int(rest[0]) - 1
                for option in ("-accel", "-acceleration"):
                    if option in rest:
                        series = rest[rest.index(option) + 1]
                        break
            self.patterns[tag] = kind, series
            self.active_pattern = tag
        elif name == "eleLoad":
            self.member_loads.setdefault(self.active_pattern, []).append(args)
        elif name == "loadConst":
            self.frozen_patterns.update(self.patterns)
        elif name == "region" and len(args) > 1:
            self.regions[args[0]] = (
                args[1:],
                self.ops.getNodeTags(),
                self.ops.getEleTags(),
            )
        elif name == "section":
            kind, tag, *_ = args
            self.section = tag
            if kind == "Aggregator" and "-section" in args:
                self.section_bases[tag] = args[args.index("-section") + 1]
        elif name in {"patch", "layer"} and self.section is not None:
            self.recipes.setdefault(self.section, []).append((name, args))
        elif name == "element" and len(args) > 1:
            self.walls.pop(args[1], None)
            if "mvlem" in str(args[0]).lower() or args[0] == "E_SFI":
                self.walls[args[1]] = args[2:]
            self.planar.pop(args[1], None)
            if (at := PLANAR_ARGS.get(args[0])) and max(at) < len(args):
                self.planar[args[1]] = args[at[0]], args[at[1]]
        if (
            name == "element"
            and args[0] in {"zeroLength", "twoNodeLink"}
            and "-dir" in args
        ):
            directions = []
            for arg in args[args.index("-dir") + 1 :]:
                if str(arg).lstrip("-").isdigit():
                    directions.append(arg)
                else:
                    break
            self.springs[args[1]] = directions
        elif name in {"equalDOF", "equalDOF_Mixed", "rigidLink", "rigidDiaphragm"}:
            tags = args if name.startswith("equalDOF") else args[1:]
            followers = tags[1:] if name == "rigidDiaphragm" else tags[1:2]
            for follower in followers:
                self.constraints[(tags[0], follower)] = name.removesuffix("_Mixed")


# Thickness and material argument indices from the OpenSees 3.8.0 parsers.
PLANAR_ARGS = {
    **dict.fromkeys(("quad", "stdQuad", "enhancedQuad"), (6, 8)),
    **dict.fromkeys(("bbarQuad", "mixedQuad", "quadUP", "bbarQuadUP"), (6, 7)),
    "quad8n": (10, 12),
    "quad9n": (11, 13),
    "tri6n": (8, 10),
    "9_4_QuadUP": (11, 12),
    **dict.fromkeys(("tri31", "Tri31"), (5, 7)),
    **dict.fromkeys(("SSPquad", "SSPQuad"), (8, 6)),
    **dict.fromkeys(("SSPquadUP", "SSPQuadUP"), (7, 6)),
}


def main():
    script, workdir = map(Path, sys.argv[1:3])
    inspect, count, reactions = map(int, sys.argv[3:])
    edges = {}
    try:
        from strut import opensees as ops

        package = ModuleType("openseespy")
        package.__path__ = []
        package.opensees = ops
        sys.modules["openseespy"] = package
        sys.modules["openseespy.opensees"] = ops
        probe = Probe(ops, workdir, inspect, count, reactions, script.parent)
        for name in (
            "analyze",
            "wipe",
            "wipeAnalysis",
            "algorithm",
            "test",
            "eigen",
            "analysis",
            "timeSeries",
            "eleLoad",
            "loadConst",
            "pattern",
            "region",
            *PROPERTY_COMMANDS,
            "patch",
            "layer",
            "element",
            "equalDOF",
            "equalDOF_Mixed",
            "rigidLink",
            "rigidDiaphragm",
            "recorder",
            "record",
            "remove",
        ):
            if hasattr(ops, name):
                setattr(ops, name, probe.command(name, getattr(ops, name)))
        sys.path[0] = str(script.parent)
        sys.argv = [str(script)]
        observe_imports(script, edges)
        builtins.open = probe.open_file(builtins.open)
        io.open = probe.open_file(io.open)
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            if exc.code:
                raise
        if inspect:
            probe.modes(probe.model())
        return 0
    except Inspected:
        return 0
    except (Exception, SystemExit, KeyboardInterrupt) as exc:  # noqa: BLE001
        frames = [
            {"file": frame.filename, "line": frame.lineno, "name": frame.name}
            for frame in traceback.extract_tb(exc.__traceback__)
            if not frame.filename.startswith(("<", __file__))
        ]
        location = next(
            (
                frame
                for frame in reversed(frames)
                if frame["file"] == str(script)
                or (
                    Path(frame["file"]).is_absolute()
                    and not Path(frame["file"]).is_relative_to(sys.base_prefix)
                    and not Path(frame["file"]).is_relative_to(sys.prefix)
                )
            ),
            {"file": str(script), "line": None},
        )
        if isinstance(exc, SyntaxError) and exc.filename:
            location = {"file": exc.filename, "line": exc.lineno}
        message = str(exc) or type(exc).__name__
        if isinstance(exc, ImportError):
            message = f"{message} (module {exc.name or 'unknown'}, interpreter {sys.executable})"
        trace = "".join(traceback.format_exception(exc))
        write_event(
            {
                "kind": "error",
                "messageHex": hex_text(message),
                "traceHex": hex_text(trace),
                "fileHex": hex_text(location["file"]),
                "line": location["line"],
                "frames": frames,
            }
        )
        print(trace, file=sys.stderr, end="")
        return 1
    finally:
        write_event(
            {
                "kind": "dependencies",
                "edges": [
                    [parent, target, line] for (parent, target), line in edges.items()
                ],
            }
        )


if __name__ == "__main__":
    sys.exit(main())
