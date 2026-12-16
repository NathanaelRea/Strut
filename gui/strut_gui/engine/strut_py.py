"""Configure the shared probe engine for the Strut OpenSeesPy shim."""

import ast
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

INSTALL = (
    "Install a Python interpreter with strut.opensees using "
    "'uv tool install strut-fea' or 'uv run python scripts/build_mojo_solver.py --python'."
)


class StrutPython:
    name = "strut-python"
    supports_analysis_trace = True

    def __init__(self, binary):
        self.binary = binary
        self._version = None

    def version(self):
        if self.binary is None:
            return "unavailable"
        if self._version is None:
            result = subprocess.run(
                [
                    self.binary,
                    "-c",
                    "from importlib.metadata import version; print(version('strut-fea'))",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self._version = (
                result.stdout.strip()
                if result.returncode == 0
                else "version unavailable"
            )
        return f"strut {self._version}"

    def launch(self, script, workdir, inspect, count, capture):
        if self.binary is None:
            raise ValueError(f"OpenSeesPy engine unavailable. {INSTALL}")
        return [
            self.binary,
            str(Path(__file__).with_name("probe.py")),
            str(script),
            str(workdir),
            str(int(inspect)),
            str(count),
            str(int(bool(capture))),
        ], script.parent

    def estimate_steps(self, script):
        tree = parse_python(script)
        if tree is None:
            return None
        # Count only top-level literal calls. Loops, helpers and conditional
        # analysis stages are measured when a run completes.
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and dotted(node.func).split(".")[-1] == "analyze"
        ]
        top_level = {
            child
            for statement in tree.body
            if isinstance(statement, (ast.Expr, ast.Assign))
            for child in (statement.value,)
        }
        if not calls or any(
            node not in top_level
            or not node.args
            or not isinstance(node.args[0], ast.Constant)
            or type(node.args[0].value) is not int
            or node.args[0].value <= 0
            for node in calls
        ):
            return None
        return sum(node.args[0].value for node in calls)

    def participation(self, workdir):
        path = workdir / "__gui_modal.json"
        if not path.is_file():
            return {}
        result = {}
        for name, values in json.loads(path.read_text()).items():
            for prefix, key in (
                ("partiMassRatiosCumu", "cumulativeParticipationMassRatios"),
                ("partiMassRatios", "participationMassRatios"),
            ):
                if name.startswith(prefix):
                    for index, value in enumerate(values, 1):
                        if not math.isfinite(value):
                            continue
                        result.setdefault(index, {}).setdefault(key, {})[
                            name.removeprefix(prefix)
                        ] = value
                    break
        return result


def find_python(setting):
    if setting:
        candidates = [setting]
    else:
        candidates = [sys.executable]
        for directory in os.get_exec_path():
            launcher = Path(directory) / "strut"
            if not launcher.is_file():
                continue
            with launcher.open("rb") as stream:
                shebang = stream.read(512).split(b"\n", 1)[0]
            if shebang.startswith(b"#!"):
                parts = shebang[2:].decode(errors="replace").split()
                if parts and "python" in Path(parts[-1]).name:
                    candidates.append(parts[-1])
            candidates.append(str(launcher.resolve().with_name("python")))
    for candidate in dict.fromkeys(candidates):
        binary = shutil.which(candidate)
        if (
            binary
            and subprocess.run(
                [binary, "-c", "import strut.opensees"],
                check=False,
                env={**os.environ, "STRUT_BACKEND": "cpu"},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        ):
            # Resolving the interpreter symlink would discard its venv.
            return str(Path(binary).absolute())
    if setting:
        raise ValueError(f"{setting} could not import strut.opensees. {INSTALL}")
    return None


def parse_python(path):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(path.read_bytes(), filename=str(path))
    except (SyntaxError, ValueError, OSError):
        return None


def scan_python(path):
    tree = parse_python(path)
    if tree is None:
        return False, False, []
    nodes = list(ast.walk(tree))
    aliases = {"ops"}
    commands = {"model", "node", "mesh", "block2D", "block3D"}
    names = {}
    dependencies = []
    dynamic_calls = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                dependencies.append(("module", alias.name, node.lineno))
                if alias.name in {"runpy", "importlib"} and alias.asname:
                    dynamic_calls[alias.asname] = alias.name
                if alias.name in {"openseespy.opensees", "strut.opensees"}:
                    aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            namespec = "." * node.level + module
            if module:
                dependencies.append(("module", namespec, node.lineno))
            for alias in node.names:
                if alias.name != "*":
                    prefix = namespec + ("." if module else "")
                    dependencies.append(("module", prefix + alias.name, node.lineno))
                if module in {"runpy", "importlib"} and alias.asname:
                    dynamic_calls[alias.asname] = f"{module}.{alias.name}"
                if module in {
                    "openseespy.opensees",
                    "strut.opensees",
                }:
                    if alias.name == "*":
                        names.update({cmd: cmd for cmd in commands})
                    elif alias.name in commands:
                        names[alias.asname or alias.name] = alias.name
                if module in {"openseespy", "strut"} and alias.name == "opensees":
                    aliases.add(alias.asname or "opensees")
    names.update({f"{alias}.{cmd}": cmd for alias in aliases for cmd in commands})
    creates = geometry = False
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func)
        head, dot, member = name.partition(".")
        name = dynamic_calls.get(head, head) + dot + member
        # Helpers may receive the shim as an ops parameter.
        if name in names:
            creates |= names[name] == "model"
            geometry |= names[name] != "model"
        if not node.args:
            continue
        arg = node.args[0]
        if name == "exec":
            if not isinstance(arg, ast.Call):
                continue
            if dotted(arg.func) == "open" and arg.args:
                arg = arg.args[0]
            elif dotted(arg.func) == "open.read" and isinstance(
                arg.func.value, ast.Call
            ):
                arg = arg.func.value.args[0] if arg.func.value.args else None
            else:
                continue
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            continue
        if name in {"runpy.run_path", "run_path", "exec"}:
            dependencies.append(("path", arg.value, node.lineno))
        elif name in {
            "runpy.run_module",
            "run_module",
            "importlib.import_module",
            "import_module",
            "__import__",
        }:
            module = arg.value
            if module.startswith(".") and len(node.args) > 1:
                package = node.args[1]
                if isinstance(package, ast.Constant) and isinstance(package.value, str):
                    from importlib.util import resolve_name

                    try:
                        module = resolve_name(module, package.value)
                    except ImportError:
                        continue
            dependencies.append(("module", module, node.lineno))
    return creates, geometry, dependencies


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return dotted(node.func)
    return ""


def resolve_python(parent, kind, value, scripts):
    folder = parent.parent
    if kind == "path":
        target = str((folder / value).resolve())
        return [target] if target in scripts else []
    level = len(value) - len(value.lstrip("."))
    if level:
        for _ in range(level - 1):
            folder = folder.parent
        bases = [folder]
    else:
        bases = [folder]
        while str(folder / "__init__.py") in scripts:
            folder = folder.parent
            bases.append(folder)
    parts = value.lstrip(".").split(".")
    for base in bases:
        result = []
        for count in range(1, len(parts) + 1):
            module = base.joinpath(*parts[:count])
            package = str(module / "__init__.py")
            file = str(module.with_suffix(".py"))
            if package in scripts:
                result.append(package)
            elif file in scripts:
                result.append(file)
                break
        if result:
            return result
    return []
