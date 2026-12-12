"""Launch the Strut GUI prototype."""

import argparse
import errno
import os
import shutil
import signal
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))


def find_strut():
    """$STRUT_BIN, then this checkout's build, then `strut` on PATH.

    `uv run` puts the project's `strut` launcher first on PATH, and that one
    only works after a `--python` solver build, so skip the environment's bin.
    """
    if os.environ.get("STRUT_BIN"):
        return os.environ["STRUT_BIN"]
    built = REPO / "build" / "strut" / "strut"
    if built.is_file():
        return str(built)
    env_bin = Path(sys.prefix, "bin")
    path = os.pathsep.join(
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and Path(entry) != env_bin
    )
    found = shutil.which("strut", path=path)
    if not found:
        raise SystemExit(
            "No strut binary found. Build one with "
            "`uv run python scripts/build_mojo_solver.py`, install one with "
            "`uv tool install strut-fea`, set STRUT_BIN, or use --engine fake."
        )
    return found


def main():
    from strut_gui.database import Database, default_database_path
    from strut_gui.engine import DispatchEngine
    from strut_gui.engine.fake import Fake
    from strut_gui.engine.output_files import OutputFiles
    from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI, resolve_tcl, scan_tcl
    from strut_gui.engine.strut_py import (
        StrutPython,
        find_python,
        resolve_python,
        scan_python,
    )
    from strut_gui.http_api import make_server
    from strut_gui.workspace import Workspace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("strut", "fake"), default="strut")
    parser.add_argument(
        "--database",
        type=Path,
        help="Local SQLite history and settings file",
        default=None,
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--python", default=os.environ.get("STRUT_PYTHON"))
    parser.add_argument(
        "--saved-runs",
        type=Path,
        help="Directory of saved run manifests and result files",
    )
    parser.add_argument("--root", type=Path, action="append", default=[])
    parser.add_argument("script", type=Path, nargs="?")
    args = parser.parse_args()

    web_root = HERE / "web" / "dist"
    if (
        not (web_root / "src" / "main.js").is_file()
        or not (web_root / "index.html").is_file()
    ):
        parser.error(
            "Build the GUI first: cd prototypes/gui/web && pnpm install --frozen-lockfile && pnpm build"
        )

    fixtures = REPO / "tests" / "fixtures"
    roots = [
        fixtures / name
        for name in ("multi_batch", "opensees", "strut_parity", "openseespy")
    ]
    roots.extend(args.root)
    if args.script:
        roots.append(args.script.resolve().parent)
    if args.engine == "fake":
        engine = Fake()
        probes = ()
    else:
        try:
            interpreter = find_python(args.python)
        except ValueError as exc:
            parser.error(str(exc))
        tcl = ProbeEngine(StrutCLI(find_strut()))
        python = ProbeEngine(StrutPython(interpreter))
        probes = (tcl, python)
        engine = DispatchEngine(tcl, {".tcl": tcl, ".py": python})
    # Demo sessions must never pollute real analysis history.
    scratch = (
        TemporaryDirectory(prefix="strut-demo-")
        if args.engine == "fake" and not args.database
        else None
    )
    database_path = (
        (
            args.database
            or (Path(scratch.name) / "demo.db" if scratch else default_database_path())
        )
        .expanduser()
        .resolve()
    )
    try:
        database = Database(database_path)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(f"Could not open {database_path}: {exc}")
    workspace = Workspace(
        engine,
        roots,
        OutputFiles(),
        {
            ".tcl": ("tcl", scan_tcl, resolve_tcl),
            ".py": ("python", scan_python, resolve_python),
        },
        saved_runs=args.saved_runs
        or (Path(scratch.name) / "runs" if scratch else None),
        database=database,
    )
    for probe in probes:
        probe.observe = workspace.observe
    try:
        server = make_server(workspace, web_root, args.port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        server = make_server(workspace, web_root, 0)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        with server:
            print(f"database: {database_path}")
            print(f"engine: {engine.version()} ({engine.binary or 'no solver'})")
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        workspace.close()
        if scratch:
            scratch.cleanup()


if __name__ == "__main__":
    main()
