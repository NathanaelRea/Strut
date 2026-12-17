"""OpenSeesPy-compatible commands backed by Strut's native solver."""

import atexit as _atexit
import os as _os
import sys as _sys

from . import _optimize
from ._commands import COMMANDS as _COMMANDS
from ._commands import SUPPORTED as _SUPPORTED
from ._cpu import check_cpu as _check_cpu
from ._parallel import connect as _connect

_check_cpu()
_directory = _optimize.directory(gpu=_os.environ.get("STRUT_BACKEND") == "gpu")

if _os.environ.get("STRUT_BACKEND") == "gpu":
    from ._gpu import prepare as _prepare_gpu

    _prepare_gpu()

# Mojo discovers libpython during import. Point it at the running interpreter
# so an unactivated virtual environment does not need Python on PATH.
_use_current_python = (
    bool(_sys.executable)
    and "MOJO_PYTHON" not in _os.environ
    and "MOJO_PYTHON_LIBRARY" not in _os.environ
)
if _use_current_python:
    _os.environ["MOJO_PYTHON"] = _sys.executable
try:
    if _directory != _optimize._PACKAGE:
        try:
            _optimize.load_extension(_directory)
        except (ImportError, OSError) as _error:
            print(f"Using the bundled Python extension. {_error}", file=_sys.stderr)
    from ._native import call as _call
    from ._native import close as _close
finally:
    if _use_current_python:
        _os.environ.pop("MOJO_PYTHON", None)
del _use_current_python

_parallel = _connect(_call)


OpenSeesParameter = {}


class OpenSeesError(Exception):
    """An OpenSees command failed. The diagnostic is written to stderr."""

    # The pinned OpenSeesPy wheel uses this qualified exception name.
    __module__ = "opensees"


_log_file = None
_log_echo = True


def _write_diagnostic(message):
    if _log_echo:
        _sys.stderr.write(message)
    if _log_file is not None:
        _log_file.write(message)
        _log_file.flush()


def _error(message):
    _write_diagnostic(message + "\n")
    return OpenSeesError("See stderr output" if _log_echo else "See log file")


def _configure_log(*args):
    global _log_file, _log_echo
    if not args:
        raise _error("WARNING logFile fileName? - no filename supplied")
    if not isinstance(args[0], str):
        raise _error("WARNING: invalid string input")
    if _log_file is not None:
        _log_file.close()
    _log_echo = "-noEcho" not in args[1:]
    try:
        _log_file = open(
            args[0], "a" if "-append" in args[1:] else "w", encoding="utf-8"
        )
    except (OSError, ValueError):
        # StandardStream checks badbit rather than failbit after opening the file.
        _log_file = None


def _broadcast(*args):
    if not args:
        raise _error("WARNING: need data")
    # Rank zero already owns the payload. A single nonnumeric object follows
    # OpenSeesPy's string fallback, which supplies an empty string for other types.
    if len(args) > 1:
        try:
            for value in args:
                if not isinstance(value, (int, float)):
                    raise TypeError
                float(value)
        except (TypeError, OverflowError, ValueError):
            raise _error("WARNING: data is string and size must be 1") from None


def _peer_command(name, args):
    sending = name == "send"
    if not args:
        usage = "send <'-pid' pid> data" if sending else "recv '-pid' pid"
        raise _error(f"WARNING: need {usage}")
    if not isinstance(args[0], str) or args[0].strip() != "-pid":
        raise _error("WARNING: -pid is required")
    if len(args) == 1:
        raise _error("WARNING: need pid" if sending else "WANRING: need pid")
    peer = args[1]
    if isinstance(peer, int) and -_sys.maxsize - 1 <= peer <= _sys.maxsize:
        peer = (peer + (1 << 31)) % (1 << 32) - (1 << 31)
        raise _error(f"WARNING: invalid pid {peer}")
    if sending:
        raise _error("WARNING: failed to get pid")
    if isinstance(peer, str) and peer.strip() == "ANY":
        raise _error("WARNING: ANY pid is no longer available")
    raise _error("WARNING: Invalid pid")


def _command(name):
    if name in ("version", "pyversion"):

        def command(*args):
            return "3.8.0.0" if name == "pyversion" else "3.8.0"
    elif name in ("getPID", "getNP"):

        def command(*args):
            if _parallel is not None:
                return _parallel.rank if name == "getPID" else _parallel.size
            return 0 if name == "getPID" else 1
    elif name == "logFile":
        command = _configure_log
    elif name == "Bcast":

        def command(*args):
            if _parallel is not None:
                raise _error("Bcast is unavailable for MPI truss models")
            return _broadcast(*args)
    elif name in ("send", "recv"):

        def command(*args):
            if _parallel is not None:
                raise _error(f"{name} is unavailable for MPI truss models")
            return _peer_command(name, args)
    elif name in ("build", "barrier", "partition"):

        def command(*args):
            if _parallel is not None:
                if name == "barrier":
                    _parallel.comm.Barrier()
                elif name == "partition":
                    raise _error("partition is unavailable for MPI truss models")
            # OPS_buildModel and single-process barrier and partition have no domain effects.
    elif name == "setNumThreads":

        def command(*args):
            if not args or not isinstance(args[0], int):
                raise _error("setNumThreads expects an integer")
            _os.environ["STRUT_THREADS"] = str(max(1, args[0]))
    elif name == "setMaxOpenFiles":

        def command(*args):
            if not args:
                raise _error("WARNING want maxNumFiles")
            if not isinstance(args[0], int):
                raise _error("setMaxOpenFiles expects an integer")
            _write_diagnostic(
                "setMaxOpenFiles FAILED: - command not available on this machine"
            )
    elif name == "setPrecision":

        def command(*args):
            # The pinned Python error stream formats numbers independently of StandardStream.
            if not args:
                raise _error(
                    "WARNING setPrecision precision? - no precision value supplied"
                )
            if not isinstance(args[0], int) or not (
                -_sys.maxsize - 1 <= args[0] <= _sys.maxsize
            ):
                raise _error(
                    "WARNING setPrecision precision? - error reading precision value supplied"
                )
    elif name in _SUPPORTED:
        call = _call if _parallel is None else _parallel.dispatch

        def command(*args):
            try:
                if name in ("start", "stop"):
                    args = ()
                elif (
                    name == "numberer"
                    and args
                    and isinstance(args[0], str)
                    and args[0].strip() in ("ParallelPlain", "ParallelRCM")
                ):
                    args = args[:1]
                result = call(name, args)
                if name == "defaultUnits":
                    namespace = vars(_sys.modules["__main__"])
                    for key, value in zip(result[::2], result[1::2], strict=True):
                        namespace[key] = float(value)
                    return None
                return result
            except Exception as exc:
                raise _error(f"{name}: {exc}") from None
    else:

        def command(*args):
            raise _error(f"unsupported in strut: {name}")

    command.__name__ = command.__qualname__ = name
    return command


__all__ = ["OpenSeesError", *_COMMANDS]
globals().update((name, _command(name)) for name in _COMMANDS)
_atexit.register(_close)
