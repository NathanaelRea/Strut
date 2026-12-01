"""OpenSeesPy-compatible commands backed by Strut's native CPU solver."""

import atexit as _atexit
import sys as _sys

from ._commands import COMMANDS as _COMMANDS, SUPPORTED as _SUPPORTED
from ._native import call as _call, close as _close


class OpenSeesError(Exception):
    """An OpenSees command failed. The diagnostic is written to stderr."""

    # The pinned OpenSeesPy wheel uses this qualified exception name.
    __module__ = "opensees"


def _error(message):
    print(message, file=_sys.stderr)
    return OpenSeesError("See stderr output")


def _command(name):
    if name == "version":

        def command(*args):
            return "3.8.0"
    elif name in _SUPPORTED:
        call = _call

        def command(*args):
            try:
                return call(name, args)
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
