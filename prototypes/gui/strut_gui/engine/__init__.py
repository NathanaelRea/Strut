"""Solver and recorder seams.

inspect returns a model snapshot or raises with diagnostics. run emits records on the
calling thread. Each Model starts a frame series. Frame carries one timestamp
and 3N finite little-endian float32 values in nodeIds order. AnalyzeStart identifies
a call, Progress reports commits from that call (at most 4 Hz), and Analyze ends
it. Progress can carry a monitor delta, and Analyze carries the final monitor.
Call numbers span the run, while event frame counts refer to the series.

layouts resolves capture options to a static field layout for an inspected
model. During a run CaptureLayouts follows Model. CaptureRow carries a
domain step, time and fixed-width float32 row. CaptureMetadata updates
executed model definitions. CaptureStopped marks an invalid recorder.

The workspace supplies the output directory, worker count, cancellation
flag and normalized capture options. The engine reaps its subprocess before returning an exit
code. The workspace owns frame storage, final status, and file retention.
The launcher also injects a recorder reader with list(workdir) and
read(workdir, name, cols, max_rows) methods.
"""

from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Protocol

from ..domain import (
    Analyze,
    AnalyzeStart,
    CaptureLayouts,
    CaptureMetadata,
    CaptureOption,
    CaptureRow,
    CaptureStopped,
    FieldLayout,
    Frame,
    Log,
    Model,
    ModelDetails,
    Progress,
    TclError,
)


class Engine(Protocol):
    name: str
    binary: str | None

    def version(self) -> str: ...

    def estimate_steps(self, script: Path) -> int | None: ...

    def inspect(
        self, script: Path, count: int = 0, cancel: Event | None = None
    ) -> ModelDetails: ...

    def layouts(
        self, model: ModelDetails, capture: dict[str, CaptureOption]
    ) -> list[FieldLayout]: ...

    def run(
        self,
        script: Path,
        workdir: Path,
        emit: Callable[
            [
                Log
                | TclError
                | Model
                | Frame
                | AnalyzeStart
                | Progress
                | Analyze
                | CaptureLayouts
                | CaptureMetadata
                | CaptureRow
                | CaptureStopped
            ],
            None,
        ],
        cancel: Event,
        threads: int | None,
        capture: dict[str, CaptureOption],
    ) -> int: ...


class DispatchEngine:
    """Select an injected engine by suffix. Probe engines share their layouts."""

    def __init__(self, default, engines):
        self.default = default
        self.engines = engines
        self.name = default.name
        self.binary = default.binary

    def for_script(self, script):
        return self.engines.get(script.suffix.lower(), self.default)

    def version(self):
        return self.default.version()

    def metadata(self):
        engines = {}
        for suffix, engine in self.engines.items():
            engines[suffix] = {
                "name": engine.name,
                "version": engine.version(),
                "binary": engine.binary,
                "available": engine.binary is not None,
            }
        return {"engines": engines, "pythonInterpreter": self.engines[".py"].binary}

    def estimate_steps(self, script):
        return self.for_script(script).estimate_steps(script)

    def inspect(self, script, count=0, cancel=None):
        return self.for_script(script).inspect(script, count, cancel)

    def model_properties(self, model):
        # Replay the numeric recipes from either probe with the Strut CLI.
        return self.default.model_properties(model)

    def layouts(self, model, capture):
        return self.default.layouts(model, capture)

    def run(self, script, workdir, emit, cancel, threads, capture):
        return self.for_script(script).run(
            script, workdir, emit, cancel, threads, capture
        )
