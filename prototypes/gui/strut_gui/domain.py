"""Data shared across the prototype seams."""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
from threading import Event, Lock
from typing import Literal, NotRequired, TypedDict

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

RunStatus = Literal["running", "completed", "failed", "cancelled"]


@dataclass
class Element:
    id: int
    type: str
    nodes: list[int]
    profile: str | None = None
    vecxz: list[float] | None = None
    thickness: float | None = None
    material: str | None = None
    section: str | None = None


@dataclass
class Fixity:
    node: int
    dofs: list[int]


class SectionProfile(TypedDict):
    loops: list[list[list[float]]]
    materials: NotRequired[list[str]]


@dataclass
class Geometry:
    ndm: int
    nodeIds: list[int]
    coords: list[float]
    elements: list[Element]
    fixed: list[Fixity]
    masses: dict = field(default_factory=lambda: {"nodes": [], "values": []})
    constraints: list[dict] = field(default_factory=list)
    profiles: dict[str, SectionProfile] = field(default_factory=dict)

    def to_json(self):
        data = {
            **vars(self),
            "elements": [
                {
                    key: value
                    for key, value in vars(element).items()
                    if value is not None
                }
                for element in self.elements
            ],
            "fixed": [vars(fixity) for fixity in self.fixed],
        }
        if not self.profiles:
            del data["profiles"]
        return data


@dataclass
class ModelDetails:
    geometry: Geometry
    summary: dict
    nodes: dict[int, dict]
    elements: dict[int, dict]
    properties: dict[str, list[dict]]
    sections: dict[str, dict]
    fibers: dict[str, array] = field(default_factory=dict)
    transient: bool = False
    snapshot: str = ""
    modes: list[dict] = field(default_factory=list)
    shapes: dict[int, bytes] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def section_profile_key(tag, sections, profiles):
    seen = set()
    while tag is not None and tag not in seen:
        if tag in profiles:
            return tag
        seen.add(tag)
        tag = sections.get(tag, {}).get("baseSection")
    return None


@dataclass
class Frame:
    time: float
    disp: bytes
    reaction: tuple[float, float, float] | None = None


@dataclass
class Script:
    path: str
    name: str
    group: str
    language: Literal["tcl", "python"] = "tcl"
    role: Literal["entry", "included", "fragment"] = "fragment"
    includes: list[str] = field(default_factory=list)
    includedBy: list[str] = field(default_factory=list)
    roots: list[str] = field(default_factory=list)
    parityCase: str | None = None


@dataclass
class Output:
    name: str
    bytes: int
    cols: int


@dataclass
class Log:
    stream: Literal["stdout", "stderr"]
    text: str
    kind: str = field(default="log", init=False)


@dataclass
class TclError:
    message: str
    trace: str
    file: str | None = None
    line: int | None = None
    frames: list[dict] | None = None
    kind: str = field(default="error", init=False)


class InspectError(ValueError):
    def __init__(self, diagnostic: TclError, log: str):
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic
        self.log = log


@dataclass
class Model:
    geometry: Geometry
    firstFrame: int = 0
    details: ModelDetails | None = None

    def to_json(self):
        return {
            "kind": "model",
            "nodes": len(self.geometry.nodeIds),
            "elements": len(self.geometry.elements),
            "firstFrame": self.firstFrame,
        }


@dataclass
class AnalyzeStart:
    call: int
    command: str
    steps: int | None
    kind: str = field(default="analyze-start", init=False)


@dataclass
class Progress:
    call: int
    step: int
    steps: int | None
    time: float
    frames: int
    stepsPerSec: float
    kind: str = field(default="progress", init=False)


@dataclass
class Analyze:
    call: int
    command: str
    rc: int
    time: float
    frames: int
    patternFactors: dict = field(default_factory=dict)
    monitor: dict | None = None
    kind: str = field(default="analyze", init=False)


@dataclass
class Status:
    status: RunStatus
    exitCode: int | None = None
    wallMs: int | None = None
    kind: str = field(default="status", init=False)


@dataclass
class Pause:
    paused: bool
    kind: str = field(default="pause", init=False)


@dataclass
class RunEvent:
    seq: int
    ms: int
    payload: (
        Log
        | TclError
        | Model
        | AnalyzeStart
        | Progress
        | Analyze
        | Status
        | Pause
        | CaptureStopped
    )

    def to_json(self):
        if isinstance(self.payload, Model):
            payload = self.payload.to_json()
        elif isinstance(self.payload, Analyze):
            # Step traces are immutable once emitted. Avoid recursively copying
            # every norm for every HTTP response and saved manifest.
            payload = {**vars(self.payload), "kind": self.payload.kind}
        else:
            payload = asdict(self.payload)
        if isinstance(self.payload, TclError) and self.payload.frames is None:
            payload.pop("frames")
        return {
            "seq": self.seq,
            "ms": self.ms,
            **{k: v for k, v in payload.items() if v is not None},
        }


# Field ids are stable across adapters. An integration-point field appends its
# one-based point index to the quantity id.
CAPTURE_CATALOG = {
    "nodeDisplacement": "Node displacement",
    "nodeVelocity": "Node velocity",
    "nodeAcceleration": "Node acceleration",
    "supportReaction": "Support reactions",
    "elementForce": "Global element nodal forces",
    "memberForce": "Local member end forces",
    "memberAxes": "Member axes",
    "integrationPoints": "Beam integration-point locations",
    "sectionForce": "Section forces",
    "sectionDeformation": "Section deformations",
    "nodeRotation": "Node rotation",
    "fiberStressStrain": "Fibre stress and strain",
    "axialForce": "Truss axial force",
    "axialDeformation": "Truss axial deformation",
    "materialStressStrain": "Truss material stress and strain",
    "springForce": "Spring basic force",
    "springDeformation": "Spring basic deformation",
    "shellStress": "Shell stress resultants",
    "shellStrain": "Shell generalized strains",
    "quadStress": "Quad stresses",
    "quadStrain": "Quad strains",
}


@dataclass(frozen=True)
class CaptureOption:
    history: bool = True
    envelope: bool = False
    interval: int = 1
    groups: tuple[str, ...] = ()
    elements: tuple[tuple[int, int], ...] = ()


@dataclass
class FieldLayout:
    id: str
    quantity: str
    width: int
    entities: list[dict]
    option: CaptureOption


@dataclass
class CaptureLayouts:
    fields: list[FieldLayout]


@dataclass
class CaptureRow:
    field: str
    step: int
    time: float
    values: bytes
    ingestMs: float = 0


@dataclass
class CaptureStopped:
    field: str
    reason: str
    historyOnly: bool = False
    kind: str = field(default="capture-stopped", init=False)


@dataclass
class CaptureMetadata:
    definitions: dict


FIBER_ESTIMATED_NS_PER_VALUE = 207.9


def fiber_warning(raw_values, steps, total_bytes, per_100_steps_bytes):
    step_ms = raw_values * FIBER_ESTIMATED_NS_PER_VALUE / 1e6
    duration_ms = step_ms * steps if steps is not None else None
    estimated_bytes = total_bytes if total_bytes is not None else per_100_steps_bytes
    costs = []
    if duration_ms is not None and duration_ms > 60_000:
        costs.append(f"about {duration_ms / 1000:,.0f} s of recorder time")
    elif step_ms >= 50:
        costs.append(f"about {step_ms:,.0f} ms of recorder time per step")
    if estimated_bytes > 128 * 1024**2:
        storage = f"about {estimated_bytes / 1024**2:,.0f} MiB of storage"
        if total_bytes is None:
            storage += " per 100 steps"
        costs.append(storage)
    if not costs:
        return None
    detail = " and ".join(costs)
    unknown = " Total steps are unknown." if steps is None else ""
    return (
        f"Fibre recording may add {detail}.{unknown} Narrow the scope to reduce cost."
    )


class RunControl(Event):
    """Cancellation event with acknowledged pause and resume requests."""

    def __init__(self, condition, on_pause):
        super().__init__()
        self.condition = condition
        self.on_pause = on_pause
        self.paused = False
        self.requested = False
        self.finished = False
        self.requests = Lock()

    def request(self, paused):
        # Serialize competing HTTP requests while the worker acknowledges each.
        with self.requests, self.condition:
            if self.finished or self.is_set():
                raise ValueError("The run is no longer active")
            self.requested = paused
            self.condition.notify_all()
            ready = self.condition.wait_for(
                lambda: self.paused == paused or self.finished or self.is_set(),
                timeout=5,
            )
            if self.finished or self.is_set():
                raise ValueError("The run is no longer active")
            if not ready:
                self.requested = self.paused
                self.condition.notify_all()
                raise ValueError("The solver did not acknowledge the request")

    def acknowledge(self, paused):
        with self.condition:
            if self.paused != paused:
                self.paused = paused
                self.on_pause(paused)
                self.condition.notify_all()

    def checkpoint(self):
        with self.condition:
            if not self.is_set():
                self.acknowledge(self.requested)
                self.condition.wait_for(lambda: not self.requested or self.is_set())
                if not self.is_set():
                    self.acknowledge(False)
            return self.is_set()

    def set(self):
        with self.condition:
            super().set()
            self.condition.notify_all()

    def finish(self):
        with self.condition:
            self.finished = True
            self.acknowledge(False)
            self.condition.notify_all()
