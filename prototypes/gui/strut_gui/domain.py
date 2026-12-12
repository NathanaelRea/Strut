"""Data shared across the prototype seams."""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
from typing import Literal

RunStatus = Literal["running", "completed", "failed", "cancelled"]


@dataclass
class Element:
    id: int
    type: str
    nodes: list[int]


@dataclass
class Fixity:
    node: int
    dofs: list[int]


@dataclass
class Geometry:
    ndm: int
    nodeIds: list[int]
    coords: list[float]
    elements: list[Element]
    fixed: list[Fixity]
    masses: dict = field(default_factory=lambda: {"nodes": [], "values": []})
    constraints: list[dict] = field(default_factory=list)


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
    kind: str = field(default="analyze", init=False)


@dataclass
class Status:
    status: RunStatus
    exitCode: int | None = None
    wallMs: int | None = None
    kind: str = field(default="status", init=False)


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
        | CaptureStopped
    )

    def to_json(self):
        payload = (
            self.payload.to_json()
            if isinstance(self.payload, Model)
            else asdict(self.payload)
        )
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


FIBER_MAX_NATIVE_VALUES = 290_304
FIBER_MAX_WORK_NS = 60_000_000_000
FIBER_ESTIMATED_NS_PER_VALUE = 207.9
FIBER_MAX_BYTES = 128 * 1024**2
FIBER_REFUSAL = (
    "Fibre capture exceeds 290,304 native values per step, 60 seconds of "
    "estimated recorder work, or 128 MiB of saved results. Select one beam "
    "or a smaller element range, or turn off fibre capture."
)


def fiber_refusal(raw_values, steps=None, total_bytes=None):
    if (
        raw_values > FIBER_MAX_NATIVE_VALUES
        or (
            steps is not None
            and raw_values * steps * FIBER_ESTIMATED_NS_PER_VALUE > FIBER_MAX_WORK_NS
        )
        or (total_bytes is not None and total_bytes > FIBER_MAX_BYTES)
    ):
        return FIBER_REFUSAL
    return None
