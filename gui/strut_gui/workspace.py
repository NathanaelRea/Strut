"""Script catalog and in-memory runs, independent of the transport."""

import errno
import json
import mmap
import os
import shutil
import stat
import zlib
from array import array
from base64 import b64decode, b64encode
from bisect import bisect_left, bisect_right
from collections import OrderedDict, defaultdict
from contextlib import ExitStack, contextmanager, suppress
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
from fcntl import LOCK_EX, flock
from hashlib import sha256
from itertools import pairwise
from math import isfinite, sqrt
from pathlib import Path
from struct import Struct, unpack
from struct import error as StructError
from sys import byteorder
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Condition, Event, Lock, Thread
from time import monotonic, time
from uuid import uuid4
from weakref import ref

from . import CHECKOUT
from .domain import (
    CAPTURE_CATALOG,
    Analyze,
    AnalyzeStart,
    CaptureLayouts,
    CaptureMetadata,
    CaptureOption,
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
    RunEvent,
    Script,
    Status,
    TclError,
    fiber_warning,
    section_profile_key,
)
from .engine import Engine
from .projects import project_archive, snapshot, study_script, unit_labels
from .telemetry import Telemetry, outcome
from .tuning import (
    RECORDING_WARN_BYTES,
    RECORDING_WARN_DURATION_MS,
    RECORDING_WARN_UNKNOWN_ELEMENTS,
    STREAM_WAIT_S,
)

XYZ = Struct("<3f")
FRAME_RESPONSE_BYTES = 32 * 1024 * 1024
MODEL_CACHE_SIZE = 6
CACHE_SLOTS = 8
MAX_HEADER = 64 * 1024
MAX_COMPRESSED = 24 * 1024**2
MAX_MODEL = 128 * 1024**2
CACHE_VERSION = 4
CAPTURE_LAYOUT_CACHE_SIZE = 16
CAPTURE_RESERVE = 128 * 1024 * 1024
CHECK_TAG_LIMIT = 100
CUT_REPLAY_BYTES = 16 * 1024**2
CUT_REPLAY_ELEMENTS = 8192
STOREY_INGEST_WORK = 150_000


def read_floats(stream, offset, width):
    stream.seek(offset)
    return unpack(f"<{width}f", stream.read(width * 4))


class RunEvictionRequired(Exception):
    def __init__(self, retention, expected_bytes):
        super().__init__("Confirm eviction of the older run before starting a new run")
        self.run = retention["wouldEvict"]
        self.retention = retention
        self.expected_bytes = expected_bytes


@dataclass(frozen=True)
class CaptureLayoutSize:
    fields: int
    entities: int
    values: int


@dataclass(frozen=True)
class ArchivedEvent:
    record: dict

    def to_json(self):
        return self.record


def archive_json(value):
    if isinstance(value, array):
        return list(value)
    raise TypeError(f"Unsupported run data: {type(value).__name__}")


def archive_file(directory, name):
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("Invalid result filename in run manifest")
    path = directory / name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing result file {name}")
    return path


class Run:
    def __init__(
        self, run_id, script, workdir, threads=None, *, reserve_bytes=CAPTURE_RESERVE
    ):
        self.reserve_bytes = reserve_bytes
        self.run_id = run_id
        self.pinned = False
        self.saved = False
        self.source_revision = None
        self.units = None
        self.provenance = None
        self.engine_info = None
        self.telemetry = {}
        self.sidecar = {}
        self.disk_bytes = 0
        self.capture_plan = None
        self.script = script
        self.workdir = workdir
        self.threads = threads
        self.calls = 0
        self.analyze_failed = False
        self.script_mtime = None
        self.error = None
        self.stderr = None
        self.started = monotonic()
        self.started_at = round(time() * 1000)
        self.wall_ms = None
        self.condition = Condition()
        self.cancel = Event()
        self.status = "running"
        self.geometry = None
        self.details = None
        self.storey_envelopes = {}
        self._profile_terms = {}
        self.member_load_stages = []
        self.model_id = None
        self.reaction_data = array("d")
        self.times = []
        self.peaks = []
        self.envelope = array("f")
        self.extremes = {}
        self.extreme_frames = {}
        self.frame_path = None
        self.node_indices = {}
        self.frame_base = 0
        self.domain_index = 0
        self.domain_event_start = 0
        self.domain_parent = None
        self.domains = []
        self.events = []
        self.fields = {}
        self.cut_field = None
        self.ingest_storeys = None
        self.ingest_storey_terms = None
        self.last_disk_check = 0
        self.emit(Status("running"))

    def move_files(self, directory):
        for domain in self.domains:
            domain.move_files(directory)
        self.workdir = directory
        if self.frame_path is not None:
            self.frame_path = directory / self.frame_path.name
        for field in [
            *self.fields.values(),
            *([self.cut_field] if self.cut_field else []),
        ]:
            for name in ("path", "index_path", "envelope_path"):
                setattr(field, name, directory / getattr(field, name).name)

    def archive(self, directory, budget, outputs):
        """Publish a self-contained run only once its manifest and files are complete."""
        with self.condition:
            manifest = self.archive_manifest(outputs)
            files_size = result_size(self.workdir)
            while True:
                content = json.dumps(manifest, default=archive_json).encode()
                size = files_size + len(content)
                if manifest["run"]["bytes"] == size:
                    break
                manifest["run"]["bytes"] = size
            if budget is not None and size > budget:
                raise ValueError(
                    f"Saving this run needs {size} bytes and only {max(0, budget)} bytes are available in retention"
                )
            manifest_path = self.workdir / "__gui_run.json"
            try:
                with manifest_path.open("xb") as stream:
                    stream.write(content)
                transfer_run(self.workdir, directory)
            except OSError as exc:
                manifest_path.unlink(missing_ok=True)
                raise ValueError(f"Could not save run: {exc.strerror or exc}") from exc
            self.pinned = self.saved = True
            self.disk_bytes = size
            self.move_files(directory)

    def archive_manifest(self, outputs):
        self.finalize_fields()
        fields = [
            {
                "layout": asdict(field.layout),
                "state": field.manifest(),
                "data": field.path.name,
                "index": field.index_path.name,
                "envelope": field.envelope_path.name
                if field.envelope_path.exists()
                else None,
            }
            for field in [
                *self.fields.values(),
                *([self.cut_field] if self.cut_field else []),
            ]
        ]
        manifest = {
            "version": 1,
            "run": {**self.info(), "saved": True, "pinned": True},
            "source": self.source_revision,
            "sidecar": self.sidecar,
            "telemetry": self.telemetry,
            "outputs": [asdict(output) for output in outputs],
            "events": [event.to_json() for event in self.events],
            "modelId": self.model_id,
            "model": (
                {**vars(self.details), "geometry": self.details.geometry.to_json()}
                if self.details
                else None
            ),
            "capturePlan": self.capture_plan,
            "fields": fields,
            "memberLoadStages": self.member_load_stages,
            "storeyExtremaAtIngest": self.ingest_storeys,
            "frames": {
                "first": self.frame_base,
                "file": self.frame_path.name if self.frame_path else None,
                "times": self.times,
                "peaks": self.peaks,
                "envelope": self.envelope,
                "extremes": self.extremes if self.times else {},
                "extremeFrames": self.extreme_frames,
                "reactions": self.reaction_data,
            },
        }
        if self.domains:
            manifest["domains"] = [
                domain.archive_manifest(()) for domain in self.domains
            ]
        return manifest

    @classmethod
    def restore(cls, directory):
        payload = json.loads(archive_file(directory, "__gui_run.json").read_text())
        return cls.restore_manifest(directory, payload)

    @classmethod
    def restore_manifest(cls, directory, payload, parent=None):
        info = payload["run"]
        index = len(parent.domains) if parent else info.get("domainIndex", 0)
        expected_id = parent.domain_id(index) if parent else directory.name
        if (
            payload["version"] != 1
            or info["runId"] != expected_id
            or info["status"] == "running"
            or (
                parent
                and (
                    info["parentRunId"] != parent.run_id or info["domainIndex"] != index
                )
            )
        ):
            raise ValueError("Unsupported saved run manifest")
        run = cls(info["runId"], Path(info["path"]), directory, info.get("threads"))
        run.saved = run.pinned = True
        run.domain_index = index
        run.domain_parent = parent
        run.disk_bytes = 0 if parent else result_size(directory)
        run.status = info["status"]
        run.calls = info["calls"]
        run.analyze_failed = info["outcome"] == "completed-with-failures"
        run.script_mtime = info.get("scriptMtime")
        run.started_at = info["startedAt"]
        run.wall_ms = info.get("wallMs")
        run.error = info.get("error")
        run.events = [ArchivedEvent(event) for event in payload["events"]]
        run.source_revision = payload["source"]
        run.units = info.get("units")
        run.provenance = info.get("provenance")
        run.engine_info = info.get("engine")
        run.sidecar = payload["sidecar"]
        run.telemetry = payload.get("telemetry") or {}
        run.capture_plan = payload["capturePlan"]
        run.member_load_stages = payload["memberLoadStages"]
        run.ingest_storeys = payload.get("storeyExtremaAtIngest")
        run.model_id = payload["modelId"]
        if model := payload["model"]:
            geometry = model["geometry"]
            geometry["elements"] = [Element(**item) for item in geometry["elements"]]
            geometry["fixed"] = [Fixity(**item) for item in geometry["fixed"]]
            run.geometry = model["geometry"] = Geometry(**geometry)
            for key in ("nodes", "elements"):
                model[key] = {int(tag): value for tag, value in model[key].items()}
            model["fibers"] = {
                tag: array("d", values) for tag, values in model["fibers"].items()
            }
            run.details = ModelDetails(**model)
            run.node_indices = {tag: i for i, tag in enumerate(run.geometry.nodeIds)}
        frames = payload["frames"]
        run.frame_base = frames["first"]
        run.frame_path = (
            archive_file(directory, frames["file"]) if frames["file"] else None
        )
        run.times = frames["times"]
        run.peaks = frames["peaks"]
        run.envelope = array("f", frames["envelope"])
        run.extremes = {
            name: array("d" if name == "peakMagnitude" else "f", values)
            for name, values in frames["extremes"].items()
        }
        run.extreme_frames = {
            name: array("I", values) for name, values in frames["extremeFrames"].items()
        }
        run.reaction_data = array("d", frames["reactions"])
        for record in payload["fields"]:
            layout = record["layout"]
            layout["option"] = CaptureOption(**layout["option"])
            field = ResultField(
                directory, run.frame_base, 0, FieldLayout(**layout), initialize=False
            )
            field.path = archive_file(directory, record["data"])
            field.index_path = archive_file(directory, record["index"])
            field.envelope_path = (
                archive_file(directory, record["envelope"])
                if record["envelope"]
                else field.path.with_suffix(".envelope")
            )
            state = record["state"]
            field.count, field.samples = state["count"], state["samples"]
            field.history_stopped, field.error = state["historyStopped"], state["error"]
            field.parse_ms, field.write_ms = state["parseMs"], state["storeMs"]
            if field.layout.id == "cutReplay":
                run.cut_field = field
            else:
                run.fields[field.layout.id] = field
        if parent is None:
            for domain in payload.get("domains", []):
                run.domains.append(cls.restore_manifest(directory, domain, parent=run))
        return run

    def inherit_run_metadata(self):
        if self.domain_parent is not None:
            self.units = self.domain_parent.units
            self.provenance = self.domain_parent.provenance

    def domain_id(self, index):
        return f"d{index + 1}-{self.run_id}"

    def retain_domain(self):
        # The new domain takes fresh containers. The snapshot keeps the old
        # buffers and shares the lock and result directory with its parent.
        domain = copy(self)
        domain.run_id = self.domain_id(self.domain_index)
        domain.model_id = sha256(
            f"{domain.run_id}:{self.model_id}".encode()
        ).hexdigest()[:32]
        domain.domain_parent = self
        domain.domains = []
        domain.disk_bytes = 0
        domain.events = [
            replace(event, seq=index)
            for index, event in enumerate(self.events[self.domain_event_start :])
        ]
        domain.emit(Status("completed", 0, round((monotonic() - self.started) * 1000)))
        self.domains.append(domain)
        self.domain_index += 1

    def emit(self, item, *, retain=True):
        with self.condition:
            if isinstance(item, Frame):
                self.append_frame(item)
            elif isinstance(item, CaptureLayouts):
                self.fields = {
                    layout.id: ResultField(
                        self.workdir, self.frame_base, len(self.events), layout
                    )
                    for layout in item.fields
                }
                self.cut_field = None
                self.ingest_storeys = self.ingest_storey_terms = None
                if (force := self.fields.get("elementForce")) is not None and (
                    len(force.entities) <= CUT_REPLAY_ELEMENTS
                    and force.layout.option.history
                    and force.layout.option.interval > 1
                ):
                    layout = replace(
                        force.layout, id="cutReplay", option=CaptureOption()
                    )
                    self.cut_field = ResultField(
                        self.workdir, self.frame_base, len(self.events), layout
                    )
            elif isinstance(item, CaptureMetadata):
                if "memberLoadFactors" in item.definitions:
                    if self.member_load_stages:
                        self.member_load_stages[-1].update(item.definitions)
                    return
                if self.details is not None:
                    if "memberLoads" in item.definitions:
                        self.member_load_stages.append(
                            {
                                "start": self.frame_count,
                                "loads": item.definitions["memberLoads"],
                                "initialFactors": item.definitions.get(
                                    "memberLoadStartFactors", {}
                                ),
                                "initialTime": item.definitions.get(
                                    "memberLoadStartTime"
                                ),
                            }
                        )
                    old = self.details.metadata
                    groups = [
                        group
                        for group in old.get("groups", [])
                        if group.get("kind") != "region"
                    ]
                    native = {
                        (record["name"], record.get("tag")): record
                        for record in old.get("fileRecorders", [])
                    }
                    for record in item.definitions.get("fileRecorders", []):
                        key = record["name"], record.get("tag")
                        previous = native.get(key, {})
                        native[key] = {
                            **record,
                            "startFrame": previous.get("startFrame", self.frame_count),
                            "endFrame": previous.get("endFrame")
                            if record["active"]
                            else previous.get("endFrame")
                            if previous.get("endFrame") is not None
                            else self.frame_count,
                            "sequential": record["sequential"]
                            and previous.get("sequential", True)
                            and not (
                                record["active"]
                                and previous.get("endFrame") is not None
                            ),
                        }
                    definitions = {
                        **{
                            key: value
                            for key, value in item.definitions.items()
                            if not key.startswith("memberLoadStart")
                        },
                        "groups": groups + item.definitions.get("groups", []),
                        "fileRecorders": list(native.values()),
                    }
                    self.details = replace(
                        self.details, metadata={**old, **definitions}
                    )
            elif isinstance(item, CaptureRow):
                self.append_capture(item)
            else:
                if isinstance(item, Model):
                    if retain and self.geometry is not None:
                        self.retain_domain()
                    self.domain_event_start = len(self.events)
                    self.fields = {}
                    self.cut_field = None
                    self.ingest_storeys = self.ingest_storey_terms = None
                    self.geometry = item.geometry
                    self._profile_terms = {}
                    self.storey_envelopes = {}
                    self.details = item.details
                    self.model_id = model_identity(self.script, item.details)
                    self.reaction_data = array("d")
                    self.frame_base = self.frame_count
                    self.member_load_stages = []
                    self.times = []
                    self.peaks = []
                    nodes = self.geometry.nodeIds
                    self.node_indices = {tag: index for index, tag in enumerate(nodes)}
                    self.envelope = array("f", [0]) * (4 * len(nodes))
                    self.extremes = {
                        "min": array("f", [float("inf")]) * (3 * len(nodes)),
                        "max": array("f", [float("-inf")]) * (3 * len(nodes)),
                        "peakMagnitude": array("d", [-1]) * len(nodes),
                    }
                    self.extreme_frames = {
                        name: array("I", [0]) * len(values)
                        for name, values in self.extremes.items()
                    }
                    self.frame_path = (
                        self.workdir / f"__gui_frames_{len(self.events)}.f32"
                    )
                    self.frame_path.touch()
                    item = replace(item, firstFrame=self.frame_base, details=None)
                if isinstance(item, CaptureStopped) and item.field in self.fields:
                    self.fields[item.field].stop(item.reason)
                if isinstance(item, (Analyze, Progress)):
                    item = replace(item, frames=self.frame_base + item.frames)
                if isinstance(item, Analyze) and item.rc:
                    self.analyze_failed = True
                if isinstance(item, AnalyzeStart):
                    self.calls += 1
                if isinstance(item, TclError) and self.error is None:
                    self.error = item.message.split("\n", 1)[0]
                elif isinstance(item, Analyze) and item.rc and self.error is None:
                    self.error = f"{item.command} returned {item.rc}"
                elif (
                    isinstance(item, Log)
                    and item.stream == "stderr"
                    and self.stderr is None
                    and item.text.strip()
                ):
                    self.stderr = item.text.split("\n", 1)[0]
                if isinstance(item, Status):
                    if item.status != "running":
                        self.finalize_fields()
                    self.status = item.status
                    self.wall_ms = item.wallMs
                ms = round((monotonic() - self.started) * 1000)
                self.events.append(RunEvent(len(self.events), ms, item))
            self.condition.notify_all()

    def finalize_fields(self):
        for field in self.fields.values():
            field.persist_envelope()

    def append_capture(self, row):
        field = self.fields[row.field]
        now = monotonic()
        reason = None
        if now - self.last_disk_check > 0.25:
            self.last_disk_check = now
            if shutil.disk_usage(self.workdir).free < self.reserve_bytes:
                reason = (
                    f"Results volume fell below the {self.reserve_bytes:,}-byte reserve"
                )
        if reason:
            candidates = [
                result
                for result in self.fields.values()
                if result.history_active and result.layout.id != "nodeDisplacement"
            ]
            if candidates:
                costly = max(
                    candidates,
                    key=lambda result: (
                        result.layout.width / result.layout.option.interval
                    ),
                )
                costly.history_stopped = reason
                event = CaptureStopped(costly.layout.id, reason, historyOnly=True)
                self.events.append(
                    RunEvent(
                        len(self.events), round((now - self.started) * 1000), event
                    )
                )
        previous = field.history_stopped
        field.append(row)
        if row.field == "elementForce" and self.cut_field:
            replay = self.cut_field
            size = len(row.values) + ROW_INDEX.size
            if (
                (replay.count + 1) * size <= CUT_REPLAY_BYTES
                and not field.history_stopped
                and not reason
            ):
                if replay.append(row):
                    self.add_ingest_storey_resultants(replay, row)
            else:
                self.cut_field = None
                # An existing envelope request may still hold this file open.
                replay.path.unlink(missing_ok=True)
                replay.index_path.unlink(missing_ok=True)
        if previous is None and field.history_stopped:
            self.events.append(
                RunEvent(
                    len(self.events),
                    round((now - self.started) * 1000),
                    CaptureStopped(row.field, field.history_stopped, historyOnly=True),
                )
            )

    def field(self, name):
        return model_item(self.fields, name, "Capture field")

    def coverage(self, field, envelope=False):
        frames, interval = 0, 1
        if field is not None:
            if envelope:
                frames = field.samples if field.layout.option.envelope else 0
            else:
                frames = field.count
                interval = field.layout.option.interval
        return {"frames": frames, "total": len(self.times), "interval": interval}

    def field_manifest(self):
        with self.condition:
            return {
                "firstFrame": self.frame_base,
                "status": self.status,
                "fields": [
                    {
                        **field.manifest(),
                        "coverage": self.coverage(field),
                        "envelopeCoverage": self.coverage(field, True),
                    }
                    for field in self.fields.values()
                ],
                "capturePlan": self.capture_plan,
                "supported": (self.capture_plan or {}).get("supported", {}),
                "scriptMtime": self.script_mtime,
                "outcome": self.info()["outcome"],
                "nativeRecorders": self.native_section_recorders(),
            }

    def native_section_recorders(self):
        if self.details is None:
            return []
        result = []
        records = self.details.metadata.get(
            "fileRecorders", self.details.metadata.get("sectionRecorders", [])
        )
        for entry in records:
            if "quantity" not in entry:
                continue
            path = self.workdir / entry["name"]
            if not path.is_file() or path.is_symlink():
                continue
            with path.open("rb") as data:
                width = len(data.readline().split())
            if not width:
                continue
            start = int(entry["time"])
            spans = {}
            # A native row provides a safe span for a single selected element.
            # For a multi-element recorder use the actual automatic layouts,
            # and accept them only if they account for the entire native row.
            tags = entry["elements"]
            if len(tags) == 1:
                spans[tags[0]] = [start, width]
            elif (
                field := self.fields.get(f"{entry['quantity']}.{entry['point']}")
            ) and all(tag in field.entities for tag in tags):
                for tag in tags:
                    stop = start + field.entities[tag]["width"]
                    spans[tag] = [start, stop]
                    start = stop
                if start != width:
                    spans.clear()
            result.append(
                {
                    **entry,
                    "columnRanges": spans,
                    "timeColumn": 0 if entry["time"] else None,
                }
            )
        return result

    def field_layout(self, name, start, count):
        with self.condition:
            field = self.field(name)
            entities = field.layout.entities
            start = min(start, len(entities))
            stop = min(len(entities), start + min(1000, count))
            return {
                "id": name,
                "from": start,
                "next": stop,
                "total": len(entities),
                "entities": entities[start:stop],
            }

    def field_rows(self, name, resource, start, count, entity=None):
        with self.condition:
            field = self.field(name)
            if resource == "envelope":
                return field.envelope_body(), {
                    "X-Frames-Count": field.samples,
                    "X-Frames-Total": len(self.times),
                    "X-Frames-Interval": 1,
                    "X-Frames-Width": field.layout.width,
                }
            body, rows, width, start = field.read(
                start, count, entity, index=resource == "index"
            )
            return body, {
                "X-Frames-From": start,
                "X-Frames-Coverage": field.count,
                "X-Frames-Total": len(self.times),
                "X-Frames-Interval": field.layout.option.interval,
                "X-Frames-Count": rows,
                "X-Frames-Width": width,
            }

    def response_pairs(self, tag):
        with self.condition:
            pairs = []
            for field in self.fields.values():
                entity = field.entities.get(tag)
                if entity is None or not field.count:
                    continue
                key = field.layout.id
                if key.startswith("sectionForce."):
                    other = self.fields.get(
                        key.replace("sectionForce", "sectionDeformation")
                    )
                    if other and other.count and tag in other.entities:
                        for force, deformation in (
                            ("Mz", "curvatureZ"),
                            ("My", "curvatureY"),
                        ):
                            if force in entity["components"]:
                                pairs.append(
                                    pair(
                                        key,
                                        other.layout.id,
                                        tag,
                                        force,
                                        deformation,
                                        entity["components"].index(force),
                                        other.entities[tag]["components"].index(
                                            deformation
                                        ),
                                    )
                                )
                elif (
                    key.startswith("fiberStressStrain.")
                    or key == "materialStressStrain"
                ):
                    for index in range(entity["width"] // 2):
                        item = pair(
                            key, key, tag, "stress", "strain", 2 * index, 2 * index + 1
                        )
                        if "fibers" in entity:
                            item["fiber"] = entity["fibers"][index]
                        pairs.append(item)
                elif key in ("axialForce", "springForce"):
                    other = self.fields.get(key.replace("Force", "Deformation"))
                    if other and other.count and tag in other.entities:
                        for index, component in enumerate(entity["components"]):
                            pairs.append(
                                pair(
                                    key,
                                    other.layout.id,
                                    tag,
                                    component,
                                    other.entities[tag]["components"][index],
                                    index,
                                    index,
                                )
                            )
            return {"pairs": pairs}

    def pair_history(self, tag, index, start, count):
        with self.condition:
            pairs = self.response_pairs(tag)["pairs"]
            if index < 0 or index >= len(pairs):
                raise FileNotFoundError("Response pair not found")
            item = pairs[index]
            x, y = self.field(item["xField"]), self.field(item["yField"])
            # Merge by committed step because the two fields may have different intervals.
            count = min(count, 10000)
            frames, times, xs, ys = [], [], [], []
            relative = max(0, start - self.frame_base)
            x_interval = x.layout.option.interval
            y_interval = y.layout.option.interval
            a = x.samples_for(tag, (relative + x_interval - 1) // x_interval, x.count)
            b = y.samples_for(tag, (relative + y_interval - 1) // y_interval, y.count)
            left, right = next(a, None), next(b, None)
            try:
                while left and right and len(frames) < count:
                    if left[0] == right[0]:
                        frames.append(self.frame_base + left[0])
                        times.append(left[1])
                        xs.append(left[2][item["xComponent"]])
                        ys.append(right[2][item["yComponent"]])
                    if left[0] <= right[0]:
                        left, advance_right = next(a, None), left[0] == right[0]
                        if not advance_right:
                            continue
                    right = next(b, None)
            finally:
                a.close()
                b.close()
            return {
                **item,
                "frames": frames,
                "times": times,
                "x": xs,
                "y": ys,
                "next": frames[-1] + 1 if frames else start,
            }

    @staticmethod
    def reference(reference, points=()):
        mode = reference.get("mode")
        if mode == "centroid":
            points = list(points)
            point = [
                sum(row[i] for row in points) / len(points) if points else 0
                for i in range(3)
            ]
        elif mode == "origin":
            point = [0, 0, 0]
        elif mode == "point":
            point = reference.get("point")
        else:
            raise ValueError("Unknown datum mode")
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 3
            or not all(isinstance(v, (int, float)) and isfinite(v) for v in point)
        ):
            raise ValueError("Datum must contain three finite coordinates")
        return {"mode": mode, "point": point}

    def resultant_field(self):
        field = self.fields.get("elementForce")
        replay = self.cut_field
        if (
            replay
            and not replay.history_stopped
            and replay.count
            and replay.count == field.samples
        ):
            return replay
        return field

    def section_cut(self, request):
        from . import section_plane

        with self.condition:
            field = self.resultant_field() or self.field("elementForce")
            model = self.details
            reference = request.get("reference") or {
                "mode": "point" if "about" in request else "origin",
                "point": request.get("about"),
            }
            origin = [0, 0, 0]
            cut_nodes = set()
            members = []
            selected = request.get("elements")
            nodes = request.get("nodes")
            if "plane" in request:
                if any(
                    key in request
                    for key in ("elements", "nodes", "axis", "coordinate")
                ):
                    raise ValueError(
                        "Pass the plane without axis coordinates or explicit tags"
                    )
                picks, members = section_plane.plane_terms(
                    self,
                    model,
                    field,
                    self.cut_group(request.get("group")),
                    request["plane"],
                    request.get("tolerance", 1e-6),
                    cut_nodes,
                )
            elif selected is not None:
                if not isinstance(selected, list) or not isinstance(nodes, list):
                    raise ValueError("Pass element and node tag arrays")
                selected_set = set(selected)
                node_set = set(nodes)
                if node_set - model.nodes.keys():
                    raise ValueError("Some selected nodes are absent from the model")
                if selected_set - field.entities.keys():
                    raise ValueError("Some selected elements lack global force capture")
                picks = self.cut_terms(
                    model, field, selected_set, node_set, origin, cut_nodes
                )
            else:
                axis = request.get("axis", model.metadata.get("verticalAxis", 2))
                coordinate = request.get("coordinate")
                tolerance = request.get("tolerance", 1e-6)
                if (
                    axis not in (0, 1, 2)
                    or not isinstance(coordinate, (int, float))
                    or not isfinite(coordinate)
                ):
                    raise ValueError("Pass a plane axis and finite coordinate")
                if not isfinite(tolerance) or tolerance < 0:
                    raise ValueError("tolerance must be finite and nonnegative")
                tags = self.cut_group(request.get("group"))
                picks = self.plane_terms(
                    model, field, tags, axis, coordinate, tolerance, origin, cut_nodes
                )
            reference = self.reference(
                reference,
                [
                    *(model.nodes[node]["coords"] for node in sorted(cut_nodes)),
                    *(cut.point for cut in members),
                ],
            )
            origin = reference["point"]
            picks = [
                ([v - p for v, p in zip(arm, origin, strict=True)], offsets)
                for arm, offsets in picks
            ]
            start = nonnegative(request.get("from", 0))
            end = min(
                field.count,
                start + min(10000, nonnegative(request.get("count", 10000))),
            )
            series = []
            stages = self.member_load_stages
            dependencies = {"elementForce"}
            with field.path.open("rb") as data, field.index_path.open("rb") as index:
                for row in range(start, end):
                    step, time = field.index_at(index, row)
                    values = field.values_at(data, row)
                    force, moment = self.cut_result(values, picks)
                    if members:
                        stage_index = (
                            bisect_right(
                                stages,
                                self.frame_base + step,
                                key=lambda stage: stage["start"],
                            )
                            - 1
                        )
                        stage = stages[stage_index] if stage_index >= 0 else None
                        for cut in members:
                            f, m, used_axes = section_plane.member_result(
                                self, cut, values, stage, step, time, origin
                            )
                            if used_axes:
                                dependencies.add("memberAxes")
                            for i in range(3):
                                force[i] += f[i]
                                moment[i] += m[i]
                    series.append(
                        {
                            "frame": self.frame_base + step,
                            "time": time,
                            "force": force,
                            "moment": moment,
                        }
                    )
            return {
                "about": origin,
                "reference": reference,
                "terms": len(picks) + len(members),
                "meanStressElements": [
                    cut.tag
                    for cut in members
                    if isinstance(cut, section_plane.ContinuumCut)
                ],
                "dependencies": sorted(dependencies),
                "coverage": self.coverage(field),
                "rows": series,
                "next": end,
            }

    def cut_group(self, name):
        if name is None:
            return set(self.details.elements)
        for group in self.details.metadata.get("groups", []):
            if group["id"] == name:
                return {
                    tag
                    for low, high in group.get("elements", [])
                    for tag in range(low, high + 1)
                }
        raise FileNotFoundError("Capture group not found")

    @staticmethod
    def cut_terms(model, field, elements, nodes, origin, cut_nodes=None):
        terms = []
        for tag in sorted(elements):
            entity = field.entities[tag]
            offsets = defaultdict(dict)
            for at, label in enumerate(entity["components"]):
                index, component = label.split(":")
                node = entity["nodes"][int(index)]
                if node in nodes:
                    offsets[node][component] = at + entity["offset"]
            for node, values in offsets.items():
                if cut_nodes is not None:
                    cut_nodes.add(node)
                arm = [
                    value - base
                    for value, base in zip(
                        model.nodes[node]["coords"], origin, strict=True
                    )
                ]
                terms.append(
                    (
                        arm,
                        [
                            values.get(name)
                            for name in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
                        ],
                    )
                )
        return terms

    def plane_terms(
        self, model, field, tags, axis, coordinate, tolerance, origin, cut_nodes=None
    ):
        terms = []
        for tag in tags:
            heights = {
                node: model.nodes[node]["coords"][axis]
                for node in model.elements[tag]["nodes"]
            }
            # Keep the upper free body. A plane must pass through a nodal row
            # of each crossing element to recover its traction from nodal forces.
            if (
                not heights
                or max(heights.values()) <= coordinate + tolerance
                or min(heights.values()) > coordinate + tolerance
            ):
                continue
            boundary = {
                node
                for node, height in heights.items()
                if abs(height - coordinate) <= tolerance
            }
            if not boundary or min(heights.values()) < coordinate - tolerance:
                raise ValueError(f"Plane cuts through the interior of element {tag}")
            if tag not in field.entities:
                raise ValueError(f"Element {tag} lacks global force capture")
            terms.extend(
                self.cut_terms(model, field, {tag}, boundary, origin, cut_nodes)
            )
        return terms

    @staticmethod
    def cut_result(values, terms):
        force, moment = [0.0] * 3, [0.0] * 3
        for (x, y, z), offsets in terms:
            fx, fy, fz, mx, my, mz = [
                values[at] if at is not None else 0 for at in offsets
            ]
            for i, value in enumerate((fx, fy, fz)):
                force[i] += value
            for i, value in enumerate(
                (mx + y * fz - z * fy, my + z * fx - x * fz, mz + x * fy - y * fx)
            ):
                moment[i] += value
        return force, moment

    def add_ingest_storey_resultants(self, field, row):
        if self.ingest_storey_terms is None:
            levels = self.details.metadata.get("levels", [])
            if len(levels) * len(field.entities) > STOREY_INGEST_WORK:
                self.ingest_storey_terms = []
                return
            _, _, terms = self.storey_terms(field, None, None)
            self.ingest_storey_terms = [
                (item["level"], picks)
                for item, picks, _, _ in terms
                if picks is not None
            ]
            self.ingest_storeys = {}
        if not self.ingest_storey_terms:
            return
        values = float_array(row.values)
        frame = self.frame_base + row.step
        for name, terms in self.ingest_storey_terms:
            force, moment = self.cut_result(values, terms)
            result = self.ingest_storeys.setdefault(
                name, {"min": {}, "max": {}, "minFrames": {}, "maxFrames": {}}
            )
            for component, vector in (("shear", force), ("overturningMoment", moment)):
                for key, compare in (("min", min), ("max", max)):
                    extrema = result[key].setdefault(component, vector.copy())
                    frames = result[key + "Frames"].setdefault(component, [frame] * 3)
                    for i, value in enumerate(vector):
                        if value != extrema[i] and compare(value, extrema[i]) == value:
                            extrema[i], frames[i] = value, frame

    def storey_terms(self, field, group, reference):
        # Geometry, cut membership and offsets stay fixed between samples.
        # Keep one plan each for recorded and displacement-only steps.
        key = (group, json.dumps(reference or {"mode": "origin"}, sort_keys=True))
        slot = field is not None
        cached = self._profile_terms.get(slot)
        if (
            cached
            and cached[0] is self.details
            and cached[1] is field
            and cached[2] == key
        ):
            return cached[3]
        plan = self._build_storey_terms(field, group, reference)
        self._profile_terms[slot] = (self.details, field, key, plan)
        return plan

    def _build_storey_terms(self, field, group, reference):
        model = self.details
        tags = self.cut_group(group) if field is not None else ()
        axis = model.metadata.get("verticalAxis", 2)
        levels = model.metadata.get("levels", [])
        tolerance = 1e-6
        heights = sorted({level["z"] for level in levels})
        by_height = defaultdict(set)
        crosses = defaultdict(list)
        for tag in tags:
            elevations = [
                model.nodes[node]["coords"][axis]
                for node in model.elements[tag]["nodes"]
            ]
            if not elevations:
                continue
            low, high = min(elevations), max(elevations)
            first = bisect_left(heights, low - tolerance)
            last = bisect_left(heights, high - tolerance)
            for height in heights[
                first : min(last, bisect_right(heights, low + tolerance))
            ]:
                by_height[height].add(tag)
            for height in heights[bisect_right(heights, low + tolerance) : last]:
                if not crosses[height]:
                    crosses[height].append(tag)
        reference = self.reference(
            reference or {"mode": "origin"},
            (node["coords"] for node in model.nodes.values()),
        )
        origin = reference["point"]
        # A local drift follows a vertical member between consecutive levels.
        pairs = defaultdict(list)
        for element in model.elements.values():
            nodes = element["nodes"]
            if len(nodes) != 2:
                continue
            a, b = sorted(nodes, key=lambda tag: model.nodes[tag]["coords"][axis])
            bottom, top = (model.nodes[tag]["coords"] for tag in (a, b))
            if any(abs(top[i] - bottom[i]) > tolerance for i in range(3) if i != axis):
                continue
            k = bisect_left(heights, top[axis] - tolerance)
            if (
                0 < k < len(heights)
                and abs(heights[k] - top[axis]) <= tolerance
                and abs(heights[k - 1] - bottom[axis]) <= tolerance
            ):
                pairs[heights[k]].append(
                    (a, b, 3 * self.node_indices[a], 3 * self.node_indices[b])
                )
        terms = []
        for level in levels:
            height = level["z"]
            item = {"level": level["id"], "z": height}
            picks = None
            try:
                if crosses[height]:
                    raise ValueError(
                        f"Plane cuts through the interior of element {crosses[height][0]}"
                    )
                if field is not None:
                    picks = self.plane_terms(
                        model, field, by_height[height], axis, height, tolerance, origin
                    )
            except ValueError as exc:
                item["error"] = str(exc)
                picks = None
            if "nodes" in level:
                indices = [
                    3 * self.node_indices[tag]
                    for low, high in level["nodes"]
                    for tag in range(low, high + 1)
                    if tag in self.node_indices
                ]
            else:
                indices = [
                    3 * offset
                    for offset, tag in enumerate(self.geometry.nodeIds)
                    if abs(model.nodes[tag]["coords"][axis] - height) <= tolerance
                ]
            terms.append((item, picks, indices, pairs[height]))
        return reference, axis, terms

    def storey_rows(self, values, displacement, axis, terms):
        rows = []
        previous = None
        for item, picks, indices, pairs in terms:
            row = dict(item)
            if picks is not None and values is not None:
                force, moment = self.cut_result(values, picks)
                row.update(
                    force=force,
                    moment=moment,
                    shear=force,
                    overturningMoment=moment,
                    terms=len(picks),
                )
            mean = (
                [
                    sum(displacement[offset + i] for offset in indices) / len(indices)
                    for i in range(3)
                ]
                if indices
                else None
            )
            height = row["z"] - previous["z"] if previous else 0
            row["displacement"] = mean
            row["drift"] = (
                [
                    0 if i == axis else (mean[i] - previous["displacement"][i]) / height
                    for i in range(3)
                ]
                if mean and previous and previous["displacement"] and height > 0
                else None
            )
            row["meanDrift"] = row["drift"]
            row["localDrift"] = None
            row["localDriftNodes"] = None
            if height > 0 and pairs:
                local = [0.0] * 3
                governing = [None] * 3
                for a, b, ia, ib in pairs:
                    for i in range(3):
                        if i == axis:
                            continue
                        value = (displacement[ib + i] - displacement[ia + i]) / height
                        if governing[i] is None or abs(value) > abs(local[i]):
                            local[i], governing[i] = value, [a, b]
                row["localDrift"], row["localDriftNodes"] = local, governing
            rows.append(row)
            previous = row
        return rows

    def storey_availability(self, field):
        fix = {"quantities": ["elementForce"], "scope": {}}
        if field is None:
            capture = {
                "status": "not-captured",
                "reason": "Global element nodal forces were not recorded in this run.",
                "fix": fix,
            }
        elif field.history_stopped or field.error:
            last = (
                self.frame_base + field.step_at(field.count - 1)
                if field.count
                else None
            )
            ending = (
                "before the first frame"
                if last is None
                else f"after frame {last - self.frame_base + 1}"
            )
            capture = {
                "status": "partial",
                "reason": field.error
                or f"The disk guard stopped recording global element nodal forces {ending}.",
                "fix": fix,
            }
        elif not field.count:
            capture = {
                "status": "frame-missing",
                "reason": "Global element nodal forces have no retained samples.",
                "fix": fix,
            }
        else:
            capture = {
                "status": "captured",
                "reason": "Global element nodal forces are captured in this run.",
                "fix": None,
            }
        return {"shear": capture, "overturningMoment": capture}

    def storey_profile(self, frame, group, reference=None):
        with self.condition:
            field = self.fields.get("elementForce")
            step = frame - self.frame_base
            if not 0 <= step < len(self.times):
                raise FileNotFoundError("Storey frame is not available")
            values = None
            if field is not None:
                with suppress(FileNotFoundError), field.path.open("rb") as data:
                    values = field.values_at(data, field.row_for_step(step))
            reference, axis, terms = self.storey_terms(
                field if values is not None else None, group, reference
            )
            with self.frame_path.open("rb") as frames:
                displacement = read_floats(
                    frames, step * self.frame_width * 4, self.frame_width
                )
            return {
                "frame": frame,
                "about": reference["point"],
                "reference": reference,
                "verticalAxis": axis,
                "driftDefinition": "Drift of mean level displacement",
                "localDriftDefinition": "Largest absolute horizontal drift between vertical member end nodes, signed per axis",
                "rows": self.storey_rows(values, displacement, axis, terms),
                "availability": self.storey_availability(field),
                "coverage": self.coverage(field),
                "displacementCoverage": {
                    "frames": len(self.times),
                    "total": len(self.times),
                    "interval": 1,
                },
            }

    def storey_envelope(self, group, reference):
        with self.condition:
            if self.geometry is None:
                raise FileNotFoundError(
                    "No geometry is available for the storey envelope"
                )
            field = self.resultant_field()
            force_count = field.count if field is not None else 0
            total = len(self.times)
            key = (
                self.frame_base,
                total,
                force_count,
                field.layout.option.interval if field else None,
                group,
                json.dumps(reference, sort_keys=True),
            )
            if key in self.storey_envelopes:
                return self.storey_envelopes[key]
            progress = {
                "ready": False,
                "done": 0,
                "total": total,
                "rows": [],
                "availability": self.storey_availability(field),
                "coverage": self.coverage(field),
                "displacementCoverage": {
                    "frames": len(self.times),
                    "total": len(self.times),
                    "interval": 1,
                },
            }
            self.storey_envelopes[key] = progress
            projected = (
                deepcopy(self.ingest_storeys)
                if (
                    field is not None
                    and field is self.cut_field
                    and group is None
                    and (reference is None or reference.get("mode") == "origin")
                    and force_count == total
                )
                else None
            )
            base, width = self.frame_base, self.frame_width

        def compute():
            total = progress["total"]
            try:
                with ExitStack() as streams:
                    with self.condition:
                        if self.frame_base != base:
                            raise ValueError(
                                "The analysis domain changed while preparing the storey envelope"
                            )
                        datum, axis, terms = self.storey_terms(
                            field if force_count else None, group, reference
                        )
                        frames = streams.enter_context(self.frame_path.open("rb"))
                        force_step, force_row = None, 0
                        if force_count and not projected:
                            data = streams.enter_context(field.path.open("rb"))
                            index = streams.enter_context(field.index_path.open("rb"))
                            force_step, _ = field.index_at(index, force_row)
                    result = [
                        {
                            **item,
                            "min": {},
                            "max": {},
                            "minFrames": {},
                            "maxFrames": {},
                            "localDriftMinNodes": [None] * 3,
                            "localDriftMaxNodes": [None] * 3,
                        }
                        for item, _, _, _ in terms
                    ]
                    for step in range(total):
                        values = None
                        if step == force_step:
                            values = field.values_at(data, force_row)
                            force_row += 1
                            force_step = (
                                field.index_at(index, force_row)[0]
                                if force_row < force_count
                                else None
                            )
                        disp = read_floats(frames, step * width * 4, width)
                        for record, current in zip(
                            result,
                            self.storey_rows(values, disp, axis, terms),
                            strict=True,
                        ):
                            for name in (
                                "shear",
                                "overturningMoment",
                                "displacement",
                                "drift",
                                "meanDrift",
                                "localDrift",
                            ):
                                vector = current.get(name)
                                if vector is None:
                                    continue
                                for extreme, compare in (("min", min), ("max", max)):
                                    values_at = record[extreme].setdefault(
                                        name, vector.copy()
                                    )
                                    where = record[extreme + "Frames"].setdefault(
                                        name, [base + step] * 3
                                    )
                                    for i, value in enumerate(vector):
                                        if (
                                            value != values_at[i]
                                            and compare(value, values_at[i]) == value
                                        ):
                                            values_at[i], where[i] = value, base + step
                                        if (
                                            name == "localDrift"
                                            and where[i] == base + step
                                        ):
                                            record[f"localDrift{extreme.title()}Nodes"][
                                                i
                                            ] = current["localDriftNodes"][i]
                        with self.condition:
                            self.storey_envelopes[key] = {**progress, "done": step + 1}
                if projected:
                    for record in result:
                        for name, data in projected.get(record["level"], {}).items():
                            record[name].update(data)
                completed = {
                    **progress,
                    "ready": True,
                    "done": total,
                    "total": total,
                    "rows": result,
                    "reference": datum,
                    "about": datum["point"],
                    "verticalAxis": axis,
                }
            except (OSError, ValueError, StructError) as exc:
                completed = {**progress, "error": str(exc)}
            with self.condition:
                self.storey_envelopes[key] = completed

        Thread(target=compute, daemon=True).start()
        return progress

    @staticmethod
    def field_has_step(field, step):
        try:
            field.row_for_step(step)
        except FileNotFoundError:
            return False
        return True

    def member_interiors(self, frame, envelope):
        """Evaluate only members with possible departures from their end chord."""
        with self.condition:
            field = self.field("memberForce")
            points = self.fields.get("integrationPoints")
            sections = (
                [
                    result
                    for name, result in self.fields.items()
                    if name.startswith("sectionForce.") and result.count
                ]
                if points and points.count
                else []
            )
            key = (
                id(field),
                id(points),
                len(self.member_load_stages),
                tuple(id(result) for result in sections),
            )
            if getattr(self, "_member_candidate_key", None) != key:
                tags = set().union(*(result.entities for result in sections))
                if points:
                    tags.intersection_update(points.entities)
                unknown_selection = False
                load_tags = set()
                for stage in self.member_load_stages:
                    for load in stage["loads"]:
                        args = load["args"]
                        try:
                            selection = args[1 : args.index("-type")]
                            if args[0] in {"-ele", "-eles"}:
                                load_tags.update(map(int, selection))
                            elif args[0] == "-range":
                                lo, hi = map(int, selection)
                                load_tags.update(
                                    tag for tag in field.entities if lo <= tag <= hi
                                )
                            else:
                                unknown_selection = True
                        except (IndexError, ValueError):
                            unknown_selection = True
                self._member_unknown_selection = unknown_selection
                self._member_candidates = sorted(
                    (tags | load_tags).intersection(field.entities)
                )
                self._member_candidate_key = key
            result = {}
            if not field.count or (
                not envelope and not self.field_has_step(field, frame - self.frame_base)
            ):
                return result
            known = (
                bool(self.member_load_stages)
                and not self._member_unknown_selection
                and (envelope or self.member_load_stages[0]["start"] <= frame)
            )
            result["_defaultInterior"] = "equilibrium" if known else "interpolated"
            for tag in self._member_candidates:
                diagram = self.member_diagram(tag, frame, envelope)
                if (
                    diagram["stations"]
                    and len(diagram["stations"]) > 2
                    or diagram["interior"] != result["_defaultInterior"]
                ):
                    result[tag] = diagram
            return result

    def member_diagram(self, tag, frame, envelope=False):
        with self.condition:
            field = self.field("memberForce")
            entity = model_item(field.entities, tag, "Member")
            if not field.count:
                raise FileNotFoundError("Member history unavailable")
            components = [
                value.split(":")[1]
                for value in entity["components"][: entity["width"] // 2]
            ]
            width = len(components)
            length = self.details.elements[tag]["length"]
            axes = None
            axis_frame = field.step_at(0) if envelope else frame - self.frame_base
            if all(f"memberAxes.{i}" in self.fields for i in range(1, 4)):
                try:
                    axes = [
                        self.fields[f"memberAxes.{i}"].entity_at_step(tag, axis_frame)
                        for i in range(1, 4)
                    ]
                except FileNotFoundError:
                    pass
            sections = self.diagram_sections(tag, length, axis_frame)
            stages = []
            source_stages = self.member_load_stages
            if not envelope:
                active = next(
                    (
                        stage
                        for stage in reversed(source_stages)
                        if stage["start"] <= frame
                    ),
                    None,
                )
                source_stages = [active] if active else []
            for stage in source_stages:
                loads = []
                for load in stage["loads"]:
                    parsed = self.parse_member_load(load["args"], tag, width)
                    if parsed is False:
                        continue
                    if (
                        parsed is None
                        or load["series"].lower() not in {"linear", "constant"}
                        or load["pattern"] not in stage.get("memberLoadFactors", {})
                    ):
                        loads = None
                        break
                    loads.append((load, parsed))
                stages.append((stage, loads))
            loaded = any(loads for _, loads in stages)
            unknown = not stages or any(loads is None for _, loads in stages)
            interior = (
                "interpolated"
                if unknown
                else "equilibrium"
                if loaded
                else "recorded"
                if sections
                else "equilibrium"
            )
            if interior == "recorded" and envelope:
                sections = [
                    (x, result)
                    for x, result in sections
                    if result.count >= field.count
                    and result.layout.option.interval == field.layout.option.interval
                ]
                if not sections:
                    interior = "equilibrium"
            breaks = sorted(
                {
                    position * length
                    for _, loads in stages
                    for _, (_, _, position) in loads or []
                    if position is not None and 0 < position < 1
                }
            )
            positions = [(0.0, False), (length, True)]
            if interior == "recorded":
                positions.extend((x, True) for x, _ in sections)
            # End extrema can come from different steps. Evaluate each step
            # along the span before taking bounds, even without member loads.
            elif interior == "equilibrium" and (loaded or envelope):
                positions.extend(
                    (length * i / 20, True)
                    for i in range(1, 20)
                    if all(abs(length * i / 20 - x) > 1e-9 for x in breaks)
                )
                for x in breaks:
                    positions.extend(((x, False), (x, True)))
            positions.sort()
            stations = [x for x, _ in positions]
            result = {
                "source": "section-forces"
                if interior == "recorded"
                else "equilibrium"
                if interior == "equilibrium"
                else "linear-end-forces",
                "components": components,
                "coverage": self.coverage(field),
                "stations": stations,
                "axes": axes,
                "interior": interior,
                "memberLoads": None if unknown else loaded,
                "discontinuities": breaks,
                "recordedComponents": self.diagram_components(tag, components, sections)
                if interior == "recorded"
                else [components, *([[]] * (len(stations) - 2)), components],
            }

            inconsistent = False

            critical_peaks = [[None, None] for _ in components]

            def values(step, time, row):
                nonlocal inconsistent
                if interior == "recorded":
                    return self.diagram_values(
                        tag, components, length, row, sections, step
                    )
                left, right = [-v for v in row[:width]], list(row[width:])
                if interior == "interpolated":
                    return [left, right]
                stage, loads = next(
                    (
                        (stage, loads)
                        for stage, loads in reversed(stages)
                        if stage["start"] <= self.frame_base + step
                    ),
                    ({}, []),
                )
                factored = []
                for load, (transverse, axial, position) in loads:
                    final = stage["memberLoadFactors"][load["pattern"]]
                    final_time = stage["memberLoadTime"]
                    factor = final
                    if load["series"].lower() == "linear":
                        initial_time = stage["initialTime"]
                        if final_time:
                            factor = time * final / final_time
                        elif (
                            initial_time and load["pattern"] in stage["initialFactors"]
                        ):
                            factor = (
                                time
                                * stage["initialFactors"][load["pattern"]]
                                / initial_time
                            )
                    factored.append((transverse, axial, position, factor))
                if factored:
                    balanced = self.member_section(
                        left, width, length, length, True, factored
                    )
                    inconsistent |= any(
                        abs(expected - actual)
                        > 2e-6 * max(1, abs(start), abs(expected), abs(actual))
                        for start, expected, actual in zip(
                            left, balanced, right, strict=True
                        )
                    )
                critical = self.member_critical_stations(left, width, length, factored)
                for x in critical:
                    for j, value in enumerate(
                        self.member_section(left, width, length, x, True, factored)
                    ):
                        for k, sign in enumerate((-1, 1)):
                            previous = critical_peaks[j][k]
                            if (
                                previous is None
                                or sign * value > sign * previous["value"]
                            ):
                                critical_peaks[j][k] = {
                                    "station": x,
                                    "value": value,
                                    "frame": self.frame_base + step,
                                }
                if not envelope and critical:
                    positions[:] = sorted(
                        set(positions).union((x, True) for x in critical)
                    )
                    result["stations"] = [x for x, _ in positions]
                    result["recordedComponents"] = [
                        components,
                        *([[]] * (len(positions) - 2)),
                        components,
                    ]
                return [
                    left,
                    *(
                        self.member_section(left, width, length, x, side, factored)
                        for x, side in positions[1:-1]
                    ),
                    right,
                ]

            def finish(data):
                if not inconsistent:
                    return {**result, **data}
                endpoints = {
                    name: [rows[0], rows[-1]]
                    for name, rows in data.items()
                    if isinstance(rows, list)
                }
                return {
                    **result,
                    **data,
                    **endpoints,
                    "source": "linear-end-forces",
                    "stations": [0, length],
                    "interior": "interpolated",
                    "interiorReason": "The recorded end forces do not balance the applied member loads.",
                    "discontinuities": [],
                    "recordedComponents": [components, components],
                }

            if not envelope:
                row = field.entity_at_step(tag, axis_frame)
                return finish(
                    {
                        "frame": frame,
                        "values": values(axis_frame, self.times[axis_frame], row),
                    }
                )
            lows = [[float("inf")] * width for _ in stations]
            highs = [[-float("inf")] * width for _ in stations]
            min_frames = [[0] * width for _ in stations]
            max_frames = [[0] * width for _ in stations]
            for step, time, row in field.samples_for(tag, 0, field.count):
                for i, point in enumerate(values(step, time, row)):
                    for j, value in enumerate(point):
                        if value < lows[i][j]:
                            lows[i][j], min_frames[i][j] = value, self.frame_base + step
                        if value > highs[i][j]:
                            highs[i][j], max_frames[i][j] = (
                                value,
                                self.frame_base + step,
                            )
            return finish(
                {
                    "min": lows,
                    "max": highs,
                    "minFrames": min_frames,
                    "maxFrames": max_frames,
                    **({"criticalExtrema": critical_peaks} if not inconsistent else {}),
                }
            )

    @classmethod
    def member_critical_stations(cls, left, width, length, loads):
        breaks = sorted(
            {
                0,
                length,
                *(p * length for _, _, p, _ in loads if p is not None and 0 < p < 1),
            }
        )
        slopes = [
            sum(t[i] * factor for t, _, p, factor in loads if p is None)
            for i in range(width // 3)
        ]
        stations = set()
        for a, b in pairwise(breaks):
            force = cls.member_section(left, width, length, a, True, loads)
            for i, slope in enumerate(slopes):
                if slope:
                    root = a + force[i + 1] / slope
                    if a < root < b:
                        stations.add(root)
        return stations

    @staticmethod
    def parse_member_load(args, tag, width):
        try:
            index = args.index("-type")
            selection = args[:index]
            if selection[0] in {"-ele", "-eles"} and tag not in map(int, selection[1:]):
                return False
            if selection[0] == "-range" and not int(selection[1]) <= tag <= int(
                selection[2]
            ):
                return False
            if selection[0] not in {"-ele", "-eles", "-range"}:
                return None
            kind = args[index + 1].removeprefix("-")
            data = list(map(float, args[index + 2 :]))
            dimensions = 1 if width == 3 else 2
            if kind == "beamUniform" and len(data) in {dimensions, dimensions + 1}:
                return (
                    data[:dimensions],
                    data[dimensions] if len(data) > dimensions else 0,
                    None,
                )
            if kind == "beamPoint" and len(data) in {dimensions + 1, dimensions + 2}:
                return (
                    data[:dimensions],
                    data[dimensions + 1] if len(data) > dimensions + 1 else 0,
                    data[dimensions],
                )
        except (ValueError, IndexError):
            pass
        return None

    @staticmethod
    def member_section(left, width, length, x, right_side, loads):
        point = list(left)
        mz = width - 1
        point[mz] -= left[1] * x
        if width == 6:
            point[4] += left[2] * x
        for transverse, axial, position, factor in loads:
            if position is None:
                resultant, arm = x * factor, x / 2
            else:
                location = length * position
                if x < location or (x == location and not right_side):
                    continue
                resultant, arm = factor, x - location
            point[0] -= axial * resultant
            point[1] -= transverse[0] * resultant
            point[mz] += transverse[0] * resultant * arm
            if width == 6:
                point[2] -= transverse[1] * resultant
                point[4] -= transverse[1] * resultant * arm
        return point

    def diagram_sections(self, tag, length, step):
        locations = self.fields.get("integrationPoints")
        if not locations or tag not in locations.entities:
            return []
        try:
            points = locations.entity_at_step(tag, step)
        except FileNotFoundError:
            return []
        sections = []
        for index, position in enumerate(points, 1):
            field = self.fields.get(f"sectionForce.{index}")
            if field and tag in field.entities and 1e-6 < position < length - 1e-6:
                try:
                    field.row_for_step(step)
                except FileNotFoundError:
                    continue
                sections.append((position, field))
        return sorted(sections, key=lambda item: item[0])

    @staticmethod
    def diagram_components(tag, components, sections):
        recorded = [components]
        for _, field in sections:
            names = field.entities[tag]["components"]
            recorded.append(
                [name for name in components if ("P" if name == "N" else name) in names]
            )
        return [*recorded, components]

    @staticmethod
    def diagram_values(tag, components, length, ends, sections, step):
        width = len(components)
        points = [interpolate_ends(ends, width, 0)]
        for position, field in sections:
            values = field.entity_at_step(tag, step)
            by_component = dict(
                zip(field.entities[tag]["components"], values, strict=True)
            )
            by_component["N"] = by_component.pop("P", None)
            linear = interpolate_ends(ends, width, position / length)
            points.append(
                [
                    by_component[name]
                    if by_component.get(name) is not None
                    else fallback
                    for name, fallback in zip(components, linear, strict=True)
                ]
            )
        points.append(interpolate_ends(ends, width, 1))
        return points

    def read_events(self, since):
        with self.condition:
            self.condition.wait_for(
                lambda: len(self.events) > since or self.status != "running",
                timeout=STREAM_WAIT_S,
            )
            return self.status, self.events[since:], len(self.events)

    @property
    def frame_count(self):
        return self.frame_base + len(self.times)

    @property
    def frame_width(self):
        return 3 * len(self.node_indices)

    def append_frame(self, frame):
        if len(frame.disp) != self.frame_width * 4:
            raise ValueError("Frame width does not match geometry")
        with self.frame_path.open("ab") as stream:
            stream.write(frame.disp)
        envelope = self.envelope
        peak_squared = 0.0
        minimum = self.extremes["min"]
        maximum = self.extremes["max"]
        magnitude = self.extremes["peakMagnitude"]
        min_frame = self.extreme_frames["min"]
        max_frame = self.extreme_frames["max"]
        magnitude_frame = self.extreme_frames["peakMagnitude"]
        index = self.frame_count
        for i, (x, y, z) in enumerate(XYZ.iter_unpack(frame.disp)):
            for axis, value in enumerate((x, y, z)):
                component = 3 * i + axis
                if value < minimum[component]:
                    minimum[component] = value
                    min_frame[component] = index
                if value > maximum[component]:
                    maximum[component] = value
                    max_frame[component] = index
                offset = 4 * i + axis
                envelope[offset] = max(envelope[offset], abs(value))
            squared = x * x + y * y + z * z
            peak_squared = max(peak_squared, squared)
            if squared > magnitude[i]:
                magnitude[i] = squared
                magnitude_frame[i] = index
                envelope[4 * i + 3] = sqrt(squared)
        self.times.append(frame.time)
        self.peaks.append(sqrt(peak_squared))
        if frame.reaction is not None:
            self.reaction_data.extend((frame.time, *frame.reaction))

    def read_geometry(self):
        with self.condition:
            if self.geometry is None:
                raise FileNotFoundError("Geometry is not available")
            return self.details, self.model_id

    def last_nodal_balance(self):
        """Compare the final committed reactions with the recorded force terms."""
        transient = self.details is not None and self.details.transient

        def unavailable(reason):
            if transient:
                return {"kind": "transient", "status": "unavailable", "reason": reason}
            return None

        if self.status != "completed" or self.analyze_failed or not self.details:
            return unavailable("The analysis did not complete successfully.")
        # A unique final time identifies a static step even if earlier
        # reactions were not recorded. Transients also need aligned inertia.
        if (
            not self.times
            or not self.reaction_data
            or (
                len(self.reaction_data) != 4 * len(self.times)
                and (transient or self.times.count(self.times[-1]) != 1)
            )
        ):
            return unavailable(
                "The final support reaction cannot be matched to a frame."
            )
        step = len(self.times) - 1
        time = self.times[step]
        frame = self.frame_base + step
        if not self.member_load_stages or self.reaction_data[-4] != time:
            return unavailable(
                "Final-frame loads or support reactions are unavailable."
            )
        stage = self.member_load_stages[-1]
        if stage["start"] > frame or stage.get("memberLoadTime") != time:
            return unavailable("Applied load factors are unavailable at this frame.")
        if stage.get("loads"):
            return unavailable(
                "Member loads are outside the recorded nodal force balance."
            )
        if transient and any(
            pattern["type"] != "Plain"
            for pattern in self.details.metadata.get("patterns", ())
        ):
            return unavailable(
                "Excitation and other non-Plain pattern forces cannot be reconstructed."
            )

        ndm = self.details.geometry.ndm
        if transient and any(
            not set(range(1, ndm + 1)).issubset(fix.dofs) for fix in self.geometry.fixed
        ):
            return unavailable(
                "The aggregate reaction includes free directions at partially restrained nodes."
            )
        factors = stage.get("memberLoadFactors", {})
        applied = [0.0] * 3
        scale = 0.0
        for node in self.details.nodes.values():
            for load in node.get("loads", ()):
                factor = factors.get(str(load["pattern"]))
                if factor is None:
                    return unavailable(
                        "A nodal load is missing its final-frame factor."
                    )
                for axis, value in enumerate(load["values"][:ndm]):
                    applied[axis] += factor * value
                    scale += abs(factor * value)
        reaction = self.reaction_data[-3:]
        if transient:
            try:
                inertia, inertia_scale = self.final_nodal_inertia(step, time)
            except (FileNotFoundError, StructError, ValueError):
                return unavailable(
                    "Matching acceleration and nodal mass are required at every massive free translational DOF."
                )
        else:
            inertia, inertia_scale = [0.0] * 3, 0.0

        residual = [
            a + r - m for a, r, m in zip(applied, reaction, inertia, strict=True)
        ]
        scale += inertia_scale
        if not all(map(isfinite, [scale, *residual])):
            return unavailable("The recorded force terms are non-finite.")
        if not transient:
            if not scale:
                return None
            return {
                "applied": applied,
                "residual": residual,
                "relative": max(map(abs, residual)) / scale,
            }

        scale += sum(map(abs, reaction))
        if not isfinite(scale):
            return unavailable("The recorded force scale is non-finite.")
        return {
            "kind": "transient",
            "status": "partial",
            "frame": frame,
            "time": time,
            "applied": applied,
            "inertia": inertia,
            "reaction": reaction.tolist(),
            "residual": residual,
            "relative": max(map(abs, residual)) / scale if scale else None,
            "reason": (
                "Damping, element inertia and loads outside the captured nodal definitions "
                "are not accounted for. Equilibrium is unverified."
            ),
        }

    def final_nodal_inertia(self, step, time):
        ndm = self.details.geometry.ndm
        terms = []
        for tag, node in self.details.nodes.items():
            mass = node.get("mass", ())
            if len(mass) < ndm or not all(map(isfinite, mass[:ndm])):
                raise ValueError("Missing translational nodal mass")
            for axis in range(ndm):
                # The plain reaction recorder excludes inertia. A fixed DOF's
                # inertia cancels when converting the recorded reaction to a
                # dynamic support reaction and then subtracting total inertia.
                if mass[axis] and axis + 1 not in node.get("fixed", ()):
                    terms.append((tag, axis, mass[axis]))

        inertia = [0.0] * 3
        scale = 0.0
        if terms:
            field = self.fields.get("nodeAcceleration")
            if field is None:
                raise FileNotFoundError("Acceleration is not captured")
            row = field.row_for_step(step)
            with field.path.open("rb") as data, field.index_path.open("rb") as index:
                if field.index_at(index, row) != (step, time):
                    raise ValueError("Acceleration frame does not match")
                values = field.values_at(data, row)
            if len(values) != field.layout.width:
                raise ValueError("Incomplete acceleration row")
            for tag, axis, mass in terms:
                entity = field.entities.get(tag)
                if entity is None or entity["width"] <= axis:
                    raise ValueError("Missing nodal acceleration")
                term = mass * values[entity["offset"] + axis]
                inertia[axis] += term
                scale += abs(term)
        return inertia, scale

    def reactions(self):
        with self.condition:
            if self.geometry is None:
                raise FileNotFoundError("Reactions are not available")
            balance = self.last_nodal_balance()
            return {
                **({"nodalBalance": balance} if balance else {}),
                "nodes": [fix.node for fix in self.geometry.fixed],
                **{
                    key: self.reaction_data[index::4].tolist()
                    for index, key in enumerate(("times", "fx", "fy", "fz"))
                },
            }

    def info(self):
        with self.condition:
            owner = self.domain_parent or self
            info = {
                "runId": self.run_id,
                "domainIndex": self.domain_index,
                "pinned": owner.pinned,
                "saved": owner.saved,
                "bytes": self.disk_bytes,
                "path": str(self.script),
                "status": self.status,
                "outcome": "completed-with-failures"
                if self.status == "completed" and self.analyze_failed
                else self.status,
                **(
                    {"scriptMtime": self.script_mtime}
                    if self.script_mtime is not None
                    else {}
                ),
                "startedAt": self.started_at,
                "frames": self.frame_count,
                "calls": self.calls,
            }
            if self.domain_parent is not None:
                self.inherit_run_metadata()
                info["parentRunId"] = self.domain_parent.run_id
            if self.units is not None:
                info["units"] = self.units
            if self.provenance is not None:
                info["provenance"] = self.provenance
            if self.engine_info is not None:
                info["engine"] = self.engine_info
            if self.threads is not None:
                info["threads"] = self.threads
            error = self.error or (self.stderr if self.status == "failed" else None)
            if error:
                info["error"] = error
            if self.wall_ms is not None:
                info["wallMs"] = self.wall_ms
            return info

    def read_frame_meta(self, since):
        with self.condition:
            self.condition.wait_for(
                lambda: self.frame_count > since or self.status != "running",
                timeout=STREAM_WAIT_S,
            )
            start = max(0, since - self.frame_base)
            return {
                "firstFrame": self.frame_base,
                "count": self.frame_count,
                "next": self.frame_count,
                "times": self.times[start:],
                "peaks": self.peaks[start:],
            }

    def relative_peaks(self, reference, start, count):
        """Reduce a newly captured range without transferring its frames to the UI."""
        with self.condition:
            if (
                not self.frame_base <= reference < start
                or count < 1
                or start + count > self.frame_count
            ):
                raise ValueError("Invalid relative displacement frame range")
            size = self.frame_width * 4
            base = self.frame_base
            stream = self.frame_path.open("rb")
        # A run can keep appending frames while we scan this immutable prefix.
        with stream:
            stream.seek((reference - base) * size)
            origin = stream.read(size)
            stream.seek((start - base) * size)
            px = py = pz = squared = 0.0
            for _ in range(count):
                row = stream.read(size)
                if len(row) != size or len(origin) != size:
                    raise ValueError("Incomplete displacement frame")
                for (x, y, z), (u, v, w) in zip(
                    XYZ.iter_unpack(row), XYZ.iter_unpack(origin)
                ):
                    x, y, z = x - u, y - v, z - w
                    px, py, pz = max(px, abs(x)), max(py, abs(y)), max(pz, abs(z))
                    squared = max(squared, x * x + y * y + z * z)
        return [px, py, pz, sqrt(squared)]

    def read_frame_data(self, start, count):
        with self.condition:
            start = min(max(start, self.frame_base), self.frame_count)
            width = self.frame_width
            count = min(count, self.frame_count - start)
            if count == 0:
                return b"", start, 0, width
            row_bytes = width * 4
            count = min(count, max(1, FRAME_RESPONSE_BYTES // row_bytes))
            stream = self.frame_path.open("rb")
            offset = (start - self.frame_base) * row_bytes
        with stream:
            stream.seek(offset)
            return stream.read(count * row_bytes), start, count, width

    def history(self, tag):
        with self.condition:
            if tag not in self.node_indices:
                raise FileNotFoundError("Node not found in the current domain")
            offset = self.node_indices[tag] * XYZ.size
            row_bytes = self.frame_width * 4
            times = self.times.copy()
            stream = self.frame_path.open("rb")
        ux, uy, uz = [], [], []
        # Map only the committed prefix. A live writer can append more frames
        # without changing the snapshot, and a run move keeps the same inode.
        with stream, ExitStack() as files:
            frames = None
            if times:
                with suppress(OSError, OverflowError):
                    frames = files.enter_context(
                        mmap.mmap(
                            stream.fileno(),
                            len(times) * row_bytes,
                            access=mmap.ACCESS_READ,
                        )
                    )
                    if row_bytes > mmap.PAGESIZE and hasattr(mmap, "MADV_RANDOM"):
                        frames.madvise(mmap.MADV_RANDOM)
            for index in range(len(times)):
                position = index * row_bytes + offset
                if frames is not None:
                    x, y, z = XYZ.unpack_from(frames, position)
                else:
                    stream.seek(position)
                    x, y, z = XYZ.unpack(stream.read(XYZ.size))
                ux.append(x)
                uy.append(y)
                uz.append(z)
        return {"times": times, "ux": ux, "uy": uy, "uz": uz}

    def read_envelope(self):
        with self.condition:
            values = self.envelope
            if byteorder != "little":
                values = values[:]
                values.byteswap()
            return values.tobytes(), len(self.times)

    def envelope_extremes(self, tag):
        with self.condition:
            if self.geometry is None or tag not in self.node_indices or not self.times:
                raise FileNotFoundError("Node displacement envelope is not available")
            node = self.node_indices[tag]
            start = 3 * node
            minimum = list(self.extremes["min"][start : start + 3])
            maximum = list(self.extremes["max"][start : start + 3])
            min_frame = list(self.extreme_frames["min"][start : start + 3])
            max_frame = list(self.extreme_frames["max"][start : start + 3])
            peaks = [
                max((abs(lo), -left), (abs(hi), -right))
                for lo, hi, left, right in zip(minimum, maximum, min_frame, max_frame)
            ]
            return {
                "node": tag,
                "firstFrame": self.frame_base,
                "min": minimum,
                "max": maximum,
                "minFrame": min_frame,
                "maxFrame": max_frame,
                "peakAbs": [value for value, _ in peaks],
                "peakAbsFrame": [-frame for _, frame in peaks],
                "peakMagnitude": sqrt(self.extremes["peakMagnitude"][node]),
                "peakMagnitudeFrame": self.extreme_frames["peakMagnitude"][node],
            }

    def request_cancel(self):
        with self.condition:
            if self.status == "running":
                self.cancel.set()

    def refuse_results(self, reason):
        with self.condition:
            self.pinned = False
            self.error = reason
            # Publish a new empty result domain before the terminal event. A
            # client that already displayed live frames then drops those rows.
            self.domains.clear()
            if self.geometry is not None:
                self.emit(Model(self.geometry, details=self.details), retain=False)
            retired = self.workdir.with_name(f".{self.run_id}-over-budget")
            os.rename(self.workdir, retired)
            self.workdir.mkdir()
            shutil.rmtree(retired)
            self.frame_path = None
            self.disk_bytes = 0
            self.emit(TclError(message=reason, trace=reason, file=str(self.script)))

    def finish(self, code):
        with self.condition:
            status = "completed" if code == 0 else "failed"
            if self.cancel.is_set():
                status = "cancelled"
            self.emit(Status(status, code, round((monotonic() - self.started) * 1000)))


def result_size(directory):
    return sum(
        file.stat().st_size
        for file in directory.rglob("*")
        if file.is_file() and not file.is_symlink()
    )


def transfer_run(source, target):
    """Move a run atomically, staging and verifying cross-volume copies."""
    if target.exists():
        raise FileExistsError(
            errno.EEXIST, "A run already occupies the destination", target
        )
    try:
        os.rename(source, target)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    with TemporaryDirectory(prefix=".transfer-", dir=target.parent) as scratch:
        staged = Path(scratch) / "run"
        staged.mkdir()
        for path in source.rglob("*"):
            if path.is_file() and not path.is_symlink():
                dest = staged / path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                if dest.stat().st_size != path.stat().st_size:
                    raise OSError("Result file size changed during the copy")
        with TemporaryDirectory(prefix=".transferred-", dir=source.parent) as backup:
            old = Path(backup) / "run"
            os.rename(source, old)
            try:
                os.rename(staged, target)
            except OSError:
                os.rename(old, source)
                raise


def _display_path(path):
    """A path for display: relative to the working directory, else with ~ for home."""
    path = Path(path)
    for base, prefix in ((Path.cwd(), ""), (Path.home(), "~/")):
        try:
            return prefix + str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(path)


def model_data(model):
    return {
        **vars(model),
        "geometry": model.geometry.to_json(),
        "fibers": {
            tag: b64encode(values).decode("ascii")
            for tag, values in model.fibers.items()
        },
    }


def restore_model(data):
    if not isinstance(data, dict) or data["modes"] or data["shapes"]:
        raise ValueError("Unexpected cached model")
    geometry = data["geometry"]
    geometry["elements"] = [Element(**row) for row in geometry["elements"]]
    geometry["fixed"] = [Fixity(**row) for row in geometry["fixed"]]
    data["geometry"] = Geometry(**geometry)
    for key in ("nodes", "elements"):
        data[key] = {int(tag): row for tag, row in data[key].items()}
    data["fibers"] = {
        tag: array("d", b64decode(values, validate=True))
        for tag, values in data["fibers"].items()
    }
    model = ModelDetails(**data)
    if (
        len(model.geometry.coords) != 3 * len(model.geometry.nodeIds)
        or len(model.geometry.nodeIds) != len(model.nodes)
        or len(model.geometry.elements) != len(model.elements)
        or not isinstance(model.snapshot, str)
        or any(len(fibers) % 4 for fibers in model.fibers.values())
    ):
        raise ValueError("Invalid cached model geometry")
    return model


class InspectionCache:
    """Keep verified model snapshots in a fixed number of private disk slots."""

    def __init__(self, directory):
        self.directory = directory

    def path(self, script):
        slot = int.from_bytes(sha256(os.fsencode(script)).digest()[:4]) % CACHE_SLOTS
        return self.directory / f"{slot}.snapshot"

    def private_directory(self):
        info = self.directory.lstat()
        return (
            stat.S_ISDIR(info.st_mode)
            and info.st_uid == os.getuid()
            and not (info.st_mode & 0o077)
        )

    def load(self, script, engine_key, validate_inputs):
        try:
            if not self.private_directory():
                return None
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(self.path(script), flags), "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    return None
                header = json.loads(stream.readline(MAX_HEADER))
                if header["id"] != [CACHE_VERSION, byteorder, str(script), engine_key]:
                    return None
                files = tuple(
                    (name, optional) for (name, optional), _ in header["files"]
                )
                if (
                    (str(script), False) not in files
                    or (str(script.with_suffix(".strut.json")), True) not in files
                    or any(type(optional) is not bool for _, optional in files)
                ):
                    return None
                signatures = validate_inputs(files)
                if (
                    signatures is None
                    or json.loads(json.dumps(signatures)) != header["files"]
                ):
                    return None
                compressed = stream.read(MAX_COMPRESSED + 1)
                if len(compressed) > MAX_COMPRESSED:
                    return None
            decoder = zlib.decompressobj()
            raw = decoder.decompress(compressed, MAX_MODEL + 1)
            if len(raw) > MAX_MODEL or not decoder.eof or decoder.unused_data:
                return None
            model = restore_model(json.loads(raw))
            if validate_inputs(files) == signatures:
                return signatures, model
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
            RecursionError,
            zlib.error,
        ):
            pass
        return None

    def store(self, script, engine_key, signatures, model):
        try:
            if model.modes or model.shapes:
                return
            header = (
                json.dumps(
                    {
                        "id": [CACHE_VERSION, byteorder, str(script), engine_key],
                        "files": signatures,
                    }
                ).encode()
                + b"\n"
            )
            if len(header) >= MAX_HEADER:
                return
            raw = json.dumps(model_data(model), separators=(",", ":")).encode()
            if len(raw) > MAX_MODEL:
                return
            compressed = zlib.compress(raw, level=1)
            if len(compressed) > MAX_COMPRESSED:
                return
            self.directory.mkdir(mode=0o700, exist_ok=True)
            if not self.private_directory():
                return
            path = self.path(script)
            staging = path.with_suffix(".tmp")
            flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
            # One staging file per slot keeps interrupted and concurrent writes bounded.
            with os.fdopen(
                os.open(path.with_suffix(".lock"), flags, 0o600), "wb"
            ) as lock:
                flock(lock, LOCK_EX)
                try:
                    staging.unlink(missing_ok=True)
                    with os.fdopen(
                        os.open(staging, flags | os.O_EXCL, 0o600), "wb"
                    ) as stream:
                        stream.write(header)
                        stream.write(compressed)
                    staging.replace(path)
                finally:
                    staging.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            pass


class Workspace:
    def __init__(
        self,
        engine: Engine,
        roots,
        output_reader,
        catalog_adapters,
        saved_runs=None,
        database=None,
    ):
        self.database = database
        self.telemetry = Telemetry(database, engine)
        self.engine = engine
        self.output_reader = output_reader
        self.max_threads = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        ) or 1
        self.roots = list(
            dict.fromkeys(root.resolve() for root in roots if root.is_dir())
        )
        self.runs = {}
        self.last_evicted = None
        self.lock = Lock()
        self.inspect_lock = Lock()
        self.inspect_cancel = Event()
        self.models = OrderedDict()
        self.model_keys = {}
        self.capture_layout_lock = Lock()
        self.capture_layout_cache = OrderedDict()
        self.workers = set()
        self.closed = False
        cache = (
            Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "strut-gui"
        )
        cache.mkdir(parents=True, exist_ok=True)
        self.inspection_cache = InspectionCache(cache / "model-inspection-v1")
        self.temp = TemporaryDirectory(prefix="server-", dir=cache)
        self.reserve_bytes = max(
            0, int(os.environ.get("STRUT_GUI_RESERVE_BYTES", str(CAPTURE_RESERVE)))
        )
        budget = os.environ.get("STRUT_GUI_RETENTION_BYTES")
        self.retention_budget = None if budget is None else max(0, int(budget))
        default_saved = (
            Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
            / "strut-gui"
            / "runs"
        )
        self.saved_runs = Path(saved_runs or default_saved).expanduser().resolve()
        self.saved_runs.mkdir(parents=True, exist_ok=True)
        restored = []
        for directory in self.saved_runs.iterdir():
            if (
                directory.is_dir()
                and not directory.name.startswith(".")
                and not directory.is_symlink()
            ):
                with suppress(OSError, ValueError, KeyError, TypeError):
                    restored.append(Run.restore(directory))
        self.runs.update(
            (run.run_id, run)
            for run in sorted(restored, key=lambda run: run.started_at)
        )
        self.state = (
            Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
            / "strut-gui"
        )
        self.state.mkdir(parents=True, exist_ok=True)
        self.catalog = Catalog(self.roots, self.state, catalog_adapters)
        self.refresh_catalog()
        for run in self.runs.values():
            self.telemetry.run(run, imported=True)
            self.telemetry.artifacts(run)

    def refresh_catalog(self):
        self.scripts = self.catalog.refresh()
        self.telemetry.catalog(self.scripts, self.catalog.records, self.catalog.edges)

    def meta(self):
        threads = {"default": self.max_threads, "max": self.max_threads}
        if os.getenv("STRUT_BACKEND") == "gpu":
            explicit = os.getenv("STRUT_THREADS", "")
            if explicit.isdecimal() and 1 <= int(explicit) <= self.max_threads:
                threads["default"] = int(explicit)
            elif (
                not explicit
                and os.getenv("STRUT_GPU_CALIBRATE") != "0"
                and os.getenv("STRUT_GPU_STEEL") != "0"
                and (os.getenv("STRUT_GPU_FIBERS") or "auto") == "auto"
            ):
                # Sending the numeric maximum would override launcher calibration.
                threads["auto"] = True
        engine = {"name": self.engine.name, "version": self.engine.version()}
        if self.engine.binary is not None:
            engine["binary"] = self.engine.binary
        return {
            "engine": engine,
            "retention": {
                "budgetBytes": self.retention_budget,
                "sessionOnly": False,
                "savedRunsDirectory": str(self.saved_runs),
            },
            "savedRunsDirectory": str(self.saved_runs),
            "savedRunsDisplay": _display_path(self.saved_runs),
            **(self.engine.metadata() if hasattr(self.engine, "metadata") else {}),
            "roots": [str(root) for root in self.roots],
            "threads": threads,
        }

    def close(self):
        with self.lock:
            self.closed = True
            self.inspect_cancel.set()
            for run in self.runs.values():
                run.request_cancel()
            workers = list(self.workers)
        for worker in workers:
            worker.join()
        with self.inspect_lock:
            self.temp.cleanup()
        for run in self.runs.values():
            if not run.saved:
                self.telemetry.artifacts(run, "released")

    def observe(self, script, edges, *, complete, inspect):
        with self.lock:
            self.scripts = self.catalog.observe(script, edges, complete, inspect)
            self.telemetry.catalog(
                self.scripts, self.catalog.records, self.catalog.edges
            )

    def script_tree(self, path):
        script = str(self.script_path(path))
        with self.lock:
            return self.catalog.tree(script)

    def script_path(self, path):
        if not isinstance(path, str) or not path:
            raise ValueError("A script path is required")
        resolved = Path(path).resolve()
        if not any(resolved.is_relative_to(root) for root in self.roots):
            raise PermissionError("Script path is outside the workspace roots")
        if (
            resolved.suffix.lower() not in self.catalog.adapters
            or not resolved.is_file()
        ):
            raise FileNotFoundError("Script not found")
        return resolved

    def open_script(self, path):
        with self.telemetry.activity("open", path) as event:
            return self._open_script(path, event)

    def _open_script(self, path, event):
        if not isinstance(path, str) or not path:
            raise ValueError("A script path is required")
        script = Path(path).resolve()
        if self.database is not None:
            event["path"] = str(script)
        if script.suffix.lower() not in self.catalog.adapters or not script.is_file():
            raise FileNotFoundError("Script not found")
        self.telemetry.script_details(event, script)
        with self.lock:
            if script.parent not in self.roots:
                self.roots.append(script.parent)
            self.refresh_catalog()
            for row in self.scripts:
                if row.path == str(script):
                    return row
        raise FileNotFoundError("Script not found")

    def source(self, path):
        return self._source(path)

    def _source(self, path, *, fingerprint=False):
        script = self.script_path(path)
        with script.open("rb") as stream:
            raw = stream.read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = (
                    raw.decode("latin-1")
                    if script.suffix.lower() == ".tcl"
                    else raw.decode("utf-8", errors="replace")
                )
            result = {
                "path": str(script),
                "text": text.replace("\r\n", "\n").replace("\r", "\n"),
                "mtime": os.fstat(stream.fileno()).st_mtime,
            }
            if fingerprint:
                result["sha256"] = sha256(raw).hexdigest()
            return result

    def save_source(self, path, text):
        script = self.script_path(path)
        if not isinstance(text, str):
            raise TypeError("Script text must be a string")
        with self.inspect_lock, open_directory(script.parent) as directory:
            mode = os.stat(script.name, dir_fd=directory, follow_symlinks=False).st_mode
            temp = f".strut-gui-{uuid4().hex}.tmp"
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            fd = os.open(temp, flags, 0o600, dir_fd=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(text)
                    stream.flush()
                    os.fchmod(stream.fileno(), mode & 0o777)
                    mtime = os.fstat(stream.fileno()).st_mtime
                os.replace(
                    temp, script.name, src_dir_fd=directory, dst_dir_fd=directory
                )
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(temp, dir_fd=directory)
        with self.lock:
            self.refresh_catalog()
        return {"path": str(script), "mtime": mtime}

    def inspect_key(self, script):
        entries = []
        with os.scandir(script.parent) as files:
            for entry in files:
                try:
                    stat = entry.stat()
                except FileNotFoundError:
                    continue
                if not entry.is_dir():
                    entries.append((entry.name, stat.st_mtime_ns, stat.st_size))
        with self.lock:
            for target in self.catalog.reachable(str(script)):
                try:
                    stat = Path(target).stat()
                except FileNotFoundError:
                    continue
                entries.append((target, stat.st_mtime_ns, stat.st_size))
        engine = (
            self.engine.for_script(script)
            if hasattr(self.engine, "for_script")
            else self.engine
        )
        binary = engine.binary
        stat = Path(shutil.which(binary) or binary).stat() if binary else None
        engine_key = (binary, stat.st_mtime_ns, stat.st_size) if stat else None
        return script, tuple(sorted(entries)), engine_key

    def remember(self, script, model, key=None):
        model_id = model_identity(script, model)
        with self.lock:
            if model_id in self.models:
                previous_key, previous = self.models.pop(model_id)
                previous.shapes.update(model.shapes)
                model = previous
                if key is None:
                    key = previous_key
                elif previous_key is not None:
                    self.model_keys.pop(previous_key, None)
            self.models[model_id] = key, model
            if key is not None:
                self.model_keys[key] = model_id
            if len(self.models) > MODEL_CACHE_SIZE:
                _, (expired, _) = self.models.popitem(last=False)
                if expired is not None:
                    self.model_keys.pop(expired, None)
        return model_id

    def inspect(self, path):
        with self.telemetry.activity(
            "inspection", path, cancel=self.inspect_cancel
        ) as event:
            script = self.script_path(path)
            self.telemetry.script_details(event, script)
            model_id, model, source = self._inspect(script)
            if self.database is not None:
                event["options"]["source"] = source
            self.telemetry.model_details(event, model_id, model)
            return model_id, model

    def _inspect(self, script):
        with self.inspect_lock:
            if self.inspect_cancel.is_set():
                raise ValueError("The workspace is closing")
            with self.lock:
                if self.catalog.is_stale(script):
                    self.refresh_catalog()
            adapter = (
                self.engine.for_script(script)
                if hasattr(self.engine, "for_script")
                else self.engine
            )
            if getattr(adapter, "memoize_inspection", False):
                key = self.inspect_key(script)
                if cached := self.remembered_model(key):
                    return *cached, "memory cache"
                model = self.engine.inspect(script, cancel=self.inspect_cancel)
                return self.remember(script, model, key), model, "solver"

            engine_signature = getattr(adapter, "inspection_signature", None)
            engine_key = engine_signature() if engine_signature else None
            if engine_key is not None:
                with self.lock:
                    previous = next(
                        (
                            key
                            for key in reversed(self.model_keys)
                            if key[:2] == (script, engine_key)
                        ),
                        None,
                    )
                if previous is not None:
                    files = tuple(name for name, _ in previous[2])
                    if adapter.revalidate_inspection(files) == previous[2] and (
                        remembered := self.remembered_model(previous)
                    ):
                        return *remembered, "memory cache"
                if cached := self.inspection_cache.load(
                    script, engine_key, adapter.revalidate_inspection
                ):
                    signatures, model = cached
                    key = script, engine_key, signatures
                    if engine_signature() == engine_key:
                        return self.remember(script, model, key), model, "disk cache"
                signatures = adapter.inspection_inputs(script)
            else:
                signatures = None
            if signatures is not None:
                files = tuple(name for name, _ in signatures)
                key = script, engine_key, signatures
            model = self.engine.inspect(script, cancel=self.inspect_cancel)
            if (
                signatures is not None
                and not self.inspect_cancel.is_set()
                and adapter.revalidate_inspection(files) == signatures
                and engine_signature() == engine_key
            ):
                self.inspection_cache.store(script, engine_key, signatures, model)
                return self.remember(script, model, key), model, "solver"
            return self.remember(script, model), model, "solver"

    def remembered_model(self, key):
        with self.lock:
            model_id = self.model_keys.get(key)
            if model_id:
                self.models.move_to_end(model_id)
                return model_id, self.models[model_id][1]

    def modes(self, path, count):
        with self.telemetry.activity(
            "inspection",
            path,
            cancel=self.inspect_cancel,
            options={"modeCount": count},
            operation="modal",
        ) as event:
            return self._modes(path, count, event)

    def _modes(self, path, count, event):
        if type(count) is not int or not 1 <= count <= 50:
            raise ValueError("count must be an integer from 1 to 50")
        script = self.script_path(path)
        self.telemetry.script_details(event, script)
        with self.inspect_lock:
            if self.inspect_cancel.is_set():
                raise ValueError("The workspace is closing")
            started = monotonic()
            stage = {"call": 1, "kind": "modal", "command": f"eigen {count}"}
            try:
                model = self.engine.inspect(script, count, self.inspect_cancel)
            except Exception:
                self.telemetry.modal_stage(event, stage, started, "failed")
                raise
            self.telemetry.modal_stage(event, stage, started, "success")
            cumulative = defaultdict(float)
            modes = []
            for mode in model.modes or []:
                suspect = False
                reported = mode.get("cumulativeParticipationMassRatios") or {}
                for axis, value in (mode.get("participationMassRatios") or {}).items():
                    cumulative[axis] += value
                    total = cumulative[axis]
                    suspect |= not isfinite(total) or value < -0.01 or total > 100.01
                    if axis in reported:
                        suspect |= (
                            not isfinite(reported[axis])
                            or abs(total - reported[axis]) > 0.01
                        )
                modes.append({**mode, "participationSuspect": suspect})
            model_id = self.remember(script, model)
            self.telemetry.model_details(event, model_id, model)
            return {"modelId": model_id, "modes": modes}

    def model(self, model_id):
        with self.lock:
            if model_id in self.models:
                self.models.move_to_end(model_id)
                return self.models[model_id][1]
            for run in self.runs.values():
                with run.condition:
                    for domain in (run, *reversed(run.domains)):
                        if domain.model_id == model_id:
                            return domain.details
        raise FileNotFoundError("Model not found")

    def model_properties(self, model_id):
        model = self.model(model_id)
        enrich = getattr(self.engine, "model_properties", None)
        return enrich(model) if enrich else model.properties

    def checks(self, model_id):
        return model_checks(self.model(model_id))

    def node(self, model_id, tag):
        return model_item(self.model(model_id).nodes, tag, "Node")

    def element(self, model_id, tag):
        return model_item(self.model(model_id).elements, tag, "Element")

    def section(self, model_id, tag):
        model = self.model(model_id)
        section = model_item(model.sections, tag, "Section")
        values = iter(model.fibers.get(tag, ()))
        profiles = model.geometry.profiles
        key = section_profile_key(tag, model.sections, profiles)
        return {
            **section,
            **profiles.get(key, {}),
            "fibers": [
                {"y": y, "z": z, "area": area, "material": int(material)}
                for y, z, area, material in zip(values, values, values, values)
            ],
        }

    def mode_shape(self, model_id, index):
        return model_item(self.model(model_id).shapes, index, "Mode")

    def validate_threads(self, threads):
        if threads is not None and (
            type(threads) is not int or not 1 <= threads <= self.max_threads
        ):
            raise ValueError(f"threads must be an integer from 1 to {self.max_threads}")

    def state_file(self, script):
        return self.state / f"{sha256(os.fsencode(script)).hexdigest()}.json"

    def load_state(self, script):
        key = f"model:{script}"
        saved = self.telemetry.load_state(key)
        if saved is not None:
            return saved
        try:
            old_state = json.loads(self.state_file(script).read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(old_state, dict):
            return {}
        self.telemetry.write_state(key, old_state)
        return old_state

    def write_state(self, script, state):
        if self.telemetry.write_state(f"model:{script}", state):
            return
        path = self.state_file(script)
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(state))
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def capture_plan(
        self, path, threads, capture, steps=None, *, preview_id=None, study=False
    ):
        self.validate_threads(threads)
        validate_capture_steps(steps)
        script = self.script_path(path)
        # Only advisory previews can refer to an already displayed model. Start
        # always inspects the current inputs and checks actual storage itself.
        model = None
        if isinstance(preview_id, str):
            with self.lock:
                entry = self.models.get(preview_id)
                if entry and model_identity(script, entry[1]) == preview_id:
                    model = entry[1]
        if study:
            # The generated sibling lives only for this job. Do not register
            # its random filename as a model, diagnostic, or inspection cache.
            with self.inspect_lock:
                model = self.engine.inspect(script, cancel=self.inspect_cancel)
        elif model is None:
            _, model = self.inspect(path)
        fingerprint = sha256(repr(self.inspect_key(script)).encode()).hexdigest()
        state = self.load_state(script)
        history = [
            entry
            for entry in state.get("history", [])
            if entry["fingerprint"] == fingerprint
        ]
        override = steps is not None
        if override:
            step_source = "user"
        elif history:
            steps, step_source = history[-1]["steps"], "history"
        else:
            steps = self.engine.estimate_steps(script)
            step_source = "literals" if steps is not None else "unknown"
            if self.engine.name == "fake":
                step_source = "synthetic"
        engine = (
            self.engine.for_script(script)
            if hasattr(self.engine, "for_script")
            else self.engine
        )
        version = engine.version()
        layout_key = id(model), fingerprint, version
        # Availability uses the whole model even when capture has a scope.
        available, supported = self._capture_layout_sizes(
            model,
            layout_key,
            {key: CaptureOption() for key in CAPTURE_CATALOG},
            include_ranges=True,
        )
        matching = [
            entry
            for entry in history
            if entry["engine"] == version and entry["threads"] == threads
        ]
        free = shutil.disk_usage(self.temp.name).free

        def plan_for(selection):
            return self._capture_estimate(
                model,
                layout_key,
                available,
                selection,
                threads,
                steps,
                step_source,
                free,
                version,
                matching,
            )

        full = plan_for({"preset": "full"})
        recommendation_reason = capture_default_limit(
            full[0], len(model.elements), self.retention_budget
        )
        if recommendation_reason is None:
            default = full
            recommendation_reason = (
                "Full recording fits the default storage and time limits."
            )
        else:
            standard = plan_for({"preset": "standard"})
            standard_limit = capture_default_limit(
                standard[0], len(model.elements), self.retention_budget
            )
            if standard_limit:
                default = plan_for({"preset": "quick"})
                recommendation_reason = standard_limit
            else:
                default = standard

        recommended = {
            "preset": default[0]["capture"]["preset"],
            "reason": recommendation_reason,
        }
        if capture is None or capture == default[0]["capture"]:
            plan, options = default
        elif capture == full[0]["capture"]:
            plan, options = full
        else:
            plan, options = plan_for(capture)
        plan["recommended"] = recommended
        plan["supported"] = deepcopy(supported)
        with self.lock:
            plan["retention"] = self.retention(plan["totalBytes"] or 0)
        plan["wouldEvict"] = plan["retention"]["wouldEvict"]
        return plan, options, fingerprint

    def _capture_layout_sizes(
        self, model, layout_key, options, *, include_ranges=False
    ):
        key = layout_key, tuple(options.items()), include_ranges
        with self.capture_layout_lock:
            cached = self.capture_layout_cache.get(key)
            if cached is not None and cached[0]() is model:
                self.capture_layout_cache.move_to_end(key)
                return cached[1], cached[2]

            by_quantity = defaultdict(list)
            for field in self.engine.layouts(model, options):
                by_quantity[field.quantity].append(field)
            sizes = {}
            ranges = {}
            for quantity, fields in by_quantity.items():
                tags = {entity["id"] for field in fields for entity in field.entities}
                sizes[quantity] = CaptureLayoutSize(
                    fields=len(fields),
                    entities=len(tags),
                    values=sum(field.width for field in fields),
                )
                if include_ranges:
                    ranges[quantity] = tag_ranges(tags)

            # Keep only compact planning data. The weak reference prevents
            # reusing a summary if Python recycles the model's object id.
            self.capture_layout_cache[key] = ref(model), sizes, ranges
            self.capture_layout_cache.move_to_end(key)
            if len(self.capture_layout_cache) > CAPTURE_LAYOUT_CACHE_SIZE:
                self.capture_layout_cache.popitem(last=False)
            return sizes, ranges

    def _capture_estimate(
        self,
        model,
        layout_key,
        available_layouts,
        capture,
        threads,
        steps,
        step_source,
        free,
        version,
        matching,
    ):
        options = capture_options(capture)
        groups = {group["id"] for group in model.metadata.get("groups", [])}
        if any(set(option.groups) - groups for option in options.values()):
            raise ValueError("Capture refers to an unknown group")
        layouts, _ = self._capture_layout_sizes(model, layout_key, options)
        rows = []
        for key, label in CAPTURE_CATALOG.items():
            available = available_layouts.get(key)
            selected = layouts.get(key)
            option = options.get(key)
            values = selected.values if selected else 0
            row_bytes = (
                4 * values + ROW_INDEX.size * selected.fields
                if selected and option and option.history
                else 0
            )
            envelope_bytes = 16 * values if option and option.envelope else 0
            total = (
                row_bytes * ((steps + option.interval - 1) // option.interval)
                if row_bytes and steps is not None
                else (None if row_bytes else 0)
            )
            rows.append(
                {
                    "id": key,
                    "label": label,
                    "available": bool(available),
                    "availabilityReason": (
                        "No recorder layout for this model"
                        if not available
                        else "No supported entities in the selected scope"
                        if option and not selected
                        else None
                    ),
                    "availableEntities": available.entities if available else 0,
                    "entities": selected.entities if selected else 0,
                    "values": values,
                    "recorderValuesPerStep": values
                    * (3 if key == "fiberStressStrain" else 1),
                    "bytesPerStep": row_bytes,
                    "per100StepsBytes": envelope_bytes
                    + (
                        row_bytes * ((99 + option.interval) // option.interval)
                        if option
                        else 0
                    ),
                    "envelopeBytes": envelope_bytes,
                    "totalBytes": None if total is None else total + envelope_bytes,
                    "option": asdict(option) if option else None,
                }
            )
        legacy_bytes = (
            12 * len(model.geometry.nodeIds) * steps if steps is not None else None
        )
        totals = [row["totalBytes"] for row in rows]
        total = (
            None
            if legacy_bytes is None or None in totals
            else legacy_bytes + sum(totals)
        )
        fiber = next(row for row in rows if row["id"] == "fiberStressStrain")
        if warning := fiber_warning(
            fiber["recorderValuesPerStep"],
            steps,
            fiber["totalBytes"],
            fiber["per100StepsBytes"],
        ):
            fiber["warning"] = warning

        def recorded_times(selection):
            key = json.dumps(selection, sort_keys=True)
            return [
                entry["wallMs"] * steps / entry["steps"]
                if step_source == "user"
                else entry["wallMs"]
                for entry in matching
                if entry["capture"] == key and (step_source != "user" or entry["steps"])
            ]

        timings = recorded_times(capture)
        baseline = recorded_times({"preset": "none"})
        time_estimate = estimate_time(timings, baseline, version, steps, model, rows)
        return (
            {
                "capture": capture,
                "threads": threads,
                "quantities": rows,
                "stepCount": steps,
                "stepSource": step_source,
                "legacyFrameBytes": legacy_bytes,
                "totalBytes": total,
                "per100StepsBytes": 1200 * len(model.geometry.nodeIds)
                + sum(row["per100StepsBytes"] for row in rows),
                "freeBytes": free,
                "reserveBytes": self.reserve_bytes,
                "fits": False
                if free < self.reserve_bytes
                else None
                if total is None
                else total <= max(0, free - self.reserve_bytes),
                "time": time_estimate,
            },
            options,
        )

    def last_capture(self, path):
        return {"capture": self.load_state(self.script_path(path)).get("capture")}

    def start(
        self,
        path,
        threads=None,
        capture=None,
        steps=None,
        confirm_evict=None,
        units=None,
        parameters=None,
    ):
        options = {"threads": threads, "capture": capture, "steps": steps}
        started = monotonic()
        event = self.telemetry.attempt("run", path, options)
        try:
            labels = unit_labels(units)
            original = self.script_path(path)
            script = study_script(original, parameters)
            try:
                return self._start(
                    path,
                    threads,
                    capture,
                    steps,
                    confirm_evict,
                    event,
                    labels,
                    parameters,
                    script,
                )
            except BaseException:
                if script != original:
                    script.unlink(missing_ok=True)
                raise
        except RunEvictionRequired:
            raise
        except Exception as exc:
            if self.database is not None:
                self.telemetry.record(event, started, outcome(exc))
            raise

    def _start(
        self,
        path,
        threads,
        capture,
        steps,
        confirm_evict,
        event,
        units,
        parameters,
        execution,
    ):
        plan = None
        script = self.script_path(path)
        self.telemetry.script_details(event, script)
        state = self.load_state(script)
        selection = capture if capture is not None else state.get("capture")
        try:
            plan, options, fingerprint = self.capture_plan(
                str(execution), threads, selection, steps, study=execution != script
            )
        except InspectError:
            if selection is not None or steps is not None:
                raise
            # Ordinary starts still report engine failures through run events.
            selection = {"preset": "quick"}
            options = capture_options(selection)
            fingerprint = sha256(repr(self.inspect_key(script)).encode()).hexdigest()
        else:
            selection = plan["capture"]
            if plan["fits"] is False:
                raise ValueError("Capture plan exceeds free disk space")
        run_id = uuid4().hex
        workdir = Path(self.temp.name) / run_id

        def emit_study(item):
            if isinstance(item, Model) and item.details is not None:
                # Study substitutions preserve the original line numbers.
                for key in ("materials", "sections", "transforms"):
                    for row in item.details.properties.get(key, ()):
                        source = row.get("source")
                        if source and source["path"] == str(execution):
                            source["path"] = str(script)
            run.emit(item)

        def execute():
            code = None
            try:
                revision = self._source(str(execution), fingerprint=True)
                revision["path"] = str(script)
                with self.lock:
                    dependencies = self.catalog.reachable(str(script))
                origin = snapshot(run, execution, dependencies, selection, parameters)
                if revision.pop("sha256") != origin["scriptHash"]:
                    raise ValueError("Script changed while preparing run")
                with run.condition:
                    run.source_revision = revision
                    run.provenance = origin
                    run.script_mtime = revision["mtime"]
                    if self.database is not None:
                        run.telemetry["scriptHash"] = origin["scriptHash"]
                code = self.engine.run(
                    execution,
                    workdir,
                    emit_study if execution != script else run.emit,
                    run.cancel,
                    threads,
                    options,
                )
            except Exception as exc:  # noqa: BLE001
                run.emit(Log("stderr", str(exc)))
            finally:
                if execution != script:
                    with suppress(OSError):
                        execution.unlink(missing_ok=True)
            with self.lock:
                run.finalize_fields()
                run.disk_bytes = result_size(run.workdir)
                available = self.remaining_budget(run)
                if available is not None and run.disk_bytes > available:
                    saved = sum(
                        entry.disk_bytes for entry in self.runs.values() if entry.saved
                    )
                    reason = f"Run needs {run.disk_bytes} bytes but only {max(available, 0)} bytes remain in retention. Saved runs occupy {saved} bytes."
                    run.refuse_results(reason)
                    code = 1
                run.finish(code)
                if run.pinned:
                    try:
                        run.archive(
                            self.saved_runs / run_id,
                            self.remaining_budget(run),
                            self.outputs(run),
                        )
                    except (OSError, ValueError) as exc:
                        run.pinned = False
                        run.emit(Log("stderr", str(exc)))
                self.telemetry.run(run)
                self.telemetry.artifacts(run)
                if (
                    run.status == "completed"
                    and not run.analyze_failed
                    and not any(
                        field.error or field.history_stopped
                        for field in run.fields.values()
                    )
                ):
                    updated = self.load_state(script)
                    history = updated.get("history", [])
                    history.append(
                        {
                            "fingerprint": fingerprint,
                            "steps": run.frame_count,
                            "engine": (
                                self.engine.for_script(script).version()
                                if hasattr(self.engine, "for_script")
                                else self.engine.version()
                            ),
                            "threads": threads,
                            "capture": json.dumps(selection, sort_keys=True),
                            "wallMs": run.wall_ms,
                        }
                    )
                    updated["history"] = history[-20:]
                    with suppress(OSError):
                        self.write_state(script, updated)
                self.workers.remove(worker)

        worker = Thread(target=execute, daemon=True)
        with self.lock:
            if self.closed:
                raise ValueError("The workspace is closing")
            expected_bytes = (plan or {}).get("totalBytes") or 0
            retention = self.retention(expected_bytes)
            candidate = retention["wouldEvict"]
            if retention["refusal"]:
                raise ValueError(retention["refusal"])
            if candidate and candidate["runId"] != confirm_evict:
                raise RunEvictionRequired(retention, expected_bytes)
            workdir.mkdir()
            run = Run(
                run_id, script, workdir, threads, reserve_bytes=self.reserve_bytes
            )
            run.units = units
            run.capture_plan = plan
            adapter = (
                self.engine.for_script(script)
                if hasattr(self.engine, "for_script")
                else self.engine
            )
            run.engine_info = {"name": adapter.name, "version": adapter.version()}
            if self.database is not None:
                event["options"] = {
                    "threads": threads,
                    "capture": selection,
                    "steps": steps,
                }
                run.telemetry = {
                    key: event[key]
                    for key in ("environment", "scriptHash", "options", "modelKey")
                }
            run.sidecar = {"settings": state}
            with suppress(OSError, ValueError):
                run.sidecar["model"] = json.loads(
                    script.with_suffix(".strut.json").read_text()
                )
            run.expected_bytes = expected_bytes
            if capture is not None:
                updated = self.load_state(script)
                updated["capture"] = selection
                self.write_state(script, updated)
            if candidate:
                self.remove_run(candidate["runId"], "evicted")
                self.last_evicted = {
                    "run": candidate,
                    "at": round(time() * 1000),
                    "byRunId": run_id,
                }
            self.runs[run_id] = run
            self.workers.add(worker)
            self.telemetry.run(run)
            self.telemetry.artifacts(run)
            worker.start()
        return run_id

    def retained_bytes(self, exclude=None):
        return sum(
            max(run.disk_bytes, getattr(run, "expected_bytes", 0))
            if run.status == "running"
            else run.disk_bytes
            for run in self.runs.values()
            if run is not exclude
        )

    def remaining_budget(self, run):
        if self.retention_budget is None:
            return None
        return self.retention_budget - self.retained_bytes(exclude=run)

    def retention(self, expected=0):
        used = self.retained_bytes()
        saved = sum(run.disk_bytes for run in self.runs.values() if run.saved)
        overflow = (
            self.retention_budget is not None
            and used + expected > self.retention_budget
        )
        victim = next(
            (
                run
                for run in self.runs.values()
                if run.status != "running" and not run.pinned
            ),
            None,
        )
        refusal = None
        if overflow and (
            victim is None
            or used - victim.disk_bytes + expected > self.retention_budget
        ):
            refusal = f"Run needs {expected} bytes. Saved runs occupy {saved} bytes and total retained or reserved space is {used} bytes against the {self.retention_budget}-byte budget."
        return {
            "budgetBytes": self.retention_budget,
            "usedBytes": used,
            "savedBytes": saved,
            "refusal": refusal,
            "lastEvicted": self.last_evicted,
            "wouldEvict": victim.info() if victim and overflow else None,
        }

    def list_runs(self):
        with self.lock:
            return self._run_rows()

    def _run_rows(self):
        rows = []
        for run in reversed(self.runs.values()):
            with run.condition:
                rows.extend(domain.info() for domain in (run, *reversed(run.domains)))
        return rows

    def run_history(self, expected=0):
        with self.lock:
            return {"runs": self._run_rows(), "retention": self.retention(expected)}

    def require_database(self):
        if self.database is None:
            raise FileNotFoundError("Database unavailable")
        return self.database

    def browser_settings(self):
        return self.require_database().settings(prefix="strut.gui.")

    def save_browser_settings(self, body):
        db = self.require_database()
        values = body.get("values", {})
        if not isinstance(values, dict):
            raise TypeError("Expected a settings object")
        for key, value in values.items():
            if not key.startswith("strut.gui.") or not isinstance(value, str):
                raise ValueError("Invalid browser setting")
            json.loads(value)
        failures = body.get("failures", [])
        if not isinstance(failures, list) or len(failures) > 20:
            raise ValueError("Invalid failed-open history")
        for entry in failures:
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(k), str) for k in ("path", "message")
            ):
                raise ValueError("Invalid failed-open entry")
            for field in ("firstAt", "lastAt", "resolvedAt"):
                date = entry.get(field)
                if date is not None and (
                    type(date) is not int or not 0 <= date < 253402300800000
                ):
                    raise ValueError("Invalid failed-open timestamp")
        if failures:
            db.import_failures(failures)
        if values:
            db.save_settings(values)
        return {}

    def diagnostics(self, *, kind, status, q, limit, offset):
        db = self.require_database()
        if (kind and kind not in db.kinds) or (status and status not in db.statuses):
            raise ValueError("Invalid diagnostic filter")
        return db.history(kind=kind, status=status, q=q, limit=limit, offset=offset)

    @contextmanager
    def export_project(self, run_id):
        # Write the snapshot under the run lock, then release it before the
        # potentially slow transfer to the client.
        run = self.run(run_id)
        with TemporaryFile() as stream:
            with run.condition:
                if run.status == "running":
                    raise ValueError("Finish or cancel the run before exporting")
                if run.domain_parent is not None:
                    raise ValueError("Export the parent run to include all domains")
                manifest = run.archive_manifest(self.outputs(run))
                project_archive(run, json.dumps(manifest, default=archive_json), stream)
            stream.seek(0)
            yield stream

    def pin_run(self, run_id, pinned):
        if not isinstance(pinned, bool):
            raise TypeError("pinned must be a boolean")
        with self.lock:
            run = self.manageable_run(run_id)
            if pinned and not run.saved and run.status != "running":
                run.archive(
                    self.saved_runs / run_id,
                    self.remaining_budget(run),
                    self.outputs(run),
                )
            elif not pinned and run.saved:
                with run.condition:
                    old = run.workdir
                    target = Path(self.temp.name) / run_id
                    manifest_path = old / "__gui_run.json"
                    content = manifest_path.read_bytes()
                    try:
                        manifest_path.unlink()
                        transfer_run(old, target)
                    except OSError as exc:
                        if not manifest_path.exists():
                            manifest_path.write_bytes(content)
                        raise ValueError(
                            f"Could not unsave run: {exc.strerror or exc}"
                        ) from exc
                    run.move_files(target)
                    run.saved = False
                    run.disk_bytes = result_size(target)
            run.pinned = pinned
            self.telemetry.artifacts(run)
            return run.info()

    def remove_run(self, run_id, state="deleted"):
        run = self.manageable_run(run_id)
        if run.status == "running":
            raise ValueError("Cancel the run before deleting it")
        with run.condition:
            try:
                shutil.rmtree(run.workdir)
            except OSError as exc:
                raise ValueError(
                    f"Could not delete run: {exc.strerror or exc}"
                ) from exc
        del self.runs[run_id]
        self.telemetry.artifacts(run, state)

    def delete_run(self, run_id):
        with self.lock:
            self.remove_run(run_id)
        return {}

    def manageable_run(self, run_id):
        run = self._run(run_id)
        if run.domain_parent is not None:
            raise ValueError("Retained domains are read-only. Manage the parent run.")
        return run

    def run(self, run_id):
        with self.lock:
            return self._run(run_id)

    def _run(self, run_id):
        if run_id in self.runs:
            return self.runs[run_id]
        _, _, parent_id = run_id.partition("-")
        if parent := self.runs.get(parent_id):
            with parent.condition:
                for domain in parent.domains:
                    if domain.run_id == run_id:
                        domain.inherit_run_metadata()
                        return domain
        raise FileNotFoundError("Run not found")

    def outputs(self, run):
        with run.condition:
            return self.output_reader.list(run.workdir)

    def output(self, run, name, cols, max_rows):
        with run.condition:
            result = self.output_reader.read(run.workdir, name, cols, max_rows)
            declarations = (
                run.details.metadata.get(
                    "fileRecorders", run.details.metadata.get("sectionRecorders", [])
                )
                if run.details
                else []
            )
            matching = [item for item in declarations if item["name"] == name]
            if len(matching) == 1:
                entry = matching[0]
                start, stop = entry.get("startFrame"), entry.get("endFrame")
                stop = run.frame_count if stop is None else stop
                if (
                    not entry["time"]
                    and entry.get("sequential")
                    and not (run.workdir / "__gui_manual_record.flag").exists()
                    and start is not None
                    and run.frame_base <= start < stop <= run.frame_count
                    and result["totalRows"] == stop - start
                    and len(result["rows"])
                    == (result["totalRows"] + result["stride"] - 1) // result["stride"]
                ):
                    result["frameStart"] = start
                    result["frameStop"] = stop
            return result


@contextmanager
def open_directory(path):
    # Keep the write under the validated directory even if a pathname is
    # replaced. Opening each component without following symlinks rejects
    # redirection between resolving the catalog path and opening its parent.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def model_identity(script, model):
    identity = sha256(os.fsencode(script))
    identity.update(b"\0")
    identity.update(model.snapshot.encode())
    return identity.hexdigest()[:32]


def tag_ranges(tags):
    ranges = []
    for tag in sorted(tags):
        if ranges and ranges[-1][1] + 1 == tag:
            ranges[-1][1] = tag
        else:
            ranges.append([tag, tag])
    return ranges


def model_item(items, tag, name):
    try:
        return items[tag]
    except KeyError:
        raise FileNotFoundError(f"{name} not found") from None


def model_checks(model):
    geometry = model.geometry
    points = {tag: tuple(node["coords"]) for tag, node in model.nodes.items()}
    neighbors = {}
    errors = []
    connected = {fix.node for fix in geometry.fixed}

    def root(tag):
        while tag in neighbors:
            parent = neighbors[tag]
            if parent in neighbors:
                neighbors[tag] = neighbors[parent]
            tag = parent
        return tag

    for constraint in geometry.constraints:
        retained = constraint["retained"]
        connected.add(retained)
        for node in constraint["constrained"]:
            connected.add(node)
            if (
                node in points
                and retained in points
                and points[node] == points[retained]
            ):
                a, b = root(retained), root(node)
                if a != b:
                    neighbors[b] = a

    repeated, missing = [], []
    for element in geometry.elements:
        tags = element.nodes
        connected.update(tags)
        if len(set(tags)) != len(tags):
            repeated.append(element.id)
        if any(tag not in points for tag in tags):
            missing.append(element.id)

    def report(level, code, message, **tags):
        errors.append({"level": level, "code": code, "message": message, **tags})

    free = [tag for tag in geometry.nodeIds if tag not in connected]
    if free:
        report(
            "warn",
            "free-node",
            f"{len(free)} nodes have no elements or constraints",
            nodes=free[:CHECK_TAG_LIMIT],
        )
    if not geometry.fixed:
        report("warn", "no-support", "The model has no supports")
    if repeated:
        report(
            "error",
            "repeated-node",
            f"{len(repeated)} elements repeat a node tag",
            elements=repeated[:CHECK_TAG_LIMIT],
        )
    if missing:
        report(
            "error",
            "missing-node",
            f"{len(missing)} elements reference missing nodes",
            elements=missing[:CHECK_TAG_LIMIT],
        )

    locations = defaultdict(list)
    for tag, point in points.items():
        locations[point].append(tag)
    groups = count = 0
    coincident = []
    for tags in locations.values():
        if len(tags) > 1 and len({root(tag) for tag in tags}) > 1:
            groups += 1
            count += len(tags)
            coincident.extend(tags[: max(0, CHECK_TAG_LIMIT - len(coincident))])
    if groups:
        report(
            "warn",
            "coincident-node",
            f"{count} nodes at {groups} locations are not all tied together",
            nodes=coincident,
        )
    if model.transient and not any(model.summary["totalMass"]):
        report("warn", "zero-mass", "Transient analysis has zero total nodal mass")
    report(
        "info",
        "totals",
        f"{len(points)} nodes, {len(geometry.elements)} elements, {len(geometry.fixed)} supports, "
        f"{len(geometry.constraints)} constraint groups, {len(geometry.masses['nodes'])} nodes with translational mass",
    )
    return errors


ROW_INDEX = Struct("<Id")
NODE_QUANTITIES = {
    "nodeDisplacement",
    "nodeRotation",
    "nodeVelocity",
    "nodeAcceleration",
    "supportReaction",
}
ALWAYS = {"nodeDisplacement", "supportReaction"}
STANDARD_HISTORY = ALWAYS | {
    "nodeRotation",
    "elementForce",
    "memberForce",
    "memberAxes",
}


def nonnegative(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def float_array(data):
    values = array("f")
    values.frombytes(data)
    if byteorder != "little":
        values.byteswap()
    return values


def interpolate_ends(row, width, ratio):
    # Section resultants act on the positive face of the member cut.
    return [
        -(1 - ratio) * a + ratio * b
        for a, b in zip(row[:width], row[width:], strict=True)
    ]


def pair(y_field, x_field, tag, y_label, x_label, y_component, x_component):
    return {
        "tag": tag,
        "xField": x_field,
        "yField": y_field,
        "xComponent": x_component,
        "yComponent": y_component,
        "xLabel": x_label,
        "yLabel": y_label,
    }


def validate_capture_steps(steps):
    if steps is not None and (type(steps) is not int or not 1 <= steps < 2**53):
        raise ValueError("steps must be a positive safe integer")


def capture_default_limit(plan, element_count, retention_budget):
    preset = plan["capture"]["preset"].capitalize()
    total = plan["totalBytes"]
    time = plan["time"]
    extra = time["extraRangeMs"]
    duration = extra if extra is not None else time["knownRecorderRangeMs"]
    if plan["fits"] is False:
        return f"{preset} recording would exceed available disk space."
    if retention_budget is not None and total is not None and total > retention_budget:
        return f"{preset} recording would exceed the run retention budget."
    if total is not None and total > RECORDING_WARN_BYTES:
        return f"{preset} recording would use about {total / 2**20:,.0f} MiB."
    if duration is not None and duration[1] > RECORDING_WARN_DURATION_MS:
        seconds = duration[1] / 1000
        elapsed = f"{seconds / 3600:,.1f} h" if seconds >= 3600 else f"{seconds:,.0f} s"
        return f"{preset} recording could add about {elapsed}."
    if (
        total is None or extra is None
    ) and element_count > RECORDING_WARN_UNKNOWN_ELEMENTS:
        return f"Recording costs are uncertain for this model's {element_count:,} elements."
    return None


def capture_options(capture):
    if not isinstance(capture, dict):
        raise TypeError("capture must be an object")
    preset = capture.get("preset", "standard")
    match preset:
        case "none":
            options = {}
        case "quick":
            options = {key: CaptureOption() for key in ALWAYS}
        case "standard" | "full":
            options = {
                key: CaptureOption(
                    history=preset == "full" or key in STANDARD_HISTORY,
                    envelope=key != "memberAxes",
                )
                for key in CAPTURE_CATALOG
            }
        case _:
            raise ValueError("Unknown capture preset")
    overrides = capture.get("quantities", {})
    if not isinstance(overrides, dict):
        raise TypeError("quantities must be keyed by capture id")
    for key, value in overrides.items():
        if key not in CAPTURE_CATALOG:
            raise ValueError(f"Unknown capture quantity {key}")
        if value is False:
            options.pop(key, None)
            continue
        if not isinstance(value, dict):
            raise TypeError(f"{key} must be false or a capture option")
        default = options.get(key, CaptureOption())
        history = value.get("history", default.history)
        envelope = value.get("envelope", default.envelope)
        interval = value.get("interval", default.interval)
        groups = value.get("groups", [])
        elements = value.get("elements", [])
        if (
            type(history) is not bool
            or type(envelope) is not bool
            or type(interval) is not int
            or interval < 1
        ):
            raise ValueError(f"Invalid capture flags or interval for {key}")
        if not isinstance(groups, list) or any(
            not isinstance(group, str) for group in groups
        ):
            raise ValueError("groups must contain group ids")
        if not isinstance(elements, list) or any(
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(tag) is not int for tag in bounds)
            or bounds[0] > bounds[1]
            for bounds in elements
        ):
            raise ValueError("elements must contain inclusive tag ranges")
        if key in NODE_QUANTITIES and (groups or elements):
            raise ValueError("Node quantities use whole-model scope")
        if history or envelope:
            options[key] = CaptureOption(
                history, envelope, interval, tuple(groups), tuple(map(tuple, elements))
            )
        else:
            options.pop(key, None)
    if (
        "integrationPoints" not in overrides
        and (section := options.get("sectionForce"))
        and section.history
    ):
        options["integrationPoints"] = CaptureOption(
            groups=section.groups, elements=section.elements
        )
    elif preset != "full" and "integrationPoints" not in overrides:
        options.pop("integrationPoints", None)
    return options


# Nanoseconds per raw recorder value. Tuples contain median, minimum and
# maximum paired differences across five shuffled runs on the development
# binary. Negative lower bounds are clamped to zero added overhead.
RECORDER_CALIBRATION = {
    "strut development build": {
        "nodeDisplacement": None,  # Shares the v1 recorder, so no added solver work.
        "nodeRotation": (
            126.4,
            0,
            1413.6,
        ),  # Same native Node recorder as displacement.
        "supportReaction": (15157.2, 0, 67506),
        "nodeVelocity": (62.2, 53.7, 65.6),
        "nodeAcceleration": (59.1, 46.1, 63.6),
        "elementForce": (560.1, 428.2, 927.8),
        "memberForce": (614.9, 475, 661.1),
        "memberAxes": (160.2, 0, 564.7),
        "integrationPoints": (2066.4, 0, 9681.6),
        "sectionForce": (156.1, 0, 1621.8),
        "sectionDeformation": (339.1, 0, 4601.1),
        "fiberStressStrain": (117.3, 96.3, 207.9),
        "axialForce": (310, 300.8, 346.8),
        "axialDeformation": (197.6, 192.9, 231),
        "materialStressStrain": (251.5, 240.3, 260.1),
        "springForce": (358.3, 338.6, 375),
        "springDeformation": (270.6, 245.6, 301.2),
        "shellStress": (203.1, 199.4, 239.2),
        "shellStrain": (201.6, 198, 205.7),
        "quadStress": (83.8, 82, 90.9),
        "quadStrain": (88.8, 86, 93.1),
    },
}


def estimate_time(timings, baseline, version, steps, model, rows):
    extra = known = None
    unknown = []
    calibrated = RECORDER_CALIBRATION.get(version)
    basis = (
        calibrated
        if calibrated is not None
        else RECORDER_CALIBRATION["strut development build"]
    )
    estimated_steps = steps if steps is not None else 100
    captured = [
        row for row in rows if row["values"] and row["id"] != "nodeDisplacement"
    ]
    for row in rows:
        calibration = basis.get(row["id"])
        raw = row["recorderValuesPerStep"]
        row["solverOverheadNsPerValue"] = (
            calibration[0] if calibration and raw else None
        )
        overhead = (
            [
                round(raw * estimated_steps * calibration[i] * spread / 1e6, 3)
                for i, spread in zip(
                    (1, 2), (0.25, 4) if calibrated is None else (1, 1), strict=True
                )
            ]
            if calibration and raw
            else None
        )
        row["solverOverheadRangeMs"] = overhead if steps is not None else None
        row["solverOverheadPer100StepsMs"] = overhead if steps is None else None
    estimate_key = (
        "solverOverheadRangeMs" if steps is not None else "solverOverheadPer100StepsMs"
    )
    estimates = [row[estimate_key] for row in captured]
    unknown = [row["id"] for row in captured if row[estimate_key] is None]
    if steps is not None:
        known = [
            round(sum(value[i] for value in estimates if value is not None), 3)
            for i in range(2)
        ]
        if not unknown:
            extra = known
    extra_source = (
        ("calibration" if captured else "none") if extra is not None else "unknown"
    )
    extra_per_100 = (
        [
            round(sum(value[i] for value in estimates if value is not None), 3)
            for i in range(2)
        ]
        if steps is None and not unknown
        else None
    )
    if extra_per_100 is not None:
        extra_source = "calibration" if captured else "none"
    if timings and baseline:
        extra = [
            max(0, min(timings) - max(baseline)),
            max(0, max(timings) - min(baseline)),
        ]
        extra_source = "history"
    if baseline:
        base_range = [round(min(baseline) * 0.8), round(max(baseline) * 1.25)]
        base_source = "history"
    else:
        element_steps = (
            max(1, len(model.elements), len(model.geometry.nodeIds) / 2)
            * estimated_steps
        )
        base_range = [
            max(1, round(element_steps * factor))
            for factor in ((0.002, 0.1) if calibrated is None else (0.006, 0.035))
        ]
        base_range[1] = max(base_range[1], 3 * base_range[0])
        base_source = "cost-model"
    estimated_range = (
        [round(min(timings) * 0.8), round(max(timings) * 1.25)]
        if timings
        else [round(base_range[i] + (known[i] if known else 0)) for i in range(2)]
    )
    per_100 = (
        [
            round(
                base_range[i]
                + sum(
                    (row["solverOverheadPer100StepsMs"] or [0, 0])[i]
                    for row in captured
                )
            )
            for i in range(2)
        ]
        if steps is None
        else None
    )
    return {
        "source": "history" if timings else base_source,
        "rangeMs": estimated_range if steps is not None else None,
        "label": f"uncalibrated for {version}"
        if calibrated is None and not timings
        else None,
        "includesCapture": bool(timings) or extra is not None or not captured,
        "baselineRangeMs": base_range if steps is not None else None,
        "per100StepsRangeMs": per_100,
        "extraRangeMs": extra,
        "extraPer100StepsRangeMs": extra_per_100,
        "extraSource": extra_source,
        "knownRecorderRangeMs": known,
        "unknownRecorderQuantities": unknown,
    }


class ResultField:
    def __init__(self, directory, frame_base, domain, layout, initialize=True):
        self.layout = layout
        self.entities = {entity["id"]: entity for entity in layout.entities}
        self.path = directory / f"__gui_field_{domain}_{layout.id}.f32"
        self.index_path = self.path.with_suffix(".index")
        self.envelope_path = self.path.with_suffix(".envelope")
        if initialize:
            self.path.touch()
            self.index_path.touch()
        self.frame_base = frame_base
        self.count = self.samples = 0
        self.parse_ms = 0
        self.write_ms = 0
        self.history_stopped = None
        self.error = None
        self.envelope = None

    @property
    def history_active(self):
        return self.layout.option.history and not (self.history_stopped or self.error)

    def stop(self, reason):
        self.error = reason

    def append(self, row):
        if self.error:
            return 0
        started = monotonic()
        self.samples += 1
        self.parse_ms += row.ingestMs
        if self.layout.option.envelope:
            values = float_array(row.values)
            step = row.step + self.frame_base
            if self.envelope is None:
                self.envelope = (
                    values,
                    values[:],
                    array("I", [step]) * len(values),
                    array("I", [step]) * len(values),
                )
            else:
                low, high, low_at, high_at = self.envelope
                for i, value in enumerate(values):
                    if value < low[i]:
                        low[i], low_at[i] = value, step
                    if value > high[i]:
                        high[i], high_at[i] = value, step
        written = 0
        if self.history_active and row.step % self.layout.option.interval == 0:
            try:
                with self.path.open("ab") as data, self.index_path.open("ab") as index:
                    data.write(row.values)
                    index.write(ROW_INDEX.pack(row.step, row.time))
            except OSError as exc:
                if exc.errno != 28:
                    raise
                self.history_stopped = "Results volume is full"
            else:
                self.count += 1
                written = len(row.values) + ROW_INDEX.size
        self.write_ms += (monotonic() - started) * 1000
        return written

    def manifest(self):
        return {
            "id": self.layout.id,
            "quantity": self.layout.quantity,
            "width": self.layout.width,
            "entityCount": len(self.entities),
            "option": asdict(self.layout.option),
            "count": self.count,
            "lastFrame": self.frame_base + self.step_at(self.count - 1)
            if self.count
            else None,
            "samples": self.samples,
            "historyStopped": self.history_stopped,
            "error": self.error,
            "historyBytes": self.count * (4 * self.layout.width + ROW_INDEX.size),
            "envelopeBytes": self.envelope_path.stat().st_size
            if self.envelope_path.exists()
            else 0,
            "parseMs": self.parse_ms,
            "storeMs": self.write_ms,
        }

    def persist_envelope(self):
        if self.envelope is not None:
            with suppress(OSError):
                self.envelope_path.write_bytes(self.envelope_body())
                self.envelope = None

    def envelope_body(self):
        if self.envelope is None:
            if self.envelope_path.is_file():
                return self.envelope_path.read_bytes()
            raise FileNotFoundError("Field envelope unavailable")
        result = bytearray()
        for values in self.envelope:
            if byteorder != "little":
                values = values[:]
                values.byteswap()
            result.extend(values.tobytes())
        return bytes(result)

    def read(self, start, count, tag, *, index=False):
        start = min(start, self.count)
        count = min(count, self.count - start)
        if index:
            count = min(count, FRAME_RESPONSE_BYTES // ROW_INDEX.size)
            with self.index_path.open("rb") as stream:
                stream.seek(start * ROW_INDEX.size)
                return stream.read(count * ROW_INDEX.size), count, ROW_INDEX.size, start
        width = self.layout.width
        if tag is None:
            count = min(count, max(1, FRAME_RESPONSE_BYTES // (4 * width)))
            with self.path.open("rb") as stream:
                stream.seek(start * width * 4)
                return stream.read(count * width * 4), count, width, start
        entity = model_item(self.entities, tag, "Capture entity")
        width = entity["width"]
        count = min(count, max(1, FRAME_RESPONSE_BYTES // (4 * width)))
        with self.path.open("rb") as stream:
            return (
                b"".join(
                    self.entity_bytes(stream, entity, row)
                    for row in range(start, start + count)
                ),
                count,
                width,
                start,
            )

    def values_at(self, stream, row):
        stream.seek(row * self.layout.width * 4)
        return float_array(stream.read(self.layout.width * 4))

    def entity_bytes(self, stream, entity, row):
        stream.seek((row * self.layout.width + entity["offset"]) * 4)
        return stream.read(entity["width"] * 4)

    @staticmethod
    def index_at(stream, row):
        stream.seek(row * ROW_INDEX.size)
        return ROW_INDEX.unpack(stream.read(ROW_INDEX.size))

    def step_at(self, row):
        with self.index_path.open("rb") as index:
            return self.index_at(index, row)[0]

    def row_for_step(self, step):
        interval = self.layout.option.interval
        if step < 0 or step % interval or step // interval >= self.count:
            raise FileNotFoundError("Field has no sample at this frame")
        return step // interval

    def entity_at_step(self, tag, step):
        row = self.row_for_step(step)
        data, _, _, _ = self.read(row, 1, tag)
        return list(unpack(f"<{len(data) // 4}f", data))

    def samples_for(self, tag, start, stop):
        entity = model_item(self.entities, tag, "Capture entity")
        with self.path.open("rb") as data, self.index_path.open("rb") as index:
            for row in range(start, min(stop, self.count)):
                step, time = self.index_at(index, row)
                yield step, time, float_array(self.entity_bytes(data, entity, row))


def parity_cases(repo: Path) -> dict[str, str]:
    """Index direct Tcl parity inputs without importing or running the test harness."""
    cases = {}
    for path in sorted((repo / "tests/validation").glob("*/direct_tcl_case.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("entry_tcl"), str):
            continue
        if (
            not data.get("enabled", True)
            or str(data.get("status", "")).strip().lower() in {"todo", "benchmark"}
            or data.get("tcl_prelude")
            or data.get("expected_reference_error")
            or data.get("expected_parity_error")
        ):
            continue
        entry = (repo / data["entry_tcl"]).resolve()
        if entry.is_relative_to(repo / "tests/fixtures"):
            cases.setdefault(str(entry), path.parent.name)
    return cases


class Catalog:
    """Store static hints and observed edges with source-file fingerprints."""

    def __init__(self, roots, state, adapters):
        self.roots = roots
        self.adapters = adapters
        self.cache = state / "catalog-v2.json"
        self.parity = (
            parity_cases(CHECKOUT)
            if CHECKOUT is not None
            and any(root.is_relative_to(CHECKOUT / "tests/fixtures") for root in roots)
            else {}
        )
        self.rows = {}
        self.records = {}
        try:
            self.records = json.loads(self.cache.read_text())
        except (OSError, ValueError):
            pass
        self.edges = {}

    def refresh(self):
        rows = {}
        dirty = False
        for root in self.roots:
            for path in sorted(root.rglob("*")):
                adapter = self.adapters.get(path.suffix.lower())
                if (
                    adapter is None
                    or path.name.startswith(".strut-study-")
                    or any(
                        part in {".venv", "__pycache__", ".git"}
                        for part in path.relative_to(root).parts
                    )
                ):
                    continue
                resolved = path.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    continue
                name = str(resolved)
                if name in rows:
                    continue
                language, scanner, _ = adapter
                rows[name] = Script(
                    name,
                    path.name,
                    str(Path(root.name) / path.parent.relative_to(root)),
                    language,
                    parityCase=self.parity.get(name),
                )
                stat = resolved.stat()
                signature = [stat.st_mtime_ns, stat.st_size]
                record = self.records.get(name, {})
                unchanged = record.get("signature") == signature
                if unchanged and "geometry" in record:
                    continue
                try:
                    creates, geometry, references = scanner(resolved)
                except OSError:
                    creates, geometry, references = False, False, []
                self.records[name] = {
                    # Preserve observed edges when upgrading existing static hints.
                    **(record if unchanged else {}),
                    "geometry": geometry,
                    "signature": signature,
                    "model": creates,
                    "references": references,
                }
                dirty = True
        self.rows = rows
        if dirty:
            self.store()
        return self.classify()

    def is_stale(self, path):
        stat = path.stat()
        return self.records.get(str(path), {}).get("signature") != [
            stat.st_mtime_ns,
            stat.st_size,
        ]

    def store(self):
        try:
            with TemporaryDirectory(dir=self.cache.parent) as directory:
                path = Path(directory) / self.cache.name
                path.write_text(json.dumps(self.records))
                path.replace(self.cache)
        except OSError:
            pass

    def classify(self):
        incoming = defaultdict(list)
        edges = {}
        for path in self.rows:
            record = self.records[path]
            _, _, resolve = self.adapters[Path(path).suffix.lower()]
            targets = {}
            references = record.get("observed")
            if references is None:
                references = [
                    (target, line)
                    for kind, value, line in record["references"]
                    for target in resolve(Path(path), kind, value, self.rows)
                ]
            for target, line in references:
                if target in self.rows and target != path and target not in targets:
                    targets[target] = line
                    incoming[target].append(path)
            edges[path] = targets
        self.edges = edges
        roles = {}
        roots = defaultdict(list)
        for path in self.rows:
            if incoming[path]:
                roles[path] = "included"
                continue
            reaches = self.reachable(path)
            # Model setup and geometry often live in separate sourced files.
            hints = [self.records[target] for target in (path, *reaches)]
            if any(h["model"] for h in hints) and any(h["geometry"] for h in hints):
                roles[path] = "entry"
                for target in (path, *reaches):
                    roots[target].append(path)
            else:
                roles[path] = "fragment"
        return [
            replace(
                row,
                role=roles[path],
                includes=list(edges[path]),
                includedBy=incoming[path],
                roots=roots[path],
            )
            for path, row in self.rows.items()
        ]

    def reachable(self, path):
        return [row["path"] for row in self.tree(path)["files"][1:]]

    def tree(self, path):
        seen = set()
        pending = [(path, None, None)]
        files = []
        while pending:
            target, parent, line = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            files.append({"path": target, "parent": parent, "line": line})
            pending.extend(
                (child, target, line)
                for child, line in reversed(list(self.edges.get(target, {}).items()))
            )
        return {"path": path, "files": files}

    def observe(self, script, observations, complete, inspect):
        script = str(script)
        by_parent = {script: {}}
        for observation in observations:
            if not observation:
                continue
            parent, target, line = observation
            parent, target = str(Path(parent).resolve()), str(Path(target).resolve())
            if parent in self.rows and target in self.rows and parent != target:
                by_parent.setdefault(parent, {}).setdefault(target, line)
        changed = False
        for parent, targets in by_parent.items():
            record = self.records.get(parent)
            if record is None:
                continue
            try:
                stat = Path(parent).stat()
            except OSError:
                continue
            if record["signature"] != [stat.st_mtime_ns, stat.st_size]:
                continue
            previous = record.get("observed")
            if not complete or (inspect and record.get("full")):
                current = dict(previous if previous is not None else self.edges[parent])
                current.update(targets)
                targets = current
            observed = [list(item) for item in targets.items()]
            full = record.get("full", False) or (complete and not inspect)
            if observed != previous or full != record.get("full", False):
                record.update(observed=observed, full=full)
                changed = True
        if changed:
            self.store()
        return self.classify()
