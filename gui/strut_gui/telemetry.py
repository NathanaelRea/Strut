"""Persist local workspace history independently of result files."""

import json
import logging
import os
import platform
import re
import shutil
import subprocess
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from time import monotonic, time

from . import CHECKOUT
from .domain import InspectError
from .tuning import GIT_REVISION_TIMEOUT_S

LOG_LIMIT = 160
TEXT_LIMIT = 4096
TCL_PATH_SERIES = re.compile(
    r"(?m)(?:^[ \t]*|;[ \t]*|\[)(?:::)?timeSeries\s+Path\s+"
    r"(?P<args>(?:\\\n|[^\n;])*)",
    re.IGNORECASE,
)
TCL_PATH_OPTIONS = re.compile(
    r'(?:^|\s)-(?:filePath|fileTime)\s+(\{[^{}\n]+\}|"[^"\n]+"|[^\s;{}\[\]"]+)'
)
MISSING_DEPENDENCY = re.compile(
    r"(?:Path timeSeries file (?P<input>.+?) could not be resolved"
    r"|(?P<kind>source|open) missing file (?P<path>.+?): unsupported session form)"
)
logger = logging.getLogger(__name__)


def script_hash(path):
    if path is not None:
        try:
            with path.open("rb") as stream:
                return file_digest(stream, "sha256").hexdigest()
        except (OSError, ValueError):
            pass
    return ""


def model_summary(model_id, model):
    if model is None:
        return {}
    return {
        "modelId": model_id,
        "nodes": len(model.geometry.nodeIds),
        "elements": len(model.geometry.elements),
        "dimensions": model.geometry.ndm,
        "dofs": model.summary.get("ndf"),
        "elementTypes": dict(
            Counter(element.type for element in model.geometry.elements)
        ),
        "transient": model.transient,
        "levels": len(model.metadata.get("levels") or ()),
        "modes": len(model.modes or ()),
    }


def diagnostic(exc):
    message = str(exc)[:TEXT_LIMIT]
    result = {
        "kind": "unsupported" if "unsupported" in message.lower() else "error",
        "severity": "error",
        "message": message,
    }
    if isinstance(exc, InspectError):
        result.update(
            file=exc.diagnostic.file,
            line=exc.diagnostic.line,
            trace=(exc.diagnostic.trace or "")[:TEXT_LIMIT],
        )
    add_missing_dependency(result)
    return result


def add_missing_dependency(event):
    if match := MISSING_DEPENDENCY.search(event["message"]):
        event["dependency"] = match["input"] or match["path"]
        event["dependencyKind"] = "source" if match["kind"] == "source" else "input"


def outcome(exc, *, cancelled=False):
    error = diagnostic(exc)
    diagnostics = [error]
    if isinstance(exc, InspectError) and exc.log:
        diagnostics.append(
            {
                "kind": "log",
                "severity": "info",
                "message": exc.log[-TEXT_LIMIT:],
            }
        )
    return {
        "status": "cancelled" if cancelled else "failed",
        "message": error["message"],
        "file": error.get("file"),
        "line": error.get("line"),
        "diagnostics": diagnostics,
    }


def command_kind(command):
    # OpenSees accepts one argument for static analysis and additional time
    # step arguments for transient analysis.
    tokens = command.strip().split()
    if len(tokens) >= 2 and tokens[0].lstrip(":") == "analyze":
        return "transient" if len(tokens) > 2 else "static"
    if match := re.fullmatch(r"analyze\((.*)\)", command.strip()):
        return "transient" if "," in match[1] else "static"
    return "unknown"


def run_records(events, *, frame_count, duration_ms, status):
    stages = {}
    frame = 0
    errors = deque(maxlen=LOG_LIMIT)
    warnings = deque(maxlen=LOG_LIMIT)
    ordinary = deque(maxlen=LOG_LIMIT)
    last_error = None
    exit_code = None
    for entry in events:
        kind = entry["kind"]
        ms = entry.get("ms", 0)
        if kind == "status":
            exit_code = entry.get("exitCode")
        elif kind == "analyze-start":
            call = entry["call"]
            stages[call] = {
                "call": call,
                "command": entry["command"],
                "kind": command_kind(entry["command"]),
                "startedMs": ms,
                "requestedSteps": entry.get("steps"),
                "firstFrame": frame,
            }
        elif kind == "progress":
            frame = max(frame, entry.get("frames", 0))
        elif kind == "analyze":
            call = entry["call"]
            rc = entry.get("rc")
            stage = stages.setdefault(
                call,
                {
                    "call": call,
                    "command": entry["command"],
                    "kind": command_kind(entry["command"]),
                    "startedMs": ms,
                    "firstFrame": frame,
                },
            )
            frame = entry.get("frames", frame)
            stage.update(
                frames=max(0, frame - stage["firstFrame"]),
                endFrame=frame,
                durationMs=ms - stage["startedMs"],
                returnCode=rc,
                status="failed" if rc else "success",
            )
            if rc:
                last_error = {
                    "kind": "convergence",
                    "severity": "error",
                    "message": f"{entry['command']} returned {rc}",
                    "ms": ms,
                }
                errors.append(last_error)
        elif kind == "error":
            last_error = {
                "kind": "unsupported"
                if "unsupported" in entry["message"].lower()
                else "error",
                "severity": "error",
                "message": entry["message"][:TEXT_LIMIT],
                "ms": ms,
                "file": entry.get("file"),
                "line": entry.get("line"),
                "trace": (entry.get("trace") or "")[:TEXT_LIMIT],
            }
            add_missing_dependency(last_error)
            errors.append(last_error)
        elif kind == "capture-stopped":
            warnings.append(
                {
                    "kind": "capture",
                    "severity": "warning",
                    "message": f"{entry['field']}: {entry['reason']}"[:TEXT_LIMIT],
                    "ms": ms,
                }
            )
        elif kind == "log":
            message = entry["text"].strip()
            if not message:
                continue
            warning = entry.get("stream") == "stderr" or "WARNING" in message.upper()
            (warnings if warning else ordinary).append(
                {
                    "kind": "log",
                    "severity": "warning" if warning else "info",
                    "message": message[:TEXT_LIMIT],
                    "stream": entry.get("stream"),
                    "ms": ms,
                }
            )

    for stage in stages.values():
        if "status" not in stage:
            stage.update(
                status=status,
                endFrame=frame_count,
                frames=max(0, frame_count - stage["firstFrame"]),
                durationMs=max(0, (duration_ms or 0) - stage["startedMs"]),
            )

    if status == "failed" and exit_code is not None and exit_code < 0:
        last_error = {
            "kind": "crash",
            "severity": "error",
            "message": f"Solver exited on signal {-exit_code}",
            "ms": duration_ms or 0,
        }
        errors.append(last_error)

    logs = (list(ordinary) + list(warnings) + list(errors))[-LOG_LIMIT:]
    return (
        list(stages.values()),
        sorted(logs, key=lambda event: event["ms"]),
        last_error,
    )


def tcl_dependencies(script, references, includes):
    # The scanner records sourced scripts. Add literal paths passed to Path
    # time series. Strut reports missing variable paths during execution.
    seen = {path.casefold() for path in includes}
    candidates = [
        ("source", target, line)
        for kind, target, line in references
        if kind == "case-path"
    ]
    try:
        with script.open(encoding="utf-8", errors="replace") as stream:
            source = stream.read(1024 * 1024)
    except OSError:
        source = ""
    for command in TCL_PATH_SERIES.finditer(source):
        if (
            source[source.rfind("\n", 0, command.start()) + 1 : command.start()]
            .lstrip()
            .startswith("#")
        ):
            continue
        line = source.count("\n", 0, command.start()) + 1
        for option in TCL_PATH_OPTIONS.finditer(command["args"].replace("\\\n", " ")):
            token = option[1]
            target = token[1:-1] if token[0] in '{"' else token
            if token[0] == "{" or not any(char in target for char in "$[\\"):
                candidates.append(("input", target, line))
    for kind, target, line in candidates:
        if "\x00" in target:
            continue
        path = Path(os.path.abspath(script.parent / target))
        key = str(path).casefold()
        if key not in seen:
            seen.add(key)
            yield {
                "path": str(path),
                "kind": kind,
                "line": line,
                "exists": path.is_file(),
            }


class Telemetry:
    def __init__(self, database, engine):
        self.database = database
        self.engine = engine
        self.reported = set()
        self.catalog_rows = {}
        self.platform = {}
        if database is not None:
            revision = None
            if CHECKOUT is not None:
                try:
                    revision = subprocess.run(
                        ["git", "-C", str(CHECKOUT), "rev-parse", "--verify", "HEAD"],
                        capture_output=True,
                        check=True,
                        text=True,
                        timeout=GIT_REVISION_TIMEOUT_S,
                    ).stdout.strip()
                except (OSError, subprocess.SubprocessError):
                    pass
            self.platform = {
                "platform": platform.system(),
                "release": platform.release(),
                "architecture": platform.machine(),
                "checkout": str(CHECKOUT) if CHECKOUT is not None else None,
                "revision": revision,
            }

    def problem(self, operation, exc):
        if operation not in self.reported:
            self.reported.add(operation)
            logger.warning("Could not %s in the Strut GUI database: %s", operation, exc)

    def store(self, operation, *args):
        if self.database is not None:
            try:
                return getattr(self.database, operation)(*args)
            except Exception as exc:  # noqa: BLE001
                # A database write failure cannot invalidate a solver result.
                self.problem(operation, exc)
        return None

    def environment(self, script, threads=None):
        if self.database is None:
            return {}
        result = {**self.platform, "threads": threads}
        if script is None:
            return result
        try:
            adapter = (
                self.engine.for_script(script)
                if hasattr(self.engine, "for_script")
                else self.engine
            )
            result.update(name=adapter.name, version=adapter.version())
            if adapter.binary is not None:
                binary = Path(shutil.which(adapter.binary) or adapter.binary).resolve()
                result["binary"] = str(binary)
                info = binary.stat()
                result["binaryMtimeNs"] = info.st_mtime_ns
                result["binaryBytes"] = info.st_size
            # Only persist the solver thread setting from the inherited environment.
            if threads is None and (inherited := os.environ.get("STRUT_THREADS")):
                result["threads"] = int(inherited)
        except Exception as exc:  # noqa: BLE001
            self.problem("identify the solver", exc)
        return result

    def script_details(self, event, script):
        if self.database is not None:
            event.update(
                path=str(script),
                modelKey=self.model_key(script),
                scriptHash=script_hash(script),
                environment=self.environment(
                    script,
                    event.get("options", {}).get("threads"),
                ),
            )

    def model_key(self, script):
        if CHECKOUT is not None and script.is_relative_to(CHECKOUT / "tests/fixtures"):
            return f"strut-repo:{script.relative_to(CHECKOUT).as_posix()}"
        return None

    def model_details(self, event, model_id, model):
        if self.database is not None:
            try:
                event["model"] = model_summary(model_id, model)
            except Exception as exc:  # noqa: BLE001
                self.problem("summarize the model", exc)

    def modal_stage(self, event, stage, started, status):
        if self.database is not None:
            event["stages"] = [
                {
                    **stage,
                    "status": status,
                    "durationMs": round((monotonic() - started) * 1000),
                }
            ]

    def attempt(self, kind, path, options=None):
        if self.database is not None:
            return {
                "kind": kind,
                "path": path if isinstance(path, str) and path else "(no path)",
                "status": "success",
                "startedAt": round(time() * 1000),
                "options": options or {},
            }
        return {}

    def record(self, event, started, fields=None):
        if self.database is not None:
            self.store(
                "record",
                {
                    **event,
                    "durationMs": round((monotonic() - started) * 1000),
                    **(fields or {}),
                },
            )

    @contextmanager
    def activity(self, kind, path, *, cancel=None, options=None, operation=None):
        event = self.attempt(kind, path, options)
        if operation is not None:
            event["operation"] = operation
        started = monotonic()
        try:
            yield event
        except Exception as exc:
            if self.database is not None:
                self.record(
                    event,
                    started,
                    outcome(exc, cancelled=cancel is not None and cancel.is_set()),
                )
            raise
        else:
            self.record(event, started)

    def catalog(self, rows, records, edges):
        if self.database is None:
            return
        try:
            updates = []
            for row in rows:
                record = records[row.path]
                signature = (row, record["signature"], list(edges[row.path].items()))
                if self.catalog_rows.get(row.path) == signature:
                    continue
                payload = asdict(row)
                includes = edges[row.path]
                dependencies = [
                    {"path": path, "kind": "source", "line": line, "exists": True}
                    for path, line in includes.items()
                ]
                if row.language == "tcl":
                    dependencies.extend(
                        tcl_dependencies(
                            Path(row.path), record.get("references", ()), includes
                        )
                    )
                payload["dependencies"] = dependencies
                updates.append((signature, payload))
            if updates:
                self.database.catalog([payload for _, payload in updates])
                self.catalog_rows.update(
                    (payload["path"], signature) for signature, payload in updates
                )
        except Exception as exc:  # noqa: BLE001
            self.problem("index the catalog", exc)

    def run(self, run, *, imported=False):
        if self.database is None:
            return
        try:
            with run.condition:
                info = run.info()
                status = {
                    "completed": "success",
                    "completed-with-failures": "failed",
                }.get(info["outcome"], info["outcome"])
                stages, diagnostics, last_error = run_records(
                    (event.to_json() for event in run.events),
                    frame_count=info["frames"],
                    duration_ms=info.get("wallMs"),
                    status=status,
                )
                source = run.telemetry
                event = {
                    "kind": "run",
                    "runId": run.run_id,
                    "path": str(run.script),
                    "modelKey": source.get("modelKey") or self.model_key(run.script),
                    "startedAt": run.started_at,
                    "durationMs": info.get("wallMs"),
                    "status": status,
                    "message": (last_error or {}).get("message", info.get("error", "")),
                    "file": (last_error or {}).get("file"),
                    "line": (last_error or {}).get("line"),
                    "frames": info["frames"],
                    "environment": source.get("environment", run.engine_info or {}),
                    "scriptHash": source.get("scriptHash", ""),
                    "options": source.get(
                        "options", (run.capture_plan or {}).get("capture", {})
                    ),
                    "model": model_summary(run.model_id, run.details),
                    "stages": stages,
                    "diagnostics": diagnostics,
                    "imported": imported,
                }
                self.store("record", event)
        except Exception as exc:  # noqa: BLE001
            self.problem("record the run", exc)

    def artifacts(self, run, state=None):
        if self.database is None:
            return
        state = state or ("saved" if run.saved else "transient")
        try:
            directory = None
            files = []
            if state in {"saved", "transient"}:
                directory = str(run.workdir)
                for path in run.workdir.rglob("*"):
                    if path.is_file() and not path.is_symlink():
                        files.append(
                            {
                                "path": str(path.relative_to(run.workdir)),
                                "bytes": path.stat().st_size,
                            }
                        )
            self.store("artifacts", run.run_id, state, directory, files)
        except Exception as exc:  # noqa: BLE001
            self.problem("index the result files", exc)

    def load_state(self, key):
        raw = self.store("get_setting", key)
        if raw is not None:
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
            except (TypeError, ValueError):
                pass
        return None

    def write_state(self, key, state):
        if self.database is not None:
            try:
                self.database.save_settings({key: json.dumps(state)})
                return True
            except Exception as exc:  # noqa: BLE001
                self.problem("write model settings", exc)
        return False
