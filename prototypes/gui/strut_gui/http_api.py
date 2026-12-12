"""Local HTTP transport for the workspace and browser assets."""

import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from .domain import InspectError
from .workspace import RunEvictionRequired, Workspace

CONTENT_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
    ".json": "application/json",
}


def geometry_json(geometry):
    return geometry.to_json()


def make_server(workspace: Workspace, web_root, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(
            self, data, status=200, content_type="application/json", headers=None
        ):
            if content_type == "application/json" and not isinstance(data, bytes):
                data = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            for name, value in (headers or {}).items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch()

        def do_PUT(self):
            self.dispatch()

        def valid_origin(self):
            # Compare against the actual bound port, including ephemeral ports.
            port = self.server.server_port
            hosts = self.headers.get_all("Host", [])
            if len(hosts) != 1:
                return False
            host = hosts[0].lower()
            suffix = "" if port == 80 else f":{port}"
            if host not in (f"127.0.0.1{suffix}", f"localhost{suffix}"):
                return False
            origins = self.headers.get_all("Origin", [])
            # Non-browser clients and same-origin reads may omit Origin.
            return not origins or origins == [f"http://{host}"]

        def dispatch(self):
            try:
                if not self.valid_origin():
                    self.reply({"error": "Invalid local host or origin"}, 403)
                    return
                if self.command in ("POST", "PUT") and (
                    len(self.headers.get_all("Content-Type", [])) != 1
                    or self.headers.get_content_type() != "application/json"
                ):
                    self.reply({"error": "Expected application/json"}, 415)
                    return
                url = urlsplit(self.path)
                path = unquote(url.path)
                query = parse_qs(url.query)
                if path.startswith("/api/"):
                    data = self.api(path, query)
                    if isinstance(data, tuple):
                        body, headers = data
                        self.reply(
                            body,
                            content_type="application/octet-stream",
                            headers=headers,
                        )
                    else:
                        self.reply(data)
                elif self.command == "GET":
                    asset = (web_root / (path.lstrip("/") or "index.html")).resolve()
                    if not asset.is_relative_to(web_root) or not asset.is_file():
                        raise FileNotFoundError("Asset not found")
                    self.reply(
                        asset.read_bytes(),
                        content_type=CONTENT_TYPES.get(
                            asset.suffix, "application/octet-stream"
                        ),
                    )
                else:
                    raise FileNotFoundError("Route not found")
            except (BrokenPipeError, ConnectionResetError):
                return
            except RunEvictionRequired as exc:
                self.reply(
                    {
                        "error": str(exc),
                        "needsDecision": "would-evict",
                        "run": exc.run,
                        "retention": exc.retention,
                        "expectedBytes": exc.expected_bytes,
                    },
                    409,
                )
            except InspectError as exc:
                diagnostic = exc.diagnostic
                body = {"error": str(exc), "log": exc.log, "trace": diagnostic.trace}
                if diagnostic.file is not None:
                    body["file"] = diagnostic.file
                if diagnostic.line is not None:
                    body["line"] = diagnostic.line
                if diagnostic.frames is not None:
                    body["frames"] = diagnostic.frames
                self.reply(body, 400)
            except (FileNotFoundError, PermissionError, ValueError, TypeError) as exc:
                status = {FileNotFoundError: 404, PermissionError: 403}.get(
                    type(exc), 400
                )
                self.reply({"error": str(exc)}, status)
            except Exception as exc:  # noqa: BLE001
                self.reply({"error": str(exc)}, 500)

        def read_body(self):
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
            )
            if not isinstance(body, dict):
                raise TypeError("Expected a JSON object")
            return body

        def preferences(self):
            # The browser may only access its own keys. Backend model metadata
            # and run settings share the DB but have a separate namespace.
            db = self.database()
            if self.command == "GET":
                return db.settings(prefix="strut.gui.")
            if int(self.headers.get("Content-Length", "0")) > 8 * 1024 * 1024:
                raise ValueError("Settings request too large")
            body = self.read_body()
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

        def database(self):
            if workspace.database is None:
                raise FileNotFoundError("Database unavailable")
            return workspace.database

        def api(self, path, query):
            if path == "/api/settings" and self.command in {"GET", "PUT"}:
                return self.preferences()
            if path == "/api/diagnostics" and self.command == "GET":
                kind = query.get("kind", [""])[0]
                status = query.get("status", [""])[0]
                if kind not in {"", "open", "inspection", "run"} or status not in {
                    "",
                    "success",
                    "failed",
                    "running",
                    "cancelled",
                    "regression",
                    "resolved",
                }:
                    raise ValueError("Invalid diagnostic filter")
                return self.database().history(
                    q=query.get("q", [""])[0],
                    kind=kind,
                    status=status,
                    limit=max(1, min(200, int(query.get("limit", [100])[0]))),
                    offset=max(0, int(query.get("offset", [0])[0])),
                )
            if self.command == "POST":
                if path == "/api/models/inspect":
                    model_id, model = workspace.inspect(self.read_body().get("path"))
                    return {
                        "geometry": geometry_json(model.geometry),
                        "modelId": model_id,
                        "summary": model.summary,
                    }
                if path == "/api/models/modes":
                    body = self.read_body()
                    return workspace.modes(body.get("path"), body.get("count"))
                if path == "/api/scripts/open":
                    return {
                        "script": asdict(
                            workspace.open_script(self.read_body().get("path"))
                        )
                    }
                if path == "/api/runs/plan":
                    body = self.read_body()
                    plan, _, _ = workspace.capture_plan(
                        body.get("path"),
                        body.get("threads"),
                        body.get("capture"),
                        body.get("steps"),
                        preview_id=body.get("modelId"),
                    )
                    return plan
                if path == "/api/runs":
                    body = self.read_body()
                    return {
                        "runId": workspace.start(
                            body.get("path"),
                            body.get("threads"),
                            body.get("capture"),
                            body.get("steps"),
                            body.get("confirmEvict"),
                        )
                    }

            if self.command == "PUT" and path == "/api/scripts/source":
                body = self.read_body()
                return workspace.save_source(body.get("path"), body.get("text"))
            if self.command == "GET":
                if path == "/api/meta":
                    return workspace.meta()
                if path == "/api/runs/capture":
                    return workspace.last_capture(query.get("path", [None])[0])
                if path == "/api/runs":
                    return workspace.run_history(
                        max(0, int(query.get("expectedBytes", [0])[0]))
                    )
                if path == "/api/scripts":
                    return {"scripts": [asdict(script) for script in workspace.scripts]}
                if path == "/api/scripts/tree":
                    return workspace.script_tree(query.get("path", [None])[0])
                if path == "/api/scripts/source":
                    return workspace.source(query.get("path", [None])[0])

            parts = path.split("/")
            if (
                self.command == "GET"
                and parts[:3] == ["", "api", "models"]
                and len(parts) >= 5
            ):
                return self.model_api(parts[3], parts[4:])
            if parts[:3] != ["", "api", "runs"] or len(parts) < 5:
                raise FileNotFoundError("Route not found")
            run = workspace.run(parts[3])
            resource = parts[4:]
            if self.command == "POST" and resource == ["pin"]:
                return workspace.pin_run(parts[3], self.read_body().get("pinned"))
            if self.command == "POST" and resource == ["delete"]:
                return workspace.delete_run(parts[3])
            if self.command == "POST" and resource == ["section-cut"]:
                return run.section_cut(self.read_body())
            if self.command == "POST" and resource == ["cancel"]:
                run.request_cancel()
                return {}
            if self.command == "GET":
                since = max(0, int(query.get("since", ["0"])[0]))
                if resource == ["events"]:
                    status, events, cursor = run.read_events(since)
                    return {
                        "status": status,
                        "events": [event.to_json() for event in events],
                        "next": cursor,
                    }
                if resource == ["geometry"]:
                    model, model_id = run.read_geometry()
                    return {
                        "geometry": geometry_json(model.geometry),
                        "modelId": model_id,
                        "summary": model.summary,
                    }
                if resource == ["model-metadata"]:
                    return run.read_geometry()[0].metadata
                if resource == ["source"]:
                    if run.source_revision is None:
                        raise FileNotFoundError("Run script revision unavailable")
                    return {**run.source_revision, "sidecar": run.sidecar}
                if resource == ["fields"]:
                    return run.field_manifest()
                start = max(0, int(query.get("from", ["0"])[0]))
                count = max(0, int(query.get("count", ["1"])[0]))
                frame = int(query.get("frame", ["0"])[0])
                match resource:
                    case ["fields", name, kind] if kind in (
                        "data",
                        "index",
                        "envelope",
                    ):
                        return run.field_rows(name, kind, start, count)
                    case ["fields", name, "layout"]:
                        return run.field_layout(name, start, count)
                    case ["fields", name, "entities", tag]:
                        return run.field_rows(name, "data", start, count, int(tag))
                    case ["member-interiors"]:
                        return run.member_interiors(
                            frame, query.get("envelope") == ["1"]
                        )
                    case ["elements", tag, "diagram"]:
                        return run.member_diagram(
                            int(tag), frame, query.get("envelope") == ["1"]
                        )
                    case ["elements", tag, "pairs"]:
                        return run.response_pairs(int(tag))
                    case ["elements", tag, "pairs", pair]:
                        return run.pair_history(int(tag), int(pair), start, count)
                    case ["nodes", tag, "envelope"]:
                        return run.envelope_extremes(int(tag))
                    case ["storey-profile"]:
                        return run.storey_profile(
                            frame,
                            query.get("group", [None])[0],
                            json.loads(query.get("reference", ["null"])[0]),
                        )
                    case ["storey-envelope"]:
                        return run.storey_envelope(
                            query.get("group", [None])[0],
                            json.loads(query.get("reference", ["null"])[0]),
                        )
                if resource == ["reactions"]:
                    return run.reactions()
                if resource == ["frames", "meta"]:
                    return run.read_frame_meta(since)
                if resource == ["frames", "data"]:
                    start = max(0, int(query.get("from", ["0"])[0]))
                    count = max(0, int(query.get("count", ["1"])[0]))
                    body, start, count, width = run.read_frame_data(start, count)
                    return body, {
                        "X-Frames-From": start,
                        "X-Frames-Count": count,
                        "X-Frames-Width": width,
                    }
                if (
                    len(resource) == 3
                    and resource[0] == "nodes"
                    and resource[2] == "history"
                ):
                    return run.history(int(resource[1]))
                if resource == ["envelope"]:
                    body, count = run.read_envelope()
                    return body, {"X-Frames-Count": count}
                if resource == ["outputs"]:
                    return {
                        "outputs": [asdict(output) for output in workspace.outputs(run)]
                    }
                if len(resource) >= 2 and resource[0] == "outputs":
                    cols = query.get("cols")
                    cols = [int(col) for col in cols[0].split(",")] if cols else None
                    max_rows = int(query.get("maxRows", ["5000"])[0])
                    if max_rows < 1 or (cols and min(cols) < 0):
                        raise ValueError(
                            "maxRows must be positive and cols must be nonnegative"
                        )
                    return workspace.output(run, "/".join(resource[1:]), cols, max_rows)
            raise FileNotFoundError("Route not found")

        def model_api(self, model_id, resource):
            match resource:
                case ["nodes", tag]:
                    return workspace.node(model_id, int(tag))
                case ["elements", tag]:
                    return workspace.element(model_id, int(tag))
                case ["metadata"]:
                    return workspace.model(model_id).metadata
                case ["properties"]:
                    return workspace.model_properties(model_id)
                case ["sections", tag]:
                    return workspace.section(model_id, tag)
                case ["checks"]:
                    return {"checks": workspace.checks(model_id)}
                case ["modes", index]:
                    return workspace.mode_shape(model_id, int(index)), {}
            raise FileNotFoundError("Route not found")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
