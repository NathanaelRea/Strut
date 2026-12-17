"""Persistent model, run and settings history for the local Strut GUI."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import monotonic, sleep

from . import _resources as resources


def default_database_path() -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return data_home / "strut-gui" / "strut.db"


_MIGRATIONS = (
    (
        """CREATE TABLE models (
            path TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            language TEXT,
            catalog TEXT NOT NULL DEFAULT '{}',
            script_hash TEXT,
            summary TEXT,
            inspected_at INTEGER
        )""",
        """CREATE TABLE model_dependencies (
            model_path TEXT NOT NULL REFERENCES models(path) ON DELETE CASCADE,
            dependency_path TEXT NOT NULL,
            PRIMARY KEY (model_path, dependency_path)
        )""",
        """CREATE TABLE environments (
            id INTEGER PRIMARY KEY,
            payload TEXT NOT NULL UNIQUE
        )""",
        """CREATE TABLE attempts (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('open', 'inspection', 'run')),
            model_path TEXT NOT NULL REFERENCES models(path),
            status TEXT NOT NULL CHECK (status IN ('success', 'failed', 'cancelled', 'running')),
            started_at INTEGER NOT NULL,
            duration_ms INTEGER,
            message TEXT,
            script_hash TEXT,
            environment_id INTEGER REFERENCES environments(id),
            run_id TEXT UNIQUE,
            payload TEXT NOT NULL
        )""",
        "CREATE INDEX attempts_latest ON attempts(started_at DESC, id DESC)",
        """CREATE INDEX attempts_by_outcome
            ON attempts(model_path, kind, status, started_at, id)""",
        """CREATE TABLE run_stages (
            attempt_id INTEGER NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (attempt_id, ordinal)
        )""",
        """CREATE TABLE diagnostics (
            attempt_id INTEGER NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (attempt_id, ordinal)
        )""",
        """CREATE TABLE artifacts (
            run_id TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            directory TEXT
        )""",
        """CREATE TABLE artifact_files (
            run_id TEXT NOT NULL REFERENCES artifacts(run_id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (run_id, ordinal)
        )""",
        "CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    ),
    (
        "ALTER TABLE model_dependencies ADD COLUMN details TEXT NOT NULL DEFAULT '{}'",
        """CREATE TABLE imported_failures (
            fingerprint TEXT PRIMARY KEY,
            attempt_id INTEGER NOT NULL REFERENCES attempts(id),
            resolution_id INTEGER REFERENCES attempts(id)
        )""",
    ),
    (
        "ALTER TABLE attempts ADD COLUMN model_key TEXT",
        "ALTER TABLE attempts ADD COLUMN operation TEXT NOT NULL DEFAULT ''",
        "DROP INDEX attempts_by_outcome",
        """CREATE INDEX attempts_by_outcome
            ON attempts(model_path, kind, operation, status, started_at, id)""",
        """CREATE INDEX attempts_by_model_key
            ON attempts(model_key, kind, operation, status, started_at, id)
            WHERE model_key IS NOT NULL""",
    ),
)
SCHEMA_VERSION = len(_MIGRATIONS)


def _finite(value):
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _json(value) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(
            _finite(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        )


def _has_success(operator: str) -> str:
    return f"""attempts.status = 'failed' AND EXISTS (
        SELECT 1 FROM attempts AS other
        WHERE (other.model_path = attempts.model_path OR other.model_key = attempts.model_key)
          AND other.kind = attempts.kind
          AND other.operation = attempts.operation
          AND other.status = 'success'
          AND (other.started_at, other.id) {operator} (attempts.started_at, attempts.id)
    )"""


_REGRESSION = _has_success("<")
_RESOLVED = _has_success(">")
_ATTEMPT_FIELDS = {
    "id",
    "kind",
    "path",
    "status",
    "startedAt",
    "durationMs",
    "message",
    "scriptHash",
    "environment",
    "runId",
    "modelKey",
    "operation",
    "stages",
    "diagnostics",
    "regression",
    "resolved",
    "artifacts",
}


class Database:
    """Open a short-lived connection per operation for request-thread safety."""

    kinds = ("open", "inspection", "run")
    statuses = ("success", "failed", "cancelled", "running", "regression", "resolved")

    def __init__(self, path: Path, *, read_only: bool = False):
        self.path = Path(path).expanduser().resolve()
        self.read_only = read_only
        if read_only:
            with self._connect():
                return
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Protect newly created databases even in an existing data directory
        # with a more permissive mode.
        os.close(os.open(self.path, os.O_CREAT | os.O_RDONLY, 0o600))
        with self._connect(initialize=True) as db:
            # Take the write lock before reading user_version because another
            # GUI instance may be applying the same migration.
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("PRAGMA user_version").fetchone()[0]
            if current > SCHEMA_VERSION:
                raise ValueError(
                    "This database was created by a newer version of Strut GUI"
                )
            for version in range(current + 1, SCHEMA_VERSION + 1):
                for statement in _MIGRATIONS[version - 1]:
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {version}")
            db.commit()
            self._enable_wal(db)

    @staticmethod
    def _enable_wal(db: sqlite3.Connection):
        # SQLite can return SQLITE_BUSY immediately when two processes try to
        # switch journaling modes at once, despite the connection timeout.
        deadline = monotonic() + resources.SQLITE_BUSY_TIMEOUT_SECONDS
        while True:
            try:
                if db.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                    raise ValueError("Strut GUI could not enable SQLite WAL journaling")
            except sqlite3.OperationalError as error:
                if (
                    error.sqlite_errorcode
                    not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
                    or monotonic() >= deadline
                ):
                    raise
                sleep(resources.SQLITE_WAL_RETRY_INTERVAL_SECONDS)
            else:
                return

    @contextmanager
    def _connect(self, *, write: bool = False, initialize: bool = False):
        filename = self.path.as_uri() + "?mode=ro" if self.read_only else self.path
        db = sqlite3.connect(
            filename, uri=self.read_only, timeout=resources.SQLITE_BUSY_TIMEOUT_SECONDS
        )
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                if not initialize:
                    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    if (
                        db.execute("PRAGMA user_version").fetchone()[0]
                        != SCHEMA_VERSION
                    ):
                        raise ValueError(
                            "Open this database in the matching version of Strut GUI"
                        )
                yield db
        finally:
            db.close()

    def record(self, event: dict) -> int:
        """Insert an attempt or update its retained run record by run ID."""
        with self._connect(write=True) as db:
            if event.get("imported") and event.get("runId"):
                existing = db.execute(
                    "SELECT id FROM attempts WHERE run_id = ?", (event["runId"],)
                ).fetchone()
                if existing is not None:
                    return existing[0]
            return self._record(db, event)

    @staticmethod
    def _record(db: sqlite3.Connection, event: dict) -> int:
        path = event["path"]
        script_hash = event.get("scriptHash")
        model = event.get("model")
        started_at = event["startedAt"]
        status = event["status"]
        environment = _json(event.get("environment") or {})
        payload = _json(
            {key: value for key, value in event.items() if key not in _ATTEMPT_FIELDS}
        )
        db.execute(
            "INSERT INTO models (path, name) VALUES (?, ?) ON CONFLICT(path) DO NOTHING",
            (path, Path(path).name),
        )
        if status == "success" and model:
            db.execute(
                """UPDATE models
                SET script_hash = ?, summary = ?, inspected_at = ?
                WHERE path = ? AND (inspected_at IS NULL OR inspected_at <= ?)""",
                (script_hash, _json(model), started_at, path, started_at),
            )
        db.execute(
            "INSERT INTO environments (payload) VALUES (?) ON CONFLICT(payload) DO NOTHING",
            (environment,),
        )
        attempt_id = db.execute(
            """INSERT INTO attempts (
                kind, model_path, status, started_at, duration_ms, message, script_hash,
                environment_id, run_id, payload, model_key, operation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, (SELECT id FROM environments WHERE payload = ?), ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                model_path = excluded.model_path,
                status = excluded.status,
                started_at = excluded.started_at,
                duration_ms = excluded.duration_ms,
                message = excluded.message,
                script_hash = excluded.script_hash,
                environment_id = excluded.environment_id,
                payload = excluded.payload,
                model_key = excluded.model_key,
                operation = excluded.operation
            RETURNING id""",
            (
                event["kind"],
                path,
                status,
                started_at,
                _finite(event.get("durationMs")),
                event.get("message"),
                script_hash,
                environment,
                event.get("runId"),
                payload,
                event.get("modelKey"),
                event.get("operation") or "",
            ),
        ).fetchone()[0]
        for table, entries in (
            ("run_stages", event.get("stages") or ()),
            ("diagnostics", event.get("diagnostics") or ()),
        ):
            db.execute(f"DELETE FROM {table} WHERE attempt_id = ?", (attempt_id,))
            db.executemany(
                f"INSERT INTO {table} (attempt_id, ordinal, payload) VALUES (?, ?, ?)",
                (
                    (attempt_id, index, _json(entry))
                    for index, entry in enumerate(entries)
                ),
            )
        return attempt_id

    @staticmethod
    def _matching(q, kind, status):
        conditions = []
        params = []
        if kind:
            conditions.append("attempts.kind = ?")
            params.append(kind)
        if status == "regression":
            conditions.append(_REGRESSION)
        elif status == "resolved":
            conditions.append(_RESOLVED)
        elif status:
            conditions.append("attempts.status = ?")
            params.append(status)
        if q.strip():
            conditions.append("""(
                instr(lower(attempts.model_path), ?)
                OR instr(lower(attempts.message), ?)
                OR instr(lower(attempts.script_hash), ?)
                OR instr(lower(attempts.run_id), ?)
                OR instr(lower(attempts.operation), ?)
                OR instr(lower(attempts.model_key), ?)
                OR instr(lower(environments.payload), ?)
                OR EXISTS (SELECT 1 FROM diagnostics
                    WHERE diagnostics.attempt_id = attempts.id
                      AND instr(lower(diagnostics.payload), ?))
            )""")
            needle = q.strip().lower()
            params.extend([needle] * 6 + [_json(needle)[1:-1]] * 2)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        source = "FROM attempts LEFT JOIN environments ON environments.id = attempts.environment_id"
        return source + where, params

    def summary(self, q="", kind="", status="", limit=25, offset=0) -> dict:
        """Count the most recent matching outcome per model and operation."""
        source, params = self._matching(q, kind, status)
        latest = f"""WITH ranked AS (
            SELECT attempts.kind, operation, status, message,
                row_number() OVER (
                    PARTITION BY coalesce(model_key, model_path), attempts.kind, operation
                    ORDER BY started_at DESC, attempts.id DESC
                ) AS rank
            {source}
        ) """
        with self._connect() as db:
            outcomes = db.execute(
                latest
                + """
                SELECT kind, operation, status, count(*) AS models
                FROM ranked WHERE rank = 1 GROUP BY kind, operation, status
                ORDER BY kind, operation, status""",
                params,
            )
            failures = db.execute(
                latest
                + """
                SELECT message, count(*) AS models FROM ranked
                WHERE rank = 1 AND status = 'failed'
                GROUP BY message ORDER BY models DESC, message LIMIT ? OFFSET ?""",
                (*params, limit, offset),
            )
            return {
                "outcomes": list(map(dict, outcomes)),
                "failures": list(map(dict, failures)),
            }

    def history(self, q="", kind="", status="", limit=100, offset=0) -> dict:
        source, params = self._matching(q, kind, status)
        with self._connect() as db:
            total = db.execute("SELECT count(*) " + source, params).fetchone()[0]
            rows = db.execute(
                f"""SELECT attempts.*, environments.payload AS environment,
                    ({_REGRESSION}) AS regression, ({_RESOLVED}) AS resolved
                {source}
                ORDER BY started_at DESC, attempts.id DESC LIMIT ? OFFSET ?""",
                (*params, min(1000, max(1, int(limit))), max(0, int(offset))),
            ).fetchall()
            items = [self._attempt(db, row) for row in rows]
        return {"items": items, "total": total}

    @staticmethod
    def _attempt(db: sqlite3.Connection, row: sqlite3.Row) -> dict:
        event = {
            "durationMs": row["duration_ms"],
            "message": row["message"] or "",
            "scriptHash": row["script_hash"] or "",
            "options": {},
            "model": {},
            **json.loads(row["payload"]),
            "id": row["id"],
            "kind": row["kind"],
            "path": row["model_path"],
            "status": row["status"],
            "startedAt": row["started_at"],
            "environment": json.loads(row["environment"] or "{}"),
            "regression": bool(row["regression"]),
            "resolved": bool(row["resolved"]),
        }
        if row["model_key"] is not None:
            event["modelKey"] = row["model_key"]
        if row["operation"]:
            event["operation"] = row["operation"]
        for key, table in (("stages", "run_stages"), ("diagnostics", "diagnostics")):
            event[key] = [
                json.loads(item[0])
                for item in db.execute(
                    f"SELECT payload FROM {table} WHERE attempt_id = ? ORDER BY ordinal",
                    (row["id"],),
                )
            ]
        if row["run_id"] is not None:
            run_id = row["run_id"]
            event["runId"] = run_id
            artifact = db.execute(
                "SELECT state, directory FROM artifacts WHERE run_id = ?", (run_id,)
            ).fetchone()
            if artifact is not None:
                event["artifacts"] = {
                    **dict(artifact),
                    "files": [
                        json.loads(item[0])
                        for item in db.execute(
                            "SELECT payload FROM artifact_files WHERE run_id = ? ORDER BY ordinal",
                            (run_id,),
                        )
                    ],
                }
        return event

    def settings(self, prefix: str = "") -> dict[str, str]:
        with self._connect() as db:
            if prefix:
                literal = "".join(
                    {"[": "[[]", "*": "[*]", "?": "[?]"}.get(c, c) for c in prefix
                )
                return dict(
                    db.execute(
                        "SELECT key, value FROM settings WHERE key GLOB ?",
                        (literal + "*",),
                    )
                )
            return dict(db.execute("SELECT key, value FROM settings"))

    def get_setting(self, key: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
            return row[0] if row is not None else None

    def save_settings(self, values: dict[str, str]):
        with self._connect(write=True) as db:
            db.executemany(
                """INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                values.items(),
            )

    def catalog(self, rows: list[dict]):
        """Update only scripts present in this workspace's catalog."""
        with self._connect(write=True) as db:
            db.executemany(
                """INSERT INTO models (path, name, language, catalog) VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name = excluded.name, language = excluded.language, catalog = excluded.catalog
                WHERE models.name != excluded.name
                   OR models.language IS NOT excluded.language
                   OR models.catalog != excluded.catalog""",
                (
                    (
                        row["path"],
                        row.get("name") or Path(row["path"]).name,
                        row.get("language"),
                        _json(
                            {
                                key: value
                                for key, value in row.items()
                                if key not in {"includes", "dependencies"}
                            }
                        ),
                    )
                    for row in rows
                ),
            )
            for row in rows:
                path = row["path"]
                dependencies = {p: "{}" for p in row.get("includes") or ()}
                dependencies.update(
                    (item["path"], _json(item))
                    for item in row.get("dependencies") or ()
                )
                current = dict(
                    db.execute(
                        "SELECT dependency_path, details FROM model_dependencies WHERE model_path = ?",
                        (path,),
                    )
                )
                db.executemany(
                    "DELETE FROM model_dependencies WHERE model_path = ? AND dependency_path = ?",
                    (
                        (path, dependency)
                        for dependency in current.keys() - dependencies.keys()
                    ),
                )
                db.executemany(
                    """INSERT INTO model_dependencies (model_path, dependency_path, details)
                    VALUES (?, ?, ?)
                    ON CONFLICT(model_path, dependency_path) DO UPDATE SET
                        details = excluded.details""",
                    (
                        (path, dependency, details)
                        for dependency, details in dependencies.items()
                        if current.get(dependency) != details
                    ),
                )

    def import_failures(self, entries: list[dict]) -> int:
        """Keep browser-local failures as imported inspection attempts."""
        added = 0
        with self._connect(write=True) as db:
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                path = entry.get("path")
                message = entry.get("message")
                first_at = entry.get("firstAt")
                last_at = entry.get("lastAt")
                if (
                    not isinstance(path, str)
                    or not path
                    or not isinstance(message, str)
                    or type(first_at) is not int
                    or type(last_at) is not int
                    or not 0 < first_at <= last_at <= 253_402_300_799_999
                ):
                    continue
                location = {
                    key: entry[key]
                    for key, kind in (("file", str), ("line", int))
                    if type(entry.get(key)) is kind
                }
                fingerprint = sha256(
                    _json([path, first_at, message]).encode()
                ).hexdigest()
                imported = db.execute(
                    "SELECT attempt_id, resolution_id FROM imported_failures WHERE fingerprint = ?",
                    (fingerprint,),
                ).fetchone()
                if imported is None:
                    repeats = entry.get("repeats")
                    failed_id = self._record(
                        db,
                        {
                            "kind": "inspection",
                            "path": path,
                            "status": "failed",
                            "startedAt": last_at,
                            "firstAt": first_at,
                            "repeats": max(1, repeats) if type(repeats) is int else 1,
                            "message": message,
                            "diagnostics": [
                                {
                                    "kind": "error",
                                    "severity": "error",
                                    "message": message,
                                    **location,
                                }
                            ],
                            "imported": True,
                            **location,
                        },
                    )
                    db.execute(
                        "INSERT INTO imported_failures (fingerprint, attempt_id) VALUES (?, ?)",
                        (fingerprint, failed_id),
                    )
                    added += 1
                resolution = entry.get("resolvedAt")
                if (
                    type(resolution) is int
                    and last_at <= resolution <= 253_402_300_799_999
                    and (imported is None or imported["resolution_id"] is None)
                ):
                    recovered_id = self._record(
                        db,
                        {
                            "kind": "inspection",
                            "path": path,
                            "status": "success",
                            "startedAt": resolution,
                            "imported": True,
                        },
                    )
                    db.execute(
                        "UPDATE imported_failures SET resolution_id = ? WHERE fingerprint = ?",
                        (recovered_id, fingerprint),
                    )
        return added

    def artifacts(
        self, run_id: str, state: str, directory: str | None, files: list[dict]
    ):
        """Record current artifact locations independently of historical outcomes."""
        with self._connect(write=True) as db:
            db.execute(
                """INSERT INTO artifacts (run_id, state, directory) VALUES (?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    state = excluded.state, directory = excluded.directory""",
                (run_id, state, str(directory) if directory is not None else None),
            )
            db.execute("DELETE FROM artifact_files WHERE run_id = ?", (run_id,))
            db.executemany(
                "INSERT INTO artifact_files VALUES (?, ?, ?)",
                ((run_id, index, _json(entry)) for index, entry in enumerate(files)),
            )
