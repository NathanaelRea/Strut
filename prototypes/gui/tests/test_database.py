"""Persistence and migration tests for the local SQLite database."""

import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut import _database
from strut_gui.database import Database


class DatabaseTest(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "strut.db"

    def test_history_filters_failures_by_previous_and_later_success(self):
        db = Database(self.path)

        def attempt(kind, status, ms, **fields):
            return db.record(
                {
                    "kind": kind,
                    "path": "/project/model.tcl",
                    "status": status,
                    "startedAt": ms,
                    **fields,
                }
            )

        unrelated = attempt("run", "failed", 12)
        attempt("inspection", "success", 10)
        failed = attempt(
            "inspection", "failed", 11, diagnostics=[{"message": "Bad material"}]
        )
        self.assertEqual(db.history(status="resolved")["total"], 0)
        attempt("inspection", "success", 13)
        matches = db.history(q="bad material", status="regression", kind="inspection")
        self.assertEqual(matches["total"], 1)
        self.assertEqual(matches["items"][0]["id"], failed)
        self.assertTrue(matches["items"][0]["resolved"])
        self.assertEqual(db.history(status="resolved")["items"][0]["id"], failed)
        self.assertEqual(db.history(limit=1, offset=1)["items"][0]["id"], unrelated)
        self.assertEqual(db.history(limit=1)["total"], 4)

    def test_regressions_follow_repository_identity_but_ignore_other_operations(self):
        db = Database(self.path)
        event = {
            "kind": "inspection",
            "path": "/a/model.tcl",
            "status": "success",
            "startedAt": 10,
        }
        db.record({**event, "modelKey": "project:model.tcl"})
        failed = {
            **event,
            "path": "/b/model.tcl",
            "status": "failed",
            "startedAt": 11,
            "modelKey": "project:model.tcl",
        }
        db.record(failed)
        db.record(
            {**failed, "status": "success", "startedAt": 12, "operation": "modal"}
        )
        self.assertEqual(db.history(status="resolved")["total"], 0)
        self.assertEqual(db.history(status="regression")["total"], 1)
        # A follow-up with the same path recovers legacy records without a model key.
        db.record(
            {**event, "path": failed["path"], "status": "success", "startedAt": 14}
        )
        self.assertEqual(db.history(status="resolved")["total"], 1)

    def test_existing_writer_refuses_unknown_schema_after_upgrade(self):
        db = Database(self.path)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(f"PRAGMA user_version = {_database.SCHEMA_VERSION + 1}")
        with self.assertRaisesRegex(ValueError, "matching version"):
            db.save_settings({"strut.gui.test": "wrong schema"})

    def test_archived_result_changes_do_not_erase_run_details(self):
        db = Database(self.path)
        run = {
            "kind": "run",
            "path": "/project/model.tcl",
            "status": "running",
            "startedAt": 10,
            "runId": "example",
            "scriptHash": "model-hash",
            "options": {"capture": "Full", "threads": 2},
            "environment": {"version": "1.1.0"},
        }
        attempt_id = db.record(run)
        stages = [{"kind": "static", "durationMs": 50}]
        failed = {
            **run,
            "status": "failed",
            "stages": stages,
            "message": "did not converge",
        }
        self.assertEqual(db.record(failed), attempt_id)
        db.artifacts(
            "example", "saved", "/outputs", [{"name": "disp.out", "bytes": 200}]
        )
        self.assertEqual(
            db.history()["items"][0]["artifacts"]["files"][0]["name"], "disp.out"
        )
        db.record({**run, "status": "success", "imported": True, "environment": {}})
        db.artifacts("example", "deleted", None, [])
        persisted = Database(self.path, read_only=True).history()
        self.assertEqual(persisted["total"], 1)
        event = persisted["items"][0]
        self.assertEqual(event["status"], "failed")
        self.assertEqual(event["environment"], run["environment"])
        self.assertEqual(event["options"], run["options"])
        self.assertEqual(event["stages"], stages)
        self.assertEqual(
            event["artifacts"], {"state": "deleted", "directory": None, "files": []}
        )

    def test_history_can_search_revision_and_run_id(self):
        db = Database(self.path)
        db.record(
            {
                "kind": "run",
                "path": "/project/model.tcl",
                "status": "success",
                "startedAt": 10,
                "runId": "d0e31d7b",
                "environment": {"revision": "ABC123"},
                "model": {"value": float("nan")},
            }
        )
        match = db.history(q="abc123")["items"][0]
        self.assertEqual(match, db.history(q="D0E31D7B")["items"][0])
        self.assertEqual(match["message"], "")
        self.assertEqual(match["scriptHash"], "")
        self.assertIsNone(match["model"]["value"])

    def test_settings_merge_and_can_be_scoped(self):
        db = Database(self.path)
        db.save_settings(
            {"strut.gui.prefs": '{"theme":"light"}', "model:/project/model.tcl": "{}"}
        )
        another = Database(self.path)
        another.save_settings({"strut.gui.workspace": '{"layout":"Building"}'})
        self.assertEqual(db.get_setting("missing"), None)
        self.assertEqual(db.get_setting("model:/project/model.tcl"), "{}")
        self.assertEqual(
            db.settings(prefix="strut.gui."),
            {
                "strut.gui.prefs": '{"theme":"light"}',
                "strut.gui.workspace": '{"layout":"Building"}',
            },
        )

    def test_catalog_updates_dependencies_and_keeps_other_checkouts(self):
        db = Database(self.path)
        db.catalog([{"path": "/a/model.tcl", "includes": ["/a/element.tcl"]}])
        db.catalog([{"path": "/b/model.tcl", "includes": ["/b/element.tcl"]}])
        db.catalog(
            [
                {
                    "path": "/a/model.tcl",
                    "dependencies": [
                        {"path": "/a/motion.txt", "exists": False, "kind": "input"}
                    ],
                }
            ]
        )
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(
                conn.execute("SELECT path FROM models ORDER BY path").fetchall(),
                [("/a/model.tcl",), ("/b/model.tcl",)],
            )
            self.assertEqual(
                conn.execute(
                    "SELECT * FROM model_dependencies ORDER BY model_path"
                ).fetchall(),
                [
                    (
                        "/a/model.tcl",
                        "/a/motion.txt",
                        '{"exists":false,"kind":"input","path":"/a/motion.txt"}',
                    ),
                    ("/b/model.tcl", "/b/element.tcl", "{}"),
                ],
            )

    def test_imported_failures_are_deduplicated(self):
        db = Database(self.path)
        entry = {
            "path": "/project/model.tcl",
            "message": "missing data",
            "file": "/project/model.tcl",
            "line": 12,
            "firstAt": 10,
            "lastAt": 15,
            "repeats": 3,
        }
        self.assertEqual(db.import_failures([entry]), 1)
        self.assertEqual(db.import_failures([entry]), 0)
        self.assertEqual(db.import_failures([{**entry, "resolvedAt": 20}]), 0)
        self.assertEqual(db.import_failures([{**entry, "resolvedAt": 20}]), 0)
        self.assertEqual(db.history()["total"], 2)
        event = db.history(status="resolved")["items"][0]
        self.assertEqual(event["line"], 12)
        self.assertEqual(event["startedAt"], 15)
        self.assertEqual(event["repeats"], 3)

    def test_concurrent_initialization_and_writes(self):
        workers = 4
        barrier = Barrier(workers)

        def save(worker):
            barrier.wait()
            db = Database(self.path)
            db.save_settings({f"workspace:{worker}": "{}"})

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(save, range(workers)))
        self.assertEqual(len(Database(self.path).settings()), workers)

    def create_v1_database(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            for statement in _database._MIGRATIONS[0]:
                conn.execute(statement)
            conn.execute("INSERT INTO settings VALUES ('strut.gui.test', 'hello')")
            conn.execute(
                "INSERT INTO models (path, name) VALUES ('/model.tcl', 'model.tcl')"
            )
            conn.execute(
                "INSERT INTO model_dependencies VALUES ('/model.tcl', '/in.tcl')"
            )
            conn.execute("PRAGMA user_version = 1")

    def test_upgrade_preserves_settings_and_dependencies(self):
        self.create_v1_database()
        self.assertEqual(Database(self.path).get_setting("strut.gui.test"), "hello")
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(
                conn.execute("PRAGMA user_version").fetchone()[0],
                _database.SCHEMA_VERSION,
            )
            self.assertEqual(
                conn.execute("SELECT * FROM model_dependencies").fetchall(),
                [("/model.tcl", "/in.tcl", "{}")],
            )
            conn.execute(f"PRAGMA user_version = {_database.SCHEMA_VERSION + 1}")
        with self.assertRaisesRegex(ValueError, "newer"):
            Database(self.path)

    def test_failed_upgrade_rolls_back_schema_change(self):
        self.create_v1_database()
        broken_upgrade = (
            _database._MIGRATIONS[0],
            (*_database._MIGRATIONS[1], "invalid SQL"),
            *_database._MIGRATIONS[2:],
        )
        with (
            patch.object(_database, "_MIGRATIONS", broken_upgrade),
            self.assertRaises(sqlite3.OperationalError),
        ):
            Database(self.path)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT * FROM model_dependencies").fetchall(),
                [("/model.tcl", "/in.tcl")],
            )
        self.assertEqual(Database(self.path).get_setting("strut.gui.test"), "hello")
