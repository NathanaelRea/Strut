"""The CLI and the local GUI share a SQLite file, including after restart."""

import contextlib
import io
import json
import sys
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/python"))

from strut._cli import main
from strut_gui.database import Database
from strut_gui.engine.fake import Fake
from strut_gui.engine.output_files import OutputFiles
from strut_gui.http_api import make_server
from strut_gui.workspace import Workspace


class HistoryApi(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "user.db"
        self.db = Database(self.path)
        workspace = Workspace(
            Fake(),
            [],
            OutputFiles(),
            {},
            saved_runs=self.root / "runs",
            database=self.db,
        )
        self.addCleanup(workspace.close)
        server = make_server(workspace, self.root, 0)
        self.port = server.server_port
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def request(self, path, body=None):
        client = HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(client.close)
        client.request(
            "GET" if body is None else "PUT",
            path,
            json.dumps(body) if body is not None else None,
            {"Content-Type": "application/json"},
        )
        reply = client.getresponse()
        return reply.status, json.loads(reply.read())

    def test_browser_settings_are_scoped_and_legacy_import_is_idempotent(self):
        self.db.save_settings({"model:/tmp/foo": '{"steps":9}'})
        values = {"strut.gui.preferences.v1": '{"layout":{}}'}
        failure = {
            "path": "/a.tcl",
            "message": "missing file",
            "firstAt": 100,
            "lastAt": 125,
            "repeats": 2,
        }
        for _ in range(2):
            self.assertEqual(
                self.request(
                    "/api/settings", {"values": values, "failures": [failure]}
                ),
                (200, {}),
            )
        self.assertEqual(self.request("/api/settings"), (200, values))
        for rejected in [{"model:/tmp/foo": "null"}, {"strut.gui.test": "["}]:
            self.assertEqual(
                self.request("/api/settings", {"values": rejected})[0], 400
            )
        self.assertEqual(self.db.get_setting("model:/tmp/foo"), '{"steps":9}')
        reopened = Database(self.path)
        self.assertEqual(reopened.settings(prefix="strut.gui."), values)
        self.assertEqual(reopened.history()["total"], 1)

    def test_cli_and_gui_agree_on_history_and_regression(self):
        for t, status in enumerate(["success", "failed", "success"], 1):
            self.db.record(
                {
                    "kind": "run",
                    "path": "foo.tcl",
                    "startedAt": 1000 * t,
                    "status": status,
                    "message": "failed constraint" if status == "failed" else "",
                }
            )
        code, data = self.request(
            "/api/diagnostics?q=constraint&kind=run&status=regression"
        )
        self.assertEqual(code, 200)
        self.assertEqual(data["total"], 1)
        self.assertTrue(data["items"][0]["resolved"])
        self.assertEqual(self.request("/api/diagnostics?status=bogus")[0], 400)
        args = [
            "strut",
            "diagnostics",
            "--database",
            str(self.path),
            "--json",
            "constraint",
            "--kind",
            "run",
            "--status",
            "regression",
        ]
        with (
            patch.object(sys, "argv", args),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            main()
        self.assertEqual(json.loads(output.getvalue()), data)
        self.assertEqual(
            self.db.summary()["outcomes"],
            [{"kind": "run", "operation": "", "status": "success", "models": 1}],
        )
        self.assertEqual(
            self.db.summary(status="failed")["failures"],
            [{"message": "failed constraint", "models": 1}],
        )
