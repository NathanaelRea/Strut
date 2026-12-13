"""Exercise the local GUI's request boundary without running user scripts."""

import json
import sys
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.http_api import make_server


class LocalRequests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = Mock()
        cls.server = make_server(cls.workspace, Path(__file__).parent, 0)
        cls.host = f"127.0.0.1:{cls.server.server_port}"
        thread = Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.workspace.reset_mock()

    def request(self, method, path, headers=(), body=b"{}"):
        connection = HTTPConnection(self.host, timeout=5)
        self.addCleanup(connection.close)
        connection.putrequest(method, path, skip_host=True)
        for name, value in headers:
            connection.putheader(name, value)
        connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_rejects_foreign_missing_or_ambiguous_authority(self):
        host = ("Host", self.host)
        origin = ("Origin", f"http://{self.host}")
        for headers in [
            [],
            [("Host", "other.invalid")],
            [("Host", "127.0.0.1:0")],
            [host, host],
            [host, origin, origin],
            [host, ("Origin", "null")],
            [host, ("Origin", "https://other.invalid")],
            [host, ("Origin", f"http://localhost:{self.server.server_port}")],
        ]:
            with self.subTest(headers=headers):
                self.assertEqual(self.request("GET", "/api/meta", headers)[0], 403)
        self.workspace.meta.assert_not_called()

    def test_rejects_mutations_before_dispatch(self):
        host = ("Host", self.host)
        media = ("Content-Type", "application/json")
        for method, path in [
            ("POST", "/api/runs"),
            ("POST", "/api/runs/1/cancel"),
            ("POST", "/api/runs/1/pause"),
            ("POST", "/api/runs/1/resume"),
            ("POST", "/api/runs/1/delete"),
            ("PUT", "/api/scripts/source"),
        ]:
            for headers, expected in [
                ([host], 415),
                ([host, ("Content-Type", "text/plain")], 415),
                ([host, media, media], 415),
                ([host, media, ("Origin", "https://other.invalid")], 403),
            ]:
                with self.subTest(path=path, headers=headers):
                    self.assertEqual(self.request(method, path, headers)[0], expected)
        self.assertFalse(self.workspace.mock_calls)

    def test_local_clients_and_same_origin_mutations(self):
        self.workspace.meta.return_value = {"engine": "fake"}
        self.workspace.start.return_value = "run-1"
        for host in [self.host, f"localhost:{self.server.server_port}"]:
            with self.subTest(host=host):
                headers = [("Host", host)]
                self.assertEqual(
                    self.request("GET", "/api/meta", headers), (200, {"engine": "fake"})
                )
                headers.extend(
                    [
                        ("Origin", f"http://{host}"),
                        ("Content-Type", "application/json; charset=utf-8"),
                    ]
                )
                self.assertEqual(
                    self.request("POST", "/api/runs", headers, b'{"path":"a.tcl"}'),
                    (200, {"runId": "run-1"}),
                )

    def test_pause_and_resume_dispatch(self):
        headers = [("Host", self.host), ("Content-Type", "application/json")]
        for resource, paused in [("pause", True), ("resume", False)]:
            with self.subTest(resource=resource):
                self.assertEqual(
                    self.request("POST", f"/api/runs/1/{resource}", headers),
                    (200, {}),
                )
                self.workspace.run.assert_called_with("1")
                self.workspace.run.return_value.request_pause.assert_called_with(paused)
