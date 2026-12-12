"""Regression tests for local inspection snapshots without a running server."""

import os
import sys
import unittest
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import Element, Fixity, Geometry, ModelDetails
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI, resolve_tcl, scan_tcl
from strut_gui.workspace import Workspace


class InspectionSnapshots(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XDG_CACHE_HOME": directory,
                    "XDG_STATE_HOME": directory,
                    "LD_PRELOAD": "",
                    "LD_LIBRARY_PATH": "",
                    "LD_AUDIT": "",
                    "TCL_LIBRARY": "",
                    "TCLLIBPATH": "",
                    "PYTHONHOME": "",
                    "PYTHONPATH": "",
                },
            )
        )
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.script = self.inputs / "model.tcl"
        self.script.write_text(
            "model BasicBuilder -ndm 2 -ndf 3\nsource nodes.tcl\nanalyze 1\n"
            "set ignored [clock seconds]\n"
        )
        self.include = self.inputs / "nodes.tcl"
        nested = self.inputs / "nested"
        nested.mkdir()
        self.include.write_text("source nested/points.tcl\n")
        self.points = nested / "points.tcl"
        self.points.write_text("node 1 0 0\n")
        self.binary = self.root / "strut"
        self.binary.write_bytes(b"\x7fELF fixture 1")
        self.binary.chmod(0o700)
        self.model = ModelDetails(
            Geometry(
                2,
                [1],
                [0.0, 0.0, 0.0],
                [Element(4, "truss", [1, 1])],
                [Fixity(1, [1])],
            ),
            {"ndf": 3},
            {1: {"tag": 1, "coords": [0, 0, 0]}},
            {4: {"id": 4, "nodes": [1, 1]}},
            {"sections": [{"tag": "1"}]},
            {"1": {"tag": "1"}},
            {"1": array("d", [0.1, 0.2, 0.3, 1])},
            snapshot="test",
            metadata={"levels": [{"nodes": [[1, 1]]}]},
        )

    def test_legacy_tcl_source_matches_solver_decoding(self):
        workspace, _ = self.open_workspace()
        self.script.write_bytes(b"# caf\xe9\r\n")
        self.assertEqual(workspace.source(str(self.script))["text"], "# café\n")

    def open_workspace(self):
        engine = ProbeEngine(StrutCLI(str(self.binary)))
        workspace = Workspace(
            engine,
            [self.inputs],
            OutputFiles(),
            {".tcl": ("tcl", scan_tcl, resolve_tcl)},
            saved_runs=self.root / "runs",
        )
        self.addCleanup(workspace.close)
        inspect = self.enterContext(
            patch.object(engine, "inspect", return_value=self.model)
        )
        return workspace, inspect

    def test_reuses_snapshot_across_workspace_instances(self):
        first, inspect = self.open_workspace()
        model_id, _ = first.inspect(str(self.script))
        first.inspect(str(self.script))
        inspect.assert_called_once()
        self.assertTrue(first.inspection_cache.path(self.script).is_file())
        first.close()

        second, inspect = self.open_workspace()
        restored_id, restored = second.inspect(str(self.script))
        inspect.assert_not_called()
        self.assertEqual(restored_id, model_id)
        self.assertEqual(restored, self.model)
        self.assertIs(second.model(restored_id), restored)

    def test_invalidates_nested_input_sidecar_and_engine(self):
        first, original = self.open_workspace()
        first.inspect(str(self.script))
        original.assert_called_once()

        original_mtime = self.points.stat()
        self.points.write_text("node 1 1 0\n")
        os.utime(
            self.points, ns=(original_mtime.st_atime_ns, original_mtime.st_mtime_ns)
        )
        second, inspect = self.open_workspace()
        second.inspect(str(self.script))
        inspect.assert_called_once()
        self.script.with_suffix(".strut.json").write_text('{"schema":1}')
        second.inspect(str(self.script))
        self.assertEqual(inspect.call_count, 2)
        self.points.unlink()
        second.inspect(str(self.script))
        self.assertEqual(inspect.call_count, 3)
        self.points.write_text("node 1 1 0\n")

        third, inspect = self.open_workspace()
        third.inspect(str(self.script))
        inspect.assert_called_once()
        self.script.with_suffix(".strut.json").write_text('{"schema":1,"title":"new"}')
        third.inspect(str(self.script))
        self.assertEqual(inspect.call_count, 2)
        self.binary.write_bytes(b"\x7fELF fixture 2")
        third.inspect(str(self.script))
        self.assertEqual(inspect.call_count, 3)

    def test_wheel_engine_tracks_the_native_binary_and_runtime(self):
        venv = self.root / "wheel"
        package = venv / "lib/python3.12/site-packages/strut"
        runtime = package / "lib/tcl9.0"
        runtime.mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        self.binary = venv / "bin/strut"
        self.binary.parent.mkdir()
        interpreter = self.binary.with_name("python")
        interpreter.write_bytes(b"\x7fELF interpreter")
        self.binary.write_text(f"#!{interpreter}\nfrom strut._cli import main\n")
        self.binary.chmod(0o700)
        native = package / "strut"
        native.write_bytes(b"\x7fELF native 1")
        tcl_init = runtime / "init.tcl"
        tcl_init.write_text("# bundled Tcl runtime\n")

        first, inspect = self.open_workspace()
        first.inspect(str(self.script))
        inspect.assert_called_once()
        second, inspect = self.open_workspace()
        second.inspect(str(self.script))
        inspect.assert_not_called()
        native.write_bytes(b"\x7fELF native 2")
        second.inspect(str(self.script))
        inspect.assert_called_once()
        tcl_init.write_text("# replaced Tcl runtime\n")
        second.inspect(str(self.script))
        self.assertEqual(inspect.call_count, 2)

    def test_dynamic_scripts_are_inspected_each_time(self):
        workspace, inspect = self.open_workspace()
        self.script.write_text(
            "model BasicBuilder -ndm 2 -ndf 3\nsource $::env(GEOMETRY)\n"
        )
        workspace.inspect(str(self.script))
        workspace.inspect(str(self.script))
        self.assertEqual(inspect.call_count, 2)
        self.assertFalse(workspace.inspection_cache.path(self.script).exists())

    def test_input_edited_during_inspection_is_not_published(self):
        workspace, inspect = self.open_workspace()

        def edit(*args, **kwargs):
            self.points.write_text("node 1 8 0\n")
            return self.model

        inspect.side_effect = edit
        workspace.inspect(str(self.script))
        self.assertFalse(workspace.inspection_cache.path(self.script).exists())

    def test_truncated_snapshot_falls_back_and_is_replaced(self):
        first, _ = self.open_workspace()
        expected, _ = first.inspect(str(self.script))
        path = first.inspection_cache.path(self.script)
        path.write_bytes(path.read_bytes()[:-9])

        second, inspect = self.open_workspace()
        actual, _ = second.inspect(str(self.script))
        self.assertEqual(actual, expected)
        inspect.assert_called_once()

        third, inspect = self.open_workspace()
        third.inspect(str(self.script))
        inspect.assert_not_called()

    def test_rejects_oversized_snapshot_and_bounds_slots(self):
        workspace, inspect = self.open_workspace()
        with patch("strut_gui.workspace.MAX_COMPRESSED", 8):
            workspace.inspect(str(self.script))
            self.assertFalse(workspace.inspection_cache.path(self.script).exists())

        with patch("strut_gui.workspace.CACHE_SLOTS", 2):
            for index in range(5):
                script = self.inputs / f"copy{index}.tcl"
                script.write_text(self.script.read_text())
                workspace.inspect(str(script))
            self.assertLessEqual(
                len(list(workspace.inspection_cache.directory.glob("*.snapshot"))), 2
            )
        self.assertEqual(inspect.call_count, 6)
