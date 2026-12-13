"""Regression tests for invalid numeric results from engine recorders."""

import sys
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.domain import CaptureRow, Frame, Geometry, Model, ModelDetails
from strut_gui.engine.output_files import OutputFiles
from strut_gui.engine.strut_cli import ProbeEngine, _RunReader
from strut_gui.workspace import Run


class NumericResultsTest(TestCase):
    def setUp(self):
        self.geometry = Geometry(2, [1], [0.0, 0.0, 0.0], [], [])

    def test_storey_replay_reuses_offsets_but_reads_each_displacement(self):
        run = Run("story", None, None)
        run.details = SimpleNamespace(
            metadata={"levels": [{"id": "base", "z": 0, "nodes": [[1, 1]]}]},
            nodes={1: {"coords": [0, 0, 0]}},
            elements={},
        )
        run.node_indices = {1: 0}
        plan = run.storey_terms(None, None, None)
        self.assertIs(plan, run.storey_terms(None, None, {"mode": "origin"}))
        for value in [0.5, 1.25]:
            self.assertEqual(
                run.storey_rows(None, [value, 0, 0], plan[1], plan[2])[0][
                    "displacement"
                ][0],
                value,
            )
        self.assertIsNot(plan, run.storey_terms(None, None, {"mode": "centroid"}))
        old = run.storey_terms(None, None, None)
        run.details = SimpleNamespace(metadata={}, nodes={}, elements={})
        self.assertIsNot(old, run.storey_terms(None, None, None))

    def test_member_envelope_is_formed_after_interpolation(self):
        run = Run("crossing", None, None)
        run.details = SimpleNamespace(elements={1: {"length": 10.0}})
        run.member_load_stages = [{"start": 0, "loads": []}]
        run.times = [1.0, 2.0]
        # Equal and opposite shears produce two moment diagrams that
        # cross at zero. The maximum at each end is 5, at midspan it is 0.
        run.fields["memberForce"] = SimpleNamespace(
            entities={
                1: {
                    "width": 6,
                    "components": ["i:N", "i:Vy", "i:Mz", "j:N", "j:Vy", "j:Mz"],
                }
            },
            layout=SimpleNamespace(option=SimpleNamespace(interval=1)),
            count=2,
            step_at=lambda i: i,
            samples_for=lambda *_: [
                (0, 1.0, [0, -1, -5, 0, 1, -5]),
                (1, 2.0, [0, 1, 5, 0, -1, 5]),
            ],
        )
        envelope = run.member_diagram(1, 0, True)
        middle = envelope["stations"].index(5)
        self.assertEqual(envelope["max"][middle][2], 0)
        self.assertEqual(envelope["min"][middle][2], 0)
        self.assertEqual(envelope["maxFrames"][0][2], 0)
        self.assertEqual(envelope["maxFrames"][-1][2], 1)

    def test_invalid_displacement_aborts_before_publishing_frame_or_capture(self):
        events = []
        reader = _RunReader(None, None, None, events.append, False, {})
        reader.geometry = self.geometry
        reader.displacement = True
        reader.frame(b"0.5 0 2")
        self.assertEqual(events[0], Frame(0.5, pack("<3f", 0, 2, 0), (0.0, 0.0, 0.0)))
        self.assertIsInstance(events[1], CaptureRow)

        for row, reason in (
            (b"1 nan 2", "Vector component 1 is non-finite"),
            (b"1 2 inf", "Vector component 2 is non-finite"),
            (b"1 -1e39 2", "Vector component 1 is outside float32 range"),
            (b"inf 0 2", "Non-finite time"),
            (b"1 2", "Vector width does not match geometry"),
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(
                    ValueError, f"Invalid displacement recorder row 2: {reason}"
                ):
                    reader.frame(row)
                self.assertEqual(len(events), 2)
                self.assertEqual((reader.frames, reader.step, reader.time), (1, 1, 0.5))

    def test_inspect_reports_invalid_mode_shape(self):
        model = ModelDetails(self.geometry, {}, {}, {}, {}, {})
        engine = ProbeEngine(
            SimpleNamespace(name="test", binary="test", participation=lambda _: {})
        )

        def execute(script, workdir, emit, *args, **kwargs):
            (workdir / "__gui_mode_1.txt").write_text("1\n0 inf\n")
            emit(Model(self.geometry, details=model))
            return 0

        with (
            patch.object(engine, "_execute", side_effect=execute),
            self.assertRaisesRegex(
                ValueError, "Invalid mode shape 1: Vector component 2 is non-finite"
            ),
        ):
            engine.inspect(Path("model.tcl"), count=1)
        self.assertEqual(model.shapes, {})
        self.assertEqual(model.modes, [])

    def test_output_read_reports_non_finite_selected_values(self):
        outputs = OutputFiles()
        with TemporaryDirectory() as directory:
            workdir = Path(directory)
            path = workdir / "recorder.out"
            for token in ("nan", "inf", "-inf", "1e400"):
                with self.subTest(token=token):
                    path.write_text(f"0 0\n1 {token}\n")
                    with self.assertRaisesRegex(
                        ValueError,
                        r"Output 'recorder.out' has a non-finite value at row 2, column 2",
                    ):
                        outputs.read(workdir, path.name, None, 10)
                    self.assertEqual(
                        outputs.read(workdir, path.name, [0], 10)["rows"],
                        [[0.0], [1.0]],
                    )
