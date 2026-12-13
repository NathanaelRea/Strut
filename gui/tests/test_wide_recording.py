"""Exercise a native fibre recorder wider than the former GUI ceiling."""

import sys
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import SkipTest, TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solver import requires_solver

from serve import find_strut
from strut_gui.domain import CaptureOption, CaptureRow, CaptureStopped, Log
from strut_gui.engine.strut_cli import ProbeEngine, StrutCLI


@requires_solver
class WideRecordingTest(TestCase):
    def test_native_fibre_history(self):
        try:
            engine = ProbeEngine(StrutCLI(find_strut()))
        except SystemExit as exc:
            raise SkipTest(str(exc))
        root = Path(self.enterContext(TemporaryDirectory()))
        script = root / "wide.tcl"
        script.write_text("""\
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 4 0
fix 1 1 1 1
uniaxialMaterial Elastic 1 200000
section Fiber 1 {
    patch rect 1 128 128 -0.25 -0.15 0.25 0.15
}
geomTransf Linear 1
beamIntegration Lobatto 1 1 3
element forceBeamColumn 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 3 0 0}
constraints Plain
numberer Plain
system BandGeneral
integrator LoadControl 1
algorithm Linear
analysis Static
analyze 1
""")
        output = root / "results"
        output.mkdir()
        events = []
        code = engine.run(
            script,
            output,
            events.append,
            Event(),
            1,
            {"fiberStressStrain": CaptureOption()},
        )
        self.assertEqual(code, 0, [e.text for e in events if isinstance(e, Log)])
        self.assertFalse([e for e in events if isinstance(e, CaptureStopped)])
        rows = [e for e in events if isinstance(e, CaptureRow)]
        # 3 points x 16,384 fibres x 6 native values = 294,912 per step.
        self.assertEqual(len(rows), 3)
        for row in rows:
            values = array("f", row.values)
            if sys.byteorder == "big":
                values.byteswap()
            self.assertEqual(len(values), 2 * 128 * 128)
            for offset in (0, -2):
                self.assertAlmostEqual(values[offset], 20, places=4)
                self.assertAlmostEqual(values[offset + 1], 0.0001)
