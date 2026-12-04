"""Check that the installed CPU wheel can solve a model without Mojo installed."""

import math
import platform
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO


def main():
    if find_spec("mojo") is not None:
        raise RuntimeError("Run the wheel smoke test in an environment without Mojo")

    import strut.opensees as ops

    length, young, inertia, load = 2.0, 200e9, 1e-5, -1000.0
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, length, 0.0)
    ops.fix(1, 1, 1, 1)
    ops.geomTransf("Linear", 1)
    ops.element("elasticBeamColumn", 1, 1, 2, 0.01, young, inertia, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, load, 0.0)
    ops.constraints("Plain")
    ops.numberer("AMD")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    result = ops.analyze(1)
    if result != 0:
        raise RuntimeError(f"Static analysis failed with code {result}")

    displacement = ops.nodeDisp(2, 2)
    expected = load * length**3 / (3 * young * inertia)
    if not math.isclose(displacement, expected, rel_tol=1e-9):
        raise RuntimeError(f"Tip displacement {displacement} did not match {expected}")
    print(
        f"CPython {platform.python_version()}: nodeDisp(2, 2) = {displacement:.12g} m"
    )

    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)

    def hinge(tag, stiffness):
        ops.section(
            "ASDCoupledHinge3D",
            tag,
            800,
            900,
            1000,
            11000,
            "-initialFlexuralStiffness",
            stiffness,
            420,
            "-simpleStrengthDomain",
            -90,
            82,
            13,
            8,
            -8,
            "-thetaP",
            0.047,
            0.072,
            "-thetaPC",
            0.18,
            0.15,
        )

    hinge(1, 600)
    with redirect_stderr(StringIO()) as stderr:
        try:
            hinge(2, "600+abs(__N__)")
        except ops.OpenSeesError:
            diagnostic = stderr.getvalue().strip()
        else:
            raise RuntimeError(
                "Expected a clear error for a hinge expression in Python"
            )
    if "expressions require the Tcl CLI" not in diagnostic:
        raise RuntimeError(f"Unexpected hinge diagnostic: {diagnostic}")
    print(diagnostic)


if __name__ == "__main__":
    main()
