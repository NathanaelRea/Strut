"""Check the installed solver and GUI without the Mojo SDK or frontend tools."""

import argparse
import json
import math
import platform
import re
import subprocess
from contextlib import redirect_stderr
from importlib.metadata import packages_distributions
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import Request, urlopen


def smoke_gui(launcher, *prefix):
    with TemporaryDirectory(prefix="strut-wheel-gui-") as tmp:
        work = Path(tmp)
        model = work / "test frame.tcl"
        model.write_text(
            "model BasicBuilder -ndm 2 -ndf 3\n"
            "node 1 0 0\nnode 2 2 0\nfix 1 1 1 1\n"
            "geomTransf Linear 1\nelement elasticBeamColumn 1 1 2 0.01 2e11 1e-5 1\n"
        )
        python_model = work / "beam.py"
        python_model.write_text(
            "import strut.opensees as ops\n"
            "ops.model('basic', '-ndm', 2, '-ndf', 3)\n"
            "ops.node(1, 0, 0)\nops.node(2, 2, 0)\nops.fix(1, 1, 1, 1)\n"
            "ops.geomTransf('Linear', 1)\n"
            "ops.element('elasticBeamColumn', 1, 1, 2, 0.01, 2e11, 1e-5, 1)\n"
        )
        log = work / "gui.log"
        with (
            log.open("wb") as output,
            subprocess.Popen(
                [
                    launcher,
                    *prefix,
                    "gui",
                    model,
                    "--port",
                    "0",
                    "--database",
                    work / "gui.db",
                    "--saved-runs",
                    work / "runs",
                ],
                cwd=work,
                env={},
                stdout=output,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                deadline = monotonic() + 30
                while process.poll() is None and monotonic() < deadline:
                    match = re.search(
                        r"^http://127\.0\.0\.1:\d+/$", log.read_text(), re.MULTILINE
                    )
                    if match:
                        break
                    sleep(0.05)
                else:
                    raise RuntimeError(
                        f"Installed GUI failed to start:\n{log.read_text()}"
                    )
                url = match[0]
                with urlopen(url, timeout=5) as response:
                    if not re.search(rb'src="(?:\./)?src/main\.js"', response.read()):
                        raise RuntimeError(
                            "Installed GUI did not serve the frontend HTML"
                        )
                with urlopen(url + "src/main.js", timeout=5) as response:
                    if (
                        response.headers.get_content_type()
                        not in {
                            "text/javascript",
                            "application/javascript",
                        }
                        or not response.read()
                    ):
                        raise RuntimeError("Installed GUI did not serve its JavaScript")
                with urlopen(url + "api/meta", timeout=5) as response:
                    meta = json.load(response)
                    if meta["engine"]["name"] != "strut":
                        raise RuntimeError(
                            "Installed GUI did not report the Strut engine"
                        )
                    if meta.get("entry") != str(model):
                        raise RuntimeError("GUI lost its entry script")
                for script in (model, python_model):
                    request = Request(
                        url + "api/models/inspect",
                        data=json.dumps({"path": str(script)}).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urlopen(request, timeout=30) as response:
                        geometry = json.load(response)["geometry"]
                        if (
                            geometry["nodeIds"] != [1, 2]
                            or len(geometry["elements"]) != 1
                        ):
                            raise RuntimeError(f"Unexpected GUI model: {geometry}")
                print("GUI served the frontend and inspected Tcl and Python beams")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path, nargs="?")
    args = parser.parse_args()
    if "mojo" in packages_distributions().get("mojo", []):
        raise RuntimeError("Run the wheel smoke test without the full Mojo SDK")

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
    if args.launcher is not None:
        smoke_gui(args.launcher.absolute())


if __name__ == "__main__":
    main()
