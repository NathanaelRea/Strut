import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.mojo_target import MOJO_FP_MODE_ARGS, mojo_include_args

ROOT = Path(__file__).resolve().parents[2]
TRUSS = """model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100.0
element truss 1 1 2 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 20.0 0.0 }
recorder Node -file disp.out -time -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
"""
LOOP = """for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} { error "analysis failed" }
    if {[nodeDisp 2 1] <= 0.0} { error "missing displacement" }
    eleResponse 1 axialForce
}
"""
BEAM = """\
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 0.0 -20.0 0.0 }
recorder Node -file disp.out -time -node 2 -dof 2 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} { error "beam analysis failed" }
    if {[nodeDisp 2 2] >= 0.0} { error "missing beam displacement" }
    eleResponse 1 basicDeformation
    eleResponse 1 localForce
}
"""
FALLBACK = """test NormDispIncr 1e-12 1
if {[analyze 1] != 0} {
    algorithm Newton
    test NormDispIncr 1e-12 5
    if {[analyze 1] != 0} { error "retry failed" }
}
nodeDisp 2 1
eleResponse 1 axialForce
getTime
"""


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    path = tmp_path_factory.mktemp("native_tcl_session_driver") / "driver"
    lib = Path(sys.base_prefix) / "lib"
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "build",
            *MOJO_FP_MODE_ARGS,
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            "-D",
            f"STRUT_TCL_LIBRARY={lib / 'tcl9.0'}",
            *mojo_include_args(),
            "-Xlinker",
            str(lib / "libtcl9.0.so"),
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            str(lib),
            "tests/mojo/test_tcl_session_driver.mojo",
            "-o",
            str(path),
        ],
        cwd=ROOT,
        check=True,
    )
    return path


@pytest.mark.parametrize(
    "script",
    [
        TRUSS + LOOP,
        BEAM,
        TRUSS + FALLBACK,
        "wipe\n" + TRUSS + LOOP + "wipe\n" + TRUSS.replace("20.0", "10.0") + LOOP,
    ],
    ids=["truss-loop", "beam-loop", "failed-step-retry", "wipe-rebuild"],
)
def test_native_interactive_tcl_matches_python(driver, tmp_path, script):
    source_dir = tmp_path / "script"
    source_dir.mkdir()
    source = source_dir / "case.tcl"
    source.write_text(script)
    native = tmp_path / "native"
    oracle = tmp_path / "oracle"
    subprocess.run([driver, source, native, "live"], check=True)
    subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/run_strut_case.py",
            "--interactive-tcl",
            source,
            "--replay-mode",
            "live",
            "--output",
            oracle,
        ],
        cwd=ROOT,
        env={**os.environ, "STRUT_TCL_SESSION": "required"},
        check=True,
    )
    expected = json.loads((oracle / ".direct_tcl_recorders.json").read_text())
    actual = json.loads((native / ".direct_tcl_recorders.json").read_text())
    assert actual == expected
    for name in expected:
        assert (native / name).read_bytes() == (oracle / name).read_bytes(), name


def test_unported_replay_falls_back(driver, tmp_path):
    proc = subprocess.run(
        [driver, tmp_path / "unused.tcl", tmp_path / "output", "domains"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert proc.stdout == "unsupported: replay mode domains\n"


def test_unported_elastic_beam_section_response_falls_back(driver, tmp_path):
    source = tmp_path / "beam.tcl"
    source.write_text(BEAM + "\neleResponse 1 section 1 force\n")
    run = subprocess.run(
        [driver, source, tmp_path / "output", "live"], capture_output=True, text=True
    )
    assert run.returncode == 78
    assert run.stdout == (
        "unsupported: eleResponse: unsupported eleResponse section for elasticBeamColumn2d\n"
    )
