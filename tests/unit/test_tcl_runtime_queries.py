import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_tcl_runtime_queries(tmp_path):
    script = tmp_path / "queries.tcl"
    script.write_text(
        """proc report {key value} {oldputs "$key=$value"}
proc psetLocal {} {
    pset label {in a Tcl procedure}
    return [pset label]
}
report videoMissingFile [catch {video -window frame -file nonexistent}]
report videoNoWindow [catch {video -image image -offset offset}]
report videoTrailing [catch {video -window title -file image -ignored}]
report videoBadFlag [list [catch {video -window frame -invalid path} reason] $reason]
report videoShort [list [catch {video -file missing} reason] $reason]
report importCommand [info commands import]
report pset [psetLocal]
report psetGlobal [info exists label]
report sensitivityIntegrator [sensitivityIntegrator arbitrary -option 42]
report noTest [catch {testIter}]
report beforeModel [findNodeWithID 0]
model basic -ndm 2 -ndf 2
node 7 0.0 0.0
node 2 4.0 0.0
node 8 9.0 0.0
fix 7 1 1
fix 2 0 1
fix 8 0 1
equalDOF 2 8 1
uniaxialMaterial Elastic 1 100
element truss 1 7 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 4 0}
constraints Transformation
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1.0
analysis Static
report beforeAnalyze [findNodeWithID 0]
report analyzed [analyze 1]
report iterations [testIter]
report fixed [findNodeWithID -1]
report retained [findNodeWithID 0 ignored]
report absent [findNodeWithID 2]
reliability
randomVariable 2 normal -mean 3 -stdv 2
report firstPdf [getPDF 2 3]
report normalPdf [getStdNormalPDF 0.25]
report normalCdf [getStdNormalCDF 0.25]
report normalQuantile [getStdNormalInverseCDF 0.25]
wipeReliability
report normalGone [info commands getStdNormalCDF]
wipe
report afterWipe [findNodeWithID 0]
"""
    )

    def run(command):
        result = subprocess.run(
            command, cwd=tmp_path, check=True, text=True, capture_output=True
        )
        return dict(line.split("=", 1) for line in result.stdout.splitlines())

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected = run([pinned, script])
    assert expected["fixed"] == "2 7 8 "
    assert expected["retained"] == "2 8 "
    assert expected["beforeAnalyze"] == ""
    assert expected["afterWipe"] == ""
    assert expected["pset"] == "in a Tcl procedure"
    assert expected["psetGlobal"] == "0"
    assert float(expected["normalPdf"]) == pytest.approx(0.19333405840142462)
    actual = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "live",
        ]
    )
    for key in ("firstPdf", "normalPdf", "normalCdf", "normalQuantile"):
        assert float(actual.pop(key)) == pytest.approx(
            float(expected.pop(key)), abs=1e-14
        )
    assert actual == expected


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_import_loads_tcl_extension(tmp_path, mode):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("C compiler unavailable")
    source = tmp_path / "check.c"
    source.write_text("int Check_Init(void *interp) { return 0; }\n")
    library = tmp_path / "libcheck.so"
    subprocess.run([compiler, "-shared", "-fPIC", source, "-o", library], check=True)
    script = tmp_path / "plugin.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 2
import [file join [file dirname [info script]] libcheck.so] Check
if {[lindex [lindex [info loaded] 0] 1] ne "Check"} {error "Tcl extension missing"}
node 1 0 0
node 2 1 0
uniaxialMaterial Elastic 1 10
element truss 1 1 2 1 1
fix 1 1 1
fix 2 0 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
""")
    subprocess.run([opensees_executable(), script], cwd=tmp_path, check=True)
    command = [find_solver(ROOT), mode, script, "--output", tmp_path / "out"]
    if mode == "--interactive-tcl":
        command.extend(["--replay-mode", "live"])
    subprocess.run(command, cwd=tmp_path, check=True)
