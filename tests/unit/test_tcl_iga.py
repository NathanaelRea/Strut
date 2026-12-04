import subprocess
from pathlib import Path

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_tcl_iga_loaded_plane_stress_patch(tmp_path):
    script = tmp_path / "iga.tcl"
    script.write_text(
        """\
if {[info commands IGA] ne ""} {error "IGA registered before model"}
model basic -ndm 3 -ndf 3
nDMaterial ElasticIsotropic 10 300 0.2 2
nDMaterial PlaneStress 1 10
set args {1 10 2 2 3 3 -type KLShell -nonLinearGeometry 0 -planeStressMatTags 1
    -gFact 0 0 0 -theta 0 -thickness 0.1 -uKnot 0 0 0 1 1 1 -vKnot 0 0 0 1 1 1}
set coords {}
foreach y {0 0.5 1} {
    foreach x {0 0.5 1} {lappend coords $x $y 0 1}
}
if {[IGA SurfacePatch {*}$args -controlPts {*}$coords] ne "" || [llength [getEleTags]] != 0} {
    error "unexpected domain from Tcl SurfacePatch subcommand"
}
set status [catch {IGA Patch {*}$args -controlPts {*}$coords} message]
if {$status != 0 || $message ne {expected floating-point number but got "-controlPts"}} {
    error "unexpected IGA patch result: $status $message"
}
if {[string trim [getNodeTags]] ne "10 11 12 13 14 15 16 17 18"
    || [string trim [getEleTags]] ne "1 2"
    || [string trim [getEleClassTags]] ne "1 253"
    || [eleType 1] ne "IGASurfacePatch" || [llength [eleNodes 1]] != 0
    || [eleType 2] ne "IGAKLShell" || [string trim [eleNodes 2]] ne [string trim [getNodeTags]]} {
    error "incorrect IGA topology"
}
set order [eleResponse 1 IGAOrder]
if {[llength $order] != 2 || [lindex $order 0] != 2 || [lindex $order 1] != 2} {
    error "incorrect IGA order"
}
foreach n [getNodeTags] {fix $n [expr {[nodeCoord $n 1] == 0}] 1 1}
timeSeries Linear 1
pattern Plain 1 1 {
    foreach n {12 15 18} {load $n 1 0 0}
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "IGA patch did not solve"}
if {abs([nodeDisp 12 1] - 0.09599999778190377) > 1e-8} {
    error "incorrect IGA patch displacement"
}
set force [eleForce 2]
if {[llength $force] != 27 || abs([lindex $force 6] - 1.2012159978120693) > 1e-7} {
    error "incorrect IGA patch force"
}
wipe
if {[llength [getEleTags]] != 0 || [llength [getNodeTags]] != 0} {
    error "IGA tags persist after wipe"
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ],
        check=True,
    )
