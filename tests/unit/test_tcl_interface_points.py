import subprocess

import pytest
from pathlib import Path

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "mode", ["-gPenalty", "-gLagrange", "-lagrange", "-ElastoPlastic", "plastic J2"]
)
def test_tcl_interface_load_transfer(tmp_path, mode):
    script = tmp_path / "interface.tcl"
    source = """\
if {[info commands generateInterfacePoints] ne ""} {error "interface command registered before model"}
model basic -ndm 3 -ndf 3
nDMaterial ElasticIsotropic 1 300 .25
node 1 0 0 0
node 2 2 0 0
node 3 2 2 0
node 4 0 2 0
node 5 0 0 2
node 6 2 0 2
node 7 2 2 2
node 8 0 2 2
element stdBrick 1 1 2 3 4 5 6 7 8 1
foreach n {1 2 3 4 5 6 7 8} {fix $n 1 1 1}
model basic -ndm 3 -ndf 6
node 10 .2 1 1
node 11 1.8 1 1
fix 10 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
element elasticBeamColumn 2 10 11 2 300 100 .3 .3 .3 1
set tag [generateInterfacePoints -crdTransf 1 -beamEle 2 -solidEle 1 -nL 2 -nP 4 -radius .1 \
    -startTag 10 -gPenalty -penaltyParam 1000]
if {$tag ne "        18" || [string trim [getEleTags]] ne "1 2 18"
    || [eleType 18] ne "EmbeddedBeamInterfaceP"
    || [string trim [eleNodes 18]] ne "1 2 3 4 5 6 7 8 10 11"} {
    error "incorrect embedded interface topology"
}
timeSeries Linear 1
pattern Plain 1 1 {load 11 1 2 3 0 0 0}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-9 10
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "interface analysis failed"}
if {abs([nodeDisp 11 1] - .001398601398601394) > 1e-10
    || abs([nodeDisp 11 3] - .003933830766060406) > 1e-10} {
    error "incorrect interface beam displacement"
}
set force [eleForce 18]
if {[llength $force] != 36 || abs([lindex $force 0] + .7223829851916159) > 1e-8
    || abs([lindex $force 32] - 3.0611772303564804) > 1e-8} {
    error "incorrect interface load transfer"
}
"""
    if mode in ["-gLagrange", "-lagrange"]:
        source = (
            source.replace("-gPenalty -penaltyParam 1000", mode)
            .replace("foreach n {1 2 3 4 5 6 7 8}", "foreach n {1 4 5 8}")
            .replace("EmbeddedBeamInterfaceP", "EmbeddedBeamInterfaceL")
            .replace('"1 2 3 4 5 6 7 8 10 11"', '"1 2 3 4 5 6 7 8 10 11 12 13"')
            .replace(".001398601398601394", "0")
            .replace(".003933830766060406", "0")
            .replace("[llength $force] != 36", "[llength $force] != 48")
            .replace(
                "[lindex $force 0] + .7223829851916159",
                "[lindex $force 0] - 2.2123893805306865",
            )
            .replace(
                "[lindex $force 32] - 3.0611772303564804", "[lindex $force 32] - 3"
            )
            .replace(
                "set force [eleForce 18]",
                """if {[string trim [getNodeTags]] ne "1 2 3 4 5 6 7 8 10 11 12 13"} {
    error "incorrect multiplier nodes"
}
set force [eleForce 18]
foreach f [lrange $force 36 47] {
    if {$f != 0} {error "multiplier row has a resisting force"}
}""",
            )
        )
    elif mode in ["-ElastoPlastic", "plastic J2"]:
        material = 1 if mode == "-ElastoPlastic" else 2
        disp_x, disp_z, force_x, force_z = (
            (
                0.00102419316432883,
                0.00604665862380383,
                -0.07729524054874051,
                2.9669434015718235,
            )
            if material == 1
            else (
                0.00511533468460368,
                0.02094073849594137,
                -0.01363037916355114,
                5.527739835636719,
            )
        )
        source = (
            source.replace(
                "-gPenalty -penaltyParam 1000", f"-ElastoPlastic -mat {material}"
            )
            .replace("foreach n {1 2 3 4 5 6 7 8}", "foreach n {1 4 5 8}")
            .replace("EmbeddedBeamInterfaceP", "EmbeddedEPBeamInterface")
            .replace(".001398601398601394", str(disp_x))
            .replace(".003933830766060406", str(disp_z))
            .replace("+ .7223829851916159", f"- ({force_x})")
            .replace("3.0611772303564804", str(force_z))
        )
        if material == 2:
            source = source.replace(
                "nDMaterial ElasticIsotropic 1 300 .25",
                "nDMaterial ElasticIsotropic 1 300 .25\nnDMaterial J2Plasticity 2 200 120 .1 .15 20 1",
            ).replace("[analyze 1]", "[analyze 2]")
    script.write_text(source, encoding="utf-8")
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
