"""Compare analysis reconfiguration in the two batch Tcl front ends."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import ROOT, assert_case_input_matches
from solver_runner import find_solver


@pytest.mark.parametrize(
    "continuation",
    [
        "analyze 2",
        "integrator LoadControl 0.125\nanalyze 2",
        "integrator LoadControl 0.125 7\nanalyze 2",
        "mass 2 1 2 3\nanalyze 2",
        "region 2 -ele 1\nrecorder Node -file region.out -region 2 -dof 2 disp\nanalyze 2",
        "set out [open steps.txt w]\nputs $out 2\nclose $out\n"
        "set input [open STEPS.TXT]\nset steps [read -nonewline $input]\nclose $input\n"
        "analyze $steps",
        "remove loadPattern 1\npattern Plain 1 1 {load 2 0 -2 0}\nanalyze 2",
        "algorithm ModifiedNewton\nanalyze 2",
        "algorithm NewtonHallM .15 -exp .25\nanalyze 2",
        "algorithm SecantNewton -initial -iterate current -cutOut 1.15 .15\nanalyze 2",
        "algorithm Broyden 8\nanalyze 2",
        "analysis Static # trailing comment\nanalyze 2",
        "recorder Node -file late.out -node 2 -dof 2 disp\nrecord\nanalyze 2",
        "set value [nodeDisp 2 2]\nanalyze 2",
        "integrator DisplacementControl 2 2 .125\nset u 0\nwhile {$u < .25} {\n"
        "    analyze 1\n    set u [nodeDisp 2 2]\n}",
        "test NormDispIncr 1e-8 15\nanalyze 2",
        "setTime 3.25\nanalyze 2",
        "InitialStateAnalysis on\nanalyze 2\nInitialStateAnalysis off\nanalyze 2",
        "initialize\nanalyze 2",
        "updateMaterialStage -material 999 -stage 1\nanalyze 2",
        "pset steps 3\nanalyze [pset steps]",
        "set r [recorder Node -file gone.out -node 2 -dof 2 disp]\n"
        "recorder Node -file keep.out -node 2 -dof 2 disp\nremove recorder $r\nanalyze 2",
        "recorder Node -file keep.out -node 2 -dof 2 disp\nanalyze 2\n"
        "remove recorders\nanalyze 2",
        "rayleigh .1 0 0 0\nanalyze 2",
        "timeSeries Linear 2\npattern Plain 2 2 {load 2 1 0 0}\nanalyze 2",
        "loadConst -time 0\nanalyze 2",
        "system ProfileSPD\nnumberer RCM\nanalyze 2",
        "constraints Penalty 1e12 1e12\nanalyze 2",
        "wipeAnalysis",
        "wipeAnalysis\nanalysis Static\nintegrator LoadControl 0.125\nanalyze 2",
    ],
)
def test_analysis_configuration_without_load_const(tmp_path, continuation):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 0.5 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 -1 0}
integrator LoadControl 0.25
analysis Static
analyze 1
"""
        + continuation
        + "\n"
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_sourced_step_retry(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text("source child.tcl\n")
    (tmp_path / "child.tcl").write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 0.5 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 -1 0}
integrator LoadControl .25
test NormDispIncr 1e-12 5
analysis Static
set ok [analyze 1]
if {$ok != 0} {
    algorithm ModifiedNewton
    test NormDispIncr 1e-10 15
    set ok [analyze 1]
    if {$ok != 0} {
        algorithm NewtonLineSearch
        set ok [analyze 1]
    }
}
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "commands",
    [
        "eigen 1",
        "eigen -standard 1",
        "set value [eigen -fullGenLapack -findLargest 1]\n"
        "pattern Plain 1 1 {load 2 0 $value 0}\n"
        "integrator LoadControl .25\nanalysis Static\nanalyze 1",
        "set value [eigen 1]\npattern Plain 1 1 {load 2 0 $value 0}\n"
        "integrator LoadControl .25\nanalysis Static\nanalyze 1",
        "pattern Plain 1 1 {load 2 0 -1 0}\nintegrator LoadControl .25\n"
        "analysis Static\nanalyze 1\neigen -standard 1",
        "eigen 1\nmodalDamping 0.02\nanalyze 2 .1",
        "eigen 1\nmodalDamping 0.02 0.03\nanalyze 2 .1",
    ],
)
def test_batch_eigen(tmp_path, commands):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
mass 2 1 2 0
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 0.5 1
timeSeries Linear 1
"""
        + commands
        + "\n"
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)
