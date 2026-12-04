import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_tcl_cutsets_and_correlation_structures(tmp_path):
    script = tmp_path / "reliability.tcl"
    script.write_text(
        """proc report {key value} {puts stderr "RESULT $key=$value"}
model basic -ndm 2 -ndf 2
reliability
performanceFunction 5 {2.5}
performanceFunction 3 {-0.5}
cutset 12 5 -3 5
cutset 2 3
cutset -7 -3
cutset 400 5
cutset 9
report tags [getCutsetTags]
report components [getCutsetComponents 12]
report empty [getCutsetComponents 9]
report duplicate [catch {cutset 12 3}]
report unknownLSF [catch {cutset 6 -90}]
remove cutset 12
report removed [catch {getCutsetComponents 12}]
cutset 12 -5
report readded [getCutsetComponents 12]
wipe
report modelWipe [getCutsetTags]
model basic -ndm 2 -ndf 2
randomVariable 4 normal -mean 1 -stdv 1
randomVariable 2 uniform -parameters 0 4
randomVariable 3 lognormal -mean 2 -stdv 0.5
correlateGroup 2 4 0.123456789
puts stderr "BEGIN RELIABILITY"
printReliability
printReliability ignored
puts stderr "END RELIABILITY"
wipeReliability
report unregistered [info commands getCutsetTags]
foreach structure {group homogeneous1 homogeneous2 homogeneous3 homogeneous4 vectorProduct} {
    reliability
    report fresh [getCutsetTags]
    for {set i 1} {$i <= 3} {incr i} {
        randomVariable $i normal -mean 0 -stdv 1
    }
    if {$structure eq "group"} {
        correlateGroup 1 3 0.123456789
    } elseif {$structure eq "vectorProduct"} {
        report vectorProduct [catch {correlationStructure vectorProduct 1 3 2.5}]
        wipeReliability
        continue
    } else {
        correlationStructure $structure 1 3 2.5
    }
    probabilityTransformation Nataf
    report $structure [transformUtoX {1.0 -0.25 0.5}]
    wipeReliability
}
"""
    )

    def run(command, directory):
        directory.mkdir()
        (directory / "correlationVector.txt").write_text("0.1 0.2 0.3\n")
        process = subprocess.run(
            command, cwd=directory, check=True, text=True, capture_output=True
        )
        stderr = process.stderr
        results = dict(
            line.removeprefix("RESULT ").split("=", 1)
            for line in stderr.splitlines()
            if line.startswith("RESULT ")
        )
        report = stderr.split("BEGIN RELIABILITY\n")[1].split("END RELIABILITY\n")[0]
        return results, report

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected, expected_report = run([pinned, script], tmp_path / "pinned")
    assert expected["tags"] == "-7 400 2 9 12 "
    assert expected["components"] == "5 -3 5 "
    assert expected["modelWipe"] == expected["tags"]
    assert expected["vectorProduct"] == "1"
    assert expected["group"] == "1.000000 -0.124627 0.589367 "
    assert "\tcorrelation: 0.12346\n" in expected_report
    actual, actual_report = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "live",
        ],
        tmp_path / "native",
    )
    assert actual == expected
    assert actual_report == expected_report
