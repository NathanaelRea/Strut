import json
import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_model_print_geometry_and_units(tmp_path, mode):
    script = tmp_path / "model.tcl"
    script.write_text(
        """wipe
model basic -ndm 2 -ndf 2
node 7 0 0
node 2 4 0 -mass 2 1
uniaxialMaterial Elastic 9 1000
element truss 20 7 2 3 9
defaultUnits -force kN -length m -time sec
print -JSON -file model.json
printModel selected.out node 2
printModel -file selected.out -ele -flag 1 20
wipe
printModel -JSON empty.json
"""
    )

    def run(command, folder):
        folder.mkdir()
        (folder / "model.json").write_text("obsolete\n")
        subprocess.run(command, cwd=folder, check=True)
        return (
            json.loads((folder / "model.json").read_text())["StructuralAnalysisModel"],
            (folder / "selected.out").read_text(),
            json.loads((folder / "empty.json").read_text())["StructuralAnalysisModel"],
        )

    expected = run([opensees_executable(), script], tmp_path / "pinned")
    assert expected[0]["geometry"]["nodes"][0]["mass"] == [2, 1]
    assert expected[1].endswith("20  0  0\n")
    assert expected[2]["units"]["force"] == "kN"
    assert expected[2]["geometry"] == {"nodes": [], "elements": []}
    command = [find_solver(ROOT), mode, script, "--output", tmp_path / "solver-output"]
    if mode == "--interactive-tcl":
        command.extend(["--replay-mode", "live"])
    assert run(command, tmp_path / "native") == expected
