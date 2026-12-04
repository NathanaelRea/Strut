import subprocess
from pathlib import Path

import openseespy.opensees as pinned
import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["python", "--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize("condition", range(1, 6))
def test_foundation_generated_model(tmp_path, monkeypatch, condition, mode):
    import strut.opensees as native

    monkeypatch.chdir(tmp_path)
    soil = ("1 20 0" if condition % 2 else "2 3 32") + " 18 10000 .3 .2 .1"
    if condition == 1:
        soil = soil.replace(" 18 ", "\n18 ")
    source = tmp_path / "footing.dat"
    source.write_text(
        "# soil and footing model\n"
        + "SoilProp "
        + soil
        + "\n"
        + ("CapSoil 9000 800 3000 100000 70000\n" if condition == 3 else "")
        + "FootProp 8 3 1.2 1 30000000 600 2\nMeshProp 2 .2 .1\n"
    )
    output = tmp_path / "Foundation_7.tcl"
    pinned.ShallowFoundationGen(7, 91, str(source), condition)
    expected = output.read_bytes()
    output.unlink()
    if mode == "python":
        native.ShallowFoundationGen(7, 91, str(source), condition)
    else:
        script = tmp_path / "run.tcl"
        script.write_text(
            f"model basic -ndm 2 -ndf 3\nShallowFoundationGen 7 91 {{{source}}} {condition}\n"
        )
        subprocess.run(
            [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
        )
    assert output.read_bytes() == expected
