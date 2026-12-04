from pathlib import Path
import subprocess

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "Py": """
py1 0 -2 17 19 1 1.2 24 32 .020 .025 .05 .09 .10 .20
py2 -2 -4 19 20 1.2 1.2 30 34 .08 .11 .20 .23
py3 -4 -6 20 21 1.2 1.3 32 36 .1 .2 .7 .4 .12 .14 .23 .30
py4 -6 -8 21 22 2 120 180 .008 .010 .15 .20 .21 .28
mp 0 -4 1.1 1.25
mp -4 -8 1.4 1.6
""",
    "Tz": """
tz1 0 -2 17 19 3.14 3.4 20 28 .07 .09
tz2 -2 -4 19 20 3.4 3.8 25 29 .09 .13
tz3 -4 -6 20 21 3.8 4.1 29 33 .1 .2 .7 .4 .13 .16
tz4 -6 -8 21 22 2 95 150 .005 .008 .16 .20
mt 0 -4 1.1 1.25
mt -4 -8 1.4 1.6
""",
}


def _commands(path):
    return [
        line.split()
        for line in path.read_text().splitlines()
        if line.startswith(("uniaxialMaterial ", "load ", "sp "))
    ]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_pile_soil_generation(tmp_path, mode):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    (tmp_path / "nodes.tcl").write_text(
        "".join(
            f"node {i} 0 {depth}\nnode {10 + i} 0 {depth}\n"
            for i, depth in enumerate((0, -1, -3, -5, -7, -8), 1)
        )
    )
    (tmp_path / "pile.tcl").write_text(
        "".join(
            f"element elasticBeamColumn {i} {i} {i + 1} 1 1000 1 1\n"
            for i in range(1, 6)
        )
    )
    for prefix, profile in PROFILES.items():
        (tmp_path / f"{prefix}.txt").write_text(
            profile.strip() + "\nload 0 -3 10 5\nload -3 -8 5 -2\nsp -1 -7 .1 .4\n"
        )
        (tmp_path / f"{prefix}-springs.tcl").write_text(
            "".join(
                f"element zeroLength {i} {i} {10 + i} -mat {20 + i} -dir 1\n"
                for i in range(1, 7)
            )
        )

    script = tmp_path / "generate.tcl"
    script.write_text(
        "model BasicBuilder -ndm 2 -ndf 3\n"
        + "".join(
            f"{prefix}Simple1Gen {prefix}.txt nodes.tcl {prefix}-springs.tcl pile.tcl "
            f"{prefix}-materials.tcl {prefix}-pattern.tcl\n"
            f"{prefix}Simple1Gen {prefix}.txt nodes.tcl {prefix}-springs.tcl pile.tcl "
            f"{prefix}-five-args.tcl\n"
            for prefix in PROFILES
        )
    )

    def run(command):
        subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
        result = {}
        for prefix in PROFILES:
            for variant in ("materials", "pattern", "five-args"):
                path = tmp_path / f"{prefix}-{variant}.tcl"
                result[prefix, variant] = _commands(path)
                path.unlink()
        return result

    expected = run([pinned, script])
    for prefix in PROFILES:
        assert expected[prefix, "materials"] == expected[prefix, "five-args"]
        assert len(expected[prefix, "materials"]) == 6
        assert {row[0] for row in expected[prefix, "pattern"]} == {"load", "sp"}
    command = [find_solver(ROOT), mode, script, "--output", tmp_path / "native"]
    if mode == "--interactive-tcl":
        command.extend(["--replay-mode", "live"])
    assert run(command) == expected
