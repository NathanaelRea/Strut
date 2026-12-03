"""Exercise both elastic plane-stress laws under uniform membrane traction."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("material", "properties", "extension", "transverse_stress"),
    [
        ("ElasticPlaneStress", (300.0, 0.2, 2.0), 0.096, 6.0),
        (
            "ElasticOrthotropicPlaneStress",
            (300.0, 400.0, 0.2, 0.23, 100.0, 2.0),
            0.0954,
            8.0,
        ),
    ],
)
def test_elastic_plane_stress_membrane(
    tmp_path, material, properties, extension, transverse_stress
):
    entry = tmp_path / "membrane.tcl"
    output = tmp_path / "output"
    material_args = " ".join(map(str, properties))
    entry.write_text(
        f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 0 1
fix 3 0 1
fix 4 1 1
nDMaterial {material} 1 {material_args}
element quad 1 1 2 3 4 0.1 PlaneStress 1
timeSeries Linear 1
pattern Plain 1 1 {{
    load 2 1.5 0
    load 3 1.5 0
}}
recorder Node -file displacement.out -precision 16 -node 2 -dof 1 disp
recorder Element -file stress.out -precision 16 -ele 1 material 1 stress
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
wipe
"""
    )
    subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--output",
            output,
            "--backend",
            "cpu",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    displacement = float((output / "displacement_node2.out").read_text())
    stress = list(map(float, (output / "stress_ele1.out").read_text().split()))
    assert displacement == pytest.approx(extension, abs=1e-12)
    assert stress == pytest.approx([30.0, transverse_stress, 0.0], abs=1e-10)
