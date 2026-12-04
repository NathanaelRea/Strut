import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_default_units(tmp_path, mode):
    script = tmp_path / "units.tcl"
    script.write_text("""proc units {file} {
    set result [defaultUnits -FORCE kN -Length mm -Time msec -Temp C]
    set out [open $file w]
    puts $out $result
    foreach key {lb lbf kip N kN Newton kNewton MN kgf tonf in inch ft mm cm m meter sec msec g kg Mg slug Pa kPa MPa psi ksi psf ksf pcf in2 ft2 mm2 cm2 m2 in4 ft4 mm4 cm4 m4 pi PI} {
        puts $out "$key [set $key]"
    }
    close $out
}
units units.out
if {[info exists ::PI]} {error "defaultUnits set a global in a local scope"}
""")
    subprocess.run([opensees_executable(), script], cwd=tmp_path, check=True)
    expected = (tmp_path / "units.out").read_bytes()
    (tmp_path / "units.out").unlink()
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "native"],
        cwd=tmp_path,
        check=True,
    )
    output_root = tmp_path / "native" if mode == "--interactive-tcl" else tmp_path
    assert (output_root / "units.out").read_bytes() == expected


def test_python_default_units():
    program = """import importlib, json, sys
ops = importlib.import_module(sys.argv[1])
def install():
    ops.defaultUnits("-Force", "tonf", "-Length", "feet", "-Time", "mSec")
install()
names = ["lbf","inch","ft","sec","msec","slug","kg","ksi","PI","MN","psf","in4"]
print(json.dumps({key:globals()[key] for key in names}))
"""

    def sample(module):
        return json.loads(
            subprocess.check_output([sys.executable, "-c", program, module], text=True)
        )

    assert sample("strut.opensees") == sample("openseespy.opensees")
