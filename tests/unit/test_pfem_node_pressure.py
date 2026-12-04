import subprocess
from pathlib import Path

import numpy as np

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_tcl_pfem_committed_pressure(tmp_path):
    entry = tmp_path / "pressure.tcl"
    entry.write_text("""wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0 -ndf 1
node 2 0 0
node 3 1 0
node 4 0 1
element PFEMElement2D 1 2 3 4 1 .02 0 -1 1 100
remove element 1
element PFEMElement2D 2 2 3 4 1 .02 0 -1 1 100
fix 2 1 1
fix 3 0 1
fix 4 1 0
puts "MISSING [nodePressure 777 ignored]"
puts "UNCOMMITTED [setNodeVel 1 1 3; nodePressure 2]"
puts "COMMITTED [setNodeVel 1 1 4 -commit; nodePressure 2]"
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 100 0
algorithm Newton
integrator PFEM
analysis Transient
for {set i 0} {$i < 5} {incr i} {
    if {$i == 2} {
        setNodeVel 1 1 9 -commit
        puts "EDITED [nodePressure 2]"
    }
    if {[analyze 1 0.02] != 0} {error "failed analyze"}
    puts "ROW [nodePressure 2] [nodeVel 3 1] [nodeVel 4 2]"
}
wipe
""")

    def history(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, check=True
        )
        rows = []
        states = {}
        for line in (result.stdout + result.stderr).splitlines():
            if not line.strip():
                continue
            tag, *columns = line.split()
            if tag == "ROW":
                rows.append([float(value) for value in columns])
            elif tag in {"MISSING", "UNCOMMITTED", "COMMITTED", "EDITED"}:
                states[tag] = columns[0]
        assert states == {
            "MISSING": "0.00000000000000000000",
            "UNCOMMITTED": "0.00000000000000000000",
            "COMMITTED": "4.00000000000000000000",
            "EDITED": "9.00000000000000000000",
        }
        assert len(rows) == 5
        return rows

    expected = history([opensees_executable(), entry])
    actual = history(
        [find_solver(ROOT), "--interactive-tcl", entry, "--output", tmp_path / "native"]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-6)
