import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("HHTGeneralizedExplicit", (0.6, 0.75)),
    ("HHTGeneralizedExplicit", (0.6, 0.75, "-updateElemDisp")),
    ("HHTGeneralizedExplicit", (0.875, 0.75, 0.24, 0.625)),
    ("HHTGeneralizedExplicit", (0.875, 0.75, 0.24, 0.625, "-updateElemDisp")),
    ("HHTGeneralizedExplicit_TP", (0.6, 0.75)),
    ("HHTGeneralizedExplicit_TP", (0.875, 0.75, 0.24, 0.625)),
]


@pytest.mark.parametrize(("integrator", "options"), CASES)
def test_tcl_hht_generalized_explicit_transient(tmp_path, integrator, options):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "motion.tcl"
    script.write_text(
        """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 80
element truss 1 1 2 1 1 -doRayleigh 1
timeSeries Path 1 -dt 0.1 -values {0 12 -3 15 4 -7 2 0}
pattern Plain 1 1 {load 2 1 0}
rayleigh .14 .006 0 0
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
"""
        + f"integrator {integrator} {' '.join(map(str, options))}\n"
        + """
analysis Transient
for {set i 0} {$i < 5} {incr i} {
    if {[analyze 1 .1] != 0} {error "explicit transient solve failed"}
    puts "ROW [getTime] [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1] [eleForce 1 3]"
}
"""
    )

    def history(command):
        completed = subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True
        )
        console = completed.stdout + completed.stderr
        assert completed.returncode == 0, console
        rows = [
            list(map(float, line.split()[1:]))
            for line in console.splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == 5, console
        return np.asarray(rows)

    reference = history([pinned, script])
    np.testing.assert_allclose(reference[:, 0], [0.1, 0.2, 0.3, 0.4, 0.5])
    assert reference[0, 3] == pytest.approx(5.040252012600631)
    if integrator.endswith("_TP") or "-updateElemDisp" in options:
        np.testing.assert_allclose(reference[:, 4], 80 * reference[:, 1], atol=1e-10)
    else:
        assert reference[0, 4] == 0
        assert reference[1, 4] != pytest.approx(80 * reference[1, 1])
    actual = history(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    )
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(("integrator", "options"), CASES)
def test_python_hht_generalized_explicit_transient(integrator, options):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 1, 0, "-mass", 2, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial("Elastic", 1, 80)
            ops.element("truss", 1, 1, 2, 1, 1, "-doRayleigh", 1)
            ops.timeSeries("Path", 1, "-dt", 0.1, "-values", 0, 12, -3, 15, 4, -7, 2, 0)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1, 0)
            ops.rayleigh(0.14, 0.006, 0, 0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Linear")
            ops.integrator(integrator, *options)
            ops.analysis("Transient")
            rows = []
            for _ in range(5):
                assert ops.analyze(1, 0.1) == 0
                rows.append(
                    [
                        ops.getTime(),
                        ops.nodeDisp(2, 1),
                        ops.nodeVel(2, 1),
                        ops.nodeAccel(2, 1),
                    ]
                )
            return rows
        finally:
            ops.wipe()

    np.testing.assert_allclose(history(strut), history(pinned), rtol=1e-9, atol=1e-10)
