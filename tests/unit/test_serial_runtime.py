import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_serial_commands_and_tcl_builder_lifetime(mode, tmp_path):
    script = tmp_path / "runtime.tcl"
    script.write_text("""if {[version] ne "3.8.0" || [getNP] != 1 || [getPID] != 0} {error "serial environment"}
if {![catch build]} {error "no builder"}
model Basic -ndm 2 -ndf 3
if {[build] ne "" || ![catch build]} {error "build lifetime"}
barrier
partition -ncuts 3
wipe
model Basic -ndm 2 -ndf 3
if {![catch build]} {error "wipe changed the build flag"}
""")
    subprocess.run([opensees_executable(), script], cwd=tmp_path, check=True)
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [find_solver(root), mode, script, "--output", tmp_path / "native"], check=True
    )


def test_serial_python_commands():
    from strut import opensees as ops

    assert ops.barrier() is None
    assert ops.partition("-ncuts", 3) is None


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_pattern_factor(mode, tmp_path):
    root = Path(__file__).resolve().parents[2]
    args = ["--replay-mode", "live"] if mode == "--interactive-tcl" else []
    subprocess.run(
        [
            find_solver(root),
            mode,
            root / "tests/fixtures/strut_parity/pattern_factors.tcl",
            *args,
            "--output",
            tmp_path,
        ],
        check=True,
    )
