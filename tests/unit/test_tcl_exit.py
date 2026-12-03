import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def _native_command(mode, script, output):
    command = [find_solver(ROOT), mode, script, "--output", output]
    if mode == "--interactive-tcl":
        command.extend(["--replay-mode", "live"])
    return command


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    ("command", "status"),
    [("exit", 0), ("quit 17 extra", 17), ("exit bogus", 0), ("exit -2", 254)],
)
def test_tcl_exit_preserves_completed_analysis(tmp_path, mode, command, status):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    nested = tmp_path / "nested.tcl"
    nested.write_text(f"""
proc terminate {{}} {{
    try {{
        catch {{ ::{command} }} message
        puts "UNREACHABLE catch"
    }} finally {{
        puts "UNREACHABLE finally"
    }}
    puts "UNREACHABLE proc"
}}
terminate
puts "UNREACHABLE source"
""")
    script = tmp_path / "exit.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
recorder Node -file displacement.out -node 2 -dof 1 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-10 8
integrator LoadControl .5
analysis Static
analyze 2
puts "TERMINATING"
catch {source nested.tcl}
puts "UNREACHABLE main"
analyze 1
""")

    def run(args):
        proc = subprocess.run(
            args, cwd=tmp_path, text=True, capture_output=True, check=False
        )
        assert proc.returncode == status, proc.stdout + proc.stderr
        text = proc.stdout + proc.stderr
        assert "TERMINATING" in text
        assert "UNREACHABLE" not in text
        assert ("OpenSeesExit - failed to read return code" in text) == (
            "bogus" in command
        )

    run([pinned, script])
    expected = np.loadtxt(tmp_path / "displacement.out")
    np.testing.assert_allclose(expected, [0.05, 0.1])
    output = tmp_path / "native"
    run(_native_command(mode, script, output))
    if mode == "--interactive-tcl":
        metadata = json.loads((output / ".direct_tcl_recorders.json").read_text())
        (path,) = [path for path in metadata if Path(path).name == "displacement.out"]
    else:
        path = "displacement_node2.out"
    np.testing.assert_allclose(np.loadtxt(output / path), expected, atol=1e-12)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_exit_before_model(tmp_path, mode):
    script = tmp_path / "quit.tcl"
    script.write_text("catch {quit 9}\nerror UNREACHABLE\n")
    proc = subprocess.run(
        _native_command(mode, script, tmp_path / "native"),
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 9, proc.stdout + proc.stderr
    assert "UNREACHABLE" not in proc.stdout + proc.stderr
