from pathlib import Path
import subprocess

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_tcl_remesh_is_a_legacy_noop(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "remesh.tcl"
    script.write_text("""
puts "RESULT pre [llength [info commands remesh]]"
model basic -ndm 2 -ndf 2
node 1 0 0
puts "RESULT post [llength [info commands remesh]]"
foreach args {{} {nonsense} {-1} {tri 2}} {
    puts "RESULT [catch {remesh {*}$args}] [getNodeTags]"
}
wipe
puts "RESULT wipe [catch {remesh anything}]"
""")

    def run(command):
        output = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            line.rstrip()
            for line in (output.stdout + output.stderr).splitlines()
            if line.startswith("RESULT")
        ]

    expected = run([pinned, script])
    assert expected == [
        "RESULT pre 0",
        "RESULT post 1",
        "RESULT 1 1",
        "RESULT 0 1",
        "RESULT 0 1",
        "RESULT 0 1",
        "RESULT wipe 0",
    ]
    assert (
        run(
            [
                find_solver(ROOT),
                "--interactive-tcl",
                script,
                "--replay-mode",
                "live",
                "--output",
                tmp_path / "result",
            ]
        )
        == expected
    )


def test_python_remesh_updates_planar_connectivity():
    import openseespy.opensees as pinned
    import strut.opensees as native

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            for i, (x, y) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)], 1):
                ops.node(i, x, y)
            ops.nDMaterial("ElasticIsotropic", 1, 1000, 0.25, 1)
            for i in range(1, 5):
                ops.mesh("line", i, 2, i, i % 4 + 1, 1, 2, 2)
            ops.mesh("quad", 5, 4, 1, 2, 3, 4, -1, 2, 2, "tri31", 1, "PlaneStress", 1)

            def snapshot():
                tags = ops.getEleTags("-mesh", 5)
                triangles = sorted(tuple(sorted(ops.eleNodes(tag))) for tag in tags)
                return ops.getNodeTags(), tags, triangles

            with pytest.raises(ops.OpenSeesError):
                ops.remesh()
            initial = snapshot()
            ops.remesh(-1)
            remeshed = snapshot()
            ops.setNodeDisp(3, 1, -0.3)
            ops.remesh(0.1)
            rejected = snapshot()
            ops.remesh(-1)
            moved = snapshot()
            return initial, remeshed, rejected, moved
        finally:
            ops.wipe()

    expected = run(pinned)
    assert expected[0][2] == [(1, 2, 3), (1, 3, 4)]
    assert expected[1] == (list(range(1, 9)), [1, 2], [(1, 2, 4), (2, 3, 4)])
    assert expected[2] == expected[1]
    assert expected[3][2] == expected[0][2]
    assert run(native) == expected
