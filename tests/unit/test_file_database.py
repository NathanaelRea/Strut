import subprocess
import sys
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def _truss(ops):
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 1.0, 0.0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, 100.0)
    ops.element("truss", 1, 1, 2, 1.0, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 10.0, 0.0)


def _configure(ops):
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.5)
    ops.analysis("Static")


def _save(ops, prefix):
    ops.wipe()
    try:
        assert ops.database("File", str(prefix)) is None
        assert not list(prefix.parent.glob(prefix.name + ".*"))
        _truss(ops)
        _configure(ops)
        assert ops.analyze(1) == 0
        assert ops.nodeDisp(2) == pytest.approx([0.05, 0.0])
        assert ops.save(12) is None
        with pytest.raises(ops.OpenSeesError):
            ops.restore(12)
        assert ops.nodeDisp(2) == pytest.approx([0.05, 0.0])
    finally:
        ops.wipe()


def _legacy_header(prefix):
    header = prefix.with_suffix(".IDs.17.12").read_bytes()
    assert len(header) == 19 * 4
    prefix.with_suffix(".IDs.15.12").write_bytes(header[:-8])


@pytest.mark.parametrize("previous_3d_model", [False, True])
def test_native_file_database_persistence(tmp_path, previous_3d_model):
    from openseespy import opensees as reference

    from strut import opensees as actual

    original = tmp_path / "pinned"
    written = tmp_path / "strut"
    # Both the database and Python load tag counters have process lifetime.
    # Run equivalent histories from fresh interpreters before comparing bytes.
    script = (
        "import importlib, runpy, sys; "
        "from pathlib import Path; "
        "save = runpy.run_path(sys.argv[1])['_save']; "
        "save(importlib.import_module(sys.argv[2]), Path(sys.argv[3]))"
    )
    for ops, prefix in [(reference, original), (actual, written)]:
        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(Path(__file__).resolve()),
                ops.__name__,
                str(prefix),
            ],
            check=True,
        )
    for expected in original.parent.glob(original.name + ".*"):
        if expected.name.endswith(".IDs.15.12"):
            # The pinned failed lookup can leave an empty table on disk.
            continue
        suffix = expected.name[len(original.name) :]
        assert written.with_suffix(suffix).read_bytes() == expected.read_bytes()

    _legacy_header(original)
    _legacy_header(written)
    for ops, prefix in [(actual, original), (reference, written)]:
        ops.wipe()
        try:
            if previous_3d_model:
                ops.model("basic", "-ndm", 3, "-ndf", 6)
                ops.wipe()
            ops.database("File", str(prefix))
            assert ops.restore(12) is None
            if previous_3d_model:
                assert ops.getNDM() == [3]
                assert ops.getNDF() == [6]
                assert ops.getNDM(2) == [2]
                assert ops.getNDF(2) == [2]
            assert ops.getTime() == pytest.approx(0.5)
            assert ops.getNodeTags() == [1, 2]
            assert ops.getEleTags() == [1]
            assert ops.nodeDisp(2) == pytest.approx([0.05, 0.0])
            assert ops.eleForce(1) == pytest.approx([-5.0, 0.0, 5.0, 0.0])
            assert ops.getLoadFactor(1) == pytest.approx(0.5)
            _configure(ops)
            assert ops.analyze(1) == 0
            assert ops.nodeDisp(2) == pytest.approx([0.1, 0.0])
        finally:
            ops.wipe()


def test_tcl_file_database_restore(tmp_path):
    from openseespy import opensees as reference

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    prefix = tmp_path / "checkpoint"
    _save(reference, prefix)
    _legacy_header(prefix)
    script = tmp_path / "restore.tcl"
    script.write_text(f"""database File {{{prefix}}}
restore 12
puts "STATE [getTime] [nodeDisp 2] [eleForce 1]"
wipe
puts "STATUS [catch {{restore 12}}]"
database File {{{prefix}}}
restore 12
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 0.5
analysis Static
if {{[analyze 1] != 0}} {{error "continued checkpoint analysis failed"}}
puts "STATE [getTime] [nodeDisp 2] [eleForce 1]"
""")

    def output(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            [float(part) for part in line.split()[1:]]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith(("STATE ", "STATUS "))
        ]

    expected = output([pinned, script])
    got = output(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "output",
        ]
    )
    assert len(got) == len(expected) == 3
    for row, ref in zip(got, expected, strict=True):
        assert row == pytest.approx(ref)
