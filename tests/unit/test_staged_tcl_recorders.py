import json
import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.compare_case import _compare_output_dirs
from scripts.run_case import _normalize_reference_outputs
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]

TRUSS = """\
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
{material}
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 10}}
system BandGeneral
numberer Plain
constraints Plain
{algorithm}
integrator LoadControl {increment}
analysis Static
"""

ELASTIC_TRUSS = TRUSS.format(
    material="uniaxialMaterial Elastic 1 100",
    algorithm="algorithm Linear",
    increment=0.1,
)
FAILING_TRUSS = TRUSS.format(
    material="uniaxialMaterial ElasticPP 1 100 0.01",
    algorithm="algorithm Newton\ntest NormDispIncr 1e-12 5",
    increment=1,
)


def _run(directory, script, *, reference=False, flags=(), options=()):
    directory.mkdir(exist_ok=True)
    (directory / "model.tcl").write_text(script)
    if reference:
        executable = opensees_executable()
        if not executable.is_file():
            pytest.skip("Pinned OpenSees unavailable")
        command = [executable, "model.tcl"]
    else:
        command = [find_solver(ROOT), *flags, "model.tcl", "--output", ".", *options]
    result = subprocess.run(
        command, cwd=directory, capture_output=True, text=True, timeout=20, check=False
    )
    assert result.returncode == 0, result.stderr
    return result


def test_positional_tcl_creates_directories_for_open(tmp_path):
    result = _run(
        tmp_path,
        """\
puts "directory exists: [file exists sub]"
set channel [open sub/nested/output.txt w]
puts $channel hello
close $channel
"""
        + FAILING_TRUSS
        + 'puts "analysis status: [analyze 1]"\n',
    )
    assert result.stdout.splitlines() == ["directory exists: 0", "analysis status: -3"]
    assert (tmp_path / "sub/nested/output.txt").read_text() == "hello\n"


@pytest.mark.parametrize("family", ["Node", "EnvelopeNode"])
@pytest.mark.parametrize(
    "flags,options,output_path",
    [
        (("--input-tcl",), (), "r.out"),
        (("--interactive-tcl",), (), "r.out"),
        ((), (), "r.out"),
        (("--interactive-tcl",), ("--replay-mode", "live"), "__strut_domains/1/r.out"),
    ],
    ids=["staged", "interactive", "positional", "live-replay"],
)
def test_recorder_file_can_be_reused_after_removal(
    tmp_path, family, flags, options, output_path
):
    script = (
        ELASTIC_TRUSS
        + f"""\
recorder {family} -file r.out -time -node 2 -dof 1 disp
analyze 3
remove recorders
recorder Node -file r.out -node 2 -dof 1 disp
analyze 1
"""
    )
    reference, native = tmp_path / "reference", tmp_path / "native"
    _run(reference, script, reference=True)
    _run(native, script, flags=flags, options=options)
    expected = (reference / "r.out").read_text().split()
    actual = (native / output_path).read_text().split()
    assert expected == ["0.04"]
    assert list(map(float, actual)) == pytest.approx(list(map(float, expected)))
    if options:
        metadata = json.loads((native / ".direct_tcl_recorders.json").read_text())
        assert metadata[output_path] == {
            "category": "node_displacement",
            "include_time": False,
        }


@pytest.mark.parametrize(
    "response", ["reaction", "reactionIncInertia", "rayleighForces"]
)
def test_staged_parity_compares_timed_two_node_reaction_envelopes(tmp_path, response):
    script = (
        ELASTIC_TRUSS
        + f"recorder EnvelopeNode -file reaction.out -time -node 1 2 -dof 1 {response}\n"
        + "analyze 3\n"
    )
    reference, native = tmp_path / "reference", tmp_path / "native"
    _run(reference, script, reference=True)
    _run(
        native,
        script,
        flags=("--input-tcl",),
        options=("--dump-recorders", "metadata.json"),
    )
    data = json.loads((native / "metadata.json").read_text())

    _normalize_reference_outputs(data, native, native=True)
    _normalize_reference_outputs(data, reference, strut_dir=native)
    assert _compare_output_dirs(data, reference, native) == []
    assert [recorder["type"] for recorder in data["recorders"]] == [
        "envelope_node_reaction",
        "envelope_node_reaction",
    ]


@pytest.mark.parametrize("previous", [None, b"previous run\n"])
def test_positional_tcl_skips_success_recorders_after_failed_analysis(
    tmp_path, previous
):
    script = (
        """\
if {[file exists active.out]} {
    set file [open active.out r]
    puts "active file: [string trim [read $file]]"
    close $file
} else {
    puts "active file missing"
}
"""
        + FAILING_TRUSS
        + """\
recorder Node -file active.out -node 2 -dof 1 disp
set status [analyze 1]
puts "analysis status: $status"
if {$status == 0} {
    recorder Node -file success.out -node 2 -dof 1 disp
    analyze 1
}
"""
    )
    active = tmp_path / "active.out"
    success = tmp_path / "success.out"
    if previous is not None:
        active.write_bytes(previous)
        success.write_bytes(previous)
    result = _run(tmp_path, script)
    if previous is None:
        assert result.stdout.splitlines() == [
            "active file missing",
            "analysis status: -3",
        ]
        assert not success.exists()
    else:
        assert result.stdout.splitlines() == [
            "active file: previous run",
            "analysis status: -3",
        ]
        assert success.read_bytes() == previous


@pytest.mark.parametrize("discard", [False, True])
def test_normalized_group_survives_reference_cache_reuse(tmp_path, discard):
    raw = tmp_path / "both.out"
    raw.write_text("0.1 1 2\n0.2 3 4\n")
    data = {
        "recorders": [
            {
                "type": "node_displacement",
                "nodes": [tag],
                "raw_path": raw.name,
                "include_time": True,
            }
            for tag in (1, 2)
        ]
    }
    _normalize_reference_outputs(data, tmp_path, discard_grouped=discard)
    assert raw.exists() != discard
    _normalize_reference_outputs(data, tmp_path)
    assert (tmp_path / "node_displacement_node1.out").read_text() == "1\n3\n"
    assert (tmp_path / "node_displacement_node2.out").read_text() == "2\n4\n"
