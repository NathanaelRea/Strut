import runpy
from pathlib import Path

import pytest

SP = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "benchmark/OpenSees/run_sp.py")
)
TIMES = [i / 10 for i in range(1, 11)] + [i / 50 for i in range(1, 31)]


@pytest.mark.parametrize("transient_steps", [30, 400, 600])
def test_prepare_and_reconstruct_grouped_recorders(tmp_path, transient_steps):
    source = tmp_path / "serial.tcl"
    source.write_text(
        "node 7 0 0 4\n"
        "node 2 0 0 0\n"
        "node 5 0 0 1\n"
        "recorder Node -file reaction.txt -time -node 2 -dof 3 reaction\n"
        "recorder Node -file storyx.txt -time -node 7 2 5 -dof 1 disp\n"
        "recorder Drift -file drift1.txt -iNode 5 2 -jNode 7 5 -dof 1 -perpDirn 3\n"
        "numberer Plain\n"
        "system UmfPack\n"
        'if {[analyze 10] != 0} {error "analysis failed"}\n'
        "loadConst -time 0.0\n"
        "numberer Plain\n"
        "system UmfPack\n"
        f"for {{set strut_tr_step 0}} {{$strut_tr_step < {transient_steps} && $strut_tr_ok == 0}} {{incr strut_tr_step}} {{\n"
        "    set strut_tr_ok [analyze 1 0.02]\n"
        "}\n"
    )
    output = tmp_path / "sp.tcl"
    tags, indices, pairs, times = SP["prepare_model"](source, output)
    tcl = output.read_text()
    assert tcl.count("system Mumps\n") == 2
    assert tcl.count("numberer RCM\n") == 2
    assert "loadConst -time 0.0\nwipeAnalysis\n" in tcl
    assert "recorder Node -file reaction.txt -time -node 2 -dof 3 reaction\n" in tcl
    assert (
        "recorder Node -file drift_nodes.txt -precision 17 -time -node 2 5 7 -dof 1 disp\n"
        in tcl
    )
    assert len([line for line in tcl.splitlines() if line.startswith("recorder ")]) == 2
    assert tcl.endswith(f"puts {SP['DONE']}\n")
    assert tags == [2, 5, 7]
    assert times[:40] == TIMES
    assert len(times) == 10 + transient_steps
    assert times[-1] == transient_steps / 50
    recorder = tmp_path / "drift_nodes.txt"
    rows = [f"{time} 3 5 2\n" for time in times]
    recorder.write_text("".join(rows[:-1]))
    with pytest.raises(ValueError, match="dimensions"):
        SP["reconstruct"](tmp_path, tags, indices, pairs, times)
    recorder.write_text("".join(rows))
    SP["reconstruct"](tmp_path, tags, indices, pairs, times)
    assert (tmp_path / "storyx.txt").read_text().splitlines() == [
        f"{time:.6g} 2 3 5" for time in times
    ]
    assert (tmp_path / "drift1.txt").read_text().splitlines() == ["-1 2"] * len(times)


def test_prepare_rejects_input_without_grouped_recorders(tmp_path):
    source = tmp_path / "bad.tcl"
    source.write_text("system UmfPack\n")
    with pytest.raises(ValueError, match="grouped MegaTall Tcl input"):
        SP["prepare_model"](source, tmp_path / "sp.tcl")


@pytest.mark.parametrize(
    ("line", "drop_last", "error"),
    [
        ("0.1 2 4\n", True, "dimensions"),
        ("0.1 2\n", False, "dimensions"),
        ("0.1 nan 4\n", False, "Nonfinite"),
        ("0.0 2 4\n", False, "recorder time"),
    ],
)
def test_read_rows_rejects_invalid_recorders(tmp_path, line, drop_last, error):
    output = tmp_path / "output.txt"
    lines = [f"{time} 2 4\n" for time in TIMES]
    lines[0] = line
    if drop_last:
        lines.pop()
    output.write_text("".join(lines))
    with pytest.raises(ValueError, match=error):
        SP["read_rows"](output, 2, True, TIMES)


def test_compare_scales_errors_by_peak_reference_response(tmp_path):
    reference = {}
    for name, (columns, timed) in SP["RECORDERS"].items():
        actual_lines = []
        expected_rows = []
        for time in TIMES:
            prefix = [time] if timed else []
            values = [5.0, *([2.0] * (columns - 1))]
            actual_lines.append(" ".join(map(str, prefix + values)))
            values[0] = 4.0
            expected_rows.append(prefix + values)
        (tmp_path / name).write_text("\n".join(actual_lines) + "\n")
        reference[name] = expected_rows

    actual = SP["compare"](tmp_path, reference, TIMES)
    assert set(actual) == set(SP["RECORDERS"])
    assert sum(group["responses"] for group in actual.values()) == 14840
    assert all(group["peak_normalized_difference"] == 0.25 for group in actual.values())
