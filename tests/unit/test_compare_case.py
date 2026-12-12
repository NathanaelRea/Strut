import subprocess
import sys
import tkinter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import compare_case
import run_case
from solver_runner import find_solver


@pytest.fixture
def outputs(tmp_path):
    reference = tmp_path / "reference"
    actual = tmp_path / "strut"
    reference.mkdir()
    actual.mkdir()

    def compare(ref, got, *, recorder=None, **case):
        recorder = recorder or {"type": "node_displacement", "nodes": [1]}
        filename = recorder.get("file", "node_disp_node1.out")
        for directory, content in ((reference, ref), (actual, got)):
            if content is not None:
                (directory / filename).write_text(content)
        case.setdefault("recorders", [recorder])
        return compare_case._compare_output_dirs(case, reference, actual)

    return compare


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("content", [None, "", "  \n"])
def test_missing_or_empty_output(outputs, side, content):
    data = ["1\n", "1\n"]
    data[side] = content
    failures = outputs(*data)
    assert any(("missing" if content is None else "empty") in f for f in failures)


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"parity_history": False},
        {"parity_mode": "max_abs"},
        {"comparison": "envelope"},
    ],
)
@pytest.mark.parametrize(
    ("ref", "got", "error"),
    [
        ("1 2\n1 2\n", "1 2\n", "step count mismatch"),
        ("1 2\n1 2\n", "1\n1 2\n", "column count mismatch"),
        ("1 2\n1 2\n", "1\n1\n", "column count mismatch"),
    ],
)
def test_shape_mismatch(outputs, case, ref, got, error):
    assert any(error in failure for failure in outputs(ref, got, **case))


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "case", [{}, {"parity_mode": "max_abs"}, {"comparison": "envelope"}]
)
def test_nonfinite_value_in_earlier_step(outputs, bad, side, case):
    data = ["1\n2\n", "1\n2\n"]
    data[side] = f"{bad}\n2\n"
    assert any("non-finite" in failure for failure in outputs(*data, **case))


@pytest.mark.parametrize(
    "recorders",
    [[], [{"type": "node_displacement", "nodes": [1], "parity": False}]],
)
def test_no_enabled_output(outputs, recorders):
    assert any(
        "no nonempty output" in f for f in outputs(None, None, recorders=recorders)
    )


def test_unsupported_recorder_fails_even_with_a_valid_output(outputs):
    recorders = [{"type": "node_displacement", "nodes": [1]}, {"type": "unknown"}]
    with pytest.raises(ValueError, match="unsupported recorder type: unknown"):
        outputs("1\n", "1\n", recorders=recorders)


@pytest.mark.parametrize(
    ("reference", "actual", "error"),
    [
        ("", "", "empty"),
        ("0\n", "", "response columns"),
        ("0 3\n1 4\n", "3\n", "step count mismatch"),
        ("0 3\n", "0 3\n", "column count mismatch"),
        ("nan 3\n", "3\n", "non-finite"),
    ],
)
def test_replay_time_column_cannot_hide_bad_output(outputs, reference, actual, error):
    recorder = {
        "type": "raw_table",
        "file": "raw.out",
        "replay": True,
        "include_time": True,
    }
    assert any(error in f for f in outputs(reference, actual, recorder=recorder))


def test_replay_time_column_is_removed_only_from_reference(outputs):
    recorder = {
        "type": "raw_table",
        "file": "raw.out",
        "replay": True,
        "include_time": True,
    }
    assert outputs("0 3\n1 4\n", "3\n4\n", recorder=recorder) == []


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ("0", "no response columns"),
        ("inf 1", "non-finite recorder time"),
        ("0,,1", "empty recorder column"),
    ],
)
def test_reference_normalization_validates_time_and_columns(tmp_path, row, error):
    recorder = {
        "type": "node_displacement",
        "nodes": [1],
        "output": "disp",
        "raw_path": "raw.out",
        "include_time": True,
    }
    (tmp_path / "raw.out").write_text(row + "\n")
    with pytest.raises(SystemExit, match=error):
        run_case._normalize_reference_outputs({"recorders": [recorder]}, tmp_path)


def test_staged_parity_reads_grouped_envelope_files(tmp_path):
    reference, native = tmp_path / "reference", tmp_path / "native"
    recorders = [
        {
            "type": "envelope_node_displacement",
            "nodes": [node],
            "dofs": [1],
            "output": "disp",
            "raw_path": "Data/disp.out",
            "include_time": True,
        }
        for node in (2, 1)
    ]
    rows = "0.5 2 1 4\n1 3 0.5 5\n1 3 0.5 5\n"
    for directory in (reference, native):
        (directory / "Data").mkdir(parents=True)
        (directory / "Data/disp.out").write_text(rows)
    data = {"recorders": recorders}
    run_case._normalize_reference_outputs(data, native, native=True)
    run_case._normalize_reference_outputs(data, reference, strut_dir=native)
    for directory in (reference, native):
        assert (directory / "Data/disp.out").read_text() == rows
        assert (directory / "disp_node2.out").read_text() == "2\n3\n3\n"
        assert (directory / "disp_node1.out").read_text() == "4\n5\n5\n"
    assert compare_case._compare_output_dirs(data, reference, native) == []


@pytest.mark.parametrize("got", ["2\n4\n", "-1\n-2\n"])
def test_static_displacement_compares_magnitude_and_sign(outputs, got):
    assert outputs("1\n2\n", got)


def test_zero_reference_uses_absolute_tolerance(outputs):
    assert outputs("0\n", "1e-9\n") == []
    assert outputs("0\n", "1.1e-9\n")


def test_static_history_checks_intermediate_steps_by_default(outputs):
    errors = outputs("1\n2\n3\n", "1\n4\n3\n")
    assert "mismatch at step 2" in errors[0]


def test_coverage_distinguishes_zero_final_step_from_zero_history(tmp_path):
    reference, strut = tmp_path / "reference", tmp_path / "strut"
    for directory in (reference, strut):
        directory.mkdir()
        (directory / "node_disp_node1.out").write_text("1 2\n0 0\n")
    data = {
        "parity_history": False,
        "recorders": [{"type": "node_displacement", "nodes": [1]}],
    }
    coverage = []
    assert (
        compare_case._compare_output_dirs(data, reference, strut, coverage=coverage)
        == []
    )
    (info,) = coverage
    assert (info.rows, info.values, info.mode) == (2, 2, "final")
    assert info.atol_only
    assert not info.near_zero_history


def test_relaxed_tolerance_requires_a_reason(outputs):
    with pytest.raises(ValueError, match="requires parity_tolerance_reason"):
        outputs("0\n", "1.1e-9\n", parity_tolerance={"atol": 1e-8})
    assert (
        outputs(
            "0\n",
            "1.1e-9\n",
            parity_tolerance={"atol": 1e-8},
            parity_tolerance_reason="The fixture checks a response with known rounding error.",
        )
        == []
    )


def test_partial_global_override_keeps_the_recorder_relative_default(outputs):
    assert outputs("1\n", "1.000002\n", parity_tolerance={"atol": 1e-10})


def test_replay_native_envelope_removes_interleaved_time_columns(outputs):
    recorder = {
        "type": "raw_table",
        "file": "raw.out",
        "category": "envelope_element_force",
        "replay": True,
        "include_time": True,
    }
    assert outputs("0 3 1 4\n", "3 4\n", recorder=recorder) == []
    assert any(
        "expected time/response pairs" in failure
        for failure in outputs("0 3 1\n", "3 4\n", recorder=recorder)
    )


@pytest.mark.parametrize(
    "command",
    [
        "bogusCommand 1 2",
        "recorder Unsupported -file bogus.out",
        "recorder Element -file bogus.out -ele 99 unknownResponse",
    ],
)
def test_native_tcl_rejects_unsupported_commands(tmp_path, command):
    script = tmp_path / "model.tcl"
    script.write_text(f"wipe\nmodel basic -ndm 2 -ndf 2\n{command}\n")
    result = subprocess.run(
        [
            find_solver(Path(__file__).resolve().parents[2]),
            "--input-tcl",
            script,
            "--dump-case-input",
            tmp_path / "input.txt",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert command.split()[0] in result.stderr


def test_replay_requires_registered_reference_recorder_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    interp = tkinter.Tcl()
    interp.eval("proc recorder {args} {return 1}; proc wipe {} {}; proc exit {} {}")
    interp.eval(
        (Path(compare_case.__file__).with_name("direct_tcl_replay.tcl")).read_text()
    )
    interp.call("recorder", "Node", "-file", "missing.out", "disp")
    with pytest.raises(tkinter.TclError, match="missing OpenSees recorder output"):
        interp.call("::strut_replay::snapshot")


def test_recorder_precision_survives_substitution_and_duplicate_options():
    interp = tkinter.Tcl()
    interp.eval("namespace eval ::strut {proc _native_recorder {args} {return $args}}")
    interp.eval(Path(run_case.__file__).with_name("parity_recorders.tcl").read_text())
    interp.eval("set file {node data.out}")
    assert interp.tk.splitlist(interp.eval("recorder Node -file $file disp")) == (
        "Node",
        "-precision",
        "17",
        "-file",
        "node data.out",
        "disp",
    )
    assert interp.tk.splitlist(
        interp.eval("recorder Element -precision 19 -precision 6 -file force.out force")
    ) == (
        "Element",
        "-precision",
        "19",
        "-precision",
        "17",
        "-file",
        "force.out",
        "force",
    )


@pytest.mark.parametrize("history", [False, True])
def test_zero_floor_uses_full_reference_history_and_same_component(outputs, history):
    assert outputs("1 0\n0 0\n", "1 0\n8e-9 0\n", parity_history=history) == []
    assert outputs("1 0\n0 0\n", "1 0\n0 8e-9\n", parity_history=history)
    assert outputs("0 0\n0 0\n", "1 0\n8e-9 0\n", parity_history=history)


def test_zero_floor_leaves_resolved_sign_and_single_ppm_errors_visible(outputs):
    assert outputs("1\n0.001\n", "1\n-0.001\n", parity_history=True)
    assert outputs("1\n0\n", "1\n1e-6\n", parity_history=True)
    assert outputs("1000000\n0.02\n", "1000000\n-0.02\n", parity_history=True)


def test_zero_floor_groups_translations_but_excludes_rotations(outputs):
    recorder = {"type": "node_displacement", "nodes": [1], "dofs": [1, 2, 3]}
    common = {"model": {"ndm": 2, "ndf": 3}, "recorder": recorder}
    assert outputs("1 0 0\n", "1 8e-9 0\n", **common) == []
    assert outputs("1 0 0\n", "1 0 8e-9\n", **common)


def test_response_requires_reason_and_reason_for_override(outputs):
    options = dict(parity_mode="response", strict_until_step=1)
    with pytest.raises(ValueError, match="parity_mode_reason"):
        outputs("0\n1\n", "0\n1\n", **options)
    with pytest.raises(ValueError, match="parity_tolerance_reason"):
        outputs(
            "0\n1\n",
            "0\n1\n",
            **options,
            parity_mode_reason="Roundoff changes yielding.",
            response_tolerance=2e-3,
        )


def test_response_keeps_strict_prefix_and_checks_count(outputs):
    options = dict(
        parity_mode="response",
        strict_until_step=1,
        parity_mode_reason="Roundoff changes yielding.",
    )
    assert not outputs("1\n2\n1\n", "1\n2.001\n1\n", **options)
    assert "mismatch at step 1" in outputs("1\n2\n1\n", "1.0001\n2\n1\n", **options)[0]
    assert "step count mismatch" in outputs("1\n2\n1\n", "1\n2\n", **options)[0]


def test_response_reports_backbone_and_residual(outputs):
    failures = outputs(
        "0\n3\n1\n2\n0\n",
        "0\n3\n1\n1.9\n0.01\n",
        parity_mode="response",
        strict_until_step=1,
        parity_mode_reason="Roundoff changes unloading.",
    )
    assert any("backbone column 1" in item for item in failures)
    assert any("residual column 1" in item for item in failures)


def test_hysteretic_energy_uses_signed_trapezoidal_work():
    import numpy as np
    from response_parity import hysteretic_energy_error, reversal_rows

    u = np.array([0, 1, 1, 0])
    force = np.array([0, 2, 0, 0])
    assert list(reversal_rows(u)) == [2]
    assert hysteretic_energy_error(u, u, force, force / 2) == pytest.approx(0.5)


def test_response_checks_running_envelope_and_near_zero_columns(outputs):
    failures = outputs(
        "1 0\n2 0\n3 0\n1 0\n",
        "1 0\n2.01 1e-14\n3 0\n1 0\n",
        parity_mode="response",
        strict_until_step=1,
        parity_mode_reason="Roundoff changes the threshold crossing.",
    )
    assert len(failures) == 2
    assert "running maximum column 1" in failures[0]
    assert "pointwise column 1 at step 2" in failures[1]


def test_response_checks_interior_rows_between_reversals(outputs):
    # Same extrema, reversal rows and residual. Only the unloading slope differs.
    failures = outputs(
        "0\n4\n3\n2\n0\n",
        "0\n4\n2.5\n2\n0\n",
        parity_mode="response",
        strict_until_step=1,
        parity_mode_reason="Roundoff changes unloading.",
    )
    assert len(failures) == 1
    assert "pointwise column 1 at step 3" in failures[0]


@pytest.mark.parametrize(("torque", "passes"), [(0.05, True), (0.2, False)])
def test_response_scales_torque_by_moment_group(outputs, torque, passes):
    failures = outputs(
        "10000 100 0 1e-10\n10000 80 0 1e-10\n",
        f"10000 100 0 1e-10\n10000 80 0 {torque}\n",
        recorder={
            "type": "section_force",
            "elements": [1],
            "section": 1,
            "output": "section",
            "file": "section_ele1_sec1.out",
        },
        model={"ndm": 3},
        elements=[{"id": 1, "type": "forceBeamColumn"}],
        parity_mode="response",
        strict_until_step=1,
        parity_mode_reason="The linear solver changes the nominally zero torque.",
    )
    if passes:
        assert not failures
    else:
        assert any("residual column 4" in failure for failure in failures)


@pytest.mark.parametrize("kind", ["section_force", "section_deformation"])
def test_response_shares_section_scale_along_same_beam(tmp_path, kind):
    reference = tmp_path / "reference"
    actual = tmp_path / "strut"
    reference.mkdir()
    actual.mkdir()
    recorders = [
        {"type": kind, "elements": [1], "section": 1, "output": "end_i"},
        {"type": kind, "elements": [1], "section": 5, "output": "end_j"},
        {"type": kind, "elements": [2], "section": 1, "output": "other"},
    ]
    for file, peak in (
        ("end_i_ele1_sec1.out", 1e-9),
        ("end_j_ele1_sec5.out", 100),
        ("other_ele2_sec1.out", 1e-9),
    ):
        text = f"0 0 0 0\n1000 {peak} 0 0\n"
        (reference / file).write_text(text)
        (actual / file).write_text(text)
    case = {
        "model": {"ndm": 3},
        "elements": [{"id": i, "type": "forceBeamColumn"} for i in (1, 2)],
        "recorders": recorders,
        "parity_mode": "response",
        "strict_until_step": 1,
        "parity_mode_reason": "The linear solver perturbs the unloaded section.",
    }
    (actual / "end_i_ele1_sec1.out").write_text("0 0 0 0\n1000 0 0 0.05\n")
    assert not compare_case._compare_output_dirs(case, reference, actual)
    (actual / "other_ele2_sec1.out").write_text("0 0 0 0\n1000 0 0 0.05\n")
    failures = compare_case._compare_output_dirs(case, reference, actual)
    assert failures and all("element 2" in failure for failure in failures)
    (actual / "end_i_ele1_sec1.out").write_text("0 0 0 0\n1000 0 0 0.2\n")
    failures = compare_case._compare_output_dirs(case, reference, actual)
    assert any("element 1 section 1 residual column 4" in f for f in failures)


def test_response_keeps_envelope_tables_strict(tmp_path):
    reference = tmp_path / "reference"
    actual = tmp_path / "strut"
    for directory in (reference, actual):
        directory.mkdir()
        (directory / "node_disp_node1.out").write_text("1\n2\n1\n2\n")
    envelope = {
        "type": "raw_table",
        "file": "env.out",
        "category": "envelope_node_displacement",
    }
    case = {
        "parity_mode": "response",
        "strict_until_step": 3,
        "parity_mode_reason": "Roundoff changes yielding.",
        "recorders": [{"type": "node_displacement", "nodes": [1]}, envelope],
    }
    (reference / "env.out").write_text("-1\n2\n2\n")
    (actual / "env.out").write_text("-1\n2\n2\n")
    assert not compare_case._compare_output_dirs(case, reference, actual)
    (actual / "env.out").write_text("-1\n2.0001\n2\n")
    assert compare_case._compare_output_dirs(case, reference, actual)
