from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ab_compare


def _fake_solver(path: Path, analysis_us: int, iterations: int) -> Path:
    phases = {
        "analysis_us": analysis_us,
        "total_case_us": analysis_us,
        "global_nonlinear_iterations": iterations,
    }
    body = (
        "import sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'disp.out').write_text('0.0 1.0\\n')\n"
        f"(out / 'analysis_time_us.txt').write_text('{analysis_us}\\n')\n"
        f"(out / 'phase_times_us.json').write_text({json.dumps(phases)!r})\n"
    )
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _main(monkeypatch, tmp_path, *extra: str) -> tuple[int, list]:
    base = _fake_solver(tmp_path / "base", 100_000, 40)
    cand = _fake_solver(tmp_path / "cand", 50_000, 45)
    case = tmp_path / "case.json"
    case.write_text("{}", encoding="utf-8")
    out = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ab_compare.py",
            "--baseline",
            str(base),
            "--candidate",
            str(cand),
            "--no-validation-cases",
            "--extra-json",
            str(case),
            "--repeat",
            "2",
            "--json-out",
            str(out),
            *extra,
        ],
    )
    code = ab_compare.main()
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_count_changes_print_by_default_and_times_with_phases(
    tmp_path, monkeypatch, capsys
):
    code, results = _main(monkeypatch, tmp_path)
    assert code == 0
    printed = capsys.readouterr().out
    assert "Count changes (baseline, candidate):" in printed
    assert "global_nonlinear_iterations" in printed
    assert "analysis_us ms" not in printed

    (entry,) = results
    changes = entry["phase_changes"]
    material = {row["key"]: row for row in changes["material"]}
    assert material["global_nonlinear_iterations"]["delta"] == 5
    assert material["analysis_us"]["delta_pct"] == -50.0
    assert entry["baseline"]["phases"]["runs"] == 2
    assert entry["candidate"]["resource_usage"]["peak_rss_mib"] > 0
    assert changes["resource_usage"]["peak_rss_mib"]["baseline"] > 0

    _main(monkeypatch, tmp_path, "--phases")
    printed = capsys.readouterr().out
    assert "Phase, count and resource changes" in printed
    assert "analysis_us ms" in printed
    assert "-50.0%" in printed


def _recorder_rows(tmp_path):
    base, cand = tmp_path / "base", tmp_path / "candidate"
    base.mkdir()
    (cand / "history").mkdir(parents=True)
    (base / "force_ele9.out").write_text("1 2\n4 5\n")
    (base / "force_ele2.out").write_text("3\n6\n")
    combined = cand / "history" / "force.txt"
    combined.write_text("0.1 1 2 3\n0.2 4 5 6\n")
    recorders = [
        {
            "type": "element_force",
            "output": "force",
            "raw_path": "history/force.txt",
            "elements": [tag],
            "include_time": True,
        }
        for tag in (9, 2)
    ]
    return base, cand, combined, recorders


def test_legacy_tcl_layout_uses_declared_order_and_legacy_column_widths(
    tmp_path, monkeypatch
):
    base, cand, _, recorders = _recorder_rows(tmp_path)
    candidate = tmp_path / "solver"

    def dump_metadata(command, *, timeout, env):
        assert command[:4] == [
            str(candidate),
            "--input-tcl",
            "model.tcl",
            "--dump-recorders",
        ]
        assert len(command) == 5
        Path(command[-1]).write_text(json.dumps({"recorders": recorders}))
        return SimpleNamespace(timed_out=False, returncode=0)

    monkeypatch.setattr(ab_compare.bench_metrics, "run_child", dump_metadata)
    assert ab_compare._compare_solver_outputs(
        base,
        cand,
        1e-6,
        1e-9,
        baseline=candidate,
        candidate=candidate,
        input_args=["--input-tcl", "model.tcl"],
        timeout=10,
    ) == (True, 0.0, "")


@pytest.mark.parametrize(
    ("payload", "detail"),
    [
        ("0.1 1 2 3\n0.2 4 5 7\n", "force_ele2.out row 1"),
        ("0.1 1 2 3\n", "row count"),
        ("0.1 1 2 3\n0.2 4 5 6 7\n", "row 1 width"),
        ("0.1 1 2 3\n4 5 6\n", "row 1 width"),
        ("0.1 1 2 3\nNaN 4 5 6\n", "non-finite"),
        ("0.1 1 2 3\n0.2 4 invalid 6\n", "invalid numeric row"),
    ],
)
def test_legacy_tcl_layout_reports_invalid_or_different_values(
    tmp_path, payload, detail
):
    base, cand, combined, recorders = _recorder_rows(tmp_path)
    combined.write_text(payload)
    ok, _, message = ab_compare._compare_outputs(
        base, cand, 1e-6, 1e-9, base_recorders=recorders, candidate_recorders=recorders
    )
    assert not ok
    assert detail in message


def test_legacy_tcl_envelope_uses_time_value_pairs(tmp_path):
    base, cand, combined, recorders = _recorder_rows(tmp_path)
    (base / "force_ele9.out").write_text("-1 -2\n4 5\n4 5\n")
    (base / "force_ele2.out").write_text("-3\n2\n3\n")
    combined.write_text("0.1 -1 0.1 -2 0.2 -3\n0.2 4 0.2 5 0.1 2\n0.2 4 0.2 5 0.2 3\n")
    for recorder in recorders:
        recorder["type"] = "envelope_element_force"
    assert ab_compare._compare_outputs(
        base, cand, 1e-6, 1e-9, base_recorders=recorders, candidate_recorders=recorders
    ) == (True, 0.0, "")


@pytest.mark.parametrize("change", ["missing", "extra", "ambiguous", "reordered"])
def test_legacy_tcl_layout_requires_every_output_to_match_uniquely(tmp_path, change):
    base, cand, combined, recorders = _recorder_rows(tmp_path)
    legacy = recorders.copy()
    if change == "reordered":
        legacy.reverse()
    elif change == "missing":
        (base / "force_ele2.out").unlink()
    elif change == "extra":
        (cand / "unexpected.out").touch()
    else:
        alias = "history/duplicate.txt"
        (cand / alias).write_text(combined.read_text())
        recorders.append(dict(recorders[0], raw_path=alias))
    ok, worst, message = ab_compare._compare_outputs(
        base, cand, 1e-6, 1e-9, base_recorders=legacy, candidate_recorders=recorders
    )
    assert not ok
    assert math.isinf(worst)
    assert "output file sets differ" in message


def test_changed_section_category_uses_legacy_name_and_reports_extra_stream(tmp_path):
    base, cand, combined, recorders = _recorder_rows(tmp_path)
    (base / "force_ele9.out").rename(base / "force_ele9_sec1.out")
    legacy = [dict(recorders[0], type="section_force", sections=[1]), recorders[1]]

    def compare():
        return ab_compare._compare_outputs(
            base, cand, 1e-6, 1e-9, base_recorders=legacy, candidate_recorders=recorders
        )

    assert compare() == (True, 0.0, "")
    (cand / "history" / "extra.out").touch()
    combined.write_text("0.1 1 2 3\n0.2 4 5 7\n")
    ok, _, detail = compare()
    assert not ok
    assert "history/extra.out" in detail and "force_ele2.out row 1" in detail


def test_matching_nested_output_paths_are_compared(tmp_path):
    base, cand = tmp_path / "base", tmp_path / "candidate"
    for directory in (base, cand):
        (directory / "history").mkdir(parents=True)
        (directory / "force.out").write_text("3\n")
        (directory / "history" / "force.out").write_text("5\n")

    assert ab_compare._compare_outputs(base, cand, 1e-6, 1e-9) == (True, 0.0, "")
    (cand / "history" / "force.out").write_text("6\n")
    ok, _, detail = ab_compare._compare_outputs(base, cand, 1e-6, 1e-9)
    assert not ok
    assert "history/force.out row 0" in detail


def test_nested_output_path_mismatch_triggers_tcl_metadata(tmp_path, monkeypatch):
    base, cand = tmp_path / "base", tmp_path / "candidate"
    base.mkdir()
    (cand / "history").mkdir(parents=True)
    (cand / "history" / "extra.out").touch()
    metadata_requests = []

    def dump_metadata(command, *, timeout, env):
        metadata_requests.append(command[0])
        Path(command[-1]).write_text('{"recorders": []}')
        return SimpleNamespace(timed_out=False, returncode=0)

    monkeypatch.setattr(ab_compare.bench_metrics, "run_child", dump_metadata)
    ok, _, detail = ab_compare._compare_solver_outputs(
        base,
        cand,
        1e-6,
        1e-9,
        baseline=tmp_path / "baseline_solver",
        candidate=tmp_path / "candidate_solver",
        input_args=["--input-tcl", "model.tcl"],
        timeout=10,
    )
    assert not ok
    assert "history/extra.out" in detail
    assert metadata_requests == [
        str(tmp_path / "baseline_solver"),
        str(tmp_path / "candidate_solver"),
    ]
