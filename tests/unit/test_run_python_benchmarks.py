import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "case",
    [
        "elastic_truss",
        pytest.param(
            "source_example1_1",
            marks=[
                pytest.mark.source_example,
                pytest.mark.requires_pinned_fixtures(
                    "upstream/OpenSeesSource/EXAMPLES"
                ),
            ],
        ),
        str(
            ROOT
            / "tests/validation/elastic_beam_cantilever/elastic_beam_cantilever.json"
        ),
    ],
)
def test_python_benchmark_checks_both_engines(tmp_path, case):
    pytest.importorskip("strut.opensees")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_python_benchmarks.py"),
            "--case",
            case,
            "--warmup",
            "0",
            "--repeat",
            "1",
            "--output-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "summary.json").read_text())
    expected_name = Path(case).stem
    (case,) = summary["cases"]
    assert case["name"] == expected_name
    assert case["parity"] == "pass"
    assert all(len(case[engine]["samples"]) == 1 for engine in ("openseespy", "strut"))
    assert not summary["failures"]
    with (tmp_path / "summary.csv").open() as handle:
        rows = {row["engine"]: row for row in csv.DictReader(handle)}
    assert rows.keys() == {"openseespy", "strut"}
    for row in rows.values():
        assert 0 < float(row["import_median_s"]) < float(row["startup_median_s"])
        assert float(row["startup_median_s"]) < float(row["median_s"])
        assert row["min_s"] == row["median_s"] == row["max_s"]


@pytest.mark.source_example
@pytest.mark.requires_pinned_fixtures("upstream/OpenSeesSource/EXAMPLES")
def test_opensees_source_python_benchmark_suite(tmp_path):
    pytest.importorskip("strut.opensees")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_python_benchmarks.py"),
            "--benchmark-suite",
            "opensees_source",
            "--warmup",
            "0",
            "--repeat",
            "1",
            "--output-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["metadata"]["benchmark_suite"] == "opensees_source"
    assert {case["name"] for case in summary["cases"]} == {
        "source_bending_quad9n",
        "source_bending_tri6n",
        "source_benchmark_python_sparse",
        "source_benchmark_python_sparse_eigen",
        "source_example1_1",
        "source_example2_1",
        "source_example3_1",
        "source_example3_2",
        "source_example3_3",
        "source_example4_1",
        "source_example5_1",
        "source_example6_1",
        "source_example7_1",
        "source_example8_1",
        "source_example_variable_analysis",
        "source_planeframe_quick_input",
        "source_reliability_bar",
        "source_reliability_portalframe",
        "source_reliability_truss2",
        "source_solverdomainchange",
        "source_triplefrictionpendulumx",
    }
    assert all(case["parity"] == "pass" for case in summary["cases"])
    assert not summary["failures"]
