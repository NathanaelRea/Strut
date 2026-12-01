import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "case",
    [
        "elastic_truss",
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
        env={**os.environ, "STRUT_HEAVY_LOCK": "0"},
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
