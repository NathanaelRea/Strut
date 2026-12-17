import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import plot_markdown_benchmarks as report


def write_json(path, value):
    path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize(
    "updates",
    [
        {"matches_reference": False},
        {"ranks": 4},
        {"times_s": [1, 2]},
        {"times_s": [1, 2, True]},
        {"times_s": [1, 2, float("nan")]},
    ],
)
def test_sp_summary_checks_runs_and_parity(tmp_path, updates):
    payload = {"matches_reference": True, "ranks": 8, "times_s": [15, 16, 14]}
    path = write_json(tmp_path / "sp.json", payload | updates)
    with pytest.raises(ValueError, match="OpenSeesSP"):
        report.load_sp_summary(path)


def test_sp_report_uses_mpi_baseline_for_eight_core_speedups(tmp_path):
    case = {"dofs": 100, "group_tcl_recorders": True}
    strut = {"strut_single_thread": {"median_s": 20}, "strut": {"median_s": 10}}
    tower = {
        "cases": [dict(case, name=report.MEGATALL_CASE, **strut)],
        "metadata": {"runner": {"strut_threads": "8"}},
        "repeat": 3,
        "mode": "wall_time",
    }
    umfpack = {
        "cases": [
            dict(
                case,
                name=report.MEGATALL_CASE + "_umfpack",
                opensees={"median_s": 200},
            )
        ],
        "metadata": {
            "runner": {
                "opensees_thread_env": {
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                }
            }
        },
        "repeat": 3,
        "mode": "wall_time",
    }
    validation = {"cases": [dict(name="frame", opensees={"median_s": 100}, **strut)]}
    target = report.write_opensees_examples_markdown(
        results_path=write_json(tmp_path / "validation.json", validation),
        output_path=tmp_path / "report.md",
        large_results_paths=(write_json(tmp_path / "tower.json", tower),),
        umfpack_results_path=write_json(tmp_path / "umfpack.json", umfpack),
        sp_results_path=write_json(
            tmp_path / "sp.json",
            {"matches_reference": True, "ranks": 8, "times_s": [150, 160, 140]},
        ),
    )
    markdown = target.read_text()
    assert "| OpenSeesSP (patched + optimized) |" in markdown
    assert '"OpenSeesSP (patched + optimized)"' in markdown
    assert "15.0x faster" in markdown
    assert "10.0x faster" in markdown
    assert "Drift is reconstructed from nodal displacements" in markdown
    assert "../benchmark/README.md#openseessp-on-megatall" in markdown
    validation_row = next(
        line for line in markdown.splitlines() if "Validation suite, " in line
    )
    assert " — |" in validation_row
    assert "15.0x faster" not in validation_row
