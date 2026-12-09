from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_metrics

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux rusage semantics"
)

ALLOCATE = "b = bytearray(200 * 1024 * 1024); b[::4096] = b'x' * (len(b) // 4096)"


def test_run_child_captures_output_and_exit_code():
    result = bench_metrics.run_child(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        ]
    )
    assert result.returncode == 3
    assert result.stdout == "out\n"
    assert result.stderr == "err\n"
    assert not result.timed_out
    assert set(bench_metrics.USAGE_KEYS) <= set(result.usage)


def test_run_child_drains_large_output_without_deadlock():
    # Far more than a pipe buffer on both streams.
    code = "import sys; sys.stdout.write('x' * 2_000_000); sys.stderr.write('y' * 2_000_000)"
    result = bench_metrics.run_child([sys.executable, "-c", code], timeout=30)
    assert result.returncode == 0
    assert len(result.stdout) == len(result.stderr) == 2_000_000


def test_run_child_times_out_and_kills():
    result = bench_metrics.run_child(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5
    )
    assert result.timed_out
    assert result.usage is None
    assert result.wall_s < 10


@linux_only
def test_run_child_peak_rss_includes_waited_descendants():
    """The wrapper (as perf wraps the solver) waits for its child, so wait4's
    RUSAGE_BOTH figure carries the child's peak."""
    direct = bench_metrics.run_child([sys.executable, "-c", ALLOCATE])
    wrapped = bench_metrics.run_child(
        [
            sys.executable,
            "-c",
            f"import subprocess, sys; subprocess.run([sys.executable, '-c', {ALLOCATE!r}])",
        ]
    )
    for result in (direct, wrapped):
        assert result.returncode == 0
        assert result.usage["peak_rss_mib"] > 190
        assert result.usage["minor_page_faults"] > 40_000


def test_flatten_and_classify_nested_phases():
    numbers, labels = bench_metrics.flatten_phases(
        {
            "analysis_us": 10,
            "tangent_factorizations": 4,
            "linear_solver": "SparseSYM",
            "element_type_timing_us": {"forceBeamColumn2d": 7},
            "element_type_call_counts": {"forceBeamColumn2d": 3},
        }
    )
    assert numbers == {
        "analysis_us": 10,
        "tangent_factorizations": 4,
        "element_type_timing_us.forceBeamColumn2d": 7,
        "element_type_call_counts.forceBeamColumn2d": 3,
    }
    assert labels == {"linear_solver": "SparseSYM"}
    assert bench_metrics.is_time_key("element_type_timing_us.forceBeamColumn2d")
    assert not bench_metrics.is_time_key("element_type_call_counts.forceBeamColumn2d")


def test_aggregate_takes_medians_and_flags_varying_counts():
    summary = bench_metrics.aggregate_phases(
        [
            {"analysis_us": 100, "iterations": 5, "solver": "A"},
            {"analysis_us": 300, "iterations": 5, "solver": "A"},
            {"analysis_us": 200, "iterations": 6, "solver": "B"},
        ]
    )
    assert summary.values["analysis_us"].median == 200
    assert summary.values["analysis_us"].varies
    assert summary.values["iterations"].median == 5
    assert summary.values["iterations"].varies
    assert summary.labels["solver"] == "A | B"


def test_diff_tolerates_keys_missing_on_either_side():
    base = bench_metrics.aggregate_phases([{"analysis_us": 100, "old_key": 1}])
    cand = bench_metrics.aggregate_phases([{"analysis_us": 50, "factor_nnz": 9}])
    rows = {row.key: row for row in bench_metrics.diff_phases(base, cand)}
    assert rows["analysis_us"].delta_pct == pytest.approx(-50.0)
    assert rows["old_key"].cand is None and rows["old_key"].delta is None
    assert rows["factor_nnz"].base is None
    # A key only one side reports is in the diff but never "material".
    assert bench_metrics.material_phases(list(rows.values()), 100, 3.0, 0, 0) == [
        rows["analysis_us"]
    ]


def test_material_phases_needs_relative_absolute_and_share():
    base = bench_metrics.aggregate_phases(
        [
            {
                "total_case_us": 1_000_000,
                "big_us": 500_000,
                "tiny_us": 1_000,
                "small_share_us": 10_000,
                "steady_us": 400_000,
                "iterations": 10,
                "same_count": 3,
            }
        ]
    )
    cand = bench_metrics.aggregate_phases(
        [
            {
                "total_case_us": 1_100_000,
                # +20%: material.
                "big_us": 600_000,
                # +100% but only 1 ms.
                "tiny_us": 2_000,
                # +50% and 5 ms, but under 2% of the total.
                "small_share_us": 15_000,
                # +1%: under the relative floor.
                "steady_us": 404_000,
                "iterations": 11,
                "same_count": 3,
            }
        ]
    )
    rows = bench_metrics.diff_phases(base, cand)
    picked = bench_metrics.material_phases(
        rows, bench_metrics.phase_total_us(base), min_pct=3.0
    )
    assert sorted(row.key for row in picked) == [
        "big_us",
        "iterations",
        "total_case_us",
    ]


def test_material_phases_reports_growth_from_zero():
    base = bench_metrics.aggregate_phases(
        [{"total_case_us": 1_000_000, "output_write_us": 0, "noise_us": 0}]
    )
    cand = bench_metrics.aggregate_phases(
        [{"total_case_us": 1_050_000, "output_write_us": 50_000, "noise_us": 500}]
    )
    picked = bench_metrics.material_phases(
        bench_metrics.diff_phases(base, cand), 1_000_000, min_pct=3.0
    )
    # New work clears the absolute floors without a percentage; a 0.5 ms blip does not.
    assert sorted(row.key for row in picked) == ["output_write_us", "total_case_us"]


def test_label_changes_only_on_shared_differing_labels():
    base = bench_metrics.aggregate_phases([{"solver": "SparseSYM", "old": "x"}])
    cand = bench_metrics.aggregate_phases([{"solver": "UmfPack", "new": "y"}])
    assert bench_metrics.label_changes(base, cand) == {
        "solver": ["SparseSYM", "UmfPack"]
    }


def _usage(rss: float, faults: int, wall: float = 1.0) -> dict:
    return {
        "peak_rss_mib": rss,
        "minor_page_faults": faults,
        "major_page_faults": 0,
        "voluntary_context_switches": 10,
        "involuntary_context_switches": 10,
        "user_cpu_s": 2.0,
        "system_cpu_s": 0.0,
        "wall_s": wall,
        "cpu_utilization": 2.0 / wall,
    }


def test_usage_medians_deltas_and_material_filter():
    base = bench_metrics.aggregate_usage(
        [_usage(100, 10_000), _usage(102, 10_100), _usage(400, 10_050)]
    )
    cand = bench_metrics.aggregate_usage([_usage(150, 10_200)] * 3)
    assert base["peak_rss_mib"] == 102
    diff = bench_metrics.diff_usage(base, cand)
    assert diff["peak_rss_mib"]["delta"] == pytest.approx(48)
    # RSS moved 47% and 48 MiB; faults moved 1%.
    assert sorted(bench_metrics.material_usage(diff)) == ["peak_rss_mib"]
    assert bench_metrics.diff_usage(base, None) is None
    assert bench_metrics.aggregate_usage([]) is None


def test_material_usage_reports_growth_from_zero():
    base = bench_metrics.aggregate_usage([_usage(100, 10_000)])
    many = dict(_usage(100, 10_000), major_page_faults=2_000)
    few = dict(_usage(100, 10_000), major_page_faults=20)
    diff = bench_metrics.diff_usage(base, bench_metrics.aggregate_usage([many]))
    assert diff["major_page_faults"]["delta_pct"] is None
    assert sorted(bench_metrics.material_usage(diff)) == ["major_page_faults"]
    assert bench_metrics.fmt_usage_change(diff["major_page_faults"]) == "new"
    # Under the absolute floor, growth from zero stays quiet.
    diff = bench_metrics.diff_usage(base, bench_metrics.aggregate_usage([few]))
    assert bench_metrics.material_usage(diff) == {}
