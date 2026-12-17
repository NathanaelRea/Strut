"""Host resource policy checks with synthetic memory counters."""

import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import pytest
from strut import _resources as resources


@pytest.mark.parametrize(
    "used_gib,budget_gib,expected_pool_mib",
    [
        (1, 3, 2560),  # Job budget binds before the desktop reserve.
        (4, 3, 1536),  # The desktop reserve binds first.
        (4, 1.25, 768),
    ],
)
def test_pool_respects_job_budget_and_desktop_reserve(
    used_gib, budget_gib, expected_pool_mib
):
    used = used_gib * resources.GIB
    limit = resources.gpu_vram_limit(8 * resources.GIB, used, budget_gib, 2)
    assert resources.gpu_pool_bytes(limit, used) == expected_pool_mib << 20


def test_staged_guard_loads_policy_without_checkout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    guard = tmp_path / "_gpu_guard.py"
    copyfile(root / "scripts/gpu_guard.py", guard)
    copyfile(resources.__file__, tmp_path / "_resources.py")
    result = subprocess.run(
        [sys.executable, "-S", str(guard), "--help"],
        cwd=tmp_path,
        env={},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--min-free-vram-gib" in result.stdout
