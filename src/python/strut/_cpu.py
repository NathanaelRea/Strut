"""Check the CPU before loading any Mojo runtime code."""

import os
import platform
import sys
from pathlib import Path

_CPUINFO = Path("/proc/cpuinfo")
_REQUIRED_FLAGS = (
    "avx",
    "avx2",
    "bmi1",
    "bmi2",
    "fma",
    "f16c",
    "movbe",
    "lzcnt",
    "xsave",
)


def missing_cpu_flags(cpuinfo: str) -> list[str]:
    processors = []
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "flags":
            flags = set(value.split())
            if "abm" in flags:
                flags.add("lzcnt")
            processors.append(flags)

    common_flags = set.intersection(*processors) if processors else set()
    return [
        "lzcnt/abm" if flag == "lzcnt" else flag
        for flag in _REQUIRED_FLAGS
        if flag not in common_flags
    ]


def check_cpu() -> None:
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or os.environ.get("STRUT_SKIP_CPU_CHECK") == "1"
    ):
        return
    try:
        missing = missing_cpu_flags(
            _CPUINFO.read_text(encoding="utf-8", errors="replace")
        )
    except OSError:
        return
    if missing:
        raise ImportError(
            "Strut needs an x86-64-v3 CPU (Intel Haswell 2013+ or AMD Zen+). "
            f"Missing CPU flags: {', '.join(missing)}. "
            "Some WSL2 setups hide AVX2. Check with `grep avx2 /proc/cpuinfo`."
        )
