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


_V4_FLAGS = frozenset(("avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"))


def _common_flags(cpuinfo: str) -> set[str]:
    processors = []
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "flags":
            flags = set(value.split())
            if "abm" in flags:
                flags.add("lzcnt")
            processors.append(flags)

    return set.intersection(*processors) if processors else set()


def missing_cpu_flags(cpuinfo: str) -> list[str]:
    common_flags = _common_flags(cpuinfo)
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


def bundled_directory(package: Path, *, gpu: bool = False) -> Path:
    v4 = package / "v4"
    if (
        gpu
        or sys.platform != "linux"
        or platform.machine() != "x86_64"
        or not (v4 / "_native.so").is_file()
        or not os.access(v4 / "strut", os.X_OK)
    ):
        return package
    try:
        flags = _common_flags(_CPUINFO.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return package
    # Linux exposes AVX-512 flags when the kernel supports its extended state.
    # Requiring the full set on all processors also covers later migration.
    return (
        v4 if _V4_FLAGS.issubset(flags) and set(_REQUIRED_FLAGS) <= flags else package
    )
