import os
from pathlib import Path

MOJO_SRC = Path(__file__).resolve().parents[1] / "src" / "mojo"


# Keep multiply-add contraction disabled, as in the Mojo 0.25.6.1 builds.
MOJO_FP_MODE_ARGS = ("--fp-mode", "contract=off")


def mojo_target_args() -> list[str]:
    """Return the optional CPU architecture used by CI builds and tests."""
    arch = os.environ.get("STRUT_MOJO_ARCH")
    return [f"--march={arch}"] if arch else []


def mojo_assert_mode() -> str:
    """Return the assertion mode for solver and benchmark binaries."""
    return os.environ.get("STRUT_MOJO_ASSERT", "none")


def mojo_build_args() -> list[str]:
    """Return the shared flags for binaries built outside standalone tests."""
    return [*MOJO_FP_MODE_ARGS, "-D", f"ASSERT={mojo_assert_mode()}"]


def mojo_include_args(*, gpu: bool = False) -> list[str]:
    """Return the include paths, selecting the GPU or CPU-only `strut_gpu` package.

    CPU builds use a stand-in package so they never import the optional MAX GPU APIs.
    """
    target = "device" if gpu else "host"
    return ["-I", str(MOJO_SRC), "-I", str(MOJO_SRC / "gpu_targets" / target)]
