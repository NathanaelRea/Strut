import json
import os
import tempfile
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


CALIBRATION_DEFAULTS = MOJO_SRC / "tuning/calibration.json"
GENERATED = MOJO_SRC.parents[1] / "build/strut/generated"


def calibration_module(source: Path, output: Path) -> Path:
    """Expose shared JSON settings to Mojo without runtime I/O in the solver."""
    settings = json.loads(source.read_text(encoding="utf-8"))
    lines = []
    for key in (
        "GPU_FIBER_MAX_SLOTS",
        "HYBRID_CALIBRATION_STEPS",
        "BANDWIDTH_CALIBRATION_STEPS",
    ):
        value = settings[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        lines.append(f"comptime {key} = {value}")
    shares = settings["HYBRID_PREFIX_PERCENTAGES"]
    if (
        not isinstance(shares, list)
        or not shares
        or not all(type(value) is int and 0 < value < 100 for value in shares)
    ):
        raise ValueError(
            "HYBRID_PREFIX_PERCENTAGES must contain integer percentages from 1 to 99"
        )
    lines.append(f"comptime HYBRID_PREFIX_PERCENTAGES = {tuple(shares)}")
    content = "\n".join(lines) + "\n"
    target = output / "calibration_defaults.mojo"
    if target.is_file() and target.read_text(encoding="utf-8") == content:
        return output
    output.mkdir(parents=True, exist_ok=True)
    # Concurrent test workers must always see a complete module.
    with tempfile.NamedTemporaryFile("w", dir=output, delete=False) as handle:
        handle.write(content)
    os.replace(handle.name, target)
    return output


def mojo_include_args(*, gpu: bool = False) -> list[str]:
    """Return the include paths, selecting the GPU or CPU-only `strut_gpu` package.

    CPU builds use a stand-in package so they never import the optional MAX GPU APIs.
    """
    target = "device" if gpu else "host"
    generated = calibration_module(CALIBRATION_DEFAULTS, GENERATED)
    return [
        "-I",
        str(generated),
        "-I",
        str(MOJO_SRC),
        "-I",
        str(MOJO_SRC / "gpu_targets" / target),
    ]


if __name__ == "__main__":
    # Standalone Mojo benchmarks need the same include directory as solver builds.
    print(calibration_module(CALIBRATION_DEFAULTS, GENERATED))
