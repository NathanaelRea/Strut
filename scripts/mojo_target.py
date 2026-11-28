import os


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
