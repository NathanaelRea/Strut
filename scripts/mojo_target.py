import os


# Keep multiply-add contraction disabled, as in the Mojo 0.25.6.1 builds.
MOJO_FP_MODE_ARGS = ("--fp-mode", "contract=off")


def mojo_target_args() -> list[str]:
    """Return the optional CPU architecture used by CI builds and tests."""
    arch = os.environ.get("STRUT_MOJO_ARCH")
    return [f"--march={arch}"] if arch else []
