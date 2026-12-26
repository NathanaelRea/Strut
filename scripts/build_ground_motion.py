"""Build and cache the standalone CPU ground-motion library."""

import fcntl
import hashlib
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

from mojo_target import mojo_build_args, mojo_target_args


def build_ground_motion() -> Path:
    root = Path(__file__).resolve().parents[1]
    source = root / "src/mojo/ground_motion/kernels.mojo"
    flags = [*mojo_target_args(), *mojo_build_args()]
    digest = hashlib.sha256(source.read_bytes())
    digest.update(source.with_name("__init__.mojo").read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(repr((version("mojo"), flags)).encode())
    directory = root / "build/strut/ground_motion"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{digest.hexdigest()}.so"
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                library = Path(tmp) / output.name
                subprocess.run(
                    [
                        "mojo",
                        "build",
                        "--emit",
                        "shared-lib",
                        "--num-threads",
                        "1",
                        *flags,
                        "-I",
                        str(root / "src/mojo"),
                        str(source),
                        "-o",
                        str(library),
                    ],
                    cwd=root,
                    check=True,
                )
                library.replace(output)
    return output


if __name__ == "__main__":
    print(build_ground_motion())
