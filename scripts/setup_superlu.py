"""Build the sequential SuperLU used by Tcl parity with its own BLAS kernels.

OpenSees uses SuperLU's internal triangular solves and matrix-vector products.
Vendor BLAS builds can change the yielding history of pressure-dependent soil.
This dependency lives only in the test cache. Installed Strut uses system libraries.
"""

import fcntl
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from setup_opensees import cache_root, sha256_file

VERSION = "6.0.1"
SHA256 = "6c5a3a9a224cb2658e9da15a6034eed44e45f6963f5a771a6b4562f7afb8f549"
URL = f"https://codeload.github.com/xiaoyeli/superlu/tar.gz/refs/tags/v{VERSION}"


def library_dir() -> Path:
    return cache_root() / "tools" / f"superlu-{VERSION}-internal-blas-v1"


def install() -> None:
    dest = library_dir()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ".superlu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / "libsuperlu.so.6").is_file() and (dest / "libblas.so").is_file():
            return
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            root = Path(tmp)
            archive = root / "superlu.tar.gz"
            urllib.request.urlretrieve(URL, archive)
            if sha256_file(archive) != SHA256:
                raise RuntimeError("SuperLU source checksum mismatch")
            with tarfile.open(archive) as source:
                source.extractall(root, filter="data")
            cmake = ["uvx", "--from", "cmake==3.31.6", "cmake"]
            build = root / "build"
            lib = build / "lib"
            subprocess.run(
                [
                    *cmake,
                    "-S",
                    str(root / f"superlu-{VERSION}"),
                    "-B",
                    str(build),
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_C_STANDARD=11",
                    "-DCMAKE_C_FLAGS=-ffp-contract=off",
                    "-DBUILD_SHARED_LIBS=ON",
                    "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
                    f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={lib}",
                    "-Denable_internal_blaslib=ON",
                    "-DTPL_ENABLE_INTERNAL_BLASLIB=ON",
                    "-Denable_tests=OFF",
                    "-Denable_examples=OFF",
                ],
                check=True,
            )
            subprocess.run(
                [*cmake, "--build", str(build), "--target", "superlu", "-j4"],
                check=True,
            )
            if dest.exists():
                shutil.rmtree(dest)
            lib.rename(dest)


if __name__ == "__main__":
    install()
