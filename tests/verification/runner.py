"""Run an observation in a fresh process and retain its standalone input and output."""

from __future__ import annotations

import hashlib
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = {"strut": "strut.opensees", "opensees": "openseespy.opensees"}


class ProbeError(RuntimeError):
    """No trustworthy observation was obtained."""


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def deck_path(script: str, *, python=False) -> str:
    digest = hashlib.sha256(script.encode()).hexdigest()
    return f"decks/{digest}" + (".py" if python else ".tcl")


def parse_row(stdout: str, stderr: str) -> list[float]:
    lines = (stdout + "\n" + stderr).splitlines()
    for line in lines:
        if re.search(r"\b(?:warning|error)\b", line, re.IGNORECASE):
            raise ProbeError(line.strip())
    rows = [line[4:].split() for line in lines if line.startswith("ROW ")]
    if len(rows) != 1 or not rows[0]:
        raise ProbeError(f"Expected one nonempty ROW, got {len(rows)}")
    try:
        values = list(map(float, rows[0]))
    except ValueError as exc:
        raise ProbeError("Nonnumeric ROW") from exc
    if not all(map(math.isfinite, values)):
        raise ProbeError("Nonfinite ROW")
    return values


def tcl_binary(engine: str) -> Path:
    if engine == "strut":
        return ROOT / "build/strut/strut"
    from scripts.setup_opensees import env_prefix

    return env_prefix() / "bin/OpenSees"


def python_extension(engine: str) -> Path:
    if engine == "strut":
        return ROOT / "src/python/strut/_native.so"
    if metadata.version("openseespy") != "3.8.0.0":
        raise ProbeError("Expected openseespy==3.8.0.0")
    return Path(
        metadata.distribution("openseespylinux").locate_file(
            "openseespylinux/opensees.so"
        )
    )


class Runner:
    def __init__(self, engine: str, output: Path):
        self.engine = engine
        self.output = output
        self.environment = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        if platform.machine() == "x86_64":
            self.environment["OPENBLAS_CORETYPE"] = "Haswell"
        self.binaries = {}
        self.observations = []

    def _command(self, python: bool, deck: Path) -> list[str]:
        language = "python" if python else "tcl"
        if language not in self.binaries:
            binary = (
                python_extension(self.engine) if python else tcl_binary(self.engine)
            )
            if not binary.is_file():
                raise ProbeError(
                    f"Missing {binary}. See docs/verification.md for setup."
                )
            self.binaries[language] = {"path": str(binary), "sha256": sha256(binary)}
        if python:
            return [sys.executable, "-I", str(deck), MODULES[self.engine]]
        exe = self.binaries[language]["path"]
        if self.engine == "opensees":
            return [exe, str(deck)]
        return [
            exe,
            "--interactive-tcl",
            str(deck),
            "--replay-mode",
            "live",
            "--output",
            "out",
        ]

    def tcl(self, script: str) -> list[float]:
        return self._run(script, python=False)

    def python(self, script: str) -> list[float]:
        return self._run(script, python=True)

    def _run(self, script: str, *, python: bool) -> list[float]:
        deck = self.output / deck_path(script, python=python)
        deck.parent.mkdir(exist_ok=True)
        if not deck.exists():
            deck.write_bytes(script.encode())
        record = {"deck": str(deck.relative_to(self.output))}
        self.observations.append(record)
        command = self._command(python, deck.resolve())
        with tempfile.TemporaryDirectory() as cwd:
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    cwd=cwd,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=20,
                    env={**os.environ, **self.environment},
                )
            except subprocess.TimeoutExpired as exc:
                record.update(
                    stdout=(exc.stdout or b"").decode(errors="replace"),
                    stderr=(exc.stderr or b"").decode(errors="replace"),
                )
                raise ProbeError("Probe timed out after 20 s") from exc
        record.update(
            returncode=result.returncode, stdout=result.stdout, stderr=result.stderr
        )
        if result.returncode:
            raise ProbeError(f"{self.engine} exited with status {result.returncode}")
        if not python and self.engine == "opensees":
            banner = re.search(r"Version\s+(\S+)", result.stdout + result.stderr)
            if not banner or banner[1] != "3.8.0":
                raise ProbeError("Expected the OpenSees 3.8.0 Tcl banner")
        row = parse_row(result.stdout, result.stderr)
        record["row"] = row
        return row
