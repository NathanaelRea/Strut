"""Expected typed inputs and recorder outputs captured from the Python oracle."""

import gzip
import hashlib
import json
import os
from pathlib import Path

GOLDENS = Path(__file__).with_name("native_tcl_goldens")


def read_golden(kind: str) -> bytes:
    node_id = os.environ["PYTEST_CURRENT_TEST"].removesuffix(" (call)")
    test_name = node_id.split("::")[-1].split("[")[0]
    digest = hashlib.sha256(node_id.encode()).hexdigest()[:12]
    path = GOLDENS / f"{test_name}-{digest}.{kind}"
    if path.exists():
        return path.read_bytes()
    return gzip.decompress(path.with_name(path.name + ".gz").read_bytes())


def assert_case_input_matches(dump: Path) -> None:
    assert dump.read_bytes() == read_golden("input.txt")


def assert_interactive_matches(output: Path, replay_mode: str | None) -> None:
    expected = json.loads(read_golden("recorders.json"))
    index = output / ".direct_tcl_recorders.json"
    actual_index = json.loads(index.read_text()) if replay_mode else None
    assert actual_index == expected["index"]
    actual = {
        p.relative_to(output).as_posix(): p.read_text()
        for p in output.rglob("*.out")
        if p.relative_to(output).parts[0] != ".strut-session"
    }
    assert actual == expected["files"]
