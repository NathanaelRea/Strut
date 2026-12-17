import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from scripts.mojo_target import mojo_include_args


@pytest.mark.self_compiling_mojo
def test_analysis_profile_events(tmp_path):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            *mojo_include_args(),
            "tests/mojo/test_analysis_profile.mojo",
        ],
        cwd=root,
        env={**os.environ, "STRUT_TEST_PROFILE_DIR": str(tmp_path)},
        check=True,
    )

    document = json.loads((tmp_path / "enabled.json").read_text())
    assert document["$schema"] == "https://www.speedscope.app/file-format-schema.json"
    (profile,) = document["profiles"]
    assert profile["type"] == "evented"
    frames = document["shared"]["frames"]
    events = profile["events"]
    assert [(event["type"], frames[event["frame"]]["name"]) for event in events] == [
        ("O", "total"),
        ("O", "solve"),
        ("O", "recorders"),
        ("C", "recorders"),
        ("C", "solve"),
        ("C", "total"),
    ]
    times = [event["at"] for event in events]
    assert times == sorted(times)
    assert profile["startValue"] <= times[0] == times[1]
    assert profile["endValue"] >= times[-1] == times[-2]
    disabled = json.loads((tmp_path / "disabled.json").read_text())
    assert disabled["profiles"][0]["events"] == []


def test_element_type_names_cover_every_tag():
    root = Path(__file__).resolve().parents[2]
    source = (root / "src/mojo/tag_types.mojo").read_text()
    block = source.split("struct ElementTypeTag:", 1)[1].split("\n\n", 1)[0]
    tags = dict(re.findall(r"comptime (\w+) = (\d+)", block))
    count = int(tags.pop("Count"))
    names = source.split("def element_type_tag_name(", 1)[1].split("\n\n\n", 1)[0]
    named = set(re.findall(r"tag == ElementTypeTag\.(\w+):", names))
    values = {name: int(value) for name, value in tags.items()}
    assert count == max(values.values()) + 1
    assert named == set(values) - {"Unknown"}
