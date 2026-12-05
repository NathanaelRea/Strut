"""Check the line limit on GitHub Actions run steps."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_LINES = 3


def _field(node: Node | None, name: str) -> Node | None:
    if isinstance(node, MappingNode):
        for key, value in node.value:
            if isinstance(key, ScalarNode) and key.value == name:
                return value
    return None


def run_scripts(source: str, *, composite: bool) -> Iterator[tuple[int, str, str]]:
    # Compose nodes to keep source locations and decoded scalar text.
    document = yaml.compose(source, Loader=yaml.BaseLoader)
    if composite:
        step_groups = [_field(document, "runs")]
    else:
        jobs = _field(document, "jobs")
        step_groups = (
            [job for _, job in jobs.value] if isinstance(jobs, MappingNode) else []
        )

    for group in step_groups:
        steps = _field(group, "steps")
        if not isinstance(steps, SequenceNode):
            continue
        for step in steps.value:
            if not isinstance(step, MappingNode):
                continue
            for key, value in step.value:
                if (
                    isinstance(key, ScalarNode)
                    and key.value == "run"
                    and isinstance(value, ScalarNode)
                ):
                    name = _field(step, "name") or _field(step, "id")
                    label = (
                        name.value if isinstance(name, ScalarNode) else "<unnamed step>"
                    )
                    yield key.start_mark.line + 1, label, value.value


def script_line_count(script: str) -> int:
    script = script.removesuffix("\n")
    return script.count("\n") + 1 if script else 0


def main(root: Path = REPO_ROOT) -> int:
    github = root / ".github"
    paths = (
        (github.glob("workflows/*.y*ml"), False),
        (github.glob("actions/**/action.y*ml"), True),
    )
    status = 0
    for files, composite in paths:
        for path in sorted(files):
            relative_path = path.relative_to(root)
            try:
                for line, name, script in run_scripts(
                    path.read_text(encoding="utf-8"), composite=composite
                ):
                    lines = script_line_count(script)
                    if lines > MAX_LINES:
                        print(
                            f"{relative_path}:{line}: {name}: {lines} lines (max {MAX_LINES})",
                            file=sys.stderr,
                        )
                        status = 1
            except yaml.YAMLError as error:
                print(f"{relative_path}: {error}", file=sys.stderr)
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
