#!/usr/bin/env python3
"""Measure how many OpenSees Tcl model commands Strut supports, per category.

The denominator is every element, uniaxialMaterial, nDMaterial and section
factory that the pinned OpenSees Tcl binary accepts. Candidate names come from
the Tcl dispatch code and the interpreter function maps in
``docs/agent-reference/OpenSees/SRC``. Names in one dispatch condition, or
mapped to one factory function, count as one family. Each name is probed in its
own OpenSees process, and a family counts when the binary recognizes any of its
names. A family is supported when the native Strut Tcl front end recognizes any of its
names.

Prints the coverage Mermaid chart. ``--update-doc`` rewrites the chart in
docs/supported-commands.md in place, and ``--json PATH`` writes the per-family results.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from solver_runner import find_solver

SOURCE_FILES = {
    "element": (
        "element/TclElementCommands.cpp",
        "interpreter/OpenSeesElementCommands.cpp",
    ),
    "uniaxialMaterial": (
        "material/uniaxial/TclModelBuilderUniaxialMaterialCommand.cpp",
        "interpreter/OpenSeesUniaxialMaterialCommands.cpp",
    ),
    "nDMaterial": (
        "material/nD/TclModelBuilderNDMaterialCommand.cpp",
        "interpreter/OpenSeesNDMaterialCommands.cpp",
    ),
    "section": (
        "material/section/TclModelBuilderSectionCommand.cpp",
        "interpreter/OpenSeesSectionCommands.cpp",
    ),
}
LABELS = {
    "element": "Elements",
    "uniaxialMaterial": "Uniaxial materials",
    "nDMaterial": "nD materials",
    "section": "Sections",
}
# Factories that the binary recognizes but that only print a notice and fail.
WITHDRAWN_MARKERS = ("temporarily removed", "NOT DEFINED IN THIS VERSION")
WITHDRAWN_NAMES = {("nDMaterial", "PlaneStressUserMaterial")}
COVERAGE_CHART = re.compile(r"```mermaid\nxychart-beta\n.*?```", re.DOTALL)


def dispatch_groups(text: str) -> list[list[str]]:
    groups = []
    for match in re.finditer(r"\bif\s*\(((?:[^{};]|\n)*?)\)\s*\{", text):
        names = re.findall(r'strcmp\(\s*argv\[1\]\s*,\s*"([^"]+)"\s*\)', match.group(1))
        if names:
            groups.append(names)
    return groups


def function_map_groups(text: str) -> list[list[str]]:
    by_function: dict[str, list[str]] = {}
    pattern = r'make_pair\(\s*"([^"]+)"\s*,\s*&?\s*(\w+)\s*\)'
    for name, function in re.findall(pattern, text):
        by_function.setdefault(function, []).append(name)
    return list(by_function.values())


def families(source_root: Path, kind: str) -> list[list[str]]:
    tcl_file, interpreter_file = (source_root / f for f in SOURCE_FILES[kind])
    groups = dispatch_groups(tcl_file.read_text(errors="ignore"))
    if interpreter_file.exists():
        for names in function_map_groups(interpreter_file.read_text(errors="ignore")):
            existing = next((g for g in groups if set(g) & set(names)), None)
            if existing is None:
                groups.append(names)
            else:
                existing.extend(n for n in names if n not in existing)
    return groups


def opensees_binary() -> Path:
    command = (
        'source "$1" && strut_resolve_opensees_binary OpenSees "${OPENSEES_BIN:-}"'
    )
    output = subprocess.check_output(
        ["bash", "-c", command, "bash", str(SCRIPT_DIR / "opensees_env.sh")], text=True
    )
    return Path(output.strip())


def opensees_accepts(binary: Path, kind: str, name: str) -> bool:
    if (kind, name) in WITHDRAWN_NAMES:
        return False
    script = f"model basic -ndm 2 -ndf 3\nset r [catch {{{kind} {name} 1 1 2}} m]\nputs RC=$r\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.tcl"
        path.write_text(script)
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        try:
            result = subprocess.run(
                [binary, path],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return True
    body = (result.stdout + result.stderr).split("copyright.html)")[-1]
    if any(marker in body for marker in WITHDRAWN_MARKERS):
        return False
    unknown = (
        f"of type {name} not known",
        f"could not create uniaxialMaterial {name}\n",
        f"could not create nDMaterial: {name}1",
        f"could not create section {name}\n",
    )
    lines = [
        line
        for line in body.splitlines()
        if line.strip()
        and not line.startswith("checking library")
        and not line.startswith("RC=")
    ]
    return not (any(m in body + "\n" for m in unknown) and len(lines) <= 1)


def strut_accepts(solver: Path, kind: str, name: str) -> bool:
    for ndm, ndf in ((2, 3), (3, 6), (2, 2), (3, 3), (2, 1)):
        first, second = ("0 0", "1 0") if ndm == 2 else ("0 0 0", "1 0 0")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.tcl"
            path.write_text(
                f"model basic -ndm {ndm} -ndf {ndf}\nnode 1 {first}\nnode 2 {second}\n"
                f"{kind} {name} 1 1 2\n"
            )
            probe = subprocess.run(
                [
                    solver,
                    "--input-tcl",
                    path,
                    "--dump-case-input",
                    path.with_suffix(".txt"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if probe.returncode != 0 and not probe.stderr.startswith(
                "native Tcl error: "
            ):
                raise RuntimeError(
                    f"Strut probe for {kind} {name} failed: {probe.stderr}"
                )
            unknown = {
                "element": "element type",
                "section": "section type",
                "nDMaterial": "nDMaterial",
                "uniaxialMaterial": "uniaxial material",
            }[kind]
            if f"{kind}: unsupported {unknown} {name}" not in probe.stderr:
                return True
    return False


def measure(source_root: Path, binary: Path) -> dict[str, list[dict]]:
    groups = {kind: families(source_root, kind) for kind in SOURCE_FILES}
    names = sorted({(k, n) for k, gs in groups.items() for g in gs for n in g})
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        accepted = dict(
            zip(names, pool.map(lambda kn: opensees_accepts(binary, *kn), names))
        )
    solver = find_solver(REPO_ROOT)
    results = {}
    for kind, kind_groups in groups.items():
        rows = []
        for group in kind_groups:
            live = [n for n in group if accepted[(kind, n)]]
            if live:
                supported = any(strut_accepts(solver, kind, n) for n in live)
                rows.append({"names": live, "supported": supported})
        results[kind] = rows
    return results


def mermaid_chart(results: dict[str, list[dict]]) -> str:
    labels, values = [], []
    for kind, rows in results.items():
        supported = sum(row["supported"] for row in rows)
        labels.append(f'"{LABELS[kind]} ({supported}/{len(rows)})"')
        values.append(str(round(100 * supported / len(rows))))
    return (
        "```mermaid\nxychart-beta\n"
        '    title "OpenSees 3.8.0 Tcl commands that Strut supports (%)"\n'
        f"    x-axis [{', '.join(labels)}]\n"
        '    y-axis "Supported (%)" 0 --> 100\n'
        f"    bar [{', '.join(values)}]\n```"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update-doc", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    source_root = REPO_ROOT / "docs" / "agent-reference" / "OpenSees" / "SRC"
    if not source_root.is_dir():
        raise SystemExit(
            "missing OpenSees source; run: uv run scripts/setup_reference_data.py"
        )
    results = measure(source_root, opensees_binary())
    chart = mermaid_chart(results)
    print(chart)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")
    if args.update_doc:
        doc = REPO_ROOT / "docs/supported-commands.md"
        text = doc.read_text()
        if not COVERAGE_CHART.search(text):
            raise SystemExit(
                "docs/supported-commands.md has no xychart-beta block to replace"
            )
        doc.write_text(COVERAGE_CHART.sub(lambda _: chart, text, count=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
