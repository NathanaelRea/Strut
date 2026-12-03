#!/usr/bin/env python3
"""Measure how many pinned OpenSees model factories Strut supports, per category.

The denominator is every element, uniaxialMaterial, nDMaterial and section
factory that the pinned OpenSees Tcl binary accepts, with verified OpenSeesPy
fallbacks for families unavailable in Tcl. Candidate names come from
the Tcl dispatch code and the interpreter function maps in
``docs/agent-reference/OpenSees/SRC``. Names in one dispatch condition, or
mapped to one factory function, count as one family unless the handler selects
distinct constructors or formulations. Each name is probed in its
own OpenSees process. JSON preserves excluded raw registrations and their reasons.
For the chart, a family counts when the binary recognizes any of its
names. A family is supported when the corresponding native Strut front end
recognizes any released spelling. The JSON report lists unrecognized aliases for partially recognized families.

Prints the coverage Mermaid chart. ``--update-doc`` rewrites the chart in
docs/supported-commands.md in place, ``--update-readme`` updates README.md,
and ``--json PATH`` writes the per-family results.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import inspect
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
TCL_DELEGATES = {
    "uniaxialMaterial": (
        "material/uniaxial/drain/TclDrainMaterialCommand.cpp",
        "material/uniaxial/snap/TclSnapMaterialCommand.cpp",
        "material/uniaxial/PY/TclPyTzQzMaterialCommand.cpp",
    ),
    "section": ("material/section/yieldSurface/TclModelBuilderYS_SectionCommand.cpp",),
}
LABELS = {
    "element": "Elements",
    "uniaxialMaterial": "Uniaxial materials",
    "nDMaterial": "nD materials",
    "section": "Sections",
}
# Factories that the binary recognizes but that only print a notice and fail.
WITHDRAWN_MARKERS = (
    # SRC/runtime/commands/modeling/material/nDMaterial.cpp
    "nDMaterial Bidirectional is now a section model",
    "temporarily removed",
    "NOT DEFINED IN THIS VERSION",
    "is no longer available",
    "source code not available in this version",
)
UNAVAILABLE_NAMES = {
    # Both pinned front ends lack a constructor. The Tcl factory always returns TCL_ERROR.
    ("uniaxialMaterial", "PlateBearingConnectionThermal"),
    ("nDMaterial", "PlaneStressUserMaterial"),
    # SRC/runtime/commands/modeling/material/material.hpp guards both names
    # with _HAVE_Faria1998. The pinned Tcl and OpenSeesPy releases omit them.
    ("nDMaterial", "Faria1998"),
    ("nDMaterial", "Concrete"),
    # The trial law uses the unavailable MAT_CMM stub in
    # SRC/material/nD/matCMM/MaterialCMM.cpp without _HAVE_MAT_CMM.
    ("nDMaterial", "MaterialCMM"),
    # The release dispatches to TclModelBuilder_addBrick, but its constructor is
    # guarded by _FLBrick. A valid eight-node material-backed probe is rejected.
    ("element", "flBrick"),
    # The Python 3D dispatch wrapper in OpenSeesElementCommands.cpp calls itself.
    # A valid model never returns from the factory. Tcl does not register the name.
    ("element", "dispBeamColumn3dID"),
    # TclElement2dYS.cpp has no constructors for these two variants.
    ("element", "inelastic2dYS04"),
    ("element", "inelastic2dYS05"),
    # DrainMaterial::invokeSubroutine exits during construction for each of
    # these unlinked Fortran implementations in the release.
    ("uniaxialMaterial", "BiLinear"),
    ("uniaxialMaterial", "Clough1"),
    ("uniaxialMaterial", "Clough2"),
    ("uniaxialMaterial", "Pinch1"),
}
# The pinned Tcl wrapper leaves the constructor commented out and reports an
# allocation failure for valid input. OpenSeesPy 3.8.0 constructs this family.
OPENSEESPY_FALLBACK_NAMES = {
    ("element", "BeamContact3D"),
    ("element", "BeamContact3d"),
    ("element", "BeamContact3Dp"),
    ("element", "BeamContact3dp"),
    ("element", "LehighJoint2D"),
    ("element", "LehighJoint2d"),
    ("element", "multipleNormalSpring"),
    ("element", "MNS"),
    ("uniaxialMaterial", "TensionOnly"),
    ("nDMaterial", "MinMax"),
    # The Python ND material map registers it. The pinned Tcl map omits it.
    ("nDMaterial", "VonPapaDamage"),
}
# Keep the raw registrations visible in JSON. These three constructors fail
# the project's working, non-legacy release criterion even though the dispatch
# probe recognizes them. See the linked source diagnosis in the README.
RELEASE_EXCLUSIONS = {
    (
        "element",
        "elastomericBearingUFRP",
    ): "Published syntax fails; shortened form leaves ten uninitialized coefficients.",
    (
        "uniaxialMaterial",
        "ModIMKPeakOriented02",
    ): "OpenSees 3.8.0 explicitly directs users to IMKPeakOriented or HystereticSM.",
    (
        "uniaxialMaterial",
        "ModIMKPinching02",
    ): "OpenSees 3.8.0 explicitly directs users to IMKPinching or HystereticSM.",
}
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


def uncommented(path: Path) -> str:
    return re.sub(
        r"/\*.*?\*/|//[^\n]*", "", path.read_text(errors="ignore"), flags=re.DOTALL
    )


def families(source_root: Path, kind: str) -> list[list[str]]:
    tcl_file, interpreter_file = (source_root / f for f in SOURCE_FILES[kind])
    tcl_source = uncommented(tcl_file)
    groups = []
    for names in dispatch_groups(tcl_source):
        names = list(dict.fromkeys(names))
        if kind == "element" and {"forceBeamColumn", "dispBeamColumn"} <= set(names):
            # TclForceBeamColumnCommand.cpp selects a different constructor or
            # formulation for each of these names. nonlinearBeamColumn uses the
            # same ForceBeamColumn constructor as forceBeamColumn.
            for name in names:
                if name != "nonlinearBeamColumn":
                    group = [name]
                    if name == "forceBeamColumn" and "nonlinearBeamColumn" in names:
                        group.append("nonlinearBeamColumn")
                    groups.append(group)
        elif kind == "element" and "inelastic2dYS01" in names:
            groups.extend([name] for name in names)
        elif names not in groups:
            groups.append(names)

    # Tcl sometimes delegates directly without a braced block (e.g. UCFiber).
    # A single wrapper can handle multiple distinct factories. Preserve names
    # that already have their own Tcl registration or interpreter factory.
    other = []
    if interpreter_file.exists():
        other.extend(function_map_groups(uncommented(interpreter_file)))
    for match in re.finditer(
        r"\bif\s*\(((?:[^{};]|\n)*?)\)\s*return\s+\w+\s*\(", tcl_source
    ):
        names = re.findall(r'strcmp\(\s*argv\[1\]\s*,\s*"([^"]+)"\s*\)', match.group(1))
        if names:
            other.append(names)
    for names in other:
        names = list(dict.fromkeys(names))
        hits = [g for g in groups if set(g) & set(names)]
        unseen = [n for n in names if not any(n in g for g in hits)]
        if not unseen:
            continue
        if len(hits) == 1:
            hits[0].extend(unseen)
        else:
            groups.append(unseen)
    # Secondary Tcl dispatchers run only after the primary factory lookup.
    # Hardening2, for example, is claimed before the Drain dispatcher runs.
    seen = {n for group in groups for n in group}
    for filename in TCL_DELEGATES.get(kind, ()):
        path = source_root / filename
        if path.is_file():
            for names in dispatch_groups(uncommented(path)):
                unseen = [n for n in dict.fromkeys(names) if n not in seen]
                if "CloughHenry" in unseen:
                    # The SNAP wrapper constructs CloughHenry separately from Clough.
                    groups.append(["CloughHenry"])
                    unseen.remove("CloughHenry")
                if unseen:
                    groups.append(unseen)
                seen.update(names)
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
    if (kind, name) in UNAVAILABLE_NAMES or (kind, name) in OPENSEESPY_FALLBACK_NAMES:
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
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"OpenSees timed out probing {kind} {name}") from exc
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


_PYTHON_PROBE = """
import importlib
import sys

module, kind, name = sys.argv[1:]
ops = importlib.import_module(module)
if ops.version() != "3.8.0":
    raise RuntimeError("factory audit requires OpenSees 3.8.0")
ops.model("basic", "-ndm", 3, "-ndf", 6)
ops.node(1, 0., 0., 0.)
ops.node(2, 1., 0., 0.)
try:
    if module == "openseespy.opensees":
        getattr(ops, kind)(name, 11)
    else:
        getattr(ops, kind)(name, 11, 1, 2)
except ops.OpenSeesError:
    pass
print("PROBE_FINISHED")
"""


def python_accepts(kind: str, name: str, *, reference: bool) -> bool:
    if (kind, name) in UNAVAILABLE_NAMES:
        return False
    module = "openseespy.opensees" if reference else "strut.opensees"
    probe = subprocess.run(
        [sys.executable, "-c", _PYTHON_PROBE, module, kind, name],
        capture_output=True,
        text=True,
        timeout=15,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    if probe.returncode or "PROBE_FINISHED" not in probe.stdout.splitlines():
        raise RuntimeError(f"{module} failed to probe {kind} {name}: {probe.stderr}")
    if reference:
        label = "material" if kind.endswith("Material") else kind
        return not (
            f"{label} type {name} is unknown" in probe.stderr
            or any(marker in probe.stderr for marker in WITHDRAWN_MARKERS)
        )
    return not strut_unknown(kind, name, probe.stderr)


def strut_unknown(kind: str, name: str, diagnostic: str) -> bool:
    description = {
        "element": "element type",
        "section": "section type",
        "nDMaterial": "nDMaterial",
        "uniaxialMaterial": "uniaxial material",
    }[kind]
    return f"{kind}: unsupported {description} {name}" in diagnostic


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
            if not strut_unknown(kind, name, probe.stderr):
                return True
    return False


def measure(source_root: Path, binary: Path) -> dict[str, list[dict]]:
    groups = {kind: families(source_root, kind) for kind in SOURCE_FILES}
    names = sorted({(k, n) for k, gs in groups.items() for g in gs for n in g})
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        accepted = dict(
            zip(names, pool.map(lambda kn: opensees_accepts(binary, *kn), names))
        )
    fallbacks = {
        key
        for key in names
        if not accepted[key] and python_accepts(*key, reference=True)
    }
    solver = find_solver(REPO_ROOT)
    results = {}
    for kind, kind_groups in groups.items():
        rows = []
        for group in kind_groups:
            tcl_names = [n for n in group if accepted[(kind, n)]]
            python_names = [n for n in group if (kind, n) in fallbacks]
            live = [*tcl_names, *python_names]
            if live:
                missing = [
                    name for name in tcl_names if not strut_accepts(solver, kind, name)
                ] + [
                    name
                    for name in python_names
                    if not python_accepts(kind, name, reference=False)
                ]
                row = {"names": live, "supported": len(missing) < len(live)}
                if all((kind, name) in RELEASE_EXCLUSIONS for name in live):
                    row["excluded_reason"] = RELEASE_EXCLUSIONS[kind, live[0]]
                if missing and row["supported"]:
                    row["unsupported_aliases"] = missing
                if python_names:
                    row["openseespy_fallback"] = python_names
                rows.append(row)
        results[kind] = rows
    return results


def mermaid_chart(results: dict[str, list[dict]]) -> str:
    labels, values = [], []
    for kind, registered in results.items():
        rows = [row for row in registered if "excluded_reason" not in row]
        supported = sum(row["supported"] for row in rows)
        labels.append(f'"{LABELS[kind]} ({supported}/{len(rows)})"')
        values.append(str(round(100 * supported / len(rows))))
    return (
        "```mermaid\nxychart-beta\n"
        '    title "Eligible OpenSees 3.8.0 factory families recognized by Strut (%)"\n'
        f"    x-axis [{', '.join(labels)}]\n"
        '    y-axis "Supported (%)" 0 --> 100\n'
        f"    bar [{', '.join(values)}]\n```"
    )


def tcl_command_names(binary: Path, *, native: bool) -> dict[str, set[str]]:
    # A fresh child of the pinned interpreter supplies the release's own Tcl core.
    # Native live scripts restrict interpreter creation and only need the three domain snapshots.
    probe = (
        ""
        if native
        else """
set child [interp create]
puts "STRUT_CATALOG core [lsort [interp eval $child {info commands}]]"
interp delete $child
"""
    )
    probe += """
puts "STRUT_CATALOG startup [lsort [info commands]]"
model basic -ndm 2 -ndf 2
puts "STRUT_CATALOG model [lsort [info commands]]"
reliability
puts "STRUT_CATALOG reliability [lsort [info commands]]"
"""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "commands.tcl"
        script.write_text(probe)
        command = [binary, script]
        if native:
            command = [
                binary,
                "--interactive-tcl",
                script,
                "--output",
                Path(tmp) / "results",
                "--replay-mode",
                "live",
            ]
        output = subprocess.check_output(
            command, cwd=tmp, stderr=subprocess.STDOUT, text=True
        )
    snapshots = {}
    for line in output.splitlines():
        if line.startswith("STRUT_CATALOG "):
            _, stage, *names = line.split()
            snapshots[stage] = set(names)
    required = {"startup", "model", "reliability"}
    if not native:
        required.add("core")
    if snapshots.keys() != required:
        raise RuntimeError(f"Incomplete Tcl command name probe for {binary}: {output}")
    return snapshots


def named_command_report(binary: Path, solver: Path) -> dict:
    import openseespy.opensees as reference
    from strut import opensees as native

    pinned_tcl = tcl_command_names(binary, native=False)
    native_tcl = tcl_command_names(solver, native=True)
    tcl = {}
    for stage in ("startup", "model", "reliability"):
        # OpenSees replaces the Tcl exit and puts commands at startup and adds the
        # structural load handler when the model builder opens.
        names = (pinned_tcl[stage] - pinned_tcl["core"]) | {"exit", "puts"}
        if stage != "startup":
            names.add("load")
        tcl[stage] = {
            "registered": sorted(names),
            "missing": sorted(names - native_tcl[stage]),
        }
    names = {
        name
        for name, method in inspect.getmembers(reference, inspect.isbuiltin)
        if not name.startswith("_")
    }
    # Distinguish the common unsupported-command wrapper from implemented Python
    # and native handlers without executing model-changing calls.
    fallback = native._command("_coverage_unknown_command").__code__
    missing = {
        name
        for name in names
        if not callable(getattr(native, name, None))
        or getattr(native, name).__code__ is fallback
    }
    return {
        "tcl": tcl,
        "openseespy": {"registered": sorted(names), "missing": sorted(missing)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update-doc", action="store_true")
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--names-json",
        type=Path,
        help="Write the Tcl and OpenSeesPy command-name audit, including missing names.",
    )
    args = parser.parse_args()
    if args.names_json:
        names = named_command_report(opensees_binary(), find_solver(REPO_ROOT))
        args.names_json.write_text(json.dumps(names, indent=1) + "\n")
        if not (args.json or args.update_readme or args.update_doc):
            return 0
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
    for update, path in (
        (args.update_doc, "docs/supported-commands.md"),
        (args.update_readme, "README.md"),
    ):
        if update:
            doc = REPO_ROOT / path
            text = doc.read_text()
            if not COVERAGE_CHART.search(text):
                raise SystemExit(f"{path} has no xychart-beta block to replace")
            doc.write_text(COVERAGE_CHART.sub(lambda _: chart, text, count=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
