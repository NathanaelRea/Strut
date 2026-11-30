#!/usr/bin/env python3
"""Report native Tcl support for enabled direct-Tcl validation cases."""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from heavy_lock import heavy_job
from run_benchmarks import (
    _direct_tcl_case_spec,
    _prepare_direct_tcl_entry,
    _resolve_direct_tcl_source_files,
)
from solver_runner import find_solver, lower_one_dimensional_case
from tcl_to_strut import TclToStrutError, convert_tcl_to_solver_input

ROOT = Path(__file__).resolve().parents[1]


def staged_case(manifest: Path, directory: Path) -> Path:
    case = _direct_tcl_case_spec(manifest)
    return _prepare_direct_tcl_entry(
        case.tcl_path,
        directory,
        _resolve_direct_tcl_source_files(case),
        manifest_path=manifest,
    )


def assert_interactive_matches(
    solver: Path, entry: Path, output: Path, replay_mode: str | None
) -> None:
    from interactive_tcl_runner import run_interactive_tcl_case

    oracle = output.with_name("python-output")
    run_interactive_tcl_case(entry, oracle, ROOT, solver, replay_mode=replay_mode)
    index = ".direct_tcl_recorders.json"
    if replay_mode and json.loads((output / index).read_text()) != json.loads(
        (oracle / index).read_text()
    ):
        raise AssertionError("interactive recorder index differs")
    expected = {p.relative_to(oracle) for p in oracle.rglob("*.out")}
    actual = {
        p.relative_to(output)
        for p in output.rglob("*.out")
        if p.relative_to(output).parts[0] != ".strut-session"
    }
    if actual != expected:
        raise AssertionError(f"interactive recorder paths differ: {actual ^ expected}")
    for name in sorted(expected):
        if (output / name).read_bytes() != (oracle / name).read_bytes():
            raise AssertionError(f"interactive output differs: {name}")


def assert_case_input_matches(solver: Path, entry: Path, native_dump: Path) -> None:
    oracle = convert_tcl_to_solver_input(entry, ROOT)
    lower_one_dimensional_case(oracle)
    source = native_dump.with_name("python.json")
    source.write_text(json.dumps(oracle))
    expected = native_dump.with_name("python-input.txt")
    subprocess.run(
        [solver, "--input", source, "--dump-case-input", expected], check=True
    )
    from difflib import unified_diff

    actual = native_dump.read_bytes()
    oracle = expected.read_bytes()
    if actual != oracle:
        raise AssertionError(
            "".join(
                unified_diff(
                    oracle.decode().splitlines(keepends=True),
                    actual.decode().splitlines(keepends=True),
                    fromfile="Python",
                    tofile="Tcl",
                )
            )
        )


# Each run uses a fresh staged bundle. Suppressing a failing command lets the
# interpreter report later failures along the execution path it can still reach.
_BLOCKER_PREFIX = "STRUT_TCL_BLOCKER "
_BLOCKER_WRAPPER = r"""
namespace eval ::strut_report {}
foreach name [info commands ::*] {
    set tail [namespace tail $name]
    if {$tail ni {@COMMANDS@}} {continue}
    rename $name ::strut_report::native_$tail
    proc $name {args} [format {
        set command %s
        set saved ::strut_report::wrapper_[namespace tail $command]
        set native ::strut_report::native_[namespace tail $command]
        rename $command $saved
        rename $native $command
        try {
            set code [catch {uplevel 1 [list $command {*}$args]} value options]
        } finally {
            rename $command $native
            rename $saved $command
        }
        if {$code} {
            if {[regexp {^([^:]+): unsupported (.*)$} $value]} {
                chan puts stderr "STRUT_TCL_BLOCKER $value"
                return 0
            }
            # An earlier skipped operation can leave the native builder
            # without the domain or analysis state this command requires.
            if {[regexp {^(load: load (expects a node inside pattern Plain|node not found)|analyze: (static analysis requires an integrator|analysis type must be set before analyze)|fix: node -?[0-9]+ not found)$} $value]} {
                return 0
            }
            return -options $options $value
        }
        return $value
    } $name]
}
if {[catch {source [file join [file dirname [info script]] @ENTRY@]} message options]} {
    chan puts stderr "STRUT_TCL_BLOCKER_STOP $message"
    return -options $options $message
}
"""


def trace_blockers(solver: Path, entry: Path, dump: Path) -> tuple[list[str], str]:
    registrations = (ROOT / "src/mojo/frontends/tcl/__init__.mojo").read_text()
    inventory = registrations.split("# Family registrations", 1)[1].split(
        "var setup", 1
    )[0]
    names = sorted(set(re.findall(r'"([:\w]+)"', inventory)))
    names.extend(["strut_begin_pattern", "strut_end_pattern"])
    wrapper = entry.with_name("__strut_blocker_report.tcl")
    # Encode the filename as UTF-8 hex to avoid Tcl substitutions.
    entry_expr = (
        f"[encoding convertfrom utf-8 [binary decode hex {entry.name.encode().hex()}]]"
    )
    wrapper.write_text(
        _BLOCKER_WRAPPER.replace(
            "@COMMANDS@", " ".join(n.removeprefix("::") for n in names)
        ).replace("@ENTRY@", entry_expr)
    )
    timeout = 10
    try:
        proc = subprocess.run(
            [solver, "--input-tcl", wrapper, "--dump-case-input", dump],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        messages = proc.stderr.splitlines()
        diagnostic_timeout = ""
    except subprocess.TimeoutExpired as error:
        messages = (error.stderr or b"").decode(errors="replace").splitlines()
        diagnostic_timeout = f"trace exceeded {timeout} seconds"
    blockers = list(
        dict.fromkeys(
            message.removeprefix(_BLOCKER_PREFIX)
            for message in messages
            if message.startswith(_BLOCKER_PREFIX)
        )
    )
    stopped = next(
        (
            message.removeprefix("STRUT_TCL_BLOCKER_STOP ")
            for message in messages
            if message.startswith("STRUT_TCL_BLOCKER_STOP ")
        ),
        diagnostic_timeout,
    )
    return blockers, stopped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare supported cases")
    parser.add_argument(
        "--all-blockers",
        action="store_true",
        help="continue past unsupported calls and summarize reachable blockers",
    )
    args = parser.parse_args()
    solver = find_solver(ROOT)
    staging_root = ROOT / "build"
    staging_root.mkdir(exist_ok=True)
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    mismatches: list[str] = []
    blocker_counts: Counter[str] = Counter()
    for manifest in sorted((ROOT / "tests/validation").glob("*/direct_tcl_case.json")):
        data = json.loads(manifest.read_text())
        if not data.get("enabled", True):
            continue
        name = data.get("name", manifest.parent.name)
        reason = ""
        blockers: list[str] = []
        stopped = ""
        # Keep sibling motion files within the Python converter's repository root.
        with TemporaryDirectory(prefix="strut-tcl-coverage-", dir=staging_root) as temp:
            directory = Path(temp)
            dump = directory / "native.txt"
            if data.get("opensees_only"):
                result, reason = "reference only", "OpenSees only"
            else:
                try:
                    entry = staged_case(manifest, directory / "bundle")
                except (OSError, ValueError) as exc:
                    result, reason = "unavailable", str(exc)
                else:
                    interactive = bool(
                        data.get("interactive_tcl") or data.get("replay_tcl")
                    )
                    replay_mode = data.get("replay_tcl")
                    output = directory / "native-output"
                    if interactive:
                        command = [
                            solver,
                            "--interactive-tcl",
                            entry,
                            "--output",
                            output,
                        ]
                        if replay_mode:
                            command.extend(("--replay-mode", replay_mode))
                    else:
                        command = [
                            solver,
                            "--input-tcl",
                            entry,
                            "--dump-case-input",
                            dump,
                        ]
                    proc = subprocess.run(
                        command,
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode == 78:
                        result = "fallback"
                        reason = proc.stderr.strip().removeprefix(
                            "native Tcl fallback: "
                        )
                        if args.all_blockers and not interactive:
                            blockers, stopped = trace_blockers(
                                solver, entry, directory / "blockers.txt"
                            )
                            blockers = list(dict.fromkeys([reason, *blockers]))
                    elif proc.returncode != 0:
                        result, reason = "error", proc.stderr.strip()
                    else:
                        result = "native"
                        if args.check:
                            try:
                                if interactive:
                                    assert_interactive_matches(
                                        solver, entry, output, replay_mode
                                    )
                                else:
                                    assert_case_input_matches(solver, entry, dump)
                            except (
                                AssertionError,
                                ValueError,
                                TclToStrutError,
                                subprocess.CalledProcessError,
                            ) as error:
                                mismatches.append(name)
                                print(
                                    f"{name} oracle mismatch\n{error}", file=sys.stderr
                                )
        counts[result] += 1
        if result == "fallback":
            reasons[reason.split(":")[0]] += 1
        print(f"{name}\t{result}\t{reason}")
        if args.all_blockers:
            commands = {blocker.split(":", 1)[0] for blocker in blockers}
            blocker_counts.update(commands)
            for blocker in blockers:
                print(f"\t{blocker}")
            if stopped:
                print(f"\tDiagnostic stopped: {stopped}")
    print(f"Totals {dict(counts)}")
    if args.all_blockers:
        print("Command\tCases with blockers")
        for command, count in sorted(
            blocker_counts.items(), key=lambda row: (-row[1], row[0])
        ):
            print(f"{command}\t{count}")
    print(f"Top reasons {reasons.most_common(10)}")
    if mismatches:
        raise SystemExit(
            f"Oracle mismatches ({len(mismatches)}): {', '.join(mismatches)}"
        )


if __name__ == "__main__":
    with heavy_job("native Tcl coverage"):
        main()
