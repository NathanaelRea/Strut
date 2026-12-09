"""Compare staged, positional, and explicit live Tcl CLI runs."""

import argparse
from collections import Counter
from pathlib import Path
import resource
import shutil
import subprocess


def run(binary, mode, script, root):
    work = root / mode
    output = root / "output" / mode / script.stem
    logs = root / "logs" / mode / script.stem
    logs.mkdir(parents=True)
    flags = {"staged": ["--input-tcl"], "live": ["--interactive-tcl"], "positional": []}
    try:
        result = subprocess.run(
            [binary, *flags[mode], script.name, "--output", output],
            cwd=work,
            capture_output=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return 124, {}
    (logs / "stdout").write_bytes(result.stdout)
    (logs / "stderr").write_bytes(result.stderr)
    files = {
        p.relative_to(output): p.read_bytes()
        for p in output.rglob("*")
        if p.is_file()
        and p.name
        not in ("analysis_time_us.txt", "phase_times_us.json", "run_progress.json")
    }
    return result.returncode, files


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("names", nargs="*", help="Optional fixture stems")
    args = parser.parse_args()
    fixtures = Path(__file__).resolve().parents[1] / "fixtures/strut_parity"
    scripts = sorted(fixtures.glob("*.tcl"))
    work = args.work.resolve()
    for mode in ("staged", "positional", "live"):
        shutil.copytree(fixtures, work / mode)
    counts = Counter()
    for script in scripts:
        if args.names and script.stem not in args.names:
            continue
        staged, positional, live = (
            run(args.binary.resolve(), mode, script, work)
            for mode in ("staged", "positional", "live")
        )
        counts["scripts"] += 1
        counts[f"staged={staged[0] == 0} live={live[0] == 0}"] += 1
        counts["positional success"] += positional[0] == 0
        if positional[0] != live[0]:
            counts["live exit code differences"] += 1
            print(
                script.stem,
                f"positional exit {positional[0]}, live exit {live[0]}",
                flush=True,
            )
        elif live[0] == 0 and positional[1] != live[1]:
            counts["live output differences"] += 1
            print(script.stem, "positional and live output difference", flush=True)
    for label, count in sorted(counts.items()):
        print(label, count)
    return int(
        counts["live exit code differences"] != 0
        or counts["live output differences"] != 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
