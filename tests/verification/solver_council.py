"""Prepare equivalent two-bar inputs for local runs of the five engines."""

import argparse
import json
import shutil
from pathlib import Path

COUNCIL = Path(__file__).with_name("council")


def targets(history):
    """The initial undeformed point is used only in the time tables."""
    rows = (COUNCIL / f"{history}.txt").read_text().splitlines()
    return [float(row.split()[1]) for row in rows[1:]]


def expected_forces(displacements):
    """Solve the tensile peak, then unload and reload inside the yield surface."""
    compliance = 2 / 1000
    initial_yield, hardening = 10, 100
    # At the peak, u = compliance * F + p and F = initial_yield + hardening * p.
    plastic = (displacements[0] - compliance * initial_yield) / (
        1 + compliance * hardening
    )
    forces = [(u - plastic) / compliance for u in displacements]
    if plastic <= 0 or any(abs(f) >= forces[0] for f in forces[1:]):
        raise ValueError("Expected tensile yielding followed by elastic steps")
    return forces


def tcl(displacements):
    template = (COUNCIL / "two-bars.tcl").read_text()
    return template.replace("@targets@", " ".join(map(str, displacements)))


def prepare(output):
    """Keep solver outputs outside the fixtures. Refuse to mix runs."""
    output.mkdir(parents=True, exist_ok=False)
    for history in ("three", "split"):
        directory = output / history
        directory.mkdir()
        displacements = targets(history)
        steps = len(displacements)
        shutil.copyfile(COUNCIL / f"{history}.txt", directory / "history.txt")
        (directory / "two-bars.tcl").write_text(tcl(displacements))

        suanpan = (COUNCIL / "two-bars.supan").read_text()
        (directory / "two-bars.supan").write_text(
            suanpan.replace("@steps@", str(steps))
        )

        # OOFEM prefixes each time and displacement vector with its length.
        oofem = (COUNCIL / "two-bars.in").read_text()
        oofem = oofem.replace("@steps@", str(steps))
        oofem = oofem.replace(
            "@times@", " ".join(map(str, [steps + 1, *range(steps + 1)]))
        )
        oofem = oofem.replace(
            "@displacements@", " ".join(map(str, [steps + 1, 0, *displacements]))
        )
        (directory / "two-bars.in").write_text(oofem)

        shutil.copytree(COUNCIL / "kratos", directory / "kratos")
        parameters = directory / "kratos/ProjectParameters.json"
        settings = json.loads(parameters.read_text())
        settings["problem_data"]["end_time"] = float(steps)
        parameters.write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for standalone inputs")
    prepare(parser.parse_args().output)
