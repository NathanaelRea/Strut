"""Check the archived observations and the live verdict logic without solvers."""

import csv
import json
from types import SimpleNamespace

import pytest

from . import solver_council as council
from .properties import check
from .suites import FIXED, audit_experiment

ENGINES = ("strut", "opensees", "suanpan", "oofem", "kratos")
HISTORIES = {
    "three": ([0.032, -0.004, 0.010], [11, -7, 0]),
    "split": ([0.032, 0.014, -0.004, 0.010], [11, 2, -7, 0]),
}


def test_archived_two_bar_forces():
    with (council.COUNCIL / "results.csv").open(newline="") as results:
        reader = csv.DictReader(results)
        assert reader.fieldnames == [
            "history",
            "step",
            "end_displacement",
            "expected_force",
            *ENGINES,
        ]
        rows = list(reader)

    expected = [
        (history, step, u, force)
        for history, (targets, forces) in HISTORIES.items()
        for step, (u, force) in enumerate(zip(targets, forces, strict=True), start=1)
    ]
    for row, (history, step, u, force) in zip(rows, expected, strict=True):
        assert None not in row  # Reject extra CSV fields.
        assert (row["history"], int(row["step"])) == (history, step)
        assert (float(row["end_displacement"]), float(row["expected_force"])) == (
            u,
            force,
        )
        for engine in ENGINES:
            measured = float(row[engine])
            verdict = check(measured, force, atol=1e-12, rtol=0)["verdict"]
            # These historical readings are negative controls, never live targets.
            if history == "three" and step == 3 and engine in ("strut", "opensees"):
                assert verdict == "contradicted"
                assert measured == pytest.approx(5, abs=1e-12, rel=0)
            else:
                assert verdict == "pass", (history, step, engine)


def test_prepare_council_inputs(tmp_path):
    out = tmp_path / "inputs"
    council.prepare(out)
    for history, (targets, forces) in HISTORIES.items():
        assert council.expected_forces(targets) == pytest.approx(forces)
        root = out / history
        points = [
            line.split() for line in (root / "history.txt").read_text().splitlines()
        ]
        assert [(int(t), float(u)) for t, u in points] == list(enumerate([0, *targets]))
        assert (root / "two-bars.tcl").read_text() == council.tcl(targets)
        steps = len(targets)
        assert f"step static 1 {steps}\n" in (root / "two-bars.supan").read_text()
        oofem = (root / "two-bars.in").read_text()
        assert f"nsteps {steps} " in oofem
        values = oofem.split(" f(t) ")[-1].splitlines()[0].split()
        assert list(map(float, values)) == [steps + 1, 0, *targets]
        params = json.loads((root / "kratos/ProjectParameters.json").read_text())
        assert params["problem_data"]["end_time"] == steps
    with pytest.raises(FileExistsError):
        council.prepare(out)


@pytest.mark.parametrize("last_force", [0, 5])
def test_live_force_check_can_fail_despite_equilibrium(last_force):
    def responses():
        for history, (targets, forces) in HISTORIES.items():
            row = []
            for u, force in zip(targets, forces, strict=True):
                if history == "three" and u == targets[-1]:
                    force = last_force
                row.extend([u, u - force / 1000, force, force])
            yield row

    rows = iter(responses())
    runner = SimpleNamespace(tcl=lambda _: next(rows))
    claims = audit_experiment(FIXED["hardening-two-bars"], runner)
    verdict = "contradicted" if last_force else "pass"
    assert {name: claim["verdict"] for name, claim in claims.items()} == {
        "joint_equilibrium": "pass",
        "three_step_force": verdict,
        "split_step_force": "pass",
        "unloading_subdivision": verdict,
    }
