"""Registry of explicitly applicable mechanics experiments."""

from random import Random

from . import (
    beams,
    catalogue,
    contact,
    continuum,
    dynamics,
    materials,
    offsets,
    plastic,
    rotation,
    sections,
    state,
    statics,
)
from .audit import CASES, MASS

DRIVERS = {
    module.__name__.split(".")[-1]: module
    for module in (
        statics,
        beams,
        offsets,
        sections,
        materials,
        plastic,
        rotation,
        dynamics,
        state,
        contact,
        continuum,
    )
}
SUITES = {"pilot": [*CASES.values(), None], **{k: m.CASES for k, m in DRIVERS.items()}}
FIXED = {
    (case.name if case else MASS): case for cases in SUITES.values() for case in cases
}


def experiments(suites, names, seed, random_count, include_fixed):
    """Sampling a subset reproduces the same cases as a full run at that seed."""
    for name in dict.fromkeys(names):
        yield FIXED[name]
    for suite in dict.fromkeys(suites):
        if include_fixed:
            yield from (
                case
                for case in SUITES[suite]
                if (case.name if case else MASS) not in names
            )
        if suite in DRIVERS:
            rng = Random(f"{seed}:{suite}")
            for index in range(random_count):
                yield DRIVERS[suite].generate(rng, index)


def audit_experiment(case, runner):
    if case.name.startswith("catalogue-"):
        driver = catalogue
    else:
        # An explicit contract, including the namespace, identifies the driver
        # even for randomized instances with new names.
        matches = [
            module
            for module in DRIVERS.values()
            if any(
                (c.kind, c.family, c.properties)
                == (case.kind, case.family, case.properties)
                for c in module.CASES
            )
        ]
        if len(matches) != 1:
            raise ValueError(f"No unique verifier for {case.name}")
        driver = matches[0]
    claims = driver.audit(case, runner)
    if set(claims) != set(case.properties):
        raise ValueError(f"Incorrect property set for {case.name}: {list(claims)}")
    return claims
