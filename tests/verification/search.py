"""Generate paired loading histories and reduce trial-replacement failures."""

from dataclasses import asdict, replace
from random import Random

from .audit import audit_case, compare
from .recipes import Case, observe, script_for
from .runner import Runner, deck_path


def generate(seed: int, count: int):
    """Draw in yield units. Each pair is a superseded trial and an accepted strain."""
    rng = Random(seed)
    for index in range(count):
        family = ("Hardening", "Steel01", "ElasticPP")[index % 3]
        modulus = 10 ** rng.uniform(3, 6)
        ey = 10 ** rng.uniform(-4, -2)
        fy = modulus * ey
        params = {
            "Hardening": (
                modulus,
                fy,
                modulus * rng.uniform(0.01, 0.1),
                modulus * rng.uniform(0.01, 0.1),
            ),
            "Steel01": (fy, modulus, rng.uniform(0.005, 0.1)),
            "ElasticPP": (modulus, ey),
        }[family]
        pairs = []
        sign = rng.choice((-1, 1))
        # Probe an elastic committed path with one plastic detour, and
        # cyclic paths with plastic commits and changes of loading direction.
        elastic = family == "Hardening" and index % 6 == 0
        n = rng.randint(3, 7)
        detour = rng.randrange(n)
        for i in range(n):
            amplitude = rng.uniform(0.05, 0.4) if elastic else rng.uniform(0.2, 3.5)
            accepted = sign * ey * amplitude
            rejected = (
                sign * ey * rng.uniform(1.2, 3.0) if i == detour else 0.6 * accepted
            )
            pairs.extend([rejected, accepted])
            sign *= -1
        trial = sign * ey * rng.uniform(0.1, 0.6 if elastic else 3.0)
        yield Case(
            f"sample-{index}",
            family,
            "uniaxialMaterial",
            (trial,),
            (ey,),
            (fy,),
            params,
            tuple(pairs),
        )


def control(case: Case) -> Case:
    # The comparison arm first reapplies the preceding accepted strain.
    prefix = list(case.prefix)
    prefix[::2] = [0.0, *prefix[1:-1:2]] if prefix else []
    return replace(case, prefix=tuple(prefix))


def reduce_pairs(case: Case, preserves, *, keep=0) -> Case:
    """Delete whole pairs until no single deletion preserves the given witness."""
    width = len(case.prefix) // 2 - keep
    while width:
        for start in range(2 * keep, len(case.prefix) - 2 * width + 1, 2):
            candidate = replace(
                case, prefix=case.prefix[:start] + case.prefix[start + 2 * width :]
            )
            if preserves(candidate):
                case = candidate
                break
        else:
            width //= 2
    return case


def replacement(case: Case, runner: Runner) -> dict:
    """Check reproducibility in both arms before attributing an effect to trial order."""
    responses = []
    reference = control(case)
    for arm in (case, reference):
        response = observe(arm, arm.x, runner.tcl)
        if response != observe(arm, arm.x, runner.tcl):
            return {"verdict": "inconclusive", "reason": "Unstable history replay."}
        (force,), ((k,),) = response
        responses.append([force, k])
    return {"control": asdict(reference), **compare(*responses)}


def _signature(check: dict, case: Case, *, bilinear: bool):
    if check["verdict"] != "contradicted":
        return None
    # Preserve the signed discrepancy, affected components and final branch
    # (elastic versus yielded) of both arms for these bilinear models.
    modulus = case.output_scale[0] / case.input_scale[0]
    signs = []
    for a, b in zip(check["actual"], check["expected"]):
        tol = check["atol"] + check["rtol"] * abs(b)
        signs.append(1 if a - b > tol else -1 if b - a > tol else 0)
    if not bilinear:
        return signs
    return signs, [
        arm[1] > 0.5 * modulus for arm in (check["actual"], check["expected"])
    ]


def audit_sample(case: Case, runner: Runner) -> dict:
    claims = audit_case(case, runner)
    claims["trial_replacement"] = audit_replacement(case, runner, bilinear=True)
    return claims


def audit_replacement(case: Case, runner: Runner, *, bilinear=False, keep=0) -> dict:
    check = replacement(case, runner)
    signature = _signature(check, case, bilinear=bilinear)
    if signature is not None:

        def preserves(candidate):
            return (
                _signature(replacement(candidate, runner), candidate, bilinear=bilinear)
                == signature
            )

        minimal = reduce_pairs(case, preserves, keep=keep)
        first = len(runner.observations)
        final = replacement(minimal, runner)
        if _signature(final, minimal, bilinear=bilinear) == signature:
            check["reduced"] = {
                "case": asdict(minimal),
                "comparison": final,
                "first_observation": first,
                "trial_deck": deck_path(script_for(minimal, minimal.x)),
                "control_deck": deck_path(script_for(control(minimal), minimal.x)),
            }
            if bilinear:
                check["reduced"]["checks"] = audit_case(minimal, runner)
        else:
            check.update(
                verdict="inconclusive", reason="Reduced witness did not reproduce."
            )
    return check
