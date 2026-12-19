"""Generate cold, paired trials from numeric constructor inputs in model fixtures.

No fixture is executed and no trace is consumed. Only stand-alone factories
with an assigned deformation scale are eligible. Tag wrappers, rate/thermal
models and models needing a surrounding domain need separate contracts.
"""

from math import isfinite
from random import Random

from .properties import Experiment
from .recipes import Case
from .runner import ROOT
from .search import audit_replacement

# Characteristic probe amplitudes, not universal yield strains. A probe
# includes sub-scale accepted steps and a larger, superseded excursion.
# ConcreteZ01 and ConcreteL01 require wall parameters from the containing
# plane-stress model. Repeating undefined standalone stresses can look stable.
SCALES = {
    0.002: """Concrete01 Concrete02 Concrete02IS Concrete06 Concrete07 ConcreteD
        Concrete01WithSITC ConcreteSakaiKawashima
        ConcreteZBH_original ConcreteZBH_fitted ConcreteZBH_smoothed
        FRCC FRPConfinedConcrete02 ECC01 SmoothPSConcrete Steel01 Steel02
        Steel03 Steel2 SteelBRB SteelDRC SteelMP SteelMPF SteelFractureDI
        Steel02Fatigue SteelZ01Material ReinforcingSteel UVCuniaxial
        Hardening Hardening02 ElasticPP Elastic ENT Elastic2""",
    0.01: """ElasticBilin ImpactMaterial JankowskiImpact HookGap HyperbolicGapMaterial
        OriginCentered MultiLinear Bond_SP01 BWBN BoucWen BoucWenOriginal
        IMKBilin IMKPeakOriented IMKPinching
        ResilienceLow ResilienceMaterialHR Trilinwp Trilinwp2 FlagShape
        ShearPanel SMA ASD_SMA_3K SelfCentering UniaxialJ2Plasticity AxialSp
        AxialSpHD HystereticPoly HystereticSmooth HystereticAsym Ratchet
        Bilinear Clough Pinching GNG""",
    0.02: """PySimple1 TzSimple1 QzSimple1 PySimple2 TzSimple2 QzSimple2""",
}
AMPLITUDES = {
    family: scale for scale, names in SCALES.items() for family in names.split()
}


def constructors():
    seeds = {}
    for path in sorted((ROOT / "tests/fixtures").glob("strut_parity*/*.tcl")):
        for index, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            words = line.split()
            if len(words) < 4 or words[0] != "uniaxialMaterial":
                continue
            family = words[1]
            if family not in AMPLITUDES or family in seeds:
                continue
            try:
                int(words[2])
                args = [float(w) for w in words[3:]]
            except ValueError:
                continue
            if all(map(isfinite, args)):
                seeds[family] = (args, f"{path.relative_to(ROOT)}:{index}")
    return seeds


def generate(seed, inventory):
    seeds = constructors()
    for group in inventory["uniaxialMaterial"]:
        if "excluded_reason" in group:
            continue
        family = next((n for n in group["names"] if n in seeds), None)
        if family is None:
            continue
        rng = Random(f"{seed}:{family}")
        scale = AMPLITUDES[family]
        args, source = seeds[family]
        # Fix the first call as well as the first commit. Elastic2 takes
        # the first supplied strain as its stress-free reference.
        prefix = [0.0, 0.0]
        for sign in (-1, 1, -1, 1):
            prefix.extend(
                [
                    sign * rng.uniform(1.25, 2.5) * scale,
                    sign * rng.uniform(0.2, 0.9) * scale,
                ]
            )
        yield Experiment(
            f"catalogue-{family}",
            "uniaxialMaterial",
            family,
            ("trial_replacement",),
            {
                "args": args,
                "source": source,
                "scale": scale,
                "prefix": prefix,
                "trial": rng.uniform(-0.8, -0.1) * scale,
            },
        )


def audit(experiment, runner):
    p = experiment.parameters
    case = Case(
        experiment.name,
        experiment.family,
        experiment.kind,
        (p["trial"],),
        (p["scale"],),
        (1,),
        tuple(p["args"]),
        tuple(p["prefix"]),
    )
    return {"trial_replacement": audit_replacement(case, runner, keep=1)}
