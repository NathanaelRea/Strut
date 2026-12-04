#!/usr/bin/env python3
"""Compare isolated element queries against the pinned OpenSeesPy engine."""

import argparse
import importlib
import json
import math
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path


def model(ops, kind):
    if kind.endswith("3d"):
        return spatial_model(ops, kind.removesuffix("3d"))
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, 100.0)
    ops.fix(1, 1, 1, 1)
    ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
    ops.section("Fiber", 1)
    ops.patch("rect", 1, 8, 1, -5.0, -3.0, 5.0, 3.0)
    ops.geomTransf("Linear", 1)
    ops.beamIntegration("Lobatto", 1, 1, 3)
    if kind == "elasticBeamColumn":
        ops.element(kind, 1, 1, 2, 10.0, 29000.0, 100.0, 1)
    elif kind in ("forceBeamColumn", "dispBeamColumn"):
        ops.element(kind, 1, 1, 2, 1, 1)
    elif kind == "truss":
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 100.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.element("truss", 1, 1, 2, 2.0, 1)
    elif kind == "zeroLength":
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 0.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    if kind in ("truss", "zeroLength"):
        ops.load(2, 30.0, 0.0)
    else:
        ops.load(2, 5.0, -100.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.analyze(1)


def spatial_model(ops, kind):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 4.0, 3.0, 12.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
    if kind == "elasticBeamColumn":
        ops.element(kind, 1, 1, 2, 10.0, 29000.0, 11000.0, 20.0, 80.0, 100.0, 1)
    else:
        ops.section("Elastic", 1, 29000.0, 10.0, 100.0, 80.0, 11000.0, 20.0)
        ops.beamIntegration("Lobatto", 1, 1, 3)
        ops.element(kind, 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 5.0, -30.0, 15.0, 2.0, 3.0, 4.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    if ops.analyze(1):
        raise RuntimeError("spatial beam analysis failed")


ELE = [
    "force",
    "forces",
    "globalForce",
    "globalForces",
    "globalforce",
    "localForce",
    "localForces",
    "localforce",
    "basicForce",
    "basicForces",
    "basicforce",
    "deformation",
    "deformations",
    "basicDeformation",
    "basicDeformations",
    "basicdeformation",
    "plasticDeformation",
    "plasticRotation",
    "chordRotation",
    "chordDeformation",
    "axialForce",
    "stiffness",
    "basicStiffness",
    "tangent",
    "integrationPoints",
    "integrationWeights",
    "xaxis",
    "yaxis",
    "xlocal",
    "ylocal",
    "RayleighForces",
    "rayleighForces",
    "dampingForces",
    "defo",
    "defoANDforce",
    "deformationANDforce",
    "deformationsANDforces",
    "energy",
    "offsets",
]
SEC = [
    "force",
    "forces",
    "deformation",
    "deformations",
    "forceAndDeformation",
    "stiffness",
    "flexibility",
    "fiberData",
    "fiberData2",
    "energy",
    "centroid",
]
MAT = [
    "stress",
    "strain",
    "stressStrain",
    "stressANDstrain",
    "stressAndStrain",
    "strainAndStress",
    "tangent",
    "stressStrainTangent",
    "plasticStrain",
    "energy",
    "stresses",
    "strains",
]

CLASSES = {
    "elasticBeamColumn": "elasticBeamColumn/ElasticBeam2d",
    "forceBeamColumn": "forceBeamColumn/ForceBeamColumn2d",
    "dispBeamColumn": "dispBeamColumn/DispBeamColumn2d",
    "elasticBeamColumn3d": "elasticBeamColumn/ElasticBeam3d",
    "forceBeamColumn3d": "forceBeamColumn/ForceBeamColumn3d",
    "dispBeamColumn3d": "dispBeamColumn/DispBeamColumn3d",
    "truss": "truss/Truss",
    "zeroLength": "zeroLength/ZeroLength",
}
ROOT = Path(__file__).resolve().parents[1] / "docs/agent-reference/OpenSees/SRC"
ALIAS = re.compile(r'\bstrcmp\s*\(\s*argv\[0\]\s*,\s*"([^"]+)"')


def aliases(source):
    text = (ROOT / (source + ".cpp")).read_text()
    return set(
        ALIAS.findall(text.split("::setResponse(", 1)[1].split("::getResponse(", 1)[0])
    )


def queries(kind, sample):
    element = list(ELE)
    material = list(MAT)
    section = list(SEC)
    if not sample:
        element += sorted(
            (
                aliases("element/" + CLASSES[kind])
                | aliases("element/Element")
                | (
                    aliases("coordTransformation/CrdTransf")
                    if "Beam" in kind
                    else set()
                )
            )
            - set(element)
            - {"section", "sectionX", "material", "-material"}
        )
        material += sorted(
            aliases("material/uniaxial/UniaxialMaterial") - set(material)
        )
        section += sorted(
            (
                aliases("material/section/FiberSection2d")
                | aliases("material/section/SectionForceDeformation")
            )
            - set(section)
            - {"fiber"}
        )
    result = [[name] for name in element]
    if kind in ("forceBeamColumn", "dispBeamColumn"):
        result += [["section", 1, name] for name in section]
        result += [["section", name] for name in section]
        result += [["section", 1, "fiber", 0.0, 0.0, name] for name in material]
        result += [["section", 1, "fiber", 4.0, 0.0, 1, name] for name in material]
    if kind in ("truss", "zeroLength"):
        result += [["material", name] for name in material]
        result += [["material", 1, name] for name in material]
        result += [[name] for name in material]
    return result


def query(mod, kind, args):
    ops = importlib.import_module(mod)
    model(ops, kind)
    try:
        result = ops.eleResponse(1, *args)
    except Exception as exc:  # noqa: BLE001 - Capture any backend query error.
        result = "EXC " + type(exc).__name__
    print("RESULT " + json.dumps(result), flush=True)


def run(python, module, kind, args):
    process = subprocess.run(
        [python, __file__, "--query", module, kind, json.dumps(args)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    for line in process.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return f"CRASH rc={process.returncode}"


def same(reference, result):
    if isinstance(reference, list) and isinstance(result, list):
        return len(reference) == len(result) and all(
            math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
            for a, b in zip(reference, result)
        )
    if reference in (None, []) and result in (None, []):
        return True
    return reference == result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", default=sys.executable)
    parser.add_argument("--candidate-python", default=sys.executable)
    parser.add_argument("--element", action="append", choices=CLASSES)
    parser.add_argument("--element-level", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--query", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.query:
        module, kind, tokens = args.query
        query(module, kind, json.loads(tokens))
        return
    agree = total = 0
    with ThreadPoolExecutor(8) as pool:
        for kind in args.element or CLASSES:
            names = queries(kind, args.sample)
            if args.element_level:
                names = [
                    tokens for tokens in names if not tokens[0].startswith("section")
                ]
            element_agree = 0
            references = pool.map(
                partial(run, args.reference_python, "openseespy.opensees", kind),
                names,
            )
            results = pool.map(
                partial(run, args.candidate_python, "strut.opensees", kind),
                names,
            )
            for tokens, reference, result in zip(names, references, results):
                total += 1
                if same(reference, result):
                    agree += 1
                    element_agree += 1
                else:
                    print(
                        f"{kind} {tokens!r}\n  OpenSeesPy {reference!r}\n  Strut {result!r}"
                    )
            print(
                f"{kind}: {element_agree} agree, {len(names) - element_agree} differ, of {len(names)}"
            )
    print(f"{agree} agree, {total - agree} differ, of {total}")


if __name__ == "__main__":
    main()
