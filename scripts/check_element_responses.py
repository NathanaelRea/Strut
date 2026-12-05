#!/usr/bin/env python3
"""Compare isolated element queries against pinned OpenSeesPy and Tcl engines."""

import argparse
import importlib
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory


def model_spatial_beam(ops, kind):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 100.0, 0.0, 0.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
    ops.section("Fiber", 1, "-GJ", 30000.0)
    ops.patch("rect", 1, 8, 2, -5.0, -3.0, 5.0, 3.0)
    ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element(kind, 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, -100.0, 5.0, 1.0, 2.0, 0.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.analyze(1)


def model_yielded_beam(ops, kind, dimension):
    ndf = 3 if dimension == 2 else 6
    materials = (
        ("Steel01", 50.0, 29000.0, 0.02),
        ("Steel02", 50.0, 29000.0, 0.02, 18.0, 0.925, 0.15),
        ("Concrete01", -4.0, -0.002, -1.0, -0.008),
        ("Concrete02", -4.0, -0.002, -1.0, -0.008, 0.1, 0.4, 200.0),
        ("Elastic", 29000.0),
    )
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", ndf)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, 100.0, *([0.0] * (dimension - 1)))
    ops.fix(1, *([1] * ndf))
    ops.fix(2, 0, *([1] * (ndf - 1)))
    for tag, (name, *parameters) in enumerate(materials, 1):
        ops.uniaxialMaterial(name, tag, *parameters)
    torsion = ("-GJ", 1000.0) if dimension == 3 else ()
    ops.section("Fiber", 1, *torsion)
    for tag, z in enumerate((-1.0, 1.0, -2.0, 2.0, 0.0), 1):
        ops.fiber(tag - 3, z, 1.0, tag)
    orientation = (0.0, 0.0, 1.0) if dimension == 3 else ()
    ops.geomTransf("Linear", 1, *orientation)
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element(kind, 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, -1.0, *([0.0] * (ndf - 1)))
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-11, 30)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2, 1, -0.11)
    ops.analysis("Static")
    if ops.analyze(3) != 0:
        raise RuntimeError(
            "yielded fiber probe failed to reach the requested displacement"
        )


def model(ops, kind, dimension=2, yielded=False):
    if yielded:
        model_yielded_beam(ops, kind, dimension)
        return
    if dimension == 3:
        model_spatial_beam(ops, kind)
        return
    if kind in ("elasticBeamColumn3d", "forceBeamColumn3d", "dispBeamColumn3d"):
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
        ops.node(2, 10.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.element("truss", 1, 1, 2, 2.0, 1)
    elif kind.startswith("zeroLengthRocking"):
        dimension = int(kind[-2])
        ndf = 3 if dimension == 2 else 6
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", ndf)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *([0.0] * dimension))
        ops.fix(1, *([1] * ndf))
        ops.uniaxialMaterial("Elastic", 10, 500.0)
        ops.element(
            "zeroLength", 10, 1, 2, "-mat", *([10] * ndf), "-dir", *range(1, ndf + 1)
        )
        ops.element(
            "zeroLengthRocking",
            1,
            1,
            2,
            20,
            0.35,
            0.17,
            1600,
            "-orient",
            0,
            1,
            0,
            -1,
            0,
            0,
            "-xi",
            0.002,
            "-dTol",
            0.0005,
            "-vTol",
            0.002,
        )
    elif kind in ("zeroLengthContactNTS2D", "zeroLengthInterface2D"):
        primary_dof = 3 if kind == "zeroLengthInterface2D" else 2
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 0.0, 0.0)
        ops.fix(1, 1, 1)
        ops.mass(2, 1.0, 1.0)
        if primary_dof == 3:
            ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(11, -0.5, 0.0)
        ops.node(12, 0.5, 0.0)
        for tag in (11, 12):
            ops.fix(tag, *([1] * primary_dof))
        ops.uniaxialMaterial("Elastic", 10, 180.0)
        ops.element("zeroLength", 10, 1, 2, "-mat", 10, 10, "-dir", 1, 2)
        dofs = ("-dof", 2, 3) if primary_dof == 3 else ()
        ops.element(
            kind,
            1,
            "-sNdNum",
            1,
            "-pNdNum",
            2,
            *dofs,
            "-Nodes",
            2,
            11,
            12,
            10000.0,
            4000.0,
            20.0,
        )
        ops.rayleigh(0.0, 0.001, 0.002, 0.003)
    elif kind.startswith("zeroLengthContactASDimplex"):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *([0.0] * dimension))
        ops.fix(1, *([1] * dimension))
        ops.uniaxialMaterial("Elastic", 10, 180.0)
        ops.element(
            "zeroLength",
            10,
            1,
            2,
            "-mat",
            *([10] * dimension),
            "-dir",
            *range(1, dimension + 1),
        )
        normal = (0.0, 1.0, 0.0) if dimension == 2 else (0.0, 0.0, 1.0)
        ops.element(
            "zeroLengthContactASDimplex",
            1,
            1,
            2,
            10000.0,
            4000.0,
            0.35,
            "-orient",
            *normal,
            "-intType",
            1,
        )
    elif kind in ("zeroLengthContact2D", "zeroLengthContact3D", "zeroLengthImpact3D"):
        dimension = 2 if kind == "zeroLengthContact2D" else 3
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *([0.0] * dimension))
        ops.fix(1, *([1] * dimension))
        ops.mass(2, *([1.0] * dimension))
        ops.uniaxialMaterial("Elastic", 10, 180.0)
        ops.element(
            "zeroLength",
            10,
            1,
            2,
            "-mat",
            *([10] * dimension),
            "-dir",
            *range(1, dimension + 1),
        )
        contact = ("-normal", 0.0, 2.0) if dimension == 2 else (2.0, 3)
        if kind == "zeroLengthImpact3D":
            ops.element(
                kind, 1, 2, 1, 3, 0.0005, 0.35, 4000.0, 10000.0, 1500.0, 0.0012, 2.0
            )
        else:
            ops.element(kind, 1, 2, 1, 10000.0, 4000.0, 0.35, *contact)
        ops.rayleigh(0.0, 0.001, 0.002, 0.003)
    elif kind == "fTruss2d":
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 4.0, 3.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.element("fTruss", 1, 1, 2, 2.0, 1500.0)
        ops.mass(2, 1.0, 0.0)
        ops.rayleigh(0.0, 0.001, 0.002, 0.003)
    elif kind.startswith("N4BiaxialTruss"):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        y, z = (1.0, 0.0) if dimension == 2 else (0.6, 0.8)
        for index, point in enumerate(((0, 0, 0), (2, y, z), (2, 0, 0), (0, y, z)), 1):
            ops.node(index, *point[:dimension])
        for index in (1, 3):
            ops.fix(index, *([1] * dimension))
        for index in (2, 4):
            ops.fix(index, 0, *([1] * (dimension - 1)))
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.element("N4BiaxialTruss", 1, 1, 2, 3, 4, 2.0, 1)
    elif kind.startswith("InertiaTruss"):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *(4.0, 3.0, 0.0)[:dimension])
        ops.fix(1, *([1] * dimension))
        ops.fix(2, 0, *([1] * (dimension - 1)))
        ops.mass(2, *([1.0] * dimension))
        ops.uniaxialMaterial("Elastic", 1, 2500.0)
        ops.element("InertiaTruss", 1, 1, 2, 2.5)
        ops.element("truss", 2, 1, 2, 1.0, 1)
    elif kind.startswith(("Truss2-", "CorotTruss2-")):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        for tag, x, y in ((1, 0.0, 0.0), (2, 10.0, 0.0), (3, 5.0, -2.0), (4, 5.0, 2.0)):
            ops.node(tag, *(x, y, 0.0)[:dimension])
        for tag in (1, 3, 4):
            ops.fix(tag, *([1] * dimension))
        ops.fix(2, 0, *([1] * (dimension - 1)))
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.element(kind.split("-")[0], 1, 1, 2, 3, 4, 2.0, 1)
    elif kind.startswith(("corotTruss", "trussSection")):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *(10.0, 3.0, 2.0)[:dimension])
        ops.fix(1, *([1] * dimension))
        ops.fix(2, 0, *([1] * (dimension - 1)))
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        if "Section" in kind:
            ops.section("Uniaxial", 1, 1, "P")
            ops.element(kind[:-2], 1, 1, 2, 1)
        else:
            ops.element("corotTruss", 1, 1, 2, 2.0, 1)
    elif kind.startswith("CoupledZeroLength"):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *([0.0] * dimension))
        ops.fix(1, *([1] * dimension))
        if dimension == 3:
            ops.fix(2, 0, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.element("CoupledZeroLength", 1, 1, 2, 1, 2, 1)
    elif kind.startswith("twoNodeLink"):
        dimension = int(kind[-2])
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *(4.0, 3.0, 0.0)[:dimension])
        ops.fix(1, *([1] * dimension))
        if dimension == 3:
            ops.fix(2, 0, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.uniaxialMaterial("Elastic", 2, 1000.0)
        ops.element("twoNodeLink", 1, 1, 2, "-mat", 1, 2, "-dir", 1, 2, "-doRayleigh")
        ops.mass(2, *([1.0] * dimension))
        ops.rayleigh(0.0, 0.001, 0.002, 0.003)
    elif kind.startswith("zeroLengthND"):
        dimension = int(kind[-2])
        ndf = 3 if dimension == 2 else 6
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", ndf)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *([0.0] * dimension))
        ops.fix(1, *([1] * ndf))
        ops.fix(2, 0, 0, *([1] * (ndf - 2)))
        ops.nDMaterial("ElasticIsotropic", 1, 2000.0, 0.25)
        ops.element("zeroLengthND", 1, 1, 2, 1)
    elif kind.startswith("zeroLengthSection"):
        dimension = int(kind[-2])
        ndf = 3 if dimension == 2 else 6
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", ndf)
        ops.node(1, *([0.0] * dimension))
        ops.node(2, *([0.0] * dimension))
        ops.fix(1, *([1] * ndf))
        ops.fix(2, 0, *([1] * (ndf - 1)))
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.section("Uniaxial", 1, 1, "P")
        ops.element("zeroLengthSection", 1, 1, 2, 1)
    elif kind == "zeroLength":
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 0.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.uniaxialMaterial("Elastic", 2, 1000.0)
        ops.element(
            "zeroLength",
            1,
            1,
            2,
            "-mat",
            1,
            2,
            "-dir",
            1,
            2,
            "-orient",
            4,
            3,
            0,
            -3,
            4,
            0,
            "-doRayleigh",
            1,
        )
        ops.mass(2, 1.0, 0.0)
        ops.rayleigh(0.0, 0.001, 0.002, 0.003)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    if kind.startswith("zeroLengthRocking"):
        ops.load(2, *(3.0, 0.5, 7.0, 0.4, 0.8, 1.1)[:ndf])
    elif kind in ("zeroLengthContactNTS2D", "zeroLengthInterface2D"):
        ops.load(2, 13.0, 120.0)
    elif kind.startswith("zeroLengthContactASDimplex"):
        ops.load(2, *(50.0, -120.0) if dimension == 2 else (50.0, 6.0, -120.0))
    elif kind == "zeroLengthContact2D":
        ops.load(2, 13.0, -120.0)
    elif kind in ("zeroLengthContact3D", "zeroLengthImpact3D"):
        ops.load(2, 13.0, 6.0, -120.0)
    elif kind.startswith("N4BiaxialTruss"):
        ops.load(2, 120.0, *([0.0] * (dimension - 1)))
        ops.load(4, -110.0, *([0.0] * (dimension - 1)))
    elif kind.startswith("InertiaTruss"):
        ops.load(2, 300.0, *([0.0] * (dimension - 1)))
    elif kind.startswith("CoupledZeroLength"):
        ops.load(2, *(72.0, 36.0, 0.0)[:dimension])
    elif kind.startswith("twoNodeLink"):
        ops.load(2, *(850.0, 500.0, 0.0)[:dimension])
    elif kind.startswith("zeroLengthND"):
        ops.load(2, 60.0, -20.0, *([0.0] * (ndf - 2)))
    elif kind.startswith("zeroLengthSection"):
        ops.load(2, 120.0, *([0.0] * (ndf - 1)))
    elif kind.endswith("3d"):
        ops.load(2, 120.0, 0.0, 0.0)
    elif kind in ("truss", "zeroLength") or kind.endswith("2d"):
        ops.load(2, 3000.0 if kind == "zeroLength" else 120.0, 0.0)
    else:
        ops.load(2, 5.0, -100.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    if kind == "zeroLength" or kind.startswith(
        (
            "twoNodeLink",
            "InertiaTruss",
            "fTruss",
            "zeroLengthContact2D",
            "zeroLengthContact3D",
            "zeroLengthContactNTS2D",
            "zeroLengthInterface2D",
            "zeroLengthImpact3D",
        )
    ):
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        status = ops.analyze(10, 0.02)
    else:
        steps = (
            4
            if kind.startswith(("zeroLengthContactASDimplex", "zeroLengthRocking"))
            else 2
            if kind.startswith(("truss", "corotTruss", "zeroLengthSection"))
            else 1
        )
        ops.integrator("LoadControl", 1.0 / steps)
        ops.analysis("Static")
        status = ops.analyze(steps)
    if status != 0:
        raise RuntimeError(f"{kind} analysis failed with status {status}")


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
    "corotTruss2d": "truss/CorotTruss",
    "corotTruss3d": "truss/CorotTruss",
    "trussSection2d": "truss/TrussSection",
    "trussSection3d": "truss/TrussSection",
    "corotTrussSection2d": "truss/CorotTrussSection",
    "corotTrussSection3d": "truss/CorotTrussSection",
    "zeroLengthSection2d": "zeroLength/ZeroLengthSection",
    "zeroLengthSection3d": "zeroLength/ZeroLengthSection",
    "twoNodeLink2d": "twoNodeLink/TwoNodeLink",
    "twoNodeLink3d": "twoNodeLink/TwoNodeLink",
    "CoupledZeroLength2d": "zeroLength/CoupledZeroLength",
    "CoupledZeroLength3d": "zeroLength/CoupledZeroLength",
    "zeroLengthND2d": "zeroLength/ZeroLengthND",
    "zeroLengthND3d": "zeroLength/ZeroLengthND",
    "Truss2-2d": "truss/Truss2",
    "Truss2-3d": "truss/Truss2",
    "CorotTruss2-2d": "truss/CorotTruss2",
    "CorotTruss2-3d": "truss/CorotTruss2",
    "InertiaTruss2d": "truss/InertiaTruss",
    "InertiaTruss3d": "truss/InertiaTruss",
    "zeroLengthContactASDimplex2d": "zeroLength/ZeroLengthContactASDimplex",
    "zeroLengthContactASDimplex3d": "zeroLength/ZeroLengthContactASDimplex",
    "zeroLengthContact2D": "zeroLength/ZeroLengthContact2D",
    "zeroLengthContact3D": "zeroLength/ZeroLengthContact3D",
    "zeroLengthContactNTS2D": "zeroLength/ZeroLengthContactNTS2D",
    "zeroLengthInterface2D": "zeroLength/ZeroLengthInterface2D",
    "zeroLengthImpact3D": "zeroLength/ZeroLengthImpact3D",
    "zeroLengthRocking2d": "zeroLength/ZeroLengthRocking",
    "zeroLengthRocking3d": "zeroLength/ZeroLengthRocking",
    "ZeroLengthVG_HG": "zeroLength/ZeroLengthVG_HG",
    "fTruss2d": "Element",
    "N4BiaxialTruss2d": "truss/N4BiaxialTruss",
    "N4BiaxialTruss3d": "truss/N4BiaxialTruss",
}
REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "docs/agent-reference/OpenSees/SRC"
GATED_FIXTURE = (
    REPO / "tests/fixtures/strut_parity/elem_vertical_gate_zero_length_responses.tcl"
)
ALIAS = re.compile(r'\bstrcmp\s*\(\s*argv\[0\]\s*,\s*"([^"]+)"')


def aliases(source):
    text = (ROOT / (source + ".cpp")).read_text(errors="replace")
    response = re.split(r"::setResponse\s*\(", text, maxsplit=1)[1]
    return set(ALIAS.findall(re.split(r"::getResponse\s*\(", response, maxsplit=1)[0]))


def queries(kind, sample, dimension=2):
    element = list(ELE)
    material = list(MAT)
    section = list(SEC)
    if not sample:
        element += sorted(
            (
                aliases("element/" + CLASSES[kind].replace("2d", f"{dimension}d"))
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
                aliases(f"material/section/FiberSection{dimension}d")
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
    if kind in (
        "corotTruss2d",
        "corotTruss3d",
        "Truss2-2d",
        "Truss2-3d",
        "CorotTruss2-2d",
        "CorotTruss2-3d",
    ):
        for prefix in ("material", "-material"):
            result += [[prefix, name] for name in material]
            result += [[prefix, 1, name] for name in material]
            result += [[prefix, 2, name] for name in material]
    if kind == "ZeroLengthVG_HG":
        for selector in (
            ("material",),
            ("material", 1),
            ("material", 2),
            ("material", 3),
            ("-material", 1),
        ):
            result += [[*selector, name] for name in material]
    if kind.startswith("N4BiaxialTruss"):
        for selector in (
            ("material",),
            ("material", 1),
            ("material", 2),
            ("-material",),
        ):
            result += [[*selector, name] for name in material]
    if kind.startswith("zeroLengthND"):
        nested = set(MAT) | aliases("material/nD/NDMaterial")
        for selector in (("material",), ("material", 1), ("-material",)):
            result += [[*selector, name] for name in sorted(nested)]
    if kind.startswith("CoupledZeroLength"):
        for selector in (("material",), ("material", 1), ("-material",)):
            result += [[*selector, name] for name in material]
    if kind.startswith("twoNodeLink"):
        for selector in (
            ("material",),
            ("material", 1),
            ("material", 2),
            ("material", 3),
            ("-material", 1),
        ):
            result += [[*selector, name] for name in material]
    if kind.startswith(("trussSection", "corotTrussSection", "zeroLengthSection")):
        section_names = set(SEC) | aliases("material/section/SectionForceDeformation")
        for selector in (("section",), ("section", 1), ("section", 2)):
            result += [[*selector, name] for name in sorted(section_names)]
        result += [
            ["material", "stress"],
            ["material", 1, "stress"],
            ["material", "energy"],
        ]
    return result


def beam_section_queries(kind, sample, dimension, mode, yielded=False):
    names = [
        tokens
        for tokens in queries(kind, sample, dimension)
        if tokens[0] == "section" and (mode == "all" or tokens[2:3] == ["fiber"])
    ]
    if kind not in ("forceBeamColumn", "dispBeamColumn"):
        return names
    if yielded:
        material_names = sorted(
            {tokens[-1] for tokens in names if tokens[2:3] == ["fiber"]}
        )
        return [
            ["section", 1, "fiber", -1.5, 0.9, *selector, name]
            for selector in ((), (1,), (2,), (3,), (4,), (5,))
            for name in material_names
        ]
    names.append(["section", 1, "fiber", 0, "stressStrain"])
    if dimension == 2:
        names += [
            ["section", 1, "fiberIndex", 0, "stressStrain"],
            ["section", 1, "fiberIndex", 1000, "stress"],
        ]
    if mode == "all":
        names += [
            ["section", "fiber", 0.0, 0.0, "stressStrain"],
            ["section", "fiber", 4.0, 0.0, 1, "stressStrain"],
        ]
        names += [
            ["sectionX", x, "force"]
            for x in (0.0, 25.0, 25.00000001, 25.01, 75.0, 200.0)
        ]
        names += [
            ["sectionX", 75.01, *tokens[2:]]
            for tokens in queries(kind, sample, dimension)
            if tokens[:2] == ["section", 1]
        ]
    return names


def query(mod, kind, args, dimension=2, yielded=False):
    ops = importlib.import_module(mod)
    model(ops, kind, dimension, yielded)
    try:
        result = ops.eleResponse(1, *args)
    except Exception as exc:  # noqa: BLE001 - Capture any backend query error.
        result = "EXC " + type(exc).__name__
    print("RESULT " + json.dumps(result), flush=True)


def run(python, module, kind, args, *, dimension=2, yielded=False):
    process = subprocess.run(
        [
            python,
            __file__,
            "--dimension",
            str(dimension),
            *(["--yielded"] if yielded else []),
            "--query",
            module,
            kind,
            json.dumps(args),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    for line in process.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return f"CRASH rc={process.returncode}"


class TclModel:
    """Render the same model calls in Tcl, including scoped loads and fibers."""

    def __init__(self):
        self.lines = []
        self.body = None

    def finish_body(self):
        if self.body is not None:
            self.lines.append("}")
            self.body = None

    def __getattr__(self, command):
        return partial(self.append, command)

    def append(self, command, *args):
        if self.body is not None and command not in self.body:
            self.finish_body()
        line = " ".join([command, *map(str, args)])
        if command == "pattern":
            self.body = {"load", "eleLoad", "sp"}
            line += " {"
        elif command == "section" and args[0] == "Fiber":
            self.body = {"fiber", "patch", "layer"}
            line += " {"
        elif command == "analyze":
            line = f'if {{[{line}] != 0}} {{error "probe analysis failed"}}'
        self.lines.append(line)
        return 0


def run_tcl_session(binary, kind, names, *, dimension=2, yielded=False):
    tcl = TclModel()
    model(tcl, kind, dimension, yielded)
    tcl.finish_body()
    for index, tokens in enumerate(names):
        command = "eleResponse 1 " + " ".join(
            "{" + str(token) + "}" for token in tokens
        )
        tcl.lines.append(
            f"puts stdout [list RESULT {index} [catch {{{command}}} value] $value]"
        )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        script = root / "responses.tcl"
        script.write_text("\n".join(tcl.lines) + "\n")
        process = subprocess.run(
            [binary, "--interactive-tcl", script],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    missing = f"CRASH rc={process.returncode}: {process.stderr.strip()}"
    results = [missing] * len(names)
    for line in process.stdout.splitlines():
        if line.startswith("RESULT "):
            _, index, status, response = line.split(" ", 3)
            if status == "0":
                results[int(index)] = [
                    float(value) for value in response.strip("{}").split()
                ]
            else:
                results[int(index)] = f"EXC {response}"
    return results


def same(reference, result):
    if isinstance(reference, list) and isinstance(result, list):
        return len(reference) == len(result) and all(
            math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
            for a, b in zip(reference, result)
        )
    if reference in (None, []) and result in (None, []):
        return True
    return reference == result


def run_gated_tcl(binary, args):
    with TemporaryDirectory() as directory:
        fixture = Path(directory) / GATED_FIXTURE.name
        fixture.write_bytes(GATED_FIXTURE.read_bytes())
        process = subprocess.run(
            [binary, fixture],
            cwd=directory,
            env={**os.environ, "STRUT_GATE_QUERY": " ".join(map(str, args))},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    if process.returncode:
        return f"CRASH rc={process.returncode}"
    for line in (process.stdout + "\n" + process.stderr).splitlines():
        if line.startswith("GATE_RESPONSE"):
            return [float(value) for value in line.split()[1:]]
    return "EXC missing Tcl response"


def gated_time_only_recorders(binary, candidate=False):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        fixture = root / GATED_FIXTURE.name
        fixture.write_bytes(GATED_FIXTURE.read_bytes())
        subprocess.run(
            # The live path writes OpenSees recorder file names; the staged
            # path splits them per element.
            [binary, *(["--interactive-tcl"] if candidate else []), fixture],
            cwd=root,
            env={**os.environ, "STRUT_GATE_REJECTED_RECORDERS": "1"},
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if candidate:
            root /= fixture.stem
        return {
            path.name: [float(line) for line in path.read_text().splitlines()]
            for path in root.glob("*.out")
        }


def comparable_responses(kind, tokens, reference, result):
    if (
        kind == "zeroLengthND3d"
        and tokens in [["force"], ["forces"], ["globalForces"], ["globalforces"]]
        and isinstance(reference, list)
        and isinstance(result, list)
        and len(reference) == len(result) == 12
    ):
        # Out-of-bounds orientation reads affect the third component of each force triplet.
        return (
            [value for index, value in enumerate(reference) if index % 3 != 2],
            [value for index, value in enumerate(result) if index % 3 != 2],
        )
    return reference, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", default=sys.executable)
    parser.add_argument("--candidate-python", default=sys.executable)
    parser.add_argument("--element", action="append", choices=CLASSES)
    parser.add_argument("--element-level", action="store_true")
    parser.add_argument("--reference-tcl", type=Path)
    parser.add_argument(
        "--candidate-tcl", type=Path, default=REPO / "build/strut/strut"
    )
    parser.add_argument(
        "--tcl-session",
        action="store_true",
        help="compare Strut's Tcl session against the same OpenSeesPy responses",
    )
    parser.add_argument("--sample", action="store_true")
    parser.add_argument(
        "--yielded",
        action="store_true",
        help="probe five materials after three displacement steps",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        choices=(2, 3),
        default=2,
        help="model dimension (3 runs the two spatial beam-column models)",
    )
    parser.add_argument(
        "--beam-sections",
        choices=("all", "fibers"),
        help="limit the inventory to beam-column section responses",
    )
    parser.add_argument("--query", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.query:
        module, kind, tokens = args.query
        query(module, kind, json.loads(tokens), args.dimension, args.yielded)
        return
    if args.yielded:
        args.beam_sections = "fibers"
    agree = total = skipped = 0
    with ThreadPoolExecutor(8) as pool:
        kinds = args.element or (
            ("forceBeamColumn", "dispBeamColumn") if args.dimension == 3 else CLASSES
        )
        for kind in kinds:
            element_agree = 0
            names = queries(kind, args.sample, args.dimension)
            if args.element_level:
                names = [
                    tokens for tokens in names if not tokens[0].startswith("section")
                ]
            if args.beam_sections:
                names = beam_section_queries(
                    kind, args.sample, args.dimension, args.beam_sections, args.yielded
                )
            if not names:
                continue
            if args.tcl_session and kind == "fTruss2d":
                skipped += len(names)
                print(f"{kind}: {len(names)} skipped (Python-only element factory)")
                continue
            if kind == "ZeroLengthVG_HG":
                from command_coverage import opensees_binary

                ref_bin = (args.reference_tcl or opensees_binary()).resolve()
                candidate_bin = args.candidate_tcl.resolve()
                references = pool.map(partial(run_gated_tcl, ref_bin), names)
                results = pool.map(partial(run_gated_tcl, candidate_bin), names)
            else:
                references = pool.map(
                    partial(
                        run,
                        args.reference_python,
                        "openseespy.opensees",
                        kind,
                        dimension=args.dimension,
                        yielded=args.yielded,
                    ),
                    names,
                )
                if args.tcl_session:
                    results = run_tcl_session(
                        args.candidate_tcl.resolve(),
                        kind,
                        names,
                        dimension=args.dimension,
                        yielded=args.yielded,
                    )
                else:
                    results = pool.map(
                        partial(
                            run,
                            args.candidate_python,
                            "strut.opensees",
                            kind,
                            dimension=args.dimension,
                            yielded=args.yielded,
                        ),
                        names,
                    )
            for tokens, reference, result in zip(names, references, results):
                total += 1
                expected, actual = comparable_responses(kind, tokens, reference, result)
                if expected is not reference:
                    print(
                        f"{kind} {tokens!r}: skipped four entries affected by out-of-bounds orientation reads"
                    )
                if same(expected, actual):
                    agree += 1
                    element_agree += 1
                else:
                    print(
                        f"{kind} {tokens!r}\n  OpenSees {reference!r}\n  Strut {result!r}"
                    )
            print(
                f"{kind}: {element_agree} agree, {len(names) - element_agree} differ, of {len(names)}"
            )
            if kind == "ZeroLengthVG_HG":
                expected = gated_time_only_recorders(ref_bin)
                actual = gated_time_only_recorders(candidate_bin, candidate=True)
                if (
                    len(expected) != 4
                    or expected.keys() != actual.keys()
                    or not all(
                        values and same(values, actual[name])
                        for name, values in expected.items()
                    )
                ):
                    raise SystemExit(
                        f"{kind} time-only recorder mismatch: {expected!r} != {actual!r}"
                    )
                print(f"{kind}: {len(expected)} time-only recorder files match")
    print(f"{agree} agree, {total - agree} differ, of {total}")
    if skipped:
        print(f"{skipped} skipped")


if __name__ == "__main__":
    main()
