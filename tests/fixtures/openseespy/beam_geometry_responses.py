if "ops" not in globals():
    import openseespy.opensees as ops

for dimension in (2, 3):
    for kind in ("elasticBeamColumn", "forceBeamColumn", "dispBeamColumn"):
        ops.wipe()
        dofs = 3 if dimension == 2 else 6
        ops.model("basic", "-ndm", dimension, "-ndf", dofs)
        ops.node(1, *((0.0,) * dimension))
        ops.node(2, *((3.0, 4.0) if dimension == 2 else (3.0, 4.0, 12.0)))
        ops.fix(1, *((1,) * dofs))
        ops.geomTransf("Linear", 1, *((0.0, 0.0, 1.0) if dimension == 3 else ()))
        if kind == "elasticBeamColumn":
            properties = (
                (10.0, 29000.0, 100.0)
                if dimension == 2
                else (10.0, 29000.0, 11000.0, 20.0, 80.0, 100.0)
            )
            ops.element(kind, 1, 1, 2, *properties, 1)
        else:
            spatial = (80.0, 11000.0, 20.0) if dimension == 3 else ()
            ops.section("Elastic", 23, 29000.0, 10.0, 100.0, *spatial)
            ops.beamIntegration("Lobatto", 1, 23, 3)
            ops.element(kind, 1, 1, 2, 1, 1)
        ops.eleResponse(1, "sectionTags")
        ops.eleResponse(1, "sectionDisplacements")
        names = [
            "xaxis",
            "yaxis",
            "zaxis",
            "xlocal",
            "ylocal",
            "zlocal",
            "offsets",
            "rigidOffsets",
        ]
        if kind != "elasticBeamColumn":
            names.extend(
                [
                    "integrationPoints",
                    "integrationWeights",
                    "sectionTags",
                    "plasticRotation",
                    "plasticDeformation",
                ]
            )
        if kind == "forceBeamColumn":
            names.extend(["inflectionPoint", "tangentDrift", "sectionDisplacements"])
        if dimension == 3:
            names.extend(["basicForce", "basicForces"])
            names.extend(
                ["deformations", "basicDeformations"]
                if kind == "elasticBeamColumn"
                else ["basicDeformation", "chordRotation", "chordDeformation"]
            )
        if dimension == 2 and kind == "dispBeamColumn":
            names.extend(["dcurvdh", "dvdh"])
        for name in names:
            ops.recorder(
                "Element", "-file", f"{kind}-{dimension}-{name}.out", "-ele", 1, name
            )
        if kind == "forceBeamColumn":
            ops.recorder(
                "Element",
                "-file",
                f"{kind}-{dimension}-sectionDisplacements-local.out",
                "-ele",
                1,
                "sectionDisplacements",
                "local",
            )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1.0, *((0.0,) * (dofs - 1)))
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Newton")
        ops.analysis("Static")
        ops.analyze(1)
        for name in names:
            ops.eleResponse(1, name)
        if kind == "forceBeamColumn":
            ops.eleResponse(1, "sectionDisplacements", "local")
            ops.eleResponse(1, "sectionDisplacements", "other", "local")
        else:
            ops.eleResponse(1, "sectionDisplacements")
ops.wipe()

# Corotational transformations return zero point displacements independent of
# the uninitialized station in the reference element's response object.
for dimension in (2, 3):
    dofs = 3 if dimension == 2 else 6
    ops.model("basic", "-ndm", dimension, "-ndf", dofs)
    ops.node(1, *((0.0,) * dimension))
    ops.node(2, 5.0, *((0.0,) * (dimension - 1)))
    ops.fix(1, *((1,) * dofs))
    ops.geomTransf("Corotational", 1, *((0.0, 0.0, 1.0) if dimension == 3 else ()))
    ops.section(
        "Elastic",
        1,
        29000.0,
        10.0,
        100.0,
        *((80.0, 11000.0, 20.0) if dimension == 3 else ()),
    )
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
    ops.recorder(
        "Element", "-file", f"cbdi-{dimension}.out", "-ele", 1, "cbdiDisplacements", 0.5
    )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0, *((0.0,) * (dofs - 1)))
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Newton")
    ops.analysis("Static")
    ops.analyze(1)
    ops.eleResponse(1, "cbdiDisplacements")
    ops.eleResponse(1, "cbdiDisplacements", 0.5)
    ops.eleResponse(1, "sectionDisplacements")
    ops.wipe()

ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0.0, 0.0)
ops.node(2, 5.0, 0.0)
ops.fix(1, 1, 1, 1)
ops.geomTransf("PDelta", 1)
ops.section("Elastic", 1, 29000.0, 10.0, 100.0)
ops.beamIntegration("Lobatto", 1, 1, 4)
ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
for name in ("dvdh", "dcurvdh"):
    ops.recorder("Element", "-file", f"pdelta-{name}.out", "-ele", 1, name)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 1.0, 0.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.integrator("LoadControl", 1.0)
ops.algorithm("Newton")
ops.analysis("Static")
ops.analyze(1)
ops.eleResponse(1, "dvdh")
ops.eleResponse(1, "dcurvdh")
ops.wipe()
