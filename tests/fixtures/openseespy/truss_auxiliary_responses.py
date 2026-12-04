if "ops" not in globals():
    import openseespy.opensees as ops


responses = [
    (name,)
    for name in (
        "force",
        "forces",
        "globalForce",
        "globalForces",
        "axialForce",
        "basicForce",
        "basicForces",
        "localForce",
        "localForces",
        "defo",
        "deformation",
        "deformations",
        "basicDefo",
        "basicDeformation",
        "basicDeformations",
        "basicStiffness",
        "energy",
    )
]
responses += [
    (*selector, name)
    for selector in (("material",), ("material", 1), ("-material",), ("-material", 1))
    for name in (
        "stress",
        "strain",
        "tangent",
        "plasticStrain",
        "stressStrain",
        "stressANDstrain",
        "stressAndStrain",
        "stressStrainTangent",
        "stressANDstrainANDtangent",
        "energy",
        "Energy",
        "TempElong",
        "tempANDelong",
    )
]

for element in ("Truss2", "CorotTruss2"):
    for dimension in (2, 3):
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dimension)
        for tag, point in enumerate(
            ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (5.0, -2.0, 0.0), (5.0, 2.0, 0.0)),
            start=1,
        ):
            ops.node(tag, *point[:dimension])
        for tag in (1, 3, 4):
            ops.fix(tag, *([1] * dimension))
        ops.fix(2, 0, *([1] * (dimension - 1)))
        ops.uniaxialMaterial("Steel01", 11, 50.0, 29000.0, 0.02)
        ops.element(element, 91, 1, 2, 3, 4, 2.0, 11)
        prefix = "" if element == "Truss2" else "corot-"
        for index, response in enumerate(responses):
            ops.recorder(
                "Element",
                "-file",
                f"{prefix}{dimension}d-{index}.out",
                "-time",
                "-ele",
                91,
                *response,
            )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 120.0, *([0.0] * (dimension - 1)))
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-10, 20)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.5)
        ops.analysis("Static")
        ops.analyze(2)
        for response in responses:
            ops.eleResponse(91, *response)
ops.wipe()
