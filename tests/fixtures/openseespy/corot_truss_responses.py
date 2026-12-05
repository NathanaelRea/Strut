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
        "localForces",
        "defo",
        "deformation",
        "deformations",
        "basicDefo",
        "basicDeformation",
        "basicDeformations",
        "localForce",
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

for dimension in (2, 3):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", dimension)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *(10.0, 3.0, 2.0)[:dimension])
    ops.fix(1, *([1] * dimension))
    ops.fix(2, 0, *([1] * (dimension - 1)))
    ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
    ops.element("corotTruss", 1, 1, 2, 2.0, 1)
    for index, response in enumerate(responses):
        ops.recorder(
            "Element",
            "-file",
            f"{dimension}d-{index}.out",
            "-time",
            "-ele",
            1,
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
        ops.eleResponse(1, *response)
ops.wipe()
