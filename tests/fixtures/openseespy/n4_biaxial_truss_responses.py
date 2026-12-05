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
        "stiffness",
        "rayleighForces",
        "energy",
    )
]
responses += [
    (*selector, name)
    for selector in (("material",), ("material", 1), ("-material",), ("material", 2))
    for name in (
        "stress",
        "strain",
        "tangent",
        "stressStrain",
        "stressANDstrain",
        "stressAndStrain",
        "stressStrainTangent",
        "stressANDstrainANDtangent",
        "plasticStrain",
        "energy",
        "Energy",
        "TempElong",
        "tempANDelong",
    )
]
for dimension in (2, 3):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", dimension)
    y, z = (1.0, 0.0) if dimension == 2 else (0.6, 0.8)
    for tag, point in enumerate(((0, 0, 0), (2, y, z), (2, 0, 0), (0, y, z)), 1):
        ops.node(tag, *point[:dimension])
    for tag in (1, 3):
        ops.fix(tag, *([1] * dimension))
    for tag in (2, 4):
        ops.fix(tag, 0, *([1] * (dimension - 1)))
    ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
    ops.element("N4BiaxialTruss", 1, 1, 2, 3, 4, 2.0, 1)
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
    ops.load(4, -110.0, *([0.0] * (dimension - 1)))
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
