if "ops" not in globals():
    import openseespy.opensees as ops


responses = [
    (name,)
    for name in (
        "force",
        "forces",
        "globalForce",
        "globalForces",
        "localForce",
        "localForces",
        "basicForce",
        "basicForces",
        "localDisplacement",
        "localDisplacements",
        "deformation",
        "deformations",
        "basicDeformation",
        "basicDeformations",
        "basicDisplacement",
        "basicDisplacements",
        "defoANDforce",
        "deformationANDforce",
        "deformationsANDforces",
        "xaxis",
        "yaxis",
        "zaxis",
        "materials",
        "directions",
        "axialForce",
        "rayleighForces",
        "dampingForces",
    )
]
responses += [
    ("material", index, name)
    for index in (1, 2)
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
responses += [
    ("material", 3, "stress"),
    ("-material", 1, "stress"),
    ("material", "stress"),
]

for dimension in (2, 3):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", dimension)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *(4.0, 3.0, 0.0)[:dimension])
    ops.fix(1, *([1] * dimension))
    if dimension == 3:
        ops.fix(2, 0, 0, 1)
    ops.uniaxialMaterial("Steel01", 11, 50.0, 29000.0, 0.02)
    ops.uniaxialMaterial("Elastic", 22, 1000.0)
    ops.element("twoNodeLink", 91, 1, 2, "-mat", 11, 22, "-dir", 1, 2, "-doRayleigh")
    ops.mass(2, *([1.0] * dimension))
    ops.rayleigh(0.0, 0.001, 0.002, 0.003)
    for index, response in enumerate(responses):
        ops.recorder(
            "Element",
            "-file",
            f"{dimension}d-{index}.out",
            "-time",
            "-ele",
            91,
            *response,
        )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, *(850.0, 500.0, 0.0)[:dimension])
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    ops.analyze(10, 0.02)
    for response in responses:
        ops.eleResponse(91, *response)
ops.wipe()
