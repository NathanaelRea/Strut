if "ops" not in globals():
    import openseespy.opensees as ops


responses = [
    (name,)
    for name in (
        "force",
        "forces",
        "globalForces",
        "globalforces",
        "globalForce",
        "localForce",
        "basicForce",
        "basicDeformation",
    )
]
responses += [
    ("material", name)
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
responses += [("material", 1, "stress"), ("-material", "stress")]

for dimension in (2, 3):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", dimension)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *([0.0] * dimension))
    ops.fix(1, *([1] * dimension))
    if dimension == 3:
        ops.fix(2, 0, 0, 1)
    ops.uniaxialMaterial("Steel01", 11, 50.0, 29000.0, 0.02)
    ops.element("CoupledZeroLength", 91, 1, 2, 1, 2, 11)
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
    ops.load(2, *(72.0, 36.0, 0.0)[:dimension])
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.analyze(1)
    for response in responses:
        ops.eleResponse(91, *response)
ops.wipe()
