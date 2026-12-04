if "ops" not in globals():
    import openseespy.opensees as ops


for dimension, ndf in ((2, 3), (3, 6)):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", ndf)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *([0.0] * dimension))
    ops.fix(1, *([1] * ndf))
    ops.fix(2, 0, 0, *([1] * (ndf - 2)))
    ops.nDMaterial("ElasticIsotropic", 1, 2000.0, 0.25)
    ops.element("zeroLengthND", 91, 1, 2, 1)
    responses = [
        (name,)
        for name in (
            "basicForce",
            "basicForces",
            "defo",
            "deformation",
            "deformations",
            "basicDeformation",
            "basicDeformations",
            "localForce",
            "globalForce",
        )
    ]
    if dimension == 2:
        responses += [("force",), ("forces",), ("globalForces",), ("globalforces",)]
    responses += [
        ("material", name)
        for name in (
            "stress",
            "stresses",
            "strain",
            "strains",
            "tangent",
            "Tangent",
            "TempAndElong",
        )
    ]
    responses += [("material", 1, "stress"), ("material", "stressStrain")]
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
    ops.load(2, 60.0, -20.0, *([0.0] * (ndf - 2)))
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
