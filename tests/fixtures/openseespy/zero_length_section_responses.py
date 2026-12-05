if "ops" not in globals():
    import openseespy.opensees as ops


responses = [
    (name,)
    for name in (
        "force",
        "forces",
        "globalForces",
        "globalforces",
        "basicForce",
        "basicForces",
        "localForce",
        "localForces",
        "basicStiffness",
        "defo",
        "deformation",
        "deformations",
        "basicDeformation",
        "xaxis",
        "yaxis",
        "zaxis",
        "globalForce",
        "basicDeformations",
        "axialForce",
    )
]
responses += [
    (*selector, name)
    for selector in (("section",), ("section", 1))
    for name in (
        "code",
        "forces",
        "force",
        "deformation",
        "deformations",
        "forceAndDeformation",
        "stiffness",
        "flexibility",
    )
]
responses += [("section", 2, "force"), ("material", 1, "stress")]

for dimension, ndf in ((2, 3), (3, 6)):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", ndf)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *([0.0] * dimension))
    ops.fix(1, *([1] * ndf))
    ops.fix(2, 0, *([1] * (ndf - 2)), 0)
    ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
    ops.uniaxialMaterial("Elastic", 2, 7000.0)
    ops.section("Aggregator", 11, 2, "Mz", 1, "P")
    ops.element("zeroLengthSection", 91, 1, 2, 11)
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
    ops.load(2, 120.0, *([0.0] * (ndf - 2)), 38.0)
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
