if "ops" not in globals():
    import openseespy.opensees as ops


responses = (
    "force",
    "forces",
    "defo",
    "deformation",
    "deformations",
    "basicDeformation",
    "basicDeformations",
    "globalForce",
    "globalForces",
    "axialForce",
    "dampingForce",
    "localForce",
)
for dimension in (2, 3):
    ops.wipe()
    ndf = 3 if dimension == 2 else 6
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
    for name in responses:
        ops.recorder(
            "Element", "-file", f"{dimension}d-{name}.out", "-time", "-ele", 1, name
        )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, *(3.0, 0.5, 7.0, 0.4, 0.8, 1.1)[:ndf])
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.25)
    ops.analysis("Static")
    ops.analyze(4)
    for name in responses:
        ops.eleResponse(1, name)
ops.wipe()
