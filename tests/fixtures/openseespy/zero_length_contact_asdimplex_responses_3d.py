if "ops" not in globals():
    import openseespy.opensees as ops


responses = (
    "force",
    "forces",
    "globalForce",
    "globalForces",
    "localForce",
    "localForces",
    "displacement",
    "dispJump",
    "localDisplacement",
    "localDispJump",
    "localForceImplex",
    "localForcesImplex",
    "slip",
    "slipMultiplier",
    "normalContactForce",
    "NormalContactForce",
    "tangentialContactForce",
    "TangentialContactForce",
    "cres",
    "dampingForce",
    "axialForce",
)

dimension = 3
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
for name in responses:
    ops.recorder(
        "Element", "-file", f"{dimension}d-{name}.out", "-time", "-ele", 1, name
    )
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, *(50.0, -120.0) if dimension == 2 else (50.0, 6.0, -120.0))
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
