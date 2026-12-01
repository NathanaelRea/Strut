"""Concrete01 spring in parallel with elastic stiffness, unloading and reloading."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0, 0)
ops.node(2, 0, 0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.uniaxialMaterial("Concrete01", 1, -30, -0.002, -6, -0.008)
ops.uniaxialMaterial("Elastic", 2, 6000)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
ops.element("zeroLength", 2, 1, 2, "-mat", 2, "-dir", 1)

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, -1.0, 0)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "stress_strain.out",
    "-ele",
    1,
    "material",
    1,
    "stressStrain",
)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 20)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 2, 1, -0.001)
ops.analysis("Static")

for increment, steps in ((-0.001, 5), (0.001, 6), (-0.001, 9), (0.001, 8)):
    ops.integrator("DisplacementControl", 2, 1, increment)
    for _ in range(steps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Concrete cycle failed: {ok}")
        ops.nodeDisp(2, 1)
        ops.eleResponse(1, "material", 1, "stressStrain")
