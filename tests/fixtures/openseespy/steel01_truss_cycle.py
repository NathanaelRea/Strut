"""Displacement reversals through yield in a Steel01 truss."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0, 0)
ops.node(2, 1, 0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.uniaxialMaterial("Steel01", 1, 250, 200000, 0.01)
ops.element("truss", 1, 1, 2, 1, 1)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 1, 0)

ops.recorder(
    "Element",
    "-precision",
    16,
    "-time",
    "-file",
    "stress.out",
    "-ele",
    1,
    "material",
    "stress",
)
ops.constraints("Plain")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 20)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 2, 1, 0.001)
ops.analysis("Static")

targets = [0.004, -0.006, 0.003, 0.0]
for target in targets:
    increment = (target - ops.nodeDisp(2, 1)) / 4
    ops.integrator("DisplacementControl", 2, 1, increment)
    for _ in range(4):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Steel cycle failed: {ok}")
        ops.eleResponse(1, "material", "stress")
        ops.reactions()
        ops.nodeReaction(1, 1)
