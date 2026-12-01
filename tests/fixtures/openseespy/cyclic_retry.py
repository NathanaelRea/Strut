"""Retry a failed Steel01 cycle step with ModifiedNewton, then restore Newton."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
for tag in (1, 2, 3):
    ops.node(tag, 0, 0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.fix(3, 0, 1)

ops.uniaxialMaterial("Steel01", 1, 2.0, 100.0, 0.2)
ops.uniaxialMaterial("Elastic", 2, 20.0)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
ops.element("zeroLength", 2, 2, 3, "-mat", 2, "-dir", 1)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(3, 1.0, 0.0)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-time",
    "-file",
    "cycle.out",
    "-node",
    2,
    3,
    "-dof",
    1,
    "disp",
)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 1)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 3, 1, 0.04)
ops.analysis("Static")

history = []
failed_steps = []
for increment, steps in ((0.04, 5), (-0.04, 10), (0.04, 5)):
    ops.integrator("DisplacementControl", 3, 1, increment)
    for _ in range(steps):
        ok = ops.analyze(1)
        if ok != 0:
            failed_steps.append((ok, ops.getTime(), ops.nodeDisp(3, 1)))
            ops.test("NormDispIncr", 1e-10, 50)
            ops.algorithm("ModifiedNewton")
            ok = ops.analyze(1)
            ops.test("NormDispIncr", 1e-10, 1)
            ops.algorithm("Newton")
        if ok != 0:
            raise RuntimeError(f"Cyclic analysis failed after retry: {ok}")
        displacement = ops.nodeDisp(2, 1)
        (stress,) = ops.eleResponse(1, "material", 1, "stress")
        load_factor = ops.getTime()
        history.append((displacement, stress, load_factor))

assert failed_steps
