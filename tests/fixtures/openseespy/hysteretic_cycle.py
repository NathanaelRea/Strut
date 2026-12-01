"""Asymmetric Hysteretic backbone, pinching, and damage through reversals.

Model from strut_parity/uniaxial_hysteretic.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)

ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 0.0)

ops.fix(1, 1, 1)
ops.fix(2, 0, 1)

ops.uniaxialMaterial(
    "Hysteretic",
    1,
    100.0,
    0.005,
    140.0,
    0.02,
    60.0,
    0.05,
    -90.0,
    -0.004,
    -125.0,
    -0.018,
    -50.0,
    -0.045,
    0.6,
    0.4,
    0.02,
    0.01,
    0.3,
)

ops.uniaxialMaterial("Elastic", 2, 500.0)

ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
ops.element("zeroLength", 2, 1, 2, "-mat", 2, "-dir", 1)

ops.recorder(
    "Node", "-precision", 16, "-file", "disp.out", "-node", 2, "-dof", 1, "disp"
)
ops.recorder(
    "Node", "-precision", 16, "-file", "react.out", "-node", 1, "-dof", 1, "reaction"
)
ops.recorder("Element", "-precision", 16, "-file", "ele1_force.out", "-ele", 1, "force")
ops.recorder(
    "Element", "-precision", 16, "-file", "ele1_def.out", "-ele", 1, "deformation"
)

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 1.0, 0.0)

ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 40, 0)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 2, 1, 0.001)
ops.analysis("Static")


# Drive through all 3 backbone segments in both positive and negative directions with reversals
for du, nsteps in (
    (0.001, 12),
    (-0.001, 24),
    (0.001, 38),
    (-0.001, 60),
    (0.001, 88),
    (-0.001, 105),
    (0.001, 80),
):
    ops.integrator("DisplacementControl", 2, 1, du)
    for _ in range(nsteps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(2, 1)
        ops.eleResponse(1, "material", 1, "stressStrain")
