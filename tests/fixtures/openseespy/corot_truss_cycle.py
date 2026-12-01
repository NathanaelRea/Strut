"""Shallow corotTruss toggle snapping through under displacement control.

Model from strut_parity/elem_corot_truss_large_rot.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)

ops.node(1, 0.0, 0.0)
ops.node(2, 6.0, 3.0)
ops.node(3, 14.0, 0.0)

ops.fix(1, 1, 1)
ops.fix(3, 1, 1)

ops.uniaxialMaterial("Steel02", 1, 250.0, 20000.0, 0.03, 18.0, 0.925, 0.15)

ops.element("corotTruss", 1, 1, 2, 1.2, 1)
ops.element("corotTruss", 2, 2, 3, 1.0, 1)

ops.recorder(
    "Node", "-precision", 16, "-file", "disp.out", "-node", 2, "-dof", 1, 2, "disp"
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "react.out",
    "-node",
    1,
    3,
    "-dof",
    1,
    2,
    "reaction",
)
ops.recorder("Element", "-precision", 16, "-file", "ele1_force.out", "-ele", 1, "force")
ops.recorder("Element", "-precision", 16, "-file", "ele2_force.out", "-ele", 2, "force")
ops.recorder(
    "Element", "-precision", 16, "-file", "ele1_axial.out", "-ele", 1, "axialForce"
)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "ele2_stress.out",
    "-ele",
    2,
    "material",
    "stress",
)

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 0.0, -1.0)

ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 40, 0)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 2, 2, -0.15)
ops.analysis("Static")


# Drive apex from y=+3.0 through y=0.0 (snap-through) to y=-4.5 (>50 deg total rotation), then reverse back
for du, nsteps in ((-0.15, 50), (0.15, 56), (-0.15, 44)):
    ops.integrator("DisplacementControl", 2, 2, du)
    for _ in range(nsteps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(2, 2)
        ops.eleResponse(1, "axialForce")
