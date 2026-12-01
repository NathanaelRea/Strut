"""Circular patches and bar layers under axial preload and cyclic bending.

Model from strut_parity/section_fiber_circular_sector.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("BasicBuilder", "-ndm", 2, "-ndf", 3)
ops.node(1, 0, 0)
ops.node(2, 2, 0)
ops.fix(1, 1, 1, 1)
ops.uniaxialMaterial("Concrete02", 1, -30.0, -0.002, -6.0, -0.008, 0.1, 2.7, 1000.0)
ops.uniaxialMaterial("Steel02", 2, 420.0, 200000.0, 0.02, 18.0, 0.925, 0.15)
ops.section("Fiber", 1)
ops.patch("circ", 1, 12, 3, 0.015, -0.02, 0.04, 0.2, 0, 360)
ops.patch("circ", 1, 7, 2, 0.015, -0.02, 0.2, 0.23, 20, 165)
ops.layer("circ", 2, 8, 0.00015, 0.015, -0.02, 0.17)
ops.layer("circ", 2, 4, 0.0001, 0.015, -0.02, 0.21, 30, 150)
ops.geomTransf("PDelta", 1)
ops.beamIntegration("Lobatto", 1, 1, 5)
ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "disp.out",
    "-time",
    "-node",
    2,
    "-dof",
    1,
    2,
    3,
    "disp",
)
ops.recorder(
    "Element", "-precision", 16, "-file", "force.out", "-time", "-ele", 1, "force"
)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "section_force.out",
    "-time",
    "-ele",
    1,
    "section",
    1,
    "force",
)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "section_deformation.out",
    "-time",
    "-ele",
    1,
    "section",
    1,
    "deformation",
)

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, -0.7, 0.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 40)
ops.algorithm("Newton")
ops.integrator("LoadControl", 0.25)
ops.analysis("Static")
for _ in range(4):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.eleResponse(1, "section", 1, "force")
ops.loadConst("-time", 0.0)

ops.timeSeries("Linear", 2)
ops.pattern("Plain", 2, 2)
ops.load(2, 0.0, 1.0, 0.0)
for increment, steps in ((0.0015, 12), (-0.0015, 24), (0.0015, 28)):
    ops.integrator("DisplacementControl", 2, 2, increment)
    for _ in range(steps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(2)
        ops.eleResponse(1, "section", 1, "force")
