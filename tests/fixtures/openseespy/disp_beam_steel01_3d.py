"""Biaxial 3D fiber response with rectangular patches and section torsion.

Model from strut_parity/section_steel01_isotropic_fiber3d.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("BasicBuilder", "-ndm", 3, "-ndf", 6)
ops.node(1, 0, 0, 0)
ops.node(2, 2, 0, 0)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.uniaxialMaterial("Steel01", 1, 32, 10000, 0.025, 0.04, 1.0, 0.015, 1.1)
ops.uniaxialMaterial("Steel01", 2, 28, 10000, 0.03)
ops.section("Fiber", 1, "-GJ", 480)
ops.patch("rect", 1, 5, 4, -0.35, -0.25, 0.05, 0.2)
ops.patch("rect", 2, 4, 4, 0.05, -0.25, 0.35, 0.2)
ops.geomTransf("PDelta", 1, 0, 0, 1)
ops.beamIntegration("Legendre", 1, 1, 5)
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
    4,
    5,
    6,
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
ops.load(2, -0.85, 0, 0, 0, 0, 0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 50)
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
ops.load(2, 0, 1, 0.4, 0.05, 0, 0)
for increment, steps in ((0.002, 16), (-0.002, 32), (0.002, 34)):
    ops.integrator("DisplacementControl", 2, 2, increment)
    for _ in range(steps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(2)
        ops.eleResponse(1, "section", 1, "force")
