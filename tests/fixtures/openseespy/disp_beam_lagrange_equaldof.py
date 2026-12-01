"""RC fiber portal with straight rebar layers and Lagrange equalDOF ties.

Model from strut_parity/analysis_lagrange_equaldof.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)

ops.node(1, 0.0, 0.0)
ops.node(2, 180.0, 0.0)
ops.node(3, 0.0, 120.0)
ops.node(4, 180.0, 120.0)
ops.node(5, 0.0, 120.0)

ops.fix(1, 1, 1, 1)
ops.fix(2, 1, 1, 1)

ops.equalDOF(3, 4, 1)
ops.equalDOF(3, 5, 1, 2)

ops.uniaxialMaterial("Concrete02", 1, -5.0, -0.002, -2.0, -0.012, 0.1, 0.45, 250.0)
ops.uniaxialMaterial("Steel02", 2, 60.0, 29000.0, 0.02, 18.0, 0.925, 0.15)

ops.section("Fiber", 1)
ops.patch("rect", 1, 10, 2, -7.0, -7.0, 7.0, 7.0)
ops.layer("straight", 2, 3, 0.6, 5.5, -5.0, 5.5, 5.0)
ops.layer("straight", 2, 3, 0.6, -5.5, -5.0, -5.5, 5.0)

ops.geomTransf("PDelta", 1)
ops.geomTransf("Linear", 2)

ops.beamIntegration("Legendre", 1, 1, 5)
ops.element("dispBeamColumn", 1, 1, 3, 1, 1)
ops.element("dispBeamColumn", 2, 2, 4, 1, 1)
ops.element("elasticBeamColumn", 3, 5, 4, 18.0, 29000.0, 900.0, 2)

ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "disp.out",
    "-node",
    3,
    4,
    5,
    "-dof",
    1,
    2,
    3,
    "disp",
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "react.out",
    "-node",
    1,
    2,
    "-dof",
    1,
    2,
    3,
    "reaction",
)
ops.recorder("Element", "-precision", 16, "-file", "col1_force.out", "-ele", 1, "force")
ops.recorder("Element", "-precision", 16, "-file", "col2_force.out", "-ele", 2, "force")
ops.recorder("Element", "-precision", 16, "-file", "beam_force.out", "-ele", 3, "force")
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "sec1_force.out",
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
    "sec1_def.out",
    "-ele",
    1,
    "section",
    1,
    "deformation",
)

ops.constraints("Lagrange")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-08, 40, 0)
ops.algorithm("Newton")


# Stage 1: constant gravity loads on both columns
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(3, 0.0, -90.0, 0.0)
ops.load(4, 0.0, -70.0, 0.0)
ops.integrator("LoadControl", 0.25)
ops.analysis("Static")
for _ in range(4):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(3, 1)
    ops.nodeDisp(4, 1)
    ops.eleResponse(1, "section", 1, "deformation")
ops.loadConst("-time", 0.0)


# Stage 2: cyclic lateral displacement reversals in both signs
ops.timeSeries("Linear", 2)
ops.pattern("Plain", 2, 2)
ops.load(3, 1.0, 0.0, 0.0)

for du, nsteps in ((0.15, 14), (-0.15, 30), (0.15, 32), (-0.15, 18)):
    ops.integrator("DisplacementControl", 3, 1, du)
    for _ in range(nsteps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(3, 1)
        ops.nodeDisp(4, 1)
        ops.eleResponse(1, "section", 1, "deformation")
