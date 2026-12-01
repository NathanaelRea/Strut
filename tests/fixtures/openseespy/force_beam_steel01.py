"""Force-based beam with explicit Steel01 fibers and cyclic bending.

Model from strut_parity_geo/force_beam_column2d_steel01_cycle.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("BasicBuilder", "-ndm", 2, "-ndf", 3)
ops.node(1, 0, 0)
ops.node(2, 1, 0)
ops.fix(1, 1, 1, 1)
ops.uniaxialMaterial("Steel01", 1, 60, 30000, 0.025)
ops.section("Fiber", 1)
ops.fiber(0.23666666666666666, 0.08, 0.004266666666666667, 1)
ops.fiber(0.21, 0.08, 0.004266666666666667, 1)
ops.fiber(0.18333333333333332, 0.08, 0.004266666666666667, 1)
ops.fiber(0.23666666666666666, -0.08, 0.004266666666666667, 1)
ops.fiber(0.21, -0.08, 0.004266666666666667, 1)
ops.fiber(0.18333333333333332, -0.08, 0.004266666666666667, 1)
ops.fiber(0.14166666666666666, 0, 0.0034000000000000002, 1)
ops.fiber(0.08499999999999999, 0, 0.0034000000000000002, 1)
ops.fiber(0.02833333333333332, 0, 0.0034000000000000002, 1)
ops.fiber(-0.02833333333333335, 0, 0.0034000000000000002, 1)
ops.fiber(-0.08500000000000002, 0, 0.0034000000000000002, 1)
ops.fiber(-0.14166666666666666, 0, 0.0034000000000000002, 1)
ops.fiber(-0.19833333333333336, 0, 0.0034000000000000002, 1)
ops.fiber(-0.25500000000000006, 0, 0.0034000000000000002, 1)
ops.fiber(-0.3116666666666667, 0, 0.0034000000000000002, 1)
ops.fiber(-0.36833333333333335, 0, 0.0034000000000000002, 1)
ops.fiber(-0.425, 0, 0.0034000000000000002, 1)
ops.fiber(-0.48166666666666674, 0, 0.0034000000000000002, 1)
ops.fiber(-0.5383333333333333, 0, 0.0034000000000000002, 1)
ops.fiber(-0.595, 0, 0.0034000000000000002, 1)
ops.fiber(-0.6516666666666668, 0, 0.0034000000000000002, 1)
ops.fiber(-0.7083333333333335, 0, 0.0034000000000000002, 1)
ops.fiber(-0.7650000000000001, 0, 0.0034000000000000002, 1)
ops.fiber(-0.8216666666666668, 0, 0.0034000000000000002, 1)
ops.fiber(-0.18333333333333332, -0.08, 0.004266666666666667, 1)
ops.fiber(-0.21, -0.08, 0.004266666666666667, 1)
ops.fiber(-0.23666666666666666, -0.08, 0.004266666666666667, 1)
ops.fiber(-0.18333333333333332, 0.08, 0.004266666666666667, 1)
ops.fiber(-0.21, 0.08, 0.004266666666666667, 1)
ops.fiber(-0.23666666666666666, 0.08, 0.004266666666666667, 1)
ops.geomTransf("Linear", 1)
ops.beamIntegration("Lobatto", 1, 1, 5)
ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
ops.recorder(
    "Node",
    "-precision",
    17,
    "-file",
    "tip.out",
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
    "Element",
    "-precision",
    17,
    "-file",
    "section.out",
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
    17,
    "-file",
    "curvature.out",
    "-time",
    "-ele",
    1,
    "section",
    1,
    "deformation",
)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, -0.2, 1, 0)
ops.constraints("Plain")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 40)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 2, 2, 0.0005)
ops.analysis("Static")
for _ in range(30):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.eleResponse(1, "section", 1, "force")
ops.integrator("DisplacementControl", 2, 2, -0.0005)
for _ in range(60):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.eleResponse(1, "section", 1, "force")
ops.wipe()
