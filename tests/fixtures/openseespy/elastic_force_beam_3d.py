"""Elastic force-based beam with P-Delta transformation and distributed loading.

Model from strut_parity/elem_elastic_force_beam_column_3d.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("BasicBuilder", "-ndm", 3, "-ndf", 6)
ops.node(1, 0.0, 0.0, 0.0)
ops.node(2, 3.0, 1.0, 0.5)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.geomTransf("PDelta", 1, 0, 0, 1)
ops.section("Elastic", 1, 30000, 0.38, 0.021, 0.014, 4500, 0.011, 0.316, 0.421)
ops.beamIntegration("Lobatto", 9, 1, 2)
ops.element("elasticForceBeamColumn", 1, 1, 2, 1, 9)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "disp.out",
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
ops.recorder("Element", "-precision", 16, "-file", "force.out", "-ele", 1, "force")
ops.recorder(
    "Element", "-precision", 16, "-file", "local_force.out", "-ele", 1, "localForce"
)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "section_force.out",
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
    "section_defo.out",
    "-ele",
    1,
    "section",
    1,
    "deformation",
)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, -5.0, -1.6, -0.8, 0.0, 0.0, 0.0)
ops.eleLoad("-ele", 1, "-type", "-beamUniform", 0.05, -0.04, 0.03)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 40, 0)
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
ops.load(2, 0.25, 1.0, 0.64, 0.12, -0.09, 0.07)
for du, steps in ((0.002, 4), (-0.002, 8), (0.002, 6)):
    ops.integrator("DisplacementControl", 2, 2, du)
    for _ in range(steps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(2)
        ops.eleResponse(1, "section", 1, "force")
