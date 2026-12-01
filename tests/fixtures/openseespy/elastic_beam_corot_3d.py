"""Large-rotation 3D L-frame with two vecxz orientations and cyclic tip displacement.

Model from strut_parity/elem_elastic_beam3d_corot.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 6)

ops.node(1, 0.0, 0.0, 0.0)
ops.node(2, 0.0, 4.0, 0.0)
ops.node(3, 0.0, 8.0, 0.0)
ops.node(4, 3.0, 8.0, 0.0)
ops.node(5, 6.0, 8.0, 0.0)

ops.fix(1, 1, 1, 1, 1, 1, 1)

ops.geomTransf("Corotational", 1, 0.0, 0.0, 1.0)
ops.geomTransf("Corotational", 2, 0.0, 1.0, 0.0)

ops.element("elasticBeamColumn", 1, 1, 2, 2.0, 10000.0, 4000.0, 0.45, 0.3, 0.5, 1)
ops.element("elasticBeamColumn", 2, 2, 3, 2.0, 10000.0, 4000.0, 0.45, 0.3, 0.5, 1)
ops.element("elasticBeamColumn", 3, 3, 4, 2.0, 10000.0, 4000.0, 0.45, 0.3, 0.5, 2)
ops.element("elasticBeamColumn", 4, 4, 5, 2.0, 10000.0, 4000.0, 0.45, 0.3, 0.5, 2)

ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "disp.out",
    "-node",
    3,
    5,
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
    "Node",
    "-precision",
    16,
    "-file",
    "react.out",
    "-node",
    1,
    "-dof",
    1,
    2,
    3,
    4,
    5,
    6,
    "reaction",
)
ops.recorder("Element", "-precision", 16, "-file", "ele1_force.out", "-ele", 1, "force")
ops.recorder("Element", "-precision", 16, "-file", "ele4_force.out", "-ele", 4, "force")
ops.recorder(
    "Element", "-precision", 16, "-file", "ele1_local.out", "-ele", 1, "localForce"
)


# Stage 1: constant gravity + out-of-plane preload on tip
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 40, 0)
ops.algorithm("Newton")

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(5, 0.0, -15.0, 8.0, 0.0, 0.0, 0.0)
ops.integrator("LoadControl", 0.2)
ops.analysis("Static")
for _ in range(5):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(5)
    ops.eleResponse(1, "localForce")
ops.loadConst("-time", 0.0)


# Stage 2: cyclic large-rotation 3D out-of-plane + lateral excursions at tip (node 5 Z displacement)
ops.timeSeries("Linear", 2)
ops.pattern("Plain", 2, 2)
ops.load(5, 0.4, -0.3, 1.0, 0.0, 0.0, 0.0)

for du, nsteps in ((0.15, 20), (-0.15, 40), (0.15, 35), (-0.15, 30)):
    ops.integrator("DisplacementControl", 5, 3, du)
    for _ in range(nsteps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(5)
        ops.eleResponse(1, "localForce")
