"""Base excitation with Rayleigh damping and displacement-form Newmark.

Model from strut_parity/integrator_newmark_displacement.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("BasicBuilder", "-ndm", 2, "-ndf", 2)
ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 0.0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.mass(2, 2.0, 0.0)
ops.uniaxialMaterial("Elastic", 1, 40.0)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1, "-doRayleigh", 1)
ops.rayleigh(0.14, 0.001, 0.002, 0.003)

ops.timeSeries("Trig", 1, 0.0, 3.0, 1.4, "-factor", 6.0)
ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-time",
    "-file",
    "disp.out",
    "-node",
    2,
    "-dof",
    1,
    "disp",
)
ops.recorder(
    "Node", "-precision", 16, "-time", "-file", "vel.out", "-node", 2, "-dof", 1, "vel"
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-time",
    "-file",
    "accel.out",
    "-node",
    2,
    "-dof",
    1,
    "accel",
)
ops.recorder(
    "Element", "-precision", 16, "-time", "-file", "force.out", "-ele", 1, "force"
)

ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 50)
ops.algorithm("Linear")
ops.integrator("Newmark", 0.5, 0.25, "-form", "D")
ops.analysis("Transient")
for _ in range(100):
    ok = ops.analyze(1, 0.01)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2, 1)
    ops.nodeVel(2, 1)
    ops.nodeAccel(2, 1)
